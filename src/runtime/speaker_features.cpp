#include "dots_tts_internal.h"

#include "miniaudio.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>

namespace dots_tts {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

std::vector<float> mean_channels(const PromptAudio & audio) {
    if (audio.channels <= 0 || audio.samples_per_channel <= 0) {
        return {};
    }
    std::vector<float> mono(static_cast<size_t>(audio.samples_per_channel), 0.0f);
    for (int ch = 0; ch < audio.channels; ++ch) {
        const size_t base = static_cast<size_t>(ch) * static_cast<size_t>(audio.samples_per_channel);
        for (int i = 0; i < audio.samples_per_channel; ++i) {
            mono[static_cast<size_t>(i)] += audio.samples[base + static_cast<size_t>(i)];
        }
    }
    const float inv_channels = 1.0f / static_cast<float>(audio.channels);
    for (float & value : mono) {
        value *= inv_channels;
    }
    return mono;
}

double hz_to_mel(const double freq) {
    return 1127.0 * std::log1p(freq / 700.0);
}

std::vector<float> feature_window(const SpeakerFbankContract & contract) {
    const int frame_length = contract.frame_length_samples();
    if (frame_length <= 0) {
        throw Error("speaker fbank frame_length_samples must be positive");
    }
    std::vector<float> window(static_cast<size_t>(frame_length));
    if (contract.window_type == "hamming") {
        for (int i = 0; i < frame_length; ++i) {
            window[static_cast<size_t>(i)] =
                static_cast<float>(0.54 - 0.46 * std::cos((2.0 * kPi * i) / static_cast<double>(frame_length - 1)));
        }
    } else if (contract.window_type == "povey") {
        for (int i = 0; i < frame_length; ++i) {
            const double hann = 0.5 - 0.5 * std::cos((2.0 * kPi * i) / static_cast<double>(frame_length - 1));
            window[static_cast<size_t>(i)] = static_cast<float>(std::pow(hann, 0.85));
        }
    } else if (contract.window_type == "rectangular") {
        std::fill(window.begin(), window.end(), 1.0f);
    } else {
        throw Error("unsupported speaker fbank window_type=" + contract.window_type);
    }
    return window;
}

void fft_in_place(std::vector<std::complex<double>> & values) {
    const size_t n = values.size();
    if (n == 0 || (n & (n - 1)) != 0) {
        throw Error("speaker fbank FFT size must be a power of two");
    }
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; (j & bit) != 0; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(values[i], values[j]);
        }
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const double angle = -2.0 * kPi / static_cast<double>(len);
        const std::complex<double> w_len(std::cos(angle), std::sin(angle));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t j = 0; j < len / 2; ++j) {
                const std::complex<double> u = values[i + j];
                const std::complex<double> v = values[i + j + len / 2] * w;
                values[i + j] = u + v;
                values[i + j + len / 2] = u - v;
                w *= w_len;
            }
        }
    }
}

} // namespace

int SpeakerFbankContract::frame_length_samples() const {
    return static_cast<int>(std::lround((static_cast<double>(frame_length_ms) / 1000.0) * sample_rate));
}

int SpeakerFbankContract::frame_shift_samples() const {
    return static_cast<int>(std::lround((static_cast<double>(frame_shift_ms) / 1000.0) * sample_rate));
}

int SpeakerFbankContract::fft_size() const {
    int value = 1;
    while (value < frame_length_samples()) {
        value *= 2;
    }
    return value;
}

PromptAudio read_audio_file(const std::string & path) {
    ma_decoder_config config = ma_decoder_config_init(ma_format_f32, 0, 0);
    ma_decoder decoder;
    const ma_result init_result = ma_decoder_init_file(path.c_str(), &config, &decoder);
    if (init_result != MA_SUCCESS) {
        throw Error("failed to decode prompt audio with miniaudio: " + path);
    }
    ma_uint64 frame_count = 0;
    if (ma_decoder_get_length_in_pcm_frames(&decoder, &frame_count) != MA_SUCCESS || frame_count == 0) {
        ma_decoder_uninit(&decoder);
        throw Error("failed to determine prompt audio length: " + path);
    }
    ma_format format = ma_format_unknown;
    ma_uint32 channels = 0;
    ma_uint32 sample_rate = 0;
    if (ma_decoder_get_data_format(&decoder, &format, &channels, &sample_rate, nullptr, 0) != MA_SUCCESS ||
        format != ma_format_f32 || channels == 0 || sample_rate == 0) {
        ma_decoder_uninit(&decoder);
        throw Error("failed to determine prompt audio format: " + path);
    }
    std::vector<float> interleaved(static_cast<size_t>(frame_count) * static_cast<size_t>(channels));
    ma_uint64 frames_read = 0;
    const ma_result read_result = ma_decoder_read_pcm_frames(&decoder, interleaved.data(), frame_count, &frames_read);
    ma_decoder_uninit(&decoder);
    if (read_result != MA_SUCCESS || frames_read == 0) {
        throw Error("failed to read prompt audio samples: " + path);
    }
    const int frames = static_cast<int>(frames_read);
    PromptAudio out;
    out.sample_rate = static_cast<int>(sample_rate);
    out.channels = static_cast<int>(channels);
    out.samples_per_channel = frames;
    out.samples.assign(static_cast<size_t>(out.channels) * static_cast<size_t>(frames), 0.0f);
    for (int frame = 0; frame < frames; ++frame) {
        for (int ch = 0; ch < out.channels; ++ch) {
            const float value = interleaved[static_cast<size_t>(frame) * static_cast<size_t>(out.channels) + static_cast<size_t>(ch)];
            out.samples[static_cast<size_t>(ch) * static_cast<size_t>(frames) + static_cast<size_t>(frame)] = value;
        }
    }
    return out;
}

std::vector<float> trim_top_db(
    const std::vector<float> & audio,
    const float top_db,
    int frame_length,
    int hop_length) {
    std::vector<float> values = audio;
    if (values.empty()) {
        return values;
    }
    frame_length = std::max(1, frame_length);
    hop_length = std::max(1, hop_length);
    if (static_cast<int>(values.size()) <= frame_length) {
        float peak = 0.0f;
        for (const float value : values) {
            peak = std::max(peak, std::abs(value));
        }
        if (peak <= 0.0f) {
            return values;
        }
        const float threshold = peak * static_cast<float>(std::pow(10.0, -static_cast<double>(top_db) / 20.0));
        double sum = 0.0;
        for (const float value : values) {
            sum += static_cast<double>(value) * static_cast<double>(value);
        }
        const float rms = static_cast<float>(std::sqrt(sum / static_cast<double>(values.size())));
        return rms > threshold ? values : values;
    }
    const int frame_count = 1 + static_cast<int>(std::ceil((static_cast<double>(values.size()) - frame_length) / hop_length));
    std::vector<float> frame_powers;
    frame_powers.reserve(static_cast<size_t>(frame_count));
    for (int frame_idx = 0; frame_idx < frame_count; ++frame_idx) {
        const int start = frame_idx * hop_length;
        const int end = std::min(start + frame_length, static_cast<int>(values.size()));
        if (end <= start) {
            continue;
        }
        double sum = 0.0;
        for (int i = start; i < end; ++i) {
            sum += static_cast<double>(values[static_cast<size_t>(i)]) * static_cast<double>(values[static_cast<size_t>(i)]);
        }
        frame_powers.push_back(static_cast<float>(sum / static_cast<double>(end - start)));
    }
    if (frame_powers.empty()) {
        return values;
    }
    const float ref_power = *std::max_element(frame_powers.begin(), frame_powers.end());
    if (ref_power <= 0.0f) {
        return values;
    }
    const float power_threshold = ref_power * static_cast<float>(std::pow(10.0, -static_cast<double>(top_db) / 10.0));
    int first_active = -1;
    int last_active = -1;
    for (int i = 0; i < static_cast<int>(frame_powers.size()); ++i) {
        if (frame_powers[static_cast<size_t>(i)] > power_threshold) {
            if (first_active < 0) {
                first_active = i;
            }
            last_active = i;
        }
    }
    if (first_active < 0) {
        return values;
    }
    const int start = first_active * hop_length;
    const int end = std::min(static_cast<int>(values.size()), last_active * hop_length + frame_length);
    if (end <= start) {
        return values;
    }
    return std::vector<float>(values.begin() + start, values.begin() + end);
}

std::vector<float> resample_linear(const std::vector<float> & audio, const int orig_sr, const int target_sr) {
    if (orig_sr <= 0 || target_sr <= 0) {
        throw Error("resample_linear requires positive sample rates");
    }
    if (orig_sr == target_sr) {
        return audio;
    }
    if (audio.empty()) {
        return {};
    }
    const double duration = static_cast<double>(audio.size()) / static_cast<double>(orig_sr);
    const int out_len = std::max(1, static_cast<int>(std::llround(duration * static_cast<double>(target_sr))));
    std::vector<float> out(static_cast<size_t>(out_len));
    for (int i = 0; i < out_len; ++i) {
        const double src_pos = static_cast<double>(i) * (static_cast<double>(orig_sr) / static_cast<double>(target_sr));
        const int64_t left = static_cast<int64_t>(std::floor(src_pos));
        const int64_t right = std::min<int64_t>(left + 1, static_cast<int64_t>(audio.size()) - 1);
        const float frac = static_cast<float>(src_pos - static_cast<double>(left));
        out[static_cast<size_t>(i)] =
            audio[static_cast<size_t>(left)] * (1.0f - frac) +
            audio[static_cast<size_t>(right)] * frac;
    }
    return out;
}

std::vector<float> load_audio_mono_resampled(
    const std::string & path,
    const int target_sample_rate,
    const float trim_top_db_value,
    int * original_samples) {
    const PromptAudio audio = read_audio_file(path);
    std::vector<float> mono = mean_channels(audio);
    mono = trim_top_db(mono, trim_top_db_value);
    if (original_samples != nullptr) {
        *original_samples = static_cast<int>(mono.size());
    }
    mono = resample_linear(mono, audio.sample_rate, target_sample_rate);
    if (mono.empty()) {
        throw Error("prompt audio " + path + " is empty after loading");
    }
    return mono;
}

std::vector<float> mel_filterbank(const SpeakerFbankContract & contract) {
    if (contract.n_mels <= 0 || contract.sample_rate <= 0) {
        throw Error("speaker fbank contract requires positive sample_rate and n_mels");
    }
    const double high_freq = contract.high_freq_hz > 0.0f ? contract.high_freq_hz : static_cast<double>(contract.sample_rate) / 2.0;
    const double low_mel = hz_to_mel(contract.low_freq_hz);
    const double high_mel = hz_to_mel(high_freq);
    const int fft_size = contract.fft_size();
    const int num_fft_bins = fft_size / 2;
    const double fft_bin_width = static_cast<double>(contract.sample_rate) / static_cast<double>(fft_size);
    const double mel_delta = (high_mel - low_mel) / static_cast<double>(contract.n_mels + 1);
    std::vector<float> bins(static_cast<size_t>(contract.n_mels) * static_cast<size_t>(num_fft_bins), 0.0f);
    for (int mel_idx = 0; mel_idx < contract.n_mels; ++mel_idx) {
        const double left_mel = low_mel + static_cast<double>(mel_idx) * mel_delta;
        const double center_mel = low_mel + (static_cast<double>(mel_idx) + 1.0) * mel_delta;
        const double right_mel = low_mel + (static_cast<double>(mel_idx) + 2.0) * mel_delta;
        for (int bin = 0; bin < num_fft_bins; ++bin) {
            const double fft_mel = hz_to_mel(fft_bin_width * static_cast<double>(bin));
            const double up_slope = (fft_mel - left_mel) / (center_mel - left_mel);
            const double down_slope = (right_mel - fft_mel) / (right_mel - center_mel);
            bins[static_cast<size_t>(mel_idx) * static_cast<size_t>(num_fft_bins) + static_cast<size_t>(bin)] =
                static_cast<float>(std::max(0.0, std::min(up_slope, down_slope)));
        }
    }
    return bins;
}

std::vector<float> extract_speaker_fbank(
    const std::vector<float> & waveform,
    const int sample_rate,
    const SpeakerFbankContract & contract) {
    if (contract.resample_method != "linear") {
        throw Error("speaker fbank only supports linear resample_method");
    }
    if (contract.mel_scale != "kaldi_htk") {
        throw Error("speaker fbank only supports kaldi_htk mel_scale");
    }
    std::vector<float> values = waveform;
    if (contract.trim_top_db > 0.0f) {
        values = trim_top_db(values, contract.trim_top_db);
    }
    values = resample_linear(values, sample_rate, contract.sample_rate);
    if (values.empty()) {
        values.push_back(0.0f);
    }
    const int frame_length = contract.frame_length_samples();
    const int frame_shift = contract.frame_shift_samples();
    const int fft_size = contract.fft_size();
    if (frame_length <= 0 || frame_shift <= 0 || fft_size <= 0) {
        throw Error("speaker fbank contract produced non-positive frame dimensions");
    }
    if (static_cast<int>(values.size()) < frame_length) {
        values.resize(static_cast<size_t>(frame_length), 0.0f);
    }
    const int frame_count = 1 + std::max(0, (static_cast<int>(values.size()) - frame_length) / frame_shift);
    const int fft_bins = fft_size / 2;
    const std::vector<float> window = feature_window(contract);
    const std::vector<float> mel = mel_filterbank(contract);
    std::vector<float> feats(static_cast<size_t>(frame_count) * static_cast<size_t>(contract.n_mels), 0.0f);
    for (int frame_idx = 0; frame_idx < frame_count; ++frame_idx) {
        const int start = frame_idx * frame_shift;
        std::vector<std::complex<double>> spectrum(static_cast<size_t>(fft_size), {0.0, 0.0});
        std::vector<float> frame(static_cast<size_t>(frame_length), 0.0f);
        for (int i = 0; i < frame_length; ++i) {
            const int source = start + i;
            if (source < static_cast<int>(values.size())) {
                frame[static_cast<size_t>(i)] = values[static_cast<size_t>(source)];
            }
        }
        if (contract.remove_dc_offset) {
            const double mean = std::accumulate(frame.begin(), frame.end(), 0.0) / static_cast<double>(frame.size());
            for (float & value : frame) {
                value = static_cast<float>(static_cast<double>(value) - mean);
            }
        }
        if (contract.preemphasis_coefficient != 0.0f) {
            std::vector<float> previous(frame.size());
            previous[0] = frame[0];
            for (size_t i = 1; i < frame.size(); ++i) {
                previous[i] = frame[i - 1];
            }
            for (size_t i = 0; i < frame.size(); ++i) {
                frame[i] = frame[i] - contract.preemphasis_coefficient * previous[i];
            }
        }
        for (int i = 0; i < frame_length; ++i) {
            spectrum[static_cast<size_t>(i)] = static_cast<double>(frame[static_cast<size_t>(i)] * window[static_cast<size_t>(i)]);
        }
        fft_in_place(spectrum);
        std::vector<float> power(static_cast<size_t>(fft_bins), 0.0f);
        for (int bin = 0; bin < fft_bins; ++bin) {
            const double magnitude = std::abs(spectrum[static_cast<size_t>(bin)]);
            power[static_cast<size_t>(bin)] =
                contract.use_power ? static_cast<float>(magnitude * magnitude) : static_cast<float>(magnitude);
        }
        for (int mel_idx = 0; mel_idx < contract.n_mels; ++mel_idx) {
            float energy = 0.0f;
            const size_t mel_base = static_cast<size_t>(mel_idx) * static_cast<size_t>(fft_bins);
            for (int bin = 0; bin < fft_bins; ++bin) {
                energy += mel[mel_base + static_cast<size_t>(bin)] * power[static_cast<size_t>(bin)];
            }
            energy = std::max(energy, contract.energy_floor);
            feats[static_cast<size_t>(frame_idx) * static_cast<size_t>(contract.n_mels) + static_cast<size_t>(mel_idx)] =
                std::log(energy);
        }
    }
    if (contract.mean_norm && !feats.empty()) {
        for (int mel_idx = 0; mel_idx < contract.n_mels; ++mel_idx) {
            float mean = 0.0f;
            for (int frame_idx = 0; frame_idx < frame_count; ++frame_idx) {
                mean += feats[static_cast<size_t>(frame_idx) * static_cast<size_t>(contract.n_mels) + static_cast<size_t>(mel_idx)];
            }
            mean /= static_cast<float>(frame_count);
            for (int frame_idx = 0; frame_idx < frame_count; ++frame_idx) {
                float & value = feats[static_cast<size_t>(frame_idx) * static_cast<size_t>(contract.n_mels) + static_cast<size_t>(mel_idx)];
                value = value - mean;
            }
        }
    }
    return feats;
}

void touch_speaker_features_component() {}

} // namespace dots_tts

#include "dots_tts_internal.h"

extern "C" {
#include "layer3.h"
}

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace dots_tts {
namespace {

void write_u16(std::ofstream & out, const uint16_t value) {
    out.put(static_cast<char>(value & 0xff));
    out.put(static_cast<char>((value >> 8) & 0xff));
}

void write_u32(std::ofstream & out, const uint32_t value) {
    out.put(static_cast<char>(value & 0xff));
    out.put(static_cast<char>((value >> 8) & 0xff));
    out.put(static_cast<char>((value >> 16) & 0xff));
    out.put(static_cast<char>((value >> 24) & 0xff));
}

void append_u16(std::string & out, const uint16_t value) {
    out.push_back(static_cast<char>(value & 0xff));
    out.push_back(static_cast<char>((value >> 8) & 0xff));
}

void append_u32(std::string & out, const uint32_t value) {
    out.push_back(static_cast<char>(value & 0xff));
    out.push_back(static_cast<char>((value >> 8) & 0xff));
    out.push_back(static_cast<char>((value >> 16) & 0xff));
    out.push_back(static_cast<char>((value >> 24) & 0xff));
}

} // namespace

std::string load_text_file(const std::string & path) {
    std::ifstream in(path);
    if (!in) {
        throw Error("failed to open text file: " + path);
    }
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string encode_wav_mono_i16(const std::vector<float> & samples, const int sample_rate) {
    const uint16_t channels = 1;
    const uint16_t bits_per_sample = 16;
    const uint16_t format = 1;
    const uint32_t data_bytes = static_cast<uint32_t>(samples.size() * sizeof(int16_t));
    const uint32_t byte_rate = static_cast<uint32_t>(sample_rate) * channels * sizeof(int16_t);
    const uint16_t block_align = channels * sizeof(int16_t);

    std::string out;
    out.reserve(44 + data_bytes);
    out.append("RIFF", 4);
    append_u32(out, 36 + data_bytes);
    out.append("WAVE", 4);
    out.append("fmt ", 4);
    append_u32(out, 16);
    append_u16(out, format);
    append_u16(out, channels);
    append_u32(out, static_cast<uint32_t>(sample_rate));
    append_u32(out, byte_rate);
    append_u16(out, block_align);
    append_u16(out, bits_per_sample);
    out.append("data", 4);
    append_u32(out, data_bytes);
    for (const float sample : samples) {
        const float clamped = std::max(-1.0f, std::min(1.0f, sample));
        const int16_t pcm = static_cast<int16_t>(clamped * 32767.0f);
        append_u16(out, static_cast<uint16_t>(pcm));
    }
    return out;
}

std::string encode_pcm_mono_i16(const std::vector<float> & samples) {
    std::string out;
    out.reserve(samples.size() * sizeof(int16_t));
    for (const float sample : samples) {
        const float clamped = std::max(-1.0f, std::min(1.0f, sample));
        const int16_t pcm = static_cast<int16_t>(clamped * 32767.0f);
        append_u16(out, static_cast<uint16_t>(pcm));
    }
    return out;
}

struct Mp3StreamEncoder::Impl {
    shine_t encoder = nullptr;
    int sample_rate = 0;
    int bitrate_kbps = 0;
    int samples_per_pass = 0;
    std::vector<int16_t> pending;
};

Mp3StreamEncoder::Mp3StreamEncoder(const int sample_rate, const int bitrate_kbps)
    : impl_(new Impl()) {
    shine_config_t config{};
    config.wave.channels = PCM_MONO;
    config.wave.samplerate = sample_rate;
    shine_set_config_mpeg_defaults(&config.mpeg);
    config.mpeg.mode = MONO;
    config.mpeg.bitr = bitrate_kbps;
    if (shine_check_config(config.wave.samplerate, config.mpeg.bitr) < 0) {
        throw Error("unsupported MP3 encoder sample_rate/bitrate for shine");
    }
    impl_->encoder = shine_initialise(&config);
    if (impl_->encoder == nullptr) {
        throw Error("failed to initialize shine MP3 encoder");
    }
    impl_->sample_rate = sample_rate;
    impl_->bitrate_kbps = bitrate_kbps;
    impl_->samples_per_pass = shine_samples_per_pass(impl_->encoder);
    if (impl_->samples_per_pass <= 0) {
        shine_close(impl_->encoder);
        impl_->encoder = nullptr;
        throw Error("shine returned invalid samples_per_pass");
    }
    impl_->pending.reserve(static_cast<size_t>(impl_->samples_per_pass));
}

Mp3StreamEncoder::~Mp3StreamEncoder() {
    if (impl_ && impl_->encoder != nullptr) {
        shine_close(impl_->encoder);
        impl_->encoder = nullptr;
    }
}

Mp3StreamEncoder::Mp3StreamEncoder(Mp3StreamEncoder &&) noexcept = default;
Mp3StreamEncoder & Mp3StreamEncoder::operator=(Mp3StreamEncoder &&) noexcept = default;

std::string Mp3StreamEncoder::encode(const std::vector<float> & samples) {
    if (!impl_ || impl_->encoder == nullptr) {
        throw Error("MP3 stream encoder is closed");
    }
    std::string out;
    const auto encode_frame = [&]() {
        int written = 0;
        unsigned char * data = shine_encode_buffer_interleaved(
            impl_->encoder,
            impl_->pending.data(),
            &written);
        if (data != nullptr && written > 0) {
            out.append(reinterpret_cast<const char *>(data), static_cast<size_t>(written));
        }
        impl_->pending.clear();
    };
    for (const float sample : samples) {
        const float clamped = std::max(-1.0f, std::min(1.0f, sample));
        impl_->pending.push_back(static_cast<int16_t>(clamped * 32767.0f));
        if (static_cast<int>(impl_->pending.size()) == impl_->samples_per_pass) {
            encode_frame();
        }
    }
    return out;
}

std::string Mp3StreamEncoder::finish() {
    if (!impl_ || impl_->encoder == nullptr) {
        return {};
    }
    std::string out;
    if (!impl_->pending.empty()) {
        impl_->pending.resize(static_cast<size_t>(impl_->samples_per_pass), 0);
        int written = 0;
        unsigned char * data = shine_encode_buffer_interleaved(
            impl_->encoder,
            impl_->pending.data(),
            &written);
        if (data != nullptr && written > 0) {
            out.append(reinterpret_cast<const char *>(data), static_cast<size_t>(written));
        }
        impl_->pending.clear();
    }
    int written = 0;
    unsigned char * data = shine_flush(impl_->encoder, &written);
    if (data != nullptr && written > 0) {
        out.append(reinterpret_cast<const char *>(data), static_cast<size_t>(written));
    }
    shine_close(impl_->encoder);
    impl_->encoder = nullptr;
    return out;
}

int Mp3StreamEncoder::sample_rate() const {
    return impl_ ? impl_->sample_rate : 0;
}

int Mp3StreamEncoder::bitrate_kbps() const {
    return impl_ ? impl_->bitrate_kbps : 0;
}

int Mp3StreamEncoder::samples_per_pass() const {
    return impl_ ? impl_->samples_per_pass : 0;
}

std::string encode_mp3_mono_i16(const std::vector<float> & samples, const int sample_rate, const int bitrate_kbps) {
    Mp3StreamEncoder encoder(sample_rate, bitrate_kbps);
    std::string out = encoder.encode(samples);
    out += encoder.finish();
    return out;
}

std::string audio_content_type(const std::string & format) {
    if (format == "wav") return "audio/wav";
    if (format == "mp3") return "audio/mpeg";
    if (format == "pcm") return "audio/pcm;rate=48000;channels=1;encoding=signed-integer;bits=16";
    throw Error("unsupported response_format=" + format + "; supported formats are wav, mp3, and pcm");
}

std::string encode_audio_response(const std::vector<float> & samples, const int sample_rate, const std::string & format) {
    (void) sample_rate;
    if (format == "wav") {
        return encode_wav_mono_i16(samples, sample_rate);
    }
    if (format == "mp3") {
        return encode_mp3_mono_i16(samples, sample_rate, 128);
    }
    if (format == "pcm") {
        return encode_pcm_mono_i16(samples);
    }
    throw Error("unsupported response_format=" + format + "; supported formats are wav, mp3, and pcm");
}

void write_wav_mono_f32(const std::string & path, const std::vector<float> & samples, const int sample_rate) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw Error("failed to open WAV for writing: " + path);
    }

    const uint16_t channels = 1;
    const uint16_t bits_per_sample = 32;
    const uint16_t format = 3;
    const uint32_t data_bytes = static_cast<uint32_t>(samples.size() * sizeof(float));
    const uint32_t byte_rate = static_cast<uint32_t>(sample_rate) * channels * sizeof(float);
    const uint16_t block_align = channels * sizeof(float);

    out.write("RIFF", 4);
    write_u32(out, 36 + data_bytes);
    out.write("WAVE", 4);
    out.write("fmt ", 4);
    write_u32(out, 16);
    write_u16(out, format);
    write_u16(out, channels);
    write_u32(out, static_cast<uint32_t>(sample_rate));
    write_u32(out, byte_rate);
    write_u16(out, block_align);
    write_u16(out, bits_per_sample);
    out.write("data", 4);
    write_u32(out, data_bytes);
    out.write(reinterpret_cast<const char *>(samples.data()), data_bytes);
}

} // namespace dots_tts

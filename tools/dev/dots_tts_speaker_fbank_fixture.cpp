#include "dots_tts_debug.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string require_value(int & i, const int argc, char ** argv, const std::string & flag) {
    if (i + 1 >= argc) {
        throw std::runtime_error("missing value for " + flag);
    }
    return argv[++i];
}

void write_f32(const std::string & path, const std::vector<float> & values) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("failed to open output file: " + path);
    }
    out.write(reinterpret_cast<const char *>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
}

double checksum(const std::vector<float> & values) {
    double sum = 0.0;
    for (const float value : values) {
        sum += static_cast<double>(value);
    }
    return sum;
}

double max_abs(const std::vector<float> & values) {
    double out = 0.0;
    for (const float value : values) {
        out = std::max(out, std::abs(static_cast<double>(value)));
    }
    return out;
}

} // namespace

int main(int argc, char ** argv) {
    std::string wav_path;
    std::string out_prefix;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--wav") {
                wav_path = require_value(i, argc, argv, arg);
            } else if (arg == "--out-prefix") {
                out_prefix = require_value(i, argc, argv, arg);
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }
        if (wav_path.empty() || out_prefix.empty()) {
            throw std::runtime_error("usage: dots-tts-speaker-fbank-fixture --wav PATH --out-prefix PATH");
        }
        const dots_tts::PromptAudio audio = dots_tts::read_audio_file(wav_path);
        int original_samples = 0;
        const std::vector<float> mono = dots_tts::load_audio_mono_resampled(
            wav_path,
            16000,
            30.0f,
            &original_samples);
        const dots_tts::SpeakerFbankContract contract;
        const std::vector<float> fbank = dots_tts::extract_speaker_fbank(mono, 16000, contract);
        const int frames = static_cast<int>(fbank.size() / static_cast<size_t>(contract.n_mels));
        write_f32(out_prefix + ".mono.f32", mono);
        write_f32(out_prefix + ".fbank.f32", fbank);
        std::cout << "wrote speaker fbank fixture output\n"
                  << "  input_sample_rate: " << audio.sample_rate << "\n"
                  << "  input_channels: " << audio.channels << "\n"
                  << "  input_samples_per_channel: " << audio.samples_per_channel << "\n"
                  << "  trimmed_original_samples: " << original_samples << "\n"
                  << "  mono_samples: " << mono.size() << "\n"
                  << "  fbank_frames: " << frames << "\n"
                  << "  fbank_mels: " << contract.n_mels << "\n"
                  << "  mono_checksum: " << checksum(mono) << "\n"
                  << "  mono_max_abs: " << max_abs(mono) << "\n"
                  << "  fbank_checksum: " << checksum(fbank) << "\n"
                  << "  fbank_max_abs: " << max_abs(fbank) << "\n";
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-speaker-fbank-fixture: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}

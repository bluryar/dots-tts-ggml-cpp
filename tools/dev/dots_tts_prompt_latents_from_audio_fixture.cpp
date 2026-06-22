#include "dots_tts_debug.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <optional>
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

template <typename T>
void write_file(const std::string & path, const std::vector<T> & values) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("failed to open output file: " + path);
    }
    if (!values.empty()) {
        out.write(reinterpret_cast<const char *>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(T)));
        if (!out) {
            throw std::runtime_error("failed to write output file: " + path);
        }
    }
}

void usage() {
    std::cerr
        << "usage: dots-tts-prompt-latents-from-audio-fixture --model PATH --audio PROMPT.wav "
        << "--patches OUT.f32 --latents OUT.f32 --distribution OUT.f32 --meta OUT.i64 [options]\n";
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string audio_path;
    std::string patches_path;
    std::string latents_path;
    std::string distribution_path;
    std::string meta_path;
    std::optional<uint64_t> seed;
    dots_tts::RuntimeOptions options;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                usage();
                return 0;
            } else if (arg == "--model") {
                model_path = require_value(i, argc, argv, arg);
            } else if (arg == "--audio") {
                audio_path = require_value(i, argc, argv, arg);
            } else if (arg == "--patches") {
                patches_path = require_value(i, argc, argv, arg);
            } else if (arg == "--latents") {
                latents_path = require_value(i, argc, argv, arg);
            } else if (arg == "--distribution") {
                distribution_path = require_value(i, argc, argv, arg);
            } else if (arg == "--meta") {
                meta_path = require_value(i, argc, argv, arg);
            } else if (arg == "--seed") {
                seed = static_cast<uint64_t>(std::stoull(require_value(i, argc, argv, arg)));
            } else if (arg == "--backend") {
                options.backend = require_value(i, argc, argv, arg);
            } else if (arg == "--threads") {
                options.threads = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--device") {
                options.device = std::stoi(require_value(i, argc, argv, arg));
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }
        if (model_path.empty() || audio_path.empty() || patches_path.empty() ||
            latents_path.empty() || distribution_path.empty() || meta_path.empty()) {
            usage();
            return 2;
        }
        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const dots_tts::PromptLatentsFromAudioDebugOutput out =
            dots_tts::debug::prepare_prompt_latents_from_audio(runtime, audio_path, seed);
        write_file<float>(patches_path, out.latents.prompt_patches);
        write_file<float>(latents_path, out.latents.prompt_latents);
        write_file<float>(distribution_path, out.distribution);
        write_file<int64_t>(
            meta_path,
            {
                out.latents.patch_count,
                out.latents.latent_frames,
                out.distribution_frames,
                out.original_samples,
                out.padded_samples,
                out.sample_rate,
            });
        std::cerr << "wrote prompt latents from audio fixture output\n"
                  << "  patch_count: " << out.latents.patch_count << "\n"
                  << "  latent_frames: " << out.latents.latent_frames << "\n"
                  << "  distribution_frames: " << out.distribution_frames << "\n"
                  << "  original_samples: " << out.original_samples << "\n"
                  << "  padded_samples: " << out.padded_samples << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-prompt-latents-from-audio-fixture: " << ex.what() << "\n";
        return 1;
    }
}

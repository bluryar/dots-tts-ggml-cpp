#include "dots_tts_debug.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void usage() {
    std::cerr
        << "usage: dots-tts-prompt-latent-sampling-fixture --model PATH "
        << "--distribution IN.f32 --noise NOISE.f32 --frames N --out-prefix PREFIX [options]\n"
        << "\n"
        << "options:\n"
        << "  --backend NAME          backend name, default cpu\n"
        << "  --threads N             CPU thread count, default 4\n"
        << "  --device N              backend device index, default 0\n";
}

std::string require_value(int & i, const int argc, char ** argv, const std::string & flag) {
    if (i + 1 >= argc) {
        throw std::runtime_error("missing value for " + flag);
    }
    return argv[++i];
}

template <typename T>
std::vector<T> read_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open input file: " + path);
    }
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < 0 || size % static_cast<std::streamoff>(sizeof(T)) != 0) {
        throw std::runtime_error("input file element size mismatch: " + path);
    }
    in.seekg(0, std::ios::beg);
    std::vector<T> values(static_cast<size_t>(size) / sizeof(T));
    if (!values.empty()) {
        in.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(size));
        if (!in) {
            throw std::runtime_error("failed to read input file: " + path);
        }
    }
    return values;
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

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string distribution_path;
    std::string noise_path;
    std::string out_prefix;
    int64_t frames = 0;
    dots_tts::RuntimeOptions options;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                usage();
                return 0;
            } else if (arg == "--model") {
                model_path = require_value(i, argc, argv, arg);
            } else if (arg == "--distribution") {
                distribution_path = require_value(i, argc, argv, arg);
            } else if (arg == "--noise") {
                noise_path = require_value(i, argc, argv, arg);
            } else if (arg == "--frames") {
                frames = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--out-prefix") {
                out_prefix = require_value(i, argc, argv, arg);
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
        if (model_path.empty() || distribution_path.empty() || noise_path.empty() || out_prefix.empty() || frames <= 0) {
            usage();
            return 2;
        }

        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const std::vector<float> distribution = read_file<float>(distribution_path);
        const std::vector<float> noise = read_file<float>(noise_path);
        const dots_tts::PromptLatentsDebugOutput out =
            dots_tts::debug::sample_prompt_latents_from_distribution(runtime, distribution, noise, frames);
        write_file<float>(out_prefix + ".prompt_patches.f32", out.prompt_patches);
        write_file<float>(out_prefix + ".prompt_latents.f32", out.prompt_latents);
        std::vector<int64_t> meta{out.patch_count, out.latent_frames};
        write_file<int64_t>(out_prefix + ".meta.i64", meta);
        std::cerr << "wrote prompt latent sampling fixture output\n"
                  << "  frames: " << frames << "\n"
                  << "  patch_count: " << out.patch_count << "\n"
                  << "  latent_frames: " << out.latent_frames << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-prompt-latent-sampling-fixture: " << ex.what() << "\n";
        return 1;
    }
}

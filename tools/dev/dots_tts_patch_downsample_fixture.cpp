#include "dots_tts_debug.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void usage() {
    std::cerr
        << "usage: dots-tts-patch-downsample-fixture --model PATH --latent-patch IN.f32 "
        << "--conv-tail IN.f32 --out-prefix PREFIX [options]\n"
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
    std::string latent_patch_path;
    std::string conv_tail_path;
    std::string out_prefix;
    dots_tts::RuntimeOptions options;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                usage();
                return 0;
            } else if (arg == "--model") {
                model_path = require_value(i, argc, argv, arg);
            } else if (arg == "--latent-patch") {
                latent_patch_path = require_value(i, argc, argv, arg);
            } else if (arg == "--conv-tail") {
                conv_tail_path = require_value(i, argc, argv, arg);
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
        if (model_path.empty() || latent_patch_path.empty() || conv_tail_path.empty() || out_prefix.empty()) {
            usage();
            return 2;
        }

        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const dots_tts::PatchEncoderDownsampleDebugOutput out = dots_tts::debug::patch_encoder_downsample(
            runtime,
            read_file<float>(latent_patch_path),
            read_file<float>(conv_tail_path));
        write_file<float>(out_prefix + ".step_inputs.f32", out.step_inputs);
        write_file<float>(out_prefix + ".new_conv_tail.f32", out.new_conv_tail);
        std::cerr << "wrote PatchEncoder downsample fixture output\n"
                  << "  step_input_values: " << out.step_inputs.size() << "\n"
                  << "  conv_tail_values: " << out.new_conv_tail.size() << "\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "dots-tts-patch-downsample-fixture: " << e.what() << "\n";
        return 1;
    }
}

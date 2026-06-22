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
        << "usage: dots-tts-patch-fixed-cache-fixture --model PATH --latent-patch IN.f32 --conv-tail IN.f32 "
        << "--positions IN.i32 --past-prefix PREFIX --layer-count N --active-n-past N --max-n-past N "
        << "--out-prefix PREFIX [options]\n"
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
    std::string positions_path;
    std::string past_prefix;
    std::string out_prefix;
    int layer_count = 0;
    int64_t active_n_past = 0;
    int64_t max_n_past = 0;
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
            } else if (arg == "--positions") {
                positions_path = require_value(i, argc, argv, arg);
            } else if (arg == "--past-prefix") {
                past_prefix = require_value(i, argc, argv, arg);
            } else if (arg == "--layer-count") {
                layer_count = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--active-n-past") {
                active_n_past = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--max-n-past") {
                max_n_past = std::stoll(require_value(i, argc, argv, arg));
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

        if (model_path.empty() || latent_patch_path.empty() || conv_tail_path.empty() || positions_path.empty()
            || past_prefix.empty() || out_prefix.empty() || layer_count <= 0 || active_n_past < 0 || max_n_past <= 0) {
            usage();
            return 2;
        }

        std::vector<std::vector<float>> past_keys;
        std::vector<std::vector<float>> past_values;
        past_keys.reserve(static_cast<size_t>(layer_count));
        past_values.reserve(static_cast<size_t>(layer_count));
        for (int i = 0; i < layer_count; ++i) {
            const std::string suffix = std::to_string(i);
            past_keys.push_back(read_file<float>(past_prefix + ".key." + suffix + ".f32"));
            past_values.push_back(read_file<float>(past_prefix + ".value." + suffix + ".f32"));
        }

        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const dots_tts::PatchEncoderFixedCacheDebugOutput out = dots_tts::debug::patch_encoder_fixed_cache(runtime, 
            read_file<float>(latent_patch_path),
            read_file<float>(conv_tail_path),
            read_file<int32_t>(positions_path),
            past_keys,
            past_values,
            active_n_past,
            max_n_past);
        write_file<float>(out_prefix + ".embedding.f32", out.embedding);
        write_file<float>(out_prefix + ".new_conv_tail.f32", out.new_conv_tail);
        for (size_t i = 0; i < out.current_keys.size(); ++i) {
            const std::string suffix = std::to_string(i);
            write_file<float>(out_prefix + ".current_key." + suffix + ".f32", out.current_keys[i]);
            write_file<float>(out_prefix + ".current_value." + suffix + ".f32", out.current_values[i]);
        }
        std::cerr << "wrote PatchEncoder fixed-cache fixture output\n"
                  << "  active_n_past: " << active_n_past << "\n"
                  << "  max_n_past: " << max_n_past << "\n"
                  << "  embedding_values: " << out.embedding.size() << "\n"
                  << "  conv_tail_values: " << out.new_conv_tail.size() << "\n"
                  << "  layer_count: " << out.current_keys.size() << "\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "dots-tts-patch-fixed-cache-fixture: " << e.what() << "\n";
        return 1;
    }
}

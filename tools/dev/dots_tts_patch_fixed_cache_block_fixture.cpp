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
        << "usage: dots-tts-patch-fixed-cache-block-fixture --model PATH --hidden IN.f32 --positions IN.i32 "
        << "--past-key IN.f32 --past-value IN.f32 --active-n-past N --max-n-past N --out-prefix PREFIX [options]\n"
        << "\n"
        << "options:\n"
        << "  --block-index N         PatchEncoder block index, default 0\n"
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
    std::string hidden_path;
    std::string positions_path;
    std::string past_key_path;
    std::string past_value_path;
    std::string out_prefix;
    int block_index = 0;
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
            } else if (arg == "--hidden") {
                hidden_path = require_value(i, argc, argv, arg);
            } else if (arg == "--positions") {
                positions_path = require_value(i, argc, argv, arg);
            } else if (arg == "--past-key") {
                past_key_path = require_value(i, argc, argv, arg);
            } else if (arg == "--past-value") {
                past_value_path = require_value(i, argc, argv, arg);
            } else if (arg == "--active-n-past") {
                active_n_past = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--max-n-past") {
                max_n_past = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--out-prefix") {
                out_prefix = require_value(i, argc, argv, arg);
            } else if (arg == "--block-index") {
                block_index = std::stoi(require_value(i, argc, argv, arg));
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

        if (model_path.empty() || hidden_path.empty() || positions_path.empty() || past_key_path.empty()
            || past_value_path.empty() || out_prefix.empty() || active_n_past < 0 || max_n_past <= 0) {
            usage();
            return 2;
        }

        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const dots_tts::PatchEncoderBlockDebugOutput out = dots_tts::debug::patch_encoder_fixed_cache_block(
            runtime,
            block_index,
            read_file<float>(hidden_path),
            read_file<int32_t>(positions_path),
            read_file<float>(past_key_path),
            read_file<float>(past_value_path),
            active_n_past,
            max_n_past);
        write_file<float>(out_prefix + ".block_out.f32", out.block_out);
        write_file<float>(out_prefix + ".current_key.f32", out.current_key);
        write_file<float>(out_prefix + ".current_value.f32", out.current_value);
        std::cerr << "wrote PatchEncoder fixed-cache block fixture output\n"
                  << "  block_index: " << block_index << "\n"
                  << "  active_n_past: " << active_n_past << "\n"
                  << "  max_n_past: " << max_n_past << "\n"
                  << "  block_out_values: " << out.block_out.size() << "\n"
                  << "  current_key_values: " << out.current_key.size() << "\n"
                  << "  current_value_values: " << out.current_value.size() << "\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "dots-tts-patch-fixed-cache-block-fixture: " << e.what() << "\n";
        return 1;
    }
}

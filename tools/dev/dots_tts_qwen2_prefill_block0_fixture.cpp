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
        << "usage: dots-tts-qwen2-prefill-block0-fixture --model PATH --hidden IN.f32 --positions IN.i32 "
        << "--seq-len N --out-prefix PREFIX [options]\n"
        << "\n"
        << "options:\n"
        << "  --block-index N         Qwen2 block index, default 0\n"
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
    std::string out_prefix;
    int block_index = 0;
    int64_t seq_len = 0;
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
            } else if (arg == "--seq-len") {
                seq_len = std::stoll(require_value(i, argc, argv, arg));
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

        if (model_path.empty() || hidden_path.empty() || positions_path.empty() || out_prefix.empty() || seq_len <= 0) {
            usage();
            return 2;
        }

        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const std::vector<float> hidden = read_file<float>(hidden_path);
        const std::vector<int32_t> positions = read_file<int32_t>(positions_path);
        const dots_tts::Qwen2BlockDebugOutput out =
            dots_tts::debug::qwen2_prefill_block(runtime, block_index, hidden, positions, seq_len);
        write_file<float>(out_prefix + ".block_out.f32", out.block_out);
        write_file<float>(out_prefix + ".current_key.f32", out.current_key);
        write_file<float>(out_prefix + ".current_value.f32", out.current_value);
        std::cerr << "wrote Qwen2 prefill block0 fixture output\n"
                  << "  block_index: " << block_index << "\n"
                  << "  seq_len: " << seq_len << "\n"
                  << "  block_out_values: " << out.block_out.size() << "\n"
                  << "  current_key_values: " << out.current_key.size() << "\n"
                  << "  current_value_values: " << out.current_value.size() << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-qwen2-prefill-block0-fixture: " << ex.what() << "\n";
        return 1;
    }
}

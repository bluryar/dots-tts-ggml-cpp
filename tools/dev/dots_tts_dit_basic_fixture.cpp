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
        << "usage: dots-tts-dit-basic-fixture --model PATH --kind time|input|final "
        << "--input IN.f32 --seq-len N --out OUT.f32 [options]\n"
        << "\n"
        << "options:\n"
        << "  --time-embed PATH       F32 time embedding input for --kind final\n"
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
    std::string kind;
    std::string input_path;
    std::string time_embed_path;
    std::string out_path;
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
            } else if (arg == "--kind") {
                kind = require_value(i, argc, argv, arg);
            } else if (arg == "--input") {
                input_path = require_value(i, argc, argv, arg);
            } else if (arg == "--time-embed") {
                time_embed_path = require_value(i, argc, argv, arg);
            } else if (arg == "--seq-len") {
                seq_len = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--out") {
                out_path = require_value(i, argc, argv, arg);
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
        if (model_path.empty() || kind.empty() || input_path.empty() || out_path.empty() || seq_len <= 0) {
            usage();
            return 2;
        }
        if (kind == "final" && time_embed_path.empty()) {
            throw std::runtime_error("--kind final requires --time-embed");
        }

        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const std::vector<float> input = read_file<float>(input_path);
        std::vector<float> output;
        if (kind == "time") {
            output = dots_tts::debug::dit_time_embedding(runtime, input, seq_len);
        } else if (kind == "input") {
            output = dots_tts::debug::dit_input_layer(runtime, input, seq_len);
        } else if (kind == "final") {
            const std::vector<float> time_embed = read_file<float>(time_embed_path);
            output = dots_tts::debug::dit_final_layer(runtime, input, time_embed, seq_len);
        } else {
            throw std::runtime_error("unknown DiT basic kind: " + kind);
        }
        write_file<float>(out_path, output);
        std::cerr << "wrote DiT basic fixture output\n"
                  << "  kind: " << kind << "\n"
                  << "  seq_len: " << seq_len << "\n"
                  << "  input_values: " << input.size() << "\n"
                  << "  output_values: " << output.size() << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-dit-basic-fixture: " << ex.what() << "\n";
        return 1;
    }
}

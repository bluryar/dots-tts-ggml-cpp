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
        << "usage: dots-tts-qwen2-prefill-fixture --model PATH --token-ids IN.i32 --positions IN.i32 "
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
    std::string token_ids_path;
    std::string positions_path;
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
            } else if (arg == "--token-ids") {
                token_ids_path = require_value(i, argc, argv, arg);
            } else if (arg == "--positions") {
                positions_path = require_value(i, argc, argv, arg);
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

        if (model_path.empty() || token_ids_path.empty() || positions_path.empty() || out_prefix.empty()) {
            usage();
            return 2;
        }

        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const std::vector<int32_t> token_ids = read_file<int32_t>(token_ids_path);
        const std::vector<int32_t> positions = read_file<int32_t>(positions_path);
        const dots_tts::Qwen2PrefillDebugOutput out = dots_tts::debug::qwen2_prefill(runtime, token_ids, positions);
        write_file<float>(out_prefix + ".inputs_embeds.f32", out.inputs_embeds);
        write_file<float>(out_prefix + ".final_hidden.f32", out.final_hidden);
        write_file<float>(out_prefix + ".logits.f32", out.logits);
        for (size_t i = 0; i < out.layer_keys.size(); ++i) {
            const std::string suffix = std::to_string(i);
            write_file<float>(out_prefix + ".key." + suffix + ".f32", out.layer_keys[i]);
            write_file<float>(out_prefix + ".value." + suffix + ".f32", out.layer_values[i]);
        }
        std::cerr << "wrote Qwen2 prefill fixture output\n"
                  << "  token_count: " << token_ids.size() << "\n"
                  << "  inputs_embeds_values: " << out.inputs_embeds.size() << "\n"
                  << "  final_hidden_values: " << out.final_hidden.size() << "\n"
                  << "  logit_values: " << out.logits.size() << "\n"
                  << "  layer_count: " << out.layer_keys.size() << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-qwen2-prefill-fixture: " << ex.what() << "\n";
        return 1;
    }
}

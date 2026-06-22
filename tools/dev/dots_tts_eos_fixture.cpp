#include "dots_tts_debug.h"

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
    std::string out_prefix;
    int64_t seq_len = 0;
    float eos_threshold = 0.8f;
    bool end_flag = false;
    dots_tts::RuntimeOptions options;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--model") {
                model_path = require_value(i, argc, argv, arg);
            } else if (arg == "--hidden") {
                hidden_path = require_value(i, argc, argv, arg);
            } else if (arg == "--seq-len") {
                seq_len = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--eos-threshold") {
                eos_threshold = std::stof(require_value(i, argc, argv, arg));
            } else if (arg == "--end-flag") {
                end_flag = true;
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
        if (model_path.empty() || hidden_path.empty() || out_prefix.empty() || seq_len <= 0) {
            throw std::runtime_error("missing required arguments");
        }
        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const dots_tts::EosPredictionDebugOutput result = dots_tts::debug::should_stop_after_current_audio(runtime, 
            read_file<float>(hidden_path),
            seq_len,
            eos_threshold,
            end_flag);
        write_file<float>(out_prefix + ".logits.f32", result.logits);
        write_file<float>(out_prefix + ".probabilities.f32", result.probabilities);
        write_file<uint8_t>(out_prefix + ".stop.u8", std::vector<uint8_t>{static_cast<uint8_t>(result.stop ? 1 : 0)});
        std::cerr << "wrote EOS fixture output\n"
                  << "  seq_len: " << seq_len << "\n"
                  << "  stop: " << (result.stop ? "true" : "false") << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-eos-fixture: " << ex.what() << "\n";
        return 1;
    }
}

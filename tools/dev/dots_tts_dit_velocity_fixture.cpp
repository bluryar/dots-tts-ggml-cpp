#include "dots_tts_debug.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string require_value(int & i, int argc, char ** argv, const std::string & flag) {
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
    }
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string sequence_path;
    std::string time_hidden_path;
    std::string positions_path;
    std::string attention_mask_path;
    std::string global_condition_path;
    std::string out_path;
    int64_t seq_len = 0;
    dots_tts::RuntimeOptions options;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--model") {
                model_path = require_value(i, argc, argv, arg);
            } else if (arg == "--sequence") {
                sequence_path = require_value(i, argc, argv, arg);
            } else if (arg == "--time-hidden") {
                time_hidden_path = require_value(i, argc, argv, arg);
            } else if (arg == "--positions") {
                positions_path = require_value(i, argc, argv, arg);
            } else if (arg == "--attention-mask") {
                attention_mask_path = require_value(i, argc, argv, arg);
            } else if (arg == "--global-condition") {
                global_condition_path = require_value(i, argc, argv, arg);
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
        if (model_path.empty() || sequence_path.empty() || time_hidden_path.empty() ||
            positions_path.empty() || out_path.empty() || seq_len <= 0) {
            throw std::runtime_error("missing required arguments");
        }
        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const std::vector<float> sequence = read_file<float>(sequence_path);
        const std::vector<float> time_hidden = read_file<float>(time_hidden_path);
        const std::vector<int32_t> positions = read_file<int32_t>(positions_path);
        const std::vector<float> attention_mask =
            attention_mask_path.empty() ? std::vector<float>{} : read_file<float>(attention_mask_path);
        const std::vector<float> global_condition =
            global_condition_path.empty() ? std::vector<float>{} : read_file<float>(global_condition_path);
        const std::vector<float> velocity =
            dots_tts::debug::dit_velocity(runtime, sequence, time_hidden, positions, seq_len, attention_mask, global_condition);
        write_file<float>(out_path, velocity);
        std::cerr << "wrote DiT velocity fixture output\n"
                  << "  seq_len: " << seq_len << "\n"
                  << "  sequence_values: " << sequence.size() << "\n"
                  << "  attention_mask_values: " << attention_mask.size() << "\n"
                  << "  global_condition_values: " << global_condition.size() << "\n"
                  << "  output_values: " << velocity.size() << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-dit-velocity-fixture: " << ex.what() << "\n";
        return 1;
    }
}

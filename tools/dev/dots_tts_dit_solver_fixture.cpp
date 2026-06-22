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
    std::string z0_path;
    std::string input_sequence_path;
    std::string cfg_sequence_path;
    std::string time_hiddens_path;
    std::string positions_path;
    std::string attention_mask_path;
    std::string global_condition_path;
    std::string out_prefix;
    int64_t seq_len = 0;
    int64_t step_count = 0;
    float guidance_scale = 1.0f;
    dots_tts::RuntimeOptions options;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--model") {
                model_path = require_value(i, argc, argv, arg);
            } else if (arg == "--z0") {
                z0_path = require_value(i, argc, argv, arg);
            } else if (arg == "--input-sequence") {
                input_sequence_path = require_value(i, argc, argv, arg);
            } else if (arg == "--cfg-sequence") {
                cfg_sequence_path = require_value(i, argc, argv, arg);
            } else if (arg == "--time-hiddens") {
                time_hiddens_path = require_value(i, argc, argv, arg);
            } else if (arg == "--positions") {
                positions_path = require_value(i, argc, argv, arg);
            } else if (arg == "--attention-mask") {
                attention_mask_path = require_value(i, argc, argv, arg);
            } else if (arg == "--global-condition") {
                global_condition_path = require_value(i, argc, argv, arg);
            } else if (arg == "--seq-len") {
                seq_len = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--steps") {
                step_count = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--guidance-scale") {
                guidance_scale = std::stof(require_value(i, argc, argv, arg));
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
        if (model_path.empty() || z0_path.empty() || input_sequence_path.empty() ||
            cfg_sequence_path.empty() || time_hiddens_path.empty() || positions_path.empty() ||
            out_prefix.empty() || seq_len <= 0 || step_count <= 0) {
            throw std::runtime_error("missing required arguments");
        }

        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const std::vector<float> z0 = read_file<float>(z0_path);
        const std::vector<float> input_sequence = read_file<float>(input_sequence_path);
        const std::vector<float> cfg_sequence = read_file<float>(cfg_sequence_path);
        const std::vector<float> time_hiddens = read_file<float>(time_hiddens_path);
        const std::vector<int32_t> positions = read_file<int32_t>(positions_path);
        const std::vector<float> attention_mask =
            attention_mask_path.empty() ? std::vector<float>{} : read_file<float>(attention_mask_path);
        const std::vector<float> global_condition =
            global_condition_path.empty() ? std::vector<float>{} : read_file<float>(global_condition_path);

        const dots_tts::DiTSolverDebugOutput result = dots_tts::debug::run_dit_euler_solver(runtime, 
            z0,
            input_sequence,
            cfg_sequence,
            time_hiddens,
            positions,
            seq_len,
            step_count,
            guidance_scale,
            attention_mask,
            global_condition);
        write_file<float>(out_prefix + ".final_z.f32", result.final_z);
        for (size_t i = 0; i < result.velocities.size(); ++i) {
            const std::string index = std::to_string(i);
            write_file<float>(out_prefix + ".velocity." + index + ".f32", result.velocities[i]);
            write_file<float>(out_prefix + ".z_after." + index + ".f32", result.z_after[i]);
            write_file<float>(out_prefix + ".z_projected." + index + ".f32", result.z_projected[i]);
        }
        std::cerr << "wrote DiT solver fixture output\n"
                  << "  seq_len: " << seq_len << "\n"
                  << "  steps: " << step_count << "\n"
                  << "  final_z_values: " << result.final_z.size() << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-dit-solver-fixture: " << ex.what() << "\n";
        return 1;
    }
}

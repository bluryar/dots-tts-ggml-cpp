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
    std::string token_ids_path;
    std::string positions_path;
    std::string z0_path;
    std::string time_hiddens_path;
    std::string global_condition_path;
    std::string out_prefix;
    int64_t max_audio_patches = 1;
    float guidance_scale = 1.0f;
    bool optimized = false;
    dots_tts::RuntimeOptions options;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--model") {
                model_path = require_value(i, argc, argv, arg);
            } else if (arg == "--token-ids") {
                token_ids_path = require_value(i, argc, argv, arg);
            } else if (arg == "--positions") {
                positions_path = require_value(i, argc, argv, arg);
            } else if (arg == "--z0") {
                z0_path = require_value(i, argc, argv, arg);
            } else if (arg == "--time-hiddens") {
                time_hiddens_path = require_value(i, argc, argv, arg);
            } else if (arg == "--global-condition") {
                global_condition_path = require_value(i, argc, argv, arg);
            } else if (arg == "--guidance-scale") {
                guidance_scale = std::stof(require_value(i, argc, argv, arg));
            } else if (arg == "--max-audio-patches") {
                max_audio_patches = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--optimized") {
                optimized = true;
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
        if (model_path.empty() || token_ids_path.empty() || positions_path.empty() ||
            z0_path.empty() || time_hiddens_path.empty() || out_prefix.empty()) {
            throw std::runtime_error("missing required arguments");
        }

        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const std::vector<float> global_condition =
            global_condition_path.empty() ? std::vector<float>{} : read_file<float>(global_condition_path);
        const dots_tts::ScheduledLatentDebugOutput result = dots_tts::debug::prefill_and_generate_latent(runtime, 
            read_file<int32_t>(token_ids_path),
            read_file<int32_t>(positions_path),
            read_file<float>(z0_path),
            read_file<float>(time_hiddens_path),
            guidance_scale,
            max_audio_patches,
            optimized,
            global_condition);

        write_file<float>(out_prefix + ".prefill_hidden.f32", result.prefill.final_hidden);
        write_file<float>(out_prefix + ".prefill_logits.f32", result.prefill.logits);
        write_file<float>(out_prefix + ".projected_hidden.f32", result.projected_hidden);
        write_file<float>(out_prefix + ".null_projected_hidden.f32", result.null_projected_hidden);
        write_file<float>(out_prefix + ".fm_input_sequence.f32", result.decode_inputs.input_sequence);
        write_file<float>(out_prefix + ".fm_cfg_sequence.f32", result.decode_inputs.cfg_sequence);
        write_file<uint8_t>(out_prefix + ".fm_attention_mask.u8", result.decode_inputs.attention_mask);
        write_file<int32_t>(out_prefix + ".fm_positions.i32", result.decode_inputs.positions);
        write_file<float>(out_prefix + ".audio_patch_normalized.f32", result.solver.final_z);
        write_file<float>(out_prefix + ".audio_patch_denormalized.f32", result.audio_patch_denormalized);
        for (size_t i = 0; i < result.solver.velocities.size(); ++i) {
            const std::string suffix = std::to_string(i);
            write_file<float>(out_prefix + ".velocity." + suffix + ".f32", result.solver.velocities[i]);
            write_file<float>(out_prefix + ".z_after." + suffix + ".f32", result.solver.z_after[i]);
            write_file<float>(out_prefix + ".z_projected." + suffix + ".f32", result.solver.z_projected[i]);
        }
        write_file<float>(out_prefix + ".patch_embedding.f32", result.patch_step.embedding);
        write_file<float>(out_prefix + ".patch_conv_tail.f32", result.patch_step.new_conv_tail);
        write_file<float>(out_prefix + ".feedback_hidden.f32", result.feedback_step.final_hidden);
        write_file<float>(out_prefix + ".feedback_logits.f32", result.feedback_step.logits);
        for (size_t i = 0; i < result.final_state.patch_state.layer_keys.size(); ++i) {
            const std::string suffix = std::to_string(i);
            write_file<float>(out_prefix + ".patch_cache_key." + suffix + ".f32", result.final_state.patch_state.layer_keys[i]);
            write_file<float>(out_prefix + ".patch_cache_value." + suffix + ".f32", result.final_state.patch_state.layer_values[i]);
        }
        for (size_t i = 0; i < result.final_state.llm_state.llm_state.layer_keys.size(); ++i) {
            const std::string suffix = std::to_string(i);
            write_file<float>(out_prefix + ".llm_cache_key." + suffix + ".f32", result.final_state.llm_state.llm_state.layer_keys[i]);
            write_file<float>(out_prefix + ".llm_cache_value." + suffix + ".f32", result.final_state.llm_state.llm_state.layer_values[i]);
        }
        std::cerr << "wrote scheduler latent fixture output\n"
                  << "  prefill_tokens: " << read_file<int32_t>(token_ids_path).size() << "\n"
                  << "  fm_total_len: " << result.decode_inputs.total_len << "\n"
                  << "  patch_seq_len: " << result.final_state.patch_state.seq_len << "\n"
                  << "  llm_position: " << result.final_state.llm_state.position << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-scheduler-latent-fixture: " << ex.what() << "\n";
        return 1;
    }
}

#include "dots_tts_debug.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <set>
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
    if (!in) throw std::runtime_error("failed to open input file: " + path);
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < 0 || size % static_cast<std::streamoff>(sizeof(T)) != 0) {
        throw std::runtime_error("input file element size mismatch: " + path);
    }
    in.seekg(0, std::ios::beg);
    std::vector<T> values(static_cast<size_t>(size) / sizeof(T));
    if (!values.empty()) {
        in.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(size));
        if (!in) throw std::runtime_error("failed to read input file: " + path);
    }
    return values;
}

template <typename T>
void write_file(const std::string & path, const std::vector<T> & values) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("failed to open output file: " + path);
    if (!values.empty()) {
        out.write(reinterpret_cast<const char *>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(T)));
        if (!out) throw std::runtime_error("failed to write output file: " + path);
    }
}

std::vector<float> patch_tail_latents(
    const std::vector<float> & sequence,
    const std::vector<float> & z_projected,
    int64_t total_len) {
    if (total_len <= 0) {
        throw std::runtime_error("invalid total_len while patching DiT debug sequence");
    }
    if (sequence.size() % static_cast<size_t>(total_len) != 0) {
        throw std::runtime_error("DiT debug sequence size is not divisible by total_len");
    }
    const size_t input_dim = sequence.size() / static_cast<size_t>(total_len);
    if (input_dim == 0 || z_projected.empty() || z_projected.size() % input_dim != 0) {
        throw std::runtime_error("DiT debug z_projected size is incompatible with sequence input_dim");
    }
    const size_t patch_size = z_projected.size() / input_dim;
    if (patch_size > static_cast<size_t>(total_len)) {
        throw std::runtime_error("DiT debug z_projected patch_size exceeds total_len");
    }
    std::vector<float> patched = sequence;
    const size_t latent_start = (static_cast<size_t>(total_len) - patch_size) * input_dim;
    std::copy(z_projected.begin(), z_projected.end(), patched.begin() + static_cast<ptrdiff_t>(latent_start));
    return patched;
}

void write_selected_layers(
    const std::string & prefix,
    const std::vector<std::vector<float>> & layers) {
    if (layers.empty()) {
        return;
    }
    std::set<size_t> selected{0, layers.size() - 1};
    if (layers.size() > 1) {
        selected.insert(1);
    }
    for (const size_t index : selected) {
        const std::string suffix = std::to_string(index);
        write_file<float>(prefix + "." + suffix + ".f32", layers[index]);
    }
}

void usage() {
    std::cerr
        << "usage: dots-tts-prompt-streaming-fixture --model PATH --schedule IDS.i32 --audio-ids IDS.i32 "
        << "--prompt-patches IN.f32 --prompt-latents IN.f32 --prompt-patch-count N "
        << "--z0-patches IN.f32 --time-hiddens IN.f32 --payload OUT.f32 --meta OUT.i64 [options]\n"
        << "       optional: --debug-prefix PATH writes debug slices as PATH.* files\n"
        << "                 --debug-audio-index N selects the audio event for debug slices, default 0\n";
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string schedule_path;
    std::string audio_ids_path;
    std::string prompt_patches_path;
    std::string prompt_latents_path;
    std::string z0_patches_path;
    std::string time_hiddens_path;
    std::string payload_path;
    std::string meta_path;
    std::string debug_prefix;
    int64_t debug_audio_index = 0;
    int64_t prompt_patch_count = 0;
    int64_t max_audio_patch_count = 0;
    float guidance_scale = 1.0f;
    float eos_threshold = 0.8f;
    dots_tts::RuntimeOptions options;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                usage();
                return 0;
            } else if (arg == "--model") {
                model_path = require_value(i, argc, argv, arg);
            } else if (arg == "--schedule") {
                schedule_path = require_value(i, argc, argv, arg);
            } else if (arg == "--audio-ids") {
                audio_ids_path = require_value(i, argc, argv, arg);
            } else if (arg == "--prompt-patches") {
                prompt_patches_path = require_value(i, argc, argv, arg);
            } else if (arg == "--prompt-latents") {
                prompt_latents_path = require_value(i, argc, argv, arg);
            } else if (arg == "--prompt-patch-count") {
                prompt_patch_count = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--z0-patches") {
                z0_patches_path = require_value(i, argc, argv, arg);
            } else if (arg == "--time-hiddens") {
                time_hiddens_path = require_value(i, argc, argv, arg);
            } else if (arg == "--guidance-scale") {
                guidance_scale = std::stof(require_value(i, argc, argv, arg));
            } else if (arg == "--eos-threshold") {
                eos_threshold = std::stof(require_value(i, argc, argv, arg));
            } else if (arg == "--max-audio-patch-count") {
                max_audio_patch_count = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--payload") {
                payload_path = require_value(i, argc, argv, arg);
            } else if (arg == "--meta") {
                meta_path = require_value(i, argc, argv, arg);
            } else if (arg == "--debug-prefix") {
                debug_prefix = require_value(i, argc, argv, arg);
            } else if (arg == "--debug-audio-index") {
                debug_audio_index = std::stoll(require_value(i, argc, argv, arg));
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
        if (model_path.empty() || schedule_path.empty() || audio_ids_path.empty() ||
            prompt_patches_path.empty() || prompt_latents_path.empty() ||
            z0_patches_path.empty() || time_hiddens_path.empty() ||
            payload_path.empty() || meta_path.empty() || prompt_patch_count <= 0) {
            usage();
            return 2;
        }

        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const dots_tts::StreamingScheduleDebugOutput result =
            dots_tts::debug::run_prompt_prefilled_streaming_schedule(runtime, 
                read_file<int32_t>(schedule_path),
                read_file<int32_t>(audio_ids_path),
                read_file<float>(prompt_patches_path),
                read_file<float>(prompt_latents_path),
                prompt_patch_count,
                read_file<float>(z0_patches_path),
                read_file<float>(time_hiddens_path),
                guidance_scale,
                eos_threshold,
                max_audio_patch_count);

        std::vector<float> payload;
        int64_t drop_remaining = result.dropped_regenerated_prompt_patch_count;
        for (const auto & event : result.events) {
            if (event.kind != "audio") continue;
            if (drop_remaining > 0) {
                drop_remaining -= 1;
                continue;
            }
            const auto & patch = event.audio.latent_step.audio_patch_denormalized;
            payload.insert(payload.end(), patch.begin(), patch.end());
        }
        write_file<float>(payload_path, payload);
        write_file<int64_t>(
            meta_path,
            {
                result.emitted_audio_patch_count,
                result.payload_audio_patch_count,
                result.dropped_regenerated_prompt_patch_count,
                result.final_state.llm_state.position,
                result.final_state.patch_state.seq_len,
                static_cast<int64_t>(result.events.size()),
            });
        if (!debug_prefix.empty()) {
            const dots_tts::StreamingScheduleEventDebugOutput * selected_audio = nullptr;
            for (const auto & event : result.events) {
                if (event.kind == "audio") {
                    if (event.audio.audio_index == debug_audio_index) {
                        selected_audio = &event;
                        break;
                    }
                }
            }
            if (selected_audio == nullptr) {
                throw std::runtime_error("debug-prefix requested but selected audio event was not found");
            }
            const auto & step = selected_audio->audio.latent_step;
            write_file<float>(debug_prefix + ".decode_input_sequence.f32", step.decode_inputs.input_sequence);
            write_file<float>(debug_prefix + ".decode_cfg_sequence.f32", step.decode_inputs.cfg_sequence);
            std::vector<float> attention_mask(step.decode_inputs.attention_mask.begin(), step.decode_inputs.attention_mask.end());
            write_file<float>(debug_prefix + ".decode_attention_mask.f32", attention_mask);
            write_file<int32_t>(debug_prefix + ".decode_positions.i32", step.decode_inputs.positions);
            if (!step.solver.velocities.empty()) {
                write_file<float>(debug_prefix + ".velocity0.f32", step.solver.velocities.front());
            }
            if (!step.solver.conditioned_velocities.empty()) {
                write_file<float>(debug_prefix + ".velocity_c0.f32", step.solver.conditioned_velocities.front());
            }
            if (!step.solver.unconditioned_velocities.empty()) {
                write_file<float>(debug_prefix + ".velocity_u0.f32", step.solver.unconditioned_velocities.front());
            }
            if (!step.solver.z_projected.empty()) {
                write_file<float>(debug_prefix + ".z_projected0.f32", step.solver.z_projected.front());
                write_file<float>(
                    debug_prefix + ".conditioned_sequence0.f32",
                    patch_tail_latents(
                        step.decode_inputs.input_sequence,
                        step.solver.z_projected.front(),
                        step.decode_inputs.total_len));
                write_file<float>(
                    debug_prefix + ".unconditioned_sequence0.f32",
                    patch_tail_latents(
                        step.decode_inputs.cfg_sequence,
                        step.solver.z_projected.front(),
                        step.decode_inputs.total_len));
            }
            if (!step.solver.z_after.empty()) {
                write_file<float>(debug_prefix + ".z_after0.f32", step.solver.z_after.front());
            }
            write_file<float>(debug_prefix + ".final_z.f32", step.solver.final_z);
            write_file<float>(debug_prefix + ".audio_patch_denormalized.f32", step.audio_patch_denormalized);
            write_file<float>(debug_prefix + ".history_projected.f32", step.history_projected);
            write_file<float>(debug_prefix + ".appended_projected_hidden.f32", step.appended_projected_hidden);
            write_file<float>(debug_prefix + ".appended_null_projected_hidden.f32", step.appended_null_projected_hidden);
            write_file<float>(debug_prefix + ".patch_embedding.f32", step.patch_step.embedding);
            write_file<float>(debug_prefix + ".feedback_hidden.f32", step.feedback_step.final_hidden);
            write_selected_layers(debug_prefix + ".llm_cache_key", step.state_after_step.llm_state.llm_state.layer_keys);
            write_selected_layers(debug_prefix + ".llm_cache_value", step.state_after_step.llm_state.llm_state.layer_values);
            const size_t logits_count = std::min<size_t>(step.feedback_step.logits.size(), 4096);
            write_file<float>(
                debug_prefix + ".feedback_logits_head.f32",
                std::vector<float>(step.feedback_step.logits.begin(), step.feedback_step.logits.begin() + static_cast<ptrdiff_t>(logits_count)));
            write_file<int64_t>(
                debug_prefix + ".debug_meta.i64",
                {
                    step.decode_inputs.seq_len,
                    step.decode_inputs.total_len,
                    step.decode_inputs.history_bucket_capacity,
                    static_cast<int64_t>(step.solver.velocities.size()),
                    static_cast<int64_t>(step.solver.z_after.size()),
                    static_cast<int64_t>(logits_count),
                    selected_audio->audio.schedule_position,
                    selected_audio->audio.audio_index,
                });
        }
        std::cerr << "wrote prompt streaming fixture output\n"
                  << "  emitted_audio_patch_count: " << result.emitted_audio_patch_count << "\n"
                  << "  payload_audio_patch_count: " << result.payload_audio_patch_count << "\n"
                  << "  dropped_regenerated_prompt_patch_count: " << result.dropped_regenerated_prompt_patch_count << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-prompt-streaming-fixture: " << ex.what() << "\n";
        return 1;
    }
}

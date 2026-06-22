#include "dots_tts_debug.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sstream>
#include <vector>

namespace {

void usage() {
    std::cerr
        << "usage: dots-tts-patch-qwen2-feedback-fixture --model PATH --latent-patch IN.f32 "
        << "--patch-conv-tail IN.f32 --patch-positions IN.i32 --patch-past-prefix PREFIX --patch-layer-count N "
        << "--patch-active-n-past N --patch-max-n-past N --llm-positions IN.i32 --llm-past-prefix PREFIX "
        << "--llm-layer-count N --llm-active-n-past N --llm-max-n-past N --out-prefix PREFIX [options]\n"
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

std::vector<std::vector<float>> read_layer_files(const std::string & prefix, const std::string & kind, const int layer_count) {
    std::vector<std::vector<float>> values;
    values.reserve(static_cast<size_t>(layer_count));
    for (int i = 0; i < layer_count; ++i) {
        values.push_back(read_file<float>(prefix + "." + kind + "." + std::to_string(i) + ".f32"));
    }
    return values;
}

std::vector<std::string> split_csv(const std::string & value) {
    std::vector<std::string> out;
    std::stringstream ss(value);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(item);
        }
    }
    return out;
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string latent_patch_path;
    std::string patch_conv_tail_path;
    std::string patch_positions_path;
    std::string patch_past_prefix;
    std::string llm_positions_path;
    std::string llm_past_prefix;
    std::string out_prefix;
    std::string event_names_csv;
    std::string latent_patch_paths_csv;
    std::string token_ids_paths_csv;
    int patch_layer_count = 0;
    int llm_layer_count = 0;
    int64_t patch_active_n_past = 0;
    int64_t patch_max_n_past = 0;
    int64_t llm_active_n_past = 0;
    int64_t llm_max_n_past = 0;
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
            } else if (arg == "--patch-conv-tail") {
                patch_conv_tail_path = require_value(i, argc, argv, arg);
            } else if (arg == "--patch-positions") {
                patch_positions_path = require_value(i, argc, argv, arg);
            } else if (arg == "--patch-past-prefix") {
                patch_past_prefix = require_value(i, argc, argv, arg);
            } else if (arg == "--patch-layer-count") {
                patch_layer_count = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--patch-active-n-past") {
                patch_active_n_past = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--patch-max-n-past") {
                patch_max_n_past = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--llm-positions") {
                llm_positions_path = require_value(i, argc, argv, arg);
            } else if (arg == "--llm-past-prefix") {
                llm_past_prefix = require_value(i, argc, argv, arg);
            } else if (arg == "--llm-layer-count") {
                llm_layer_count = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--llm-active-n-past") {
                llm_active_n_past = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--llm-max-n-past") {
                llm_max_n_past = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--out-prefix") {
                out_prefix = require_value(i, argc, argv, arg);
            } else if (arg == "--event-names") {
                event_names_csv = require_value(i, argc, argv, arg);
            } else if (arg == "--latent-patches-list") {
                latent_patch_paths_csv = require_value(i, argc, argv, arg);
            } else if (arg == "--token-ids-list") {
                token_ids_paths_csv = require_value(i, argc, argv, arg);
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

        if (model_path.empty() || latent_patch_path.empty() || patch_conv_tail_path.empty()
            || patch_positions_path.empty() || patch_past_prefix.empty() || llm_positions_path.empty()
            || llm_past_prefix.empty() || out_prefix.empty() || patch_layer_count <= 0 || llm_layer_count <= 0
            || patch_active_n_past < 0 || patch_max_n_past <= 0 || llm_active_n_past <= 0 || llm_max_n_past <= 0) {
            const bool state_chain = !event_names_csv.empty();
            if (!state_chain) {
                usage();
                return 2;
            }
            if (model_path.empty() || out_prefix.empty() || patch_max_n_past <= 0 || llm_past_prefix.empty()
                || llm_layer_count <= 0 || llm_active_n_past <= 0 || llm_max_n_past <= 0) {
                usage();
                return 2;
            }
        }

        dots_tts::DotsTtsRuntime runtime(model_path, options);
        if (!event_names_csv.empty()) {
            const std::vector<std::string> event_names = split_csv(event_names_csv);
            const std::vector<std::string> latent_patch_paths = split_csv(latent_patch_paths_csv);
            const std::vector<std::string> token_ids_paths = split_csv(token_ids_paths_csv);
            if (event_names.empty() || latent_patch_paths.size() != event_names.size() || token_ids_paths.size() != event_names.size()) {
                throw std::runtime_error("--event-names requires matching --latent-patches-list and --token-ids-list entries; use '-' for inactive input");
            }
            dots_tts::GenerationState generation_state = dots_tts::debug::generation_state_from_prefill(runtime, 
                read_layer_files(llm_past_prefix, "key", llm_layer_count),
                read_layer_files(llm_past_prefix, "value", llm_layer_count),
                llm_active_n_past,
                llm_max_n_past,
                patch_max_n_past,
                {},
                {});
            for (size_t event_index = 0; event_index < event_names.size(); ++event_index) {
                const std::string & event_name = event_names[event_index];
                if (latent_patch_paths[event_index] != "-" && token_ids_paths[event_index] != "-") {
                    throw std::runtime_error("each state-chain event must use exactly one input kind");
                }
                if (latent_patch_paths[event_index] != "-") {
                    const dots_tts::GenerationStepResult step =
                        dots_tts::debug::generation_consume_audio_patch(runtime, generation_state, read_file<float>(latent_patch_paths[event_index]));
                    if (!step.patch_step) {
                        throw std::runtime_error("audio state-chain event did not produce a PatchEncoder step");
                    }
                    write_file<float>(out_prefix + "." + event_name + ".patch_embedding.f32", step.patch_step->embedding);
                    write_file<float>(out_prefix + "." + event_name + ".patch_conv_tail.f32", generation_state.patch_state.conv_tail);
                    for (size_t i = 0; i < generation_state.patch_state.layer_keys.size(); ++i) {
                        const std::string suffix = std::to_string(i);
                        write_file<float>(out_prefix + "." + event_name + ".patch_cache_key." + suffix + ".f32", generation_state.patch_state.layer_keys[i]);
                        write_file<float>(out_prefix + "." + event_name + ".patch_cache_value." + suffix + ".f32", generation_state.patch_state.layer_values[i]);
                    }
                    write_file<float>(out_prefix + "." + event_name + ".final_hidden.f32", step.llm_step.final_hidden);
                    write_file<float>(out_prefix + "." + event_name + ".logits.f32", step.llm_step.logits);
                } else if (token_ids_paths[event_index] != "-") {
                    const std::vector<int32_t> token_ids = read_file<int32_t>(token_ids_paths[event_index]);
                    if (token_ids.size() != 1) {
                        throw std::runtime_error("state-chain token event expects exactly one token id");
                    }
                    const dots_tts::GenerationStepResult step =
                        dots_tts::debug::generation_consume_text_token(runtime, generation_state, token_ids[0]);
                    write_file<float>(out_prefix + "." + event_name + ".final_hidden.f32", step.llm_step.final_hidden);
                    write_file<float>(out_prefix + "." + event_name + ".logits.f32", step.llm_step.logits);
                } else {
                    throw std::runtime_error("state-chain event has no input");
                }
                for (size_t i = 0; i < generation_state.llm_state.llm_state.layer_keys.size(); ++i) {
                    const std::string suffix = std::to_string(i);
                    write_file<float>(out_prefix + "." + event_name + ".llm_cache_key." + suffix + ".f32", generation_state.llm_state.llm_state.layer_keys[i]);
                    write_file<float>(out_prefix + "." + event_name + ".llm_cache_value." + suffix + ".f32", generation_state.llm_state.llm_state.layer_values[i]);
                }
                std::cerr << "wrote PatchEncoder->Qwen2 state-chain event\n"
                          << "  event: " << event_name << "\n"
                          << "  patch_seq_len: " << generation_state.patch_state.seq_len << "\n"
                          << "  llm_position: " << generation_state.llm_state.position << "\n";
            }
            return 0;
        }

        const dots_tts::PatchEncoderFixedCacheDebugOutput patch = dots_tts::debug::patch_encoder_fixed_cache(runtime, 
            read_file<float>(latent_patch_path),
            read_file<float>(patch_conv_tail_path),
            read_file<int32_t>(patch_positions_path),
            read_layer_files(patch_past_prefix, "key", patch_layer_count),
            read_layer_files(patch_past_prefix, "value", patch_layer_count),
            patch_active_n_past,
            patch_max_n_past);
        const dots_tts::Qwen2FixedCacheDebugOutput llm = dots_tts::debug::qwen2_fixed_cache(runtime, 
            patch.embedding,
            read_file<int32_t>(llm_positions_path),
            read_layer_files(llm_past_prefix, "key", llm_layer_count),
            read_layer_files(llm_past_prefix, "value", llm_layer_count),
            llm_active_n_past,
            llm_max_n_past);

        write_file<float>(out_prefix + ".patch_embedding.f32", patch.embedding);
        write_file<float>(out_prefix + ".patch_new_conv_tail.f32", patch.new_conv_tail);
        write_file<float>(out_prefix + ".final_hidden.f32", llm.final_hidden);
        write_file<float>(out_prefix + ".logits.f32", llm.logits);
        for (size_t i = 0; i < patch.current_keys.size(); ++i) {
            const std::string suffix = std::to_string(i);
            write_file<float>(out_prefix + ".patch_current_key." + suffix + ".f32", patch.current_keys[i]);
            write_file<float>(out_prefix + ".patch_current_value." + suffix + ".f32", patch.current_values[i]);
        }
        for (size_t i = 0; i < llm.current_keys.size(); ++i) {
            const std::string suffix = std::to_string(i);
            write_file<float>(out_prefix + ".llm_current_key." + suffix + ".f32", llm.current_keys[i]);
            write_file<float>(out_prefix + ".llm_current_value." + suffix + ".f32", llm.current_values[i]);
        }
        std::cerr << "wrote PatchEncoder->Qwen2 feedback fixture output\n"
                  << "  patch_embedding_values: " << patch.embedding.size() << "\n"
                  << "  final_hidden_values: " << llm.final_hidden.size() << "\n"
                  << "  logits_values: " << llm.logits.size() << "\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "dots-tts-patch-qwen2-feedback-fixture: " << e.what() << "\n";
        return 1;
    }
}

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
        << "usage: dots-tts-qwen2-fixed-cache-fixture --model PATH (--input-embeds IN.f32 | --token-ids IN.i32) --positions IN.i32 "
        << "--past-prefix PREFIX --layer-count N --active-n-past N --max-n-past N --out-prefix PREFIX [options]\n"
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
    std::string input_embeds_path;
    std::string token_ids_path;
    std::string positions_path;
    std::string event_names_csv;
    std::string input_embeds_paths_csv;
    std::string token_ids_paths_csv;
    std::string past_prefix;
    std::string out_prefix;
    int layer_count = 0;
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
            } else if (arg == "--input-embeds") {
                input_embeds_path = require_value(i, argc, argv, arg);
            } else if (arg == "--token-ids") {
                token_ids_path = require_value(i, argc, argv, arg);
            } else if (arg == "--positions") {
                positions_path = require_value(i, argc, argv, arg);
            } else if (arg == "--event-names") {
                event_names_csv = require_value(i, argc, argv, arg);
            } else if (arg == "--input-embeds-list") {
                input_embeds_paths_csv = require_value(i, argc, argv, arg);
            } else if (arg == "--token-ids-list") {
                token_ids_paths_csv = require_value(i, argc, argv, arg);
            } else if (arg == "--past-prefix") {
                past_prefix = require_value(i, argc, argv, arg);
            } else if (arg == "--layer-count") {
                layer_count = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--active-n-past") {
                active_n_past = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--max-n-past") {
                max_n_past = std::stoll(require_value(i, argc, argv, arg));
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

        if (model_path.empty() || positions_path.empty() || past_prefix.empty() ||
            out_prefix.empty() || layer_count <= 0 || active_n_past <= 0 || max_n_past <= 0) {
            usage();
            return 2;
        }
        const bool state_chain = !event_names_csv.empty();
        if (!state_chain && input_embeds_path.empty() == token_ids_path.empty()) {
            throw std::runtime_error("pass exactly one of --input-embeds or --token-ids");
        }
        if (state_chain && (!input_embeds_path.empty() || !token_ids_path.empty())) {
            throw std::runtime_error("--event-names cannot be combined with single-event --input-embeds or --token-ids");
        }

        std::vector<std::vector<float>> past_keys;
        std::vector<std::vector<float>> past_values;
        past_keys.reserve(static_cast<size_t>(layer_count));
        past_values.reserve(static_cast<size_t>(layer_count));
        for (int i = 0; i < layer_count; ++i) {
            const std::string suffix = std::to_string(i);
            past_keys.push_back(read_file<float>(past_prefix + ".key." + suffix + ".f32"));
            past_values.push_back(read_file<float>(past_prefix + ".value." + suffix + ".f32"));
        }

        dots_tts::DotsTtsRuntime runtime(model_path, options);
        if (state_chain) {
            const std::vector<std::string> event_names = split_csv(event_names_csv);
            const std::vector<std::string> input_embeds_paths = split_csv(input_embeds_paths_csv);
            const std::vector<std::string> token_ids_paths = split_csv(token_ids_paths_csv);
            if (event_names.empty()) {
                throw std::runtime_error("--event-names requires at least one event");
            }
            if (input_embeds_paths.size() != event_names.size() || token_ids_paths.size() != event_names.size()) {
                throw std::runtime_error("--input-embeds-list and --token-ids-list must have one item per event; use '-' for the inactive input");
            }
            dots_tts::Qwen2SchedulerState state = dots_tts::debug::qwen2_scheduler_state_from_prefill(runtime, 
                past_keys,
                past_values,
                active_n_past,
                max_n_past,
                {},
                {});
            for (size_t event_index = 0; event_index < event_names.size(); ++event_index) {
                const std::string & event_name = event_names[event_index];
                dots_tts::Qwen2DecodeStepResult step;
                if (input_embeds_paths[event_index] != "-" && token_ids_paths[event_index] != "-") {
                    throw std::runtime_error("each state-chain event must use exactly one input kind");
                }
                if (input_embeds_paths[event_index] != "-") {
                    step = dots_tts::debug::qwen2_scheduler_consume_audio_embedding(runtime, 
                        state,
                        read_file<float>(input_embeds_paths[event_index]));
                } else if (token_ids_paths[event_index] != "-") {
                    const std::vector<int32_t> token_ids = read_file<int32_t>(token_ids_paths[event_index]);
                    if (token_ids.size() != 1) {
                        throw std::runtime_error("state-chain token event expects exactly one token id");
                    }
                    step = dots_tts::debug::qwen2_scheduler_consume_text_token(runtime, state, token_ids[0]);
                } else {
                    throw std::runtime_error("state-chain event has no input");
                }
                write_file<float>(out_prefix + "." + event_name + ".final_hidden.f32", step.final_hidden);
                write_file<float>(out_prefix + "." + event_name + ".logits.f32", step.logits);
                for (size_t i = 0; i < state.llm_state.layer_keys.size(); ++i) {
                    const std::string suffix = std::to_string(i);
                    write_file<float>(out_prefix + "." + event_name + ".cache_key." + suffix + ".f32", state.llm_state.layer_keys[i]);
                    write_file<float>(out_prefix + "." + event_name + ".cache_value." + suffix + ".f32", state.llm_state.layer_values[i]);
                }
                std::cerr << "wrote Qwen2 fixed-cache state-chain event\n"
                          << "  event: " << event_name << "\n"
                          << "  seq_len: " << step.seq_len << "\n"
                          << "  scheduler_position: " << state.position << "\n"
                          << "  final_hidden_values: " << step.final_hidden.size() << "\n"
                          << "  logit_values: " << step.logits.size() << "\n";
            }
            return 0;
        }

        std::vector<float> input_embeds;
        if (!input_embeds_path.empty()) {
            input_embeds = read_file<float>(input_embeds_path);
        } else {
            const std::vector<int32_t> token_ids = read_file<int32_t>(token_ids_path);
            if (token_ids.size() != 1) {
                throw std::runtime_error("fixed-cache token-id fixture expects exactly one token id");
            }
            input_embeds = dots_tts::debug::token_embeddings(runtime, token_ids);
        }
        const std::vector<int32_t> positions = read_file<int32_t>(positions_path);
        const dots_tts::Qwen2FixedCacheDebugOutput out = dots_tts::debug::qwen2_fixed_cache(runtime, 
            input_embeds,
            positions,
            past_keys,
            past_values,
            active_n_past,
            max_n_past);
        write_file<float>(out_prefix + ".final_hidden.f32", out.final_hidden);
        write_file<float>(out_prefix + ".logits.f32", out.logits);
        for (size_t i = 0; i < out.current_keys.size(); ++i) {
            const std::string suffix = std::to_string(i);
            write_file<float>(out_prefix + ".current_key." + suffix + ".f32", out.current_keys[i]);
            write_file<float>(out_prefix + ".current_value." + suffix + ".f32", out.current_values[i]);
        }
        std::cerr << "wrote Qwen2 fixed-cache fixture output\n"
                  << "  active_n_past: " << active_n_past << "\n"
                  << "  max_n_past: " << max_n_past << "\n"
                  << "  final_hidden_values: " << out.final_hidden.size() << "\n"
                  << "  logit_values: " << out.logits.size() << "\n"
                  << "  layer_count: " << out.current_keys.size() << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-qwen2-fixed-cache-fixture: " << ex.what() << "\n";
        return 1;
    }
}

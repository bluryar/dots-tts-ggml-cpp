#include "dots_tts_debug.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void usage() {
    std::cerr
        << "usage: dots-tts-debug-cli --model PATH --text TEXT [options]\n"
        << "\n"
        << "options:\n"
        << "  --backend NAME          backend name, default cpu\n"
        << "  --threads N             CPU thread count, default 4\n"
        << "  --device N              backend device index, default 0\n"
        << "  --tokenizer PATH        optional HuggingFace tokenizer JSON\n"
        << "  --template-name NAME    tts, instruction_tts, text_to_audio, or tts_interleave\n"
        << "  --max-audio-tokens N    maximum scheduled audio tokens\n"
        << "  --debug-token-embedding run Qwen2 token embedding debug graph\n"
        << "  --debug-qwen2-logits    run Qwen2 final RMSNorm + logits debug graph\n"
        << "  --debug-qwen2-block0-weights validate Qwen2 block0 GGUF tensor shapes\n"
        << "  --debug-qwen2-scheduler run a Qwen2 scheduler-state prefill + token step smoke\n";
}

std::string require_value(int & i, const int argc, char ** argv, const std::string & flag) {
    if (i + 1 >= argc) {
        throw std::runtime_error("missing value for " + flag);
    }
    return argv[++i];
}

void print_checksum(const std::string & label, const std::vector<float> & values) {
    double checksum = 0.0;
    double max_abs = 0.0;
    for (const float value : values) {
        checksum += static_cast<double>(value);
        max_abs = std::max(max_abs, std::abs(static_cast<double>(value)));
    }
    std::cerr << label << "\n"
              << "  values: " << values.size() << "\n"
              << "  checksum: " << checksum << "\n"
              << "  max_abs: " << max_abs << "\n";
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    bool debug_token_embedding = false;
    bool debug_qwen2_logits = false;
    bool debug_qwen2_block0_weights = false;
    bool debug_qwen2_scheduler = false;
    dots_tts::RuntimeOptions options;
    dots_tts::GenerationParams params;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                usage();
                return 0;
            } else if (arg == "--model") {
                model_path = require_value(i, argc, argv, arg);
            } else if (arg == "--text") {
                params.text = require_value(i, argc, argv, arg);
            } else if (arg == "--backend") {
                options.backend = require_value(i, argc, argv, arg);
            } else if (arg == "--threads") {
                options.threads = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--device") {
                options.device = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--tokenizer") {
                params.tokenizer_path = require_value(i, argc, argv, arg);
            } else if (arg == "--template-name") {
                params.config.template_name = require_value(i, argc, argv, arg);
            } else if (arg == "--max-audio-tokens") {
                params.config.max_audio_tokens = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--debug-token-embedding") {
                debug_token_embedding = true;
            } else if (arg == "--debug-qwen2-logits") {
                debug_qwen2_logits = true;
            } else if (arg == "--debug-qwen2-block0-weights") {
                debug_qwen2_block0_weights = true;
            } else if (arg == "--debug-qwen2-scheduler") {
                debug_qwen2_scheduler = true;
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }

        if (model_path.empty() || params.text.empty()) {
            usage();
            return 2;
        }
        if (!debug_token_embedding && !debug_qwen2_logits && !debug_qwen2_block0_weights && !debug_qwen2_scheduler) {
            throw std::runtime_error("select at least one --debug-* action");
        }

        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const dots_tts::GenerationSchedule schedule = runtime.build_schedule(params);
        std::cerr << "built dots.tts schedule\n"
                  << "  schedule_len: " << schedule.schedule_ids.size() << "\n"
                  << "  interleave: " << (schedule.interleave ? "true" : "false") << "\n";

        if (debug_token_embedding) {
            const size_t debug_len = std::min<size_t>(schedule.schedule_ids.size(), 4);
            std::vector<int32_t> ids(schedule.schedule_ids.begin(), schedule.schedule_ids.begin() + debug_len);
            print_checksum("ran Qwen2 token embedding debug graph", dots_tts::debug::token_embeddings(runtime, ids));
        }

        if (debug_qwen2_logits) {
            const size_t debug_len = std::min<size_t>(schedule.schedule_ids.size(), 2);
            std::vector<int32_t> ids(schedule.schedule_ids.begin(), schedule.schedule_ids.begin() + debug_len);
            print_checksum("ran Qwen2 logits debug graph", dots_tts::debug::qwen2_logits(runtime, ids));
        }

        if (debug_qwen2_block0_weights) {
            dots_tts::debug::validate_qwen2_block0_weights(runtime);
            std::cerr << "validated Qwen2 block0 weight tensors\n";
        }

        if (debug_qwen2_scheduler) {
            if (schedule.schedule_ids.size() < 2) {
                throw std::runtime_error("Qwen2 scheduler debug requires at least two schedule ids");
            }
            constexpr int64_t debug_patch_max_seq_len = 2;
            const size_t prefill_len = std::min<size_t>(schedule.schedule_ids.size() - 1, 8);
            std::vector<int32_t> prefill_ids(schedule.schedule_ids.begin(), schedule.schedule_ids.begin() + prefill_len);
            std::vector<int32_t> positions;
            positions.reserve(prefill_ids.size());
            for (size_t i = 0; i < prefill_ids.size(); ++i) {
                positions.push_back(static_cast<int32_t>(i));
            }
            const dots_tts::Qwen2PrefillDebugOutput prefill = dots_tts::debug::qwen2_prefill(runtime, prefill_ids, positions);
            dots_tts::GenerationState state = dots_tts::debug::generation_state_from_prefill(runtime, 
                prefill.layer_keys,
                prefill.layer_values,
                static_cast<int64_t>(prefill_ids.size()),
                static_cast<int64_t>(prefill_ids.size() + 1),
                debug_patch_max_seq_len,
                prefill.final_hidden,
                prefill.logits);
            const int32_t token_id = schedule.schedule_ids[prefill_len];
            const dots_tts::GenerationStepResult step = dots_tts::debug::generation_consume_text_token(runtime, state, token_id);
            print_checksum("ran generation scheduler-state debug smoke", step.llm_step.final_hidden);
            std::cerr << "  consumed_token_id: " << token_id << "\n"
                      << "  scheduler_position: " << state.llm_state.position << "\n"
                      << "  patch_seq_len: " << state.patch_state.seq_len << "\n";
        }

        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-debug-cli: " << ex.what() << "\n";
        return 1;
    }
}

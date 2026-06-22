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

void usage() {
    std::cerr
        << "usage: dots-tts-prompt-prefill-fixture --model PATH --schedule IDS.i32 --audio-ids IDS.i32 "
        << "--prompt-patches IN.f32 --prompt-latents IN.f32 --prompt-patch-count N "
        << "--embeddings OUT.f32 --inputs OUT.f32 --hidden OUT.f32 --logits OUT.f32 --meta OUT.i64 [options]\n";
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string schedule_path;
    std::string audio_ids_path;
    std::string prompt_patches_path;
    std::string prompt_latents_path;
    std::string embeddings_path;
    std::string inputs_path;
    std::string hidden_path;
    std::string logits_path;
    std::string meta_path;
    int64_t prompt_patch_count = 0;
    int64_t max_audio_patch_count = 0;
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
            } else if (arg == "--max-audio-patch-count") {
                max_audio_patch_count = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--embeddings") {
                embeddings_path = require_value(i, argc, argv, arg);
            } else if (arg == "--inputs") {
                inputs_path = require_value(i, argc, argv, arg);
            } else if (arg == "--hidden") {
                hidden_path = require_value(i, argc, argv, arg);
            } else if (arg == "--logits") {
                logits_path = require_value(i, argc, argv, arg);
            } else if (arg == "--meta") {
                meta_path = require_value(i, argc, argv, arg);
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
            embeddings_path.empty() || inputs_path.empty() || hidden_path.empty() ||
            logits_path.empty() || meta_path.empty() || prompt_patch_count <= 0) {
            usage();
            return 2;
        }
        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const std::vector<int32_t> schedule = read_file<int32_t>(schedule_path);
        const std::vector<int32_t> audio_ids = read_file<int32_t>(audio_ids_path);
        const std::vector<float> prompt_patches = read_file<float>(prompt_patches_path);
        const std::vector<float> prompt_latents = read_file<float>(prompt_latents_path);
        const dots_tts::ScheduledPromptPrefillDebugOutput out =
            dots_tts::debug::prompt_prefill_schedule(runtime, 
                schedule,
                audio_ids,
                prompt_patches,
                prompt_latents,
                prompt_patch_count,
                max_audio_patch_count);
        write_file<float>(embeddings_path, out.prompt_patch_embeddings);
        write_file<float>(inputs_path, out.replaced_inputs_embeds);
        write_file<float>(hidden_path, out.prefill.final_hidden);
        write_file<float>(logits_path, out.prefill.logits);
        write_file<int64_t>(
            meta_path,
            {
                out.prompt_patch_count,
                out.prefill_end,
                static_cast<int64_t>(out.span_positions.size()),
                out.final_state.llm_state.position,
                out.final_state.patch_state.seq_len,
            });
        std::cerr << "wrote prompt prefill fixture output\n"
                  << "  prompt_patch_count: " << out.prompt_patch_count << "\n"
                  << "  prefill_end: " << out.prefill_end << "\n"
                  << "  span_count: " << out.span_positions.size() << "\n"
                  << "  llm_position: " << out.final_state.llm_state.position << "\n"
                  << "  patch_seq_len: " << out.final_state.patch_state.seq_len << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-prompt-prefill-fixture: " << ex.what() << "\n";
        return 1;
    }
}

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
    }
}

std::vector<float> concat_hidden(const std::vector<dots_tts::Qwen2DecodeStepResult> & steps) {
    std::vector<float> out;
    for (const auto & step : steps) {
        out.insert(out.end(), step.final_hidden.begin(), step.final_hidden.end());
    }
    return out;
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string schedule_path;
    std::string audio_ids_path;
    std::string z0_patches_path;
    std::string time_hiddens_path;
    std::string out_prefix;
    int64_t max_audio_patches = 0;
    float guidance_scale = 1.0f;
    float eos_threshold = 0.8f;
    dots_tts::RuntimeOptions options;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--model") {
                model_path = require_value(i, argc, argv, arg);
            } else if (arg == "--schedule-ids") {
                schedule_path = require_value(i, argc, argv, arg);
            } else if (arg == "--audio-placeholder-ids") {
                audio_ids_path = require_value(i, argc, argv, arg);
            } else if (arg == "--z0-patches") {
                z0_patches_path = require_value(i, argc, argv, arg);
            } else if (arg == "--time-hiddens") {
                time_hiddens_path = require_value(i, argc, argv, arg);
            } else if (arg == "--guidance-scale") {
                guidance_scale = std::stof(require_value(i, argc, argv, arg));
            } else if (arg == "--eos-threshold") {
                eos_threshold = std::stof(require_value(i, argc, argv, arg));
            } else if (arg == "--max-audio-patches") {
                max_audio_patches = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--out-prefix") {
                out_prefix = require_value(i, argc, argv, arg);
            } else if (arg == "--threads") {
                options.threads = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--backend") {
                options.backend = require_value(i, argc, argv, arg);
            } else if (arg == "--device") {
                options.device = std::stoi(require_value(i, argc, argv, arg));
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }
        if (model_path.empty() || schedule_path.empty() || audio_ids_path.empty() ||
            z0_patches_path.empty() || time_hiddens_path.empty() || out_prefix.empty()) {
            throw std::runtime_error("missing required arguments");
        }
        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const dots_tts::StreamingScheduleDebugOutput result = dots_tts::debug::run_streaming_schedule(runtime, 
            read_file<int32_t>(schedule_path),
            read_file<int32_t>(audio_ids_path),
            read_file<float>(z0_patches_path),
            read_file<float>(time_hiddens_path),
            guidance_scale,
            eos_threshold,
            max_audio_patches);

        write_file<int32_t>(out_prefix + ".span_positions.i32", result.span_positions);
        write_file<float>(out_prefix + ".prefill_hidden.f32", result.prefill.final_hidden);
        int audio_index = 0;
        int text_index = 0;
        for (const auto & event : result.events) {
            if (event.kind == "audio") {
                const std::string prefix = out_prefix + ".audio." + std::to_string(audio_index);
                write_file<float>(prefix + ".feedback_hidden.f32", event.audio.latent_step.feedback_step.final_hidden);
                write_file<float>(prefix + ".audio_patch_denormalized.f32", event.audio.latent_step.audio_patch_denormalized);
                write_file<float>(prefix + ".eos_logits.f32", event.audio.eos.logits);
                write_file<float>(prefix + ".eos_probabilities.f32", event.audio.eos.probabilities);
                write_file<uint8_t>(prefix + ".stop.u8", std::vector<uint8_t>{static_cast<uint8_t>(event.audio.stop_after_current_audio ? 1 : 0)});
                audio_index += 1;
            } else if (event.kind == "text") {
                const std::string prefix = out_prefix + ".text." + std::to_string(text_index);
                write_file<int32_t>(prefix + ".token_ids.i32", event.text.token_ids);
                write_file<float>(prefix + ".hidden.f32", concat_hidden(event.text.token_steps));
                text_index += 1;
            }
        }
        write_file<int32_t>(out_prefix + ".event_counts.i32", std::vector<int32_t>{audio_index, text_index, static_cast<int32_t>(result.events.size())});
        std::cerr << "wrote streaming schedule fixture output\n"
                  << "  events: " << result.events.size() << "\n"
                  << "  audio_events: " << audio_index << "\n"
                  << "  text_events: " << text_index << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-streaming-schedule-fixture: " << ex.what() << "\n";
        return 1;
    }
}

#include "dots_tts.h"

#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void usage() {
    std::cerr
        << "usage: dots-tts-cli --model PATH --text TEXT --out OUT.wav [options]\n"
        << "\n"
        << "options:\n"
        << "  --backend NAME          backend name, default cpu\n"
        << "  --threads N             CPU thread count, default 4\n"
        << "  --device N              backend device index, default 0\n"
        << "  --prompt-audio PATH     prompt audio path\n"
        << "  --prompt-text TEXT      prompt text\n"
        << "  --max-audio-tokens N    maximum generated audio tokens\n"
        << "  --steps N               flow matching step count\n"
        << "  --cfg-strength VALUE    CFG strength\n"
        << "  --eos-threshold VALUE   EOS stop threshold\n"
        << "  --speaker-scale VALUE   prompt speaker scale\n"
        << "  --template-name NAME    tts, instruction_tts, text_to_audio, or tts_interleave\n"
        << "  --response-format FMT   wav, mp3, or pcm\n"
        << "  --stream                use streaming vocoder path; CPU default, CUDA opt-in\n"
        << "  --fast-stream-patch-vocoder\n"
        << "                          CUDA smoke/debug only; bypasses speech-quality vocoder\n"
        << "  --batch                 use legacy batch vocoder path\n"
        << "  --experimental-fused-vocoder-window\n"
        << "                          enable experimental fused batch vocoder window\n"
        << "  --seed N                deterministic seed\n"
        << "  --tokenizer PATH        optional HuggingFace tokenizer JSON load smoke\n"
        << "  --dry-run-schedule      stop after schedule construction for parity checks\n"
        << "  --trace                 print runtime stage timing to stderr\n";
}

std::string require_value(int & i, const int argc, char ** argv, const std::string & flag) {
    if (i + 1 >= argc) {
        throw std::runtime_error("missing value for " + flag);
    }
    return argv[++i];
}

void write_binary_file(const std::string & path, const std::string & bytes) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("failed to open output file: " + path);
    }
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string output_path;
    std::string tokenizer_path;
    bool dry_run_schedule = false;
    bool trace = false;
    bool stream_vocoder = true;
    bool stream_vocoder_set = false;
    bool max_audio_tokens_set = false;
    bool steps_set = false;
    bool speaker_scale_set = false;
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
            } else if (arg == "--out") {
                output_path = require_value(i, argc, argv, arg);
            } else if (arg == "--backend") {
                options.backend = require_value(i, argc, argv, arg);
            } else if (arg == "--threads") {
                options.threads = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--device") {
                options.device = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--prompt-audio") {
                params.prompt_audio_path = require_value(i, argc, argv, arg);
            } else if (arg == "--prompt-text") {
                params.prompt_text = require_value(i, argc, argv, arg);
            } else if (arg == "--max-audio-tokens") {
                params.config.max_audio_tokens = std::stoi(require_value(i, argc, argv, arg));
                max_audio_tokens_set = true;
            } else if (arg == "--steps") {
                params.config.steps = std::stoi(require_value(i, argc, argv, arg));
                steps_set = true;
            } else if (arg == "--cfg-strength") {
                params.config.cfg_strength = std::stof(require_value(i, argc, argv, arg));
            } else if (arg == "--eos-threshold") {
                params.config.eos_threshold = std::stof(require_value(i, argc, argv, arg));
            } else if (arg == "--speaker-scale") {
                params.config.speaker_scale = std::stof(require_value(i, argc, argv, arg));
                speaker_scale_set = true;
            } else if (arg == "--template-name") {
                params.config.template_name = require_value(i, argc, argv, arg);
            } else if (arg == "--response-format") {
                params.config.response_format = require_value(i, argc, argv, arg);
            } else if (arg == "--stream") {
                stream_vocoder = true;
                stream_vocoder_set = true;
            } else if (arg == "--fast-stream-patch-vocoder") {
                params.config.fast_stream_patch_vocoder = true;
                stream_vocoder = true;
                stream_vocoder_set = true;
            } else if (arg == "--batch") {
                stream_vocoder = false;
                stream_vocoder_set = true;
            } else if (arg == "--experimental-fused-vocoder-window") {
                params.config.experimental_fused_vocoder_window = true;
            } else if (arg == "--seed") {
                params.config.seed = static_cast<uint64_t>(std::stoull(require_value(i, argc, argv, arg)));
            } else if (arg == "--tokenizer") {
                tokenizer_path = require_value(i, argc, argv, arg);
                params.tokenizer_path = tokenizer_path;
            } else if (arg == "--dry-run-schedule") {
                dry_run_schedule = true;
            } else if (arg == "--trace") {
                trace = true;
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }

        if (model_path.empty() || params.text.empty() || output_path.empty()) {
            usage();
            return 2;
        }
        if (options.backend == "cuda" && !stream_vocoder_set) {
            stream_vocoder = false;
        }
        if (stream_vocoder && options.backend == "cuda") {
            if (!max_audio_tokens_set) {
                params.config.max_audio_tokens = std::min(params.config.max_audio_tokens, 8);
            }
            if (!steps_set) {
                params.config.steps = std::min(params.config.steps, 1);
            }
        } else if (options.backend == "cuda" && !max_audio_tokens_set) {
            params.config.max_audio_tokens = std::min(params.config.max_audio_tokens, 8);
        }
        if (!params.config.fast_stream_patch_vocoder && params.config.steps <= 1) {
            std::cerr
                << "warning: --steps 1 is a latency smoke setting; speech-quality synthesis usually needs more steps\n";
        }
        if (trace) {
            options.trace = [](const dots_tts::TraceEvent & event) {
                if (event.kind == dots_tts::TraceEventKind::StageEnd) {
                    std::cerr << "trace " << event.phase << "." << event.name
                              << " " << event.seconds << "s\n";
                }
            };
        }

        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const dots_tts::ModelInfo & info = runtime.info();
        std::cerr << "loaded dots.tts GGUF\n"
                  << "  architecture: " << info.architecture << "\n"
                  << "  tensors: " << info.tensor_count << "\n"
                  << "  metadata kv: " << info.kv_count << "\n"
                  << "  sample_rate: " << info.sample_rate << "\n"
                  << "  patch_size: " << info.patch_size << "\n"
                  << "  latent_dim: " << info.latent_dim << "\n"
                  << "  qwen2_layers: " << info.qwen2_layer_count << "\n"
                  << "  dit_layers: " << info.dit_layer_count << "\n"
                  << "  patch_encoder_layers: " << info.patch_encoder_layer_count << "\n";

        if (!tokenizer_path.empty()) {
            dots_tts::DotsTtsTokenizer tokenizer(tokenizer_path);
            const dots_tts::TokenizedText tokenized = tokenizer.encode(params.text, true);
            std::cerr << "loaded HuggingFace tokenizer\n"
                      << "  vocab_size: " << tokenizer.vocab_size() << "\n"
                      << "  token_count: " << tokenized.ids.size() << "\n";
        }

        const dots_tts::GenerationSchedule schedule = runtime.build_schedule(params);
        std::cerr << "built dots.tts schedule\n"
                  << "  schedule_len: " << schedule.schedule_ids.size() << "\n"
                  << "  interleave: " << (schedule.interleave ? "true" : "false") << "\n";
        if (dry_run_schedule) {
            std::cerr << "dry-run schedule complete\n";
            return 1;
        }

        if (params.config.response_format != "wav" &&
            params.config.response_format != "mp3" &&
            params.config.response_format != "pcm") {
            throw std::runtime_error("only --response-format wav, mp3, and pcm are implemented");
        }
        if (stream_vocoder) {
            std::vector<float> samples;
            int sample_rate = info.sample_rate;
            runtime.generate_stream(params, [&](const dots_tts::AudioChunk & chunk) {
                if (chunk.sample_rate > 0) {
                    sample_rate = chunk.sample_rate;
                }
                samples.insert(samples.end(), chunk.samples.begin(), chunk.samples.end());
                return true;
            });
            write_binary_file(output_path, dots_tts::encode_audio_response(samples, sample_rate, params.config.response_format));
        } else {
            const dots_tts::Audio audio = runtime.generate(params);
            write_binary_file(output_path, dots_tts::encode_audio_response(audio.samples, audio.sample_rate, params.config.response_format));
        }
        return 0;
    } catch (const dots_tts::PendingVocoderError & ex) {
        const dots_tts::LatentGenerationInfo & latent = ex.latent_info();
        std::cerr << "dots-tts-cli: " << ex.what() << "\n"
                  << "  schedule_len: " << latent.schedule.schedule_ids.size() << "\n"
                  << "  interleave: " << (latent.schedule.interleave ? "true" : "false") << "\n"
                  << "  latent_audio_patches: " << latent.emitted_audio_patch_count << "\n"
                  << "  latent_patch_size: " << latent.patch_size << "\n"
                  << "  latent_dim: " << latent.latent_dim << "\n"
                  << "  latent_values: " << latent.audio_patches_denormalized.size() << "\n"
                  << "  events: " << latent.event_count << "\n"
                  << "  stopped_by_eos: " << (latent.stopped_by_eos ? "true" : "false") << "\n"
                  << "  stop_position: " << latent.stop_position << "\n"
                  << "  final_llm_position: " << latent.final_llm_position << "\n"
                  << "  final_patch_seq_len: " << latent.final_patch_seq_len << "\n";
        return 1;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-cli: " << ex.what() << "\n";
        return 1;
    }
}

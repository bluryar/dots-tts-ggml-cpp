#include "dots_tts_debug.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void usage() {
    std::cerr
        << "usage: dots-tts-vocoder-front-fixture --model PATH --latents IN.f32 "
        << "--frames N --out-prefix PREFIX [options]\n"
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

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string latents_path;
    std::string out_prefix;
    int64_t frames = 0;
    dots_tts::RuntimeOptions options;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                usage();
                return 0;
            } else if (arg == "--model") {
                model_path = require_value(i, argc, argv, arg);
            } else if (arg == "--latents") {
                latents_path = require_value(i, argc, argv, arg);
            } else if (arg == "--frames") {
                frames = std::stoll(require_value(i, argc, argv, arg));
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
        if (model_path.empty() || latents_path.empty() || out_prefix.empty() || frames <= 0) {
            usage();
            return 2;
        }

        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const dots_tts::ModelInfo & info = runtime.info();
        const std::vector<float> latents = read_file<float>(latents_path);
        if (latents.size() != static_cast<size_t>(frames) * static_cast<size_t>(info.latent_dim)) {
            throw std::runtime_error("latents size must equal frames * latent_dim");
        }
        const std::vector<float> decoder_inputs = dots_tts::debug::vocoder_decoder_inputs(runtime, latents, frames);
        const std::vector<float> conv_pre = dots_tts::debug::vocoder_conv_pre(runtime, decoder_inputs, frames);
        write_file<float>(out_prefix + ".decoder_inputs.f32", decoder_inputs);
        write_file<float>(out_prefix + ".conv_pre.f32", conv_pre);

        int64_t upsample_frames = frames;
        int64_t in_channels = static_cast<int64_t>(conv_pre.size()) / frames;
        std::vector<float> upsample_input(static_cast<size_t>(upsample_frames) * static_cast<size_t>(in_channels));
        for (size_t i = 0; i < upsample_input.size(); ++i) {
            upsample_input[i] = static_cast<float>((static_cast<int>(i % 97) - 48) * 0.01f);
        }
        for (int stage = 0; stage < 6; ++stage) {
            try {
                const std::vector<float> upsampled = dots_tts::debug::vocoder_upsample(runtime, upsample_input, stage, upsample_frames);
                write_file<float>(out_prefix + ".upsample" + std::to_string(stage) + ".f32", upsampled);
                upsample_frames = static_cast<int64_t>(upsampled.size()) / (in_channels / 2);
                in_channels /= 2;
                const int first_block_index = stage * 3;
                const std::vector<float> amp_first = dots_tts::debug::vocoder_amp_block1(runtime, 
                    upsampled,
                    first_block_index,
                    0,
                    upsample_frames);
                const std::vector<float> resblock_stage = dots_tts::debug::vocoder_resblock_stage(runtime, 
                    upsampled,
                    stage,
                    upsample_frames);
                write_file<float>(out_prefix + ".amp_stage" + std::to_string(stage) + "_kernel0.f32", amp_first);
                write_file<float>(out_prefix + ".resblock_stage" + std::to_string(stage) + ".f32", resblock_stage);
                if (stage == 5) {
                    const std::vector<float> amp_last = dots_tts::debug::vocoder_amp_block1(runtime, 
                        upsampled,
                        stage * 3 + 2,
                        2,
                        upsample_frames);
                    write_file<float>(out_prefix + ".amp_stage5_kernel2.f32", amp_last);
                }
                upsample_input.assign(static_cast<size_t>(upsample_frames) * static_cast<size_t>(in_channels), 0.0f);
                for (size_t i = 0; i < upsample_input.size(); ++i) {
                    upsample_input[i] = static_cast<float>((static_cast<int>((i + stage * 17) % 89) - 44) * 0.01f);
                }
            } catch (const std::exception & ex) {
                std::cerr << "stopped upsample/resblock fixture at stage " << stage << ": " << ex.what() << "\n";
                break;
            }
        }
        if (in_channels > 0 && upsample_frames > 0) {
            std::vector<float> activation_input(static_cast<size_t>(upsample_frames) * static_cast<size_t>(in_channels));
            for (size_t i = 0; i < activation_input.size(); ++i) {
                activation_input[i] = static_cast<float>((static_cast<int>((i + 7) % 79) - 39) * 0.01f);
            }
            const std::vector<float> activation_upsampled = dots_tts::debug::vocoder_activation_post_upsample(runtime, activation_input, upsample_frames);
            const int64_t activation_upsampled_frames = static_cast<int64_t>(activation_upsampled.size()) / in_channels;
            const std::vector<float> activation_snake = dots_tts::debug::vocoder_activation_post_snake(runtime, activation_upsampled, activation_upsampled_frames);
            const std::vector<float> activation_downsampled = dots_tts::debug::vocoder_activation_post_downsample(runtime, activation_snake, activation_upsampled_frames);
            write_file<float>(out_prefix + ".activation_upsample.f32", activation_upsampled);
            write_file<float>(out_prefix + ".activation_snake.f32", activation_snake);
            write_file<float>(out_prefix + ".activation_downsample.f32", activation_downsampled);

            std::vector<float> conv_post_input(static_cast<size_t>(upsample_frames) * static_cast<size_t>(in_channels));
            for (size_t i = 0; i < conv_post_input.size(); ++i) {
                conv_post_input[i] = static_cast<float>((static_cast<int>((i + 11) % 83) - 41) * 0.01f);
            }
            const std::vector<float> conv_post = dots_tts::debug::vocoder_conv_post(runtime, conv_post_input, upsample_frames);
            const std::vector<float> final = dots_tts::debug::vocoder_final_activation(runtime, conv_post, upsample_frames);
            write_file<float>(out_prefix + ".conv_post.f32", conv_post);
            write_file<float>(out_prefix + ".final_activation.f32", final);
        }
        std::cerr << "wrote vocoder front fixture output\n"
                  << "  frames: " << frames << "\n"
                  << "  latent_dim: " << info.latent_dim << "\n"
                  << "  decoder_input_values: " << decoder_inputs.size() << "\n"
                  << "  conv_pre_values: " << conv_pre.size() << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-vocoder-front-fixture: " << ex.what() << "\n";
        return 1;
    }
}

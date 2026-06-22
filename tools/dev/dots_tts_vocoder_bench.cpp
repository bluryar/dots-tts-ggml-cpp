#include "dots_tts_debug.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Stats {
    size_t values = 0;
    double sum = 0.0;
    double sumsq = 0.0;
    float min = 0.0f;
    float max = 0.0f;
    bool finite = true;
};

void usage() {
    std::cerr
        << "usage: dots-tts-vocoder-bench --model PATH [options]\n"
        << "\n"
        << "options:\n"
        << "  --backend NAME          backend name, default cpu\n"
        << "  --threads N             CPU thread count, default 4\n"
        << "  --device N              backend device index, default 0\n"
        << "  --frames N              latent frame count, default model patch_size\n"
        << "  --repeat N              repeat count per stage, default 1\n"
        << "  --full                  also run full generated-latent decoder\n";
}

std::string require_value(int & i, const int argc, char ** argv, const std::string & flag) {
    if (i + 1 >= argc) {
        throw std::runtime_error("missing value for " + flag);
    }
    return argv[++i];
}

std::vector<float> make_values(const size_t count, const int salt) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
        const int v = static_cast<int>((i * 17 + static_cast<size_t>(salt) * 31) % 257);
        out[i] = static_cast<float>(v - 128) / 128.0f;
    }
    return out;
}

Stats summarize(const std::vector<float> & values) {
    Stats stats;
    stats.values = values.size();
    if (values.empty()) {
        return stats;
    }
    stats.min = values[0];
    stats.max = values[0];
    for (const float v : values) {
        stats.finite = stats.finite && std::isfinite(v);
        stats.sum += static_cast<double>(v);
        stats.sumsq += static_cast<double>(v) * static_cast<double>(v);
        stats.min = std::min(stats.min, v);
        stats.max = std::max(stats.max, v);
    }
    return stats;
}

template <typename Fn>
std::vector<float> bench_vector(const std::string & name, const int repeat, Fn && fn) {
    std::vector<float> out;
    double total_seconds = 0.0;
    for (int i = 0; i < repeat; ++i) {
        const auto begin = std::chrono::steady_clock::now();
        out = fn();
        const auto end = std::chrono::steady_clock::now();
        total_seconds += std::chrono::duration<double>(end - begin).count();
    }
    const Stats stats = summarize(out);
    std::cout << std::left << std::setw(34) << name
              << " seconds=" << std::fixed << std::setprecision(6) << (total_seconds / std::max(1, repeat))
              << " values=" << stats.values
              << " finite=" << (stats.finite ? "yes" : "no")
              << " sum=" << std::setprecision(7) << stats.sum
              << " sumsq=" << stats.sumsq
              << " min=" << stats.min
              << " max=" << stats.max
              << "\n";
    return out;
}

template <typename Fn>
dots_tts::Audio bench_audio(const std::string & name, const int repeat, Fn && fn) {
    dots_tts::Audio out;
    double total_seconds = 0.0;
    for (int i = 0; i < repeat; ++i) {
        const auto begin = std::chrono::steady_clock::now();
        out = fn();
        const auto end = std::chrono::steady_clock::now();
        total_seconds += std::chrono::duration<double>(end - begin).count();
    }
    const Stats stats = summarize(out.samples);
    std::cout << std::left << std::setw(34) << name
              << " seconds=" << std::fixed << std::setprecision(6) << (total_seconds / std::max(1, repeat))
              << " values=" << stats.values
              << " sample_rate=" << out.sample_rate
              << " finite=" << (stats.finite ? "yes" : "no")
              << " sum=" << std::setprecision(7) << stats.sum
              << " sumsq=" << stats.sumsq
              << " min=" << stats.min
              << " max=" << stats.max
              << "\n";
    return out;
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    int64_t frames = 0;
    int repeat = 1;
    bool run_full = false;
    dots_tts::RuntimeOptions options;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                usage();
                return 0;
            } else if (arg == "--model") {
                model_path = require_value(i, argc, argv, arg);
            } else if (arg == "--backend") {
                options.backend = require_value(i, argc, argv, arg);
            } else if (arg == "--threads") {
                options.threads = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--device") {
                options.device = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--frames") {
                frames = std::stoll(require_value(i, argc, argv, arg));
            } else if (arg == "--repeat") {
                repeat = std::stoi(require_value(i, argc, argv, arg));
            } else if (arg == "--full") {
                run_full = true;
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }
        if (model_path.empty()) {
            usage();
            return 2;
        }
        if (repeat <= 0) {
            throw std::runtime_error("--repeat must be positive");
        }

        dots_tts::DotsTtsRuntime runtime(model_path, options);
        const dots_tts::ModelInfo & info = runtime.info();
        if (frames <= 0) {
            frames = info.patch_size;
        }
        if (frames <= 0 || info.latent_dim <= 0) {
            throw std::runtime_error("model metadata must provide positive patch_size and latent_dim");
        }

        std::cout << "backend=" << options.backend
                  << " threads=" << options.threads
                  << " frames=" << frames
                  << " patch_size=" << info.patch_size
                  << " latent_dim=" << info.latent_dim
                  << " sample_rate=" << info.sample_rate
                  << " repeat=" << repeat
                  << "\n";

        const std::vector<float> latents = make_values(
            static_cast<size_t>(frames) * static_cast<size_t>(info.latent_dim),
            1);
        std::vector<float> decoder_inputs = bench_vector("decoder_inputs", repeat, [&]() {
            return dots_tts::debug::vocoder_decoder_inputs(runtime, latents, frames);
        });
        std::vector<float> hidden = bench_vector("conv_pre", repeat, [&]() {
            return dots_tts::debug::vocoder_conv_pre(runtime, decoder_inputs, frames);
        });

        int64_t cur_frames = frames;
        int64_t cur_channels = static_cast<int64_t>(hidden.size()) / cur_frames;
        for (int stage = 0; stage < 6; ++stage) {
            std::vector<float> upsampled = bench_vector("upsample_stage" + std::to_string(stage), repeat, [&]() {
                return dots_tts::debug::vocoder_upsample(runtime, hidden, stage, cur_frames);
            });
            const int64_t next_channels = cur_channels / 2;
            const int64_t next_frames = next_channels > 0 ? static_cast<int64_t>(upsampled.size()) / next_channels : 0;
            if (next_channels <= 0 || next_frames <= 0) {
                throw std::runtime_error("invalid upsample output shape at stage " + std::to_string(stage));
            }
            const int first_block = stage * 3;
            (void) bench_vector("amp_stage" + std::to_string(stage) + "_block0", repeat, [&]() {
                return dots_tts::debug::vocoder_amp_block1(runtime, upsampled, first_block, 0, next_frames);
            });
            hidden = bench_vector("resblock_stage" + std::to_string(stage), repeat, [&]() {
                return dots_tts::debug::vocoder_resblock_stage(runtime, upsampled, stage, next_frames);
            });
            cur_frames = next_frames;
            cur_channels = next_channels;
        }

        std::vector<float> activation_upsampled = bench_vector("activation_post_upsample", repeat, [&]() {
            return dots_tts::debug::vocoder_activation_post_upsample(runtime, hidden, cur_frames);
        });
        const int64_t activation_frames = cur_channels > 0 ? static_cast<int64_t>(activation_upsampled.size()) / cur_channels : 0;
        std::vector<float> activation_snake = bench_vector("activation_post_snake", repeat, [&]() {
            return dots_tts::debug::vocoder_activation_post_snake(runtime, activation_upsampled, activation_frames);
        });
        hidden = bench_vector("activation_post_downsample", repeat, [&]() {
            return dots_tts::debug::vocoder_activation_post_downsample(runtime, activation_snake, activation_frames);
        });
        std::vector<float> waveform = bench_vector("conv_post", repeat, [&]() {
            return dots_tts::debug::vocoder_conv_post(runtime, hidden, cur_frames);
        });
        (void) bench_vector("final_activation", repeat, [&]() {
            return dots_tts::debug::vocoder_final_activation(runtime, waveform, cur_frames);
        });
        if (run_full) {
            (void) bench_audio("full_decode", repeat, [&]() {
                return dots_tts::debug::vocoder_decode_generated_latents(runtime, latents, frames);
            });
        }
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "dots-tts-vocoder-bench: " << ex.what() << "\n";
        return 1;
    }
}

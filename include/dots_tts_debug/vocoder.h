#pragma once

#include "dots_tts.h"

namespace dots_tts {
namespace debug {

std::vector<float> vocoder_decoder_inputs(DotsTtsRuntime & runtime, const std::vector<float> & latents, int64_t frames);
std::vector<float> vocoder_conv_pre(DotsTtsRuntime & runtime, const std::vector<float> & decoder_inputs, int64_t frames);
std::vector<float> vocoder_upsample(DotsTtsRuntime & runtime, const std::vector<float> & hidden, int stage_index, int64_t frames);
std::vector<float> vocoder_amp_block1(
    DotsTtsRuntime & runtime,
    const std::vector<float> & hidden,
    int block_index,
    int kernel_index,
    int64_t frames);
std::vector<float> vocoder_resblock_stage(DotsTtsRuntime & runtime, const std::vector<float> & hidden, int stage_index, int64_t frames);
std::vector<float> vocoder_activation_post_upsample(DotsTtsRuntime & runtime, const std::vector<float> & values, int64_t frames);
std::vector<float> vocoder_activation_post_snake(DotsTtsRuntime & runtime, const std::vector<float> & values, int64_t frames);
std::vector<float> vocoder_activation_post_downsample(DotsTtsRuntime & runtime, const std::vector<float> & values, int64_t frames);
std::vector<float> vocoder_conv_post(DotsTtsRuntime & runtime, const std::vector<float> & hidden, int64_t frames);
std::vector<float> vocoder_final_activation(DotsTtsRuntime & runtime, const std::vector<float> & waveform, int64_t frames);
Audio vocoder_decode_generated_latents(DotsTtsRuntime & runtime, const std::vector<float> & latents, int64_t frames);

} // namespace debug
} // namespace dots_tts

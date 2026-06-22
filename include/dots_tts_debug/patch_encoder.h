#pragma once

#include "dots_tts.h"

namespace dots_tts {
namespace debug {

PatchEncoderDownsampleOutput patch_encoder_downsample(
    DotsTtsRuntime & runtime,
    const std::vector<float> & latent_patch,
    const std::vector<float> & conv_tail);
PatchEncoderBlockOutput patch_encoder_fixed_cache_block(
    DotsTtsRuntime & runtime,
    int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    const std::vector<float> & past_key,
    const std::vector<float> & past_value,
    int64_t active_n_past,
    int64_t max_n_past);
PatchEncoderFixedCacheOutput patch_encoder_fixed_cache(
    DotsTtsRuntime & runtime,
    const std::vector<float> & latent_patch,
    const std::vector<float> & conv_tail,
    const std::vector<int32_t> & positions,
    const std::vector<std::vector<float>> & past_keys,
    const std::vector<std::vector<float>> & past_values,
    int64_t active_n_past,
    int64_t max_n_past);

} // namespace debug
} // namespace dots_tts

#include "dots_tts_internal.h"

namespace dots_tts {
namespace debug {

PatchEncoderDownsampleOutput patch_encoder_downsample(
    DotsTtsRuntime & runtime,
    const std::vector<float> & latent_patch,
    const std::vector<float> & conv_tail) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_patch_encoder_downsample_debug(runtime.impl_->spec, model, latent_patch, conv_tail);
}

PatchEncoderBlockOutput patch_encoder_fixed_cache_block(
    DotsTtsRuntime & runtime,
    const int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    const std::vector<float> & past_key,
    const std::vector<float> & past_value,
    const int64_t active_n_past,
    const int64_t max_n_past) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_patch_encoder_fixed_cache_block_debug(
        runtime.impl_->spec,
        model,
        block_index,
        hidden_states,
        positions,
        past_key,
        past_value,
        active_n_past,
        max_n_past);
}

} // namespace debug
} // namespace dots_tts


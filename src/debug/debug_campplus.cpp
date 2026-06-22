#include "dots_tts_internal.h"

namespace dots_tts {
namespace debug {

std::vector<float> campplus_fcm_conv1(DotsTtsRuntime & runtime, const std::vector<float> & fbank, const int64_t frames) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_campplus_fcm_conv1_debug(runtime.impl_->spec, model, fbank, frames);
}

std::vector<float> campplus_fcm_head(DotsTtsRuntime & runtime, const std::vector<float> & fbank, const int64_t frames) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_campplus_fcm_head_debug(runtime.impl_->spec, model, fbank, frames);
}

std::vector<float> campplus_tdnn(DotsTtsRuntime & runtime, const std::vector<float> & values, const int64_t frames) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_campplus_tdnn_debug(runtime.impl_->spec, model, values, frames);
}

std::vector<float> campplus_camdense_layer_short(
    DotsTtsRuntime & runtime,
    const std::vector<float> & values,
    const int64_t frames,
    const int64_t in_channels,
    const std::string & layer_prefix,
    const int dilation) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_campplus_camdense_layer_short_debug(
        runtime.impl_->spec,
        model,
        values,
        frames,
        in_channels,
        layer_prefix,
        dilation);
}

std::vector<float> campplus_camdense_block_short(
    DotsTtsRuntime & runtime,
    const std::vector<float> & values,
    const int64_t frames,
    const int64_t in_channels,
    const std::string & block_name,
    const int layer_count,
    const int dilation) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_campplus_camdense_block_short_debug(
        runtime.impl_->spec,
        model,
        values,
        frames,
        in_channels,
        block_name,
        layer_count,
        dilation);
}

std::vector<float> campplus_transit(
    DotsTtsRuntime & runtime,
    const std::vector<float> & values,
    const int64_t frames,
    const int64_t in_channels,
    const int64_t out_channels,
    const std::string & transit_name) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_campplus_transit_debug(
        runtime.impl_->spec,
        model,
        values,
        frames,
        in_channels,
        out_channels,
        transit_name);
}

std::vector<float> campplus_stats_dense(DotsTtsRuntime & runtime, const std::vector<float> & values, const int64_t frames) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_campplus_stats_dense_debug(runtime.impl_->spec, model, values, frames);
}

std::vector<float> campplus_xvector_from_fbank(DotsTtsRuntime & runtime, const std::vector<float> & fbank, const int64_t frames) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_campplus_xvector_from_fbank_debug(runtime.impl_->spec, model, fbank, frames);
}

} // namespace debug
} // namespace dots_tts


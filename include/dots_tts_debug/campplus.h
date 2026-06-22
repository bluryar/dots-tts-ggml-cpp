#pragma once

#include "dots_tts.h"

namespace dots_tts {
namespace debug {

std::vector<float> campplus_fcm_conv1(DotsTtsRuntime & runtime, const std::vector<float> & fbank, int64_t frames);
std::vector<float> campplus_fcm_head(DotsTtsRuntime & runtime, const std::vector<float> & fbank, int64_t frames);
std::vector<float> campplus_tdnn(DotsTtsRuntime & runtime, const std::vector<float> & values, int64_t frames);
std::vector<float> campplus_camdense_layer_short(
    DotsTtsRuntime & runtime,
    const std::vector<float> & values,
    int64_t frames,
    int64_t in_channels,
    const std::string & layer_prefix,
    int dilation = 1);
std::vector<float> campplus_camdense_block_short(
    DotsTtsRuntime & runtime,
    const std::vector<float> & values,
    int64_t frames,
    int64_t in_channels,
    const std::string & block_name,
    int layer_count = 12,
    int dilation = 1);
std::vector<float> campplus_transit(
    DotsTtsRuntime & runtime,
    const std::vector<float> & values,
    int64_t frames,
    int64_t in_channels,
    int64_t out_channels,
    const std::string & transit_name);
std::vector<float> campplus_stats_dense(DotsTtsRuntime & runtime, const std::vector<float> & values, int64_t frames);
std::vector<float> campplus_xvector_from_fbank(DotsTtsRuntime & runtime, const std::vector<float> & fbank, int64_t frames);

} // namespace debug
} // namespace dots_tts

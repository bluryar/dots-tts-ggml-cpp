#pragma once

#include "dots_tts.h"

namespace dots_tts {
namespace debug {

std::vector<float> dit_time_embedding(DotsTtsRuntime & runtime, const std::vector<float> & time_hidden, int64_t batch_size);
std::vector<float> dit_input_layer(DotsTtsRuntime & runtime, const std::vector<float> & sequence, int64_t seq_len);
std::vector<float> dit_final_layer(
    DotsTtsRuntime & runtime,
    const std::vector<float> & hidden_states,
    const std::vector<float> & time_embed,
    int64_t seq_len);
std::vector<float> dit_block(
    DotsTtsRuntime & runtime,
    int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<float> & time_embed,
    const std::vector<int32_t> & positions,
    int64_t seq_len,
    const std::vector<float> & attention_mask);
std::vector<float> dit_velocity(
    DotsTtsRuntime & runtime,
    const std::vector<float> & sequence,
    const std::vector<float> & time_hidden,
    const std::vector<int32_t> & positions,
    int64_t seq_len,
    const std::vector<float> & attention_mask,
    const std::vector<float> & global_condition);

} // namespace debug
} // namespace dots_tts

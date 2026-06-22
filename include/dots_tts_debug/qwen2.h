#pragma once

#include "dots_tts.h"

namespace dots_tts {
namespace debug {

std::vector<float> qwen2_logits(DotsTtsRuntime & runtime, const std::vector<int32_t> & token_ids);
std::vector<float> qwen2_logits_from_hidden(
    DotsTtsRuntime & runtime,
    const std::vector<float> & hidden_states,
    int64_t seq_len);
std::vector<float> qwen2_lm_head_from_final_hidden(
    DotsTtsRuntime & runtime,
    const std::vector<float> & final_hidden,
    int64_t seq_len);
std::vector<float> token_embeddings(DotsTtsRuntime & runtime, const std::vector<int32_t> & token_ids);
Qwen2PrefillOutput qwen2_prefill(
    DotsTtsRuntime & runtime,
    const std::vector<int32_t> & token_ids,
    const std::vector<int32_t> & positions);
Qwen2PrefillOutput qwen2_prefill_from_inputs_embeds(
    DotsTtsRuntime & runtime,
    const std::vector<float> & inputs_embeds,
    const std::vector<int32_t> & positions,
    int64_t seq_len);
Qwen2BlockOutput qwen2_fixed_cache_block(
    DotsTtsRuntime & runtime,
    int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    const std::vector<float> & past_key,
    const std::vector<float> & past_value,
    int64_t active_n_past,
    int64_t max_n_past);
Qwen2FixedCacheOutput qwen2_fixed_cache(
    DotsTtsRuntime & runtime,
    const std::vector<float> & inputs_embeds,
    const std::vector<int32_t> & positions,
    const std::vector<std::vector<float>> & past_keys,
    const std::vector<std::vector<float>> & past_values,
    int64_t active_n_past,
    int64_t max_n_past);
Qwen2SchedulerState qwen2_scheduler_state_from_prefill(
    DotsTtsRuntime & runtime,
    const std::vector<std::vector<float>> & layer_keys,
    const std::vector<std::vector<float>> & layer_values,
    int64_t seq_len,
    int64_t max_seq_len,
    const std::vector<float> & last_hidden,
    const std::vector<float> & last_logits);
Qwen2DecodeStepResult qwen2_scheduler_consume_text_token(
    DotsTtsRuntime & runtime,
    Qwen2SchedulerState & state,
    int32_t token_id);
Qwen2DecodeStepResult qwen2_scheduler_consume_audio_embedding(
    DotsTtsRuntime & runtime,
    Qwen2SchedulerState & state,
    const std::vector<float> & inputs_embeds);
void validate_qwen2_block0_weights(DotsTtsRuntime & runtime);
Qwen2BlockOutput qwen2_prefill_block0(
    DotsTtsRuntime & runtime,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    int64_t seq_len);
Qwen2BlockOutput qwen2_prefill_block(
    DotsTtsRuntime & runtime,
    int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    int64_t seq_len);

} // namespace debug
} // namespace dots_tts

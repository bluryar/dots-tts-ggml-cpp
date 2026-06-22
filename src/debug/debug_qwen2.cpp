#include "dots_tts_internal.h"

namespace dots_tts {
namespace debug {

std::vector<float> qwen2_logits(DotsTtsRuntime & runtime, const std::vector<int32_t> & token_ids) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_qwen2_logits_debug(runtime.impl_->spec, model, token_ids);
}

std::vector<float> qwen2_logits_from_hidden(
    DotsTtsRuntime & runtime,
    const std::vector<float> & hidden_states,
    const int64_t seq_len) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_qwen2_logits_from_hidden_debug(runtime.impl_->spec, model, hidden_states, seq_len);
}

std::vector<float> qwen2_lm_head_from_final_hidden(
    DotsTtsRuntime & runtime,
    const std::vector<float> & final_hidden,
    const int64_t seq_len) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_qwen2_lm_head_from_final_hidden_debug(runtime.impl_->spec, model, final_hidden, seq_len);
}

void validate_qwen2_block0_weights(DotsTtsRuntime & runtime) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    validate_qwen2_block0_weights_debug(runtime.impl_->spec, model);
}

Qwen2BlockOutput qwen2_prefill_block0(
    DotsTtsRuntime & runtime,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    const int64_t seq_len) {
    return qwen2_prefill_block(runtime, 0, hidden_states, positions, seq_len);
}

Qwen2BlockOutput qwen2_prefill_block(
    DotsTtsRuntime & runtime,
    const int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    const int64_t seq_len) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_qwen2_prefill_block_debug(runtime.impl_->spec, model, block_index, hidden_states, positions, seq_len);
}

} // namespace debug
} // namespace dots_tts

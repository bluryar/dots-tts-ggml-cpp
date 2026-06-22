#include "dots_tts_internal.h"

namespace dots_tts {
namespace debug {

std::vector<float> dit_time_embedding(DotsTtsRuntime & runtime, const std::vector<float> & time_hidden, const int64_t batch_size) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_dit_time_embedding_debug(runtime.impl_->spec, model, time_hidden, batch_size);
}

std::vector<float> dit_input_layer(DotsTtsRuntime & runtime, const std::vector<float> & sequence, const int64_t seq_len) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_dit_input_layer_debug(runtime.impl_->spec, model, sequence, seq_len);
}

std::vector<float> dit_final_layer(
    DotsTtsRuntime & runtime,
    const std::vector<float> & hidden_states,
    const std::vector<float> & time_embed,
    const int64_t seq_len) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_dit_final_layer_debug(runtime.impl_->spec, model, hidden_states, time_embed, seq_len);
}

std::vector<float> dit_block(
    DotsTtsRuntime & runtime,
    const int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<float> & time_embed,
    const std::vector<int32_t> & positions,
    const int64_t seq_len,
    const std::vector<float> & attention_mask) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_dit_block_debug(runtime.impl_->spec, model, block_index, hidden_states, time_embed, positions, seq_len, attention_mask);
}

std::vector<float> dit_velocity(
    DotsTtsRuntime & runtime,
    const std::vector<float> & sequence,
    const std::vector<float> & time_hidden,
    const std::vector<int32_t> & positions,
    const int64_t seq_len,
    const std::vector<float> & attention_mask,
    const std::vector<float> & global_condition) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_dit_velocity_debug(
        runtime.impl_->spec,
        model,
        sequence,
        time_hidden,
        positions,
        seq_len,
        attention_mask,
        global_condition);
}

} // namespace debug
} // namespace dots_tts


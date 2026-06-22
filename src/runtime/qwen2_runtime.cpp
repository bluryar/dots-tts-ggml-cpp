#include "dots_tts_internal.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace dots_tts {

void validate_qwen2_decode_state(const DotsTtsSpec & spec, const Qwen2DecodeState & state) {
    if (state.seq_len <= 0) {
        throw Error("qwen2 decode state requires positive seq_len");
    }
    if (state.max_seq_len < state.seq_len) {
        throw Error("qwen2 decode state max_seq_len must cover seq_len");
    }
    if (state.layer_keys.size() != static_cast<size_t>(spec.llm.block_count) ||
        state.layer_values.size() != static_cast<size_t>(spec.llm.block_count)) {
        throw Error("qwen2 decode state layer count does not match metadata");
    }
    const size_t expected =
        static_cast<size_t>(state.seq_len) * static_cast<size_t>(spec.llm.head_count_kv) * static_cast<size_t>(spec.llm.head_dim);
    for (int i = 0; i < spec.llm.block_count; ++i) {
        if (state.layer_keys[static_cast<size_t>(i)].size() != expected ||
            state.layer_values[static_cast<size_t>(i)].size() != expected) {
            throw Error("qwen2 decode state K/V size does not match seq_len * head_count_kv * head_dim");
        }
    }
}

void append_qwen2_current(const DotsTtsSpec & spec, Qwen2DecodeState & state, const Qwen2FixedCacheOutput & out) {
    if (out.current_keys.size() != state.layer_keys.size() || out.current_values.size() != state.layer_values.size()) {
        throw Error("qwen2 current K/V layer count does not match decode state");
    }
    const size_t current_values = static_cast<size_t>(spec.llm.head_count_kv) * static_cast<size_t>(spec.llm.head_dim);
    if (state.seq_len + 1 > state.max_seq_len) {
        throw Error("qwen2 decode state max_seq_len exceeded");
    }
    for (int i = 0; i < spec.llm.block_count; ++i) {
        const size_t index = static_cast<size_t>(i);
        if (out.current_keys[index].size() != current_values || out.current_values[index].size() != current_values) {
            throw Error("qwen2 current K/V size does not match head_count_kv * head_dim");
        }
        state.layer_keys[index].insert(state.layer_keys[index].end(), out.current_keys[index].begin(), out.current_keys[index].end());
        state.layer_values[index].insert(state.layer_values[index].end(), out.current_values[index].begin(), out.current_values[index].end());
    }
    state.seq_len += 1;
}

std::vector<float> DotsTtsRuntime::token_embeddings(const std::vector<int32_t> & token_ids) const {
    if (!impl_->loaded_model) {
        impl_->loaded_model.reset(new DotsTtsLoadedModel(load_model_tensors(impl_->model_path, impl_->options)));
    }
    return run_qwen2_token_embedding_debug(impl_->spec, *impl_->loaded_model, token_ids);
}

Qwen2PrefillOutput DotsTtsRuntime::qwen2_prefill(
    const std::vector<int32_t> & token_ids,
    const std::vector<int32_t> & positions) const {
    if (!impl_->loaded_model) {
        impl_->loaded_model.reset(new DotsTtsLoadedModel(load_model_tensors(impl_->model_path, impl_->options)));
    }
    if (positions.size() != token_ids.size()) {
        throw Error("qwen2 prefill positions must have the same length as token_ids");
    }
    std::vector<float> inputs_embeds;
    {
        RuntimeTraceScope trace(&impl_->options.trace, "generation", "qwen2_prefill_token_embedding");
        inputs_embeds = run_qwen2_token_embedding_debug(impl_->spec, *impl_->loaded_model, token_ids);
    }
    return run_qwen2_prefill_from_inputs_embeds_cached(
        impl_->spec,
        *impl_->loaded_model,
        inputs_embeds,
        positions,
        static_cast<int64_t>(token_ids.size()),
        &impl_->qwen2_prefill_cache,
        &impl_->options.trace);
}

Qwen2PrefillOutput DotsTtsRuntime::qwen2_prefill_from_inputs_embeds(
    const std::vector<float> & inputs_embeds,
    const std::vector<int32_t> & positions,
    const int64_t seq_len) const {
    if (!impl_->loaded_model) {
        impl_->loaded_model.reset(new DotsTtsLoadedModel(load_model_tensors(impl_->model_path, impl_->options)));
    }
    return run_qwen2_prefill_from_inputs_embeds_cached(
        impl_->spec,
        *impl_->loaded_model,
        inputs_embeds,
        positions,
        seq_len,
        &impl_->qwen2_prefill_cache,
        &impl_->options.trace);
}

Qwen2BlockOutput DotsTtsRuntime::qwen2_fixed_cache_block(
    const int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    const std::vector<float> & past_key,
    const std::vector<float> & past_value,
    const int64_t active_n_past,
    const int64_t max_n_past) const {
    if (!impl_->loaded_model) {
        impl_->loaded_model.reset(new DotsTtsLoadedModel(load_model_tensors(impl_->model_path, impl_->options)));
    }
    return run_qwen2_fixed_cache_block_debug(
        impl_->spec,
        *impl_->loaded_model,
        block_index,
        hidden_states,
        positions,
        past_key,
        past_value,
        active_n_past,
        max_n_past);
}

Qwen2FixedCacheOutput DotsTtsRuntime::qwen2_fixed_cache(
    const std::vector<float> & inputs_embeds,
    const std::vector<int32_t> & positions,
    const std::vector<std::vector<float>> & past_keys,
    const std::vector<std::vector<float>> & past_values,
    const int64_t active_n_past,
    const int64_t max_n_past) const {
    if (!impl_->loaded_model) {
        impl_->loaded_model.reset(new DotsTtsLoadedModel(load_model_tensors(impl_->model_path, impl_->options)));
    }
    return run_qwen2_fixed_cache_debug(
        impl_->spec,
        *impl_->loaded_model,
        inputs_embeds,
        positions,
        past_keys,
        past_values,
        active_n_past,
        max_n_past);
}

Qwen2DecodeState DotsTtsRuntime::qwen2_decode_state_from_prefill(
    const std::vector<std::vector<float>> & layer_keys,
    const std::vector<std::vector<float>> & layer_values,
    const int64_t seq_len,
    const int64_t max_seq_len) const {
    Qwen2DecodeState state;
    state.seq_len = seq_len;
    state.max_seq_len = max_seq_len;
    state.layer_keys = layer_keys;
    state.layer_values = layer_values;
    const size_t capacity =
        static_cast<size_t>(max_seq_len) *
        static_cast<size_t>(impl_->spec.llm.head_count_kv) *
        static_cast<size_t>(impl_->spec.llm.head_dim);
    for (int i = 0; i < impl_->spec.llm.block_count; ++i) {
        state.layer_keys[static_cast<size_t>(i)].reserve(capacity);
        state.layer_values[static_cast<size_t>(i)].reserve(capacity);
    }
    validate_qwen2_decode_state(impl_->spec, state);
    return state;
}

Qwen2DecodeStepResult DotsTtsRuntime::qwen2_decode_embedding_step(
    Qwen2DecodeState & state,
    const std::vector<float> & inputs_embeds,
    const bool compute_logits) const {
    if (!impl_->loaded_model) {
        impl_->loaded_model.reset(new DotsTtsLoadedModel(load_model_tensors(impl_->model_path, impl_->options)));
    }
    validate_qwen2_decode_state(impl_->spec, state);
    const std::vector<int32_t> positions{static_cast<int32_t>(state.seq_len)};
    Qwen2FixedCacheOutput out = run_qwen2_fixed_cache_debug(
        impl_->spec,
        *impl_->loaded_model,
        inputs_embeds,
        positions,
        state.layer_keys,
        state.layer_values,
        state.seq_len,
        state.max_seq_len,
        compute_logits);
    {
        RuntimeTraceScope trace(&impl_->options.trace, "generation", "qwen2_audio_feedback_materialize");
        append_qwen2_current(impl_->spec, state, out);
    }
    Qwen2DecodeStepResult result;
    result.inputs_embeds = inputs_embeds;
    result.final_hidden = std::move(out.final_hidden);
    result.logits = std::move(out.logits);
    result.seq_len = state.seq_len;
    return result;
}

Qwen2DecodeStepResult DotsTtsRuntime::qwen2_decode_token_step(
    Qwen2DecodeState & state,
    const int32_t token_id) const {
    if (!impl_->loaded_model) {
        impl_->loaded_model.reset(new DotsTtsLoadedModel(load_model_tensors(impl_->model_path, impl_->options)));
    }
    const std::vector<float> inputs_embeds = run_qwen2_token_embedding_debug(impl_->spec, *impl_->loaded_model, {token_id});
    return qwen2_decode_embedding_step(state, inputs_embeds);
}

Qwen2SchedulerState DotsTtsRuntime::qwen2_scheduler_state_from_prefill(
    const std::vector<std::vector<float>> & layer_keys,
    const std::vector<std::vector<float>> & layer_values,
    const int64_t seq_len,
    const int64_t max_seq_len,
    const std::vector<float> & last_hidden,
    const std::vector<float> & last_logits) const {
    Qwen2SchedulerState state;
    state.llm_state = qwen2_decode_state_from_prefill(layer_keys, layer_values, seq_len, max_seq_len);
    state.last_hidden = last_hidden;
    state.last_logits = last_logits;
    state.position = seq_len;
    return state;
}

Qwen2DecodeStepResult DotsTtsRuntime::qwen2_scheduler_consume_text_token(
    Qwen2SchedulerState & state,
    const int32_t token_id) const {
    Qwen2DecodeStepResult step = qwen2_decode_token_step(state.llm_state, token_id);
    state.last_hidden = step.final_hidden;
    state.last_logits = step.logits;
    state.position += 1;
    return step;
}

Qwen2DecodeStepResult DotsTtsRuntime::qwen2_scheduler_consume_audio_embedding(
    Qwen2SchedulerState & state,
    const std::vector<float> & inputs_embeds) const {
    Qwen2DecodeStepResult step = qwen2_decode_embedding_step(state.llm_state, inputs_embeds, false);
    state.last_hidden = step.final_hidden;
    if (!step.logits.empty()) {
        state.last_logits = step.logits;
    }
    state.position += 1;
    return step;
}

} // namespace dots_tts

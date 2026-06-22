#include "dots_tts_internal.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace dots_tts {

void validate_patch_decode_state(const DotsTtsSpec & spec, const PatchEncoderDecodeState & state) {
    if (state.seq_len < 0) {
        throw Error("patch encoder decode state requires non-negative seq_len");
    }
    if (state.max_seq_len < state.seq_len) {
        throw Error("patch encoder decode state max_seq_len must cover seq_len");
    }
    const size_t tail_values =
        static_cast<size_t>(spec.patch_encoder.in_ds_rate - 1) * static_cast<size_t>(spec.patch_encoder.latent_dim);
    if (state.conv_tail.size() != tail_values) {
        throw Error("patch encoder decode state conv_tail size does not match tail_len * latent_dim");
    }
    if (state.layer_keys.size() != static_cast<size_t>(spec.patch_encoder.block_count) ||
        state.layer_values.size() != static_cast<size_t>(spec.patch_encoder.block_count)) {
        throw Error("patch encoder decode state layer count does not match metadata");
    }
    const size_t expected =
        static_cast<size_t>(state.seq_len) * static_cast<size_t>(spec.patch_encoder.head_count) * static_cast<size_t>(spec.patch_encoder.head_dim);
    for (int i = 0; i < spec.patch_encoder.block_count; ++i) {
        if (state.layer_keys[static_cast<size_t>(i)].size() != expected ||
            state.layer_values[static_cast<size_t>(i)].size() != expected) {
            throw Error("patch encoder decode state K/V size does not match seq_len * head_count * head_dim");
        }
    }
}

void append_patch_current(const DotsTtsSpec & spec, PatchEncoderDecodeState & state, const PatchEncoderFixedCacheOutput & out) {
    if (out.current_keys.size() != state.layer_keys.size() || out.current_values.size() != state.layer_values.size()) {
        throw Error("patch encoder current K/V layer count does not match decode state");
    }
    const int64_t next_seq_len = state.seq_len + spec.patch_encoder.out_ds_rate;
    if (next_seq_len > state.max_seq_len) {
        throw Error("patch encoder decode state max_seq_len exceeded");
    }
    const size_t current_values =
        static_cast<size_t>(spec.patch_encoder.out_ds_rate) *
        static_cast<size_t>(spec.patch_encoder.head_count) *
        static_cast<size_t>(spec.patch_encoder.head_dim);
    for (int i = 0; i < spec.patch_encoder.block_count; ++i) {
        const size_t index = static_cast<size_t>(i);
        if (out.current_keys[index].size() != current_values || out.current_values[index].size() != current_values) {
            throw Error("patch encoder current K/V size does not match out_ds_rate * head_count * head_dim");
        }
        state.layer_keys[index].insert(state.layer_keys[index].end(), out.current_keys[index].begin(), out.current_keys[index].end());
        state.layer_values[index].insert(state.layer_values[index].end(), out.current_values[index].begin(), out.current_values[index].end());
    }
    state.seq_len = next_seq_len;
    state.conv_tail = out.new_conv_tail;
}

PatchEncoderFixedCacheOutput DotsTtsRuntime::patch_encoder_fixed_cache(
    const std::vector<float> & latent_patch,
    const std::vector<float> & conv_tail,
    const std::vector<int32_t> & positions,
    const std::vector<std::vector<float>> & past_keys,
    const std::vector<std::vector<float>> & past_values,
    const int64_t active_n_past,
    const int64_t max_n_past) const {
    if (!impl_->loaded_model) {
        impl_->loaded_model.reset(new DotsTtsLoadedModel(load_model_tensors(impl_->model_path, impl_->options)));
    }
    return run_patch_encoder_fixed_cache_debug(
        impl_->spec,
        *impl_->loaded_model,
        latent_patch,
        conv_tail,
        positions,
        past_keys,
        past_values,
        active_n_past,
        max_n_past);
}

PatchEncoderDecodeState DotsTtsRuntime::patch_encoder_decode_state_zeros(const int64_t max_seq_len) const {
    if (max_seq_len < 0) {
        throw Error("patch encoder decode state max_seq_len must be non-negative");
    }
    PatchEncoderDecodeState state;
    state.seq_len = 0;
    state.max_seq_len = max_seq_len;
    state.conv_tail.assign(
        static_cast<size_t>(impl_->spec.patch_encoder.in_ds_rate - 1) *
        static_cast<size_t>(impl_->spec.patch_encoder.latent_dim),
        0.0f);
    state.layer_keys.resize(static_cast<size_t>(impl_->spec.patch_encoder.block_count));
    state.layer_values.resize(static_cast<size_t>(impl_->spec.patch_encoder.block_count));
    const size_t capacity =
        static_cast<size_t>(max_seq_len) *
        static_cast<size_t>(impl_->spec.patch_encoder.head_count) *
        static_cast<size_t>(impl_->spec.patch_encoder.head_dim);
    for (int i = 0; i < impl_->spec.patch_encoder.block_count; ++i) {
        state.layer_keys[static_cast<size_t>(i)].reserve(capacity);
        state.layer_values[static_cast<size_t>(i)].reserve(capacity);
    }
    validate_patch_decode_state(impl_->spec, state);
    return state;
}

PatchEncoderDecodeStepResult DotsTtsRuntime::patch_encoder_decode_patch_step(
    PatchEncoderDecodeState & state,
    const std::vector<float> & latent_patch) const {
    return patch_encoder_decode_patch_step_raw(state, latent_patch.data(), latent_patch.size());
}

PatchEncoderDecodeStepResult DotsTtsRuntime::patch_encoder_decode_patch_step_raw(
    PatchEncoderDecodeState & state,
    const float * latent_patch,
    const size_t latent_patch_values) const {
    if (!impl_->loaded_model) {
        impl_->loaded_model.reset(new DotsTtsLoadedModel(load_model_tensors(impl_->model_path, impl_->options)));
    }
    validate_patch_decode_state(impl_->spec, state);
    const size_t expected_values =
        static_cast<size_t>(impl_->spec.patch_encoder.patch_size) *
        static_cast<size_t>(impl_->spec.patch_encoder.latent_dim);
    if (latent_patch_values != expected_values) {
        throw Error("patch encoder decode patch step expected latent_patch size patch_size * latent_dim");
    }
    if (latent_patch == nullptr && latent_patch_values != 0) {
        throw Error("patch encoder decode patch step requires non-null latent_patch data");
    }
    std::vector<int32_t> positions(static_cast<size_t>(impl_->spec.patch_encoder.out_ds_rate));
    for (int i = 0; i < impl_->spec.patch_encoder.out_ds_rate; ++i) {
        positions[static_cast<size_t>(i)] = static_cast<int32_t>(state.seq_len + i);
    }
    PatchEncoderFixedCacheOutput out = run_patch_encoder_fixed_cache_debug_raw(
        impl_->spec,
        *impl_->loaded_model,
        latent_patch,
        latent_patch_values,
        state.conv_tail,
        positions,
        state.layer_keys,
        state.layer_values,
        state.seq_len,
        state.max_seq_len);
    PatchEncoderDecodeStepResult result;
    result.embedding = out.embedding;
    result.new_conv_tail = out.new_conv_tail;
    {
        RuntimeTraceScope trace(&impl_->options.trace, "generation", "patch_encoder_feedback_materialize");
        append_patch_current(impl_->spec, state, out);
    }
    result.seq_len = state.seq_len;
    return result;
}

} // namespace dots_tts

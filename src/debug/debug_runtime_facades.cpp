#include "dots_tts_debug.h"
#include "dots_tts_internal.h"

namespace dots_tts {
namespace debug {

std::vector<float> token_embeddings(DotsTtsRuntime & runtime, const std::vector<int32_t> & token_ids) {
    return RuntimeAccess::debug_token_embeddings(runtime, token_ids);
}

Qwen2PrefillOutput qwen2_prefill(
    DotsTtsRuntime & runtime,
    const std::vector<int32_t> & token_ids,
    const std::vector<int32_t> & positions) {
    return RuntimeAccess::debug_qwen2_prefill(runtime, token_ids, positions);
}

Qwen2PrefillOutput qwen2_prefill_from_inputs_embeds(
    DotsTtsRuntime & runtime,
    const std::vector<float> & inputs_embeds,
    const std::vector<int32_t> & positions,
    const int64_t seq_len) {
    return RuntimeAccess::debug_qwen2_prefill_from_inputs_embeds(runtime, inputs_embeds, positions, seq_len);
}

Qwen2BlockOutput qwen2_fixed_cache_block(
    DotsTtsRuntime & runtime,
    const int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    const std::vector<float> & past_key,
    const std::vector<float> & past_value,
    const int64_t active_n_past,
    const int64_t max_n_past) {
    return RuntimeAccess::debug_qwen2_fixed_cache_block(
        runtime,
        block_index,
        hidden_states,
        positions,
        past_key,
        past_value,
        active_n_past,
        max_n_past);
}

Qwen2FixedCacheOutput qwen2_fixed_cache(
    DotsTtsRuntime & runtime,
    const std::vector<float> & inputs_embeds,
    const std::vector<int32_t> & positions,
    const std::vector<std::vector<float>> & past_keys,
    const std::vector<std::vector<float>> & past_values,
    const int64_t active_n_past,
    const int64_t max_n_past) {
    return RuntimeAccess::debug_qwen2_fixed_cache(runtime, inputs_embeds, positions, past_keys, past_values, active_n_past, max_n_past);
}

PatchEncoderFixedCacheOutput patch_encoder_fixed_cache(
    DotsTtsRuntime & runtime,
    const std::vector<float> & latent_patch,
    const std::vector<float> & conv_tail,
    const std::vector<int32_t> & positions,
    const std::vector<std::vector<float>> & past_keys,
    const std::vector<std::vector<float>> & past_values,
    const int64_t active_n_past,
    const int64_t max_n_past) {
    return RuntimeAccess::debug_patch_encoder_fixed_cache(
        runtime,
        latent_patch,
        conv_tail,
        positions,
        past_keys,
        past_values,
        active_n_past,
        max_n_past);
}

std::vector<float> core_project_hidden(DotsTtsRuntime & runtime, const std::vector<float> & hidden_states, const int64_t seq_len) {
    return RuntimeAccess::debug_core_project_hidden(runtime, hidden_states, seq_len);
}

std::vector<float> core_project_latent(DotsTtsRuntime & runtime, const std::vector<float> & latents, const int64_t seq_len) {
    return RuntimeAccess::debug_core_project_latent(runtime, latents, seq_len);
}

std::vector<float> flow_matching_time_hiddens(DotsTtsRuntime & runtime, const int num_steps) {
    return RuntimeAccess::debug_flow_matching_time_hiddens(runtime, num_steps);
}

FmAssemblyOutput fm_assemble_from_projected(DotsTtsRuntime & runtime, const FmAssemblyInput & input) {
    return RuntimeAccess::debug_fm_assemble_from_projected(runtime, input);
}

std::vector<float> eos_logits(DotsTtsRuntime & runtime, const std::vector<float> & hidden_states, const int64_t seq_len) {
    return RuntimeAccess::debug_eos_logits(runtime, hidden_states, seq_len);
}

EosPredictionOutput should_stop_after_current_audio(
    DotsTtsRuntime & runtime,
    const std::vector<float> & hidden_states,
    const int64_t seq_len,
    const float eos_threshold,
    const bool end_flag) {
    return RuntimeAccess::debug_should_stop_after_current_audio(runtime, hidden_states, seq_len, eos_threshold, end_flag);
}

std::vector<float> denormalize_latent(DotsTtsRuntime & runtime, const std::vector<float> & latent) {
    return RuntimeAccess::debug_denormalize_latent(runtime, latent);
}

PromptLatentsOutput sample_prompt_latents_from_distribution(
    DotsTtsRuntime & runtime,
    const std::vector<float> & distribution,
    const std::vector<float> & noise,
    const int64_t frames) {
    return RuntimeAccess::debug_sample_prompt_latents_from_distribution(runtime, distribution, noise, frames);
}

PromptLatentsFromAudioOutput prepare_prompt_latents_from_audio(
    DotsTtsRuntime & runtime,
    const std::string & prompt_audio_path,
    const std::optional<uint64_t> seed) {
    return RuntimeAccess::debug_prepare_prompt_latents_from_audio(runtime, prompt_audio_path, seed);
}

std::vector<float> prompt_encoder_pre(
    DotsTtsRuntime & runtime,
    const std::vector<float> & waveform,
    const int64_t frames,
    int64_t * out_frames) {
    return RuntimeAccess::debug_prompt_encoder_pre(runtime, waveform, frames, out_frames);
}

std::vector<float> prompt_encoder_stage(
    DotsTtsRuntime & runtime,
    const std::vector<float> & values,
    const int stage_index,
    const int64_t frames,
    int64_t * out_frames) {
    return RuntimeAccess::debug_prompt_encoder_stage(runtime, values, stage_index, frames, out_frames);
}

std::vector<float> prompt_encoder_post(
    DotsTtsRuntime & runtime,
    const std::vector<float> & values,
    const int64_t frames,
    int64_t * out_frames) {
    return RuntimeAccess::debug_prompt_encoder_post(runtime, values, frames, out_frames);
}

std::vector<float> prompt_encoder_mi_pre_proj(DotsTtsRuntime & runtime, const std::vector<float> & encoded, const int64_t frames) {
    return RuntimeAccess::debug_prompt_encoder_mi_pre_proj(runtime, encoded, frames);
}

ScheduledPromptPrefillOutput prompt_prefill_schedule(
    DotsTtsRuntime & runtime,
    const std::vector<int32_t> & schedule_ids,
    const std::vector<int32_t> & audio_placeholder_ids,
    const std::vector<float> & prompt_patches,
    const std::vector<float> & prompt_latents,
    const int64_t prompt_patch_count,
    const int64_t max_audio_patch_count) {
    return RuntimeAccess::debug_prompt_prefill_schedule(
        runtime,
        schedule_ids,
        audio_placeholder_ids,
        prompt_patches,
        prompt_latents,
        prompt_patch_count,
        max_audio_patch_count);
}

std::vector<float> vocoder_decoder_inputs(DotsTtsRuntime & runtime, const std::vector<float> & latents, const int64_t frames) {
    return RuntimeAccess::debug_vocoder_decoder_inputs(runtime, latents, frames);
}

std::vector<float> vocoder_conv_pre(DotsTtsRuntime & runtime, const std::vector<float> & decoder_inputs, const int64_t frames) {
    return RuntimeAccess::debug_vocoder_conv_pre(runtime, decoder_inputs, frames);
}

std::vector<float> vocoder_upsample(
    DotsTtsRuntime & runtime,
    const std::vector<float> & hidden,
    const int stage_index,
    const int64_t frames) {
    return RuntimeAccess::debug_vocoder_upsample(runtime, hidden, stage_index, frames);
}

std::vector<float> vocoder_amp_block1(
    DotsTtsRuntime & runtime,
    const std::vector<float> & hidden,
    const int block_index,
    const int kernel_index,
    const int64_t frames) {
    return RuntimeAccess::debug_vocoder_amp_block1(runtime, hidden, block_index, kernel_index, frames);
}

std::vector<float> vocoder_resblock_stage(
    DotsTtsRuntime & runtime,
    const std::vector<float> & hidden,
    const int stage_index,
    const int64_t frames) {
    return RuntimeAccess::debug_vocoder_resblock_stage(runtime, hidden, stage_index, frames);
}

std::vector<float> vocoder_activation_post_upsample(DotsTtsRuntime & runtime, const std::vector<float> & values, const int64_t frames) {
    return RuntimeAccess::debug_vocoder_activation_post_upsample(runtime, values, frames);
}

std::vector<float> vocoder_activation_post_snake(DotsTtsRuntime & runtime, const std::vector<float> & values, const int64_t frames) {
    return RuntimeAccess::debug_vocoder_activation_post_snake(runtime, values, frames);
}

std::vector<float> vocoder_activation_post_downsample(DotsTtsRuntime & runtime, const std::vector<float> & values, const int64_t frames) {
    return RuntimeAccess::debug_vocoder_activation_post_downsample(runtime, values, frames);
}

std::vector<float> vocoder_conv_post(DotsTtsRuntime & runtime, const std::vector<float> & hidden, const int64_t frames) {
    return RuntimeAccess::debug_vocoder_conv_post(runtime, hidden, frames);
}

std::vector<float> vocoder_final_activation(DotsTtsRuntime & runtime, const std::vector<float> & waveform, const int64_t frames) {
    return RuntimeAccess::debug_vocoder_final_activation(runtime, waveform, frames);
}

Audio vocoder_decode_generated_latents(DotsTtsRuntime & runtime, const std::vector<float> & latents, const int64_t frames) {
    return RuntimeAccess::debug_vocoder_decode_generated_latents(runtime, latents, frames);
}

ScheduledLatentOutput prefill_and_generate_latent(
    DotsTtsRuntime & runtime,
    const std::vector<int32_t> & prefill_token_ids,
    const std::vector<int32_t> & prefill_positions,
    const std::vector<float> & z0,
    const std::vector<float> & time_hiddens,
    const float guidance_scale,
    const int64_t max_audio_patch_count,
    const bool optimized_decode_inputs,
    const std::vector<float> & global_condition) {
    return RuntimeAccess::debug_prefill_and_generate_latent(
        runtime,
        prefill_token_ids,
        prefill_positions,
        z0,
        time_hiddens,
        guidance_scale,
        max_audio_patch_count,
        optimized_decode_inputs,
        global_condition);
}

ScheduledLatentChainOutput forced_audio_chain(
    DotsTtsRuntime & runtime,
    const std::vector<int32_t> & prefill_token_ids,
    const std::vector<int32_t> & prefill_positions,
    const std::vector<float> & z0_patches,
    const std::vector<float> & time_hiddens,
    const float guidance_scale,
    const int64_t max_audio_patch_count,
    const bool optimized_decode_inputs,
    const std::vector<float> & global_condition) {
    return RuntimeAccess::debug_forced_audio_chain(
        runtime,
        prefill_token_ids,
        prefill_positions,
        z0_patches,
        time_hiddens,
        guidance_scale,
        max_audio_patch_count,
        optimized_decode_inputs,
        global_condition);
}

StreamingScheduleOutput run_streaming_schedule(
    DotsTtsRuntime & runtime,
    const std::vector<int32_t> & schedule_ids,
    const std::vector<int32_t> & audio_placeholder_ids,
    const std::vector<float> & z0_patches,
    const std::vector<float> & time_hiddens,
    const float guidance_scale,
    const float eos_threshold,
    const int64_t max_audio_patch_count,
    const bool optimized_decode_inputs,
    const std::vector<float> & global_condition) {
    return RuntimeAccess::debug_run_streaming_schedule(
        runtime,
        schedule_ids,
        audio_placeholder_ids,
        z0_patches,
        time_hiddens,
        guidance_scale,
        eos_threshold,
        max_audio_patch_count,
        optimized_decode_inputs,
        global_condition);
}

StreamingScheduleOutput run_prompt_prefilled_streaming_schedule(
    DotsTtsRuntime & runtime,
    const std::vector<int32_t> & schedule_ids,
    const std::vector<int32_t> & audio_placeholder_ids,
    const std::vector<float> & prompt_patches,
    const std::vector<float> & prompt_latents,
    const int64_t prompt_patch_count,
    const std::vector<float> & z0_patches,
    const std::vector<float> & time_hiddens,
    const float guidance_scale,
    const float eos_threshold,
    const int64_t max_audio_patch_count,
    const bool optimized_decode_inputs,
    const std::vector<float> & global_condition) {
    return RuntimeAccess::debug_run_prompt_prefilled_streaming_schedule(
        runtime,
        schedule_ids,
        audio_placeholder_ids,
        prompt_patches,
        prompt_latents,
        prompt_patch_count,
        z0_patches,
        time_hiddens,
        guidance_scale,
        eos_threshold,
        max_audio_patch_count,
        optimized_decode_inputs,
        global_condition);
}

DiTSolverOutput run_dit_euler_solver(
    DotsTtsRuntime & runtime,
    const std::vector<float> & z0,
    const std::vector<float> & input_sequence,
    const std::vector<float> & cfg_sequence,
    const std::vector<float> & time_hiddens,
    const std::vector<int32_t> & positions,
    const int64_t seq_len,
    const int64_t step_count,
    const float guidance_scale,
    const std::vector<float> & attention_mask,
    const std::vector<float> & global_condition) {
    return RuntimeAccess::run_dit_euler_solver(
        runtime,
        z0,
        input_sequence,
        cfg_sequence,
        time_hiddens,
        positions,
        seq_len,
        step_count,
        guidance_scale,
        attention_mask,
        global_condition);
}

GenerationState generation_state_from_prefill(
    DotsTtsRuntime & runtime,
    const std::vector<std::vector<float>> & llm_layer_keys,
    const std::vector<std::vector<float>> & llm_layer_values,
    const int64_t llm_seq_len,
    const int64_t llm_max_seq_len,
    const int64_t patch_max_seq_len,
    const std::vector<float> & last_hidden,
    const std::vector<float> & last_logits) {
    return RuntimeAccess::generation_state_from_prefill(
        runtime,
        llm_layer_keys,
        llm_layer_values,
        llm_seq_len,
        llm_max_seq_len,
        patch_max_seq_len,
        last_hidden,
        last_logits);
}

GenerationStepResult generation_consume_text_token(DotsTtsRuntime & runtime, GenerationState & state, const int32_t token_id) {
    return RuntimeAccess::generation_consume_text_token(runtime, state, token_id);
}

GenerationStepResult generation_consume_audio_patch(
    DotsTtsRuntime & runtime,
    GenerationState & state,
    const std::vector<float> & latent_patch) {
    return RuntimeAccess::generation_consume_audio_patch(runtime, state, latent_patch);
}

Qwen2SchedulerState qwen2_scheduler_state_from_prefill(
    DotsTtsRuntime & runtime,
    const std::vector<std::vector<float>> & layer_keys,
    const std::vector<std::vector<float>> & layer_values,
    const int64_t seq_len,
    const int64_t max_seq_len,
    const std::vector<float> & last_hidden,
    const std::vector<float> & last_logits) {
    return RuntimeAccess::qwen2_scheduler_state_from_prefill(
        runtime,
        layer_keys,
        layer_values,
        seq_len,
        max_seq_len,
        last_hidden,
        last_logits);
}

Qwen2DecodeStepResult qwen2_scheduler_consume_text_token(
    DotsTtsRuntime & runtime,
    Qwen2SchedulerState & state,
    const int32_t token_id) {
    return RuntimeAccess::qwen2_scheduler_consume_text_token(runtime, state, token_id);
}

Qwen2DecodeStepResult qwen2_scheduler_consume_audio_embedding(
    DotsTtsRuntime & runtime,
    Qwen2SchedulerState & state,
    const std::vector<float> & inputs_embeds) {
    return RuntimeAccess::qwen2_scheduler_consume_audio_embedding(runtime, state, inputs_embeds);
}

std::vector<float> RuntimeAccess::debug_token_embeddings(DotsTtsRuntime & runtime, const std::vector<int32_t> & token_ids) {
    return run_qwen2_token_embedding_debug(runtime.impl_->spec, runtime.impl_->ensure_loaded_model(), token_ids);
}

Qwen2PrefillOutput RuntimeAccess::debug_qwen2_prefill(
    DotsTtsRuntime & runtime,
    const std::vector<int32_t> & token_ids,
    const std::vector<int32_t> & positions) {
    return run_qwen2_prefill_debug(runtime.impl_->spec, runtime.impl_->ensure_loaded_model(), token_ids, positions);
}

Qwen2PrefillOutput RuntimeAccess::debug_qwen2_prefill_from_inputs_embeds(
    DotsTtsRuntime & runtime,
    const std::vector<float> & inputs_embeds,
    const std::vector<int32_t> & positions,
    const int64_t seq_len) {
    return run_qwen2_prefill_from_inputs_embeds_debug(runtime.impl_->spec, runtime.impl_->ensure_loaded_model(), inputs_embeds, positions, seq_len);
}

Qwen2BlockOutput RuntimeAccess::debug_qwen2_fixed_cache_block(
    DotsTtsRuntime & runtime,
    const int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    const std::vector<float> & past_key,
    const std::vector<float> & past_value,
    const int64_t active_n_past,
    const int64_t max_n_past) {
    return run_qwen2_fixed_cache_block_debug(runtime.impl_->spec, runtime.impl_->ensure_loaded_model(), block_index, hidden_states, positions, past_key, past_value, active_n_past, max_n_past);
}

Qwen2FixedCacheOutput RuntimeAccess::debug_qwen2_fixed_cache(
    DotsTtsRuntime & runtime,
    const std::vector<float> & inputs_embeds,
    const std::vector<int32_t> & positions,
    const std::vector<std::vector<float>> & past_keys,
    const std::vector<std::vector<float>> & past_values,
    const int64_t active_n_past,
    const int64_t max_n_past) {
    return run_qwen2_fixed_cache_debug(runtime.impl_->spec, runtime.impl_->ensure_loaded_model(), inputs_embeds, positions, past_keys, past_values, active_n_past, max_n_past);
}

PatchEncoderFixedCacheOutput RuntimeAccess::debug_patch_encoder_fixed_cache(
    DotsTtsRuntime & runtime,
    const std::vector<float> & latent_patch,
    const std::vector<float> & conv_tail,
    const std::vector<int32_t> & positions,
    const std::vector<std::vector<float>> & past_keys,
    const std::vector<std::vector<float>> & past_values,
    const int64_t active_n_past,
    const int64_t max_n_past) {
    return run_patch_encoder_fixed_cache_debug(runtime.impl_->spec, runtime.impl_->ensure_loaded_model(), latent_patch, conv_tail, positions, past_keys, past_values, active_n_past, max_n_past);
}

std::vector<float> RuntimeAccess::debug_core_project_hidden(DotsTtsRuntime & runtime, const std::vector<float> & hidden_states, const int64_t seq_len) {
    return runtime.core_project_hidden(hidden_states, seq_len);
}

std::vector<float> RuntimeAccess::debug_core_project_latent(DotsTtsRuntime & runtime, const std::vector<float> & latents, const int64_t seq_len) {
    return runtime.core_project_latent(latents, seq_len);
}

std::vector<float> RuntimeAccess::debug_flow_matching_time_hiddens(DotsTtsRuntime & runtime, const int num_steps) {
    return runtime.flow_matching_time_hiddens(num_steps);
}

FmAssemblyOutput RuntimeAccess::debug_fm_assemble_from_projected(DotsTtsRuntime & runtime, const FmAssemblyInput & input) {
    return runtime.fm_assemble_from_projected(input);
}

std::vector<float> RuntimeAccess::debug_eos_logits(DotsTtsRuntime & runtime, const std::vector<float> & hidden_states, const int64_t seq_len) {
    return runtime.eos_logits(hidden_states, seq_len);
}

EosPredictionOutput RuntimeAccess::debug_should_stop_after_current_audio(
    DotsTtsRuntime & runtime,
    const std::vector<float> & hidden_states,
    const int64_t seq_len,
    const float eos_threshold,
    const bool end_flag) {
    return runtime.should_stop_after_current_audio(hidden_states, seq_len, eos_threshold, end_flag);
}

std::vector<float> RuntimeAccess::debug_denormalize_latent(DotsTtsRuntime & runtime, const std::vector<float> & latent) {
    return runtime.denormalize_latent(latent);
}

PromptLatentsOutput RuntimeAccess::debug_sample_prompt_latents_from_distribution(
    DotsTtsRuntime & runtime,
    const std::vector<float> & distribution,
    const std::vector<float> & noise,
    const int64_t frames) {
    return runtime.sample_prompt_latents_from_distribution(distribution, noise, frames);
}

PromptLatentsFromAudioOutput RuntimeAccess::debug_prepare_prompt_latents_from_audio(
    DotsTtsRuntime & runtime,
    const std::string & prompt_audio_path,
    const std::optional<uint64_t> seed) {
    return runtime.prepare_prompt_latents_from_audio(prompt_audio_path, seed);
}

std::vector<float> RuntimeAccess::debug_prompt_encoder_pre(
    DotsTtsRuntime & runtime,
    const std::vector<float> & waveform,
    const int64_t frames,
    int64_t * out_frames) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_prompt_encoder_pre(runtime.impl_->spec, model, waveform, frames, out_frames);
}

std::vector<float> RuntimeAccess::debug_prompt_encoder_stage(
    DotsTtsRuntime & runtime,
    const std::vector<float> & values,
    const int stage_index,
    const int64_t frames,
    int64_t * out_frames) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_prompt_encoder_stage(runtime.impl_->spec, model, values, stage_index, frames, out_frames);
}

std::vector<float> RuntimeAccess::debug_prompt_encoder_post(
    DotsTtsRuntime & runtime,
    const std::vector<float> & values,
    const int64_t frames,
    int64_t * out_frames) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_prompt_encoder_post(runtime.impl_->spec, model, values, frames, out_frames);
}

std::vector<float> RuntimeAccess::debug_prompt_encoder_mi_pre_proj(DotsTtsRuntime & runtime, const std::vector<float> & encoded, const int64_t frames) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_prompt_encoder_mi_pre_proj(runtime.impl_->spec, model, encoded, frames);
}

ScheduledPromptPrefillOutput RuntimeAccess::debug_prompt_prefill_schedule(
    DotsTtsRuntime & runtime,
    const std::vector<int32_t> & schedule_ids,
    const std::vector<int32_t> & audio_placeholder_ids,
    const std::vector<float> & prompt_patches,
    const std::vector<float> & prompt_latents,
    const int64_t prompt_patch_count,
    const int64_t max_audio_patch_count) {
    return runtime.prompt_prefill_schedule(schedule_ids, audio_placeholder_ids, prompt_patches, prompt_latents, prompt_patch_count, max_audio_patch_count);
}

std::vector<float> RuntimeAccess::debug_vocoder_decoder_inputs(DotsTtsRuntime & runtime, const std::vector<float> & latents, const int64_t frames) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_vocoder_decoder_inputs(runtime.impl_->spec, model, latents, frames);
}

std::vector<float> RuntimeAccess::debug_vocoder_conv_pre(DotsTtsRuntime & runtime, const std::vector<float> & decoder_inputs, const int64_t frames) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_vocoder_conv_pre(runtime.impl_->spec, model, decoder_inputs, frames);
}

std::vector<float> RuntimeAccess::debug_vocoder_upsample(DotsTtsRuntime & runtime, const std::vector<float> & hidden, const int stage_index, const int64_t frames) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_vocoder_upsample(runtime.impl_->spec, model, hidden, stage_index, frames);
}

std::vector<float> RuntimeAccess::debug_vocoder_amp_block1(
    DotsTtsRuntime & runtime,
    const std::vector<float> & hidden,
    const int block_index,
    const int kernel_index,
    const int64_t frames) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_vocoder_amp_block1(runtime.impl_->spec, model, hidden, block_index, kernel_index, frames);
}

std::vector<float> RuntimeAccess::debug_vocoder_resblock_stage(DotsTtsRuntime & runtime, const std::vector<float> & hidden, const int stage_index, const int64_t frames) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_vocoder_resblock_stage(runtime.impl_->spec, model, hidden, stage_index, frames);
}

std::vector<float> RuntimeAccess::debug_vocoder_activation_post_upsample(DotsTtsRuntime & runtime, const std::vector<float> & values, const int64_t frames) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_vocoder_activation_post_upsample(runtime.impl_->spec, model, values, frames);
}

std::vector<float> RuntimeAccess::debug_vocoder_activation_post_snake(DotsTtsRuntime & runtime, const std::vector<float> & values, const int64_t frames) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_vocoder_activation_post_snake(runtime.impl_->spec, model, values, frames);
}

std::vector<float> RuntimeAccess::debug_vocoder_activation_post_downsample(DotsTtsRuntime & runtime, const std::vector<float> & values, const int64_t frames) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_vocoder_activation_post_downsample(runtime.impl_->spec, model, values, frames);
}

std::vector<float> RuntimeAccess::debug_vocoder_conv_post(DotsTtsRuntime & runtime, const std::vector<float> & hidden, const int64_t frames) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_vocoder_conv_post(runtime.impl_->spec, model, hidden, frames);
}

std::vector<float> RuntimeAccess::debug_vocoder_final_activation(DotsTtsRuntime & runtime, const std::vector<float> & waveform, const int64_t frames) {
    return run_vocoder_final_activation(runtime.impl_->spec, waveform, frames);
}

Audio RuntimeAccess::debug_vocoder_decode_generated_latents(DotsTtsRuntime & runtime, const std::vector<float> & latents, const int64_t frames) {
    if (frames <= 0) {
        throw Error("vocoder decode debug requires positive frames");
    }
    if (frames % runtime.impl_->spec.patch_size != 0) {
        throw Error("vocoder decode debug frames must be a multiple of patch_size");
    }
    if (latents.size() != static_cast<size_t>(frames) * static_cast<size_t>(runtime.impl_->spec.latent_dim)) {
        throw Error("vocoder decode debug latents size must be frames * latent_dim");
    }
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    LatentGenerationInfo latent;
    latent.audio_patches_denormalized = latents;
    latent.patch_size = runtime.impl_->spec.patch_size;
    latent.latent_dim = runtime.impl_->spec.latent_dim;
    latent.emitted_audio_patch_count = frames / runtime.impl_->spec.patch_size;
    return run_audio_vae_decode_generated_latents(runtime.impl_->spec, model, latent);
}

ScheduledLatentOutput RuntimeAccess::debug_prefill_and_generate_latent(
    DotsTtsRuntime & runtime,
    const std::vector<int32_t> & prefill_token_ids,
    const std::vector<int32_t> & prefill_positions,
    const std::vector<float> & z0,
    const std::vector<float> & time_hiddens,
    const float guidance_scale,
    const int64_t max_audio_patch_count,
    const bool optimized_decode_inputs,
    const std::vector<float> & global_condition) {
    return runtime.prefill_and_generate_latent(prefill_token_ids, prefill_positions, z0, time_hiddens, guidance_scale, max_audio_patch_count, optimized_decode_inputs, global_condition);
}

ScheduledLatentChainOutput RuntimeAccess::debug_forced_audio_chain(
    DotsTtsRuntime & runtime,
    const std::vector<int32_t> & prefill_token_ids,
    const std::vector<int32_t> & prefill_positions,
    const std::vector<float> & z0_patches,
    const std::vector<float> & time_hiddens,
    const float guidance_scale,
    const int64_t max_audio_patch_count,
    const bool optimized_decode_inputs,
    const std::vector<float> & global_condition) {
    return runtime.forced_audio_chain(prefill_token_ids, prefill_positions, z0_patches, time_hiddens, guidance_scale, max_audio_patch_count, optimized_decode_inputs, global_condition);
}

StreamingScheduleOutput RuntimeAccess::debug_run_streaming_schedule(
    DotsTtsRuntime & runtime,
    const std::vector<int32_t> & schedule_ids,
    const std::vector<int32_t> & audio_placeholder_ids,
    const std::vector<float> & z0_patches,
    const std::vector<float> & time_hiddens,
    const float guidance_scale,
    const float eos_threshold,
    const int64_t max_audio_patch_count,
    const bool optimized_decode_inputs,
    const std::vector<float> & global_condition) {
    return runtime.run_streaming_schedule(schedule_ids, audio_placeholder_ids, z0_patches, time_hiddens, guidance_scale, eos_threshold, max_audio_patch_count, optimized_decode_inputs, global_condition);
}

StreamingScheduleOutput RuntimeAccess::debug_run_prompt_prefilled_streaming_schedule(
    DotsTtsRuntime & runtime,
    const std::vector<int32_t> & schedule_ids,
    const std::vector<int32_t> & audio_placeholder_ids,
    const std::vector<float> & prompt_patches,
    const std::vector<float> & prompt_latents,
    const int64_t prompt_patch_count,
    const std::vector<float> & z0_patches,
    const std::vector<float> & time_hiddens,
    const float guidance_scale,
    const float eos_threshold,
    const int64_t max_audio_patch_count,
    const bool optimized_decode_inputs,
    const std::vector<float> & global_condition) {
    return runtime.run_prompt_prefilled_streaming_schedule(schedule_ids, audio_placeholder_ids, prompt_patches, prompt_latents, prompt_patch_count, z0_patches, time_hiddens, guidance_scale, eos_threshold, max_audio_patch_count, optimized_decode_inputs, global_condition);
}

DiTSolverOutput RuntimeAccess::run_dit_euler_solver(
    DotsTtsRuntime & runtime,
    const std::vector<float> & z0,
    const std::vector<float> & input_sequence,
    const std::vector<float> & cfg_sequence,
    const std::vector<float> & time_hiddens,
    const std::vector<int32_t> & positions,
    const int64_t seq_len,
    const int64_t step_count,
    const float guidance_scale,
    const std::vector<float> & attention_mask,
    const std::vector<float> & global_condition) {
    return runtime.run_dit_euler_solver(
        z0,
        input_sequence,
        cfg_sequence,
        time_hiddens,
        positions,
        seq_len,
        step_count,
        guidance_scale,
        attention_mask,
        global_condition);
}

GenerationState RuntimeAccess::generation_state_from_prefill(
    DotsTtsRuntime & runtime,
    const std::vector<std::vector<float>> & llm_layer_keys,
    const std::vector<std::vector<float>> & llm_layer_values,
    const int64_t llm_seq_len,
    const int64_t llm_max_seq_len,
    const int64_t patch_max_seq_len,
    const std::vector<float> & last_hidden,
    const std::vector<float> & last_logits) {
    return runtime.generation_state_from_prefill(
        llm_layer_keys,
        llm_layer_values,
        llm_seq_len,
        llm_max_seq_len,
        patch_max_seq_len,
        last_hidden,
        last_logits);
}

GenerationStepResult RuntimeAccess::generation_consume_text_token(DotsTtsRuntime & runtime, GenerationState & state, const int32_t token_id) {
    return runtime.generation_consume_text_token(state, token_id);
}

GenerationStepResult RuntimeAccess::generation_consume_audio_patch(
    DotsTtsRuntime & runtime,
    GenerationState & state,
    const std::vector<float> & latent_patch) {
    return runtime.generation_consume_audio_patch(state, latent_patch);
}

Qwen2SchedulerState RuntimeAccess::qwen2_scheduler_state_from_prefill(
    DotsTtsRuntime & runtime,
    const std::vector<std::vector<float>> & layer_keys,
    const std::vector<std::vector<float>> & layer_values,
    const int64_t seq_len,
    const int64_t max_seq_len,
    const std::vector<float> & last_hidden,
    const std::vector<float> & last_logits) {
    return runtime.qwen2_scheduler_state_from_prefill(layer_keys, layer_values, seq_len, max_seq_len, last_hidden, last_logits);
}

Qwen2DecodeStepResult RuntimeAccess::qwen2_scheduler_consume_text_token(
    DotsTtsRuntime & runtime,
    Qwen2SchedulerState & state,
    const int32_t token_id) {
    return runtime.qwen2_scheduler_consume_text_token(state, token_id);
}

Qwen2DecodeStepResult RuntimeAccess::qwen2_scheduler_consume_audio_embedding(
    DotsTtsRuntime & runtime,
    Qwen2SchedulerState & state,
    const std::vector<float> & inputs_embeds) {
    return runtime.qwen2_scheduler_consume_audio_embedding(state, inputs_embeds);
}

} // namespace debug
} // namespace dots_tts

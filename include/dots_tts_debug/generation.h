#pragma once

#include "dots_tts.h"

namespace dots_tts {
namespace debug {

DiTSolverOutput run_dit_euler_solver(
    DotsTtsRuntime & runtime,
    const std::vector<float> & z0,
    const std::vector<float> & input_sequence,
    const std::vector<float> & cfg_sequence,
    const std::vector<float> & time_hiddens,
    const std::vector<int32_t> & positions,
    int64_t seq_len,
    int64_t step_count,
    float guidance_scale,
    const std::vector<float> & attention_mask = {},
    const std::vector<float> & global_condition = {});
GenerationState generation_state_from_prefill(
    DotsTtsRuntime & runtime,
    const std::vector<std::vector<float>> & llm_layer_keys,
    const std::vector<std::vector<float>> & llm_layer_values,
    int64_t llm_seq_len,
    int64_t llm_max_seq_len,
    int64_t patch_max_seq_len,
    const std::vector<float> & last_hidden,
    const std::vector<float> & last_logits);
GenerationStepResult generation_consume_text_token(DotsTtsRuntime & runtime, GenerationState & state, int32_t token_id);
GenerationStepResult generation_consume_audio_patch(
    DotsTtsRuntime & runtime,
    GenerationState & state,
    const std::vector<float> & latent_patch);
ScheduledLatentOutput prefill_and_generate_latent(
    DotsTtsRuntime & runtime,
    const std::vector<int32_t> & prefill_token_ids,
    const std::vector<int32_t> & prefill_positions,
    const std::vector<float> & z0,
    const std::vector<float> & time_hiddens,
    float guidance_scale,
    int64_t max_audio_patch_count = 1,
    bool optimized_decode_inputs = false,
    const std::vector<float> & global_condition = {});
ScheduledLatentChainOutput forced_audio_chain(
    DotsTtsRuntime & runtime,
    const std::vector<int32_t> & prefill_token_ids,
    const std::vector<int32_t> & prefill_positions,
    const std::vector<float> & z0_patches,
    const std::vector<float> & time_hiddens,
    float guidance_scale,
    int64_t max_audio_patch_count = 0,
    bool optimized_decode_inputs = false,
    const std::vector<float> & global_condition = {});
StreamingScheduleOutput run_streaming_schedule(
    DotsTtsRuntime & runtime,
    const std::vector<int32_t> & schedule_ids,
    const std::vector<int32_t> & audio_placeholder_ids,
    const std::vector<float> & z0_patches,
    const std::vector<float> & time_hiddens,
    float guidance_scale,
    float eos_threshold = 0.8f,
    int64_t max_audio_patch_count = 0,
    bool optimized_decode_inputs = false,
    const std::vector<float> & global_condition = {});
StreamingScheduleOutput run_prompt_prefilled_streaming_schedule(
    DotsTtsRuntime & runtime,
    const std::vector<int32_t> & schedule_ids,
    const std::vector<int32_t> & audio_placeholder_ids,
    const std::vector<float> & prompt_patches,
    const std::vector<float> & prompt_latents,
    int64_t prompt_patch_count,
    const std::vector<float> & z0_patches,
    const std::vector<float> & time_hiddens,
    float guidance_scale,
    float eos_threshold = 0.8f,
    int64_t max_audio_patch_count = 0,
    bool optimized_decode_inputs = false,
    const std::vector<float> & global_condition = {});

} // namespace debug
} // namespace dots_tts

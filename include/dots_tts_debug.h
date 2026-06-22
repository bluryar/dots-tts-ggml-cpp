#pragma once

// Developer-only parity/debug API.
//
// Product entrypoints should include only dots_tts.h. Fixture and migration
// tools include this aggregate header or one of the narrower component headers
// below.

#include "dots_tts_debug/campplus.h"
#include "dots_tts_debug/core.h"
#include "dots_tts_debug/dit.h"
#include "dots_tts_debug/generation.h"
#include "dots_tts_debug/patch_encoder.h"
#include "dots_tts_debug/prompt.h"
#include "dots_tts_debug/qwen2.h"
#include "dots_tts_debug/vocoder.h"

namespace dots_tts {

using Qwen2BlockDebugOutput = Qwen2BlockOutput;
using Qwen2PrefillDebugOutput = Qwen2PrefillOutput;
using Qwen2FixedCacheDebugOutput = Qwen2FixedCacheOutput;
using PatchEncoderDownsampleDebugOutput = PatchEncoderDownsampleOutput;
using PatchEncoderBlockDebugOutput = PatchEncoderBlockOutput;
using PatchEncoderFixedCacheDebugOutput = PatchEncoderFixedCacheOutput;
using ScheduledPromptPrefillDebugOutput = ScheduledPromptPrefillOutput;
using EosPredictionDebugOutput = EosPredictionOutput;
using PromptLatentsDebugOutput = PromptLatentsOutput;
using PromptLatentsFromAudioDebugOutput = PromptLatentsFromAudioOutput;
using FmAssemblyDebugInput = FmAssemblyInput;
using FmPrefixAssemblyDebugInput = FmPrefixAssemblyInput;
using FmAssemblyDebugOutput = FmAssemblyOutput;
using DiTSolverDebugOutput = DiTSolverOutput;
using ScheduledLatentDebugOutput = ScheduledLatentOutput;
using ScheduledLatentChainStepDebugOutput = ScheduledLatentChainStepOutput;
using ScheduledLatentChainDebugOutput = ScheduledLatentChainOutput;
using StreamingAudioEventDebugOutput = StreamingAudioEventOutput;
using StreamingTextEventDebugOutput = StreamingTextEventOutput;
using StreamingScheduleEventDebugOutput = StreamingScheduleEventOutput;
using StreamingScheduleDebugOutput = StreamingScheduleOutput;

namespace debug {

const char * runtime_debug_api_version();

class RuntimeAccess {
public:
    static std::vector<float> debug_token_embeddings(DotsTtsRuntime & runtime, const std::vector<int32_t> & token_ids);
    static Qwen2PrefillOutput debug_qwen2_prefill(
        DotsTtsRuntime & runtime,
        const std::vector<int32_t> & token_ids,
        const std::vector<int32_t> & positions);
    static Qwen2PrefillOutput debug_qwen2_prefill_from_inputs_embeds(
        DotsTtsRuntime & runtime,
        const std::vector<float> & inputs_embeds,
        const std::vector<int32_t> & positions,
        int64_t seq_len);
    static Qwen2BlockOutput debug_qwen2_fixed_cache_block(
        DotsTtsRuntime & runtime,
        int block_index,
        const std::vector<float> & hidden_states,
        const std::vector<int32_t> & positions,
        const std::vector<float> & past_key,
        const std::vector<float> & past_value,
        int64_t active_n_past,
        int64_t max_n_past);
    static Qwen2FixedCacheOutput debug_qwen2_fixed_cache(
        DotsTtsRuntime & runtime,
        const std::vector<float> & inputs_embeds,
        const std::vector<int32_t> & positions,
        const std::vector<std::vector<float>> & past_keys,
        const std::vector<std::vector<float>> & past_values,
        int64_t active_n_past,
        int64_t max_n_past);
    static PatchEncoderFixedCacheOutput debug_patch_encoder_fixed_cache(
        DotsTtsRuntime & runtime,
        const std::vector<float> & latent_patch,
        const std::vector<float> & conv_tail,
        const std::vector<int32_t> & positions,
        const std::vector<std::vector<float>> & past_keys,
        const std::vector<std::vector<float>> & past_values,
        int64_t active_n_past,
        int64_t max_n_past);
    static std::vector<float> debug_core_project_hidden(DotsTtsRuntime & runtime, const std::vector<float> & hidden_states, int64_t seq_len);
    static std::vector<float> debug_core_project_latent(DotsTtsRuntime & runtime, const std::vector<float> & latents, int64_t seq_len);
    static std::vector<float> debug_flow_matching_time_hiddens(DotsTtsRuntime & runtime, int num_steps);
    static FmAssemblyOutput debug_fm_assemble_from_projected(DotsTtsRuntime & runtime, const FmAssemblyInput & input);
    static std::vector<float> debug_eos_logits(DotsTtsRuntime & runtime, const std::vector<float> & hidden_states, int64_t seq_len);
    static EosPredictionOutput debug_should_stop_after_current_audio(
        DotsTtsRuntime & runtime,
        const std::vector<float> & hidden_states,
        int64_t seq_len,
        float eos_threshold,
        bool end_flag);
    static std::vector<float> debug_denormalize_latent(DotsTtsRuntime & runtime, const std::vector<float> & latent);
    static PromptLatentsOutput debug_sample_prompt_latents_from_distribution(
        DotsTtsRuntime & runtime,
        const std::vector<float> & distribution,
        const std::vector<float> & noise,
        int64_t frames);
    static PromptLatentsFromAudioOutput debug_prepare_prompt_latents_from_audio(
        DotsTtsRuntime & runtime,
        const std::string & prompt_audio_path,
        std::optional<uint64_t> seed);
    static std::vector<float> debug_prompt_encoder_pre(
        DotsTtsRuntime & runtime,
        const std::vector<float> & waveform,
        int64_t frames,
        int64_t * out_frames);
    static std::vector<float> debug_prompt_encoder_stage(
        DotsTtsRuntime & runtime,
        const std::vector<float> & values,
        int stage_index,
        int64_t frames,
        int64_t * out_frames);
    static std::vector<float> debug_prompt_encoder_post(
        DotsTtsRuntime & runtime,
        const std::vector<float> & values,
        int64_t frames,
        int64_t * out_frames);
    static std::vector<float> debug_prompt_encoder_mi_pre_proj(DotsTtsRuntime & runtime, const std::vector<float> & encoded, int64_t frames);
    static ScheduledPromptPrefillOutput debug_prompt_prefill_schedule(
        DotsTtsRuntime & runtime,
        const std::vector<int32_t> & schedule_ids,
        const std::vector<int32_t> & audio_placeholder_ids,
        const std::vector<float> & prompt_patches,
        const std::vector<float> & prompt_latents,
        int64_t prompt_patch_count,
        int64_t max_audio_patch_count);
    static std::vector<float> debug_vocoder_decoder_inputs(DotsTtsRuntime & runtime, const std::vector<float> & latents, int64_t frames);
    static std::vector<float> debug_vocoder_conv_pre(DotsTtsRuntime & runtime, const std::vector<float> & decoder_inputs, int64_t frames);
    static std::vector<float> debug_vocoder_upsample(DotsTtsRuntime & runtime, const std::vector<float> & hidden, int stage_index, int64_t frames);
    static std::vector<float> debug_vocoder_amp_block1(
        DotsTtsRuntime & runtime,
        const std::vector<float> & hidden,
        int block_index,
        int kernel_index,
        int64_t frames);
    static std::vector<float> debug_vocoder_resblock_stage(DotsTtsRuntime & runtime, const std::vector<float> & hidden, int stage_index, int64_t frames);
    static std::vector<float> debug_vocoder_activation_post_upsample(DotsTtsRuntime & runtime, const std::vector<float> & values, int64_t frames);
    static std::vector<float> debug_vocoder_activation_post_snake(DotsTtsRuntime & runtime, const std::vector<float> & values, int64_t frames);
    static std::vector<float> debug_vocoder_activation_post_downsample(DotsTtsRuntime & runtime, const std::vector<float> & values, int64_t frames);
    static std::vector<float> debug_vocoder_conv_post(DotsTtsRuntime & runtime, const std::vector<float> & hidden, int64_t frames);
    static std::vector<float> debug_vocoder_final_activation(DotsTtsRuntime & runtime, const std::vector<float> & waveform, int64_t frames);
    static Audio debug_vocoder_decode_generated_latents(DotsTtsRuntime & runtime, const std::vector<float> & latents, int64_t frames);
    static ScheduledLatentOutput debug_prefill_and_generate_latent(
        DotsTtsRuntime & runtime,
        const std::vector<int32_t> & prefill_token_ids,
        const std::vector<int32_t> & prefill_positions,
        const std::vector<float> & z0,
        const std::vector<float> & time_hiddens,
        float guidance_scale,
        int64_t max_audio_patch_count,
        bool optimized_decode_inputs,
        const std::vector<float> & global_condition);
    static ScheduledLatentChainOutput debug_forced_audio_chain(
        DotsTtsRuntime & runtime,
        const std::vector<int32_t> & prefill_token_ids,
        const std::vector<int32_t> & prefill_positions,
        const std::vector<float> & z0_patches,
        const std::vector<float> & time_hiddens,
        float guidance_scale,
        int64_t max_audio_patch_count,
        bool optimized_decode_inputs,
        const std::vector<float> & global_condition);
    static StreamingScheduleOutput debug_run_streaming_schedule(
        DotsTtsRuntime & runtime,
        const std::vector<int32_t> & schedule_ids,
        const std::vector<int32_t> & audio_placeholder_ids,
        const std::vector<float> & z0_patches,
        const std::vector<float> & time_hiddens,
        float guidance_scale,
        float eos_threshold,
        int64_t max_audio_patch_count,
        bool optimized_decode_inputs,
        const std::vector<float> & global_condition);
    static StreamingScheduleOutput debug_run_prompt_prefilled_streaming_schedule(
        DotsTtsRuntime & runtime,
        const std::vector<int32_t> & schedule_ids,
        const std::vector<int32_t> & audio_placeholder_ids,
        const std::vector<float> & prompt_patches,
        const std::vector<float> & prompt_latents,
        int64_t prompt_patch_count,
        const std::vector<float> & z0_patches,
        const std::vector<float> & time_hiddens,
        float guidance_scale,
        float eos_threshold,
        int64_t max_audio_patch_count,
        bool optimized_decode_inputs,
        const std::vector<float> & global_condition);
    static DiTSolverOutput run_dit_euler_solver(
        DotsTtsRuntime & runtime,
        const std::vector<float> & z0,
        const std::vector<float> & input_sequence,
        const std::vector<float> & cfg_sequence,
        const std::vector<float> & time_hiddens,
        const std::vector<int32_t> & positions,
        int64_t seq_len,
        int64_t step_count,
        float guidance_scale,
        const std::vector<float> & attention_mask,
        const std::vector<float> & global_condition);
    static GenerationState generation_state_from_prefill(
        DotsTtsRuntime & runtime,
        const std::vector<std::vector<float>> & llm_layer_keys,
        const std::vector<std::vector<float>> & llm_layer_values,
        int64_t llm_seq_len,
        int64_t llm_max_seq_len,
        int64_t patch_max_seq_len,
        const std::vector<float> & last_hidden,
        const std::vector<float> & last_logits);
    static GenerationStepResult generation_consume_text_token(DotsTtsRuntime & runtime, GenerationState & state, int32_t token_id);
    static GenerationStepResult generation_consume_audio_patch(
        DotsTtsRuntime & runtime,
        GenerationState & state,
        const std::vector<float> & latent_patch);
    static Qwen2SchedulerState qwen2_scheduler_state_from_prefill(
        DotsTtsRuntime & runtime,
        const std::vector<std::vector<float>> & layer_keys,
        const std::vector<std::vector<float>> & layer_values,
        int64_t seq_len,
        int64_t max_seq_len,
        const std::vector<float> & last_hidden,
        const std::vector<float> & last_logits);
    static Qwen2DecodeStepResult qwen2_scheduler_consume_text_token(
        DotsTtsRuntime & runtime,
        Qwen2SchedulerState & state,
        int32_t token_id);
    static Qwen2DecodeStepResult qwen2_scheduler_consume_audio_embedding(
        DotsTtsRuntime & runtime,
        Qwen2SchedulerState & state,
        const std::vector<float> & inputs_embeds);
};

} // namespace debug
} // namespace dots_tts

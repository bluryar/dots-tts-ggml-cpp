#pragma once

#include "dots_tts.h"

namespace dots_tts {
namespace debug {

PromptLatentsOutput sample_prompt_latents_from_distribution(
    DotsTtsRuntime & runtime,
    const std::vector<float> & distribution,
    const std::vector<float> & noise,
    int64_t frames);
PromptLatentsFromAudioOutput prepare_prompt_latents_from_audio(
    DotsTtsRuntime & runtime,
    const std::string & prompt_audio_path,
    std::optional<uint64_t> seed = std::nullopt);
std::vector<float> prompt_encoder_pre(
    DotsTtsRuntime & runtime,
    const std::vector<float> & waveform,
    int64_t frames,
    int64_t * out_frames = nullptr);
std::vector<float> prompt_encoder_stage(
    DotsTtsRuntime & runtime,
    const std::vector<float> & values,
    int stage_index,
    int64_t frames,
    int64_t * out_frames = nullptr);
std::vector<float> prompt_encoder_post(
    DotsTtsRuntime & runtime,
    const std::vector<float> & values,
    int64_t frames,
    int64_t * out_frames = nullptr);
std::vector<float> prompt_encoder_mi_pre_proj(DotsTtsRuntime & runtime, const std::vector<float> & encoded, int64_t frames);
ScheduledPromptPrefillOutput prompt_prefill_schedule(
    DotsTtsRuntime & runtime,
    const std::vector<int32_t> & schedule_ids,
    const std::vector<int32_t> & audio_placeholder_ids,
    const std::vector<float> & prompt_patches,
    const std::vector<float> & prompt_latents,
    int64_t prompt_patch_count,
    int64_t max_audio_patch_count = 0);

} // namespace debug
} // namespace dots_tts

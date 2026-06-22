#include "dots_tts_internal.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace dots_tts {

namespace {

class ScopedRuntimeTrace {
public:
    ScopedRuntimeTrace(const std::function<void(const TraceEvent &)> * trace, std::string phase, std::string name)
        : trace_(trace),
          phase_(std::move(phase)),
          name_(std::move(name)),
          begin_(std::chrono::steady_clock::now()) {
        emit(TraceEventKind::StageBegin, 0.0);
    }

    ~ScopedRuntimeTrace() {
        const auto end = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(end - begin_).count();
        emit(TraceEventKind::StageEnd, seconds);
    }

private:
    void emit(const TraceEventKind kind, const double seconds) const {
        if (trace_ == nullptr || !*trace_) {
            return;
        }
        TraceEvent event;
        event.kind = kind;
        event.phase = phase_;
        event.name = name_;
        event.seconds = seconds;
        (*trace_)(event);
    }

    const std::function<void(const TraceEvent &)> * trace_ = nullptr;
    std::string phase_;
    std::string name_;
    std::chrono::steady_clock::time_point begin_;
};

} // namespace

int64_t runtime_vocoder_hop_size(const DotsTtsSpec & spec) {
    if (spec.vocoder.upsample_rates.empty()) {
        throw Error("vocoder upsample_rates metadata is empty");
    }
    int64_t hop = 1;
    for (const int rate : spec.vocoder.upsample_rates) {
        if (rate <= 0) {
            throw Error("vocoder upsample_rates must be positive");
        }
        hop *= rate;
    }
    return hop;
}

std::vector<float> load_prompt_audio_for_vocoder_latents(
    const std::string & path,
    const DotsTtsSpec & spec,
    int * original_samples,
    int * padded_samples) {
    if (spec.vocoder.sample_rate <= 0 || spec.patch_size <= 0) {
        throw Error("prompt latent extraction requires positive vocoder sample_rate and patch_size");
    }
    const int64_t hop = runtime_vocoder_hop_size(spec);
    const int64_t multiple = static_cast<int64_t>(spec.patch_size) * hop;
    if (multiple <= 0 || multiple > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw Error("prompt latent extraction produced invalid patch audio multiple");
    }
    std::vector<float> waveform = load_audio_mono_resampled(
        path,
        spec.vocoder.sample_rate,
        30.0f,
        original_samples);
    const int64_t current = static_cast<int64_t>(waveform.size());
    if (current <= 0) {
        throw Error("prompt audio is empty after load/resample");
    }
    int64_t target = ((current + multiple - 1) / multiple) * multiple;
    if (target <= 0) {
        target = multiple;
    }
    if (target > current) {
        waveform.resize(static_cast<size_t>(target), 0.0f);
    }
    if (padded_samples != nullptr) {
        *padded_samples = static_cast<int>(waveform.size());
    }
    return waveform;
}

std::vector<float> sample_prompt_noise(
    const int64_t frames,
    const int64_t latent_dim,
    const std::optional<uint64_t> & seed) {
    if (frames <= 0 || latent_dim <= 0) {
        throw Error("prompt noise requires positive frames and latent_dim");
    }
    std::vector<float> noise(static_cast<size_t>(frames) * static_cast<size_t>(latent_dim));
    std::mt19937 generator(seed ? static_cast<uint32_t>(*seed) : std::random_device{}());
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (float & value : noise) {
        value = normal(generator);
    }
    return noise;
}

void apply_prompt_encoder_stage_post_activation(std::vector<float> & values) {
    for (float & value : values) {
        if (value < 0.0f) {
            value *= 0.2f;
        }
    }
}

DotsTtsLoadedModel & DotsTtsRuntime::Impl::ensure_loaded_model() const {
    if (!loaded_model) {
        RuntimeTraceScope trace(&options.trace, "runtime", "model_load");
        loaded_model.reset(new DotsTtsLoadedModel(load_model_tensors(model_path, options)));
    }
    return *loaded_model;
}

std::vector<float> DotsTtsRuntime::Impl::build_prompt_global_condition(const GenerationParams & params) const {
    if (params.prompt_audio_path.empty()) {
        return {};
    }
    if (params.config.speaker_scale == 0.0f) {
        return {};
    }
    ScopedRuntimeTrace trace(&options.trace, "prompt", "speaker_global_condition");
    const SpeakerFbankContract contract;
    int original_samples = 0;
    const std::vector<float> waveform = load_audio_mono_resampled(
        params.prompt_audio_path,
        contract.sample_rate,
        30.0f,
        &original_samples);
    (void) original_samples;
    const std::vector<float> fbank = extract_speaker_fbank(waveform, contract.sample_rate, contract);
    if (contract.n_mels <= 0 || fbank.empty() || fbank.size() % static_cast<size_t>(contract.n_mels) != 0) {
        throw Error("prompt audio did not produce a valid speaker fbank");
    }
    const int64_t frames = static_cast<int64_t>(fbank.size() / static_cast<size_t>(contract.n_mels));
    DotsTtsLoadedModel & model = ensure_loaded_model();
    std::vector<float> xvector = run_campplus_xvector_from_fbank_debug(spec, model, fbank, frames);
    const float speaker_scale = params.config.speaker_scale;
    for (float & value : xvector) {
        value *= speaker_scale;
    }
    std::vector<float> global_condition = run_core_xvector_projection_debug(spec, model, xvector, 1);
    if (global_condition.size() != static_cast<size_t>(spec.dit.hidden_size)) {
        throw Error("prompt speaker global_condition size does not match dit hidden_size");
    }
    return global_condition;
}
PromptLatentsOutput DotsTtsRuntime::sample_prompt_latents_from_distribution(
    const std::vector<float> & distribution,
    const std::vector<float> & noise,
    const int64_t frames) const {
    const int64_t latent_dim = impl_->spec.latent_dim;
    const int64_t patch_size = impl_->spec.patch_size;
    if (frames <= 0 || latent_dim <= 0 || patch_size <= 0) {
        throw Error("prompt latent sampling requires positive frames, latent_dim, and patch_size");
    }
    if (distribution.size() != static_cast<size_t>(frames) * static_cast<size_t>(latent_dim) * 2U) {
        throw Error("prompt latent distribution size must be frames * 2 * latent_dim");
    }
    if (noise.size() != static_cast<size_t>(frames) * static_cast<size_t>(latent_dim)) {
        throw Error("prompt latent noise size must be frames * latent_dim");
    }
    if (impl_->spec.latent_mean.size() != static_cast<size_t>(latent_dim) ||
        impl_->spec.latent_var.size() != static_cast<size_t>(latent_dim)) {
        throw Error("latent stats metadata size must match latent_dim");
    }
    if (frames <= patch_size) {
        throw Error("prompt audio is too short for prompt prefill after reserving the regenerated prompt-tail patch");
    }
    const int64_t kept_frames = frames - patch_size;
    if (kept_frames % patch_size != 0) {
        throw Error("prompt latent frame count must be divisible by patch_size after trimming prompt tail");
    }
    PromptLatentsOutput out;
    out.latent_frames = kept_frames;
    out.patch_count = kept_frames / patch_size;
    out.prompt_latents.resize(static_cast<size_t>(kept_frames) * static_cast<size_t>(latent_dim));
    out.prompt_patches.resize(out.prompt_latents.size());
    for (int64_t frame = 0; frame < kept_frames; ++frame) {
        for (int64_t dim = 0; dim < latent_dim; ++dim) {
            const size_t mean_index = static_cast<size_t>(frame) * static_cast<size_t>(latent_dim) * 2U + static_cast<size_t>(dim);
            const size_t log_std_index = mean_index + static_cast<size_t>(latent_dim);
            const size_t source_index = static_cast<size_t>(frame) * static_cast<size_t>(latent_dim) + static_cast<size_t>(dim);
            const float mean = distribution[mean_index];
            const float log_std = distribution[log_std_index];
            const float sampled = mean + noise[source_index] * std::exp(log_std);
            out.prompt_latents[source_index] = sampled;
            const float normalized = (sampled - impl_->spec.latent_mean[static_cast<size_t>(dim)]) /
                std::sqrt(impl_->spec.latent_var[static_cast<size_t>(dim)]);
            const int64_t patch = frame / patch_size;
            const int64_t patch_frame = frame % patch_size;
            const size_t patch_index =
                (static_cast<size_t>(patch) * static_cast<size_t>(patch_size) + static_cast<size_t>(patch_frame)) *
                    static_cast<size_t>(latent_dim) +
                static_cast<size_t>(dim);
            out.prompt_patches[patch_index] = normalized;
        }
    }
    return out;
}

std::vector<float> DotsTtsRuntime::denormalize_latent(const std::vector<float> & latent) const {
    return denormalize_latent_host(impl_->spec, latent);
}

PromptLatentsFromAudioOutput DotsTtsRuntime::prepare_prompt_latents_from_audio(
    const std::string & prompt_audio_path,
    const std::optional<uint64_t> seed) const {
    if (prompt_audio_path.empty()) {
        throw Error("prompt audio path must not be empty");
    }
    ScopedRuntimeTrace trace(&impl_->options.trace, "prompt", "audio_vae_latents");
    int original_samples = 0;
    int padded_samples = 0;
    const std::vector<float> waveform = load_prompt_audio_for_vocoder_latents(
        prompt_audio_path,
        impl_->spec,
        &original_samples,
        &padded_samples);
    DotsTtsLoadedModel & model = impl_->ensure_loaded_model();
    int64_t frames = static_cast<int64_t>(waveform.size());
    int64_t out_frames = 0;
    std::vector<float> cur = run_prompt_encoder_pre(impl_->spec, model, waveform, frames, &out_frames);
    frames = out_frames;
    for (int stage = 0; stage < static_cast<int>(impl_->spec.vocoder.encoder_downsample_factors.size()); ++stage) {
        cur = run_prompt_encoder_stage(impl_->spec, model, cur, stage, frames, &out_frames);
        apply_prompt_encoder_stage_post_activation(cur);
        frames = out_frames;
    }
    cur = run_prompt_encoder_post(impl_->spec, model, cur, frames, &out_frames);
    frames = out_frames;
    std::vector<float> distribution = run_prompt_encoder_mi_pre_proj(impl_->spec, model, cur, frames);
    const std::vector<float> noise = sample_prompt_noise(frames, impl_->spec.latent_dim, seed);

    PromptLatentsFromAudioOutput out;
    out.distribution = std::move(distribution);
    out.distribution_frames = frames;
    out.original_samples = original_samples;
    out.padded_samples = padded_samples;
    out.sample_rate = impl_->spec.vocoder.sample_rate;
    out.latents = sample_prompt_latents_from_distribution(out.distribution, noise, frames);
    return out;
}

ScheduledPromptPrefillOutput DotsTtsRuntime::prompt_prefill_schedule(
    const std::vector<int32_t> & schedule_ids,
    const std::vector<int32_t> & audio_placeholder_ids,
    const std::vector<float> & prompt_patches,
    const std::vector<float> & prompt_latents,
    const int64_t prompt_patch_count,
    int64_t max_audio_patch_count) const {
    if (schedule_ids.empty()) {
        throw Error("prompt prefill schedule_ids must not be empty");
    }
    if (audio_placeholder_ids.empty()) {
        throw Error("prompt prefill audio_placeholder_ids must not be empty");
    }
    if (prompt_patch_count <= 0) {
        throw Error("prompt prefill requires at least one prompt patch");
    }
    const int64_t patch_size = impl_->spec.patch_size;
    const int64_t latent_dim = impl_->spec.latent_dim;
    const int64_t hidden_size = impl_->spec.llm.hidden_size;
    if (patch_size <= 0 || latent_dim <= 0 || hidden_size <= 0) {
        throw Error("prompt prefill requires positive patch_size, latent_dim, and llm hidden_size");
    }
    const size_t patch_values = static_cast<size_t>(patch_size) * static_cast<size_t>(latent_dim);
    if (prompt_patches.size() != static_cast<size_t>(prompt_patch_count) * patch_values) {
        throw Error("prompt prefill prompt_patches size must be prompt_patch_count * patch_size * latent_dim");
    }
    if (prompt_latents.size() != static_cast<size_t>(prompt_patch_count) * patch_values) {
        throw Error("prompt prefill prompt_latents size must be prompt_patch_count * patch_size * latent_dim");
    }

    ScheduledPromptPrefillOutput out;
    for (size_t i = 0; i < schedule_ids.size(); ++i) {
        if (std::find(audio_placeholder_ids.begin(), audio_placeholder_ids.end(), schedule_ids[i]) != audio_placeholder_ids.end()) {
            out.span_positions.push_back(static_cast<int32_t>(i));
        }
    }
    if (static_cast<int64_t>(out.span_positions.size()) <= prompt_patch_count) {
        throw Error("generation schedule must contain prompt audio spans plus at least one decode span");
    }
    out.prompt_patch_count = prompt_patch_count;
    out.prefill_end = out.span_positions[static_cast<size_t>(prompt_patch_count)];
    if (out.prefill_end <= 0) {
        throw Error("prompt prefill requires a non-empty prefix");
    }
    out.prompt_span_positions.assign(
        out.span_positions.begin(),
        out.span_positions.begin() + static_cast<ptrdiff_t>(prompt_patch_count));
    if (max_audio_patch_count <= 0) {
        max_audio_patch_count = static_cast<int64_t>(out.span_positions.size());
    }
    if (max_audio_patch_count < static_cast<int64_t>(out.span_positions.size())) {
        throw Error("max_audio_patch_count must cover all schedule audio spans for prompt prefill");
    }

    GenerationState state;
    state.patch_state = patch_encoder_decode_state_zeros(impl_->spec.patch_encoder.out_ds_rate * max_audio_patch_count);
    out.prompt_patch_embeddings.reserve(static_cast<size_t>(prompt_patch_count) * static_cast<size_t>(hidden_size));
    for (int64_t patch_index = 0; patch_index < prompt_patch_count; ++patch_index) {
        const size_t patch_offset = static_cast<size_t>(patch_index) * patch_values;
        PatchEncoderDecodeStepResult patch_step = patch_encoder_decode_patch_step_raw(
            state.patch_state,
            prompt_latents.data() + patch_offset,
            patch_values);
        if (patch_step.embedding.size() != static_cast<size_t>(hidden_size)) {
            throw Error("prompt prefill patch embedding size must match llm hidden_size");
        }
        out.prompt_patch_embeddings.insert(out.prompt_patch_embeddings.end(), patch_step.embedding.begin(), patch_step.embedding.end());
    }

    std::vector<int32_t> prefill_ids(
        schedule_ids.begin(),
        schedule_ids.begin() + static_cast<ptrdiff_t>(out.prefill_end));
    std::vector<int32_t> prefill_positions(static_cast<size_t>(out.prefill_end));
    for (int64_t i = 0; i < out.prefill_end; ++i) {
        prefill_positions[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    }
    out.replaced_inputs_embeds = token_embeddings(prefill_ids);
    if (out.replaced_inputs_embeds.size() != static_cast<size_t>(out.prefill_end) * static_cast<size_t>(hidden_size)) {
        throw Error("prompt prefill token embedding size mismatch");
    }
    for (int64_t prompt_index = 0; prompt_index < prompt_patch_count; ++prompt_index) {
        const int64_t row = out.prompt_span_positions[static_cast<size_t>(prompt_index)];
        if (row < 0 || row >= out.prefill_end) {
            throw Error("prompt prefill prompt span position is outside prefill rows");
        }
        const size_t dst = static_cast<size_t>(row) * static_cast<size_t>(hidden_size);
        const size_t src = static_cast<size_t>(prompt_index) * static_cast<size_t>(hidden_size);
        std::copy(
            out.prompt_patch_embeddings.begin() + static_cast<ptrdiff_t>(src),
            out.prompt_patch_embeddings.begin() + static_cast<ptrdiff_t>(src + static_cast<size_t>(hidden_size)),
            out.replaced_inputs_embeds.begin() + static_cast<ptrdiff_t>(dst));
    }
    out.prefill = qwen2_prefill_from_inputs_embeds(out.replaced_inputs_embeds, prefill_positions, out.prefill_end);
    std::vector<float> last_hidden(static_cast<size_t>(hidden_size));
    std::copy(
        out.prefill.final_hidden.end() - static_cast<ptrdiff_t>(hidden_size),
        out.prefill.final_hidden.end(),
        last_hidden.begin());
    std::vector<float> last_logits(static_cast<size_t>(impl_->spec.llm.vocab_size));
    std::copy(
        out.prefill.logits.end() - static_cast<ptrdiff_t>(impl_->spec.llm.vocab_size),
        out.prefill.logits.end(),
        last_logits.begin());
    state.llm_state = qwen2_scheduler_state_from_prefill(
        out.prefill.layer_keys,
        out.prefill.layer_values,
        out.prefill_end,
        static_cast<int64_t>(schedule_ids.size()),
        last_hidden,
        last_logits);
    out.final_state = std::move(state);
    return out;
}

} // namespace dots_tts

#include "dots_tts_internal.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace dots_tts {

struct DotsTtsStreamingSession::Impl {
    DotsTtsRuntime * runtime = nullptr;
    StreamingSessionOptions options;
    DotsTtsLoadedModel * model = nullptr;
    GenerationState state;
    VocoderStreamState vocoder_state;
    std::vector<float> initial_projected_hidden;
    std::vector<float> initial_null_projected_hidden;
    std::vector<float> history_projected;
    std::vector<float> cfg_history_projected;
    std::vector<float> time_hiddens;
    std::vector<float> global_condition;
    std::vector<float> z0_patches;
    std::vector<int32_t> prefix_token_ids;
    int32_t text_end_id = 0;
    int64_t history_frames = 0;
    int64_t decoded_patch_count = 0;
    bool started = false;
    bool text_finished = false;
    bool closed = false;
    bool end_flag = false;
};

DotsTtsStreamingSession::DotsTtsStreamingSession(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

DotsTtsStreamingSession::~DotsTtsStreamingSession() = default;

bool DotsTtsStreamingSession::is_finished() const {
    return !impl_ || impl_->closed;
}

AudioChunk DotsTtsStreamingSession::push_text_token(const int32_t token_id) {
    if (!impl_ || impl_->closed) {
        throw Error("streaming session is already closed");
    }
    if (impl_->text_finished) {
        throw Error("cannot push text tokens after finish_text()");
    }
    if (impl_->end_flag) {
        throw Error("streaming session reached EOS; call finish_text() to flush");
    }
    (void) impl_->runtime->generation_consume_text_token(impl_->state, token_id);
    impl_->started = true;
    return decode_next_audio_chunk(false);
}

AudioChunk DotsTtsStreamingSession::decode_next_audio_chunk(const bool continue_audio_span) {
    if (!impl_ || impl_->closed) {
        throw Error("streaming session is already closed");
    }
    const EosPredictionOutput eos = impl_->runtime->should_stop_after_current_audio(
        impl_->state.llm_state.last_hidden,
        1,
        impl_->options.eos_threshold,
        impl_->end_flag);
    const int64_t patch_values =
        static_cast<int64_t>(impl_->runtime->impl_->spec.patch_size) *
        static_cast<int64_t>(impl_->runtime->impl_->spec.latent_dim);
    if (impl_->decoded_patch_count >= impl_->options.max_audio_tokens) {
        throw Error("streaming session exceeded max_audio_tokens before EOS");
    }
    const auto z_begin = impl_->z0_patches.begin() + static_cast<ptrdiff_t>(impl_->decoded_patch_count * patch_values);
    const std::vector<float> z0(z_begin, z_begin + static_cast<ptrdiff_t>(patch_values));

    FmAssemblyInput assembly;
    assembly.hidden_projected = impl_->initial_projected_hidden;
    assembly.null_hidden_projected = impl_->initial_null_projected_hidden;
    assembly.history_projected = impl_->history_projected;
    assembly.cfg_history_projected = impl_->cfg_history_projected;
    assembly.history_frames = impl_->history_frames;
    assembly.max_audio_patch_count = impl_->options.max_audio_tokens;
    assembly.optimized = true;
    FmAssemblyOutput decode_inputs = impl_->runtime->fm_assemble_from_projected(assembly);
    const std::vector<float> additive_mask = attention_mask_to_ggml_additive(
        impl_->runtime->impl_->spec,
        decode_inputs.attention_mask,
        decode_inputs.total_len);
    const int64_t step_count =
        static_cast<int64_t>(impl_->time_hiddens.size()) /
        impl_->runtime->impl_->spec.dit.time_freq_embedding_length;
    DiTSolverOutput solver = impl_->runtime->run_dit_euler_solver(
        z0,
        decode_inputs.input_sequence,
        decode_inputs.cfg_sequence,
        impl_->time_hiddens,
        decode_inputs.positions,
        decode_inputs.total_len,
        step_count,
        impl_->options.cfg_strength,
        additive_mask,
        impl_->global_condition);
    std::vector<float> audio_patch_denormalized = impl_->runtime->denormalize_latent(solver.final_z);
    std::vector<float> projected_latent = impl_->runtime->core_project_latent(
        solver.final_z,
        impl_->runtime->impl_->spec.patch_size);
    impl_->history_projected.insert(impl_->history_projected.end(), projected_latent.begin(), projected_latent.end());
    impl_->cfg_history_projected.insert(impl_->cfg_history_projected.end(), projected_latent.begin(), projected_latent.end());
    impl_->history_frames += impl_->runtime->impl_->spec.patch_size;

    GenerationStepResult feedback =
        impl_->runtime->generation_consume_audio_patch(impl_->state, audio_patch_denormalized);
    if (!feedback.patch_step) {
        throw Error("streaming session audio patch did not produce a patch encoder step");
    }
    if (continue_audio_span) {
        std::vector<float> appended_projected_hidden = impl_->runtime->core_project_hidden(
            feedback.llm_step.final_hidden,
            1);
        std::vector<float> appended_null_projected_hidden = impl_->runtime->core_project_hidden(
            std::vector<float>(static_cast<size_t>(impl_->runtime->impl_->spec.llm.hidden_size), 0.0f),
            1);
        impl_->history_projected.insert(
            impl_->history_projected.end(),
            appended_projected_hidden.begin(),
            appended_projected_hidden.end());
        impl_->cfg_history_projected.insert(
            impl_->cfg_history_projected.end(),
            appended_null_projected_hidden.begin(),
            appended_null_projected_hidden.end());
        impl_->history_frames += 1;
    }
    impl_->decoded_patch_count += 1;
    impl_->end_flag = eos.stop;

    Audio audio = run_audio_vae_stream_step(
        impl_->runtime->impl_->spec,
        *impl_->model,
        audio_patch_denormalized,
        impl_->vocoder_state,
        false,
        &impl_->runtime->impl_->options.trace);
    AudioChunk chunk;
    chunk.sample_rate = audio.sample_rate;
    chunk.samples = std::move(audio.samples);
    chunk.patch_index = impl_->decoded_patch_count - 1;
    chunk.final = false;
    return chunk;
}

void DotsTtsStreamingSession::finish_text(const AudioChunkCallback & callback) {
    if (!impl_ || impl_->closed) {
        throw Error("streaming session is already closed");
    }
    if (!callback) {
        throw Error("finish_text requires a callback");
    }
    if (!impl_->end_flag && !impl_->text_finished) {
        (void) impl_->runtime->generation_consume_text_token(impl_->state, impl_->text_end_id);
        impl_->text_finished = true;
    }
    while (!impl_->end_flag && impl_->decoded_patch_count < impl_->options.max_audio_tokens) {
        AudioChunk chunk = decode_next_audio_chunk(true);
        if (!chunk.samples.empty() && !callback(chunk)) {
            return;
        }
    }
    Audio tail = run_audio_vae_stream_flush(
        impl_->runtime->impl_->spec,
        *impl_->model,
        impl_->vocoder_state,
        &impl_->runtime->impl_->options.trace);
    if (!tail.samples.empty()) {
        AudioChunk tail_chunk;
        tail_chunk.sample_rate = tail.sample_rate;
        tail_chunk.samples = std::move(tail.samples);
        tail_chunk.patch_index = impl_->decoded_patch_count;
        tail_chunk.final = true;
        if (!callback(tail_chunk)) {
            return;
        }
    }
    AudioChunk final_chunk;
    final_chunk.sample_rate = impl_->runtime->impl_->spec.vocoder.sample_rate;
    final_chunk.patch_index = impl_->decoded_patch_count;
    final_chunk.final = true;
    (void) callback(final_chunk);
    impl_->closed = true;
}

std::unique_ptr<DotsTtsStreamingSession> DotsTtsRuntime::start_streaming_session(
    const StreamingSessionOptions & options) {
    if (options.max_audio_tokens <= 0) {
        throw Error("streaming session max_audio_tokens must be positive");
    }
    if (options.steps <= 0) {
        throw Error("streaming session steps must be positive");
    }
    DotsTtsLoadedModel & model = impl_->ensure_loaded_model();
    DotsTtsTokenizer tokenizer = !options.tokenizer_path.empty()
        ? DotsTtsTokenizer(options.tokenizer_path)
        : DotsTtsTokenizer::from_json(impl_->model_info.tokenizer_json);
    std::vector<int32_t> prefix_ids = tts_interleave_prefix_token_ids(tokenizer);
    if (prefix_ids.empty()) {
        throw Error("streaming session interleave prefix produced no tokens");
    }
    const int32_t text_end_id = text_cond_end_token_id(tokenizer);
    Qwen2PrefillOutput prefill = qwen2_prefill(prefix_ids, [&]() {
        std::vector<int32_t> positions(prefix_ids.size());
        for (size_t i = 0; i < positions.size(); ++i) {
            positions[i] = static_cast<int32_t>(i);
        }
        return positions;
    }());
    const size_t llm_hidden = static_cast<size_t>(impl_->spec.llm.hidden_size);
    std::vector<float> last_hidden(llm_hidden);
    std::copy(
        prefill.final_hidden.end() - static_cast<ptrdiff_t>(llm_hidden),
        prefill.final_hidden.end(),
        last_hidden.begin());

    std::unique_ptr<DotsTtsStreamingSession::Impl> session_impl(new DotsTtsStreamingSession::Impl());
    session_impl->runtime = this;
    session_impl->options = options;
    session_impl->model = &model;
    session_impl->prefix_token_ids = prefix_ids;
    session_impl->text_end_id = text_end_id;
    session_impl->state = generation_state_from_prefill(
        prefill.layer_keys,
        prefill.layer_values,
        static_cast<int64_t>(prefix_ids.size()),
        static_cast<int64_t>(prefix_ids.size() + options.max_audio_tokens * 2 + 8),
        impl_->spec.patch_encoder.out_ds_rate * options.max_audio_tokens,
        last_hidden,
        prefill.logits);
    session_impl->initial_projected_hidden = core_project_hidden(last_hidden, 1);
    session_impl->initial_null_projected_hidden = core_project_hidden(std::vector<float>(llm_hidden, 0.0f), 1);
    session_impl->time_hiddens = flow_matching_time_hiddens(options.steps);
    GenerationParams prompt_params;
    prompt_params.prompt_audio_path = options.prompt_audio_path;
    prompt_params.config.speaker_scale = options.speaker_scale;
    session_impl->global_condition = impl_->build_prompt_global_condition(prompt_params);
    session_impl->z0_patches = sample_latent_noise_patches(
        impl_->spec,
        options.max_audio_tokens,
        options.seed);
    session_impl->vocoder_state = create_audio_vae_stream_state(impl_->spec, model, impl_->spec.patch_size);
    return std::unique_ptr<DotsTtsStreamingSession>(
        new DotsTtsStreamingSession(std::move(session_impl)));
}

} // namespace dots_tts

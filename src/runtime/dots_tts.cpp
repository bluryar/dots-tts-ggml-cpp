#include "dots_tts_internal.h"

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>

namespace dots_tts {

PendingVocoderError::PendingVocoderError(std::string message, LatentGenerationInfo info)
    : std::runtime_error(std::move(message)),
      info_(std::move(info)) {}

const LatentGenerationInfo & PendingVocoderError::latent_info() const noexcept {
    return info_;
}

DotsTtsRuntime::DotsTtsRuntime(const std::string & model_path, const RuntimeOptions & options)
    : impl_(new Impl{model_path, options, load_model_info_from_gguf(model_path), load_spec_from_gguf(model_path)}) {
    touch_qwen2_component();
    touch_dit_component();
    touch_patch_encoder_component();
    touch_audio_vae_component();
    touch_campplus_component();
    touch_speaker_features_component();
    touch_tokenizer_component();
    (void) require_tensor_info(impl_->spec, "llm.tok_emb.weight");
    (void) require_tensor_info(impl_->spec, "llm.output_norm.weight");
}

DotsTtsRuntime::~DotsTtsRuntime() = default;

const ModelInfo & DotsTtsRuntime::info() const {
    return impl_->model_info;
}

std::vector<float> attention_mask_to_ggml_additive(
    const DotsTtsSpec & spec,
    const std::vector<uint8_t> & mask,
    const int64_t seq_len) {
    if (seq_len <= 0) {
        throw Error("attention mask seq_len must be positive");
    }
    if (mask.size() != static_cast<size_t>(seq_len * seq_len)) {
        throw Error("attention mask size must match seq_len * seq_len");
    }
    std::vector<float> out(
        static_cast<size_t>(spec.dit.head_count) * static_cast<size_t>(seq_len) * static_cast<size_t>(seq_len),
        0.0f);
    const float masked = -3.4028235e38f;
    for (int head = 0; head < spec.dit.head_count; ++head) {
        for (int64_t query = 0; query < seq_len; ++query) {
            for (int64_t key = 0; key < seq_len; ++key) {
                const size_t src = static_cast<size_t>(query * seq_len + key);
                const size_t dst =
                    static_cast<size_t>(head) * static_cast<size_t>(seq_len * seq_len) +
                    static_cast<size_t>(query * seq_len + key);
                out[dst] = mask[src] ? 0.0f : masked;
            }
        }
    }
    return out;
}

int64_t count_audio_spans(
    const std::vector<int32_t> & schedule_ids,
    const std::vector<int32_t> & audio_placeholder_ids) {
    int64_t count = 0;
    for (const int32_t token_id : schedule_ids) {
        if (std::find(audio_placeholder_ids.begin(), audio_placeholder_ids.end(), token_id) != audio_placeholder_ids.end()) {
            count += 1;
        }
    }
    return count;
}

std::vector<float> sample_latent_noise_patches(
    const DotsTtsSpec & spec,
    const int64_t patch_count,
    const std::optional<uint64_t> seed) {
    if (patch_count <= 0) {
        throw Error("latent noise patch_count must be positive");
    }
    if (spec.patch_size <= 0 || spec.latent_dim <= 0) {
        throw Error("latent noise requires positive patch_size and latent_dim metadata");
    }
    const size_t value_count =
        static_cast<size_t>(patch_count) *
        static_cast<size_t>(spec.patch_size) *
        static_cast<size_t>(spec.latent_dim);
    std::vector<float> out(value_count);
    std::random_device rd;
    std::mt19937_64 rng(seed.has_value() ? *seed : ((static_cast<uint64_t>(rd()) << 32U) ^ static_cast<uint64_t>(rd())));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (float & value : out) {
        value = normal(rng);
    }
    return out;
}

GenerationSchedule DotsTtsRuntime::build_schedule(const GenerationParams & params) const {
    if (params.text.empty()) {
        throw Error("dots.tts schedule construction requires non-empty text");
    }
    if (!params.tokenizer_path.empty()) {
        DotsTtsTokenizer tokenizer(params.tokenizer_path);
        return build_generation_schedule(
            params.text,
            tokenizer,
            params.config.template_name,
            params.config.max_audio_tokens);
    }
    if (!impl_->model_info.tokenizer_json.empty()) {
        DotsTtsTokenizer tokenizer = DotsTtsTokenizer::from_json(impl_->model_info.tokenizer_json);
        return build_generation_schedule(
            params.text,
            tokenizer,
            params.config.template_name,
            params.config.max_audio_tokens);
    }
    throw Error("dots.tts tokenizer is unavailable; pass tokenizer_path or use a GGUF with tokenizer.huggingface.json");
}

LatentStats DotsTtsRuntime::latent_stats() const {
    LatentStats stats;
    stats.mean = impl_->spec.latent_mean;
    stats.var = impl_->spec.latent_var;
    return stats;
}

DiTSolverOutput DotsTtsRuntime::run_dit_euler_solver(
    const std::vector<float> & z0,
    const std::vector<float> & input_sequence,
    const std::vector<float> & cfg_sequence,
    const std::vector<float> & time_hiddens,
    const std::vector<int32_t> & positions,
    const int64_t seq_len,
    const int64_t step_count,
    const float guidance_scale,
    const std::vector<float> & attention_mask,
    const std::vector<float> & global_condition) const {
    if (!impl_->loaded_model) {
        impl_->loaded_model.reset(new DotsTtsLoadedModel(load_model_tensors(impl_->model_path, impl_->options)));
    }
    return run_dit_euler_solver_debug(
        impl_->spec,
        *impl_->loaded_model,
        z0,
        input_sequence,
        cfg_sequence,
        time_hiddens,
        positions,
        seq_len,
        step_count,
        guidance_scale,
        attention_mask,
        global_condition,
        &impl_->dit_velocity_cache);
}

GenerationState DotsTtsRuntime::generation_state_from_prefill(
    const std::vector<std::vector<float>> & llm_layer_keys,
    const std::vector<std::vector<float>> & llm_layer_values,
    const int64_t llm_seq_len,
    const int64_t llm_max_seq_len,
    const int64_t patch_max_seq_len,
    const std::vector<float> & last_hidden,
    const std::vector<float> & last_logits) const {
    GenerationState state;
    state.llm_state = qwen2_scheduler_state_from_prefill(
        llm_layer_keys,
        llm_layer_values,
        llm_seq_len,
        llm_max_seq_len,
        last_hidden,
        last_logits);
    state.patch_state = patch_encoder_decode_state_zeros(patch_max_seq_len);
    return state;
}

GenerationStepResult DotsTtsRuntime::generation_consume_text_token(
    GenerationState & state,
    const int32_t token_id) const {
    GenerationStepResult result;
    result.llm_step = qwen2_scheduler_consume_text_token(state.llm_state, token_id);
    result.llm_position = state.llm_state.position;
    result.patch_seq_len = state.patch_state.seq_len;
    return result;
}

GenerationStepResult DotsTtsRuntime::generation_consume_audio_patch(
    GenerationState & state,
    const std::vector<float> & latent_patch) const {
    GenerationStepResult result;
    PatchEncoderDecodeStepResult patch_step;
    {
        RuntimeTraceScope trace(&impl_->options.trace, "generation", "patch_encoder_feedback");
        patch_step = patch_encoder_decode_patch_step(state.patch_state, latent_patch);
    }
    {
        RuntimeTraceScope trace(&impl_->options.trace, "generation", "qwen2_audio_feedback");
        result.llm_step = qwen2_scheduler_consume_audio_embedding(state.llm_state, patch_step.embedding);
    }
    result.patch_step = std::move(patch_step);
    result.llm_position = state.llm_state.position;
    result.patch_seq_len = state.patch_state.seq_len;
    return result;
}

} // namespace dots_tts

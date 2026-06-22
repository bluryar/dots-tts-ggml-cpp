#pragma once

#include "dots_tts.h"

#include <functional>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

struct ggml_tensor;
struct ggml_context;
struct gguf_context;
typedef struct ggml_backend * ggml_backend_t;
typedef struct ggml_backend_buffer * ggml_backend_buffer_t;
typedef struct ggml_backend_buffer_type * ggml_backend_buffer_type_t;

namespace dots_tts {

struct GgmlArenaDeleter {
    void operator()(uint8_t * ptr) const noexcept {
        std::free(ptr);
    }
};

using GgmlArena = std::unique_ptr<uint8_t, GgmlArenaDeleter>;

inline GgmlArena allocate_ggml_arena(const size_t size) {
    uint8_t * ptr = static_cast<uint8_t *>(std::malloc(size));
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    return GgmlArena(ptr);
}

class Error : public std::runtime_error {
public:
    explicit Error(const std::string & message)
        : std::runtime_error(message) {}
};

class RuntimeTraceScope {
public:
    RuntimeTraceScope(
        const std::function<void(const TraceEvent &)> * callback,
        std::string phase,
        std::string name);
    RuntimeTraceScope(const RuntimeTraceScope &) = delete;
    RuntimeTraceScope & operator=(const RuntimeTraceScope &) = delete;
    ~RuntimeTraceScope();

private:
    const std::function<void(const TraceEvent &)> * callback_ = nullptr;
    std::string phase_;
    std::string name_;
    std::chrono::steady_clock::time_point start_;
};

ModelInfo load_model_info_from_gguf(const std::string & model_path);

struct DotsTtsComponentRegistry {
    std::vector<std::string> labels;
};

struct DotsTtsTensorInfo {
    std::string name;
    std::string type;
    size_t size_bytes = 0;
    size_t offset = 0;
};

struct DotsTtsLLMSpec {
    int vocab_size = 0;
    int context_length = 0;
    int hidden_size = 0;
    int intermediate_size = 0;
    int block_count = 0;
    int head_count = 0;
    int head_count_kv = 0;
    int head_dim = 0;
    float rms_norm_eps = 0.0f;
    float rope_theta = 1000000.0f;
    int bos_token_id = 0;
    int eos_token_id = 0;
};

struct DotsTtsDiTSpec {
    int hidden_size = 0;
    int block_count = 0;
    int head_count = 0;
    int head_dim = 0;
    int feed_forward_length = 0;
    int input_dim = 0;
    int output_dim = 0;
    int time_freq_embedding_length = 0;
    bool qkv_bias = false;
    bool qk_norm = false;
    bool modulation = false;
    bool rotary_bias = false;
    float rotary_theta = 10000.0f;
    float qk_norm_eps = 1.1920928955078125e-7f;
    float layer_norm_eps = 1e-5f;
};

struct DotsTtsPatchEncoderSpec {
    int latent_dim = 0;
    int patch_size = 0;
    int hidden_size = 0;
    int output_dim = 0;
    int block_count = 0;
    int head_count = 0;
    int head_dim = 0;
    int feed_forward_length = 0;
    int in_ds_rate = 0;
    int out_ds_rate = 0;
    bool causal = true;
    bool qkv_bias = false;
    bool qk_norm = false;
    bool rotary_bias = false;
    float rotary_theta = 10000.0f;
    float layer_norm_eps = 1.1920928955078125e-7f;
};

struct DotsTtsVocoderSpec {
    int sample_rate = 48000;
    int latent_dim = 128;
    int upsample_initial_channel = 0;
    std::vector<int> upsample_rates;
    std::vector<int> upsample_kernel_sizes;
    std::vector<int> resblock_kernel_sizes;
    std::vector<int> resblock_dilation_sizes_flat;
    int resblock_dilation_group_size = 3;
    int mi_num_layers = 4;
    bool causal = true;
    bool causal_encoder = true;
    int encoder_base_channels = 12;
    std::vector<int> encoder_channels;
    std::vector<int> encoder_downsample_factors;
    int encoder_proj_kernel_size = 3;
    int encoder_stack_kernel_size = 3;
    int encoder_stack_dilation_base = 2;
    int encoder_stacks = 6;
    int encoder_lookahead = 2;
};

struct DotsTtsSpec {
    ModelInfo info;
    std::string model_type;
    int latent_dim = 128;
    int patch_size = 4;
    float cfg_droprate = 0.0f;
    float xvec_drop_rate = 0.0f;
    int campplus_embedding_size = 0;
    float xvec_max_audio_seconds = 0.0f;
    float fm_sigma = 0.0f;
    DotsTtsLLMSpec llm;
    DotsTtsDiTSpec dit;
    DotsTtsPatchEncoderSpec patch_encoder;
    DotsTtsVocoderSpec vocoder;
    std::vector<float> latent_mean;
    std::vector<float> latent_var;
    DotsTtsComponentRegistry components;
    std::vector<DotsTtsTensorInfo> tensors;
};

DotsTtsSpec load_spec_from_gguf(const std::string & model_path);

const DotsTtsTensorInfo & require_tensor_info(const DotsTtsSpec & spec, const std::string & name);

struct DotsTtsLoadedModel {
    ggml_context * weight_ctx = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t weight_buffer = nullptr;
    RuntimeOptions options;
    std::unordered_map<std::string, ggml_tensor *> tensors;

    DotsTtsLoadedModel() = default;
    DotsTtsLoadedModel(const DotsTtsLoadedModel &) = delete;
    DotsTtsLoadedModel & operator=(const DotsTtsLoadedModel &) = delete;
    DotsTtsLoadedModel(DotsTtsLoadedModel && other) noexcept;
    DotsTtsLoadedModel & operator=(DotsTtsLoadedModel && other) noexcept;
    ~DotsTtsLoadedModel();

    ggml_tensor * require_tensor(const std::string & name) const;
};

DotsTtsLoadedModel load_model_tensors(const std::string & model_path, const RuntimeOptions & options);

const char * backend_name(ggml_backend_t backend);
const char * backend_buffer_name(ggml_backend_buffer_t buffer);
bool backend_buffer_is_host(ggml_backend_buffer_t buffer);
void assert_backend_buffer_matches_options(
    const RuntimeOptions & options,
    ggml_backend_buffer_t buffer,
    const std::string & label);
ggml_backend_buffer_t alloc_backend_ctx_tensors_checked(
    ggml_context * ctx,
    ggml_backend_t backend,
    const RuntimeOptions & options,
    const std::string & label);
ggml_backend_buffer_type_t backend_default_buffer_type_checked(
    ggml_backend_t backend,
    const RuntimeOptions & options,
    const std::string & label);

using RuntimeLatentPatchCallback = std::function<bool(
    const std::vector<float> & patch_denormalized,
    int64_t emitted_patch_index,
    bool payload_patch)>;

std::vector<float> attention_mask_to_ggml_additive(
    const DotsTtsSpec & spec,
    const std::vector<uint8_t> & mask,
    int64_t seq_len);

std::vector<float> sample_latent_noise_patches(
    const DotsTtsSpec & spec,
    int64_t patch_count,
    std::optional<uint64_t> seed);

int64_t count_audio_spans(
    const std::vector<int32_t> & schedule_ids,
    const std::vector<int32_t> & audio_placeholder_ids);

struct DotsTtsRuntime::Impl {
    std::string model_path;
    RuntimeOptions options;
    ModelInfo model_info;
    DotsTtsSpec spec;
    mutable std::unique_ptr<DotsTtsLoadedModel> loaded_model;
    mutable std::shared_ptr<void> qwen2_prefill_cache;
    mutable std::shared_ptr<void> vocoder_decode_cache;
    mutable std::shared_ptr<void> dit_velocity_cache;

    DotsTtsLoadedModel & ensure_loaded_model() const;
    std::vector<float> build_prompt_global_condition(const GenerationParams & params) const;
};

void validate_ne(const std::string & name, const std::vector<int64_t> & actual, const std::vector<int64_t> & expected);
std::vector<int64_t> tensor_ne(const ggml_tensor * tensor);
std::vector<float> run_qwen2_token_embedding_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<int32_t> & token_ids);
std::vector<float> run_qwen2_logits_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<int32_t> & token_ids);
std::vector<float> run_qwen2_logits_from_hidden_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden_states,
    int64_t seq_len);
std::vector<float> run_qwen2_lm_head_from_final_hidden_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & final_hidden,
    int64_t seq_len);
void validate_qwen2_block0_weights_debug(const DotsTtsSpec & spec, DotsTtsLoadedModel & model);
Qwen2BlockOutput run_qwen2_prefill_block0_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    int64_t seq_len);
Qwen2BlockOutput run_qwen2_prefill_block_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    int64_t seq_len);
Qwen2PrefillOutput run_qwen2_prefill_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<int32_t> & token_ids,
    const std::vector<int32_t> & positions);
Qwen2PrefillOutput run_qwen2_prefill_from_inputs_embeds_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & inputs_embeds,
    const std::vector<int32_t> & positions,
    int64_t seq_len);
Qwen2PrefillOutput run_qwen2_prefill_from_inputs_embeds_cached(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & inputs_embeds,
    const std::vector<int32_t> & positions,
    int64_t seq_len,
    std::shared_ptr<void> * cache_ptr,
    const std::function<void(const TraceEvent &)> * trace);
Qwen2BlockOutput run_qwen2_fixed_cache_block_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    const std::vector<float> & past_key,
    const std::vector<float> & past_value,
    int64_t active_n_past,
    int64_t max_n_past);
Qwen2FixedCacheOutput run_qwen2_fixed_cache_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & inputs_embeds,
    const std::vector<int32_t> & positions,
    const std::vector<std::vector<float>> & past_keys,
    const std::vector<std::vector<float>> & past_values,
    int64_t active_n_past,
    int64_t max_n_past,
    bool compute_logits = true);
PatchEncoderDownsampleOutput run_patch_encoder_downsample_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & latent_patch,
    const std::vector<float> & conv_tail);
PatchEncoderBlockOutput run_patch_encoder_fixed_cache_block_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    const std::vector<float> & past_key,
    const std::vector<float> & past_value,
    int64_t active_n_past,
    int64_t max_n_past);
PatchEncoderFixedCacheOutput run_patch_encoder_fixed_cache_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & latent_patch,
    const std::vector<float> & conv_tail,
    const std::vector<int32_t> & positions,
    const std::vector<std::vector<float>> & past_keys,
    const std::vector<std::vector<float>> & past_values,
    int64_t active_n_past,
    int64_t max_n_past);
PatchEncoderFixedCacheOutput run_patch_encoder_fixed_cache_debug_raw(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const float * latent_patch,
    size_t latent_patch_values,
    const std::vector<float> & conv_tail,
    const std::vector<int32_t> & positions,
    const std::vector<std::vector<float>> & past_keys,
    const std::vector<std::vector<float>> & past_values,
    int64_t active_n_past,
    int64_t max_n_past);
std::vector<float> denormalize_latent_host(
    const DotsTtsSpec & spec,
    const std::vector<float> & latent);
std::vector<float> build_flow_matching_time_hiddens_host(
    const DotsTtsSpec & spec,
    int num_steps);
FmAssemblyOutput assemble_fm_from_projected_host(
    const DotsTtsSpec & spec,
    const FmAssemblyInput & input);
FmAssemblyOutput assemble_fm_from_prefix_host(
    const DotsTtsSpec & spec,
    const FmPrefixAssemblyInput & input);
std::vector<float> run_core_hidden_projection_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden_states,
    int64_t seq_len);
std::vector<float> run_core_latent_projection_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & latents,
    int64_t seq_len);
std::vector<float> run_core_coord_projection_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & latents,
    int64_t seq_len);
std::vector<float> run_core_xvector_projection_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & xvector,
    int64_t seq_len);
std::vector<float> run_core_eos_logits_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden_states,
    int64_t seq_len);
std::vector<float> run_dit_time_embedding_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & time_hidden,
    int64_t batch_size);
std::vector<float> run_dit_input_layer_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & sequence,
    int64_t seq_len);
std::vector<float> run_dit_final_layer_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden_states,
    const std::vector<float> & time_embed,
    int64_t seq_len);
std::vector<float> run_dit_block_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<float> & time_embed,
    const std::vector<int32_t> & positions,
    int64_t seq_len,
    const std::vector<float> & attention_mask = {});
std::vector<float> run_dit_velocity_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & sequence,
    const std::vector<float> & time_hidden,
    const std::vector<int32_t> & positions,
    int64_t seq_len,
    const std::vector<float> & attention_mask = {},
    const std::vector<float> & global_condition = {});
DiTSolverOutput run_dit_euler_solver_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & z0,
    const std::vector<float> & input_sequence,
    const std::vector<float> & cfg_sequence,
    const std::vector<float> & time_hiddens,
    const std::vector<int32_t> & positions,
    int64_t seq_len,
    int64_t step_count,
    float guidance_scale,
    const std::vector<float> & attention_mask = {},
    const std::vector<float> & global_condition = {},
    std::shared_ptr<void> * velocity_cache = nullptr);
Audio run_audio_vae_decode_generated_latents(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const LatentGenerationInfo & latent,
    const std::function<void(const TraceEvent &)> * trace = nullptr,
    std::shared_ptr<void> * decode_cache = nullptr,
    bool use_fused_window = false);
int64_t vocoder_hop_size(const DotsTtsVocoderSpec & spec);

struct VocoderStreamState {
    int sample_rate = 48000;
    int64_t latent_dim = 0;
    int64_t chunk_size = 0;
    int64_t hidden_dim = 0;
    int64_t layer_count = 0;
    int64_t window_size = 0;
    int64_t stream_lookahead = 0;
    int64_t total_frames = 0;
    int64_t emitted_frames = 0;
    int64_t hop_size = 0;
    std::vector<float> lstm_hidden;
    std::vector<float> lstm_cell;
    std::vector<float> decoder_window;
    std::vector<float> last_audio_window;
    int64_t last_audio_window_total_frames = -1;
    int64_t last_audio_window_valid_frames = 0;
    std::shared_ptr<void> decode_cache;
};

VocoderStreamState create_audio_vae_stream_state(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    int64_t chunk_size);
Audio run_audio_vae_stream_step(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & latent_patch_denormalized,
    VocoderStreamState & state,
    bool fast_patch_vocoder = false,
    const std::function<void(const TraceEvent &)> * trace = nullptr);
Audio run_audio_vae_stream_flush(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    VocoderStreamState & state,
    const std::function<void(const TraceEvent &)> * trace = nullptr);
std::vector<float> run_vocoder_decoder_inputs(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & latents,
    int64_t frames);
std::vector<float> run_prompt_encoder_pre(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & waveform,
    int64_t frames,
    int64_t * out_frames = nullptr);
std::vector<float> run_prompt_encoder_stage(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    int stage_index,
    int64_t frames,
    int64_t * out_frames = nullptr);
std::vector<float> run_prompt_encoder_post(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    int64_t frames,
    int64_t * out_frames = nullptr);
std::vector<float> run_prompt_encoder_mi_pre_proj(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & encoded,
    int64_t frames);
std::vector<float> run_vocoder_conv_pre(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & decoder_inputs,
    int64_t frames);
std::vector<float> run_vocoder_upsample(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden,
    int stage_index,
    int64_t frames);
std::vector<float> run_vocoder_amp_block1(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden,
    int block_index,
    int kernel_index,
    int64_t frames);
std::vector<float> run_vocoder_resblock_stage(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden,
    int stage_index,
    int64_t frames);
std::vector<float> run_vocoder_activation_post_upsample(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    int64_t frames);
std::vector<float> run_vocoder_activation_post_snake(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    int64_t frames);
std::vector<float> run_vocoder_activation_post_downsample(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    int64_t frames);
std::vector<float> run_vocoder_conv_post(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden,
    int64_t frames);
std::vector<float> run_vocoder_final_activation(
    const DotsTtsSpec & spec,
    const std::vector<float> & waveform,
    int64_t frames);

void touch_qwen2_component();
void touch_dit_component();
void touch_patch_encoder_component();
void touch_audio_vae_component();
void touch_campplus_component();
void touch_speaker_features_component();
void touch_tokenizer_component();
std::vector<float> run_campplus_fcm_conv1_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & fbank,
    int64_t frames);
std::vector<float> run_campplus_fcm_head_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & fbank,
    int64_t frames);
std::vector<float> run_campplus_tdnn_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    int64_t frames);
std::vector<float> run_campplus_camdense_layer_short_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    int64_t frames,
    int64_t in_channels,
    const std::string & layer_prefix,
    int dilation);
std::vector<float> run_campplus_camdense_block_short_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    int64_t frames,
    int64_t in_channels,
    const std::string & block_name,
    int layer_count,
    int dilation);
std::vector<float> run_campplus_transit_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    int64_t frames,
    int64_t in_channels,
    int64_t out_channels,
    const std::string & transit_name);
std::vector<float> run_campplus_stats_dense_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    int64_t frames);
std::vector<float> run_campplus_xvector_from_fbank_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & fbank,
    int64_t frames);

} // namespace dots_tts

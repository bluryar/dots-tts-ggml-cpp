#pragma once

#include <cstdint>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace dots_tts {

class DotsTtsStreamingSession;

struct Audio {
    int sample_rate = 48000;
    std::vector<float> samples;
};

struct AudioChunk {
    int sample_rate = 48000;
    std::vector<float> samples;
    int64_t patch_index = 0;
    bool final = false;
};

using AudioChunkCallback = std::function<bool(const AudioChunk & chunk)>;

struct SpeakerFbankContract {
    int sample_rate = 16000;
    int n_mels = 80;
    float frame_length_ms = 25.0f;
    float frame_shift_ms = 10.0f;
    float low_freq_hz = 20.0f;
    float high_freq_hz = 0.0f;
    float dither = 0.0f;
    bool mean_norm = true;
    float energy_floor = 1.1920929e-07f;
    float trim_top_db = 0.0f;
    std::string resample_method = "linear";
    std::string window_type = "povey";
    std::string mel_scale = "kaldi_htk";
    bool remove_dc_offset = true;
    float preemphasis_coefficient = 0.97f;
    bool use_power = true;

    int frame_length_samples() const;
    int frame_shift_samples() const;
    int fft_size() const;
};

struct PromptAudio {
    int sample_rate = 0;
    int channels = 0;
    int samples_per_channel = 0;
    std::vector<float> samples; // source-order `(channels, samples_per_channel)`
};

PromptAudio read_audio_file(const std::string & path);
std::vector<float> trim_top_db(
    const std::vector<float> & audio,
    float top_db,
    int frame_length = 2048,
    int hop_length = 512);
std::vector<float> resample_linear(const std::vector<float> & audio, int orig_sr, int target_sr);
std::vector<float> load_audio_mono_resampled(
    const std::string & path,
    int target_sample_rate,
    float trim_top_db_value = 30.0f,
    int * original_samples = nullptr);
std::vector<float> mel_filterbank(const SpeakerFbankContract & contract = {});
std::vector<float> extract_speaker_fbank(
    const std::vector<float> & waveform,
    int sample_rate,
    const SpeakerFbankContract & contract = {});

struct GenerationConfig {
    int max_audio_tokens = 2048;
    float cfg_strength = 1.0f;
    int steps = 10;
    std::optional<uint64_t> seed;
    float eos_threshold = 0.8f;
    float speaker_scale = 1.0f;
    std::string template_name = "tts";
    std::string response_format = "wav";
    bool fast_stream_patch_vocoder = false;
    bool experimental_fused_vocoder_window = false;
};

struct GenerationParams {
    std::string text;
    std::string prompt_audio_path;
    std::string prompt_text;
    std::string tokenizer_path;
    GenerationConfig config;
};

struct StreamingSessionOptions {
    std::string prompt_audio_path;
    std::string tokenizer_path;
    int max_audio_tokens = 2048;
    int steps = 10;
    float cfg_strength = 1.0f;
    float eos_threshold = 0.8f;
    float speaker_scale = 1.0f;
    std::optional<uint64_t> seed;
    int initial_silence_audio_tokens = 0;
};

enum class TraceEventKind {
    StageBegin,
    StageEnd,
    Progress,
};

struct TraceEvent {
    TraceEventKind kind = TraceEventKind::StageBegin;
    std::string phase;
    std::string name;
    double seconds = 0.0;
    int current = 0;
    int total = 0;
};

struct RuntimeOptions {
    std::string backend = "cpu";
    int device = 0;
    int threads = 4;
    std::function<void(const TraceEvent &)> trace;
};

struct ModelInfo {
    std::string architecture;
    std::string tokenizer_json;
    int64_t tensor_count = 0;
    int64_t kv_count = 0;
    int sample_rate = 48000;
    int patch_size = 4;
    int latent_dim = 128;
    int qwen2_layer_count = 0;
    int dit_layer_count = 0;
    int patch_encoder_layer_count = 0;
};

struct TokenizedText {
    std::vector<int32_t> ids;
    std::vector<std::string> tokens;
};

struct GenerationSchedule {
    std::vector<int32_t> schedule_ids;
    bool interleave = false;
};

struct LatentGenerationInfo {
    GenerationSchedule schedule;
    std::vector<float> audio_patches_denormalized;
    int64_t patch_size = 0;
    int64_t latent_dim = 0;
    int64_t emitted_audio_patch_count = 0;
    int64_t payload_audio_patch_count = 0;
    int64_t dropped_regenerated_prompt_patch_count = 0;
    bool stopped_by_eos = false;
    int64_t stop_position = -1;
    int64_t event_count = 0;
    int64_t final_llm_position = 0;
    int64_t final_patch_seq_len = 0;
};

class PendingVocoderError : public std::runtime_error {
public:
    PendingVocoderError(std::string message, LatentGenerationInfo info);
    const LatentGenerationInfo & latent_info() const noexcept;

private:
    LatentGenerationInfo info_;
};

// Internal runtime trace/state structures shared by generation, streaming, and
// developer parity facades. Debug-only entrypoints and historical type aliases
// live in dots_tts_debug.h.
struct Qwen2BlockOutput {
    std::vector<float> block_out;
    std::vector<float> current_key;
    std::vector<float> current_value;
};

struct Qwen2PrefillOutput {
    std::vector<float> inputs_embeds;
    std::vector<float> final_hidden;
    std::vector<float> logits;
    std::vector<std::vector<float>> layer_keys;
    std::vector<std::vector<float>> layer_values;
};

struct Qwen2FixedCacheOutput {
    std::vector<float> final_hidden;
    std::vector<float> logits;
    std::vector<std::vector<float>> current_keys;
    std::vector<std::vector<float>> current_values;
};

struct Qwen2DecodeState {
    int64_t seq_len = 0;
    int64_t max_seq_len = 0;
    std::vector<std::vector<float>> layer_keys;
    std::vector<std::vector<float>> layer_values;
};

struct Qwen2DecodeStepResult {
    std::vector<float> inputs_embeds;
    std::vector<float> final_hidden;
    std::vector<float> logits;
    int64_t seq_len = 0;
};

struct Qwen2SchedulerState {
    Qwen2DecodeState llm_state;
    std::vector<float> last_hidden;
    std::vector<float> last_logits;
    int64_t position = 0;
};

struct PatchEncoderDownsampleOutput {
    std::vector<float> step_inputs;
    std::vector<float> new_conv_tail;
};

struct PatchEncoderBlockOutput {
    std::vector<float> block_out;
    std::vector<float> current_key;
    std::vector<float> current_value;
};

struct PatchEncoderFixedCacheOutput {
    std::vector<float> embedding;
    std::vector<float> new_conv_tail;
    std::vector<std::vector<float>> current_keys;
    std::vector<std::vector<float>> current_values;
};

struct PatchEncoderDecodeState {
    std::vector<float> conv_tail;
    int64_t seq_len = 0;
    int64_t max_seq_len = 0;
    std::vector<std::vector<float>> layer_keys;
    std::vector<std::vector<float>> layer_values;
};

struct PatchEncoderDecodeStepResult {
    std::vector<float> embedding;
    std::vector<float> new_conv_tail;
    int64_t seq_len = 0;
};

struct GenerationState {
    Qwen2SchedulerState llm_state;
    PatchEncoderDecodeState patch_state;
};

struct GenerationStepResult {
    Qwen2DecodeStepResult llm_step;
    std::optional<PatchEncoderDecodeStepResult> patch_step;
    int64_t llm_position = 0;
    int64_t patch_seq_len = 0;
};

struct ScheduledPromptPrefillOutput {
    std::vector<int32_t> span_positions;
    std::vector<int32_t> prompt_span_positions;
    std::vector<float> prompt_patch_embeddings; // source-order `(prompt_patch_count, llm_hidden)`
    std::vector<float> replaced_inputs_embeds; // source-order `(prefill_end, llm_hidden)`
    Qwen2PrefillOutput prefill;
    GenerationState final_state;
    int64_t prefill_end = 0;
    int64_t prompt_patch_count = 0;
};

struct EosPredictionOutput {
    std::vector<float> logits;
    std::vector<float> probabilities;
    bool stop = false;
};

struct LatentStats {
    std::vector<float> mean;
    std::vector<float> var;
};

struct PromptLatentsOutput {
    std::vector<float> prompt_patches; // source-order `(patch_count, patch_size, latent_dim)`
    std::vector<float> prompt_latents; // source-order `(patch_count * patch_size, latent_dim)`
    int64_t patch_count = 0;
    int64_t latent_frames = 0;
};

struct PromptLatentsFromAudioOutput {
    PromptLatentsOutput latents;
    std::vector<float> distribution; // source-order `(distribution_frames, 2 * latent_dim)`
    int64_t distribution_frames = 0;
    int original_samples = 0;
    int padded_samples = 0;
    int sample_rate = 0;
};

struct FmAssemblyInput {
    std::vector<float> hidden_projected;
    std::vector<float> null_hidden_projected;
    std::vector<float> history_projected;
    std::vector<float> cfg_history_projected;
    int64_t history_frames = 0;
    int64_t max_audio_patch_count = 1;
    bool optimized = false;
};

struct FmPrefixAssemblyInput {
    std::vector<float> prefix_sequence;
    std::vector<float> cfg_prefix_sequence;
    int64_t prefix_frames = 0;
    int64_t max_audio_patch_count = 1;
    bool optimized = false;
};

struct FmAssemblyOutput {
    std::vector<float> input_sequence;
    std::vector<float> cfg_sequence;
    std::vector<uint8_t> attention_mask;
    std::vector<int32_t> positions;
    int64_t seq_len = 0;
    int64_t total_len = 0;
    int64_t history_bucket_capacity = 0;
};

struct DiTSolverOutput {
    std::vector<float> final_z;
    std::vector<std::vector<float>> velocities;
    std::vector<std::vector<float>> conditioned_velocities;
    std::vector<std::vector<float>> unconditioned_velocities;
    std::vector<std::vector<float>> z_after;
    std::vector<std::vector<float>> z_projected;
};

struct ScheduledLatentOutput {
    Qwen2PrefillOutput prefill;
    std::vector<float> projected_hidden;
    std::vector<float> null_projected_hidden;
    FmAssemblyOutput decode_inputs;
    DiTSolverOutput solver;
    std::vector<float> audio_patch_denormalized;
    PatchEncoderDecodeStepResult patch_step;
    Qwen2DecodeStepResult feedback_step;
    GenerationState final_state;
};

struct ScheduledLatentChainStepOutput {
    FmAssemblyOutput decode_inputs;
    DiTSolverOutput solver;
    std::vector<float> audio_patch_denormalized;
    std::vector<float> history_projected;
    PatchEncoderDecodeStepResult patch_step;
    Qwen2DecodeStepResult feedback_step;
    std::vector<float> appended_projected_hidden;
    std::vector<float> appended_null_projected_hidden;
    GenerationState state_after_step;
};

struct ScheduledLatentChainOutput {
    Qwen2PrefillOutput prefill;
    std::vector<float> initial_projected_hidden;
    std::vector<float> initial_null_projected_hidden;
    std::vector<ScheduledLatentChainStepOutput> steps;
    GenerationState final_state;
};

struct StreamingAudioEventOutput {
    int64_t schedule_position = 0;
    int64_t audio_index = 0;
    EosPredictionOutput eos;
    bool stop_after_current_audio = false;
    ScheduledLatentChainStepOutput latent_step;
};

struct StreamingTextEventOutput {
    int64_t start_position = 0;
    int64_t end_position = 0;
    std::vector<int32_t> token_ids;
    std::vector<Qwen2DecodeStepResult> token_steps;
    std::vector<float> appended_projected_hidden;
    std::vector<float> appended_null_projected_hidden;
    GenerationState state_after_text;
};

struct StreamingScheduleEventOutput {
    std::string kind;
    StreamingAudioEventOutput audio;
    StreamingTextEventOutput text;
};

struct StreamingScheduleOutput {
    std::vector<int32_t> schedule_ids;
    std::vector<int32_t> span_positions;
    Qwen2PrefillOutput prefill;
    std::vector<float> initial_projected_hidden;
    std::vector<float> initial_null_projected_hidden;
    std::vector<StreamingScheduleEventOutput> events;
    GenerationState final_state;
    bool stopped_by_eos = false;
    int64_t stop_position = -1;
    int64_t emitted_audio_patch_count = 0;
    int64_t payload_audio_patch_count = 0;
    int64_t dropped_regenerated_prompt_patch_count = 0;
};

class DotsTtsRuntime;

namespace debug {
class RuntimeAccess;
std::vector<float> qwen2_logits(DotsTtsRuntime & runtime, const std::vector<int32_t> & token_ids);
std::vector<float> qwen2_logits_from_hidden(
    DotsTtsRuntime & runtime,
    const std::vector<float> & hidden_states,
    int64_t seq_len);
std::vector<float> qwen2_lm_head_from_final_hidden(
    DotsTtsRuntime & runtime,
    const std::vector<float> & final_hidden,
    int64_t seq_len);
void validate_qwen2_block0_weights(DotsTtsRuntime & runtime);
Qwen2BlockOutput qwen2_prefill_block0(
    DotsTtsRuntime & runtime,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    int64_t seq_len);
Qwen2BlockOutput qwen2_prefill_block(
    DotsTtsRuntime & runtime,
    int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    int64_t seq_len);
std::vector<float> campplus_fcm_conv1(DotsTtsRuntime & runtime, const std::vector<float> & fbank, int64_t frames);
std::vector<float> campplus_fcm_head(DotsTtsRuntime & runtime, const std::vector<float> & fbank, int64_t frames);
std::vector<float> campplus_tdnn(DotsTtsRuntime & runtime, const std::vector<float> & values, int64_t frames);
std::vector<float> campplus_camdense_layer_short(
    DotsTtsRuntime & runtime,
    const std::vector<float> & values,
    int64_t frames,
    int64_t in_channels,
    const std::string & layer_prefix,
    int dilation);
std::vector<float> campplus_camdense_block_short(
    DotsTtsRuntime & runtime,
    const std::vector<float> & values,
    int64_t frames,
    int64_t in_channels,
    const std::string & block_name,
    int layer_count,
    int dilation);
std::vector<float> campplus_transit(
    DotsTtsRuntime & runtime,
    const std::vector<float> & values,
    int64_t frames,
    int64_t in_channels,
    int64_t out_channels,
    const std::string & transit_name);
std::vector<float> campplus_stats_dense(DotsTtsRuntime & runtime, const std::vector<float> & values, int64_t frames);
std::vector<float> campplus_xvector_from_fbank(DotsTtsRuntime & runtime, const std::vector<float> & fbank, int64_t frames);
PatchEncoderDownsampleOutput patch_encoder_downsample(
    DotsTtsRuntime & runtime,
    const std::vector<float> & latent_patch,
    const std::vector<float> & conv_tail);
PatchEncoderBlockOutput patch_encoder_fixed_cache_block(
    DotsTtsRuntime & runtime,
    int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    const std::vector<float> & past_key,
    const std::vector<float> & past_value,
    int64_t active_n_past,
    int64_t max_n_past);
std::vector<float> dit_time_embedding(DotsTtsRuntime & runtime, const std::vector<float> & time_hidden, int64_t batch_size);
std::vector<float> dit_input_layer(DotsTtsRuntime & runtime, const std::vector<float> & sequence, int64_t seq_len);
std::vector<float> dit_final_layer(
    DotsTtsRuntime & runtime,
    const std::vector<float> & hidden_states,
    const std::vector<float> & time_embed,
    int64_t seq_len);
std::vector<float> dit_block(
    DotsTtsRuntime & runtime,
    int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<float> & time_embed,
    const std::vector<int32_t> & positions,
    int64_t seq_len,
    const std::vector<float> & attention_mask = {});
std::vector<float> dit_velocity(
    DotsTtsRuntime & runtime,
    const std::vector<float> & sequence,
    const std::vector<float> & time_hidden,
    const std::vector<int32_t> & positions,
    int64_t seq_len,
    const std::vector<float> & attention_mask = {},
    const std::vector<float> & global_condition = {});
std::vector<float> core_project_coord(DotsTtsRuntime & runtime, const std::vector<float> & latents, int64_t seq_len);
std::vector<float> core_project_xvector(DotsTtsRuntime & runtime, const std::vector<float> & xvector, int64_t seq_len);
} // namespace debug

class DotsTtsTokenizer {
public:
    explicit DotsTtsTokenizer(const std::string & tokenizer_json_path);
    static DotsTtsTokenizer from_json(const std::string & tokenizer_json);
    ~DotsTtsTokenizer();

    DotsTtsTokenizer(const DotsTtsTokenizer &) = delete;
    DotsTtsTokenizer & operator=(const DotsTtsTokenizer &) = delete;
    DotsTtsTokenizer(DotsTtsTokenizer &&) noexcept;
    DotsTtsTokenizer & operator=(DotsTtsTokenizer &&) noexcept;

    TokenizedText encode(const std::string & text, bool add_special_tokens = true) const;
    std::string decode(const std::vector<int32_t> & ids, bool skip_special_tokens = true) const;
    std::optional<int32_t> token_to_id(const std::string & token) const;
    size_t vocab_size() const;

private:
    DotsTtsTokenizer();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class DotsTtsRuntime {
public:
    DotsTtsRuntime(const std::string & model_path, const RuntimeOptions & options = {});
    ~DotsTtsRuntime();

    DotsTtsRuntime(const DotsTtsRuntime &) = delete;
    DotsTtsRuntime & operator=(const DotsTtsRuntime &) = delete;

    const ModelInfo & info() const;
    GenerationSchedule build_schedule(const GenerationParams & params) const;
    LatentStats latent_stats() const;
    Audio generate(const GenerationParams & params);
    void generate_stream(const GenerationParams & params, const AudioChunkCallback & callback);
    std::unique_ptr<DotsTtsStreamingSession> start_streaming_session(
        const StreamingSessionOptions & options = {});

private:
    // Internal decode/generation helpers. Dev tools access these through
    // dots_tts::debug::RuntimeAccess, not through the production runtime API.
    DiTSolverOutput run_dit_euler_solver(
        const std::vector<float> & z0,
        const std::vector<float> & input_sequence,
        const std::vector<float> & cfg_sequence,
        const std::vector<float> & time_hiddens,
        const std::vector<int32_t> & positions,
        int64_t seq_len,
        int64_t step_count,
        float guidance_scale,
        const std::vector<float> & attention_mask = {},
        const std::vector<float> & global_condition = {}) const;
    Qwen2DecodeState qwen2_decode_state_from_prefill(
        const std::vector<std::vector<float>> & layer_keys,
        const std::vector<std::vector<float>> & layer_values,
        int64_t seq_len,
        int64_t max_seq_len) const;
    Qwen2DecodeStepResult qwen2_decode_token_step(
        Qwen2DecodeState & state,
        int32_t token_id) const;
    Qwen2DecodeStepResult qwen2_decode_embedding_step(
        Qwen2DecodeState & state,
        const std::vector<float> & inputs_embeds,
        bool compute_logits = true) const;
    std::vector<float> token_embeddings(const std::vector<int32_t> & token_ids) const;
    Qwen2PrefillOutput qwen2_prefill(
        const std::vector<int32_t> & token_ids,
        const std::vector<int32_t> & positions) const;
    Qwen2PrefillOutput qwen2_prefill_from_inputs_embeds(
        const std::vector<float> & inputs_embeds,
        const std::vector<int32_t> & positions,
        int64_t seq_len) const;
    Qwen2BlockOutput qwen2_fixed_cache_block(
        int block_index,
        const std::vector<float> & hidden_states,
        const std::vector<int32_t> & positions,
        const std::vector<float> & past_key,
        const std::vector<float> & past_value,
        int64_t active_n_past,
        int64_t max_n_past) const;
    Qwen2FixedCacheOutput qwen2_fixed_cache(
        const std::vector<float> & inputs_embeds,
        const std::vector<int32_t> & positions,
        const std::vector<std::vector<float>> & past_keys,
        const std::vector<std::vector<float>> & past_values,
        int64_t active_n_past,
        int64_t max_n_past) const;
    Qwen2SchedulerState qwen2_scheduler_state_from_prefill(
        const std::vector<std::vector<float>> & layer_keys,
        const std::vector<std::vector<float>> & layer_values,
        int64_t seq_len,
        int64_t max_seq_len,
        const std::vector<float> & last_hidden,
        const std::vector<float> & last_logits) const;
    Qwen2DecodeStepResult qwen2_scheduler_consume_text_token(
        Qwen2SchedulerState & state,
        int32_t token_id) const;
    Qwen2DecodeStepResult qwen2_scheduler_consume_audio_embedding(
        Qwen2SchedulerState & state,
        const std::vector<float> & inputs_embeds) const;
    PatchEncoderDecodeState patch_encoder_decode_state_zeros(int64_t max_seq_len) const;
    PatchEncoderFixedCacheOutput patch_encoder_fixed_cache(
        const std::vector<float> & latent_patch,
        const std::vector<float> & conv_tail,
        const std::vector<int32_t> & positions,
        const std::vector<std::vector<float>> & past_keys,
        const std::vector<std::vector<float>> & past_values,
        int64_t active_n_past,
        int64_t max_n_past) const;
    PatchEncoderDecodeStepResult patch_encoder_decode_patch_step(
        PatchEncoderDecodeState & state,
        const std::vector<float> & latent_patch) const;
    PatchEncoderDecodeStepResult patch_encoder_decode_patch_step_raw(
        PatchEncoderDecodeState & state,
        const float * latent_patch,
        size_t latent_patch_values) const;
    GenerationState generation_state_from_prefill(
        const std::vector<std::vector<float>> & llm_layer_keys,
        const std::vector<std::vector<float>> & llm_layer_values,
        int64_t llm_seq_len,
        int64_t llm_max_seq_len,
        int64_t patch_max_seq_len,
        const std::vector<float> & last_hidden,
        const std::vector<float> & last_logits) const;
    GenerationStepResult generation_consume_text_token(
        GenerationState & state,
        int32_t token_id) const;
    GenerationStepResult generation_consume_audio_patch(
        GenerationState & state,
        const std::vector<float> & latent_patch) const;
    std::vector<float> denormalize_latent(const std::vector<float> & latent) const;
    std::vector<float> flow_matching_time_hiddens(int num_steps) const;
    FmAssemblyOutput fm_assemble_from_projected(const FmAssemblyInput & input) const;
    std::vector<float> core_project_hidden(const std::vector<float> & hidden_states, int64_t seq_len) const;
    std::vector<float> core_project_latent(const std::vector<float> & latents, int64_t seq_len) const;
    std::vector<float> eos_logits(
        const std::vector<float> & hidden_states,
        int64_t seq_len) const;
    EosPredictionOutput should_stop_after_current_audio(
        const std::vector<float> & hidden_states,
        int64_t seq_len,
        float eos_threshold = 0.8f,
        bool end_flag = false) const;
    PromptLatentsOutput sample_prompt_latents_from_distribution(
        const std::vector<float> & distribution,
        const std::vector<float> & noise,
        int64_t frames) const;
    PromptLatentsFromAudioOutput prepare_prompt_latents_from_audio(
        const std::string & prompt_audio_path,
        std::optional<uint64_t> seed = std::nullopt) const;
    ScheduledPromptPrefillOutput prompt_prefill_schedule(
        const std::vector<int32_t> & schedule_ids,
        const std::vector<int32_t> & audio_placeholder_ids,
        const std::vector<float> & prompt_patches,
        const std::vector<float> & prompt_latents,
        int64_t prompt_patch_count,
        int64_t max_audio_patch_count = 0) const;
    ScheduledLatentOutput prefill_and_generate_latent(
        const std::vector<int32_t> & prefill_token_ids,
        const std::vector<int32_t> & prefill_positions,
        const std::vector<float> & z0,
        const std::vector<float> & time_hiddens,
        float guidance_scale,
        int64_t max_audio_patch_count = 1,
        bool optimized_decode_inputs = false,
        const std::vector<float> & global_condition = {}) const;
    ScheduledLatentChainOutput forced_audio_chain(
        const std::vector<int32_t> & prefill_token_ids,
        const std::vector<int32_t> & prefill_positions,
        const std::vector<float> & z0_patches,
        const std::vector<float> & time_hiddens,
        float guidance_scale,
        int64_t max_audio_patch_count = 0,
        bool optimized_decode_inputs = false,
        const std::vector<float> & global_condition = {}) const;
    StreamingScheduleOutput run_streaming_schedule(
        const std::vector<int32_t> & schedule_ids,
        const std::vector<int32_t> & audio_placeholder_ids,
        const std::vector<float> & z0_patches,
        const std::vector<float> & time_hiddens,
        float guidance_scale,
        float eos_threshold = 0.8f,
        int64_t max_audio_patch_count = 0,
        bool optimized_decode_inputs = false,
        const std::vector<float> & global_condition = {}) const;
    StreamingScheduleOutput run_prompt_prefilled_streaming_schedule(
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
        const std::vector<float> & global_condition = {}) const;

    struct Impl;
    friend class debug::RuntimeAccess;
    friend std::vector<float> debug::qwen2_logits(DotsTtsRuntime &, const std::vector<int32_t> &);
    friend std::vector<float> debug::qwen2_logits_from_hidden(
        DotsTtsRuntime &,
        const std::vector<float> &,
        int64_t);
    friend std::vector<float> debug::qwen2_lm_head_from_final_hidden(
        DotsTtsRuntime &,
        const std::vector<float> &,
        int64_t);
    friend void debug::validate_qwen2_block0_weights(DotsTtsRuntime &);
    friend Qwen2BlockOutput debug::qwen2_prefill_block0(
        DotsTtsRuntime &,
        const std::vector<float> &,
        const std::vector<int32_t> &,
        int64_t);
    friend Qwen2BlockOutput debug::qwen2_prefill_block(
        DotsTtsRuntime &,
        int,
        const std::vector<float> &,
        const std::vector<int32_t> &,
        int64_t);
    friend std::vector<float> debug::campplus_fcm_conv1(DotsTtsRuntime &, const std::vector<float> &, int64_t);
    friend std::vector<float> debug::campplus_fcm_head(DotsTtsRuntime &, const std::vector<float> &, int64_t);
    friend std::vector<float> debug::campplus_tdnn(DotsTtsRuntime &, const std::vector<float> &, int64_t);
    friend std::vector<float> debug::campplus_camdense_layer_short(
        DotsTtsRuntime &,
        const std::vector<float> &,
        int64_t,
        int64_t,
        const std::string &,
        int);
    friend std::vector<float> debug::campplus_camdense_block_short(
        DotsTtsRuntime &,
        const std::vector<float> &,
        int64_t,
        int64_t,
        const std::string &,
        int,
        int);
    friend std::vector<float> debug::campplus_transit(
        DotsTtsRuntime &,
        const std::vector<float> &,
        int64_t,
        int64_t,
        int64_t,
        const std::string &);
    friend std::vector<float> debug::campplus_stats_dense(DotsTtsRuntime &, const std::vector<float> &, int64_t);
    friend std::vector<float> debug::campplus_xvector_from_fbank(DotsTtsRuntime &, const std::vector<float> &, int64_t);
    friend PatchEncoderDownsampleOutput debug::patch_encoder_downsample(
        DotsTtsRuntime &,
        const std::vector<float> &,
        const std::vector<float> &);
    friend PatchEncoderBlockOutput debug::patch_encoder_fixed_cache_block(
        DotsTtsRuntime &,
        int,
        const std::vector<float> &,
        const std::vector<int32_t> &,
        const std::vector<float> &,
        const std::vector<float> &,
        int64_t,
        int64_t);
    friend std::vector<float> debug::dit_time_embedding(DotsTtsRuntime &, const std::vector<float> &, int64_t);
    friend std::vector<float> debug::dit_input_layer(DotsTtsRuntime &, const std::vector<float> &, int64_t);
    friend std::vector<float> debug::dit_final_layer(
        DotsTtsRuntime &,
        const std::vector<float> &,
        const std::vector<float> &,
        int64_t);
    friend std::vector<float> debug::dit_block(
        DotsTtsRuntime &,
        int,
        const std::vector<float> &,
        const std::vector<float> &,
        const std::vector<int32_t> &,
        int64_t,
        const std::vector<float> &);
    friend std::vector<float> debug::dit_velocity(
        DotsTtsRuntime &,
        const std::vector<float> &,
        const std::vector<float> &,
        const std::vector<int32_t> &,
        int64_t,
        const std::vector<float> &,
        const std::vector<float> &);
    friend std::vector<float> debug::core_project_coord(DotsTtsRuntime &, const std::vector<float> &, int64_t);
    friend std::vector<float> debug::core_project_xvector(DotsTtsRuntime &, const std::vector<float> &, int64_t);
    LatentGenerationInfo generate_latent_info(const GenerationParams & params);
    friend class DotsTtsStreamingSession;
    StreamingScheduleOutput run_streaming_schedule_with_callback(
        const std::vector<int32_t> & schedule_ids,
        const std::vector<int32_t> & audio_placeholder_ids,
        const std::vector<float> & z0_patches,
        const std::vector<float> & time_hiddens,
        float guidance_scale,
        float eos_threshold,
        int64_t max_audio_patch_count,
        bool optimized_decode_inputs,
        const std::vector<float> & global_condition,
        const std::function<bool(const std::vector<float> &, int64_t, bool)> * patch_callback) const;
    StreamingScheduleOutput run_prompt_prefilled_streaming_schedule_with_callback(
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
        const std::vector<float> & global_condition,
        const std::function<bool(const std::vector<float> &, int64_t, bool)> * patch_callback) const;
    std::unique_ptr<Impl> impl_;
};

class DotsTtsStreamingSession {
public:
    ~DotsTtsStreamingSession();

    DotsTtsStreamingSession(const DotsTtsStreamingSession &) = delete;
    DotsTtsStreamingSession & operator=(const DotsTtsStreamingSession &) = delete;

    AudioChunk push_text_token(int32_t token_id);
    void finish_text(const AudioChunkCallback & callback);
    bool is_finished() const;

private:
    friend class DotsTtsRuntime;
    struct Impl;
    explicit DotsTtsStreamingSession(std::unique_ptr<Impl> impl);
    AudioChunk decode_next_audio_chunk(bool continue_audio_span);
    std::unique_ptr<Impl> impl_;
};

std::string load_text_file(const std::string & path);
std::string encode_pcm_mono_i16(const std::vector<float> & samples);
std::string encode_wav_mono_i16(const std::vector<float> & samples, int sample_rate);
std::string encode_mp3_mono_i16(const std::vector<float> & samples, int sample_rate, int bitrate_kbps = 128);
std::string encode_audio_response(const std::vector<float> & samples, int sample_rate, const std::string & format);
std::string audio_content_type(const std::string & format);
void write_wav_mono_f32(const std::string & path, const std::vector<float> & samples, int sample_rate);

class Mp3StreamEncoder {
public:
    Mp3StreamEncoder(int sample_rate, int bitrate_kbps = 128);
    ~Mp3StreamEncoder();

    Mp3StreamEncoder(const Mp3StreamEncoder &) = delete;
    Mp3StreamEncoder & operator=(const Mp3StreamEncoder &) = delete;
    Mp3StreamEncoder(Mp3StreamEncoder &&) noexcept;
    Mp3StreamEncoder & operator=(Mp3StreamEncoder &&) noexcept;

    std::string encode(const std::vector<float> & samples);
    std::string finish();
    int sample_rate() const;
    int bitrate_kbps() const;
    int samples_per_pass() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

GenerationSchedule build_generation_schedule(
    const std::string & text,
    const DotsTtsTokenizer & tokenizer,
    const std::string & template_name,
    int max_audio_tokens);

std::vector<int32_t> audio_placeholder_token_ids(const DotsTtsTokenizer & tokenizer);
std::vector<int32_t> tts_interleave_prefix_token_ids(const DotsTtsTokenizer & tokenizer);
int32_t text_cond_end_token_id(const DotsTtsTokenizer & tokenizer);

} // namespace dots_tts

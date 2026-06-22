#include "dots_tts_internal.h"

#include "ggml.h"
#include "ggml-backend.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif
#include "ggml-cpu.h"
#include "gguf.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace dots_tts {
namespace {

struct GgufContextDeleter {
    void operator()(gguf_context * ctx) const {
        if (ctx != nullptr) {
            gguf_free(ctx);
        }
    }
};

std::string get_string_kv(const gguf_context * ctx, const char * key, const std::string & fallback = {}) {
    const int id = gguf_find_key(ctx, key);
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_STRING) {
        return fallback;
    }
    const char * value = gguf_get_val_str(ctx, id);
    return value != nullptr ? std::string(value) : fallback;
}

int get_i32_kv(const gguf_context * ctx, const char * key, const int fallback = 0) {
    const int id = gguf_find_key(ctx, key);
    if (id < 0) {
        return fallback;
    }
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_UINT8:
            return static_cast<int>(gguf_get_val_u8(ctx, id));
        case GGUF_TYPE_INT8:
            return static_cast<int>(gguf_get_val_i8(ctx, id));
        case GGUF_TYPE_UINT16:
            return static_cast<int>(gguf_get_val_u16(ctx, id));
        case GGUF_TYPE_INT16:
            return static_cast<int>(gguf_get_val_i16(ctx, id));
        case GGUF_TYPE_UINT32:
            return static_cast<int>(gguf_get_val_u32(ctx, id));
        case GGUF_TYPE_INT32:
            return static_cast<int>(gguf_get_val_i32(ctx, id));
        case GGUF_TYPE_UINT64:
            return static_cast<int>(gguf_get_val_u64(ctx, id));
        case GGUF_TYPE_INT64:
            return static_cast<int>(gguf_get_val_i64(ctx, id));
        default:
            return fallback;
    }
}

float get_f32_kv(const gguf_context * ctx, const char * key, const float fallback = 0.0f) {
    const int id = gguf_find_key(ctx, key);
    if (id < 0) {
        return fallback;
    }
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_FLOAT32:
            return gguf_get_val_f32(ctx, id);
        case GGUF_TYPE_FLOAT64:
            return static_cast<float>(gguf_get_val_f64(ctx, id));
        case GGUF_TYPE_INT32:
            return static_cast<float>(gguf_get_val_i32(ctx, id));
        case GGUF_TYPE_UINT32:
            return static_cast<float>(gguf_get_val_u32(ctx, id));
        default:
            return fallback;
    }
}

bool get_bool_kv(const gguf_context * ctx, const char * key, const bool fallback = false) {
    const int id = gguf_find_key(ctx, key);
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_BOOL) {
        return fallback;
    }
    return gguf_get_val_bool(ctx, id);
}

std::vector<int> get_i32_array_kv(const gguf_context * ctx, const char * key, const std::vector<int> & fallback = {}) {
    const int id = gguf_find_key(ctx, key);
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) {
        return fallback;
    }
    const enum gguf_type element_type = gguf_get_arr_type(ctx, id);
    const size_t count = gguf_get_arr_n(ctx, id);
    const void * data = gguf_get_arr_data(ctx, id);
    if (data == nullptr) {
        return fallback;
    }
    std::vector<int> out;
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        switch (element_type) {
            case GGUF_TYPE_INT32:
                out.push_back(static_cast<const int32_t *>(data)[i]);
                break;
            case GGUF_TYPE_UINT32:
                out.push_back(static_cast<int>(static_cast<const uint32_t *>(data)[i]));
                break;
            case GGUF_TYPE_INT64:
                out.push_back(static_cast<int>(static_cast<const int64_t *>(data)[i]));
                break;
            case GGUF_TYPE_UINT64:
                out.push_back(static_cast<int>(static_cast<const uint64_t *>(data)[i]));
                break;
            default:
                return fallback;
        }
    }
    return out;
}

std::vector<float> get_f32_array_kv(const gguf_context * ctx, const char * key) {
    const int id = gguf_find_key(ctx, key);
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) {
        return {};
    }
    const enum gguf_type element_type = gguf_get_arr_type(ctx, id);
    const size_t count = gguf_get_arr_n(ctx, id);
    std::vector<float> out;
    out.reserve(count);
    const void * data = gguf_get_arr_data(ctx, id);
    if (data == nullptr) {
        return {};
    }
    for (size_t i = 0; i < count; ++i) {
        switch (element_type) {
            case GGUF_TYPE_FLOAT32:
                out.push_back(static_cast<const float *>(data)[i]);
                break;
            case GGUF_TYPE_FLOAT64:
                out.push_back(static_cast<float>(static_cast<const double *>(data)[i]));
                break;
            default:
                return {};
        }
    }
    return out;
}

std::string ggml_type_name_string(const enum ggml_type type) {
    return ggml_type_name(type);
}

std::vector<DotsTtsTensorInfo> read_tensor_inventory(const gguf_context * ctx) {
    std::vector<DotsTtsTensorInfo> tensors;
    const int64_t count = gguf_get_n_tensors(ctx);
    tensors.reserve(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        DotsTtsTensorInfo info;
        const char * name = gguf_get_tensor_name(ctx, i);
        info.name = name != nullptr ? std::string(name) : std::string();
        info.type = ggml_type_name_string(gguf_get_tensor_type(ctx, i));
        info.size_bytes = gguf_get_tensor_size(ctx, i);
        info.offset = gguf_get_tensor_offset(ctx, i);
        tensors.push_back(std::move(info));
    }
    return tensors;
}

ModelInfo read_model_info(const gguf_context * ctx) {
    ModelInfo info;
    info.architecture = get_string_kv(ctx, "general.architecture", "unknown");
    info.tokenizer_json = get_string_kv(ctx, "tokenizer.huggingface.json", "");
    info.tensor_count = gguf_get_n_tensors(ctx);
    info.kv_count = gguf_get_n_kv(ctx);

    info.sample_rate = get_i32_kv(ctx, "dots.tts.vocoder.sample_rate",
        get_i32_kv(ctx, "vocoder.sample_rate", info.sample_rate));
    info.patch_size = get_i32_kv(ctx, "dots.tts.patch_size",
        get_i32_kv(ctx, "dots.tts.audio.patch_size", info.patch_size));
    info.latent_dim = get_i32_kv(ctx, "dots.tts.latent_dim",
        get_i32_kv(ctx, "dots.tts.audio.latent_dim", info.latent_dim));
    info.qwen2_layer_count = get_i32_kv(ctx, "dots.tts.qwen2.block_count",
        get_i32_kv(ctx, "dots.tts.llm.block_count", info.qwen2_layer_count));
    info.dit_layer_count = get_i32_kv(ctx, "dots.tts.dit.block_count", info.dit_layer_count);
    info.patch_encoder_layer_count = get_i32_kv(ctx, "dots.tts.patch_encoder.block_count",
        get_i32_kv(ctx, "dots.tts.patch_encoder.layer_count", info.patch_encoder_layer_count));
    return info;
}

std::unique_ptr<gguf_context, GgufContextDeleter> open_gguf_no_alloc(const std::string & model_path) {
    if (model_path.empty()) {
        throw Error("model path is empty");
    }
    if (!std::filesystem::exists(model_path)) {
        throw Error("model file does not exist: " + model_path);
    }

    gguf_init_params params;
    params.no_alloc = true;
    params.ctx = nullptr;

    std::unique_ptr<gguf_context, GgufContextDeleter> ctx(gguf_init_from_file(model_path.c_str(), params));
    if (!ctx) {
        throw Error("failed to open GGUF model: " + model_path);
    }
    return ctx;
}

} // namespace

ModelInfo load_model_info_from_gguf(const std::string & model_path) {
    const auto ctx = open_gguf_no_alloc(model_path);
    return read_model_info(ctx.get());
}

DotsTtsSpec load_spec_from_gguf(const std::string & model_path) {
    const auto ctx = open_gguf_no_alloc(model_path);
    DotsTtsSpec spec;
    spec.info = read_model_info(ctx.get());
    spec.model_type = get_string_kv(ctx.get(), "dots.tts.model_type", "");
    spec.latent_dim = get_i32_kv(ctx.get(), "dots.tts.latent_dim", spec.info.latent_dim);
    spec.patch_size = get_i32_kv(ctx.get(), "dots.tts.patch_size", spec.info.patch_size);
    spec.cfg_droprate = get_f32_kv(ctx.get(), "dots.tts.cfg_droprate", spec.cfg_droprate);
    spec.xvec_drop_rate = get_f32_kv(ctx.get(), "dots.tts.xvec_drop_rate", spec.xvec_drop_rate);
    spec.campplus_embedding_size = get_i32_kv(ctx.get(), "dots.tts.campplus_embedding_size", spec.campplus_embedding_size);
    spec.xvec_max_audio_seconds = get_f32_kv(ctx.get(), "dots.tts.xvec_max_audio_seconds", spec.xvec_max_audio_seconds);
    spec.fm_sigma = get_f32_kv(ctx.get(), "dots.tts.fm_sigma", spec.fm_sigma);

    spec.llm.vocab_size = get_i32_kv(ctx.get(), "dots.tts.llm.vocab_size", spec.llm.vocab_size);
    spec.llm.context_length = get_i32_kv(ctx.get(), "dots.tts.llm.context_length", spec.llm.context_length);
    spec.llm.hidden_size = get_i32_kv(ctx.get(), "dots.tts.llm.hidden_size", spec.llm.hidden_size);
    spec.llm.intermediate_size = get_i32_kv(ctx.get(), "dots.tts.llm.feed_forward_length", spec.llm.intermediate_size);
    spec.llm.block_count = get_i32_kv(ctx.get(), "dots.tts.llm.block_count", spec.info.qwen2_layer_count);
    spec.llm.head_count = get_i32_kv(ctx.get(), "dots.tts.llm.attention.head_count", spec.llm.head_count);
    spec.llm.head_count_kv = get_i32_kv(ctx.get(), "dots.tts.llm.attention.head_count_kv", spec.llm.head_count_kv);
    spec.llm.head_dim = get_i32_kv(ctx.get(), "dots.tts.llm.attention.key_length", spec.llm.head_dim);
    spec.llm.rms_norm_eps = get_f32_kv(ctx.get(), "dots.tts.llm.rms_norm_eps", spec.llm.rms_norm_eps);
    spec.llm.rope_theta = get_f32_kv(ctx.get(), "dots.tts.llm.rope_theta", spec.llm.rope_theta);
    spec.llm.bos_token_id = get_i32_kv(ctx.get(), "dots.tts.llm.bos_token_id", spec.llm.bos_token_id);
    spec.llm.eos_token_id = get_i32_kv(ctx.get(), "dots.tts.llm.eos_token_id", spec.llm.eos_token_id);

    spec.dit.hidden_size = get_i32_kv(ctx.get(), "dots.tts.dit.hidden_size", spec.dit.hidden_size);
    spec.dit.block_count = get_i32_kv(ctx.get(), "dots.tts.dit.block_count", spec.info.dit_layer_count);
    spec.dit.head_count = get_i32_kv(ctx.get(), "dots.tts.dit.attention.head_count", spec.dit.head_count);
    spec.dit.head_dim = get_i32_kv(ctx.get(), "dots.tts.dit.attention.key_length", spec.dit.head_dim);
    spec.dit.feed_forward_length = get_i32_kv(ctx.get(), "dots.tts.dit.feed_forward_length", spec.dit.feed_forward_length);
    spec.dit.input_dim = get_i32_kv(ctx.get(), "dots.tts.dit.input_dim", spec.dit.input_dim);
    spec.dit.output_dim = get_i32_kv(ctx.get(), "dots.tts.dit.output_dim", spec.dit.output_dim);
    spec.dit.time_freq_embedding_length = get_i32_kv(ctx.get(), "dots.tts.dit.time_freq_embedding_length", spec.dit.time_freq_embedding_length);
    spec.dit.qkv_bias = get_bool_kv(ctx.get(), "dots.tts.dit.attention.qkv_bias", spec.dit.qkv_bias);
    spec.dit.qk_norm = get_bool_kv(ctx.get(), "dots.tts.dit.attention.qk_norm", spec.dit.qk_norm);
    spec.dit.modulation = get_bool_kv(ctx.get(), "dots.tts.dit.modulation", spec.dit.modulation);
    spec.dit.rotary_bias = get_bool_kv(ctx.get(), "dots.tts.dit.attention.rotary_bias", spec.dit.rotary_bias);
    spec.dit.rotary_theta = get_f32_kv(ctx.get(), "dots.tts.dit.attention.rotary_theta", spec.dit.rotary_theta);
    spec.dit.qk_norm_eps = get_f32_kv(ctx.get(), "dots.tts.dit.attention.qk_norm_eps", spec.dit.qk_norm_eps);
    spec.dit.layer_norm_eps = get_f32_kv(ctx.get(), "dots.tts.dit.layer_norm_eps", spec.dit.layer_norm_eps);

    spec.patch_encoder.latent_dim = spec.latent_dim;
    spec.patch_encoder.patch_size = spec.patch_size;
    spec.patch_encoder.hidden_size = get_i32_kv(ctx.get(), "dots.tts.patch_encoder.hidden_size", spec.patch_encoder.hidden_size);
    spec.patch_encoder.output_dim = get_i32_kv(ctx.get(), "dots.tts.patch_encoder.output_dim", spec.patch_encoder.output_dim);
    spec.patch_encoder.block_count = get_i32_kv(ctx.get(), "dots.tts.patch_encoder.block_count", spec.info.patch_encoder_layer_count);
    spec.patch_encoder.head_count = get_i32_kv(ctx.get(), "dots.tts.patch_encoder.attention.head_count", spec.patch_encoder.head_count);
    spec.patch_encoder.head_dim = get_i32_kv(ctx.get(), "dots.tts.patch_encoder.attention.key_length", spec.patch_encoder.head_dim);
    spec.patch_encoder.feed_forward_length = get_i32_kv(ctx.get(), "dots.tts.patch_encoder.feed_forward_length", spec.patch_encoder.feed_forward_length);
    spec.patch_encoder.in_ds_rate = get_i32_kv(ctx.get(), "dots.tts.patch_encoder.in_ds_rate", spec.patch_encoder.in_ds_rate);
    spec.patch_encoder.out_ds_rate = get_i32_kv(ctx.get(), "dots.tts.patch_encoder.out_ds_rate", spec.patch_encoder.out_ds_rate);
    spec.patch_encoder.causal = get_bool_kv(ctx.get(), "dots.tts.patch_encoder.causal", spec.patch_encoder.causal);
    spec.patch_encoder.qkv_bias = get_bool_kv(ctx.get(), "dots.tts.patch_encoder.attention.qkv_bias", spec.patch_encoder.qkv_bias);
    spec.patch_encoder.qk_norm = get_bool_kv(ctx.get(), "dots.tts.patch_encoder.attention.qk_norm", spec.patch_encoder.qk_norm);
    spec.patch_encoder.rotary_bias = get_bool_kv(ctx.get(), "dots.tts.patch_encoder.attention.rotary_bias", spec.patch_encoder.rotary_bias);
    spec.patch_encoder.rotary_theta = get_f32_kv(ctx.get(), "dots.tts.patch_encoder.attention.rotary_theta", spec.patch_encoder.rotary_theta);
    spec.patch_encoder.layer_norm_eps = get_f32_kv(ctx.get(), "dots.tts.patch_encoder.layer_norm_eps", spec.patch_encoder.layer_norm_eps);

    spec.vocoder.sample_rate = get_i32_kv(ctx.get(), "dots.tts.vocoder.sample_rate", spec.vocoder.sample_rate);
    spec.vocoder.latent_dim = get_i32_kv(ctx.get(), "dots.tts.vocoder.latent_dim", spec.vocoder.latent_dim);
    spec.vocoder.upsample_initial_channel = get_i32_kv(ctx.get(), "dots.tts.vocoder.upsample_initial_channel", spec.vocoder.upsample_initial_channel);
    spec.vocoder.upsample_rates = get_i32_array_kv(ctx.get(), "dots.tts.vocoder.upsample_rates", {10, 6, 4, 2, 2, 2});
    spec.vocoder.upsample_kernel_sizes = get_i32_array_kv(ctx.get(), "dots.tts.vocoder.upsample_kernel_sizes", {20, 12, 8, 4, 4, 4});
    spec.vocoder.resblock_kernel_sizes = get_i32_array_kv(ctx.get(), "dots.tts.vocoder.resblock_kernel_sizes", {3, 7, 11});
    spec.vocoder.resblock_dilation_sizes_flat = get_i32_array_kv(ctx.get(), "dots.tts.vocoder.resblock_dilation_sizes", {1, 3, 5, 1, 3, 5, 1, 3, 5});
    spec.vocoder.resblock_dilation_group_size = get_i32_kv(ctx.get(), "dots.tts.vocoder.resblock_dilation_group_size", spec.vocoder.resblock_dilation_group_size);
    spec.vocoder.mi_num_layers = get_i32_kv(ctx.get(), "dots.tts.vocoder.mi_num_layers", spec.vocoder.mi_num_layers);
    spec.vocoder.causal = get_bool_kv(ctx.get(), "dots.tts.vocoder.causal", spec.vocoder.causal);
    spec.vocoder.causal_encoder = get_bool_kv(ctx.get(), "dots.tts.vocoder.causal_encoder", spec.vocoder.causal_encoder);
    spec.vocoder.encoder_base_channels = get_i32_kv(ctx.get(), "dots.tts.vocoder.encoder_base_channels", spec.vocoder.encoder_base_channels);
    spec.vocoder.encoder_channels = get_i32_array_kv(ctx.get(), "dots.tts.vocoder.encoder_channels", {12, 24, 48, 96, 192, 384, 768});
    spec.vocoder.encoder_downsample_factors = get_i32_array_kv(ctx.get(), "dots.tts.vocoder.encoder_downsample_factors", {2, 2, 2, 4, 6, 10});
    spec.vocoder.encoder_proj_kernel_size = get_i32_kv(ctx.get(), "dots.tts.vocoder.encoder_proj_kernel_size", spec.vocoder.encoder_proj_kernel_size);
    spec.vocoder.encoder_stack_kernel_size = get_i32_kv(ctx.get(), "dots.tts.vocoder.encoder_stack_kernel_size", spec.vocoder.encoder_stack_kernel_size);
    spec.vocoder.encoder_stack_dilation_base = get_i32_kv(ctx.get(), "dots.tts.vocoder.encoder_stack_dilation_base", spec.vocoder.encoder_stack_dilation_base);
    spec.vocoder.encoder_stacks = get_i32_kv(ctx.get(), "dots.tts.vocoder.encoder_stacks", spec.vocoder.encoder_stacks);
    spec.vocoder.encoder_lookahead = get_i32_kv(ctx.get(), "dots.tts.vocoder.encoder_lookahead", spec.vocoder.encoder_lookahead);

    spec.latent_mean = get_f32_array_kv(ctx.get(), "dots.tts.latent_stats.mean");
    spec.latent_var = get_f32_array_kv(ctx.get(), "dots.tts.latent_stats.var");
    spec.components.labels = {"core", "llm", "dit", "patch_encoder", "vocoder", "speaker"};
    spec.tensors = read_tensor_inventory(ctx.get());
    return spec;
}

const DotsTtsTensorInfo & require_tensor_info(const DotsTtsSpec & spec, const std::string & name) {
    for (const DotsTtsTensorInfo & tensor : spec.tensors) {
        if (tensor.name == name) {
            return tensor;
        }
    }
    throw Error("GGUF is missing required dots.tts tensor: " + name);
}

DotsTtsLoadedModel::DotsTtsLoadedModel(DotsTtsLoadedModel && other) noexcept
    : weight_ctx(other.weight_ctx),
      backend(other.backend),
      weight_buffer(other.weight_buffer),
      options(std::move(other.options)),
      tensors(std::move(other.tensors)) {
    other.weight_ctx = nullptr;
    other.backend = nullptr;
    other.weight_buffer = nullptr;
}

DotsTtsLoadedModel & DotsTtsLoadedModel::operator=(DotsTtsLoadedModel && other) noexcept {
    if (this == &other) {
        return *this;
    }
    this->~DotsTtsLoadedModel();
    weight_ctx = other.weight_ctx;
    backend = other.backend;
    weight_buffer = other.weight_buffer;
    options = std::move(other.options);
    tensors = std::move(other.tensors);
    other.weight_ctx = nullptr;
    other.backend = nullptr;
    other.weight_buffer = nullptr;
    return *this;
}

DotsTtsLoadedModel::~DotsTtsLoadedModel() {
    if (weight_buffer != nullptr) {
        ggml_backend_buffer_free(weight_buffer);
        weight_buffer = nullptr;
    }
    if (backend != nullptr) {
        ggml_backend_free(backend);
        backend = nullptr;
    }
    if (weight_ctx != nullptr) {
        ggml_free(weight_ctx);
        weight_ctx = nullptr;
    }
}

ggml_tensor * DotsTtsLoadedModel::require_tensor(const std::string & name) const {
    const auto it = tensors.find(name);
    if (it == tensors.end() || it->second == nullptr) {
        throw Error("GGUF tensor is not loaded: " + name);
    }
    return it->second;
}

DotsTtsLoadedModel load_model_tensors(const std::string & model_path, const RuntimeOptions & options) {
    if (!std::filesystem::exists(model_path)) {
        throw Error("model file does not exist: " + model_path);
    }

    DotsTtsLoadedModel model;
    model.options = options;
    if (options.backend == "cpu") {
        model.backend = ggml_backend_cpu_init();
        if (model.backend == nullptr) {
            throw Error("failed to initialize GGML CPU backend");
        }
        ggml_backend_cpu_set_n_threads(model.backend, options.threads);
    } else if (options.backend == "cuda") {
#ifdef GGML_USE_CUDA
        model.backend = ggml_backend_cuda_init(options.device);
        if (model.backend == nullptr) {
            throw Error("failed to initialize GGML CUDA backend device " + std::to_string(options.device));
        }
#else
        throw Error("CUDA backend requested but ggml was built without GGML_CUDA=ON");
#endif
    } else {
        throw Error("unsupported backend: " + options.backend + " (expected cpu or cuda)");
    }

    gguf_init_params params;
    params.no_alloc = true;
    params.ctx = &model.weight_ctx;
    std::unique_ptr<gguf_context, GgufContextDeleter> gguf(gguf_init_from_file(model_path.c_str(), params));
    if (!gguf || model.weight_ctx == nullptr) {
        throw Error("failed to load GGUF tensor headers: " + model_path);
    }

    model.weight_buffer = alloc_backend_ctx_tensors_checked(
        model.weight_ctx,
        model.backend,
        options,
        "GGUF weight");
    ggml_backend_buffer_set_usage(model.weight_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::ifstream file(model_path, std::ios::binary);
    if (!file) {
        throw Error("failed to open GGUF tensor payloads: " + model_path);
    }

    const size_t data_offset = gguf_get_data_offset(gguf.get());
    const int64_t n_tensors = gguf_get_n_tensors(gguf.get());
    std::vector<uint8_t> bytes;
    model.tensors.reserve(static_cast<size_t>(n_tensors));
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gguf.get(), i);
        ggml_tensor * tensor = ggml_get_tensor(model.weight_ctx, name);
        if (tensor == nullptr) {
            throw Error(std::string("GGUF tensor not in ggml context: ") + name);
        }
        const size_t nbytes = ggml_nbytes(tensor);
        bytes.resize(nbytes);
        file.seekg(static_cast<std::streamoff>(data_offset + gguf_get_tensor_offset(gguf.get(), i)));
        file.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(nbytes));
        if (!file) {
            throw Error(std::string("failed to read tensor data: ") + name);
        }
        ggml_backend_tensor_set(tensor, bytes.data(), 0, nbytes);
        model.tensors.emplace(name, tensor);
    }
    return model;
}

} // namespace dots_tts

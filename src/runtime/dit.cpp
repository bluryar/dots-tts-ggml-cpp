#include "dots_tts_internal.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <tuple>

namespace dots_tts {

namespace {

void validate_latent_stats(const DotsTtsSpec & spec) {
    if (spec.latent_mean.size() != static_cast<size_t>(spec.latent_dim) ||
        spec.latent_var.size() != static_cast<size_t>(spec.latent_dim)) {
        throw Error("dots.tts latent stats metadata must contain mean/var vectors matching latent_dim");
    }
}

} // namespace

std::vector<float> denormalize_latent_host(
    const DotsTtsSpec & spec,
    const std::vector<float> & latent) {
    validate_latent_stats(spec);
    if (spec.latent_dim <= 0) {
        throw Error("latent_dim must be positive");
    }
    if (latent.empty() || latent.size() % static_cast<size_t>(spec.latent_dim) != 0) {
        throw Error("latent denormalize expected source-order latent values with trailing latent_dim");
    }
    std::vector<float> out(latent.size());
    for (size_t i = 0; i < latent.size(); ++i) {
        const size_t channel = i % static_cast<size_t>(spec.latent_dim);
        out[i] = latent[i] * std::sqrt(spec.latent_var[channel]) + spec.latent_mean[channel];
    }
    return out;
}

std::vector<float> build_flow_matching_time_hiddens_host(
    const DotsTtsSpec & spec,
    const int num_steps) {
    if (num_steps <= 0) {
        throw Error("num_steps must be positive");
    }
    const int dim = spec.dit.time_freq_embedding_length;
    const int half = dim / 2;
    if (half <= 0) {
        throw Error("DiT time_freq_embedding_length must be at least 2");
    }
    std::vector<float> freqs(static_cast<size_t>(half));
    const float log_base = std::log(10000.0f);
    for (int i = 0; i < half; ++i) {
        freqs[static_cast<size_t>(i)] = std::exp(-log_base * static_cast<float>(i) / static_cast<float>(half));
    }

    std::vector<float> rows(static_cast<size_t>(num_steps) * static_cast<size_t>(dim), 0.0f);
    for (int step = 0; step < num_steps; ++step) {
        const float timestep = static_cast<float>(step) / static_cast<float>(num_steps);
        const size_t row_offset = static_cast<size_t>(step) * static_cast<size_t>(dim);
        for (int i = 0; i < half; ++i) {
            const float arg = timestep * freqs[static_cast<size_t>(i)];
            rows[row_offset + static_cast<size_t>(i)] = std::cos(arg);
            rows[row_offset + static_cast<size_t>(half + i)] = std::sin(arg);
        }
    }
    return rows;
}

namespace {

int64_t fm_history_bucket_capacity(
    const DotsTtsSpec & spec,
    const int64_t seq_len,
    const bool optimized) {
    if (seq_len <= 0) {
        throw Error("FM sequence length must be positive");
    }
    if (!optimized) {
        return seq_len;
    }
    const int64_t stride = static_cast<int64_t>(1 + spec.patch_size);
    const int64_t requested_patch_count = (seq_len + stride - 1) / stride;
    const int64_t buckets[] = {32, 64, 128, 256, 512, 1024};
    for (const int64_t bucket : buckets) {
        if (requested_patch_count <= bucket) {
            return bucket * stride;
        }
    }
    throw Error("FM sequence length exceeds largest optimized bucket");
}

void append_rows(
    std::vector<float> & target,
    const int64_t target_row,
    const std::vector<float> & source,
    const int64_t source_rows,
    const int64_t width) {
    const size_t source_size = static_cast<size_t>(source_rows) * static_cast<size_t>(width);
    if (source.size() != source_size) {
        throw Error("FM projected chunk size does not match rows * dit_hidden_size");
    }
    std::copy(source.begin(), source.end(), target.begin() + static_cast<ptrdiff_t>(target_row * width));
}

struct LinearTensors {
    ggml_tensor * weight = nullptr;
    ggml_tensor * bias = nullptr;
};

struct DiTBlockTensors {
    ggml_tensor * ada_weight = nullptr;
    ggml_tensor * ada_bias = nullptr;
    ggml_tensor * q_weight = nullptr;
    ggml_tensor * k_weight = nullptr;
    ggml_tensor * v_weight = nullptr;
    ggml_tensor * o_weight = nullptr;
    ggml_tensor * o_bias = nullptr;
    ggml_tensor * q_norm = nullptr;
    ggml_tensor * k_norm = nullptr;
    ggml_tensor * ffn_up_weight = nullptr;
    ggml_tensor * ffn_up_bias = nullptr;
    ggml_tensor * ffn_down_weight = nullptr;
    ggml_tensor * ffn_down_bias = nullptr;
};

struct DiTVelocityGraphOwner {
    std::vector<uint8_t> mem;
    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_gallocr_t allocr = nullptr;
    ggml_tensor * sequence = nullptr;
    ggml_tensor * time_hidden = nullptr;
    ggml_tensor * positions = nullptr;
    ggml_tensor * attention_mask = nullptr;
    ggml_tensor * global_condition = nullptr;
    ggml_tensor * velocity = nullptr;
    int64_t seq_len = 0;
    bool use_attention_mask = false;
    bool use_global_condition = false;

    DiTVelocityGraphOwner() = default;
    DiTVelocityGraphOwner(const DiTVelocityGraphOwner &) = delete;
    DiTVelocityGraphOwner & operator=(const DiTVelocityGraphOwner &) = delete;
    ~DiTVelocityGraphOwner() {
        if (allocr != nullptr) {
            ggml_gallocr_free(allocr);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

std::unique_ptr<DiTVelocityGraphOwner> build_dit_velocity_graph_owner(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    int64_t seq_len,
    bool use_attention_mask,
    bool use_global_condition);

struct DiTVelocityOwnerCache {
    std::map<std::tuple<ggml_backend_t, int64_t, bool, bool>, std::unique_ptr<DiTVelocityGraphOwner>> owners;
};

DiTVelocityGraphOwner & require_dit_velocity_owner(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int64_t seq_len,
    const bool use_attention_mask,
    const bool use_global_condition,
    std::shared_ptr<void> * cache_ptr) {
    if (cache_ptr == nullptr) {
        static thread_local std::unique_ptr<DiTVelocityGraphOwner> local_owner;
        if (!local_owner ||
            local_owner->seq_len != seq_len ||
            local_owner->use_attention_mask != use_attention_mask ||
            local_owner->use_global_condition != use_global_condition) {
            local_owner = build_dit_velocity_graph_owner(spec, model, seq_len, use_attention_mask, use_global_condition);
        }
        return *local_owner;
    }
    std::shared_ptr<DiTVelocityOwnerCache> cache =
        std::static_pointer_cast<DiTVelocityOwnerCache>(*cache_ptr);
    if (!cache) {
        cache = std::make_shared<DiTVelocityOwnerCache>();
        *cache_ptr = cache;
    }
    const auto key = std::make_tuple(model.backend, seq_len, use_attention_mask, use_global_condition);
    std::unique_ptr<DiTVelocityGraphOwner> & owner = cache->owners[key];
    if (!owner) {
        owner = build_dit_velocity_graph_owner(spec, model, seq_len, use_attention_mask, use_global_condition);
    }
    return *owner;
}

LinearTensors require_linear_tensors(DotsTtsLoadedModel & model, const std::string & prefix) {
    return {
        model.require_tensor(prefix + ".weight"),
        model.require_tensor(prefix + ".bias"),
    };
}

DiTBlockTensors require_dit_block_tensors(DotsTtsLoadedModel & model, const int block_index) {
    const std::string prefix = "dit.blk." + std::to_string(block_index);
    auto optional_tensor = [&model](const std::string & name) -> ggml_tensor * {
        const auto it = model.tensors.find(name);
        if (it == model.tensors.end()) {
            return nullptr;
        }
        return it->second;
    };
    return {
        model.require_tensor(prefix + ".ada.weight"),
        model.require_tensor(prefix + ".ada.bias"),
        model.require_tensor(prefix + ".attn.q.weight"),
        model.require_tensor(prefix + ".attn.k.weight"),
        model.require_tensor(prefix + ".attn.v.weight"),
        model.require_tensor(prefix + ".attn.o.weight"),
        model.require_tensor(prefix + ".attn.o.bias"),
        optional_tensor(prefix + ".attn.q_norm.weight"),
        optional_tensor(prefix + ".attn.k_norm.weight"),
        model.require_tensor(prefix + ".ffn.up.weight"),
        model.require_tensor(prefix + ".ffn.up.bias"),
        model.require_tensor(prefix + ".ffn.down.weight"),
        model.require_tensor(prefix + ".ffn.down.bias"),
    };
}

ggml_tensor * linear(
    ggml_context * ctx,
    ggml_tensor * x,
    ggml_tensor * weight,
    ggml_tensor * bias) {
    ggml_tensor * out = ggml_mul_mat(ctx, weight, x);
    if (bias != nullptr) {
        out = ggml_add(ctx, out, ggml_repeat(ctx, bias, out));
    }
    return out;
}

ggml_tensor * rms_norm_affine(
    ggml_context * ctx,
    ggml_tensor * x,
    ggml_tensor * weight,
    const float eps) {
    ggml_tensor * out = ggml_rms_norm(ctx, x, eps);
    return ggml_mul(ctx, out, ggml_repeat(ctx, weight, out));
}

ggml_tensor * as_4d(ggml_context * ctx, ggml_tensor * tensor) {
    return ggml_reshape_4d(ctx, tensor, tensor->ne[0], tensor->ne[1], tensor->ne[2], 1);
}

ggml_tensor * slice_2d_rows(
    ggml_context * ctx,
    ggml_tensor * tensor,
    const int64_t start,
    const int64_t length) {
    ggml_tensor * view = ggml_view_2d(
        ctx,
        tensor,
        length,
        tensor->ne[1],
        tensor->nb[1],
        static_cast<size_t>(start) * ggml_element_size(tensor));
    return ggml_cont_2d(ctx, view, length, view->ne[1]);
}

ggml_tensor * modulate(
    ggml_context * ctx,
    ggml_tensor * x,
    ggml_tensor * shift,
    ggml_tensor * scale) {
    return ggml_add(ctx, ggml_mul(ctx, x, ggml_scale_bias(ctx, scale, 1.0f, 1.0f)), shift);
}

ggml_tensor * gelu_tanh_approx(ggml_context * ctx, ggml_tensor * x) {
    ggml_tensor * cubic_term = ggml_mul(ctx, x, ggml_scale_bias(ctx, ggml_sqr(ctx, x), 0.044715f, 1.0f));
    ggml_tensor * inner = ggml_scale(ctx, cubic_term, 0.7978845608028654f);
    return ggml_scale(ctx, ggml_mul(ctx, x, ggml_scale_bias(ctx, ggml_tanh(ctx, inner), 1.0f, 1.0f)), 0.5f);
}

void validate_dit_block_tensor_shapes(const DotsTtsSpec & spec, const DiTBlockTensors & tensors, const int block_index) {
    const int64_t hidden = spec.dit.hidden_size;
    const int64_t attn_hidden = static_cast<int64_t>(spec.dit.head_count) * spec.dit.head_dim;
    const int64_t intermediate = spec.dit.feed_forward_length;
    const std::string prefix = "dit.blk." + std::to_string(block_index);
    validate_ne(prefix + ".ada.weight", tensor_ne(tensors.ada_weight), {hidden, hidden * 6, 1, 1});
    validate_ne(prefix + ".ada.bias", tensor_ne(tensors.ada_bias), {hidden * 6, 1, 1, 1});
    validate_ne(prefix + ".attn.q.weight", tensor_ne(tensors.q_weight), {hidden, attn_hidden, 1, 1});
    validate_ne(prefix + ".attn.k.weight", tensor_ne(tensors.k_weight), {hidden, attn_hidden, 1, 1});
    validate_ne(prefix + ".attn.v.weight", tensor_ne(tensors.v_weight), {hidden, attn_hidden, 1, 1});
    validate_ne(prefix + ".attn.o.weight", tensor_ne(tensors.o_weight), {attn_hidden, hidden, 1, 1});
    validate_ne(prefix + ".attn.o.bias", tensor_ne(tensors.o_bias), {hidden, 1, 1, 1});
    if (tensors.q_norm != nullptr) {
        validate_ne(prefix + ".attn.q_norm.weight", tensor_ne(tensors.q_norm), {spec.dit.head_dim, 1, 1, 1});
    }
    if (tensors.k_norm != nullptr) {
        validate_ne(prefix + ".attn.k_norm.weight", tensor_ne(tensors.k_norm), {spec.dit.head_dim, 1, 1, 1});
    }
    validate_ne(prefix + ".ffn.up.weight", tensor_ne(tensors.ffn_up_weight), {hidden, intermediate, 1, 1});
    validate_ne(prefix + ".ffn.up.bias", tensor_ne(tensors.ffn_up_bias), {intermediate, 1, 1, 1});
    validate_ne(prefix + ".ffn.down.weight", tensor_ne(tensors.ffn_down_weight), {intermediate, hidden, 1, 1});
    validate_ne(prefix + ".ffn.down.bias", tensor_ne(tensors.ffn_down_bias), {hidden, 1, 1, 1});
}

std::vector<float> run_dit_linear_graph(
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    const int64_t input_dim,
    const int64_t output_dim,
    const int64_t seq_len,
    const std::string & input_name,
    const std::string & output_name,
    const std::function<ggml_tensor *(ggml_context *, ggml_tensor *)> & build) {
    if (seq_len <= 0) {
        throw Error(output_name + " requires a positive sequence length");
    }
    if (input_dim <= 0 || output_dim <= 0) {
        throw Error(output_name + " requires positive input and output dimensions");
    }
    if (values.size() != static_cast<size_t>(input_dim * seq_len)) {
        throw Error(output_name + " input size does not match input_dim * seq_len");
    }

    const size_t mem_size = 96 * 1024 * 1024;
    GgmlArena mem = allocate_ggml_arena(mem_size);
    ggml_init_params params;
    params.mem_size = mem_size;
    params.mem_buffer = mem.get();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create " + output_name + " ggml context");
    }

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input_dim, seq_len);
    ggml_set_name(input, input_name.c_str());
    ggml_set_input(input);
    ggml_tensor * out = build(ctx, input);
    out = ggml_dup(ctx, out);
    ggml_set_name(out, output_name.c_str());
    ggml_set_output(out);
    validate_ne(output_name, tensor_ne(out), {output_dim, seq_len, 1, 1});

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate " + output_name + " graph tensors");
    }
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error(output_name + " graph compute failed");
    }

    std::vector<float> result(static_cast<size_t>(output_dim) * static_cast<size_t>(seq_len));
    ggml_backend_tensor_get(out, result.data(), 0, result.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return result;
}

ggml_tensor * dit_self_attention_2d(
    ggml_context * ctx,
    const DotsTtsSpec & spec,
    ggml_tensor * x,
    const DiTBlockTensors & weights,
    ggml_tensor * positions,
    ggml_tensor * attention_mask) {
    const int64_t seq_len = x->ne[1];
    const int64_t head_dim = spec.dit.head_dim;
    const int64_t head_count = spec.dit.head_count;
    ggml_tensor * q = linear(ctx, x, weights.q_weight, nullptr);
    ggml_tensor * k = linear(ctx, x, weights.k_weight, nullptr);
    ggml_tensor * v = linear(ctx, x, weights.v_weight, nullptr);
    q = ggml_reshape_3d(ctx, q, head_dim, head_count, seq_len);
    k = ggml_reshape_3d(ctx, k, head_dim, head_count, seq_len);
    v = ggml_reshape_3d(ctx, v, head_dim, head_count, seq_len);
    if (weights.q_norm != nullptr) {
        q = rms_norm_affine(ctx, q, weights.q_norm, spec.dit.qk_norm_eps);
    }
    if (weights.k_norm != nullptr) {
        k = rms_norm_affine(ctx, k, weights.k_norm, spec.dit.qk_norm_eps);
    }
    if (positions != nullptr && spec.dit.rotary_bias) {
        q = ggml_rope_ext(ctx, q, positions, nullptr, head_dim, 2, seq_len, spec.dit.rotary_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx, k, positions, nullptr, head_dim, 2, seq_len, spec.dit.rotary_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    }
    ggml_tensor * q4 = ggml_permute(ctx, as_4d(ctx, q), 0, 2, 1, 3);
    ggml_tensor * k4 = ggml_permute(ctx, as_4d(ctx, k), 0, 2, 1, 3);
    ggml_tensor * scores = ggml_mul_mat(ctx, k4, q4);
    ggml_tensor * mask = attention_mask != nullptr ? attention_mask : ggml_scale(ctx, scores, 0.0f);
    ggml_tensor * probs = ggml_soft_max_ext(ctx, scores, mask, 1.0f / std::sqrt(static_cast<float>(head_dim)), 0.0f);
    ggml_tensor * v_for_mm = ggml_cont(ctx, ggml_permute(ctx, as_4d(ctx, v), 1, 2, 0, 3));
    ggml_tensor * attn = ggml_mul_mat(ctx, v_for_mm, probs);
    attn = ggml_permute(ctx, attn, 0, 2, 1, 3);
    attn = ggml_cont_2d(ctx, attn, head_dim * head_count, seq_len);
    return linear(ctx, attn, weights.o_weight, weights.o_bias);
}

ggml_tensor * dit_feed_forward_2d(ggml_context * ctx, ggml_tensor * x, const DiTBlockTensors & weights) {
    ggml_tensor * up = linear(ctx, x, weights.ffn_up_weight, weights.ffn_up_bias);
    ggml_tensor * act = gelu_tanh_approx(ctx, up);
    return linear(ctx, act, weights.ffn_down_weight, weights.ffn_down_bias);
}

ggml_tensor * dit_block_2d_tensor(
    ggml_context * ctx,
    const DotsTtsSpec & spec,
    ggml_tensor * x,
    ggml_tensor * time_embed,
    const DiTBlockTensors & weights,
    ggml_tensor * positions,
    ggml_tensor * attention_mask) {
    const int64_t hidden = spec.dit.hidden_size;
    ggml_tensor * ada = linear(ctx, ggml_silu(ctx, time_embed), weights.ada_weight, weights.ada_bias);
    ggml_tensor * shift_attn = slice_2d_rows(ctx, ada, 0, hidden);
    ggml_tensor * scale_attn = slice_2d_rows(ctx, ada, hidden, hidden);
    ggml_tensor * gate_attn = slice_2d_rows(ctx, ada, hidden * 2, hidden);
    ggml_tensor * shift_ffn = slice_2d_rows(ctx, ada, hidden * 3, hidden);
    ggml_tensor * scale_ffn = slice_2d_rows(ctx, ada, hidden * 4, hidden);
    ggml_tensor * gate_ffn = slice_2d_rows(ctx, ada, hidden * 5, hidden);

    ggml_tensor * norm = ggml_norm(ctx, x, spec.dit.layer_norm_eps);
    norm = modulate(ctx, norm, shift_attn, scale_attn);
    ggml_tensor * attn = dit_self_attention_2d(ctx, spec, norm, weights, positions, attention_mask);
    ggml_tensor * cur = ggml_add(ctx, x, ggml_mul(ctx, attn, gate_attn));
    norm = ggml_norm(ctx, cur, spec.dit.layer_norm_eps);
    norm = modulate(ctx, norm, shift_ffn, scale_ffn);
    ggml_tensor * ffn = dit_feed_forward_2d(ctx, norm, weights);
    return ggml_add(ctx, cur, ggml_mul(ctx, ffn, gate_ffn));
}

ggml_tensor * dit_final_layer_2d_tensor(
    ggml_context * ctx,
    const DotsTtsSpec & spec,
    ggml_tensor * x,
    ggml_tensor * time_embed,
    const LinearTensors & ada,
    const LinearTensors & output) {
    const int64_t hidden = spec.dit.hidden_size;
    ggml_tensor * ada_out = linear(ctx, ggml_silu(ctx, time_embed), ada.weight, ada.bias);
    ggml_tensor * shift = slice_2d_rows(ctx, ada_out, 0, hidden);
    ggml_tensor * scale = slice_2d_rows(ctx, ada_out, hidden, hidden);
    ggml_tensor * cur = ggml_norm(ctx, x, spec.dit.layer_norm_eps);
    cur = modulate(ctx, cur, shift, scale);
    return linear(ctx, cur, output.weight, output.bias);
}

std::vector<float> run_dit_block_graph(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const DiTBlockTensors & weights,
    const std::vector<float> & hidden_states,
    const std::vector<float> & time_embed,
    const std::vector<int32_t> & positions,
    const int64_t seq_len,
    const std::vector<float> & attention_mask) {
    const int64_t hidden = spec.dit.hidden_size;
    if (seq_len <= 0) {
        throw Error("DiT block debug requires a positive seq_len");
    }
    if (hidden_states.size() != static_cast<size_t>(hidden * seq_len)) {
        throw Error("DiT block hidden_states size does not match hidden_size * seq_len");
    }
    if (time_embed.size() != static_cast<size_t>(hidden)) {
        throw Error("DiT block time_embed size does not match hidden_size");
    }
    if (spec.dit.rotary_bias && positions.size() != static_cast<size_t>(seq_len)) {
        throw Error("DiT block positions size does not match seq_len");
    }
    if (!attention_mask.empty() &&
        attention_mask.size() != static_cast<size_t>(seq_len * seq_len * spec.dit.head_count)) {
        throw Error("DiT block attention_mask size must match seq_len * seq_len * head_count in GGML additive order");
    }

    const size_t mem_size = 512 * 1024 * 1024;
    GgmlArena mem = allocate_ggml_arena(mem_size);
    ggml_init_params params;
    params.mem_size = mem_size;
    params.mem_buffer = mem.get();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create DiT block ggml context");
    }

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, seq_len);
    ggml_set_name(x, "dots.dit.block.x");
    ggml_set_input(x);
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, 1);
    ggml_set_name(t, "dots.dit.block.time_embed");
    ggml_set_input(t);
    ggml_tensor * pos = nullptr;
    if (spec.dit.rotary_bias) {
        pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seq_len);
        ggml_set_name(pos, "dots.dit.block.positions");
        ggml_set_input(pos);
    }
    ggml_tensor * mask = nullptr;
    if (!attention_mask.empty()) {
        mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, seq_len, seq_len, spec.dit.head_count, 1);
        ggml_set_name(mask, "dots.dit.block.attention_mask");
        ggml_set_input(mask);
    }

    ggml_tensor * out = dit_block_2d_tensor(ctx, spec, x, t, weights, pos, mask);
    out = ggml_dup(ctx, out);
    ggml_set_name(out, "dots.dit.block.out");
    ggml_set_output(out);
    validate_ne("dots.dit.block.out", tensor_ne(out), {hidden, seq_len, 1, 1});

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 1024, false);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate DiT block graph tensors");
    }
    ggml_backend_tensor_set(x, hidden_states.data(), 0, hidden_states.size() * sizeof(float));
    ggml_backend_tensor_set(t, time_embed.data(), 0, time_embed.size() * sizeof(float));
    if (pos != nullptr) {
        ggml_backend_tensor_set(pos, positions.data(), 0, positions.size() * sizeof(int32_t));
    }
    if (mask != nullptr) {
        ggml_backend_tensor_set(mask, attention_mask.data(), 0, attention_mask.size() * sizeof(float));
    }
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("DiT block graph compute failed");
    }

    std::vector<float> result(static_cast<size_t>(hidden) * static_cast<size_t>(seq_len));
    ggml_backend_tensor_get(out, result.data(), 0, result.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return result;
}

std::vector<float> run_dit_final_graph(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden_states,
    const std::vector<float> & time_embed,
    const LinearTensors & ada,
    const LinearTensors & output,
    const int64_t seq_len) {
    const int64_t hidden = spec.dit.hidden_size;
    const int64_t out_dim = spec.dit.output_dim;
    if (seq_len <= 0) {
        throw Error("DiT final layer debug requires a positive seq_len");
    }
    if (hidden_states.size() != static_cast<size_t>(hidden * seq_len)) {
        throw Error("DiT final layer hidden_states size does not match hidden_size * seq_len");
    }
    if (time_embed.size() != static_cast<size_t>(hidden)) {
        throw Error("DiT final layer time_embed size does not match hidden_size");
    }

    const size_t mem_size = 128 * 1024 * 1024;
    GgmlArena mem = allocate_ggml_arena(mem_size);
    ggml_init_params params;
    params.mem_size = mem_size;
    params.mem_buffer = mem.get();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create DiT final layer ggml context");
    }

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, seq_len);
    ggml_set_name(x, "dots.dit.final.x");
    ggml_set_input(x);
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, 1);
    ggml_set_name(t, "dots.dit.final.time_embed");
    ggml_set_input(t);

    ggml_tensor * final_out = dit_final_layer_2d_tensor(ctx, spec, x, t, ada, output);
    final_out = ggml_dup(ctx, final_out);
    ggml_set_name(final_out, "dots.dit.final.out");
    ggml_set_output(final_out);
    validate_ne("dots.dit.final.out", tensor_ne(final_out), {out_dim, seq_len, 1, 1});

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 128, false);
    ggml_build_forward_expand(graph, final_out);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate DiT final layer graph tensors");
    }
    ggml_backend_tensor_set(x, hidden_states.data(), 0, hidden_states.size() * sizeof(float));
    ggml_backend_tensor_set(t, time_embed.data(), 0, time_embed.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("DiT final layer graph compute failed");
    }

    std::vector<float> result(static_cast<size_t>(out_dim) * static_cast<size_t>(seq_len));
    ggml_backend_tensor_get(final_out, result.data(), 0, result.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return result;
}

std::unique_ptr<DiTVelocityGraphOwner> build_dit_velocity_graph_owner(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int64_t seq_len,
    const bool use_attention_mask,
    const bool use_global_condition) {
    const int64_t hidden = spec.dit.hidden_size;
    const int64_t input_dim = spec.dit.input_dim;
    const int64_t output_dim = spec.dit.output_dim;
    const int64_t time_dim = spec.dit.time_freq_embedding_length;
    if (seq_len <= 0) {
        throw Error("DiT velocity graph requires a positive seq_len");
    }

    LinearTensors time_mlp0 = require_linear_tensors(model, "dit.time.mlp.0");
    LinearTensors time_mlp2 = require_linear_tensors(model, "dit.time.mlp.2");
    LinearTensors input_layer = require_linear_tensors(model, "dit.inp");
    LinearTensors output_ada = require_linear_tensors(model, "dit.out.ada");
    LinearTensors output = require_linear_tensors(model, "dit.out");
    validate_ne("dit.time.mlp.0.weight", tensor_ne(time_mlp0.weight), {time_dim, hidden, 1, 1});
    validate_ne("dit.time.mlp.0.bias", tensor_ne(time_mlp0.bias), {hidden, 1, 1, 1});
    validate_ne("dit.time.mlp.2.weight", tensor_ne(time_mlp2.weight), {hidden, hidden, 1, 1});
    validate_ne("dit.time.mlp.2.bias", tensor_ne(time_mlp2.bias), {hidden, 1, 1, 1});
    validate_ne("dit.inp.weight", tensor_ne(input_layer.weight), {input_dim, hidden, 1, 1});
    validate_ne("dit.inp.bias", tensor_ne(input_layer.bias), {hidden, 1, 1, 1});
    validate_ne("dit.out.ada.weight", tensor_ne(output_ada.weight), {hidden, hidden * 2, 1, 1});
    validate_ne("dit.out.ada.bias", tensor_ne(output_ada.bias), {hidden * 2, 1, 1, 1});
    validate_ne("dit.out.weight", tensor_ne(output.weight), {hidden, output_dim, 1, 1});
    validate_ne("dit.out.bias", tensor_ne(output.bias), {output_dim, 1, 1, 1});

    std::vector<DiTBlockTensors> blocks;
    blocks.reserve(static_cast<size_t>(spec.dit.block_count));
    for (int block_index = 0; block_index < spec.dit.block_count; ++block_index) {
        blocks.push_back(require_dit_block_tensors(model, block_index));
        validate_dit_block_tensor_shapes(spec, blocks.back(), block_index);
    }

    std::unique_ptr<DiTVelocityGraphOwner> owner(new DiTVelocityGraphOwner());
    owner->seq_len = seq_len;
    owner->use_attention_mask = use_attention_mask;
    owner->use_global_condition = use_global_condition;
    const size_t mem_size = 1024ull * 1024ull * 1024ull;
    owner->mem.resize(mem_size);
    ggml_init_params params;
    params.mem_size = owner->mem.size();
    params.mem_buffer = owner->mem.data();
    params.no_alloc = true;
    owner->ctx = ggml_init(params);
    if (owner->ctx == nullptr) {
        throw Error("failed to create DiT velocity ggml context");
    }
    ggml_context * ctx = owner->ctx;

    ggml_tensor * sequence_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input_dim, seq_len);
    ggml_set_name(sequence_input, "dots.dit.velocity.sequence");
    ggml_set_input(sequence_input);
    ggml_tensor * time_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, time_dim, 1);
    ggml_set_name(time_input, "dots.dit.velocity.time_hidden");
    ggml_set_input(time_input);
    ggml_tensor * pos = nullptr;
    if (spec.dit.rotary_bias) {
        pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seq_len);
        ggml_set_name(pos, "dots.dit.velocity.positions");
        ggml_set_input(pos);
    }
    ggml_tensor * mask = nullptr;
    if (use_attention_mask) {
        mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, seq_len, seq_len, spec.dit.head_count, 1);
        ggml_set_name(mask, "dots.dit.velocity.attention_mask");
        ggml_set_input(mask);
    }
    ggml_tensor * global = nullptr;
    if (use_global_condition) {
        global = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, 1);
        ggml_set_name(global, "dots.dit.velocity.global_condition");
        ggml_set_input(global);
    }

    ggml_tensor * time_embed = linear(ctx, time_input, time_mlp0.weight, time_mlp0.bias);
    time_embed = ggml_silu(ctx, time_embed);
    time_embed = linear(ctx, time_embed, time_mlp2.weight, time_mlp2.bias);
    if (global != nullptr) {
        time_embed = ggml_add(ctx, time_embed, global);
    }
    ggml_tensor * cur = linear(ctx, sequence_input, input_layer.weight, input_layer.bias);
    for (int block_index = 0; block_index < spec.dit.block_count; ++block_index) {
        cur = dit_block_2d_tensor(ctx, spec, cur, time_embed, blocks[static_cast<size_t>(block_index)], pos, mask);
    }
    ggml_tensor * velocity = dit_final_layer_2d_tensor(ctx, spec, cur, time_embed, output_ada, output);
    velocity = ggml_dup(ctx, velocity);
    ggml_set_name(velocity, "dots.dit.velocity.out");
    ggml_set_output(velocity);
    validate_ne("dots.dit.velocity.out", tensor_ne(velocity), {output_dim, seq_len, 1, 1});

    owner->graph = ggml_new_graph_custom(ctx, 16384, false);
    ggml_build_forward_expand(owner->graph, velocity);
    owner->sequence = sequence_input;
    owner->time_hidden = time_input;
    owner->positions = pos;
    owner->attention_mask = mask;
    owner->global_condition = global;
    owner->velocity = velocity;
    owner->allocr = ggml_gallocr_new(backend_default_buffer_type_checked(model.backend, model.options, "persistent graph owner"));
    if (owner->allocr == nullptr) {
        throw Error("failed to create DiT velocity graph allocator");
    }
    if (!ggml_gallocr_reserve(owner->allocr, owner->graph) ||
        !ggml_gallocr_alloc_graph(owner->allocr, owner->graph)) {
        throw Error("failed to allocate DiT velocity graph tensors");
    }
    return owner;
}

std::vector<float> run_dit_velocity_owner(
    DiTVelocityGraphOwner & owner,
    DotsTtsLoadedModel & model,
    const DotsTtsSpec & spec,
    const std::vector<float> & sequence,
    const std::vector<float> & time_hidden,
    const std::vector<int32_t> & positions,
    const std::vector<float> & attention_mask,
    const std::vector<float> & global_condition) {
    const int64_t seq_len = owner.seq_len;
    const int64_t input_dim = spec.dit.input_dim;
    const int64_t output_dim = spec.dit.output_dim;
    const int64_t time_dim = spec.dit.time_freq_embedding_length;
    if (sequence.size() != static_cast<size_t>(input_dim * seq_len)) {
        throw Error("DiT velocity sequence size does not match input_dim * seq_len");
    }
    if (time_hidden.size() != static_cast<size_t>(time_dim)) {
        throw Error("DiT velocity time_hidden size does not match time_freq_embedding_length");
    }
    if (owner.positions != nullptr && positions.size() != static_cast<size_t>(seq_len)) {
        throw Error("DiT velocity positions size does not match seq_len");
    }
    if (owner.attention_mask != nullptr &&
        attention_mask.size() != static_cast<size_t>(seq_len * seq_len * spec.dit.head_count)) {
        throw Error("DiT velocity attention_mask size must match seq_len * seq_len * head_count in GGML additive order");
    }
    if (owner.attention_mask == nullptr && !attention_mask.empty()) {
        throw Error("DiT velocity owner was built without attention_mask input");
    }
    if (owner.global_condition != nullptr && global_condition.size() != static_cast<size_t>(spec.dit.hidden_size)) {
        throw Error("DiT velocity global_condition size must match dit hidden_size");
    }
    if (owner.global_condition == nullptr && !global_condition.empty()) {
        throw Error("DiT velocity owner was built without global_condition input");
    }
    ggml_backend_tensor_set(owner.sequence, sequence.data(), 0, sequence.size() * sizeof(float));
    ggml_backend_tensor_set(owner.time_hidden, time_hidden.data(), 0, time_hidden.size() * sizeof(float));
    if (owner.positions != nullptr) {
        ggml_backend_tensor_set(owner.positions, positions.data(), 0, positions.size() * sizeof(int32_t));
    }
    if (owner.attention_mask != nullptr) {
        ggml_backend_tensor_set(owner.attention_mask, attention_mask.data(), 0, attention_mask.size() * sizeof(float));
    }
    if (owner.global_condition != nullptr) {
        ggml_backend_tensor_set(owner.global_condition, global_condition.data(), 0, global_condition.size() * sizeof(float));
    }
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, owner.graph);
    if (status != GGML_STATUS_SUCCESS) {
        throw Error("DiT velocity graph compute failed");
    }

    std::vector<float> result(static_cast<size_t>(output_dim) * static_cast<size_t>(seq_len));
    ggml_backend_tensor_get(owner.velocity, result.data(), 0, result.size() * sizeof(float));
    return result;
}

std::vector<float> run_dit_velocity_graph(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & sequence,
    const std::vector<float> & time_hidden,
    const std::vector<int32_t> & positions,
    const int64_t seq_len,
    const std::vector<float> & attention_mask,
    const std::vector<float> & global_condition) {
    std::unique_ptr<DiTVelocityGraphOwner> owner = build_dit_velocity_graph_owner(
        spec,
        model,
        seq_len,
        !attention_mask.empty(),
        !global_condition.empty());
    return run_dit_velocity_owner(
        *owner,
        model,
        spec,
        sequence,
        time_hidden,
        positions,
        attention_mask,
        global_condition);
}

void copy_rows(
    std::vector<float> & target,
    const int64_t target_start_row,
    const std::vector<float> & source,
    const int64_t rows,
    const int64_t width) {
    const size_t values = static_cast<size_t>(rows) * static_cast<size_t>(width);
    if (source.size() != values) {
        throw Error("copy_rows source size does not match rows * width");
    }
    std::copy(source.begin(), source.end(), target.begin() + static_cast<ptrdiff_t>(target_start_row * width));
}

void fill_fm_mask_and_positions(
    FmAssemblyOutput & out,
    const DotsTtsSpec & spec) {
    const int64_t seq_len = out.seq_len;
    const int64_t total_len = out.total_len;
    const int64_t latent_start = total_len - spec.patch_size;
    const int64_t block_start = seq_len - 1;
    for (int64_t query = 0; query < block_start; ++query) {
        for (int64_t key = 0; key <= query; ++key) {
            out.attention_mask[static_cast<size_t>(query * total_len + key)] = 1;
        }
    }
    for (int64_t query = block_start; query < seq_len; ++query) {
        for (int64_t key = 0; key < seq_len; ++key) {
            out.attention_mask[static_cast<size_t>(query * total_len + key)] = 1;
        }
        for (int64_t key = latent_start; key < total_len; ++key) {
            out.attention_mask[static_cast<size_t>(query * total_len + key)] = 1;
        }
    }
    for (int64_t query = latent_start; query < total_len; ++query) {
        for (int64_t key = 0; key < seq_len; ++key) {
            out.attention_mask[static_cast<size_t>(query * total_len + key)] = 1;
        }
        for (int64_t key = latent_start; key < total_len; ++key) {
            out.attention_mask[static_cast<size_t>(query * total_len + key)] = 1;
        }
    }
    for (int64_t index = seq_len; index < latent_start; ++index) {
        out.attention_mask[static_cast<size_t>(index * total_len + index)] = 1;
    }
    for (int64_t i = 0; i < seq_len; ++i) {
        out.positions[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    }
    for (int64_t i = 0; i < spec.patch_size; ++i) {
        out.positions[static_cast<size_t>(latent_start + i)] = static_cast<int32_t>(seq_len + i);
    }
}

} // namespace

FmAssemblyOutput assemble_fm_from_projected_host(
    const DotsTtsSpec & spec,
    const FmAssemblyInput & input) {
    if (spec.patch_size <= 0 || spec.dit.hidden_size <= 0) {
        throw Error("FM assembly requires positive patch_size and DiT hidden_size");
    }
    if (input.max_audio_patch_count <= 0) {
        throw Error("max_audio_patch_count must be positive");
    }
    const int64_t hidden = spec.dit.hidden_size;
    if (input.hidden_projected.size() != static_cast<size_t>(hidden) ||
        input.null_hidden_projected.size() != static_cast<size_t>(hidden)) {
        throw Error("FM assembly hidden_projected/null_hidden_projected must each contain one DiT hidden row");
    }
    if (input.history_frames < 0) {
        throw Error("FM assembly history_frames must be non-negative");
    }
    if (input.history_projected.size() != static_cast<size_t>(input.history_frames) * static_cast<size_t>(hidden)) {
        throw Error("FM assembly history_projected size does not match history_frames * dit_hidden_size");
    }
    const std::vector<float> & cfg_history =
        input.cfg_history_projected.empty() ? input.history_projected : input.cfg_history_projected;
    if (cfg_history.size() != static_cast<size_t>(input.history_frames) * static_cast<size_t>(hidden)) {
        throw Error("FM assembly cfg_history_projected size does not match history_frames * dit_hidden_size");
    }

    const int64_t stride = static_cast<int64_t>(1 + spec.patch_size);
    const int64_t capacity = input.max_audio_patch_count * stride;
    const int64_t seq_len = 1 + input.history_frames;
    if (seq_len > capacity) {
        throw Error("FM sequence capacity exceeded");
    }
    const int64_t history_bucket = fm_history_bucket_capacity(spec, seq_len, input.optimized);
    const int64_t total_len = history_bucket + spec.patch_size;
    const int64_t latent_start = total_len - spec.patch_size;
    if (latent_start < seq_len) {
        throw Error("FM decode total_len must reserve latent patch slots after history");
    }

    FmAssemblyOutput out;
    out.seq_len = seq_len;
    out.total_len = total_len;
    out.history_bucket_capacity = history_bucket;
    out.input_sequence.assign(static_cast<size_t>(total_len) * static_cast<size_t>(hidden), 0.0f);
    out.cfg_sequence.assign(out.input_sequence.size(), 0.0f);
    out.attention_mask.assign(static_cast<size_t>(total_len) * static_cast<size_t>(total_len), 0);
    out.positions.assign(static_cast<size_t>(total_len), 0);

    append_rows(out.input_sequence, 0, input.hidden_projected, 1, hidden);
    append_rows(out.cfg_sequence, 0, input.null_hidden_projected, 1, hidden);
    if (input.history_frames > 0) {
        append_rows(out.input_sequence, 1, input.history_projected, input.history_frames, hidden);
        append_rows(out.cfg_sequence, 1, cfg_history, input.history_frames, hidden);
    }

    fill_fm_mask_and_positions(out, spec);
    return out;
}

FmAssemblyOutput assemble_fm_from_prefix_host(
    const DotsTtsSpec & spec,
    const FmPrefixAssemblyInput & input) {
    if (spec.patch_size <= 0 || spec.dit.hidden_size <= 0) {
        throw Error("FM prefix assembly requires positive patch_size and DiT hidden_size");
    }
    if (input.max_audio_patch_count <= 0) {
        throw Error("FM prefix assembly max_audio_patch_count must be positive");
    }
    if (input.prefix_frames <= 0) {
        throw Error("FM prefix assembly prefix_frames must be positive");
    }
    const int64_t hidden = spec.dit.hidden_size;
    if (input.prefix_sequence.size() != static_cast<size_t>(input.prefix_frames) * static_cast<size_t>(hidden)) {
        throw Error("FM prefix assembly prefix_sequence size does not match prefix_frames * dit_hidden_size");
    }
    const std::vector<float> & cfg_prefix =
        input.cfg_prefix_sequence.empty() ? input.prefix_sequence : input.cfg_prefix_sequence;
    if (cfg_prefix.size() != static_cast<size_t>(input.prefix_frames) * static_cast<size_t>(hidden)) {
        throw Error("FM prefix assembly cfg_prefix_sequence size does not match prefix_frames * dit_hidden_size");
    }

    const int64_t stride = static_cast<int64_t>(1 + spec.patch_size);
    const int64_t capacity = input.max_audio_patch_count * stride;
    const int64_t seq_len = input.prefix_frames;
    if (seq_len > capacity) {
        throw Error("FM prefix sequence capacity exceeded");
    }
    const int64_t history_bucket = fm_history_bucket_capacity(spec, seq_len, input.optimized);
    const int64_t total_len = history_bucket + spec.patch_size;
    const int64_t latent_start = total_len - spec.patch_size;
    if (latent_start < seq_len) {
        throw Error("FM prefix decode total_len must reserve latent patch slots after history");
    }

    FmAssemblyOutput out;
    out.seq_len = seq_len;
    out.total_len = total_len;
    out.history_bucket_capacity = history_bucket;
    out.input_sequence.assign(static_cast<size_t>(total_len) * static_cast<size_t>(hidden), 0.0f);
    out.cfg_sequence.assign(out.input_sequence.size(), 0.0f);
    out.attention_mask.assign(static_cast<size_t>(total_len) * static_cast<size_t>(total_len), 0);
    out.positions.assign(static_cast<size_t>(total_len), 0);

    copy_rows(out.input_sequence, 0, input.prefix_sequence, input.prefix_frames, hidden);
    copy_rows(out.cfg_sequence, 0, cfg_prefix, input.prefix_frames, hidden);
    fill_fm_mask_and_positions(out, spec);
    return out;
}

std::vector<float> run_dit_time_embedding_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & time_hidden,
    const int64_t batch_size) {
    LinearTensors mlp0 = require_linear_tensors(model, "dit.time.mlp.0");
    LinearTensors mlp2 = require_linear_tensors(model, "dit.time.mlp.2");
    validate_ne(
        "dit.time.mlp.0.weight",
        tensor_ne(mlp0.weight),
        {spec.dit.time_freq_embedding_length, spec.dit.hidden_size, 1, 1});
    validate_ne("dit.time.mlp.0.bias", tensor_ne(mlp0.bias), {spec.dit.hidden_size, 1, 1, 1});
    validate_ne("dit.time.mlp.2.weight", tensor_ne(mlp2.weight), {spec.dit.hidden_size, spec.dit.hidden_size, 1, 1});
    validate_ne("dit.time.mlp.2.bias", tensor_ne(mlp2.bias), {spec.dit.hidden_size, 1, 1, 1});

    return run_dit_linear_graph(
        model,
        time_hidden,
        spec.dit.time_freq_embedding_length,
        spec.dit.hidden_size,
        batch_size,
        "dots.dit.time_hidden",
        "dots.dit.time_embed",
        [&](ggml_context * ctx, ggml_tensor * input) {
            ggml_tensor * cur = linear(ctx, input, mlp0.weight, mlp0.bias);
            cur = ggml_silu(ctx, cur);
            return linear(ctx, cur, mlp2.weight, mlp2.bias);
        });
}

std::vector<float> run_dit_input_layer_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & sequence,
    const int64_t seq_len) {
    LinearTensors input_layer = require_linear_tensors(model, "dit.inp");
    validate_ne("dit.inp.weight", tensor_ne(input_layer.weight), {spec.dit.input_dim, spec.dit.hidden_size, 1, 1});
    validate_ne("dit.inp.bias", tensor_ne(input_layer.bias), {spec.dit.hidden_size, 1, 1, 1});

    return run_dit_linear_graph(
        model,
        sequence,
        spec.dit.input_dim,
        spec.dit.hidden_size,
        seq_len,
        "dots.dit.sequence",
        "dots.dit.input_embed",
        [&](ggml_context * ctx, ggml_tensor * input) {
            return linear(ctx, input, input_layer.weight, input_layer.bias);
        });
}

std::vector<float> run_dit_final_layer_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden_states,
    const std::vector<float> & time_embed,
    const int64_t seq_len) {
    LinearTensors ada = require_linear_tensors(model, "dit.out.ada");
    LinearTensors output = require_linear_tensors(model, "dit.out");
    validate_ne("dit.out.ada.weight", tensor_ne(ada.weight), {spec.dit.hidden_size, spec.dit.hidden_size * 2, 1, 1});
    validate_ne("dit.out.ada.bias", tensor_ne(ada.bias), {spec.dit.hidden_size * 2, 1, 1, 1});
    validate_ne("dit.out.weight", tensor_ne(output.weight), {spec.dit.hidden_size, spec.dit.output_dim, 1, 1});
    validate_ne("dit.out.bias", tensor_ne(output.bias), {spec.dit.output_dim, 1, 1, 1});
    return run_dit_final_graph(spec, model, hidden_states, time_embed, ada, output, seq_len);
}

std::vector<float> run_dit_block_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<float> & time_embed,
    const std::vector<int32_t> & positions,
    const int64_t seq_len,
    const std::vector<float> & attention_mask) {
    if (block_index < 0 || block_index >= spec.dit.block_count) {
        throw Error("DiT block debug block_index is out of range");
    }
    DiTBlockTensors weights = require_dit_block_tensors(model, block_index);
    validate_dit_block_tensor_shapes(spec, weights, block_index);
    return run_dit_block_graph(spec, model, weights, hidden_states, time_embed, positions, seq_len, attention_mask);
}

std::vector<float> run_dit_velocity_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & sequence,
    const std::vector<float> & time_hidden,
    const std::vector<int32_t> & positions,
    const int64_t seq_len,
    const std::vector<float> & attention_mask,
    const std::vector<float> & global_condition) {
    return run_dit_velocity_graph(spec, model, sequence, time_hidden, positions, seq_len, attention_mask, global_condition);
}

DiTSolverOutput run_dit_euler_solver_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & z0,
    const std::vector<float> & input_sequence,
    const std::vector<float> & cfg_sequence,
    const std::vector<float> & time_hiddens,
    const std::vector<int32_t> & positions,
    const int64_t seq_len,
    const int64_t step_count,
    const float guidance_scale,
    const std::vector<float> & attention_mask,
    const std::vector<float> & global_condition,
    std::shared_ptr<void> * velocity_cache) {
    const int64_t latent_dim = spec.latent_dim;
    const int64_t patch_size = spec.patch_size;
    const int64_t input_dim = spec.dit.input_dim;
    const int64_t time_dim = spec.dit.time_freq_embedding_length;
    if (patch_size <= 0 || latent_dim <= 0 || input_dim <= 0) {
        throw Error("DiT Euler solver requires positive patch_size, latent_dim, and input_dim");
    }
    if (seq_len < patch_size) {
        throw Error("DiT Euler solver seq_len must reserve at least one latent patch");
    }
    if (step_count <= 0) {
        throw Error("DiT Euler solver step_count must be positive");
    }
    if (z0.size() != static_cast<size_t>(patch_size * latent_dim)) {
        throw Error("DiT Euler solver z0 size must match patch_size * latent_dim");
    }
    if (input_sequence.size() != static_cast<size_t>(seq_len * input_dim) ||
        cfg_sequence.size() != static_cast<size_t>(seq_len * input_dim)) {
        throw Error("DiT Euler solver input/cfg sequence sizes must match seq_len * input_dim");
    }
    if (time_hiddens.size() != static_cast<size_t>(step_count * time_dim)) {
        throw Error("DiT Euler solver time_hiddens size must match step_count * time_freq_embedding_length");
    }
    if (spec.dit.rotary_bias && positions.size() != static_cast<size_t>(seq_len)) {
        throw Error("DiT Euler solver positions size must match seq_len");
    }

    DiTVelocityGraphOwner & owner = require_dit_velocity_owner(
        spec,
        model,
        seq_len,
        !attention_mask.empty(),
        !global_condition.empty(),
        velocity_cache);

    DiTSolverOutput out;
    std::vector<float> z = z0;
    const int64_t latent_start = seq_len - patch_size;
    const size_t patch_values = static_cast<size_t>(patch_size) * static_cast<size_t>(latent_dim);
    const float dt = 1.0f / static_cast<float>(step_count);
    out.velocities.reserve(static_cast<size_t>(step_count));
    out.conditioned_velocities.reserve(static_cast<size_t>(step_count));
    out.unconditioned_velocities.reserve(static_cast<size_t>(step_count));
    out.z_after.reserve(static_cast<size_t>(step_count));
    out.z_projected.reserve(static_cast<size_t>(step_count));

    for (int64_t step = 0; step < step_count; ++step) {
        std::vector<float> z_projected = run_core_coord_projection_debug(spec, model, z, patch_size);
        out.z_projected.push_back(z_projected);

        std::vector<float> conditioned = input_sequence;
        std::vector<float> unconditioned = cfg_sequence;
        copy_rows(conditioned, latent_start, z_projected, patch_size, input_dim);
        copy_rows(unconditioned, latent_start, z_projected, patch_size, input_dim);

        const auto time_begin = time_hiddens.begin() + static_cast<ptrdiff_t>(step * time_dim);
        const std::vector<float> time_hidden(time_begin, time_begin + time_dim);
        const std::vector<float> velocity_c_full = run_dit_velocity_owner(
            owner,
            model,
            spec,
            conditioned,
            time_hidden,
            positions,
            attention_mask,
            global_condition);
        const std::vector<float> null_global =
            global_condition.empty() ? std::vector<float>{} : std::vector<float>(global_condition.size(), 0.0f);
        const std::vector<float> velocity_u_full = run_dit_velocity_owner(
            owner,
            model,
            spec,
            unconditioned,
            time_hidden,
            positions,
            attention_mask,
            null_global);

        std::vector<float> velocity(patch_values);
        std::vector<float> velocity_c(patch_values);
        std::vector<float> velocity_u(patch_values);
        const size_t velocity_offset = static_cast<size_t>(latent_start) * static_cast<size_t>(latent_dim);
        for (size_t i = 0; i < patch_values; ++i) {
            const float vc = velocity_c_full[velocity_offset + i];
            const float vu = velocity_u_full[velocity_offset + i];
            velocity_c[i] = vc;
            velocity_u[i] = vu;
            velocity[i] = vc + guidance_scale * (vc - vu);
            z[i] += dt * velocity[i];
        }
        out.velocities.push_back(velocity);
        out.conditioned_velocities.push_back(std::move(velocity_c));
        out.unconditioned_velocities.push_back(std::move(velocity_u));
        out.z_after.push_back(z);
    }
    out.final_z = z;
    return out;
}

void touch_dit_component() {}

} // namespace dots_tts

#include "dots_tts_internal.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace dots_tts {
namespace {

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

ggml_tensor * broadcast_bias_3d(ggml_context * ctx, ggml_tensor * bias, ggml_tensor * target) {
    ggml_tensor * bias_3d = ggml_reshape_3d(ctx, bias, 1, bias->ne[0], 1);
    return ggml_repeat(ctx, bias_3d, target);
}

ggml_tensor * slice_2d_cols(
    ggml_context * ctx,
    ggml_tensor * tensor,
    const int64_t col_offset,
    const int64_t col_count) {
    const size_t offset = static_cast<size_t>(col_offset) * static_cast<size_t>(tensor->nb[1]);
    return ggml_view_2d(ctx, tensor, tensor->ne[0], col_count, tensor->nb[1], offset);
}

ggml_tensor * conv_1d_f32(
    ggml_context * ctx,
    ggml_tensor * kernel,
    ggml_tensor * inp,
    const int stride,
    const int padding,
    const int dilation) {
    ggml_tensor * im2col = ggml_im2col(
        ctx,
        kernel,
        inp,
        stride,
        0,
        padding,
        0,
        dilation,
        0,
        false,
        GGML_TYPE_F32);
    ggml_tensor * out = ggml_mul_mat(
        ctx,
        ggml_reshape_2d(
            ctx,
            im2col,
            im2col->ne[0],
            im2col->ne[2] * im2col->ne[1]),
        ggml_reshape_2d(
            ctx,
            kernel,
            kernel->ne[0] * kernel->ne[1],
            kernel->ne[2]));
    return ggml_reshape_3d(ctx, out, im2col->ne[1], kernel->ne[2], im2col->ne[2]);
}

struct PatchDownsampleTensors {
    ggml_tensor * ds_weight = nullptr;
    ggml_tensor * ds_bias = nullptr;
    ggml_tensor * in_weight = nullptr;
    ggml_tensor * in_bias = nullptr;
};

struct PatchOutputProjectionTensors {
    ggml_tensor * weight = nullptr;
    ggml_tensor * bias = nullptr;
};

struct PatchBlockTensors {
    ggml_tensor * attn_norm = nullptr;
    ggml_tensor * q_weight = nullptr;
    ggml_tensor * k_weight = nullptr;
    ggml_tensor * v_weight = nullptr;
    ggml_tensor * o_weight = nullptr;
    ggml_tensor * o_bias = nullptr;
    ggml_tensor * q_norm = nullptr;
    ggml_tensor * k_norm = nullptr;
    ggml_tensor * ffn_norm = nullptr;
    ggml_tensor * ffn_up_weight = nullptr;
    ggml_tensor * ffn_up_bias = nullptr;
    ggml_tensor * ffn_down_weight = nullptr;
    ggml_tensor * ffn_down_bias = nullptr;
};

PatchDownsampleTensors require_patch_downsample_tensors(DotsTtsLoadedModel & model) {
    return {
        model.require_tensor("patch.ds.weight"),
        model.require_tensor("patch.ds.bias"),
        model.require_tensor("patch.in.weight"),
        model.require_tensor("patch.in.bias"),
    };
}

std::string patch_block_prefix(const int block_index) {
    return "patch.blk." + std::to_string(block_index);
}

PatchBlockTensors require_patch_block_tensors(DotsTtsLoadedModel & model, const int block_index) {
    const std::string prefix = patch_block_prefix(block_index);
    auto optional_tensor = [&model](const std::string & name) -> ggml_tensor * {
        const auto it = model.tensors.find(name);
        if (it == model.tensors.end()) {
            return nullptr;
        }
        return it->second;
    };
    return {
        model.require_tensor(prefix + ".attn_norm.weight"),
        model.require_tensor(prefix + ".attn.q.weight"),
        model.require_tensor(prefix + ".attn.k.weight"),
        model.require_tensor(prefix + ".attn.v.weight"),
        model.require_tensor(prefix + ".attn.o.weight"),
        model.require_tensor(prefix + ".attn.o.bias"),
        optional_tensor(prefix + ".attn.q_norm.weight"),
        optional_tensor(prefix + ".attn.k_norm.weight"),
        model.require_tensor(prefix + ".ffn_norm.weight"),
        model.require_tensor(prefix + ".ffn.up.weight"),
        model.require_tensor(prefix + ".ffn.up.bias"),
        model.require_tensor(prefix + ".ffn.down.weight"),
        model.require_tensor(prefix + ".ffn.down.bias"),
    };
}

PatchOutputProjectionTensors require_patch_output_projection_tensors(DotsTtsLoadedModel & model) {
    return {
        model.require_tensor("patch.out.weight"),
        model.require_tensor("patch.out.bias"),
    };
}

void validate_patch_downsample_tensor_shapes(const DotsTtsSpec & spec, const PatchDownsampleTensors & tensors) {
    const int64_t latent = spec.patch_encoder.latent_dim;
    const int64_t hidden = spec.patch_encoder.hidden_size;
    validate_ne("patch.ds.weight", tensor_ne(tensors.ds_weight), {spec.patch_encoder.in_ds_rate, latent, latent, 1});
    validate_ne("patch.ds.bias", tensor_ne(tensors.ds_bias), {latent, 1, 1, 1});
    validate_ne("patch.in.weight", tensor_ne(tensors.in_weight), {latent, hidden, 1, 1});
    validate_ne("patch.in.bias", tensor_ne(tensors.in_bias), {hidden, 1, 1, 1});
}

void validate_patch_output_projection_tensor_shapes(const DotsTtsSpec & spec, const PatchOutputProjectionTensors & tensors) {
    const int64_t input = static_cast<int64_t>(spec.patch_encoder.hidden_size) * spec.patch_encoder.out_ds_rate;
    validate_ne("patch.out.weight", tensor_ne(tensors.weight), {input, spec.patch_encoder.output_dim, 1, 1});
    validate_ne("patch.out.bias", tensor_ne(tensors.bias), {spec.patch_encoder.output_dim, 1, 1, 1});
}

void validate_patch_block_tensor_shapes(const DotsTtsSpec & spec, const PatchBlockTensors & tensors, const int block_index) {
    const int64_t hidden = spec.patch_encoder.hidden_size;
    const int64_t attn_hidden = static_cast<int64_t>(spec.patch_encoder.head_dim) * spec.patch_encoder.head_count;
    const int64_t intermediate = spec.patch_encoder.feed_forward_length;
    const std::string prefix = patch_block_prefix(block_index);
    validate_ne(prefix + ".attn_norm.weight", tensor_ne(tensors.attn_norm), {hidden, 1, 1, 1});
    validate_ne(prefix + ".attn.q.weight", tensor_ne(tensors.q_weight), {hidden, attn_hidden, 1, 1});
    validate_ne(prefix + ".attn.k.weight", tensor_ne(tensors.k_weight), {hidden, attn_hidden, 1, 1});
    validate_ne(prefix + ".attn.v.weight", tensor_ne(tensors.v_weight), {hidden, attn_hidden, 1, 1});
    validate_ne(prefix + ".attn.o.weight", tensor_ne(tensors.o_weight), {attn_hidden, hidden, 1, 1});
    validate_ne(prefix + ".attn.o.bias", tensor_ne(tensors.o_bias), {hidden, 1, 1, 1});
    if (tensors.q_norm != nullptr) {
        validate_ne(prefix + ".attn.q_norm.weight", tensor_ne(tensors.q_norm), {spec.patch_encoder.head_dim, 1, 1, 1});
    }
    if (tensors.k_norm != nullptr) {
        validate_ne(prefix + ".attn.k_norm.weight", tensor_ne(tensors.k_norm), {spec.patch_encoder.head_dim, 1, 1, 1});
    }
    validate_ne(prefix + ".ffn_norm.weight", tensor_ne(tensors.ffn_norm), {hidden, 1, 1, 1});
    validate_ne(prefix + ".ffn.up.weight", tensor_ne(tensors.ffn_up_weight), {hidden, intermediate, 1, 1});
    validate_ne(prefix + ".ffn.up.bias", tensor_ne(tensors.ffn_up_bias), {intermediate, 1, 1, 1});
    validate_ne(prefix + ".ffn.down.weight", tensor_ne(tensors.ffn_down_weight), {intermediate, hidden, 1, 1});
    validate_ne(prefix + ".ffn.down.bias", tensor_ne(tensors.ffn_down_bias), {hidden, 1, 1, 1});
}

std::vector<float> run_patch_output_projection(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & encoded) {
    const int64_t hidden = spec.patch_encoder.hidden_size;
    const int64_t out_ds = spec.patch_encoder.out_ds_rate;
    const int64_t output = spec.patch_encoder.output_dim;
    if (encoded.size() != static_cast<size_t>(hidden) * static_cast<size_t>(out_ds)) {
        throw Error("patch encoder output projection expected encoded size hidden_size * out_ds_rate");
    }
    PatchOutputProjectionTensors weights = require_patch_output_projection_tensors(model);
    validate_patch_output_projection_tensor_shapes(spec, weights);

    const size_t mem_size = 64 * 1024 * 1024;
    GgmlArena mem = allocate_ggml_arena(mem_size);
    ggml_init_params params;
    params.mem_size = mem_size;
    params.mem_buffer = mem.get();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create patch encoder output projection ggml context");
    }

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, out_ds);
    ggml_set_name(input, "dots.patch.output.encoded");
    ggml_set_input(input);
    ggml_tensor * flattened = ggml_reshape_2d(ctx, ggml_cont_2d(ctx, input, hidden, out_ds), hidden * out_ds, 1);
    ggml_tensor * embedding = linear(ctx, flattened, weights.weight, weights.bias);
    embedding = ggml_dup(ctx, embedding);
    ggml_set_name(embedding, "dots.patch.output.embedding");
    ggml_set_output(embedding);
    validate_ne("dots.patch.output.embedding", tensor_ne(embedding), {output, 1, 1, 1});

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, embedding);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate patch encoder output projection graph tensors");
    }
    ggml_backend_tensor_set(input, encoded.data(), 0, encoded.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("patch encoder output projection graph compute failed");
    }

    std::vector<float> out(static_cast<size_t>(output));
    ggml_backend_tensor_get(embedding, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return out;
}

} // namespace

void touch_patch_encoder_component() {}

PatchEncoderDownsampleOutput run_patch_encoder_downsample_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & latent_patch,
    const std::vector<float> & conv_tail) {
    const int64_t latent = spec.patch_encoder.latent_dim;
    const int64_t patch = spec.patch_encoder.patch_size;
    const int64_t tail_len = static_cast<int64_t>(spec.patch_encoder.in_ds_rate) - 1;
    const int64_t hidden = spec.patch_encoder.hidden_size;
    const int64_t out_ds = spec.patch_encoder.out_ds_rate;
    if (tail_len <= 0) {
        throw Error("PatchEncoder causal conv tail length must be positive");
    }
    if (latent_patch.size() != static_cast<size_t>(latent * patch)) {
        throw Error("patch encoder downsample expected latent_patch size patch_size * latent_dim");
    }
    if (conv_tail.size() != static_cast<size_t>(tail_len * latent)) {
        throw Error("patch encoder downsample expected conv_tail size tail_len * latent_dim");
    }

    PatchDownsampleTensors weights = require_patch_downsample_tensors(model);
    validate_patch_downsample_tensor_shapes(spec, weights);
    if (weights.ds_weight->type != GGML_TYPE_F32) {
        throw Error("patch encoder downsample debug currently supports only F32 patch.ds.weight");
    }

    const size_t mem_size = 64 * 1024 * 1024;
    GgmlArena mem = allocate_ggml_arena(mem_size);
    ggml_init_params params;
    params.mem_size = mem_size;
    params.mem_buffer = mem.get();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create patch encoder downsample ggml context");
    }

    ggml_tensor * latent_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, patch);
    ggml_set_name(latent_input, "dots.patch.downsample.latent_patch");
    ggml_set_input(latent_input);
    ggml_tensor * tail_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, tail_len);
    ggml_set_name(tail_input, "dots.patch.downsample.conv_tail");
    ggml_set_input(tail_input);

    ggml_tensor * conv_input_channels_time = ggml_concat(ctx, tail_input, latent_input, 1);
    ggml_tensor * conv_time_channels = ggml_cont_2d(
        ctx,
        ggml_transpose(ctx, conv_input_channels_time),
        tail_len + patch,
        latent);
    ggml_tensor * conv_input = ggml_reshape_3d(ctx, conv_time_channels, tail_len + patch, latent, 1);

    ggml_tensor * conv_out = conv_1d_f32(
        ctx,
        weights.ds_weight,
        conv_input,
        spec.patch_encoder.in_ds_rate,
        0,
        1);
    conv_out = ggml_add(ctx, conv_out, broadcast_bias_3d(ctx, weights.ds_bias, conv_out));
    validate_ne("dots.patch.downsample.conv", tensor_ne(conv_out), {out_ds, latent, 1, 1});

    ggml_tensor * conv_tokens = ggml_cont_2d(
        ctx,
        ggml_permute(ctx, conv_out, 1, 0, 2, 3),
        latent,
        out_ds);
    ggml_tensor * step_inputs = linear(ctx, conv_tokens, weights.in_weight, weights.in_bias);
    step_inputs = ggml_dup(ctx, step_inputs);
    ggml_set_name(step_inputs, "dots.patch.downsample.step_inputs");
    ggml_set_output(step_inputs);
    validate_ne("dots.patch.downsample.step_inputs", tensor_ne(step_inputs), {hidden, out_ds, 1, 1});

    ggml_tensor * new_conv_tail = slice_2d_cols(ctx, latent_input, patch - tail_len, tail_len);
    new_conv_tail = ggml_dup(ctx, new_conv_tail);
    ggml_set_name(new_conv_tail, "dots.patch.downsample.new_conv_tail");
    ggml_set_output(new_conv_tail);
    validate_ne("dots.patch.downsample.new_conv_tail", tensor_ne(new_conv_tail), {latent, tail_len, 1, 1});

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, step_inputs);
    ggml_build_forward_expand(graph, new_conv_tail);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate patch encoder downsample graph tensors");
    }
    ggml_backend_tensor_set(latent_input, latent_patch.data(), 0, latent_patch.size() * sizeof(float));
    ggml_backend_tensor_set(tail_input, conv_tail.data(), 0, conv_tail.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("patch encoder downsample graph compute failed");
    }

    PatchEncoderDownsampleOutput out;
    out.step_inputs.resize(static_cast<size_t>(hidden * out_ds));
    out.new_conv_tail.resize(static_cast<size_t>(latent * tail_len));
    ggml_backend_tensor_get(step_inputs, out.step_inputs.data(), 0, out.step_inputs.size() * sizeof(float));
    ggml_backend_tensor_get(new_conv_tail, out.new_conv_tail.data(), 0, out.new_conv_tail.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return out;
}

PatchEncoderBlockOutput run_patch_encoder_fixed_cache_block_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    const std::vector<float> & past_key,
    const std::vector<float> & past_value,
    const int64_t active_n_past,
    const int64_t max_n_past) {
    if (block_index < 0 || block_index >= spec.patch_encoder.block_count) {
        throw Error("patch encoder fixed-cache block debug block_index is out of range");
    }
    if (active_n_past < 0 || max_n_past <= 0 || active_n_past > max_n_past) {
        throw Error("patch encoder fixed-cache block debug requires active_n_past in [0, max_n_past]");
    }
    const int64_t block_len = spec.patch_encoder.out_ds_rate;
    if (hidden_states.size() != static_cast<size_t>(spec.patch_encoder.hidden_size) * static_cast<size_t>(block_len)) {
        throw Error("patch encoder fixed-cache block debug expected hidden_states size hidden_size * out_ds_rate");
    }
    if (positions.size() != static_cast<size_t>(block_len)) {
        throw Error("patch encoder fixed-cache block debug expected positions size out_ds_rate");
    }
    const size_t active_cache_values =
        static_cast<size_t>(active_n_past) * static_cast<size_t>(spec.patch_encoder.head_count) * static_cast<size_t>(spec.patch_encoder.head_dim);
    if (past_key.size() != active_cache_values || past_value.size() != active_cache_values) {
        throw Error("patch encoder fixed-cache block debug expected active past K/V size active_n_past * head_count * head_dim");
    }
    PatchBlockTensors weights = require_patch_block_tensors(model, block_index);
    validate_patch_block_tensor_shapes(spec, weights, block_index);
    const int64_t hidden = spec.patch_encoder.hidden_size;
    const int64_t head_dim = spec.patch_encoder.head_dim;
    const int64_t head_count = spec.patch_encoder.head_count;
    const int64_t intermediate = spec.patch_encoder.feed_forward_length;

    std::vector<float> padded_key(static_cast<size_t>(max_n_past) * head_count * head_dim, 0.0f);
    std::vector<float> padded_value(padded_key.size(), 0.0f);
    std::copy(past_key.begin(), past_key.end(), padded_key.begin());
    std::copy(past_value.begin(), past_value.end(), padded_value.begin());

    const int64_t key_len = max_n_past + block_len;
    std::vector<float> attention_mask(static_cast<size_t>(head_count) * static_cast<size_t>(block_len) * static_cast<size_t>(key_len), 0.0f);
    for (int64_t head = 0; head < head_count; ++head) {
        for (int64_t query = 0; query < block_len; ++query) {
            for (int64_t key = active_n_past; key < max_n_past; ++key) {
                const size_t offset =
                    static_cast<size_t>(head) * static_cast<size_t>(block_len) * static_cast<size_t>(key_len) +
                    static_cast<size_t>(query) * static_cast<size_t>(key_len) +
                    static_cast<size_t>(key);
                attention_mask[offset] = -3.4028235e38f;
            }
            for (int64_t key = max_n_past + query + 1; key < key_len; ++key) {
                const size_t offset =
                    static_cast<size_t>(head) * static_cast<size_t>(block_len) * static_cast<size_t>(key_len) +
                    static_cast<size_t>(query) * static_cast<size_t>(key_len) +
                    static_cast<size_t>(key);
                attention_mask[offset] = -3.4028235e38f;
            }
        }
    }

    const size_t mem_size = 512 * 1024 * 1024;
    GgmlArena mem = allocate_ggml_arena(mem_size);
    ggml_init_params params;
    params.mem_size = mem_size;
    params.mem_buffer = mem.get();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create patch encoder fixed-cache block ggml context");
    }

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, block_len);
    ggml_set_name(input, "dots.patch.fixed_cached_block.hidden_states");
    ggml_set_input(input);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, block_len);
    ggml_set_name(pos, "dots.patch.fixed_cached_block.positions");
    ggml_set_input(pos);
    ggml_tensor * past_k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, head_count, max_n_past);
    ggml_set_name(past_k, "dots.patch.fixed_cached_block.past_key");
    ggml_set_input(past_k);
    ggml_tensor * past_v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, head_count, max_n_past);
    ggml_set_name(past_v, "dots.patch.fixed_cached_block.past_value");
    ggml_set_input(past_v);
    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, key_len, block_len, head_count, 1);
    ggml_set_name(mask, "dots.patch.fixed_cached_block.attention_mask");
    ggml_set_input(mask);

    ggml_tensor * normed = rms_norm_affine(ctx, input, weights.attn_norm, spec.patch_encoder.layer_norm_eps);
    ggml_tensor * q = linear(ctx, normed, weights.q_weight, nullptr);
    ggml_tensor * k = linear(ctx, normed, weights.k_weight, nullptr);
    ggml_tensor * v = linear(ctx, normed, weights.v_weight, nullptr);
    q = ggml_reshape_3d(ctx, q, head_dim, head_count, block_len);
    k = ggml_reshape_3d(ctx, k, head_dim, head_count, block_len);
    v = ggml_reshape_3d(ctx, v, head_dim, head_count, block_len);
    if (weights.q_norm != nullptr) {
        q = rms_norm_affine(ctx, q, weights.q_norm, spec.patch_encoder.layer_norm_eps);
    }
    if (weights.k_norm != nullptr) {
        k = rms_norm_affine(ctx, k, weights.k_norm, spec.patch_encoder.layer_norm_eps);
    }
    if (spec.patch_encoder.rotary_bias) {
        const int64_t n_ctx_orig = max_n_past + block_len;
        q = ggml_rope_ext(ctx, q, pos, nullptr, head_dim, 0, n_ctx_orig, spec.patch_encoder.rotary_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx, k, pos, nullptr, head_dim, 0, n_ctx_orig, spec.patch_encoder.rotary_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    }
    ggml_tensor * current_key = ggml_cont_3d(ctx, k, head_dim, head_count, block_len);
    ggml_tensor * current_value = ggml_cont_3d(ctx, v, head_dim, head_count, block_len);
    k = ggml_concat(ctx, past_k, current_key, 2);
    v = ggml_concat(ctx, past_v, current_value, 2);

    ggml_tensor * q4 = ggml_permute(ctx, as_4d(ctx, q), 0, 2, 1, 3);
    ggml_tensor * k4 = ggml_permute(ctx, as_4d(ctx, k), 0, 2, 1, 3);
    ggml_tensor * scores = ggml_mul_mat(ctx, k4, q4);
    ggml_tensor * probs = ggml_soft_max_ext(ctx, scores, mask, 1.0f / std::sqrt(static_cast<float>(head_dim)), 0.0f);
    ggml_tensor * v_for_mm = ggml_cont(ctx, ggml_permute(ctx, as_4d(ctx, v), 1, 2, 0, 3));
    ggml_tensor * attn = ggml_mul_mat(ctx, v_for_mm, probs);
    attn = ggml_permute(ctx, attn, 0, 2, 1, 3);
    attn = ggml_cont_2d(ctx, attn, head_dim * head_count, block_len);
    validate_ne("patch.fixed_cached_block.k_state", tensor_ne(k), {head_dim, head_count, key_len, 1});
    ggml_tensor * attn_out = linear(ctx, attn, weights.o_weight, weights.o_bias);
    ggml_tensor * cur = ggml_add(ctx, input, attn_out);
    ggml_tensor * ffn_norm = rms_norm_affine(ctx, cur, weights.ffn_norm, spec.patch_encoder.layer_norm_eps);
    ggml_tensor * up = linear(ctx, ffn_norm, weights.ffn_up_weight, weights.ffn_up_bias);
    ggml_tensor * ffn = linear(ctx, ggml_silu(ctx, up), weights.ffn_down_weight, weights.ffn_down_bias);
    ggml_tensor * block_out = ggml_add(ctx, cur, ffn);
    block_out = ggml_dup(ctx, block_out);
    ggml_set_name(block_out, "dots.patch.fixed_cached_block.out");
    ggml_set_output(block_out);
    current_key = ggml_dup(ctx, current_key);
    ggml_set_name(current_key, "dots.patch.fixed_cached_block.current_key");
    ggml_set_output(current_key);
    current_value = ggml_dup(ctx, current_value);
    ggml_set_name(current_value, "dots.patch.fixed_cached_block.current_value");
    ggml_set_output(current_value);
    validate_ne("patch.fixed_cached_block.out", tensor_ne(block_out), {hidden, block_len, 1, 1});
    validate_ne("patch.fixed_cached_block.current_key", tensor_ne(current_key), {head_dim, head_count, block_len, 1});
    validate_ne("patch.fixed_cached_block.current_value", tensor_ne(current_value), {head_dim, head_count, block_len, 1});

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 1024, false);
    ggml_build_forward_expand(graph, block_out);
    ggml_build_forward_expand(graph, current_key);
    ggml_build_forward_expand(graph, current_value);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate patch encoder fixed-cache block graph tensors");
    }
    ggml_backend_tensor_set(input, hidden_states.data(), 0, hidden_states.size() * sizeof(float));
    ggml_backend_tensor_set(pos, positions.data(), 0, positions.size() * sizeof(int32_t));
    ggml_backend_tensor_set(past_k, padded_key.data(), 0, padded_key.size() * sizeof(float));
    ggml_backend_tensor_set(past_v, padded_value.data(), 0, padded_value.size() * sizeof(float));
    ggml_backend_tensor_set(mask, attention_mask.data(), 0, attention_mask.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("patch encoder fixed-cache block graph compute failed");
    }

    PatchEncoderBlockOutput out;
    out.block_out.resize(static_cast<size_t>(hidden) * static_cast<size_t>(block_len));
    out.current_key.resize(static_cast<size_t>(head_dim) * static_cast<size_t>(head_count) * static_cast<size_t>(block_len));
    out.current_value.resize(out.current_key.size());
    ggml_backend_tensor_get(block_out, out.block_out.data(), 0, out.block_out.size() * sizeof(float));
    ggml_backend_tensor_get(current_key, out.current_key.data(), 0, out.current_key.size() * sizeof(float));
    ggml_backend_tensor_get(current_value, out.current_value.data(), 0, out.current_value.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return out;
}

PatchEncoderFixedCacheOutput run_patch_encoder_fixed_cache_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & latent_patch,
    const std::vector<float> & conv_tail,
    const std::vector<int32_t> & positions,
    const std::vector<std::vector<float>> & past_keys,
    const std::vector<std::vector<float>> & past_values,
    const int64_t active_n_past,
    const int64_t max_n_past) {
    return run_patch_encoder_fixed_cache_debug_raw(
        spec,
        model,
        latent_patch.data(),
        latent_patch.size(),
        conv_tail,
        positions,
        past_keys,
        past_values,
        active_n_past,
        max_n_past);
}

PatchEncoderFixedCacheOutput run_patch_encoder_fixed_cache_debug_raw(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const float * latent_patch,
    const size_t latent_patch_values,
    const std::vector<float> & conv_tail,
    const std::vector<int32_t> & positions,
    const std::vector<std::vector<float>> & past_keys,
    const std::vector<std::vector<float>> & past_values,
    const int64_t active_n_past,
    const int64_t max_n_past) {
    const int64_t latent = spec.patch_encoder.latent_dim;
    const int64_t patch = spec.patch_encoder.patch_size;
    const int64_t tail_len = static_cast<int64_t>(spec.patch_encoder.in_ds_rate) - 1;
    const int64_t hidden = spec.patch_encoder.hidden_size;
    const int64_t block_len = spec.patch_encoder.out_ds_rate;
    const int64_t head_dim = spec.patch_encoder.head_dim;
    const int64_t head_count = spec.patch_encoder.head_count;
    const int64_t output = spec.patch_encoder.output_dim;
    if (tail_len <= 0) {
        throw Error("patch encoder fixed-cache debug requires positive causal conv tail length");
    }
    if (latent_patch_values != static_cast<size_t>(latent * patch)) {
        throw Error("patch encoder fixed-cache debug expected latent_patch size patch_size * latent_dim");
    }
    if (latent_patch == nullptr && latent_patch_values != 0) {
        throw Error("patch encoder fixed-cache debug requires non-null latent_patch data");
    }
    if (conv_tail.size() != static_cast<size_t>(tail_len * latent)) {
        throw Error("patch encoder fixed-cache debug expected conv_tail size tail_len * latent_dim");
    }
    if (positions.size() != static_cast<size_t>(block_len)) {
        throw Error("patch encoder fixed-cache debug expected positions size out_ds_rate");
    }
    if (active_n_past < 0 || max_n_past <= 0 || active_n_past > max_n_past) {
        throw Error("patch encoder fixed-cache debug requires active_n_past in [0, max_n_past]");
    }
    if (past_keys.size() != static_cast<size_t>(spec.patch_encoder.block_count) ||
        past_values.size() != static_cast<size_t>(spec.patch_encoder.block_count)) {
        throw Error("patch encoder fixed-cache debug past K/V layer count does not match metadata");
    }
    const size_t active_cache_values =
        static_cast<size_t>(active_n_past) * static_cast<size_t>(head_count) * static_cast<size_t>(head_dim);
    for (int block_index = 0; block_index < spec.patch_encoder.block_count; ++block_index) {
        if (past_keys[static_cast<size_t>(block_index)].size() != active_cache_values ||
            past_values[static_cast<size_t>(block_index)].size() != active_cache_values) {
            throw Error("patch encoder fixed-cache debug expected each past K/V size active_n_past * head_count * head_dim");
        }
    }

    PatchDownsampleTensors downsample_weights = require_patch_downsample_tensors(model);
    validate_patch_downsample_tensor_shapes(spec, downsample_weights);
    PatchOutputProjectionTensors output_weights = require_patch_output_projection_tensors(model);
    validate_patch_output_projection_tensor_shapes(spec, output_weights);
    std::vector<PatchBlockTensors> block_weights;
    block_weights.reserve(static_cast<size_t>(spec.patch_encoder.block_count));
    for (int block_index = 0; block_index < spec.patch_encoder.block_count; ++block_index) {
        block_weights.push_back(require_patch_block_tensors(model, block_index));
        validate_patch_block_tensor_shapes(spec, block_weights.back(), block_index);
    }

    const int64_t key_len = max_n_past + block_len;
    std::vector<float> attention_mask(static_cast<size_t>(head_count) * static_cast<size_t>(block_len) * static_cast<size_t>(key_len), 0.0f);
    for (int64_t head = 0; head < head_count; ++head) {
        for (int64_t query = 0; query < block_len; ++query) {
            for (int64_t key = active_n_past; key < max_n_past; ++key) {
                attention_mask[
                    static_cast<size_t>(head) * static_cast<size_t>(block_len) * static_cast<size_t>(key_len) +
                    static_cast<size_t>(query) * static_cast<size_t>(key_len) +
                    static_cast<size_t>(key)] = -3.4028235e38f;
            }
            for (int64_t key = max_n_past + query + 1; key < key_len; ++key) {
                attention_mask[
                    static_cast<size_t>(head) * static_cast<size_t>(block_len) * static_cast<size_t>(key_len) +
                    static_cast<size_t>(query) * static_cast<size_t>(key_len) +
                    static_cast<size_t>(key)] = -3.4028235e38f;
            }
        }
    }

    const size_t padded_cache_values =
        static_cast<size_t>(max_n_past) * static_cast<size_t>(head_count) * static_cast<size_t>(head_dim);
    std::vector<std::vector<float>> padded_keys(static_cast<size_t>(spec.patch_encoder.block_count));
    std::vector<std::vector<float>> padded_values(static_cast<size_t>(spec.patch_encoder.block_count));
    for (int block_index = 0; block_index < spec.patch_encoder.block_count; ++block_index) {
        padded_keys[static_cast<size_t>(block_index)].assign(padded_cache_values, 0.0f);
        padded_values[static_cast<size_t>(block_index)].assign(padded_cache_values, 0.0f);
        std::copy(
            past_keys[static_cast<size_t>(block_index)].begin(),
            past_keys[static_cast<size_t>(block_index)].end(),
            padded_keys[static_cast<size_t>(block_index)].begin());
        std::copy(
            past_values[static_cast<size_t>(block_index)].begin(),
            past_values[static_cast<size_t>(block_index)].end(),
            padded_values[static_cast<size_t>(block_index)].begin());
    }

    const size_t mem_size = 2048ULL * 1024ULL * 1024ULL;
    GgmlArena mem = allocate_ggml_arena(mem_size);
    ggml_init_params params;
    params.mem_size = mem_size;
    params.mem_buffer = mem.get();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create patch encoder fused fixed-cache ggml context");
    }

    ggml_tensor * latent_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, patch);
    ggml_set_name(latent_input, "dots.patch.fixed_cache.latent_patch");
    ggml_set_input(latent_input);
    ggml_tensor * tail_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, tail_len);
    ggml_set_name(tail_input, "dots.patch.fixed_cache.conv_tail");
    ggml_set_input(tail_input);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, block_len);
    ggml_set_name(pos, "dots.patch.fixed_cache.positions");
    ggml_set_input(pos);
    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, key_len, block_len, head_count, 1);
    ggml_set_name(mask, "dots.patch.fixed_cache.attention_mask");
    ggml_set_input(mask);

    ggml_tensor * conv_input_channels_time = ggml_concat(ctx, tail_input, latent_input, 1);
    ggml_tensor * conv_time_channels = ggml_cont_2d(
        ctx,
        ggml_transpose(ctx, conv_input_channels_time),
        tail_len + patch,
        latent);
    ggml_tensor * conv_input = ggml_reshape_3d(ctx, conv_time_channels, tail_len + patch, latent, 1);
    ggml_tensor * conv_out = conv_1d_f32(
        ctx,
        downsample_weights.ds_weight,
        conv_input,
        spec.patch_encoder.in_ds_rate,
        0,
        1);
    conv_out = ggml_add(ctx, conv_out, broadcast_bias_3d(ctx, downsample_weights.ds_bias, conv_out));
    ggml_tensor * conv_tokens = ggml_cont_2d(
        ctx,
        ggml_permute(ctx, conv_out, 1, 0, 2, 3),
        latent,
        block_len);
    ggml_tensor * hidden_states = linear(ctx, conv_tokens, downsample_weights.in_weight, downsample_weights.in_bias);
    ggml_tensor * new_conv_tail = slice_2d_cols(ctx, latent_input, patch - tail_len, tail_len);
    new_conv_tail = ggml_dup(ctx, new_conv_tail);
    ggml_set_name(new_conv_tail, "dots.patch.fixed_cache.new_conv_tail");
    ggml_set_output(new_conv_tail);

    std::vector<ggml_tensor *> past_key_tensors(static_cast<size_t>(spec.patch_encoder.block_count));
    std::vector<ggml_tensor *> past_value_tensors(static_cast<size_t>(spec.patch_encoder.block_count));
    std::vector<ggml_tensor *> current_keys(static_cast<size_t>(spec.patch_encoder.block_count));
    std::vector<ggml_tensor *> current_values(static_cast<size_t>(spec.patch_encoder.block_count));

    for (int block_index = 0; block_index < spec.patch_encoder.block_count; ++block_index) {
        const PatchBlockTensors & weights = block_weights[static_cast<size_t>(block_index)];
        past_key_tensors[static_cast<size_t>(block_index)] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, head_count, max_n_past);
        ggml_set_name(past_key_tensors[static_cast<size_t>(block_index)], ("dots.patch.fixed_cache.layer" + std::to_string(block_index) + ".past_key").c_str());
        ggml_set_input(past_key_tensors[static_cast<size_t>(block_index)]);
        past_value_tensors[static_cast<size_t>(block_index)] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, head_count, max_n_past);
        ggml_set_name(past_value_tensors[static_cast<size_t>(block_index)], ("dots.patch.fixed_cache.layer" + std::to_string(block_index) + ".past_value").c_str());
        ggml_set_input(past_value_tensors[static_cast<size_t>(block_index)]);

        ggml_tensor * normed = rms_norm_affine(ctx, hidden_states, weights.attn_norm, spec.patch_encoder.layer_norm_eps);
        ggml_tensor * q = linear(ctx, normed, weights.q_weight, nullptr);
        ggml_tensor * k = linear(ctx, normed, weights.k_weight, nullptr);
        ggml_tensor * v = linear(ctx, normed, weights.v_weight, nullptr);
        q = ggml_reshape_3d(ctx, q, head_dim, head_count, block_len);
        k = ggml_reshape_3d(ctx, k, head_dim, head_count, block_len);
        v = ggml_reshape_3d(ctx, v, head_dim, head_count, block_len);
        if (weights.q_norm != nullptr) {
            q = rms_norm_affine(ctx, q, weights.q_norm, spec.patch_encoder.layer_norm_eps);
        }
        if (weights.k_norm != nullptr) {
            k = rms_norm_affine(ctx, k, weights.k_norm, spec.patch_encoder.layer_norm_eps);
        }
        if (spec.patch_encoder.rotary_bias) {
            const int64_t n_ctx_orig = max_n_past + block_len;
            q = ggml_rope_ext(ctx, q, pos, nullptr, head_dim, 0, n_ctx_orig, spec.patch_encoder.rotary_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(ctx, k, pos, nullptr, head_dim, 0, n_ctx_orig, spec.patch_encoder.rotary_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        }
        current_keys[static_cast<size_t>(block_index)] = ggml_cont_3d(ctx, k, head_dim, head_count, block_len);
        current_values[static_cast<size_t>(block_index)] = ggml_cont_3d(ctx, v, head_dim, head_count, block_len);
        k = ggml_concat(ctx, past_key_tensors[static_cast<size_t>(block_index)], current_keys[static_cast<size_t>(block_index)], 2);
        v = ggml_concat(ctx, past_value_tensors[static_cast<size_t>(block_index)], current_values[static_cast<size_t>(block_index)], 2);

        ggml_tensor * q4 = ggml_permute(ctx, as_4d(ctx, q), 0, 2, 1, 3);
        ggml_tensor * k4 = ggml_permute(ctx, as_4d(ctx, k), 0, 2, 1, 3);
        ggml_tensor * scores = ggml_mul_mat(ctx, k4, q4);
        ggml_tensor * probs = ggml_soft_max_ext(ctx, scores, mask, 1.0f / std::sqrt(static_cast<float>(head_dim)), 0.0f);
        ggml_tensor * v_for_mm = ggml_cont(ctx, ggml_permute(ctx, as_4d(ctx, v), 1, 2, 0, 3));
        ggml_tensor * attn = ggml_mul_mat(ctx, v_for_mm, probs);
        attn = ggml_permute(ctx, attn, 0, 2, 1, 3);
        attn = ggml_cont_2d(ctx, attn, head_dim * head_count, block_len);
        ggml_tensor * attn_out = linear(ctx, attn, weights.o_weight, weights.o_bias);
        ggml_tensor * cur = ggml_add(ctx, hidden_states, attn_out);
        ggml_tensor * ffn_norm = rms_norm_affine(ctx, cur, weights.ffn_norm, spec.patch_encoder.layer_norm_eps);
        ggml_tensor * up = linear(ctx, ffn_norm, weights.ffn_up_weight, weights.ffn_up_bias);
        ggml_tensor * ffn = linear(ctx, ggml_silu(ctx, up), weights.ffn_down_weight, weights.ffn_down_bias);
        hidden_states = ggml_add(ctx, cur, ffn);
    }

    ggml_tensor * flattened = ggml_reshape_2d(ctx, ggml_cont_2d(ctx, hidden_states, hidden, block_len), hidden * block_len, 1);
    ggml_tensor * embedding = linear(ctx, flattened, output_weights.weight, output_weights.bias);
    embedding = ggml_dup(ctx, embedding);
    ggml_set_name(embedding, "dots.patch.fixed_cache.embedding");
    ggml_set_output(embedding);

    validate_ne("dots.patch.fixed_cache.embedding", tensor_ne(embedding), {output, 1, 1, 1});
    validate_ne("dots.patch.fixed_cache.new_conv_tail", tensor_ne(new_conv_tail), {latent, tail_len, 1, 1});

    PatchEncoderFixedCacheOutput out;
    out.current_keys.resize(static_cast<size_t>(spec.patch_encoder.block_count));
    out.current_values.resize(static_cast<size_t>(spec.patch_encoder.block_count));
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 65536, false);
    ggml_build_forward_expand(graph, embedding);
    ggml_build_forward_expand(graph, new_conv_tail);
    for (int block_index = 0; block_index < spec.patch_encoder.block_count; ++block_index) {
        ggml_tensor * key = ggml_dup(ctx, current_keys[static_cast<size_t>(block_index)]);
        ggml_set_name(key, ("dots.patch.fixed_cache.layer" + std::to_string(block_index) + ".current_key").c_str());
        ggml_set_output(key);
        current_keys[static_cast<size_t>(block_index)] = key;
        ggml_build_forward_expand(graph, key);
        ggml_tensor * value = ggml_dup(ctx, current_values[static_cast<size_t>(block_index)]);
        ggml_set_name(value, ("dots.patch.fixed_cache.layer" + std::to_string(block_index) + ".current_value").c_str());
        ggml_set_output(value);
        current_values[static_cast<size_t>(block_index)] = value;
        ggml_build_forward_expand(graph, value);
    }
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate patch encoder fused fixed-cache graph tensors");
    }
    ggml_backend_tensor_set(latent_input, latent_patch, 0, latent_patch_values * sizeof(float));
    ggml_backend_tensor_set(tail_input, conv_tail.data(), 0, conv_tail.size() * sizeof(float));
    ggml_backend_tensor_set(pos, positions.data(), 0, positions.size() * sizeof(int32_t));
    ggml_backend_tensor_set(mask, attention_mask.data(), 0, attention_mask.size() * sizeof(float));
    for (int block_index = 0; block_index < spec.patch_encoder.block_count; ++block_index) {
        ggml_backend_tensor_set(
            past_key_tensors[static_cast<size_t>(block_index)],
            padded_keys[static_cast<size_t>(block_index)].data(),
            0,
            padded_cache_values * sizeof(float));
        ggml_backend_tensor_set(
            past_value_tensors[static_cast<size_t>(block_index)],
            padded_values[static_cast<size_t>(block_index)].data(),
            0,
            padded_cache_values * sizeof(float));
    }
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("patch encoder fused fixed-cache graph compute failed");
    }

    out.embedding.resize(static_cast<size_t>(output));
    out.new_conv_tail.resize(static_cast<size_t>(latent) * static_cast<size_t>(tail_len));
    ggml_backend_tensor_get(embedding, out.embedding.data(), 0, out.embedding.size() * sizeof(float));
    ggml_backend_tensor_get(new_conv_tail, out.new_conv_tail.data(), 0, out.new_conv_tail.size() * sizeof(float));
    const size_t current_cache_values =
        static_cast<size_t>(head_dim) * static_cast<size_t>(head_count) * static_cast<size_t>(block_len);
    for (int block_index = 0; block_index < spec.patch_encoder.block_count; ++block_index) {
        out.current_keys[static_cast<size_t>(block_index)].resize(current_cache_values);
        out.current_values[static_cast<size_t>(block_index)].resize(current_cache_values);
        ggml_backend_tensor_get(
            current_keys[static_cast<size_t>(block_index)],
            out.current_keys[static_cast<size_t>(block_index)].data(),
            0,
            current_cache_values * sizeof(float));
        ggml_backend_tensor_get(
            current_values[static_cast<size_t>(block_index)],
            out.current_values[static_cast<size_t>(block_index)].data(),
            0,
            current_cache_values * sizeof(float));
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return out;
}

} // namespace dots_tts

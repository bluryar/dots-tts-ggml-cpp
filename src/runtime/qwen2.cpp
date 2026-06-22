#include "dots_tts_internal.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstring>
#include <cmath>
#include <string>
#include <vector>

namespace dots_tts {
namespace {

struct Qwen2PrefillGraphOwner {
    std::vector<uint8_t> mem;
    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_gallocr_t allocr = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_tensor * hidden = nullptr;
    ggml_tensor * pos = nullptr;
    ggml_tensor * final_hidden = nullptr;
    ggml_tensor * logits = nullptr;
    std::vector<ggml_tensor *> current_keys;
    std::vector<ggml_tensor *> current_values;
    int64_t seq_len = 0;

    Qwen2PrefillGraphOwner() = default;
    Qwen2PrefillGraphOwner(const Qwen2PrefillGraphOwner &) = delete;
    Qwen2PrefillGraphOwner & operator=(const Qwen2PrefillGraphOwner &) = delete;
    ~Qwen2PrefillGraphOwner() {
        if (allocr != nullptr) {
            ggml_gallocr_free(allocr);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

struct Qwen2PrefillOwnerCache {
    ggml_backend_t backend = nullptr;
    std::unique_ptr<Qwen2PrefillGraphOwner> owner;
};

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

ggml_tensor * repeat_kv_heads_3d(ggml_context * ctx, ggml_tensor * tensor, const int repeats) {
    if (repeats == 1) {
        return tensor;
    }
    ggml_tensor * viewed = ggml_reshape_4d(ctx, tensor, tensor->ne[0], 1, tensor->ne[1], tensor->ne[2]);
    ggml_tensor * repeated = ggml_repeat_4d(ctx, viewed, viewed->ne[0], repeats, viewed->ne[2], viewed->ne[3]);
    if (!ggml_is_contiguous(repeated)) {
        repeated = ggml_cont_4d(ctx, repeated, repeated->ne[0], repeated->ne[1], repeated->ne[2], repeated->ne[3]);
    }
    return ggml_reshape_3d(ctx, repeated, repeated->ne[0], repeated->ne[1] * repeated->ne[2], repeated->ne[3]);
}

struct Qwen2BlockTensors {
    ggml_tensor * attn_norm;
    ggml_tensor * q_weight;
    ggml_tensor * q_bias;
    ggml_tensor * k_weight;
    ggml_tensor * k_bias;
    ggml_tensor * v_weight;
    ggml_tensor * v_bias;
    ggml_tensor * o_weight;
    ggml_tensor * ffn_norm;
    ggml_tensor * ffn_gate;
    ggml_tensor * ffn_up;
    ggml_tensor * ffn_down;
};

std::string qwen2_block_prefix(const int block_index) {
    return "llm.blk." + std::to_string(block_index);
}

Qwen2BlockTensors require_qwen2_block_tensors(DotsTtsLoadedModel & model, const int block_index) {
    const std::string prefix = qwen2_block_prefix(block_index);
    return {
        model.require_tensor(prefix + ".attn_norm.weight"),
        model.require_tensor(prefix + ".attn.q.weight"),
        model.require_tensor(prefix + ".attn.q.bias"),
        model.require_tensor(prefix + ".attn.k.weight"),
        model.require_tensor(prefix + ".attn.k.bias"),
        model.require_tensor(prefix + ".attn.v.weight"),
        model.require_tensor(prefix + ".attn.v.bias"),
        model.require_tensor(prefix + ".attn.o.weight"),
        model.require_tensor(prefix + ".ffn_norm.weight"),
        model.require_tensor(prefix + ".ffn_gate.weight"),
        model.require_tensor(prefix + ".ffn_up.weight"),
        model.require_tensor(prefix + ".ffn_down.weight"),
    };
}

void validate_qwen2_block_tensor_shapes(const DotsTtsSpec & spec, const Qwen2BlockTensors & tensors, const int block_index) {
    const int64_t hidden = spec.llm.hidden_size;
    const int64_t kv_hidden = static_cast<int64_t>(spec.llm.head_dim) * spec.llm.head_count_kv;
    const int64_t intermediate = spec.llm.intermediate_size;
    const std::string prefix = qwen2_block_prefix(block_index);
    validate_ne(prefix + ".attn_norm.weight", tensor_ne(tensors.attn_norm), {hidden, 1, 1, 1});
    validate_ne(prefix + ".attn.q.weight", tensor_ne(tensors.q_weight), {hidden, hidden, 1, 1});
    validate_ne(prefix + ".attn.q.bias", tensor_ne(tensors.q_bias), {hidden, 1, 1, 1});
    validate_ne(prefix + ".attn.k.weight", tensor_ne(tensors.k_weight), {hidden, kv_hidden, 1, 1});
    validate_ne(prefix + ".attn.k.bias", tensor_ne(tensors.k_bias), {kv_hidden, 1, 1, 1});
    validate_ne(prefix + ".attn.v.weight", tensor_ne(tensors.v_weight), {hidden, kv_hidden, 1, 1});
    validate_ne(prefix + ".attn.v.bias", tensor_ne(tensors.v_bias), {kv_hidden, 1, 1, 1});
    validate_ne(prefix + ".attn.o.weight", tensor_ne(tensors.o_weight), {hidden, hidden, 1, 1});
    validate_ne(prefix + ".ffn_norm.weight", tensor_ne(tensors.ffn_norm), {hidden, 1, 1, 1});
    validate_ne(prefix + ".ffn_gate.weight", tensor_ne(tensors.ffn_gate), {hidden, intermediate, 1, 1});
    validate_ne(prefix + ".ffn_up.weight", tensor_ne(tensors.ffn_up), {hidden, intermediate, 1, 1});
    validate_ne(prefix + ".ffn_down.weight", tensor_ne(tensors.ffn_down), {intermediate, hidden, 1, 1});
}

} // namespace

std::vector<float> run_qwen2_token_embedding_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<int32_t> & token_ids) {
    if (token_ids.empty()) {
        throw Error("qwen2 token embedding debug requires at least one token id");
    }
    const int64_t seq_len = static_cast<int64_t>(token_ids.size());
    ggml_tensor * tok_emb = model.require_tensor("llm.tok_emb.weight");
    validate_ne(
        "llm.tok_emb.weight",
        tensor_ne(tok_emb),
        {spec.llm.hidden_size, spec.llm.vocab_size, 1, 1});

    const size_t mem_size = 16 * 1024 * 1024;
    GgmlArena mem = allocate_ggml_arena(mem_size);
    ggml_init_params params;
    params.mem_size = mem_size;
    params.mem_buffer = mem.get();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create qwen2 token embedding ggml context");
    }

    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seq_len);
    ggml_set_name(ids, "dots.llm.token_ids");
    ggml_set_input(ids);
    ggml_tensor * hidden = ggml_get_rows(ctx, tok_emb, ids);
    hidden = ggml_dup(ctx, hidden);
    ggml_set_name(hidden, "dots.llm.tok_emb");
    ggml_set_output(hidden);
    validate_ne(
        "dots.llm.tok_emb",
        tensor_ne(hidden),
        {spec.llm.hidden_size, seq_len, 1, 1});

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, hidden);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate qwen2 token embedding graph tensors");
    }
    ggml_backend_tensor_set(ids, token_ids.data(), 0, token_ids.size() * sizeof(int32_t));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("qwen2 token embedding graph compute failed");
    }

    std::vector<float> out(static_cast<size_t>(spec.llm.hidden_size) * token_ids.size());
    ggml_backend_tensor_get(hidden, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return out;
}

std::vector<float> run_qwen2_logits_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<int32_t> & token_ids) {
    if (token_ids.empty()) {
        throw Error("qwen2 logits debug requires at least one token id");
    }
    const int64_t seq_len = static_cast<int64_t>(token_ids.size());
    ggml_tensor * tok_emb = model.require_tensor("llm.tok_emb.weight");
    ggml_tensor * output_norm = model.require_tensor("llm.output_norm.weight");
    validate_ne(
        "llm.tok_emb.weight",
        tensor_ne(tok_emb),
        {spec.llm.hidden_size, spec.llm.vocab_size, 1, 1});
    validate_ne(
        "llm.output_norm.weight",
        tensor_ne(output_norm),
        {spec.llm.hidden_size, 1, 1, 1});

    const size_t mem_size = 256 * 1024 * 1024;
    GgmlArena mem = allocate_ggml_arena(mem_size);
    ggml_init_params params;
    params.mem_size = mem_size;
    params.mem_buffer = mem.get();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create qwen2 logits ggml context");
    }

    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seq_len);
    ggml_set_name(ids, "dots.llm.token_ids");
    ggml_set_input(ids);

    ggml_tensor * hidden = ggml_get_rows(ctx, tok_emb, ids);
    hidden = ggml_dup(ctx, hidden);
    ggml_set_name(hidden, "dots.llm.tok_emb");
    validate_ne(
        "dots.llm.tok_emb",
        tensor_ne(hidden),
        {spec.llm.hidden_size, seq_len, 1, 1});

    ggml_tensor * final_hidden = ggml_rms_norm(ctx, hidden, spec.llm.rms_norm_eps);
    final_hidden = ggml_mul(ctx, final_hidden, ggml_repeat(ctx, output_norm, final_hidden));
    final_hidden = ggml_dup(ctx, final_hidden);
    ggml_set_name(final_hidden, "dots.llm.logits.final_hidden");
    ggml_set_output(final_hidden);
    validate_ne(
        "dots.llm.logits.final_hidden",
        tensor_ne(final_hidden),
        {spec.llm.hidden_size, seq_len, 1, 1});

    ggml_tensor * logits = ggml_mul_mat(ctx, tok_emb, final_hidden);
    logits = ggml_dup(ctx, logits);
    ggml_set_name(logits, "dots.llm.logits");
    ggml_set_output(logits);
    validate_ne(
        "dots.llm.logits",
        tensor_ne(logits),
        {spec.llm.vocab_size, seq_len, 1, 1});

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, final_hidden);
    ggml_build_forward_expand(graph, logits);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate qwen2 logits graph tensors");
    }
    ggml_backend_tensor_set(ids, token_ids.data(), 0, token_ids.size() * sizeof(int32_t));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("qwen2 logits graph compute failed");
    }

    std::vector<float> out(static_cast<size_t>(spec.llm.vocab_size) * token_ids.size());
    ggml_backend_tensor_get(logits, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return out;
}

std::vector<float> run_qwen2_logits_from_hidden_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden_states,
    const int64_t seq_len) {
    if (seq_len <= 0) {
        throw Error("qwen2 logits-from-hidden debug requires a positive seq_len");
    }
    const size_t expected_values = static_cast<size_t>(spec.llm.hidden_size) * static_cast<size_t>(seq_len);
    if (hidden_states.size() != expected_values) {
        throw Error("qwen2 logits-from-hidden debug expected hidden_states size hidden_size * seq_len");
    }
    ggml_tensor * tok_emb = model.require_tensor("llm.tok_emb.weight");
    ggml_tensor * output_norm = model.require_tensor("llm.output_norm.weight");
    validate_ne(
        "llm.tok_emb.weight",
        tensor_ne(tok_emb),
        {spec.llm.hidden_size, spec.llm.vocab_size, 1, 1});
    validate_ne(
        "llm.output_norm.weight",
        tensor_ne(output_norm),
        {spec.llm.hidden_size, 1, 1, 1});

    const size_t mem_size = 256 * 1024 * 1024;
    GgmlArena mem = allocate_ggml_arena(mem_size);
    ggml_init_params params;
    params.mem_size = mem_size;
    params.mem_buffer = mem.get();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create qwen2 logits-from-hidden ggml context");
    }

    ggml_tensor * hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, spec.llm.hidden_size, seq_len);
    ggml_set_name(hidden, "dots.llm.logits.hidden_states");
    ggml_set_input(hidden);

    ggml_tensor * final_hidden = ggml_rms_norm(ctx, hidden, spec.llm.rms_norm_eps);
    final_hidden = ggml_mul(ctx, final_hidden, ggml_repeat(ctx, output_norm, final_hidden));
    final_hidden = ggml_dup(ctx, final_hidden);
    ggml_set_name(final_hidden, "dots.llm.logits.final_hidden");
    ggml_set_output(final_hidden);
    validate_ne(
        "dots.llm.logits.final_hidden",
        tensor_ne(final_hidden),
        {spec.llm.hidden_size, seq_len, 1, 1});

    ggml_tensor * logits = ggml_mul_mat(ctx, tok_emb, final_hidden);
    logits = ggml_dup(ctx, logits);
    ggml_set_name(logits, "dots.llm.logits");
    ggml_set_output(logits);
    validate_ne(
        "dots.llm.logits",
        tensor_ne(logits),
        {spec.llm.vocab_size, seq_len, 1, 1});

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, final_hidden);
    ggml_build_forward_expand(graph, logits);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate qwen2 logits-from-hidden graph tensors");
    }
    ggml_backend_tensor_set(hidden, hidden_states.data(), 0, hidden_states.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("qwen2 logits-from-hidden graph compute failed");
    }

    std::vector<float> out(static_cast<size_t>(spec.llm.vocab_size) * static_cast<size_t>(seq_len));
    ggml_backend_tensor_get(logits, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return out;
}

std::vector<float> run_qwen2_lm_head_from_final_hidden_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & final_hidden,
    const int64_t seq_len) {
    if (seq_len <= 0) {
        throw Error("qwen2 lm-head debug requires a positive seq_len");
    }
    const size_t expected_values = static_cast<size_t>(spec.llm.hidden_size) * static_cast<size_t>(seq_len);
    if (final_hidden.size() != expected_values) {
        throw Error("qwen2 lm-head debug expected final_hidden size hidden_size * seq_len");
    }
    ggml_tensor * tok_emb = model.require_tensor("llm.tok_emb.weight");
    validate_ne(
        "llm.tok_emb.weight",
        tensor_ne(tok_emb),
        {spec.llm.hidden_size, spec.llm.vocab_size, 1, 1});

    const size_t mem_size = 128 * 1024 * 1024;
    GgmlArena mem = allocate_ggml_arena(mem_size);
    ggml_init_params params;
    params.mem_size = mem_size;
    params.mem_buffer = mem.get();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create qwen2 lm-head ggml context");
    }

    ggml_tensor * hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, spec.llm.hidden_size, seq_len);
    ggml_set_name(hidden, "dots.llm.logits.final_hidden");
    ggml_set_input(hidden);

    ggml_tensor * logits = ggml_mul_mat(ctx, tok_emb, hidden);
    logits = ggml_dup(ctx, logits);
    ggml_set_name(logits, "dots.llm.logits");
    ggml_set_output(logits);
    validate_ne(
        "dots.llm.logits",
        tensor_ne(logits),
        {spec.llm.vocab_size, seq_len, 1, 1});

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, logits);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate qwen2 lm-head graph tensors");
    }
    ggml_backend_tensor_set(hidden, final_hidden.data(), 0, final_hidden.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("qwen2 lm-head graph compute failed");
    }

    std::vector<float> out(static_cast<size_t>(spec.llm.vocab_size) * static_cast<size_t>(seq_len));
    ggml_backend_tensor_get(logits, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return out;
}

void validate_qwen2_block0_weights_debug(const DotsTtsSpec & spec, DotsTtsLoadedModel & model) {
    if (spec.llm.block_count <= 0) {
        throw Error("qwen2 block0 weight validation requires at least one LLM block");
    }
    if (spec.llm.head_dim <= 0 || spec.llm.head_count_kv <= 0) {
        throw Error("qwen2 block0 weight validation requires head_dim and head_count_kv metadata");
    }
    validate_qwen2_block_tensor_shapes(spec, require_qwen2_block_tensors(model, 0), 0);
}

Qwen2BlockOutput run_qwen2_prefill_block_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    const int64_t seq_len) {
    if (block_index < 0 || block_index >= spec.llm.block_count) {
        throw Error("qwen2 prefill block debug block_index is out of range");
    }
    if (seq_len <= 0) {
        throw Error("qwen2 prefill block debug requires a positive seq_len");
    }
    if (hidden_states.size() != static_cast<size_t>(spec.llm.hidden_size) * static_cast<size_t>(seq_len)) {
        throw Error("qwen2 prefill block debug expected hidden_states size hidden_size * seq_len");
    }
    if (positions.size() != static_cast<size_t>(seq_len)) {
        throw Error("qwen2 prefill block debug expected positions size seq_len");
    }
    if (spec.llm.head_count % spec.llm.head_count_kv != 0) {
        throw Error("qwen2 prefill block debug requires head_count divisible by head_count_kv");
    }

    Qwen2BlockTensors weights = require_qwen2_block_tensors(model, block_index);
    validate_qwen2_block_tensor_shapes(spec, weights, block_index);
    const int64_t hidden = spec.llm.hidden_size;
    const int64_t head_dim = spec.llm.head_dim;
    const int64_t head_count = spec.llm.head_count;
    const int64_t head_count_kv = spec.llm.head_count_kv;
    const int repeat_count = spec.llm.head_count / spec.llm.head_count_kv;

    const size_t mem_size = 512 * 1024 * 1024;
    GgmlArena mem = allocate_ggml_arena(mem_size);
    ggml_init_params params;
    params.mem_size = mem_size;
    params.mem_buffer = mem.get();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create qwen2 prefill block ggml context");
    }

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, seq_len);
    ggml_set_name(input, "dots.llm.prefill_block.hidden_states");
    ggml_set_input(input);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seq_len);
    ggml_set_name(pos, "dots.llm.prefill_block.positions");
    ggml_set_input(pos);

    ggml_tensor * normed = rms_norm_affine(ctx, input, weights.attn_norm, spec.llm.rms_norm_eps);
    ggml_tensor * q = linear(ctx, normed, weights.q_weight, weights.q_bias);
    ggml_tensor * k = linear(ctx, normed, weights.k_weight, weights.k_bias);
    ggml_tensor * v = linear(ctx, normed, weights.v_weight, weights.v_bias);
    q = ggml_reshape_3d(ctx, q, head_dim, head_count, seq_len);
    k = ggml_reshape_3d(ctx, k, head_dim, head_count_kv, seq_len);
    v = ggml_reshape_3d(ctx, v, head_dim, head_count_kv, seq_len);
    q = ggml_rope_ext(ctx, q, pos, nullptr, head_dim, 2, spec.llm.context_length, spec.llm.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = ggml_rope_ext(ctx, k, pos, nullptr, head_dim, 2, spec.llm.context_length, spec.llm.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor * current_key = ggml_cont_3d(ctx, k, head_dim, head_count_kv, seq_len);
    ggml_set_name(current_key, "dots.llm.prefill_block.current_key");
    ggml_tensor * current_value = ggml_cont_3d(ctx, v, head_dim, head_count_kv, seq_len);
    ggml_set_name(current_value, "dots.llm.prefill_block.current_value");

    k = repeat_kv_heads_3d(ctx, current_key, repeat_count);
    v = repeat_kv_heads_3d(ctx, current_value, repeat_count);
    const int64_t key_len = k->ne[2];
    ggml_tensor * q4 = ggml_permute(ctx, as_4d(ctx, q), 0, 2, 1, 3);
    ggml_tensor * k4 = ggml_permute(ctx, as_4d(ctx, k), 0, 2, 1, 3);
    ggml_tensor * kq = ggml_mul_mat(ctx, k4, q4);
    kq = ggml_scale(ctx, kq, 1.0f / std::sqrt(static_cast<float>(head_dim)));
    kq = ggml_diag_mask_inf(ctx, kq, 0);
    ggml_tensor * probs = ggml_soft_max(ctx, kq);
    ggml_tensor * v_for_mm = ggml_cont(ctx, ggml_permute(ctx, as_4d(ctx, v), 1, 2, 0, 3));
    ggml_tensor * attn = ggml_mul_mat(ctx, v_for_mm, probs);
    attn = ggml_permute(ctx, attn, 0, 2, 1, 3);
    attn = ggml_cont_2d(ctx, attn, head_dim * head_count, seq_len);
    validate_ne("llm.attn.kv_state", tensor_ne(k), {head_dim, head_count, key_len, 1});
    ggml_tensor * attn_out = linear(ctx, attn, weights.o_weight, nullptr);
    ggml_tensor * cur = ggml_add(ctx, input, attn_out);

    ggml_tensor * ffn_norm = rms_norm_affine(ctx, cur, weights.ffn_norm, spec.llm.rms_norm_eps);
    ggml_tensor * gate = linear(ctx, ffn_norm, weights.ffn_gate, nullptr);
    ggml_tensor * up = linear(ctx, ffn_norm, weights.ffn_up, nullptr);
    ggml_tensor * ffn = ggml_mul(ctx, ggml_silu(ctx, gate), up);
    ggml_tensor * mlp = linear(ctx, ffn, weights.ffn_down, nullptr);
    ggml_tensor * block_out = ggml_add(ctx, cur, mlp);
    block_out = ggml_dup(ctx, block_out);
    ggml_set_name(block_out, "dots.llm.prefill_block.out");
    ggml_set_output(block_out);
    current_key = ggml_dup(ctx, current_key);
    ggml_set_name(current_key, "dots.llm.prefill_block.current_key.out");
    ggml_set_output(current_key);
    current_value = ggml_dup(ctx, current_value);
    ggml_set_name(current_value, "dots.llm.prefill_block.current_value.out");
    ggml_set_output(current_value);
    validate_ne("llm.prefill_block.out", tensor_ne(block_out), {hidden, seq_len, 1, 1});
    validate_ne("llm.prefill_block.current_key", tensor_ne(current_key), {head_dim, head_count_kv, seq_len, 1});
    validate_ne("llm.prefill_block.current_value", tensor_ne(current_value), {head_dim, head_count_kv, seq_len, 1});

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 1024, false);
    ggml_build_forward_expand(graph, block_out);
    ggml_build_forward_expand(graph, current_key);
    ggml_build_forward_expand(graph, current_value);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate qwen2 prefill block graph tensors");
    }
    ggml_backend_tensor_set(input, hidden_states.data(), 0, hidden_states.size() * sizeof(float));
    ggml_backend_tensor_set(pos, positions.data(), 0, positions.size() * sizeof(int32_t));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("qwen2 prefill block graph compute failed");
    }

    Qwen2BlockOutput out;
    out.block_out.resize(static_cast<size_t>(hidden) * static_cast<size_t>(seq_len));
    out.current_key.resize(static_cast<size_t>(head_dim) * static_cast<size_t>(head_count_kv) * static_cast<size_t>(seq_len));
    out.current_value.resize(out.current_key.size());
    ggml_backend_tensor_get(block_out, out.block_out.data(), 0, out.block_out.size() * sizeof(float));
    ggml_backend_tensor_get(current_key, out.current_key.data(), 0, out.current_key.size() * sizeof(float));
    ggml_backend_tensor_get(current_value, out.current_value.data(), 0, out.current_value.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return out;
}

Qwen2BlockOutput run_qwen2_prefill_block0_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    const int64_t seq_len) {
    return run_qwen2_prefill_block_debug(spec, model, 0, hidden_states, positions, seq_len);
}

Qwen2BlockOutput run_qwen2_fixed_cache_block_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int block_index,
    const std::vector<float> & hidden_states,
    const std::vector<int32_t> & positions,
    const std::vector<float> & past_key,
    const std::vector<float> & past_value,
    const int64_t active_n_past,
    const int64_t max_n_past) {
    if (block_index < 0 || block_index >= spec.llm.block_count) {
        throw Error("qwen2 fixed-cache block debug block_index is out of range");
    }
    if (active_n_past <= 0 || max_n_past <= 0 || active_n_past > max_n_past) {
        throw Error("qwen2 fixed-cache block debug requires active_n_past in [1, max_n_past]");
    }
    if (hidden_states.size() != static_cast<size_t>(spec.llm.hidden_size)) {
        throw Error("qwen2 fixed-cache block debug expected hidden_states size hidden_size");
    }
    if (positions.size() != 1) {
        throw Error("qwen2 fixed-cache block debug expected one position");
    }
    const size_t active_cache_values =
        static_cast<size_t>(active_n_past) * static_cast<size_t>(spec.llm.head_count_kv) * static_cast<size_t>(spec.llm.head_dim);
    if (past_key.size() != active_cache_values || past_value.size() != active_cache_values) {
        throw Error("qwen2 fixed-cache block debug expected active past K/V size active_n_past * head_count_kv * head_dim");
    }
    if (spec.llm.head_count % spec.llm.head_count_kv != 0) {
        throw Error("qwen2 fixed-cache block debug requires head_count divisible by head_count_kv");
    }

    Qwen2BlockTensors weights = require_qwen2_block_tensors(model, block_index);
    validate_qwen2_block_tensor_shapes(spec, weights, block_index);
    const int64_t hidden = spec.llm.hidden_size;
    const int64_t head_dim = spec.llm.head_dim;
    const int64_t head_count = spec.llm.head_count;
    const int64_t head_count_kv = spec.llm.head_count_kv;
    const int repeat_count = spec.llm.head_count / spec.llm.head_count_kv;

    std::vector<float> padded_key(static_cast<size_t>(max_n_past) * head_count_kv * head_dim, 0.0f);
    std::vector<float> padded_value(padded_key.size(), 0.0f);
    std::copy(past_key.begin(), past_key.end(), padded_key.begin());
    std::copy(past_value.begin(), past_value.end(), padded_value.begin());
    std::vector<float> attention_mask(static_cast<size_t>(head_count) * static_cast<size_t>(max_n_past + 1), 0.0f);
    if (active_n_past < max_n_past) {
        for (int64_t head = 0; head < head_count; ++head) {
            for (int64_t pos = active_n_past; pos < max_n_past; ++pos) {
                attention_mask[static_cast<size_t>(head) * static_cast<size_t>(max_n_past + 1) + static_cast<size_t>(pos)] = -3.4028235e38f;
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
        throw Error("failed to create qwen2 fixed-cache block ggml context");
    }

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, 1);
    ggml_set_name(input, "dots.llm.fixed_cached_block.hidden_states");
    ggml_set_input(input);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_set_name(pos, "dots.llm.fixed_cached_block.positions");
    ggml_set_input(pos);
    ggml_tensor * past_k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, head_count_kv, max_n_past);
    ggml_set_name(past_k, "dots.llm.fixed_cached_block.past_key");
    ggml_set_input(past_k);
    ggml_tensor * past_v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, head_count_kv, max_n_past);
    ggml_set_name(past_v, "dots.llm.fixed_cached_block.past_value");
    ggml_set_input(past_v);
    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, max_n_past + 1, 1, head_count, 1);
    ggml_set_name(mask, "dots.llm.fixed_cached_block.attention_mask");
    ggml_set_input(mask);

    ggml_tensor * normed = rms_norm_affine(ctx, input, weights.attn_norm, spec.llm.rms_norm_eps);
    ggml_tensor * q = linear(ctx, normed, weights.q_weight, weights.q_bias);
    ggml_tensor * k = linear(ctx, normed, weights.k_weight, weights.k_bias);
    ggml_tensor * v = linear(ctx, normed, weights.v_weight, weights.v_bias);
    q = ggml_reshape_3d(ctx, q, head_dim, head_count, 1);
    k = ggml_reshape_3d(ctx, k, head_dim, head_count_kv, 1);
    v = ggml_reshape_3d(ctx, v, head_dim, head_count_kv, 1);
    q = ggml_rope_ext(ctx, q, pos, nullptr, head_dim, 2, spec.llm.context_length, spec.llm.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = ggml_rope_ext(ctx, k, pos, nullptr, head_dim, 2, spec.llm.context_length, spec.llm.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor * current_key = ggml_cont_3d(ctx, k, head_dim, head_count_kv, 1);
    ggml_tensor * current_value = ggml_cont_3d(ctx, v, head_dim, head_count_kv, 1);
    k = ggml_concat(ctx, past_k, current_key, 2);
    v = ggml_concat(ctx, past_v, current_value, 2);
    k = repeat_kv_heads_3d(ctx, k, repeat_count);
    v = repeat_kv_heads_3d(ctx, v, repeat_count);
    const int64_t key_len = k->ne[2];
    ggml_tensor * q4 = ggml_permute(ctx, as_4d(ctx, q), 0, 2, 1, 3);
    ggml_tensor * k4 = ggml_permute(ctx, as_4d(ctx, k), 0, 2, 1, 3);
    ggml_tensor * kq = ggml_mul_mat(ctx, k4, q4);
    ggml_tensor * probs = ggml_soft_max_ext(ctx, kq, mask, 1.0f / std::sqrt(static_cast<float>(head_dim)), 0.0f);
    ggml_tensor * v_for_mm = ggml_cont(ctx, ggml_permute(ctx, as_4d(ctx, v), 1, 2, 0, 3));
    ggml_tensor * attn = ggml_mul_mat(ctx, v_for_mm, probs);
    attn = ggml_permute(ctx, attn, 0, 2, 1, 3);
    attn = ggml_cont_2d(ctx, attn, head_dim * head_count, 1);
    validate_ne("llm.fixed_cached_block.kv_state", tensor_ne(k), {head_dim, head_count, key_len, 1});
    ggml_tensor * attn_out = linear(ctx, attn, weights.o_weight, nullptr);
    ggml_tensor * cur = ggml_add(ctx, input, attn_out);
    ggml_tensor * ffn_norm = rms_norm_affine(ctx, cur, weights.ffn_norm, spec.llm.rms_norm_eps);
    ggml_tensor * gate = linear(ctx, ffn_norm, weights.ffn_gate, nullptr);
    ggml_tensor * up = linear(ctx, ffn_norm, weights.ffn_up, nullptr);
    ggml_tensor * ffn = ggml_mul(ctx, ggml_silu(ctx, gate), up);
    ggml_tensor * mlp = linear(ctx, ffn, weights.ffn_down, nullptr);
    ggml_tensor * block_out = ggml_add(ctx, cur, mlp);
    block_out = ggml_dup(ctx, block_out);
    ggml_set_name(block_out, "dots.llm.fixed_cached_block.out");
    ggml_set_output(block_out);
    current_key = ggml_dup(ctx, current_key);
    ggml_set_name(current_key, "dots.llm.fixed_cached_block.current_key");
    ggml_set_output(current_key);
    current_value = ggml_dup(ctx, current_value);
    ggml_set_name(current_value, "dots.llm.fixed_cached_block.current_value");
    ggml_set_output(current_value);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 1024, false);
    ggml_build_forward_expand(graph, block_out);
    ggml_build_forward_expand(graph, current_key);
    ggml_build_forward_expand(graph, current_value);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate qwen2 fixed-cache block graph tensors");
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
        throw Error("qwen2 fixed-cache block graph compute failed");
    }

    Qwen2BlockOutput out;
    out.block_out.resize(static_cast<size_t>(hidden));
    out.current_key.resize(static_cast<size_t>(head_dim) * static_cast<size_t>(head_count_kv));
    out.current_value.resize(out.current_key.size());
    ggml_backend_tensor_get(block_out, out.block_out.data(), 0, out.block_out.size() * sizeof(float));
    ggml_backend_tensor_get(current_key, out.current_key.data(), 0, out.current_key.size() * sizeof(float));
    ggml_backend_tensor_get(current_value, out.current_value.data(), 0, out.current_value.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return out;
}

Qwen2FixedCacheOutput run_qwen2_fixed_cache_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & inputs_embeds,
    const std::vector<int32_t> & positions,
    const std::vector<std::vector<float>> & past_keys,
    const std::vector<std::vector<float>> & past_values,
    const int64_t active_n_past,
    const int64_t max_n_past,
    const bool compute_logits) {
    if (inputs_embeds.size() != static_cast<size_t>(spec.llm.hidden_size)) {
        throw Error("qwen2 fixed-cache debug expected inputs_embeds size hidden_size");
    }
    if (positions.size() != 1) {
        throw Error("qwen2 fixed-cache debug expected one position");
    }
    if (active_n_past <= 0 || max_n_past <= 0 || active_n_past > max_n_past) {
        throw Error("qwen2 fixed-cache debug requires active_n_past in [1, max_n_past]");
    }
    if (past_keys.size() != static_cast<size_t>(spec.llm.block_count) ||
        past_values.size() != static_cast<size_t>(spec.llm.block_count)) {
        throw Error("qwen2 fixed-cache debug past K/V layer count does not match metadata");
    }
    const size_t active_cache_values =
        static_cast<size_t>(active_n_past) * static_cast<size_t>(spec.llm.head_count_kv) * static_cast<size_t>(spec.llm.head_dim);

    Qwen2FixedCacheOutput out;
    out.current_keys.resize(static_cast<size_t>(spec.llm.block_count));
    out.current_values.resize(static_cast<size_t>(spec.llm.block_count));
    if (spec.llm.head_count % spec.llm.head_count_kv != 0) {
        throw Error("qwen2 fused fixed-cache requires head_count divisible by head_count_kv");
    }
    for (int block_index = 0; block_index < spec.llm.block_count; ++block_index) {
        if (past_keys[static_cast<size_t>(block_index)].size() != active_cache_values ||
            past_values[static_cast<size_t>(block_index)].size() != active_cache_values) {
            throw Error("qwen2 fixed-cache debug expected each past K/V size active_n_past * head_count_kv * head_dim");
        }
    }

    ggml_tensor * output_norm = model.require_tensor("llm.output_norm.weight");
    validate_ne(
        "llm.output_norm.weight",
        tensor_ne(output_norm),
        {spec.llm.hidden_size, 1, 1, 1});
    ggml_tensor * tok_emb = nullptr;
    if (compute_logits) {
        tok_emb = model.require_tensor("llm.tok_emb.weight");
        validate_ne(
            "llm.tok_emb.weight",
            tensor_ne(tok_emb),
            {spec.llm.hidden_size, spec.llm.vocab_size, 1, 1});
    }
    const int64_t hidden_size = spec.llm.hidden_size;
    const int64_t head_dim = spec.llm.head_dim;
    const int64_t head_count = spec.llm.head_count;
    const int64_t head_count_kv = spec.llm.head_count_kv;
    const int repeat_count = spec.llm.head_count / spec.llm.head_count_kv;

    std::vector<float> attention_mask(static_cast<size_t>(head_count) * static_cast<size_t>(max_n_past + 1), 0.0f);
    if (active_n_past < max_n_past) {
        for (int64_t head = 0; head < head_count; ++head) {
            for (int64_t pos_index = active_n_past; pos_index < max_n_past; ++pos_index) {
                attention_mask[static_cast<size_t>(head) * static_cast<size_t>(max_n_past + 1) + static_cast<size_t>(pos_index)] = -3.4028235e38f;
            }
        }
    }

    const size_t padded_cache_values =
        static_cast<size_t>(max_n_past) * static_cast<size_t>(head_count_kv) * static_cast<size_t>(head_dim);
    std::vector<std::vector<float>> padded_keys(static_cast<size_t>(spec.llm.block_count));
    std::vector<std::vector<float>> padded_values(static_cast<size_t>(spec.llm.block_count));
    for (int block_index = 0; block_index < spec.llm.block_count; ++block_index) {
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
        throw Error("failed to create qwen2 fused fixed-cache ggml context");
    }
    ggml_tensor * hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, 1);
    ggml_set_name(hidden, "dots.llm.fixed_cache.hidden_states");
    ggml_set_input(hidden);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_set_name(pos, "dots.llm.fixed_cache.positions");
    ggml_set_input(pos);
    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, max_n_past + 1, 1, head_count, 1);
    ggml_set_name(mask, "dots.llm.fixed_cache.attention_mask");
    ggml_set_input(mask);
    std::vector<ggml_tensor *> past_key_tensors(static_cast<size_t>(spec.llm.block_count));
    std::vector<ggml_tensor *> past_value_tensors(static_cast<size_t>(spec.llm.block_count));
    std::vector<ggml_tensor *> current_keys(static_cast<size_t>(spec.llm.block_count));
    std::vector<ggml_tensor *> current_values(static_cast<size_t>(spec.llm.block_count));

    for (int block_index = 0; block_index < spec.llm.block_count; ++block_index) {
        Qwen2BlockTensors weights = require_qwen2_block_tensors(model, block_index);
        validate_qwen2_block_tensor_shapes(spec, weights, block_index);
        past_key_tensors[static_cast<size_t>(block_index)] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, head_count_kv, max_n_past);
        ggml_set_name(past_key_tensors[static_cast<size_t>(block_index)], ("dots.llm.fixed_cache.layer" + std::to_string(block_index) + ".past_key").c_str());
        ggml_set_input(past_key_tensors[static_cast<size_t>(block_index)]);
        past_value_tensors[static_cast<size_t>(block_index)] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, head_count_kv, max_n_past);
        ggml_set_name(past_value_tensors[static_cast<size_t>(block_index)], ("dots.llm.fixed_cache.layer" + std::to_string(block_index) + ".past_value").c_str());
        ggml_set_input(past_value_tensors[static_cast<size_t>(block_index)]);

        ggml_tensor * normed = rms_norm_affine(ctx, hidden, weights.attn_norm, spec.llm.rms_norm_eps);
        ggml_tensor * q = linear(ctx, normed, weights.q_weight, weights.q_bias);
        ggml_tensor * k = linear(ctx, normed, weights.k_weight, weights.k_bias);
        ggml_tensor * v = linear(ctx, normed, weights.v_weight, weights.v_bias);
        q = ggml_reshape_3d(ctx, q, head_dim, head_count, 1);
        k = ggml_reshape_3d(ctx, k, head_dim, head_count_kv, 1);
        v = ggml_reshape_3d(ctx, v, head_dim, head_count_kv, 1);
        q = ggml_rope_ext(ctx, q, pos, nullptr, head_dim, 2, spec.llm.context_length, spec.llm.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx, k, pos, nullptr, head_dim, 2, spec.llm.context_length, spec.llm.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        current_keys[static_cast<size_t>(block_index)] = ggml_cont_3d(ctx, k, head_dim, head_count_kv, 1);
        current_values[static_cast<size_t>(block_index)] = ggml_cont_3d(ctx, v, head_dim, head_count_kv, 1);
        k = ggml_concat(ctx, past_key_tensors[static_cast<size_t>(block_index)], current_keys[static_cast<size_t>(block_index)], 2);
        v = ggml_concat(ctx, past_value_tensors[static_cast<size_t>(block_index)], current_values[static_cast<size_t>(block_index)], 2);
        k = repeat_kv_heads_3d(ctx, k, repeat_count);
        v = repeat_kv_heads_3d(ctx, v, repeat_count);
        ggml_tensor * q4 = ggml_permute(ctx, as_4d(ctx, q), 0, 2, 1, 3);
        ggml_tensor * k4 = ggml_permute(ctx, as_4d(ctx, k), 0, 2, 1, 3);
        ggml_tensor * kq = ggml_mul_mat(ctx, k4, q4);
        ggml_tensor * probs = ggml_soft_max_ext(ctx, kq, mask, 1.0f / std::sqrt(static_cast<float>(head_dim)), 0.0f);
        ggml_tensor * v_for_mm = ggml_cont(ctx, ggml_permute(ctx, as_4d(ctx, v), 1, 2, 0, 3));
        ggml_tensor * attn = ggml_mul_mat(ctx, v_for_mm, probs);
        attn = ggml_permute(ctx, attn, 0, 2, 1, 3);
        attn = ggml_cont_2d(ctx, attn, head_dim * head_count, 1);
        ggml_tensor * attn_out = linear(ctx, attn, weights.o_weight, nullptr);
        ggml_tensor * cur = ggml_add(ctx, hidden, attn_out);
        ggml_tensor * ffn_norm = rms_norm_affine(ctx, cur, weights.ffn_norm, spec.llm.rms_norm_eps);
        ggml_tensor * gate = linear(ctx, ffn_norm, weights.ffn_gate, nullptr);
        ggml_tensor * up = linear(ctx, ffn_norm, weights.ffn_up, nullptr);
        ggml_tensor * ffn = ggml_mul(ctx, ggml_silu(ctx, gate), up);
        ggml_tensor * mlp = linear(ctx, ffn, weights.ffn_down, nullptr);
        hidden = ggml_add(ctx, cur, mlp);
    }
    ggml_tensor * final_hidden = rms_norm_affine(ctx, hidden, output_norm, spec.llm.rms_norm_eps);
    final_hidden = ggml_dup(ctx, final_hidden);
    ggml_set_name(final_hidden, "dots.llm.fixed_cache.final_hidden");
    ggml_set_output(final_hidden);
    ggml_tensor * logits = nullptr;
    if (compute_logits) {
        logits = ggml_mul_mat(ctx, tok_emb, final_hidden);
        logits = ggml_dup(ctx, logits);
        ggml_set_name(logits, "dots.llm.fixed_cache.logits");
        ggml_set_output(logits);
    }
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 65536, false);
    ggml_build_forward_expand(graph, final_hidden);
    if (compute_logits) {
        ggml_build_forward_expand(graph, logits);
    }
    for (int block_index = 0; block_index < spec.llm.block_count; ++block_index) {
        ggml_tensor * key = ggml_dup(ctx, current_keys[static_cast<size_t>(block_index)]);
        ggml_set_name(key, ("dots.llm.fixed_cache.layer" + std::to_string(block_index) + ".current_key").c_str());
        ggml_set_output(key);
        current_keys[static_cast<size_t>(block_index)] = key;
        ggml_build_forward_expand(graph, key);
        ggml_tensor * value = ggml_dup(ctx, current_values[static_cast<size_t>(block_index)]);
        ggml_set_name(value, ("dots.llm.fixed_cache.layer" + std::to_string(block_index) + ".current_value").c_str());
        ggml_set_output(value);
        current_values[static_cast<size_t>(block_index)] = value;
        ggml_build_forward_expand(graph, value);
    }
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate qwen2 fused fixed-cache graph tensors");
    }
    ggml_backend_tensor_set(hidden, inputs_embeds.data(), 0, inputs_embeds.size() * sizeof(float));
    ggml_backend_tensor_set(pos, positions.data(), 0, positions.size() * sizeof(int32_t));
    ggml_backend_tensor_set(mask, attention_mask.data(), 0, attention_mask.size() * sizeof(float));
    for (int block_index = 0; block_index < spec.llm.block_count; ++block_index) {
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
        throw Error("qwen2 fused fixed-cache graph compute failed");
    }
    out.final_hidden.resize(static_cast<size_t>(spec.llm.hidden_size));
    ggml_backend_tensor_get(final_hidden, out.final_hidden.data(), 0, out.final_hidden.size() * sizeof(float));
    if (compute_logits) {
        out.logits.resize(static_cast<size_t>(spec.llm.vocab_size));
        ggml_backend_tensor_get(logits, out.logits.data(), 0, out.logits.size() * sizeof(float));
    }
    const size_t current_cache_values =
        static_cast<size_t>(head_dim) * static_cast<size_t>(head_count_kv);
    for (int block_index = 0; block_index < spec.llm.block_count; ++block_index) {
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

std::unique_ptr<Qwen2PrefillGraphOwner> build_qwen2_prefill_graph_owner(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int64_t seq_len) {
    if (seq_len <= 0) {
        throw Error("qwen2 prefill owner requires positive seq_len");
    }
    if (spec.llm.block_count <= 0) {
        throw Error("qwen2 prefill owner requires a positive LLM block count");
    }
    if (spec.llm.head_count % spec.llm.head_count_kv != 0) {
        throw Error("qwen2 prefill owner requires head_count divisible by head_count_kv");
    }
    ggml_tensor * output_norm = model.require_tensor("llm.output_norm.weight");
    validate_ne("llm.output_norm.weight", tensor_ne(output_norm), {spec.llm.hidden_size, 1, 1, 1});
    ggml_tensor * tok_emb = model.require_tensor("llm.tok_emb.weight");
    validate_ne("llm.tok_emb.weight", tensor_ne(tok_emb), {spec.llm.hidden_size, spec.llm.vocab_size, 1, 1});

    const int64_t hidden_size = spec.llm.hidden_size;
    const int64_t head_dim = spec.llm.head_dim;
    const int64_t head_count = spec.llm.head_count;
    const int64_t head_count_kv = spec.llm.head_count_kv;
    const int repeat_count = spec.llm.head_count / spec.llm.head_count_kv;

    std::unique_ptr<Qwen2PrefillGraphOwner> owner(new Qwen2PrefillGraphOwner());
    owner->backend = model.backend;
    owner->seq_len = seq_len;
    owner->current_keys.resize(static_cast<size_t>(spec.llm.block_count));
    owner->current_values.resize(static_cast<size_t>(spec.llm.block_count));
    const size_t mem_size = 2048ULL * 1024ULL * 1024ULL;
    owner->mem.resize(mem_size);
    ggml_init_params params;
    params.mem_size = owner->mem.size();
    params.mem_buffer = owner->mem.data();
    params.no_alloc = true;
    owner->ctx = ggml_init(params);
    if (owner->ctx == nullptr) {
        throw Error("failed to create qwen2 prefill owner ggml context");
    }
    ggml_context * ctx = owner->ctx;
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, seq_len);
    ggml_set_name(input, "dots.llm.prefill.owner.hidden_states");
    ggml_set_input(input);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seq_len);
    ggml_set_name(pos, "dots.llm.prefill.owner.positions");
    ggml_set_input(pos);
    ggml_tensor * hidden = input;

    for (int block_index = 0; block_index < spec.llm.block_count; ++block_index) {
        Qwen2BlockTensors weights = require_qwen2_block_tensors(model, block_index);
        validate_qwen2_block_tensor_shapes(spec, weights, block_index);
        ggml_tensor * normed = rms_norm_affine(ctx, hidden, weights.attn_norm, spec.llm.rms_norm_eps);
        ggml_tensor * q = linear(ctx, normed, weights.q_weight, weights.q_bias);
        ggml_tensor * k = linear(ctx, normed, weights.k_weight, weights.k_bias);
        ggml_tensor * v = linear(ctx, normed, weights.v_weight, weights.v_bias);
        q = ggml_reshape_3d(ctx, q, head_dim, head_count, seq_len);
        k = ggml_reshape_3d(ctx, k, head_dim, head_count_kv, seq_len);
        v = ggml_reshape_3d(ctx, v, head_dim, head_count_kv, seq_len);
        q = ggml_rope_ext(ctx, q, pos, nullptr, head_dim, 2, spec.llm.context_length, spec.llm.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx, k, pos, nullptr, head_dim, 2, spec.llm.context_length, spec.llm.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        owner->current_keys[static_cast<size_t>(block_index)] = ggml_cont_3d(ctx, k, head_dim, head_count_kv, seq_len);
        owner->current_values[static_cast<size_t>(block_index)] = ggml_cont_3d(ctx, v, head_dim, head_count_kv, seq_len);
        k = repeat_kv_heads_3d(ctx, owner->current_keys[static_cast<size_t>(block_index)], repeat_count);
        v = repeat_kv_heads_3d(ctx, owner->current_values[static_cast<size_t>(block_index)], repeat_count);
        ggml_tensor * q4 = ggml_permute(ctx, as_4d(ctx, q), 0, 2, 1, 3);
        ggml_tensor * k4 = ggml_permute(ctx, as_4d(ctx, k), 0, 2, 1, 3);
        ggml_tensor * kq = ggml_mul_mat(ctx, k4, q4);
        kq = ggml_scale(ctx, kq, 1.0f / std::sqrt(static_cast<float>(head_dim)));
        kq = ggml_diag_mask_inf(ctx, kq, 0);
        ggml_tensor * probs = ggml_soft_max(ctx, kq);
        ggml_tensor * v_for_mm = ggml_cont(ctx, ggml_permute(ctx, as_4d(ctx, v), 1, 2, 0, 3));
        ggml_tensor * attn = ggml_mul_mat(ctx, v_for_mm, probs);
        attn = ggml_permute(ctx, attn, 0, 2, 1, 3);
        attn = ggml_cont_2d(ctx, attn, head_dim * head_count, seq_len);
        ggml_tensor * attn_out = linear(ctx, attn, weights.o_weight, nullptr);
        ggml_tensor * cur = ggml_add(ctx, hidden, attn_out);
        ggml_tensor * ffn_norm = rms_norm_affine(ctx, cur, weights.ffn_norm, spec.llm.rms_norm_eps);
        ggml_tensor * gate = linear(ctx, ffn_norm, weights.ffn_gate, nullptr);
        ggml_tensor * up = linear(ctx, ffn_norm, weights.ffn_up, nullptr);
        ggml_tensor * ffn = ggml_mul(ctx, ggml_silu(ctx, gate), up);
        ggml_tensor * mlp = linear(ctx, ffn, weights.ffn_down, nullptr);
        hidden = ggml_add(ctx, cur, mlp);
    }
    ggml_tensor * final_hidden = rms_norm_affine(ctx, hidden, output_norm, spec.llm.rms_norm_eps);
    final_hidden = ggml_dup(ctx, final_hidden);
    ggml_set_name(final_hidden, "dots.llm.prefill.owner.final_hidden");
    ggml_set_output(final_hidden);
    ggml_tensor * logits = ggml_mul_mat(ctx, tok_emb, final_hidden);
    logits = ggml_dup(ctx, logits);
    ggml_set_name(logits, "dots.llm.prefill.owner.logits");
    ggml_set_output(logits);
    validate_ne("dots.llm.prefill.owner.final_hidden", tensor_ne(final_hidden), {spec.llm.hidden_size, seq_len, 1, 1});
    validate_ne("dots.llm.prefill.owner.logits", tensor_ne(logits), {spec.llm.vocab_size, seq_len, 1, 1});

    owner->graph = ggml_new_graph_custom(ctx, 65536, false);
    ggml_build_forward_expand(owner->graph, final_hidden);
    ggml_build_forward_expand(owner->graph, logits);
    for (int block_index = 0; block_index < spec.llm.block_count; ++block_index) {
        ggml_tensor * key = ggml_dup(ctx, owner->current_keys[static_cast<size_t>(block_index)]);
        ggml_set_name(key, ("dots.llm.prefill.owner.layer" + std::to_string(block_index) + ".current_key").c_str());
        ggml_set_output(key);
        owner->current_keys[static_cast<size_t>(block_index)] = key;
        ggml_build_forward_expand(owner->graph, key);
        ggml_tensor * value = ggml_dup(ctx, owner->current_values[static_cast<size_t>(block_index)]);
        ggml_set_name(value, ("dots.llm.prefill.owner.layer" + std::to_string(block_index) + ".current_value").c_str());
        ggml_set_output(value);
        owner->current_values[static_cast<size_t>(block_index)] = value;
        ggml_build_forward_expand(owner->graph, value);
    }
    owner->hidden = input;
    owner->pos = pos;
    owner->final_hidden = final_hidden;
    owner->logits = logits;
    owner->allocr = ggml_gallocr_new(backend_default_buffer_type_checked(model.backend, model.options, "persistent graph owner"));
    if (owner->allocr == nullptr) {
        throw Error("failed to create qwen2 prefill owner graph allocator");
    }
    if (!ggml_gallocr_reserve(owner->allocr, owner->graph) ||
        !ggml_gallocr_alloc_graph(owner->allocr, owner->graph)) {
        throw Error("failed to allocate qwen2 prefill owner graph tensors");
    }
    if (owner->hidden == nullptr) {
        throw Error("qwen2 prefill owner failed to retain hidden input tensor");
    }
    return owner;
}

Qwen2PrefillGraphOwner & require_qwen2_prefill_owner(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int64_t seq_len,
    std::shared_ptr<void> * cache_ptr,
    const std::function<void(const TraceEvent &)> * trace) {
    if (cache_ptr == nullptr) {
        throw Error("qwen2 prefill cache pointer is null");
    }
    std::shared_ptr<Qwen2PrefillOwnerCache> cache =
        std::static_pointer_cast<Qwen2PrefillOwnerCache>(*cache_ptr);
    if (!cache || cache->backend != model.backend) {
        cache = std::make_shared<Qwen2PrefillOwnerCache>();
        cache->backend = model.backend;
        *cache_ptr = cache;
    }
    if (!cache->owner ||
        cache->owner->backend != model.backend ||
        cache->owner->seq_len != seq_len) {
        RuntimeTraceScope build_trace(trace, "generation", "qwen2_prefill_owner_build");
        cache->owner = build_qwen2_prefill_graph_owner(spec, model, seq_len);
    }
    return *cache->owner;
}

Qwen2PrefillOutput run_qwen2_prefill_owner(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    Qwen2PrefillGraphOwner & owner,
    const std::vector<float> & inputs_embeds,
    const std::vector<int32_t> & positions) {
    if (inputs_embeds.size() != static_cast<size_t>(owner.seq_len) * static_cast<size_t>(spec.llm.hidden_size)) {
        throw Error("qwen2 prefill owner expected seq_len * hidden_size inputs_embeds");
    }
    if (positions.size() != static_cast<size_t>(owner.seq_len)) {
        throw Error("qwen2 prefill owner positions must have seq_len values");
    }
    ggml_backend_tensor_set(owner.hidden, inputs_embeds.data(), 0, inputs_embeds.size() * sizeof(float));
    ggml_backend_tensor_set(owner.pos, positions.data(), 0, positions.size() * sizeof(int32_t));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, owner.graph);
    if (status != GGML_STATUS_SUCCESS) {
        throw Error("qwen2 prefill owner graph compute failed");
    }
    Qwen2PrefillOutput out;
    out.inputs_embeds = inputs_embeds;
    out.layer_keys.resize(static_cast<size_t>(spec.llm.block_count));
    out.layer_values.resize(static_cast<size_t>(spec.llm.block_count));
    out.final_hidden.resize(static_cast<size_t>(spec.llm.hidden_size) * static_cast<size_t>(owner.seq_len));
    out.logits.resize(static_cast<size_t>(spec.llm.vocab_size) * static_cast<size_t>(owner.seq_len));
    ggml_backend_tensor_get(owner.final_hidden, out.final_hidden.data(), 0, out.final_hidden.size() * sizeof(float));
    ggml_backend_tensor_get(owner.logits, out.logits.data(), 0, out.logits.size() * sizeof(float));
    const size_t cache_values =
        static_cast<size_t>(spec.llm.head_dim) *
        static_cast<size_t>(spec.llm.head_count_kv) *
        static_cast<size_t>(owner.seq_len);
    for (int block_index = 0; block_index < spec.llm.block_count; ++block_index) {
        out.layer_keys[static_cast<size_t>(block_index)].resize(cache_values);
        out.layer_values[static_cast<size_t>(block_index)].resize(cache_values);
        ggml_backend_tensor_get(
            owner.current_keys[static_cast<size_t>(block_index)],
            out.layer_keys[static_cast<size_t>(block_index)].data(),
            0,
            cache_values * sizeof(float));
        ggml_backend_tensor_get(
            owner.current_values[static_cast<size_t>(block_index)],
            out.layer_values[static_cast<size_t>(block_index)].data(),
            0,
            cache_values * sizeof(float));
    }
    return out;
}

Qwen2PrefillOutput run_qwen2_prefill_from_inputs_embeds_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & inputs_embeds,
    const std::vector<int32_t> & positions,
    const int64_t seq_len) {
    if (seq_len <= 0) {
        throw Error("qwen2 prefill inputs_embeds debug requires positive seq_len");
    }
    if (positions.size() != static_cast<size_t>(seq_len)) {
        throw Error("qwen2 prefill inputs_embeds debug positions must have seq_len values");
    }
    if (inputs_embeds.size() != static_cast<size_t>(seq_len) * static_cast<size_t>(spec.llm.hidden_size)) {
        throw Error("qwen2 prefill inputs_embeds debug expected seq_len * hidden_size values");
    }
    if (spec.llm.block_count <= 0) {
        throw Error("qwen2 prefill debug requires a positive LLM block count");
    }

    Qwen2PrefillOutput out;
    out.inputs_embeds = inputs_embeds;
    out.layer_keys.resize(static_cast<size_t>(spec.llm.block_count));
    out.layer_values.resize(static_cast<size_t>(spec.llm.block_count));
    if (spec.llm.head_count % spec.llm.head_count_kv != 0) {
        throw Error("qwen2 fused prefill requires head_count divisible by head_count_kv");
    }

    ggml_tensor * output_norm = model.require_tensor("llm.output_norm.weight");
    validate_ne(
        "llm.output_norm.weight",
        tensor_ne(output_norm),
        {spec.llm.hidden_size, 1, 1, 1});
    ggml_tensor * tok_emb = model.require_tensor("llm.tok_emb.weight");
    validate_ne(
        "llm.tok_emb.weight",
        tensor_ne(tok_emb),
        {spec.llm.hidden_size, spec.llm.vocab_size, 1, 1});
    const int64_t hidden_size = spec.llm.hidden_size;
    const int64_t head_dim = spec.llm.head_dim;
    const int64_t head_count = spec.llm.head_count;
    const int64_t head_count_kv = spec.llm.head_count_kv;
    const int repeat_count = spec.llm.head_count / spec.llm.head_count_kv;

    const size_t mem_size = 2048ULL * 1024ULL * 1024ULL;
    GgmlArena mem = allocate_ggml_arena(mem_size);
    ggml_init_params params;
    params.mem_size = mem_size;
    params.mem_buffer = mem.get();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create qwen2 fused prefill ggml context");
    }

    ggml_tensor * hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, seq_len);
    ggml_set_name(hidden, "dots.llm.prefill.hidden_states");
    ggml_set_input(hidden);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seq_len);
    ggml_set_name(pos, "dots.llm.prefill.positions");
    ggml_set_input(pos);
    std::vector<ggml_tensor *> current_keys(static_cast<size_t>(spec.llm.block_count));
    std::vector<ggml_tensor *> current_values(static_cast<size_t>(spec.llm.block_count));

    for (int block_index = 0; block_index < spec.llm.block_count; ++block_index) {
        Qwen2BlockTensors weights = require_qwen2_block_tensors(model, block_index);
        validate_qwen2_block_tensor_shapes(spec, weights, block_index);
        ggml_tensor * normed = rms_norm_affine(ctx, hidden, weights.attn_norm, spec.llm.rms_norm_eps);
        ggml_tensor * q = linear(ctx, normed, weights.q_weight, weights.q_bias);
        ggml_tensor * k = linear(ctx, normed, weights.k_weight, weights.k_bias);
        ggml_tensor * v = linear(ctx, normed, weights.v_weight, weights.v_bias);
        q = ggml_reshape_3d(ctx, q, head_dim, head_count, seq_len);
        k = ggml_reshape_3d(ctx, k, head_dim, head_count_kv, seq_len);
        v = ggml_reshape_3d(ctx, v, head_dim, head_count_kv, seq_len);
        q = ggml_rope_ext(ctx, q, pos, nullptr, head_dim, 2, spec.llm.context_length, spec.llm.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx, k, pos, nullptr, head_dim, 2, spec.llm.context_length, spec.llm.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        current_keys[static_cast<size_t>(block_index)] = ggml_cont_3d(ctx, k, head_dim, head_count_kv, seq_len);
        current_values[static_cast<size_t>(block_index)] = ggml_cont_3d(ctx, v, head_dim, head_count_kv, seq_len);
        k = repeat_kv_heads_3d(ctx, current_keys[static_cast<size_t>(block_index)], repeat_count);
        v = repeat_kv_heads_3d(ctx, current_values[static_cast<size_t>(block_index)], repeat_count);
        ggml_tensor * q4 = ggml_permute(ctx, as_4d(ctx, q), 0, 2, 1, 3);
        ggml_tensor * k4 = ggml_permute(ctx, as_4d(ctx, k), 0, 2, 1, 3);
        ggml_tensor * kq = ggml_mul_mat(ctx, k4, q4);
        kq = ggml_scale(ctx, kq, 1.0f / std::sqrt(static_cast<float>(head_dim)));
        kq = ggml_diag_mask_inf(ctx, kq, 0);
        ggml_tensor * probs = ggml_soft_max(ctx, kq);
        ggml_tensor * v_for_mm = ggml_cont(ctx, ggml_permute(ctx, as_4d(ctx, v), 1, 2, 0, 3));
        ggml_tensor * attn = ggml_mul_mat(ctx, v_for_mm, probs);
        attn = ggml_permute(ctx, attn, 0, 2, 1, 3);
        attn = ggml_cont_2d(ctx, attn, head_dim * head_count, seq_len);
        ggml_tensor * attn_out = linear(ctx, attn, weights.o_weight, nullptr);
        ggml_tensor * cur = ggml_add(ctx, hidden, attn_out);
        ggml_tensor * ffn_norm = rms_norm_affine(ctx, cur, weights.ffn_norm, spec.llm.rms_norm_eps);
        ggml_tensor * gate = linear(ctx, ffn_norm, weights.ffn_gate, nullptr);
        ggml_tensor * up = linear(ctx, ffn_norm, weights.ffn_up, nullptr);
        ggml_tensor * ffn = ggml_mul(ctx, ggml_silu(ctx, gate), up);
        ggml_tensor * mlp = linear(ctx, ffn, weights.ffn_down, nullptr);
        hidden = ggml_add(ctx, cur, mlp);
    }
    ggml_tensor * final_hidden = rms_norm_affine(ctx, hidden, output_norm, spec.llm.rms_norm_eps);
    final_hidden = ggml_dup(ctx, final_hidden);
    ggml_set_name(final_hidden, "dots.llm.prefill.final_hidden");
    ggml_set_output(final_hidden);
    ggml_tensor * logits = ggml_mul_mat(ctx, tok_emb, final_hidden);
    logits = ggml_dup(ctx, logits);
    ggml_set_name(logits, "dots.llm.prefill.logits");
    ggml_set_output(logits);
    validate_ne("dots.llm.prefill.final_hidden", tensor_ne(final_hidden), {spec.llm.hidden_size, seq_len, 1, 1});
    validate_ne("dots.llm.prefill.logits", tensor_ne(logits), {spec.llm.vocab_size, seq_len, 1, 1});

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 65536, false);
    ggml_build_forward_expand(graph, final_hidden);
    ggml_build_forward_expand(graph, logits);
    for (int block_index = 0; block_index < spec.llm.block_count; ++block_index) {
        ggml_tensor * key = ggml_dup(ctx, current_keys[static_cast<size_t>(block_index)]);
        ggml_set_name(key, ("dots.llm.prefill.layer" + std::to_string(block_index) + ".current_key").c_str());
        ggml_set_output(key);
        current_keys[static_cast<size_t>(block_index)] = key;
        ggml_build_forward_expand(graph, key);
        ggml_tensor * value = ggml_dup(ctx, current_values[static_cast<size_t>(block_index)]);
        ggml_set_name(value, ("dots.llm.prefill.layer" + std::to_string(block_index) + ".current_value").c_str());
        ggml_set_output(value);
        current_values[static_cast<size_t>(block_index)] = value;
        ggml_build_forward_expand(graph, value);
    }
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate qwen2 fused prefill graph tensors");
    }
    ggml_backend_tensor_set(hidden, inputs_embeds.data(), 0, inputs_embeds.size() * sizeof(float));
    ggml_backend_tensor_set(pos, positions.data(), 0, positions.size() * sizeof(int32_t));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("qwen2 fused prefill graph compute failed");
    }

    out.final_hidden.resize(static_cast<size_t>(spec.llm.hidden_size) * static_cast<size_t>(seq_len));
    out.logits.resize(static_cast<size_t>(spec.llm.vocab_size) * static_cast<size_t>(seq_len));
    ggml_backend_tensor_get(final_hidden, out.final_hidden.data(), 0, out.final_hidden.size() * sizeof(float));
    ggml_backend_tensor_get(logits, out.logits.data(), 0, out.logits.size() * sizeof(float));
    const size_t cache_values =
        static_cast<size_t>(head_dim) * static_cast<size_t>(head_count_kv) * static_cast<size_t>(seq_len);
    for (int block_index = 0; block_index < spec.llm.block_count; ++block_index) {
        out.layer_keys[static_cast<size_t>(block_index)].resize(cache_values);
        out.layer_values[static_cast<size_t>(block_index)].resize(cache_values);
        ggml_backend_tensor_get(
            current_keys[static_cast<size_t>(block_index)],
            out.layer_keys[static_cast<size_t>(block_index)].data(),
            0,
            cache_values * sizeof(float));
        ggml_backend_tensor_get(
            current_values[static_cast<size_t>(block_index)],
            out.layer_values[static_cast<size_t>(block_index)].data(),
            0,
            cache_values * sizeof(float));
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return out;
}

Qwen2PrefillOutput run_qwen2_prefill_from_inputs_embeds_cached(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & inputs_embeds,
    const std::vector<int32_t> & positions,
    const int64_t seq_len,
    std::shared_ptr<void> * cache_ptr,
    const std::function<void(const TraceEvent &)> * trace) {
    if (cache_ptr == nullptr) {
        return run_qwen2_prefill_from_inputs_embeds_debug(
            spec,
            model,
            inputs_embeds,
            positions,
            seq_len);
    }
    Qwen2PrefillGraphOwner & owner = require_qwen2_prefill_owner(spec, model, seq_len, cache_ptr, trace);
    RuntimeTraceScope run_trace(trace, "generation", "qwen2_prefill_owner_run");
    return run_qwen2_prefill_owner(spec, model, owner, inputs_embeds, positions);
}

Qwen2PrefillOutput run_qwen2_prefill_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<int32_t> & token_ids,
    const std::vector<int32_t> & positions) {
    if (token_ids.empty()) {
        throw Error("qwen2 prefill debug requires at least one token id");
    }
    if (positions.size() != token_ids.size()) {
        throw Error("qwen2 prefill debug positions must have the same length as token_ids");
    }
    std::vector<float> inputs_embeds = run_qwen2_token_embedding_debug(spec, model, token_ids);
    return run_qwen2_prefill_from_inputs_embeds_debug(
        spec,
        model,
        inputs_embeds,
        positions,
        static_cast<int64_t>(token_ids.size()));
}

void touch_qwen2_component() {}

} // namespace dots_tts

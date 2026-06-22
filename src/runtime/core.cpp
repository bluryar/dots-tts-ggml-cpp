#include "dots_tts_internal.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <string>
#include <vector>

namespace dots_tts {
namespace {

struct CoreProjectionTensors {
    ggml_tensor * weight = nullptr;
    ggml_tensor * bias = nullptr;
};

struct CoreXVectorProjectionTensors {
    ggml_tensor * linear_weight = nullptr;
    ggml_tensor * linear_bias = nullptr;
    ggml_tensor * norm_weight = nullptr;
    ggml_tensor * norm_bias = nullptr;
};

CoreProjectionTensors require_core_projection_tensors(DotsTtsLoadedModel & model, const std::string & name) {
    return {
        model.require_tensor("core.proj." + name + ".weight"),
        model.require_tensor("core.proj." + name + ".bias"),
    };
}

CoreXVectorProjectionTensors require_core_xvector_projection_tensors(DotsTtsLoadedModel & model) {
    return {
        model.require_tensor("core.xvec.proj.weight"),
        model.require_tensor("core.xvec.proj.bias"),
        model.require_tensor("core.xvec.norm.weight"),
        model.require_tensor("core.xvec.norm.bias"),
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

std::vector<float> run_core_projection_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    const int64_t input_dim,
    const int64_t seq_len,
    const std::string & name) {
    if (seq_len <= 0) {
        throw Error("core projection debug requires a positive seq_len");
    }
    if (input_dim <= 0 || spec.dit.hidden_size <= 0) {
        throw Error("core projection debug requires positive input_dim and DiT hidden size");
    }
    if (values.size() != static_cast<size_t>(input_dim * seq_len)) {
        throw Error("core projection debug input size does not match input_dim * seq_len");
    }
    CoreProjectionTensors tensors = require_core_projection_tensors(model, name);
    validate_ne("core.proj." + name + ".weight", tensor_ne(tensors.weight), {input_dim, spec.dit.hidden_size, 1, 1});
    validate_ne("core.proj." + name + ".bias", tensor_ne(tensors.bias), {spec.dit.hidden_size, 1, 1, 1});

    const size_t mem_size = 64 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create core projection ggml context");
    }

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input_dim, seq_len);
    ggml_set_name(input, ("dots.core." + name + ".values").c_str());
    ggml_set_input(input);
    ggml_tensor * projected = linear(ctx, input, tensors.weight, tensors.bias);
    projected = ggml_dup(ctx, projected);
    ggml_set_name(projected, ("dots.core." + name + ".projected").c_str());
    ggml_set_output(projected);
    validate_ne("dots.core." + name + ".projected", tensor_ne(projected), {spec.dit.hidden_size, seq_len, 1, 1});

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, projected);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate core projection graph tensors");
    }
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("core projection graph compute failed");
    }

    std::vector<float> out(static_cast<size_t>(spec.dit.hidden_size) * static_cast<size_t>(seq_len));
    ggml_backend_tensor_get(projected, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return out;
}

std::vector<float> run_core_xvector_projection_graph(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & xvector,
    const int64_t seq_len) {
    if (seq_len <= 0) {
        throw Error("core xvector projection debug requires a positive seq_len");
    }
    const int64_t xvec_dim = spec.campplus_embedding_size;
    if (xvec_dim <= 0 || spec.dit.hidden_size <= 0) {
        throw Error("core xvector projection requires positive xvec and DiT hidden dimensions");
    }
    if (xvector.size() != static_cast<size_t>(xvec_dim) * static_cast<size_t>(seq_len)) {
        throw Error("core xvector input size does not match xvec_dim * seq_len");
    }
    CoreXVectorProjectionTensors tensors = require_core_xvector_projection_tensors(model);
    validate_ne("core.xvec.proj.weight", tensor_ne(tensors.linear_weight), {xvec_dim, spec.dit.hidden_size, 1, 1});
    validate_ne("core.xvec.proj.bias", tensor_ne(tensors.linear_bias), {spec.dit.hidden_size, 1, 1, 1});
    validate_ne("core.xvec.norm.weight", tensor_ne(tensors.norm_weight), {spec.dit.hidden_size, 1, 1, 1});
    validate_ne("core.xvec.norm.bias", tensor_ne(tensors.norm_bias), {spec.dit.hidden_size, 1, 1, 1});

    const size_t mem_size = 64 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create core xvector projection ggml context");
    }

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, xvec_dim, seq_len);
    ggml_set_name(input, "dots.core.xvec.xvector");
    ggml_set_input(input);
    ggml_tensor * cur = linear(ctx, input, tensors.linear_weight, tensors.linear_bias);
    cur = ggml_norm(ctx, cur, 1e-5f);
    ggml_tensor * weight = ggml_reshape_2d(ctx, tensors.norm_weight, spec.dit.hidden_size, 1);
    ggml_tensor * bias = ggml_reshape_2d(ctx, tensors.norm_bias, spec.dit.hidden_size, 1);
    cur = ggml_add(ctx, ggml_mul(ctx, cur, ggml_repeat(ctx, weight, cur)), ggml_repeat(ctx, bias, cur));
    ggml_tensor * global_condition = ggml_dup(ctx, cur);
    ggml_set_name(global_condition, "dots.core.xvec.global_condition");
    ggml_set_output(global_condition);
    validate_ne("dots.core.xvec.global_condition", tensor_ne(global_condition), {spec.dit.hidden_size, seq_len, 1, 1});

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, global_condition);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate core xvector projection graph tensors");
    }
    ggml_backend_tensor_set(input, xvector.data(), 0, xvector.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("core xvector projection graph compute failed");
    }

    std::vector<float> out(static_cast<size_t>(spec.dit.hidden_size) * static_cast<size_t>(seq_len));
    ggml_backend_tensor_get(global_condition, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return out;
}

} // namespace

std::vector<float> run_core_hidden_projection_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden_states,
    const int64_t seq_len) {
    return run_core_projection_debug(spec, model, hidden_states, spec.llm.hidden_size, seq_len, "hidden");
}

std::vector<float> run_core_latent_projection_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & latents,
    const int64_t seq_len) {
    return run_core_projection_debug(spec, model, latents, spec.latent_dim, seq_len, "latent");
}

std::vector<float> run_core_coord_projection_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & latents,
    const int64_t seq_len) {
    return run_core_projection_debug(spec, model, latents, spec.latent_dim, seq_len, "coord");
}

std::vector<float> run_core_xvector_projection_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & xvector,
    const int64_t seq_len) {
    return run_core_xvector_projection_graph(spec, model, xvector, seq_len);
}

std::vector<float> run_core_eos_logits_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden_states,
    const int64_t seq_len) {
    if (seq_len <= 0) {
        throw Error("core EOS debug requires a positive seq_len");
    }
    const int64_t hidden = spec.llm.hidden_size;
    if (hidden <= 0) {
        throw Error("core EOS debug requires a positive LLM hidden size");
    }
    if (hidden_states.size() != static_cast<size_t>(hidden) * static_cast<size_t>(seq_len)) {
        throw Error("core EOS hidden size does not match hidden_size * seq_len");
    }

    ggml_tensor * linear0_weight = model.require_tensor("core.eos.0.weight");
    ggml_tensor * linear0_bias = model.require_tensor("core.eos.0.bias");
    ggml_tensor * linear2_weight = model.require_tensor("core.eos.2.weight");
    ggml_tensor * linear2_bias = model.require_tensor("core.eos.2.bias");
    validate_ne("core.eos.0.weight", tensor_ne(linear0_weight), {hidden, hidden, 1, 1});
    validate_ne("core.eos.0.bias", tensor_ne(linear0_bias), {hidden, 1, 1, 1});
    validate_ne("core.eos.2.weight", tensor_ne(linear2_weight), {hidden, 2, 1, 1});
    validate_ne("core.eos.2.bias", tensor_ne(linear2_bias), {2, 1, 1, 1});

    const size_t mem_size = 64 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create core EOS ggml context");
    }

    ggml_tensor * hidden_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, seq_len);
    ggml_set_name(hidden_input, "dots.core.eos.hidden");
    ggml_set_input(hidden_input);
    ggml_tensor * cur = linear(ctx, hidden_input, linear0_weight, linear0_bias);
    cur = ggml_silu(ctx, cur);
    cur = linear(ctx, cur, linear2_weight, linear2_bias);
    ggml_tensor * logits = ggml_dup(ctx, cur);
    ggml_set_name(logits, "dots.core.eos.logits");
    ggml_set_output(logits);
    validate_ne("dots.core.eos.logits", tensor_ne(logits), {2, seq_len, 1, 1});

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, logits);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate core EOS graph tensors");
    }
    ggml_backend_tensor_set(hidden_input, hidden_states.data(), 0, hidden_states.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("core EOS graph compute failed");
    }

    std::vector<float> out(static_cast<size_t>(2) * static_cast<size_t>(seq_len));
    ggml_backend_tensor_get(logits, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return out;
}

} // namespace dots_tts

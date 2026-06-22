#include "dots_tts_internal.h"

#include "ggml-backend.h"

namespace dots_tts {

const char * backend_name(ggml_backend_t backend) {
    return backend != nullptr ? ggml_backend_name(backend) : "<null>";
}

const char * backend_buffer_name(ggml_backend_buffer_t buffer) {
    return buffer != nullptr ? ggml_backend_buffer_name(buffer) : "<null>";
}

bool backend_buffer_is_host(ggml_backend_buffer_t buffer) {
    return buffer == nullptr || ggml_backend_buffer_is_host(buffer);
}

void assert_backend_buffer_matches_options(
    const RuntimeOptions & options,
    ggml_backend_buffer_t buffer,
    const std::string & label) {
    if (buffer == nullptr) {
        throw Error(label + " backend buffer is null");
    }
    if (options.backend == "cuda" && backend_buffer_is_host(buffer)) {
        throw Error(label + " was allocated on host buffer '" +
            std::string(backend_buffer_name(buffer)) +
            "' while backend=cuda was requested");
    }
}

ggml_backend_buffer_t alloc_backend_ctx_tensors_checked(
    ggml_context * ctx,
    ggml_backend_t backend,
    const RuntimeOptions & options,
    const std::string & label) {
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buffer == nullptr) {
        throw Error("failed to allocate " + label + " tensors on backend " +
            std::string(backend_name(backend)));
    }
    assert_backend_buffer_matches_options(options, buffer, label);
    return buffer;
}

ggml_backend_buffer_type_t backend_default_buffer_type_checked(
    ggml_backend_t backend,
    const RuntimeOptions & options,
    const std::string & label) {
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    if (buft == nullptr) {
        throw Error("failed to get default buffer type for " + label);
    }
    if (options.backend == "cuda" && ggml_backend_buft_is_host(buft)) {
        throw Error(label + " default buffer type is host while backend=cuda was requested");
    }
    return buft;
}

} // namespace dots_tts

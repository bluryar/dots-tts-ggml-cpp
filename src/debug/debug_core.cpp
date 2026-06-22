#include "dots_tts_internal.h"

namespace dots_tts {
namespace debug {

std::vector<float> core_project_coord(DotsTtsRuntime & runtime, const std::vector<float> & latents, const int64_t seq_len) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_core_coord_projection_debug(runtime.impl_->spec, model, latents, seq_len);
}

std::vector<float> core_project_xvector(DotsTtsRuntime & runtime, const std::vector<float> & xvector, const int64_t seq_len) {
    DotsTtsLoadedModel & model = runtime.impl_->ensure_loaded_model();
    return run_core_xvector_projection_debug(runtime.impl_->spec, model, xvector, seq_len);
}

} // namespace debug
} // namespace dots_tts


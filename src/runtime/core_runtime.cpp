#include "dots_tts_internal.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace dots_tts {

std::vector<float> DotsTtsRuntime::flow_matching_time_hiddens(const int num_steps) const {
    return build_flow_matching_time_hiddens_host(impl_->spec, num_steps);
}

FmAssemblyOutput DotsTtsRuntime::fm_assemble_from_projected(const FmAssemblyInput & input) const {
    return assemble_fm_from_projected_host(impl_->spec, input);
}

std::vector<float> DotsTtsRuntime::core_project_hidden(
    const std::vector<float> & hidden_states,
    const int64_t seq_len) const {
    if (!impl_->loaded_model) {
        impl_->loaded_model.reset(new DotsTtsLoadedModel(load_model_tensors(impl_->model_path, impl_->options)));
    }
    return run_core_hidden_projection_debug(impl_->spec, *impl_->loaded_model, hidden_states, seq_len);
}

std::vector<float> DotsTtsRuntime::core_project_latent(
    const std::vector<float> & latents,
    const int64_t seq_len) const {
    if (!impl_->loaded_model) {
        impl_->loaded_model.reset(new DotsTtsLoadedModel(load_model_tensors(impl_->model_path, impl_->options)));
    }
    return run_core_latent_projection_debug(impl_->spec, *impl_->loaded_model, latents, seq_len);
}

std::vector<float> DotsTtsRuntime::eos_logits(
    const std::vector<float> & hidden_states,
    const int64_t seq_len) const {
    if (!impl_->loaded_model) {
        impl_->loaded_model.reset(new DotsTtsLoadedModel(load_model_tensors(impl_->model_path, impl_->options)));
    }
    return run_core_eos_logits_debug(impl_->spec, *impl_->loaded_model, hidden_states, seq_len);
}

EosPredictionOutput DotsTtsRuntime::should_stop_after_current_audio(
    const std::vector<float> & hidden_states,
    const int64_t seq_len,
    const float eos_threshold,
    const bool end_flag) const {
    EosPredictionOutput out;
    out.logits = eos_logits(hidden_states, seq_len);
    out.probabilities.resize(out.logits.size());
    bool stop = end_flag;
    for (int64_t row = 0; row < seq_len; ++row) {
        const size_t base = static_cast<size_t>(row) * 2;
        const float a = out.logits[base + 0];
        const float b = out.logits[base + 1];
        const float m = std::max(a, b);
        const float ea = std::exp(a - m);
        const float eb = std::exp(b - m);
        const float denom = ea + eb;
        out.probabilities[base + 0] = ea / denom;
        out.probabilities[base + 1] = eb / denom;
    }
    if (seq_len > 0 && out.probabilities[static_cast<size_t>(seq_len - 1) * 2 + 1] > eos_threshold) {
        stop = true;
    }
    out.stop = stop;
    return out;
}

} // namespace dots_tts

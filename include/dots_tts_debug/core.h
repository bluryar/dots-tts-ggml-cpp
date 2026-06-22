#pragma once

#include "dots_tts.h"

namespace dots_tts {
namespace debug {

std::vector<float> core_project_coord(DotsTtsRuntime & runtime, const std::vector<float> & latents, int64_t seq_len);
std::vector<float> core_project_xvector(DotsTtsRuntime & runtime, const std::vector<float> & xvector, int64_t seq_len);
std::vector<float> core_project_hidden(DotsTtsRuntime & runtime, const std::vector<float> & hidden_states, int64_t seq_len);
std::vector<float> core_project_latent(DotsTtsRuntime & runtime, const std::vector<float> & latents, int64_t seq_len);
std::vector<float> flow_matching_time_hiddens(DotsTtsRuntime & runtime, int num_steps);
FmAssemblyOutput fm_assemble_from_projected(DotsTtsRuntime & runtime, const FmAssemblyInput & input);
std::vector<float> eos_logits(DotsTtsRuntime & runtime, const std::vector<float> & hidden_states, int64_t seq_len);
EosPredictionOutput should_stop_after_current_audio(
    DotsTtsRuntime & runtime,
    const std::vector<float> & hidden_states,
    int64_t seq_len,
    float eos_threshold = 0.8f,
    bool end_flag = false);
std::vector<float> denormalize_latent(DotsTtsRuntime & runtime, const std::vector<float> & latent);

} // namespace debug
} // namespace dots_tts

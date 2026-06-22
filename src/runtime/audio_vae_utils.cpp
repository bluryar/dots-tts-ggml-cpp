#include "dots_tts_internal.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace dots_tts {

int64_t vocoder_hop_size(const DotsTtsVocoderSpec & spec) {
    if (spec.upsample_rates.empty()) {
        throw Error("vocoder upsample_rates metadata is empty");
    }
    int64_t hop = 1;
    for (const int rate : spec.upsample_rates) {
        if (rate <= 0) {
            throw Error("vocoder upsample_rates must be positive");
        }
        hop *= rate;
    }
    return hop;
}

std::vector<float> run_vocoder_final_activation(
    const DotsTtsSpec &,
    const std::vector<float> & waveform,
    const int64_t frames) {
    if (frames <= 0) {
        throw Error("vocoder final activation requires positive frames");
    }
    if (waveform.size() != static_cast<size_t>(frames)) {
        throw Error("vocoder final activation waveform size must be frames");
    }
    std::vector<float> out(waveform.size());
    for (size_t i = 0; i < waveform.size(); ++i) {
        out[i] = std::max(-1.0f, std::min(1.0f, waveform[i]));
    }
    return out;
}

} // namespace dots_tts

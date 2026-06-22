#include "dots_tts_internal.h"

#include "ggml.h"
#include "ggml-backend.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace dots_tts {
namespace {

bool backend_uses_cuda(ggml_backend_t backend) {
#ifdef GGML_USE_CUDA
    return ggml_backend_is_cuda(backend);
#else
    (void) backend;
    return false;
#endif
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

ggml_tensor * slice_2d_rows(
    ggml_context * ctx,
    ggml_tensor * tensor,
    const int64_t row_offset,
    const int64_t row_count) {
    const size_t offset = static_cast<size_t>(row_offset) * static_cast<size_t>(tensor->nb[0]);
    return ggml_view_2d(ctx, tensor, row_count, tensor->ne[1], tensor->nb[1], offset);
}

ggml_tensor * slice_2d_cols(
    ggml_context * ctx,
    ggml_tensor * tensor,
    const int64_t col_offset,
    const int64_t col_count) {
    const size_t offset = static_cast<size_t>(col_offset) * static_cast<size_t>(tensor->nb[1]);
    return ggml_view_2d(ctx, tensor, tensor->ne[0], col_count, tensor->nb[1], offset);
}

ggml_tensor * broadcast_bias_3d(ggml_context * ctx, ggml_tensor * bias, ggml_tensor * target) {
    ggml_tensor * bias_3d = ggml_reshape_3d(ctx, bias, 1, bias->ne[0], 1);
    return ggml_repeat(ctx, bias_3d, target);
}

ggml_tensor * slice_3d(
    ggml_context * ctx,
    ggml_tensor * tensor,
    const int64_t ne0,
    const int64_t ne1,
    const int64_t ne2,
    const size_t offset) {
    ggml_tensor * view = ggml_view_3d(ctx, tensor, ne0, ne1, ne2, tensor->nb[1], tensor->nb[2], offset);
    return ggml_cont_3d(ctx, view, ne0, ne1, ne2);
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

ggml_tensor * depthwise_conv_1d_f32(
    ggml_context * ctx,
    ggml_tensor * kernel,
    ggml_tensor * inp,
    const int stride,
    const int padding,
    const int dilation) {
    const int64_t channels = kernel->ne[2];
    if (channels != inp->ne[1] || kernel->ne[1] != 1 || inp->ne[2] != 1) {
        throw Error("depthwise_conv_1d_f32 expects kernel=(kw,1,channels) and inp=(time,channels,1)");
    }
    const int64_t kernel_width = kernel->ne[0];
    const int64_t time = inp->ne[0];
    const int64_t out_time = (time + 2 * padding - dilation * (kernel_width - 1) - 1) / stride + 1;
    if (out_time <= 0) {
        throw Error("depthwise_conv_1d_f32 output time would be non-positive");
    }
    std::vector<ggml_tensor *> cols;
    cols.reserve(static_cast<size_t>(channels));
    for (int64_t channel = 0; channel < channels; ++channel) {
        ggml_tensor * kernel_channel = slice_3d(ctx, kernel, kernel_width, 1, 1, static_cast<size_t>(channel) * kernel->nb[2]);
        ggml_tensor * input_channel = slice_3d(ctx, inp, time, 1, 1, static_cast<size_t>(channel) * inp->nb[1]);
        ggml_tensor * conv = conv_1d_f32(ctx, kernel_channel, input_channel, stride, padding, dilation);
        cols.push_back(ggml_cont_2d(ctx, ggml_reshape_2d(ctx, conv, out_time, 1), out_time, 1));
    }
    ggml_tensor * out = cols[0];
    for (int64_t channel = 1; channel < channels; ++channel) {
        out = ggml_concat(ctx, out, cols[static_cast<size_t>(channel)], 1);
    }
    return ggml_reshape_3d(ctx, out, out_time, channels, 1);
}

ggml_tensor * activation_filter_diagonal_kernel(
    ggml_context * ctx,
    ggml_tensor * filter,
    const int64_t channels,
    const std::string & label) {
    const int64_t kernel_width = filter->ne[0];
    int64_t filter_channels = filter->ne[2];
    if (filter->ne[1] == 1 && filter->ne[2] == 1) {
        filter = ggml_reshape_3d(ctx, filter, kernel_width, 1, 1);
        filter_channels = 1;
    }
    if (filter->ne[1] != 1 || (filter_channels != 1 && filter_channels != channels)) {
        throw Error(label + " filter must be (kernel_width,1,1) or (kernel_width,1,channels)");
    }
    std::vector<ggml_tensor *> slices;
    slices.reserve(static_cast<size_t>(kernel_width));
    for (int64_t k = 0; k < kernel_width; ++k) {
        ggml_tensor * channel_filter = nullptr;
        if (filter_channels == 1) {
            ggml_tensor * scalar = ggml_view_1d(ctx, filter, 1, static_cast<size_t>(k) * ggml_element_size(filter));
            channel_filter = ggml_reshape_1d(ctx, ggml_repeat_4d(ctx, scalar, channels, 1, 1, 1), channels);
        } else {
            ggml_tensor * view = ggml_view_2d(
                ctx,
                filter,
                1,
                channels,
                filter->nb[2],
                static_cast<size_t>(k) * ggml_element_size(filter));
            channel_filter = ggml_cont_1d(ctx, view, channels);
        }
        slices.push_back(ggml_reshape_3d(ctx, ggml_diag(ctx, channel_filter), channels, channels, 1));
    }
    ggml_tensor * stacked = slices[0];
    for (int64_t k = 1; k < kernel_width; ++k) {
        stacked = ggml_concat(ctx, stacked, slices[static_cast<size_t>(k)], 2);
    }
    return ggml_cont_3d(ctx, ggml_permute(ctx, stacked, 1, 2, 0, 3), kernel_width, channels, channels);
}

ggml_tensor * activation_filter_depthwise_kernel(
    ggml_context * ctx,
    ggml_tensor * filter,
    const int64_t channels,
    const std::string & label) {
    const int64_t kernel_width = filter->ne[0];
    int64_t filter_channels = filter->ne[2];
    if (filter->ne[1] == 1 && filter->ne[2] == 1) {
        filter = ggml_reshape_3d(ctx, filter, kernel_width, 1, 1);
        filter_channels = 1;
    }
    if (filter->ne[1] != 1 || (filter_channels != 1 && filter_channels != channels)) {
        throw Error(label + " filter must be (kernel_width,1,1) or (kernel_width,1,channels)");
    }
    if (filter_channels == channels) {
        return filter;
    }
    return ggml_repeat_4d(ctx, filter, kernel_width, 1, channels, 1);
}

ggml_tensor * replicate_pad_time_3d(
    ggml_context * ctx,
    ggml_tensor * inp,
    const int64_t frames,
    const int64_t channels,
    const int64_t left_pad,
    const int64_t right_pad) {
    ggml_tensor * cur = inp;
    if (left_pad > 0) {
        ggml_tensor * first = ggml_view_3d(ctx, cur, 1, channels, 1, cur->nb[1], cur->nb[2], 0);
        ggml_tensor * left = ggml_repeat_4d(ctx, first, left_pad, channels, 1, 1);
        cur = ggml_concat(ctx, left, cur, 0);
    }
    if (right_pad > 0) {
        ggml_tensor * last = ggml_view_3d(
            ctx,
            cur,
            1,
            channels,
            1,
            cur->nb[1],
            cur->nb[2],
            static_cast<size_t>(left_pad + frames - 1) * cur->nb[0]);
        ggml_tensor * right = ggml_repeat_4d(ctx, last, right_pad, channels, 1, 1);
        cur = ggml_concat(ctx, cur, right, 0);
    }
    return cur;
}

ggml_tensor * snake_beta_2d(
    ggml_context * ctx,
    ggml_tensor * values,
    ggml_tensor * alpha_weight,
    ggml_tensor * beta_weight) {
    ggml_tensor * alpha = ggml_exp(ctx, ggml_reshape_2d(ctx, alpha_weight, alpha_weight->ne[0], 1));
    ggml_tensor * beta = ggml_exp(ctx, ggml_reshape_2d(ctx, beta_weight, beta_weight->ne[0], 1));
    alpha = ggml_repeat(ctx, alpha, values);
    beta = ggml_repeat(ctx, beta, values);
    ggml_tensor * wave = ggml_sin(ctx, ggml_mul(ctx, values, alpha));
    ggml_tensor * periodic = ggml_div(ctx, ggml_sqr(ctx, wave), ggml_scale_bias(ctx, beta, 1.0f, 1e-9f));
    return ggml_add(ctx, values, periodic);
}

std::vector<float> source_to_ggml_2d(
    const std::vector<float> & source,
    const int64_t rows,
    const int64_t cols) {
    if (rows <= 0 || cols <= 0) {
        throw Error("source_to_ggml_2d requires positive rows and cols");
    }
    if (source.size() != static_cast<size_t>(rows) * static_cast<size_t>(cols)) {
        throw Error("source_to_ggml_2d source size mismatch");
    }
    // Source-order row-major `(rows, cols)` is the same flat memory layout as
    // GGML-order `(ne0=cols, ne1=rows)`.
    return source;
}

std::vector<float> ggml_to_source_2d(
    const std::vector<float> & ggml_values,
    const int64_t ne0,
    const int64_t ne1) {
    if (ne0 <= 0 || ne1 <= 0) {
        throw Error("ggml_to_source_2d requires positive dimensions");
    }
    if (ggml_values.size() != static_cast<size_t>(ne0) * static_cast<size_t>(ne1)) {
        throw Error("ggml_to_source_2d value size mismatch");
    }
    // GGML-order `(ne0, ne1)` has the same flat layout as source-order
    // row-major `(rows=ne1, cols=ne0)` for these 2-D runtime buffers.
    return ggml_values;
}

struct LinearTensors {
    ggml_tensor * weight = nullptr;
    ggml_tensor * bias = nullptr;
};

struct LstmLayerTensors {
    ggml_tensor * weight_ih = nullptr;
    ggml_tensor * weight_hh = nullptr;
    ggml_tensor * bias_ih = nullptr;
    ggml_tensor * bias_hh = nullptr;
};

struct DecoderInputTensors {
    ggml_tensor * post_proj_weight = nullptr;
    ggml_tensor * post_proj_bias = nullptr;
    LinearTensors mi0;
    std::vector<LstmLayerTensors> lstm_layers;
    LinearTensors mi2;
};

struct Activation1dTensors {
    ggml_tensor * upsample_filter = nullptr;
    ggml_tensor * alpha = nullptr;
    ggml_tensor * beta = nullptr;
    ggml_tensor * downsample_filter = nullptr;
};

struct Conv1dTensors {
    ggml_tensor * weight = nullptr;
    ggml_tensor * bias = nullptr;
};

struct AmpBlock1Tensors {
    std::vector<Conv1dTensors> convs1;
    std::vector<Conv1dTensors> convs2;
    std::vector<Activation1dTensors> activations;
};

struct VocoderTailGraphOwner {
    std::vector<uint8_t> mem;
    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_gallocr_t allocr = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * waveform = nullptr;
    int64_t frames = 0;
    int64_t channels = 0;

    VocoderTailGraphOwner() = default;
    VocoderTailGraphOwner(const VocoderTailGraphOwner &) = delete;
    VocoderTailGraphOwner & operator=(const VocoderTailGraphOwner &) = delete;
    ~VocoderTailGraphOwner() {
        if (allocr != nullptr) {
            ggml_gallocr_free(allocr);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

struct VocoderUpsampleResblockStageOwner {
    std::vector<uint8_t> mem;
    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_gallocr_t allocr = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * output = nullptr;
    int stage_index = 0;
    int64_t input_frames = 0;
    int64_t output_frames = 0;
    int64_t in_channels = 0;
    int64_t out_channels = 0;

    VocoderUpsampleResblockStageOwner() = default;
    VocoderUpsampleResblockStageOwner(const VocoderUpsampleResblockStageOwner &) = delete;
    VocoderUpsampleResblockStageOwner & operator=(const VocoderUpsampleResblockStageOwner &) = delete;
    ~VocoderUpsampleResblockStageOwner() {
        if (allocr != nullptr) {
            ggml_gallocr_free(allocr);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

struct VocoderUpsampleGraphOwner {
    std::vector<uint8_t> mem;
    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_gallocr_t allocr = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * output = nullptr;
    int stage_index = 0;
    int64_t input_frames = 0;
    int64_t output_frames = 0;
    int64_t in_channels = 0;
    int64_t out_channels = 0;

    VocoderUpsampleGraphOwner() = default;
    VocoderUpsampleGraphOwner(const VocoderUpsampleGraphOwner &) = delete;
    VocoderUpsampleGraphOwner & operator=(const VocoderUpsampleGraphOwner &) = delete;
    ~VocoderUpsampleGraphOwner() {
        if (allocr != nullptr) {
            ggml_gallocr_free(allocr);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

struct VocoderAmpBlockGraphOwner {
    std::vector<uint8_t> mem;
    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_gallocr_t allocr = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * output = nullptr;
    int stage_index = 0;
    int kernel_index = 0;
    int block_index = 0;
    int64_t frames = 0;
    int64_t channels = 0;

    VocoderAmpBlockGraphOwner() = default;
    VocoderAmpBlockGraphOwner(const VocoderAmpBlockGraphOwner &) = delete;
    VocoderAmpBlockGraphOwner & operator=(const VocoderAmpBlockGraphOwner &) = delete;
    ~VocoderAmpBlockGraphOwner() {
        if (allocr != nullptr) {
            ggml_gallocr_free(allocr);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

struct VocoderConvPreGraphOwner {
    std::vector<uint8_t> mem;
    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_gallocr_t allocr = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * hidden = nullptr;
    int64_t frames = 0;
    int64_t latent_dim = 0;
    int64_t out_channels = 0;

    VocoderConvPreGraphOwner() = default;
    VocoderConvPreGraphOwner(const VocoderConvPreGraphOwner &) = delete;
    VocoderConvPreGraphOwner & operator=(const VocoderConvPreGraphOwner &) = delete;
    ~VocoderConvPreGraphOwner() {
        if (allocr != nullptr) {
            ggml_gallocr_free(allocr);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

struct VocoderWindowGraphOwner {
    std::vector<uint8_t> mem;
    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_gallocr_t allocr = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * waveform = nullptr;
    int64_t frames = 0;
    int64_t latent_dim = 0;
    int64_t output_samples = 0;

    VocoderWindowGraphOwner() = default;
    VocoderWindowGraphOwner(const VocoderWindowGraphOwner &) = delete;
    VocoderWindowGraphOwner & operator=(const VocoderWindowGraphOwner &) = delete;
    ~VocoderWindowGraphOwner() {
        if (allocr != nullptr) {
            ggml_gallocr_free(allocr);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

struct VocoderDecoderInputStepOwner {
    std::vector<uint8_t> mem;
    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_gallocr_t allocr = nullptr;
    ggml_tensor * latent = nullptr;
    ggml_tensor * hidden = nullptr;
    ggml_tensor * cell = nullptr;
    ggml_tensor * decoder_input = nullptr;
    ggml_tensor * next_hidden = nullptr;
    ggml_tensor * next_cell = nullptr;
    int64_t latent_dim = 0;
    int64_t hidden_dim = 0;
    int64_t layer_count = 0;

    VocoderDecoderInputStepOwner() = default;
    VocoderDecoderInputStepOwner(const VocoderDecoderInputStepOwner &) = delete;
    VocoderDecoderInputStepOwner & operator=(const VocoderDecoderInputStepOwner &) = delete;
    ~VocoderDecoderInputStepOwner() {
        if (allocr != nullptr) {
            ggml_gallocr_free(allocr);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

struct PromptEncoderMiPreProjStepOwner {
    std::vector<uint8_t> mem;
    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_gallocr_t allocr = nullptr;
    ggml_tensor * encoded = nullptr;
    ggml_tensor * hidden = nullptr;
    ggml_tensor * cell = nullptr;
    ggml_tensor * distribution = nullptr;
    ggml_tensor * next_hidden = nullptr;
    ggml_tensor * next_cell = nullptr;
    int64_t latent_dim = 0;
    int64_t distribution_dim = 0;
    int64_t hidden_dim = 0;
    int64_t layer_count = 0;

    PromptEncoderMiPreProjStepOwner() = default;
    PromptEncoderMiPreProjStepOwner(const PromptEncoderMiPreProjStepOwner &) = delete;
    PromptEncoderMiPreProjStepOwner & operator=(const PromptEncoderMiPreProjStepOwner &) = delete;
    ~PromptEncoderMiPreProjStepOwner() {
        if (allocr != nullptr) {
            ggml_gallocr_free(allocr);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

struct VocoderDecodeOwnerCache {
    ggml_backend_t backend = nullptr;
    std::unique_ptr<VocoderDecoderInputStepOwner> decoder_input;
    std::unique_ptr<VocoderWindowGraphOwner> window;
    std::unique_ptr<VocoderConvPreGraphOwner> conv_pre;
    std::vector<std::unique_ptr<VocoderUpsampleResblockStageOwner>> stages;
    std::vector<std::unique_ptr<VocoderUpsampleGraphOwner>> split_upsamples;
    std::vector<std::vector<std::unique_ptr<VocoderAmpBlockGraphOwner>>> split_amp_blocks;
    std::unique_ptr<VocoderTailGraphOwner> tail;
};

class ScopedTrace {
public:
    ScopedTrace(
        const std::function<void(const TraceEvent &)> * trace,
        std::string phase,
        std::string name)
        : trace_(trace),
          phase_(std::move(phase)),
          name_(std::move(name)),
          start_(std::chrono::steady_clock::now()) {
        emit(TraceEventKind::StageBegin, 0.0);
    }

    ScopedTrace(const ScopedTrace &) = delete;
    ScopedTrace & operator=(const ScopedTrace &) = delete;

    ~ScopedTrace() {
        const auto end = std::chrono::steady_clock::now();
        const double seconds =
            std::chrono::duration<double>(end - start_).count();
        emit(TraceEventKind::StageEnd, seconds);
    }

private:
    void emit(const TraceEventKind kind, const double seconds) const {
        if (trace_ == nullptr || !*trace_) {
            return;
        }
        TraceEvent event;
        event.kind = kind;
        event.phase = phase_;
        event.name = name_;
        event.seconds = seconds;
        try {
            (*trace_)(event);
        } catch (...) {
        }
    }

    const std::function<void(const TraceEvent &)> * trace_ = nullptr;
    std::string phase_;
    std::string name_;
    std::chrono::steady_clock::time_point start_;
};

DecoderInputTensors require_decoder_input_tensors(const DotsTtsSpec & spec, DotsTtsLoadedModel & model) {
    const int64_t latent_dim = spec.vocoder.latent_dim;
    const int64_t hidden_dim = latent_dim * 4;
    DecoderInputTensors tensors;
    tensors.post_proj_weight = model.require_tensor("vocoder.post_proj.weight");
    tensors.post_proj_bias = model.require_tensor("vocoder.post_proj.bias");
    tensors.mi0 = {
        model.require_tensor("vocoder.dec_mi_layer.0.weight"),
        model.require_tensor("vocoder.dec_mi_layer.0.bias"),
    };
    tensors.mi2 = {
        model.require_tensor("vocoder.dec_mi_layer.2.weight"),
        model.require_tensor("vocoder.dec_mi_layer.2.bias"),
    };
    validate_ne("vocoder.post_proj.weight", tensor_ne(tensors.post_proj_weight), {1, latent_dim, latent_dim, 1});
    validate_ne("vocoder.post_proj.bias", tensor_ne(tensors.post_proj_bias), {latent_dim, 1, 1, 1});
    validate_ne("vocoder.dec_mi_layer.0.weight", tensor_ne(tensors.mi0.weight), {latent_dim, hidden_dim, 1, 1});
    validate_ne("vocoder.dec_mi_layer.0.bias", tensor_ne(tensors.mi0.bias), {hidden_dim, 1, 1, 1});
    validate_ne("vocoder.dec_mi_layer.2.weight", tensor_ne(tensors.mi2.weight), {hidden_dim, latent_dim, 1, 1});
    validate_ne("vocoder.dec_mi_layer.2.bias", tensor_ne(tensors.mi2.bias), {latent_dim, 1, 1, 1});

    tensors.lstm_layers.reserve(static_cast<size_t>(spec.vocoder.mi_num_layers));
    for (int i = 0; i < spec.vocoder.mi_num_layers; ++i) {
        const std::string prefix = "vocoder.dec_mi_layer.1.lstm.";
        LstmLayerTensors layer{
            model.require_tensor(prefix + "weight_ih_l" + std::to_string(i)),
            model.require_tensor(prefix + "weight_hh_l" + std::to_string(i)),
            model.require_tensor(prefix + "bias_ih_l" + std::to_string(i)),
            model.require_tensor(prefix + "bias_hh_l" + std::to_string(i)),
        };
        validate_ne(prefix + "weight_ih_l" + std::to_string(i), tensor_ne(layer.weight_ih), {hidden_dim, hidden_dim * 4, 1, 1});
        validate_ne(prefix + "weight_hh_l" + std::to_string(i), tensor_ne(layer.weight_hh), {hidden_dim, hidden_dim * 4, 1, 1});
        validate_ne(prefix + "bias_ih_l" + std::to_string(i), tensor_ne(layer.bias_ih), {hidden_dim * 4, 1, 1, 1});
        validate_ne(prefix + "bias_hh_l" + std::to_string(i), tensor_ne(layer.bias_hh), {hidden_dim * 4, 1, 1, 1});
        tensors.lstm_layers.push_back(layer);
    }
    return tensors;
}

DecoderInputTensors require_encoder_mi_pre_proj_tensors(const DotsTtsSpec & spec, DotsTtsLoadedModel & model) {
    const int64_t latent_dim = spec.vocoder.latent_dim;
    const int64_t hidden_dim = latent_dim * 4;
    const int64_t distribution_dim = latent_dim * 2;
    DecoderInputTensors tensors;
    tensors.post_proj_weight = model.require_tensor("vocoder.pre_proj.weight");
    tensors.post_proj_bias = model.require_tensor("vocoder.pre_proj.bias");
    tensors.mi0 = {
        model.require_tensor("vocoder.enc_mi_layer.0.weight"),
        model.require_tensor("vocoder.enc_mi_layer.0.bias"),
    };
    tensors.mi2 = {
        model.require_tensor("vocoder.enc_mi_layer.2.weight"),
        model.require_tensor("vocoder.enc_mi_layer.2.bias"),
    };
    validate_ne("vocoder.pre_proj.weight", tensor_ne(tensors.post_proj_weight), {1, latent_dim, distribution_dim, 1});
    validate_ne("vocoder.pre_proj.bias", tensor_ne(tensors.post_proj_bias), {distribution_dim, 1, 1, 1});
    validate_ne("vocoder.enc_mi_layer.0.weight", tensor_ne(tensors.mi0.weight), {latent_dim, hidden_dim, 1, 1});
    validate_ne("vocoder.enc_mi_layer.0.bias", tensor_ne(tensors.mi0.bias), {hidden_dim, 1, 1, 1});
    validate_ne("vocoder.enc_mi_layer.2.weight", tensor_ne(tensors.mi2.weight), {hidden_dim, latent_dim, 1, 1});
    validate_ne("vocoder.enc_mi_layer.2.bias", tensor_ne(tensors.mi2.bias), {latent_dim, 1, 1, 1});

    tensors.lstm_layers.reserve(static_cast<size_t>(spec.vocoder.mi_num_layers));
    for (int i = 0; i < spec.vocoder.mi_num_layers; ++i) {
        const std::string prefix = "vocoder.enc_mi_layer.1.lstm.";
        LstmLayerTensors layer{
            model.require_tensor(prefix + "weight_ih_l" + std::to_string(i)),
            model.require_tensor(prefix + "weight_hh_l" + std::to_string(i)),
            model.require_tensor(prefix + "bias_ih_l" + std::to_string(i)),
            model.require_tensor(prefix + "bias_hh_l" + std::to_string(i)),
        };
        validate_ne(prefix + "weight_ih_l" + std::to_string(i), tensor_ne(layer.weight_ih), {hidden_dim, hidden_dim * 4, 1, 1});
        validate_ne(prefix + "weight_hh_l" + std::to_string(i), tensor_ne(layer.weight_hh), {hidden_dim, hidden_dim * 4, 1, 1});
        validate_ne(prefix + "bias_ih_l" + std::to_string(i), tensor_ne(layer.bias_ih), {hidden_dim * 4, 1, 1, 1});
        validate_ne(prefix + "bias_hh_l" + std::to_string(i), tensor_ne(layer.bias_hh), {hidden_dim * 4, 1, 1, 1});
        tensors.lstm_layers.push_back(layer);
    }
    return tensors;
}

Activation1dTensors require_activation_tensors(
    DotsTtsLoadedModel & model,
    const std::string & prefix,
    const int64_t channels) {
    Activation1dTensors tensors{
        model.require_tensor(prefix + ".upsample.filter"),
        model.require_tensor(prefix + ".act.alpha"),
        model.require_tensor(prefix + ".act.beta"),
        model.require_tensor(prefix + ".downsample.lowpass.filter"),
    };
    validate_ne(prefix + ".act.alpha", tensor_ne(tensors.alpha), {channels, 1, 1, 1});
    validate_ne(prefix + ".act.beta", tensor_ne(tensors.beta), {channels, 1, 1, 1});
    if (tensors.upsample_filter->ne[1] != 1 ||
        (tensors.upsample_filter->ne[2] != 1 && tensors.upsample_filter->ne[2] != channels)) {
        throw Error(prefix + ".upsample.filter must be (kernel_width,1,1) or (kernel_width,1,channels)");
    }
    if (tensors.downsample_filter->ne[1] != 1 ||
        (tensors.downsample_filter->ne[2] != 1 && tensors.downsample_filter->ne[2] != channels)) {
        throw Error(prefix + ".downsample.lowpass.filter must be (kernel_width,1,1) or (kernel_width,1,channels)");
    }
    return tensors;
}

Activation1dTensors require_resblock_activation_tensors(
    DotsTtsLoadedModel & model,
    const int block_index,
    const int activation_index,
    const int64_t channels) {
    const std::string prefix =
        "vocoder.decoder.resblocks." + std::to_string(block_index) +
        ".act." + std::to_string(activation_index);
    Activation1dTensors tensors{
        model.require_tensor(prefix + ".up.filter"),
        model.require_tensor(prefix + ".alpha"),
        model.require_tensor(prefix + ".beta"),
        model.require_tensor(prefix + ".down.filter"),
    };
    validate_ne(prefix + ".alpha", tensor_ne(tensors.alpha), {channels, 1, 1, 1});
    validate_ne(prefix + ".beta", tensor_ne(tensors.beta), {channels, 1, 1, 1});
    if (tensors.upsample_filter->ne[1] != 1 ||
        (tensors.upsample_filter->ne[2] != 1 && tensors.upsample_filter->ne[2] != channels)) {
        throw Error(prefix + ".up.filter must be (kernel_width,1,1) or (kernel_width,1,channels)");
    }
    if (tensors.downsample_filter->ne[1] != 1 ||
        (tensors.downsample_filter->ne[2] != 1 && tensors.downsample_filter->ne[2] != channels)) {
        throw Error(prefix + ".down.filter must be (kernel_width,1,1) or (kernel_width,1,channels)");
    }
    return tensors;
}

Conv1dTensors require_conv1d_tensors(
    DotsTtsLoadedModel & model,
    const std::string & prefix,
    const int64_t channels,
    const int64_t kernel_width) {
    Conv1dTensors tensors{
        model.require_tensor(prefix + ".weight"),
        model.require_tensor(prefix + ".bias"),
    };
    validate_ne(prefix + ".weight", tensor_ne(tensors.weight), {kernel_width, channels, channels, 1});
    validate_ne(prefix + ".bias", tensor_ne(tensors.bias), {channels, 1, 1, 1});
    return tensors;
}

AmpBlock1Tensors require_amp_block1_tensors(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int block_index,
    const int kernel_index,
    const int64_t channels) {
    if (block_index < 0) {
        throw Error("vocoder AMPBlock1 block_index must be non-negative");
    }
    if (kernel_index < 0 || kernel_index >= static_cast<int>(spec.vocoder.resblock_kernel_sizes.size())) {
        throw Error("vocoder AMPBlock1 kernel_index is outside metadata kernel count");
    }
    const int64_t kernel_width = spec.vocoder.resblock_kernel_sizes[static_cast<size_t>(kernel_index)];
    AmpBlock1Tensors tensors;
    tensors.convs1.reserve(3);
    tensors.convs2.reserve(3);
    tensors.activations.reserve(6);
    const std::string prefix = "vocoder.decoder.resblocks." + std::to_string(block_index);
    for (int i = 0; i < 3; ++i) {
        tensors.convs1.push_back(require_conv1d_tensors(model, prefix + ".convs1." + std::to_string(i), channels, kernel_width));
        tensors.convs2.push_back(require_conv1d_tensors(model, prefix + ".convs2." + std::to_string(i), channels, kernel_width));
    }
    for (int i = 0; i < 6; ++i) {
        tensors.activations.push_back(require_resblock_activation_tensors(model, block_index, i, channels));
    }
    return tensors;
}

ggml_tensor * lstm_linear(
    ggml_context * ctx,
    ggml_tensor * x,
    const LstmLayerTensors & weights,
    const bool recurrent) {
    ggml_tensor * weight = recurrent ? weights.weight_hh : weights.weight_ih;
    ggml_tensor * bias = recurrent ? weights.bias_hh : weights.bias_ih;
    ggml_tensor * out = ggml_mul_mat(ctx, weight, x);
    return ggml_add(ctx, out, ggml_reshape_2d(ctx, bias, bias->ne[0], 1));
}

struct LstmCellOutput {
    ggml_tensor * next_hidden = nullptr;
    ggml_tensor * next_cell = nullptr;
};

LstmCellOutput lstm_cell_update(
    ggml_context * ctx,
    ggml_tensor * x,
    ggml_tensor * hidden,
    ggml_tensor * cell,
    const LstmLayerTensors & weights) {
    const int64_t hidden_dim = x->ne[0];
    ggml_tensor * gates = ggml_add(ctx, lstm_linear(ctx, x, weights, false), lstm_linear(ctx, hidden, weights, true));
    ggml_tensor * input_gate = ggml_sigmoid(ctx, slice_2d_rows(ctx, gates, 0, hidden_dim));
    ggml_tensor * forget_gate = ggml_sigmoid(ctx, slice_2d_rows(ctx, gates, hidden_dim, hidden_dim));
    ggml_tensor * cell_gate = ggml_tanh(ctx, slice_2d_rows(ctx, gates, hidden_dim * 2, hidden_dim));
    ggml_tensor * output_gate = ggml_sigmoid(ctx, slice_2d_rows(ctx, gates, hidden_dim * 3, hidden_dim));
    ggml_tensor * next_cell = ggml_add(ctx, ggml_mul(ctx, forget_gate, cell), ggml_mul(ctx, input_gate, cell_gate));
    ggml_tensor * next_hidden = ggml_mul(ctx, output_gate, ggml_tanh(ctx, next_cell));
    return {next_hidden, next_cell};
}

struct LstmStreamOutput {
    ggml_tensor * output = nullptr;
    ggml_tensor * next_hidden_state = nullptr;
    ggml_tensor * next_cell_state = nullptr;
};

LstmStreamOutput lstm_stream_step(
    ggml_context * ctx,
    ggml_tensor * x,
    ggml_tensor * hidden_state,
    ggml_tensor * cell_state,
    const std::vector<LstmLayerTensors> & layers) {
    if (layers.empty()) {
        throw Error("vocoder LSTM stream requires at least one layer");
    }
    ggml_tensor * cur = x;
    std::vector<ggml_tensor *> hidden_cols;
    std::vector<ggml_tensor *> cell_cols;
    hidden_cols.reserve(layers.size());
    cell_cols.reserve(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) {
        ggml_tensor * hidden = slice_2d_cols(ctx, hidden_state, static_cast<int64_t>(i), 1);
        ggml_tensor * cell = slice_2d_cols(ctx, cell_state, static_cast<int64_t>(i), 1);
        LstmCellOutput out = lstm_cell_update(ctx, cur, hidden, cell, layers[i]);
        cur = out.next_hidden;
        hidden_cols.push_back(out.next_hidden);
        cell_cols.push_back(out.next_cell);
    }
    ggml_tensor * next_hidden_state = hidden_cols[0];
    ggml_tensor * next_cell_state = cell_cols[0];
    for (size_t i = 1; i < layers.size(); ++i) {
        next_hidden_state = ggml_concat(ctx, next_hidden_state, hidden_cols[i], 1);
        next_cell_state = ggml_concat(ctx, next_cell_state, cell_cols[i], 1);
    }
    return {ggml_add(ctx, cur, x), next_hidden_state, next_cell_state};
}

ggml_tensor * post_proj_2d(ggml_context * ctx, ggml_tensor * latents, const DecoderInputTensors & tensors) {
    const int64_t frames = latents->ne[1];
    const int64_t latent_dim = latents->ne[0];
    ggml_tensor * time_channels = ggml_cont_2d(ctx, ggml_transpose(ctx, latents), frames, latent_dim);
    ggml_tensor * conv_input = ggml_reshape_3d(ctx, time_channels, frames, latent_dim, 1);
    ggml_tensor * cur = conv_1d_f32(ctx, tensors.post_proj_weight, conv_input, 1, 0, 1);
    cur = ggml_add(ctx, cur, broadcast_bias_3d(ctx, tensors.post_proj_bias, cur));
    return ggml_cont_2d(ctx, ggml_permute(ctx, cur, 1, 0, 2, 3), latent_dim, frames);
}

ggml_tensor * activation_upsample_2d(
    ggml_context * ctx,
    ggml_tensor * values,
    const Activation1dTensors & tensors,
    const int stride = 2) {
    const int64_t channels = values->ne[0];
    const int64_t frames = values->ne[1];
    const int64_t kernel_width = tensors.upsample_filter->ne[0];
    const int64_t raw_output_frames = (frames - 1) * stride + kernel_width;
    const int64_t output_frames = raw_output_frames - (kernel_width - stride);
    ggml_tensor * kernel = activation_filter_diagonal_kernel(ctx, tensors.upsample_filter, channels, "activation upsample");
    ggml_tensor * conv_input = ggml_cont_2d(ctx, ggml_transpose(ctx, values), frames, channels);
    ggml_tensor * cur = ggml_conv_transpose_1d(ctx, kernel, conv_input, stride, 0, 1);
    validate_ne("vocoder.activation.upsample.raw", tensor_ne(cur), {raw_output_frames, channels, 1, 1});
    cur = ggml_scale(ctx, ggml_reshape_2d(ctx, cur, raw_output_frames, channels), static_cast<float>(stride));
    cur = ggml_view_2d(ctx, cur, output_frames, channels, cur->nb[1], 0);
    return ggml_cont_2d(ctx, ggml_transpose(ctx, cur), channels, output_frames);
}

ggml_tensor * activation_downsample_2d(
    ggml_context * ctx,
    ggml_tensor * values,
    const Activation1dTensors & tensors,
    const bool causal,
    const int stride,
    const bool use_native_depthwise) {
    const int64_t channels = values->ne[0];
    const int64_t frames = values->ne[1];
    const int64_t kernel_width = tensors.downsample_filter->ne[0];
    const int64_t left_pad = causal ? kernel_width - 1 : kernel_width / 2 - (kernel_width % 2 == 0 ? 1 : 0);
    const int64_t right_pad = causal ? 0 : kernel_width / 2;
    const int64_t padded_frames = frames + left_pad + right_pad;
    const int64_t output_frames = (padded_frames - kernel_width) / stride + 1;
    ggml_tensor * time_channels = ggml_cont_2d(ctx, ggml_transpose(ctx, values), frames, channels);
    ggml_tensor * conv_input = ggml_reshape_3d(ctx, time_channels, frames, channels, 1);
    conv_input = replicate_pad_time_3d(ctx, conv_input, frames, channels, left_pad, right_pad);
    ggml_tensor * cur = nullptr;
    if (use_native_depthwise) {
        ggml_tensor * kernel = activation_filter_depthwise_kernel(ctx, tensors.downsample_filter, channels, "activation downsample");
        cur = ggml_conv_1d_dw(ctx, kernel, conv_input, stride, 0, 1);
    } else {
        ggml_tensor * kernel = activation_filter_diagonal_kernel(ctx, tensors.downsample_filter, channels, "activation downsample");
        cur = conv_1d_f32(ctx, kernel, conv_input, stride, 0, 1);
    }
    validate_ne("vocoder.activation.downsample.conv", tensor_ne(cur), {output_frames, channels, 1, 1});
    return ggml_cont_2d(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, cur, output_frames, channels)), channels, output_frames);
}

ggml_tensor * activation_1d_2d(
    ggml_context * ctx,
    ggml_tensor * values,
    const Activation1dTensors & tensors,
    const bool causal,
    const bool use_native_depthwise) {
    ggml_tensor * cur = activation_upsample_2d(ctx, values, tensors, 2);
    cur = snake_beta_2d(ctx, cur, tensors.alpha, tensors.beta);
    return activation_downsample_2d(ctx, cur, tensors, causal, 2, use_native_depthwise);
}

ggml_tensor * causal_conv_1d_2d(
    ggml_context * ctx,
    ggml_tensor * values,
    const Conv1dTensors & tensors,
    const int dilation,
    const bool causal) {
    const int64_t channels = values->ne[0];
    const int64_t frames = values->ne[1];
    const int64_t kernel_width = tensors.weight->ne[0];
    const int64_t out_channels = tensors.weight->ne[2];
    ggml_tensor * time_channels = ggml_cont_2d(ctx, ggml_transpose(ctx, values), frames, channels);
    ggml_tensor * conv_input = ggml_reshape_3d(ctx, time_channels, frames, channels, 1);
    int padding = 0;
    if (causal) {
        conv_input = ggml_pad_ext(ctx, conv_input, dilation * (kernel_width - 1), 0, 0, 0, 0, 0, 0, 0);
    } else {
        padding = dilation * static_cast<int>(kernel_width - 1) / 2;
    }
    ggml_tensor * cur = conv_1d_f32(ctx, tensors.weight, conv_input, 1, padding, dilation);
    cur = ggml_add(ctx, cur, broadcast_bias_3d(ctx, tensors.bias, cur));
    validate_ne("vocoder.causal_conv_1d.conv", tensor_ne(cur), {frames, out_channels, 1, 1});
    return ggml_cont_2d(ctx, ggml_permute(ctx, cur, 1, 0, 2, 3), out_channels, frames);
}

ggml_tensor * conv_post_2d(
    ggml_context * ctx,
    const DotsTtsSpec & spec,
    ggml_tensor * hidden,
    ggml_tensor * weight) {
    const int64_t final_channels = hidden->ne[0];
    const int64_t frames = hidden->ne[1];
    const int64_t kernel = weight->ne[0];
    const int64_t padded_frames = frames + (spec.vocoder.causal ? kernel - 1 : 0);
    ggml_tensor * time_channels = ggml_cont_2d(ctx, ggml_transpose(ctx, hidden), frames, final_channels);
    ggml_tensor * conv_input = ggml_reshape_3d(ctx, time_channels, frames, final_channels, 1);
    int padding = static_cast<int>((kernel - 1) / 2);
    if (spec.vocoder.causal) {
        conv_input = ggml_pad_ext(ctx, conv_input, kernel - 1, 0, 0, 0, 0, 0, 0, 0);
        padding = 0;
        validate_ne("vocoder.decoder.conv_post.padded", tensor_ne(conv_input), {padded_frames, final_channels, 1, 1});
    }
    ggml_tensor * cur = conv_1d_f32(ctx, weight, conv_input, 1, padding, 1);
    validate_ne("vocoder.decoder.conv_post.conv", tensor_ne(cur), {frames, 1, 1, 1});
    return ggml_cont_2d(ctx, ggml_permute(ctx, cur, 1, 0, 2, 3), 1, frames);
}

ggml_tensor * conv1d_s_2d(
    ggml_context * ctx,
    ggml_tensor * values,
    ggml_tensor * weight,
    ggml_tensor * bias,
    const int64_t frames,
    const int64_t out_channels,
    const int stride,
    const int kernel_width,
    const int dilation,
    const bool causal,
    int64_t * out_frames) {
    const int64_t in_channels = values->ne[0];
    const int padding = causal ? 0 : dilation * (kernel_width - 1) / 2;
    const int64_t causal_pad = causal ? static_cast<int64_t>(dilation) * (kernel_width - 1) : 0;
    const int64_t padded_frames = frames + causal_pad;
    int64_t computed_frames =
        (padded_frames + 2 * padding - static_cast<int64_t>(dilation) * (kernel_width - 1) - 1) / stride + 1;
    if (computed_frames <= 0) {
        throw Error("Conv1d_S output frame count would be non-positive");
    }
    ggml_tensor * conv_input_t = ggml_cont_2d(ctx, ggml_transpose(ctx, values), frames, in_channels);
    ggml_tensor * conv_input = ggml_reshape_3d(ctx, conv_input_t, frames, in_channels, 1);
    if (causal_pad > 0) {
        conv_input = ggml_pad_ext(ctx, conv_input, causal_pad, 0, 0, 0, 0, 0, 0, 0);
    }
    ggml_tensor * cur = conv_1d_f32(ctx, weight, conv_input, stride, padding, dilation);
    computed_frames = cur->ne[0];
    cur = ggml_cont_2d(ctx, ggml_permute(ctx, cur, 1, 0, 2, 3), out_channels, computed_frames);
    if (bias != nullptr) {
        cur = ggml_add(ctx, cur, ggml_repeat(ctx, bias, cur));
    }
    if (out_frames != nullptr) {
        *out_frames = computed_frames;
    }
    return cur;
}

ggml_tensor * final_activation_2d(ggml_context * ctx, ggml_tensor * waveform) {
    ggml_tensor * hi = ggml_clamp(ctx, waveform, -1.0f, 1.0f);
    return hi;
}

ggml_tensor * upsample_stage_2d(
    ggml_context * ctx,
    ggml_tensor * hidden,
    ggml_tensor * weight,
    ggml_tensor * bias,
    const int64_t stride,
    const int64_t kernel) {
    const int64_t frames = hidden->ne[1];
    const int64_t in_channels = hidden->ne[0];
    const int64_t out_channels = weight->ne[1];
    const int64_t raw_output_frames = (frames - 1) * stride + kernel;
    const int64_t output_frames = frames * stride;
    ggml_tensor * time_channels = ggml_cont_2d(ctx, ggml_transpose(ctx, hidden), frames, in_channels);
    ggml_tensor * conv_input = ggml_reshape_3d(ctx, time_channels, frames, in_channels, 1);
    ggml_tensor * cur = ggml_conv_transpose_1d(ctx, weight, conv_input, static_cast<int>(stride), 0, 1);
    validate_ne("vocoder.upsample_stage.raw", tensor_ne(cur), {raw_output_frames, out_channels, 1, 1});
    cur = ggml_cont_2d(ctx, ggml_permute(ctx, cur, 1, 0, 2, 3), out_channels, raw_output_frames);
    cur = ggml_add(ctx, cur, ggml_repeat(ctx, bias, cur));
    cur = ggml_view_2d(ctx, cur, out_channels, output_frames, cur->nb[1], 0);
    return ggml_cont_2d(ctx, cur, out_channels, output_frames);
}

ggml_tensor * amp_block1_2d(
    ggml_context * ctx,
    ggml_tensor * hidden,
    const AmpBlock1Tensors & tensors,
    const std::vector<int> & dilations,
    const bool causal,
    const bool use_native_depthwise_activation) {
    if (tensors.convs1.size() != 3 || tensors.convs2.size() != 3 || tensors.activations.size() != 6 || dilations.size() != 3) {
        throw Error("AMPBlock1 expects three convs1, three convs2, six activations, and three dilations");
    }
    ggml_tensor * cur = hidden;
    for (int layer = 0; layer < 3; ++layer) {
        ggml_tensor * residual = cur;
        cur = activation_1d_2d(ctx, cur, tensors.activations[static_cast<size_t>(layer * 2)], causal, use_native_depthwise_activation);
        cur = causal_conv_1d_2d(ctx, cur, tensors.convs1[static_cast<size_t>(layer)], dilations[static_cast<size_t>(layer)], causal);
        cur = activation_1d_2d(ctx, cur, tensors.activations[static_cast<size_t>(layer * 2 + 1)], causal, use_native_depthwise_activation);
        cur = causal_conv_1d_2d(ctx, cur, tensors.convs2[static_cast<size_t>(layer)], 1, causal);
        cur = ggml_add(ctx, cur, residual);
    }
    return cur;
}

std::vector<int> resblock_dilations_for_kernel(const DotsTtsSpec & spec, const int kernel_index) {
    const int group = spec.vocoder.resblock_dilation_group_size;
    if (group <= 0) {
        throw Error("vocoder resblock_dilation_group_size must be positive");
    }
    if (kernel_index < 0 || kernel_index >= static_cast<int>(spec.vocoder.resblock_kernel_sizes.size())) {
        throw Error("vocoder resblock kernel_index is outside metadata kernel count");
    }
    const int offset = kernel_index * group;
    if (offset + group > static_cast<int>(spec.vocoder.resblock_dilation_sizes_flat.size())) {
        throw Error("vocoder resblock_dilation_sizes metadata is shorter than kernel count * group size");
    }
    std::vector<int> out;
    out.reserve(static_cast<size_t>(group));
    for (int i = 0; i < group; ++i) {
        out.push_back(spec.vocoder.resblock_dilation_sizes_flat[static_cast<size_t>(offset + i)]);
    }
    return out;
}

int64_t activation_left_context_from_tensors(const Activation1dTensors & activation) {
    constexpr int64_t ratio = 2;
    const int64_t upsample_kernel = activation.upsample_filter->ne[0];
    const int64_t downsample_kernel = activation.downsample_filter->ne[0];
    if (upsample_kernel <= 0 || downsample_kernel <= 0) {
        throw Error("vocoder activation stream context requires positive filter widths");
    }
    const int64_t total_left = (upsample_kernel - 1) + (downsample_kernel - 1);
    return (total_left + ratio - 1) / ratio;
}

int64_t ampblock_left_context_from_tensors(
    const AmpBlock1Tensors & block,
    const std::vector<int> & dilations) {
    if (block.convs1.size() != 3 || block.convs2.size() != 3 || block.activations.size() != 6 || dilations.size() != 3) {
        throw Error("vocoder AMPBlock1 stream context expects three layers");
    }
    int64_t left_context = 0;
    for (int layer = 0; layer < 3; ++layer) {
        const int64_t k1 = block.convs1[static_cast<size_t>(layer)].weight->ne[0];
        const int64_t k2 = block.convs2[static_cast<size_t>(layer)].weight->ne[0];
        const int64_t dilation = dilations[static_cast<size_t>(layer)];
        left_context += activation_left_context_from_tensors(block.activations[static_cast<size_t>(layer * 2)]);
        left_context += dilation * (k1 - 1);
        left_context += activation_left_context_from_tensors(block.activations[static_cast<size_t>(layer * 2 + 1)]);
        left_context += k2 - 1;
    }
    return left_context;
}

int64_t vocoder_stream_left_context(const DotsTtsSpec & spec, DotsTtsLoadedModel & model) {
    ggml_tensor * conv_pre_weight = model.require_tensor("vocoder.decoder.conv_pre.weight");
    double left_context = static_cast<double>((conv_pre_weight->ne[0] - 1) / 2);
    double current_scale = 1.0;
    const int kernel_count = static_cast<int>(spec.vocoder.resblock_kernel_sizes.size());
    if (kernel_count <= 0) {
        throw Error("vocoder stream context requires resblock kernels");
    }
    for (int stage = 0; stage < static_cast<int>(spec.vocoder.upsample_rates.size()); ++stage) {
        const int64_t stride = spec.vocoder.upsample_rates[static_cast<size_t>(stage)];
        const int64_t kernel = spec.vocoder.upsample_kernel_sizes[static_cast<size_t>(stage)];
        if (stride <= 0 || kernel != 2 * stride) {
            throw Error("vocoder stream context expects causal ConvTranspose1d with kernel_size == 2 * stride");
        }
        left_context += current_scale;
        current_scale /= static_cast<double>(stride);

        const int64_t channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << (stage + 1));
        int64_t stage_context = 0;
        for (int kernel_index = 0; kernel_index < kernel_count; ++kernel_index) {
            const int block_index = stage * kernel_count + kernel_index;
            AmpBlock1Tensors block = require_amp_block1_tensors(spec, model, block_index, kernel_index, channels);
            const std::vector<int> dilations = resblock_dilations_for_kernel(spec, kernel_index);
            stage_context = std::max(stage_context, ampblock_left_context_from_tensors(block, dilations));
        }
        left_context += current_scale * static_cast<double>(stage_context);
    }

    const int64_t final_channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << spec.vocoder.upsample_rates.size());
    Activation1dTensors activation = require_activation_tensors(model, "vocoder.decoder.activation_post", final_channels);
    left_context += current_scale * static_cast<double>(activation_left_context_from_tensors(activation));
    ggml_tensor * conv_post_weight = model.require_tensor("vocoder.decoder.conv_post.weight");
    left_context += current_scale * static_cast<double>(conv_post_weight->ne[0] - 1);
    return static_cast<int64_t>(std::ceil(left_context));
}

int64_t vocoder_stream_lookahead(const DotsTtsSpec &, DotsTtsLoadedModel & model) {
    ggml_tensor * conv_pre_weight = model.require_tensor("vocoder.decoder.conv_pre.weight");
    return (conv_pre_weight->ne[0] - 1) / 2;
}

void require_generated_vocoder_tensor_inventory(const DotsTtsSpec & spec, DotsTtsLoadedModel & model) {
    const int latent_dim = spec.vocoder.latent_dim;
    const int hidden_dim = latent_dim * 4;
    const int lstm_layer_count = spec.vocoder.mi_num_layers;
    if (latent_dim <= 0 || hidden_dim <= 0 || lstm_layer_count <= 0) {
        throw Error("vocoder metadata requires positive latent_dim and mi_num_layers");
    }

    ggml_tensor * post_proj_weight = model.require_tensor("vocoder.post_proj.weight");
    ggml_tensor * post_proj_bias = model.require_tensor("vocoder.post_proj.bias");
    validate_ne("vocoder.post_proj.weight", tensor_ne(post_proj_weight), {1, latent_dim, latent_dim, 1});
    validate_ne("vocoder.post_proj.bias", tensor_ne(post_proj_bias), {latent_dim, 1, 1, 1});

    ggml_tensor * mi0_weight = model.require_tensor("vocoder.dec_mi_layer.0.weight");
    ggml_tensor * mi0_bias = model.require_tensor("vocoder.dec_mi_layer.0.bias");
    ggml_tensor * mi2_weight = model.require_tensor("vocoder.dec_mi_layer.2.weight");
    ggml_tensor * mi2_bias = model.require_tensor("vocoder.dec_mi_layer.2.bias");
    validate_ne("vocoder.dec_mi_layer.0.weight", tensor_ne(mi0_weight), {latent_dim, hidden_dim, 1, 1});
    validate_ne("vocoder.dec_mi_layer.0.bias", tensor_ne(mi0_bias), {hidden_dim, 1, 1, 1});
    validate_ne("vocoder.dec_mi_layer.2.weight", tensor_ne(mi2_weight), {hidden_dim, latent_dim, 1, 1});
    validate_ne("vocoder.dec_mi_layer.2.bias", tensor_ne(mi2_bias), {latent_dim, 1, 1, 1});

    for (int i = 0; i < lstm_layer_count; ++i) {
        const std::string prefix = "vocoder.dec_mi_layer.1.lstm.";
        ggml_tensor * w_ih = model.require_tensor(prefix + "weight_ih_l" + std::to_string(i));
        ggml_tensor * w_hh = model.require_tensor(prefix + "weight_hh_l" + std::to_string(i));
        ggml_tensor * b_ih = model.require_tensor(prefix + "bias_ih_l" + std::to_string(i));
        ggml_tensor * b_hh = model.require_tensor(prefix + "bias_hh_l" + std::to_string(i));
        validate_ne(prefix + "weight_ih_l" + std::to_string(i), tensor_ne(w_ih), {hidden_dim, hidden_dim * 4, 1, 1});
        validate_ne(prefix + "weight_hh_l" + std::to_string(i), tensor_ne(w_hh), {hidden_dim, hidden_dim * 4, 1, 1});
        validate_ne(prefix + "bias_ih_l" + std::to_string(i), tensor_ne(b_ih), {hidden_dim * 4, 1, 1, 1});
        validate_ne(prefix + "bias_hh_l" + std::to_string(i), tensor_ne(b_hh), {hidden_dim * 4, 1, 1, 1});
    }

    ggml_tensor * conv_pre_weight = model.require_tensor("vocoder.decoder.conv_pre.weight");
    ggml_tensor * conv_pre_bias = model.require_tensor("vocoder.decoder.conv_pre.bias");
    validate_ne("vocoder.decoder.conv_pre.weight", tensor_ne(conv_pre_weight), {5, latent_dim, spec.vocoder.upsample_initial_channel, 1});
    validate_ne("vocoder.decoder.conv_pre.bias", tensor_ne(conv_pre_bias), {spec.vocoder.upsample_initial_channel, 1, 1, 1});

    int channels = spec.vocoder.upsample_initial_channel;
    for (size_t stage = 0; stage < spec.vocoder.upsample_rates.size(); ++stage) {
        const int out_channels = channels / 2;
        const int kernel = spec.vocoder.upsample_kernel_sizes.at(stage);
        const std::string prefix = "vocoder.decoder.ups." + std::to_string(stage) + ".0";
        ggml_tensor * weight = model.require_tensor(prefix + ".weight");
        ggml_tensor * bias = model.require_tensor(prefix + ".bias");
        validate_ne(prefix + ".weight", tensor_ne(weight), {kernel, out_channels, channels, 1});
        validate_ne(prefix + ".bias", tensor_ne(bias), {out_channels, 1, 1, 1});
        const int kernel_count = static_cast<int>(spec.vocoder.resblock_kernel_sizes.size());
        if (kernel_count <= 0) {
            throw Error("vocoder resblock_kernel_sizes metadata is empty");
        }
        for (int kernel_index = 0; kernel_index < kernel_count; ++kernel_index) {
            const int block_index = static_cast<int>(stage) * kernel_count + kernel_index;
            (void) require_amp_block1_tensors(spec, model, block_index, kernel_index, out_channels);
        }
        channels = out_channels;
    }

    ggml_tensor * conv_post_weight = model.require_tensor("vocoder.decoder.conv_post.weight");
    validate_ne("vocoder.decoder.conv_post.weight", tensor_ne(conv_post_weight), {7, channels, 1, 1});
    (void) model.require_tensor("vocoder.decoder.activation_post.act.alpha");
    (void) model.require_tensor("vocoder.decoder.activation_post.act.beta");
    (void) model.require_tensor("vocoder.decoder.activation_post.upsample.filter");
    (void) model.require_tensor("vocoder.decoder.activation_post.downsample.lowpass.filter");
}

float latent_frame_energy(const float * frame, const int64_t latent_dim) {
    double sum = 0.0;
    for (int64_t i = 0; i < latent_dim; ++i) {
        const double v = static_cast<double>(frame[i]);
        sum += v * v;
    }
    return static_cast<float>(std::sqrt(sum / static_cast<double>(latent_dim)));
}

std::unique_ptr<VocoderDecoderInputStepOwner> build_vocoder_decoder_input_step_owner(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model) {
    const int64_t latent_dim = spec.vocoder.latent_dim;
    const int64_t hidden_dim = latent_dim * 4;
    const int64_t layer_count = spec.vocoder.mi_num_layers;
    if (latent_dim <= 0 || hidden_dim <= 0 || layer_count <= 0) {
        throw Error("vocoder decoder input owner requires positive latent_dim and layer_count");
    }
    DecoderInputTensors tensors = require_decoder_input_tensors(spec, model);

    std::unique_ptr<VocoderDecoderInputStepOwner> owner(new VocoderDecoderInputStepOwner());
    owner->latent_dim = latent_dim;
    owner->hidden_dim = hidden_dim;
    owner->layer_count = layer_count;
    const size_t mem_size = 256 * 1024 * 1024;
    owner->mem.resize(mem_size);
    ggml_init_params params;
    params.mem_size = owner->mem.size();
    params.mem_buffer = owner->mem.data();
    params.no_alloc = true;
    owner->ctx = ggml_init(params);
    if (owner->ctx == nullptr) {
        throw Error("failed to create vocoder decoder input owner context");
    }
    ggml_context * ctx = owner->ctx;

    ggml_tensor * latent = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent_dim, 1);
    ggml_set_name(latent, "dots.vocoder.decoder_input_step.latent");
    ggml_set_input(latent);
    ggml_tensor * hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_dim, layer_count);
    ggml_set_name(hidden, "dots.vocoder.decoder_input_step.hidden_state");
    ggml_set_input(hidden);
    ggml_tensor * cell = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_dim, layer_count);
    ggml_set_name(cell, "dots.vocoder.decoder_input_step.cell_state");
    ggml_set_input(cell);

    ggml_tensor * cur = post_proj_2d(ctx, latent, tensors);
    cur = linear(ctx, cur, tensors.mi0.weight, tensors.mi0.bias);
    LstmStreamOutput stream = lstm_stream_step(ctx, cur, hidden, cell, tensors.lstm_layers);
    cur = linear(ctx, stream.output, tensors.mi2.weight, tensors.mi2.bias);
    ggml_tensor * decoder_input = ggml_dup(ctx, cur);
    ggml_set_name(decoder_input, "dots.vocoder.decoder_input_step.decoder_input");
    ggml_set_output(decoder_input);
    ggml_tensor * next_hidden = ggml_dup(ctx, stream.next_hidden_state);
    ggml_set_name(next_hidden, "dots.vocoder.decoder_input_step.next_hidden_state");
    ggml_set_output(next_hidden);
    ggml_tensor * next_cell = ggml_dup(ctx, stream.next_cell_state);
    ggml_set_name(next_cell, "dots.vocoder.decoder_input_step.next_cell_state");
    ggml_set_output(next_cell);
    validate_ne("vocoder.decoder_input_step.decoder_input", tensor_ne(decoder_input), {latent_dim, 1, 1, 1});
    validate_ne("vocoder.decoder_input_step.next_hidden_state", tensor_ne(next_hidden), {hidden_dim, layer_count, 1, 1});
    validate_ne("vocoder.decoder_input_step.next_cell_state", tensor_ne(next_cell), {hidden_dim, layer_count, 1, 1});

    owner->graph = ggml_new_graph_custom(ctx, 2048, false);
    ggml_build_forward_expand(owner->graph, decoder_input);
    ggml_build_forward_expand(owner->graph, next_hidden);
    ggml_build_forward_expand(owner->graph, next_cell);
    owner->latent = latent;
    owner->hidden = hidden;
    owner->cell = cell;
    owner->decoder_input = decoder_input;
    owner->next_hidden = next_hidden;
    owner->next_cell = next_cell;
    owner->allocr = ggml_gallocr_new(backend_default_buffer_type_checked(model.backend, model.options, "persistent graph owner"));
    if (owner->allocr == nullptr) {
        throw Error("failed to create vocoder decoder input graph allocator");
    }
    if (!ggml_gallocr_reserve(owner->allocr, owner->graph) ||
        !ggml_gallocr_alloc_graph(owner->allocr, owner->graph)) {
        throw Error("failed to allocate vocoder decoder input graph tensors");
    }
    return owner;
}

std::unique_ptr<PromptEncoderMiPreProjStepOwner> build_prompt_encoder_mi_pre_proj_step_owner(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model) {
    const int64_t latent_dim = spec.vocoder.latent_dim;
    const int64_t distribution_dim = latent_dim * 2;
    const int64_t hidden_dim = latent_dim * 4;
    const int64_t layer_count = spec.vocoder.mi_num_layers;
    if (latent_dim <= 0 || distribution_dim <= 0 || hidden_dim <= 0 || layer_count <= 0) {
        throw Error("prompt encoder MI/pre-proj owner requires positive dimensions");
    }
    DecoderInputTensors tensors = require_encoder_mi_pre_proj_tensors(spec, model);

    std::unique_ptr<PromptEncoderMiPreProjStepOwner> owner(new PromptEncoderMiPreProjStepOwner());
    owner->latent_dim = latent_dim;
    owner->distribution_dim = distribution_dim;
    owner->hidden_dim = hidden_dim;
    owner->layer_count = layer_count;
    const size_t mem_size = 256 * 1024 * 1024;
    owner->mem.resize(mem_size);
    ggml_init_params params;
    params.mem_size = owner->mem.size();
    params.mem_buffer = owner->mem.data();
    params.no_alloc = true;
    owner->ctx = ggml_init(params);
    if (owner->ctx == nullptr) {
        throw Error("failed to create prompt encoder MI/pre-proj owner context");
    }
    ggml_context * ctx = owner->ctx;

    ggml_tensor * encoded = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent_dim, 1);
    ggml_set_name(encoded, "dots.vocoder.encoder_mi_pre_proj.encoded");
    ggml_set_input(encoded);
    ggml_tensor * hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_dim, layer_count);
    ggml_set_name(hidden, "dots.vocoder.encoder_mi_pre_proj.hidden_state");
    ggml_set_input(hidden);
    ggml_tensor * cell = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_dim, layer_count);
    ggml_set_name(cell, "dots.vocoder.encoder_mi_pre_proj.cell_state");
    ggml_set_input(cell);

    ggml_tensor * cur = linear(ctx, encoded, tensors.mi0.weight, tensors.mi0.bias);
    LstmStreamOutput stream = lstm_stream_step(ctx, cur, hidden, cell, tensors.lstm_layers);
    cur = linear(ctx, stream.output, tensors.mi2.weight, tensors.mi2.bias);
    ggml_tensor * conv_input = ggml_reshape_3d(ctx, ggml_transpose(ctx, cur), 1, latent_dim, 1);
    cur = conv_1d_f32(ctx, tensors.post_proj_weight, conv_input, 1, 0, 1);
    cur = ggml_add(ctx, cur, broadcast_bias_3d(ctx, tensors.post_proj_bias, cur));
    cur = ggml_cont_2d(ctx, ggml_permute(ctx, cur, 1, 0, 2, 3), distribution_dim, 1);
    ggml_tensor * distribution = ggml_dup(ctx, cur);
    ggml_set_name(distribution, "dots.vocoder.encoder_mi_pre_proj.distribution");
    ggml_set_output(distribution);
    ggml_tensor * next_hidden = ggml_dup(ctx, stream.next_hidden_state);
    ggml_set_name(next_hidden, "dots.vocoder.encoder_mi_pre_proj.next_hidden_state");
    ggml_set_output(next_hidden);
    ggml_tensor * next_cell = ggml_dup(ctx, stream.next_cell_state);
    ggml_set_name(next_cell, "dots.vocoder.encoder_mi_pre_proj.next_cell_state");
    ggml_set_output(next_cell);
    validate_ne("vocoder.encoder_mi_pre_proj.distribution", tensor_ne(distribution), {distribution_dim, 1, 1, 1});
    validate_ne("vocoder.encoder_mi_pre_proj.next_hidden_state", tensor_ne(next_hidden), {hidden_dim, layer_count, 1, 1});
    validate_ne("vocoder.encoder_mi_pre_proj.next_cell_state", tensor_ne(next_cell), {hidden_dim, layer_count, 1, 1});

    owner->graph = ggml_new_graph_custom(ctx, 2048, false);
    ggml_build_forward_expand(owner->graph, distribution);
    ggml_build_forward_expand(owner->graph, next_hidden);
    ggml_build_forward_expand(owner->graph, next_cell);
    owner->encoded = encoded;
    owner->hidden = hidden;
    owner->cell = cell;
    owner->distribution = distribution;
    owner->next_hidden = next_hidden;
    owner->next_cell = next_cell;
    owner->allocr = ggml_gallocr_new(backend_default_buffer_type_checked(model.backend, model.options, "persistent graph owner"));
    if (owner->allocr == nullptr) {
        throw Error("failed to create prompt encoder MI/pre-proj graph allocator");
    }
    if (!ggml_gallocr_reserve(owner->allocr, owner->graph) ||
        !ggml_gallocr_alloc_graph(owner->allocr, owner->graph)) {
        throw Error("failed to allocate prompt encoder MI/pre-proj graph tensors");
    }
    return owner;
}

std::vector<float> run_prompt_encoder_mi_pre_proj_owner(
    PromptEncoderMiPreProjStepOwner & owner,
    DotsTtsLoadedModel & model,
    const std::vector<float> & encoded,
    const int64_t frames) {
    const int64_t latent_dim = owner.latent_dim;
    const int64_t distribution_dim = owner.distribution_dim;
    const int64_t hidden_dim = owner.hidden_dim;
    const int64_t layer_count = owner.layer_count;
    if (frames <= 0 || latent_dim <= 0 || distribution_dim <= 0 || hidden_dim <= 0 || layer_count <= 0) {
        throw Error("prompt encoder MI/pre-proj run requires positive frames and dimensions");
    }
    if (encoded.size() != static_cast<size_t>(frames) * static_cast<size_t>(latent_dim)) {
        throw Error("prompt encoder MI/pre-proj encoded size must be frames * latent_dim");
    }
    std::vector<float> hidden_state(static_cast<size_t>(hidden_dim) * static_cast<size_t>(layer_count), 0.0f);
    std::vector<float> cell_state(hidden_state.size(), 0.0f);
    std::vector<float> distributions;
    distributions.reserve(static_cast<size_t>(frames) * static_cast<size_t>(distribution_dim));

    for (int64_t frame = 0; frame < frames; ++frame) {
        std::vector<float> encoded_frame = source_to_ggml_2d(
            std::vector<float>(
                encoded.begin() + static_cast<ptrdiff_t>(frame * latent_dim),
                encoded.begin() + static_cast<ptrdiff_t>((frame + 1) * latent_dim)),
            1,
            latent_dim);
        ggml_backend_tensor_set(owner.encoded, encoded_frame.data(), 0, encoded_frame.size() * sizeof(float));
        ggml_backend_tensor_set(owner.hidden, hidden_state.data(), 0, hidden_state.size() * sizeof(float));
        ggml_backend_tensor_set(owner.cell, cell_state.data(), 0, cell_state.size() * sizeof(float));
        const enum ggml_status status = ggml_backend_graph_compute(model.backend, owner.graph);
        if (status != GGML_STATUS_SUCCESS) {
            throw Error("prompt encoder MI/pre-proj owner graph compute failed");
        }

        std::vector<float> dist_ggml(static_cast<size_t>(distribution_dim));
        ggml_backend_tensor_get(owner.distribution, dist_ggml.data(), 0, dist_ggml.size() * sizeof(float));
        std::vector<float> dist_source = ggml_to_source_2d(dist_ggml, distribution_dim, 1);
        distributions.insert(distributions.end(), dist_source.begin(), dist_source.end());
        ggml_backend_tensor_get(owner.next_hidden, hidden_state.data(), 0, hidden_state.size() * sizeof(float));
        ggml_backend_tensor_get(owner.next_cell, cell_state.data(), 0, cell_state.size() * sizeof(float));
    }
    return distributions;
}

std::vector<float> run_vocoder_decoder_inputs_owner(
    VocoderDecoderInputStepOwner & owner,
    DotsTtsLoadedModel & model,
    const std::vector<float> & latents,
    const int64_t frames,
    std::vector<float> * hidden_state_ptr,
    std::vector<float> * cell_state_ptr,
    const std::function<void(const TraceEvent &)> * trace = nullptr) {
    const int64_t latent_dim = owner.latent_dim;
    const int64_t hidden_dim = owner.hidden_dim;
    const int64_t layer_count = owner.layer_count;
    if (frames <= 0 || latent_dim <= 0 || hidden_dim <= 0 || layer_count <= 0) {
        throw Error("vocoder decoder input owner run requires positive frames and dimensions");
    }
    if (latents.size() != static_cast<size_t>(frames) * static_cast<size_t>(latent_dim)) {
        throw Error("vocoder decoder input latents size must be frames * latent_dim");
    }
    const size_t state_size = static_cast<size_t>(hidden_dim) * static_cast<size_t>(layer_count);
    std::vector<float> local_hidden_state;
    std::vector<float> local_cell_state;
    if (hidden_state_ptr == nullptr) {
        local_hidden_state.assign(state_size, 0.0f);
        hidden_state_ptr = &local_hidden_state;
    }
    if (cell_state_ptr == nullptr) {
        local_cell_state.assign(state_size, 0.0f);
        cell_state_ptr = &local_cell_state;
    }
    if (hidden_state_ptr->size() != state_size || cell_state_ptr->size() != state_size) {
        throw Error("vocoder decoder input LSTM state size mismatch");
    }
    std::vector<float> & hidden_state = *hidden_state_ptr;
    std::vector<float> & cell_state = *cell_state_ptr;
    std::vector<float> decoder_inputs;
    decoder_inputs.reserve(latents.size());

    for (int64_t frame = 0; frame < frames; ++frame) {
        const float * latent_frame = latents.data() + static_cast<ptrdiff_t>(frame * latent_dim);
        {
            ScopedTrace stage_trace(trace, "vocoder.decoder_input", "tensor_set");
            ggml_backend_tensor_set(owner.latent, latent_frame, 0, static_cast<size_t>(latent_dim) * sizeof(float));
            ggml_backend_tensor_set(owner.hidden, hidden_state.data(), 0, hidden_state.size() * sizeof(float));
            ggml_backend_tensor_set(owner.cell, cell_state.data(), 0, cell_state.size() * sizeof(float));
        }
        enum ggml_status status;
        {
            ScopedTrace stage_trace(trace, "vocoder.decoder_input", "compute");
            status = ggml_backend_graph_compute(model.backend, owner.graph);
        }
        if (status != GGML_STATUS_SUCCESS) {
            throw Error("vocoder decoder input owner graph compute failed");
        }

        std::vector<float> decoder_ggml(static_cast<size_t>(latent_dim));
        {
            ScopedTrace stage_trace(trace, "vocoder.decoder_input", "tensor_get");
            ggml_backend_tensor_get(owner.decoder_input, decoder_ggml.data(), 0, decoder_ggml.size() * sizeof(float));
            ggml_backend_tensor_get(owner.next_hidden, hidden_state.data(), 0, hidden_state.size() * sizeof(float));
            ggml_backend_tensor_get(owner.next_cell, cell_state.data(), 0, cell_state.size() * sizeof(float));
        }
        decoder_inputs.insert(decoder_inputs.end(), decoder_ggml.begin(), decoder_ggml.end());
    }
    return decoder_inputs;
}

std::vector<float> run_vocoder_decoder_inputs_owner(
    VocoderDecoderInputStepOwner & owner,
    DotsTtsLoadedModel & model,
    const std::vector<float> & latents,
    const int64_t frames) {
    return run_vocoder_decoder_inputs_owner(owner, model, latents, frames, nullptr, nullptr, nullptr);
}

} // namespace

void touch_audio_vae_component() {}

std::vector<float> run_vocoder_decoder_inputs(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & latents,
    const int64_t frames) {
    std::unique_ptr<VocoderDecoderInputStepOwner> owner = build_vocoder_decoder_input_step_owner(spec, model);
    return run_vocoder_decoder_inputs_owner(*owner, model, latents, frames);
}

#include "audio_vae_prompt_encoder.inc"

std::unique_ptr<VocoderConvPreGraphOwner> build_vocoder_conv_pre_graph_owner(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int64_t frames) {
    const int64_t latent_dim = spec.vocoder.latent_dim;
    const int64_t out_channels = spec.vocoder.upsample_initial_channel;
    if (frames <= 0 || latent_dim <= 0 || out_channels <= 0) {
        throw Error("vocoder conv_pre owner requires positive frames, latent_dim, and output channels");
    }
    ggml_tensor * weight = model.require_tensor("vocoder.decoder.conv_pre.weight");
    ggml_tensor * bias = model.require_tensor("vocoder.decoder.conv_pre.bias");
    validate_ne("vocoder.decoder.conv_pre.weight", tensor_ne(weight), {5, latent_dim, out_channels, 1});
    validate_ne("vocoder.decoder.conv_pre.bias", tensor_ne(bias), {out_channels, 1, 1, 1});

    std::unique_ptr<VocoderConvPreGraphOwner> owner(new VocoderConvPreGraphOwner());
    owner->frames = frames;
    owner->latent_dim = latent_dim;
    owner->out_channels = out_channels;
    const size_t mem_size = 256 * 1024 * 1024;
    owner->mem.resize(mem_size);
    ggml_init_params params;
    params.mem_size = owner->mem.size();
    params.mem_buffer = owner->mem.data();
    params.no_alloc = true;
    owner->ctx = ggml_init(params);
    ggml_context * ctx = owner->ctx;
    if (ctx == nullptr) {
        throw Error("failed to create vocoder conv_pre owner context");
    }

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent_dim, frames);
    ggml_set_name(input, "dots.vocoder.decoder.conv_pre.input");
    ggml_set_input(input);
    ggml_tensor * time_channels = ggml_cont_2d(ctx, ggml_transpose(ctx, input), frames, latent_dim);
    ggml_tensor * conv_input = ggml_reshape_3d(ctx, time_channels, frames, latent_dim, 1);
    ggml_tensor * cur = conv_1d_f32(ctx, weight, conv_input, 1, 2, 1);
    cur = ggml_add(ctx, cur, broadcast_bias_3d(ctx, bias, cur));
    cur = ggml_cont_2d(ctx, ggml_permute(ctx, cur, 1, 0, 2, 3), out_channels, frames);
    ggml_tensor * hidden = ggml_dup(ctx, cur);
    ggml_set_name(hidden, "dots.vocoder.decoder.conv_pre.hidden");
    ggml_set_output(hidden);
    validate_ne("vocoder.decoder.conv_pre.hidden", tensor_ne(hidden), {out_channels, frames, 1, 1});

    owner->input = input;
    owner->hidden = hidden;
    owner->graph = ggml_new_graph_custom(ctx, 1024, false);
    ggml_build_forward_expand(owner->graph, hidden);
    owner->allocr = ggml_gallocr_new(backend_default_buffer_type_checked(model.backend, model.options, "persistent graph owner"));
    if (owner->allocr == nullptr) {
        throw Error("failed to create vocoder conv_pre graph allocator");
    }
    if (!ggml_gallocr_reserve(owner->allocr, owner->graph) ||
        !ggml_gallocr_alloc_graph(owner->allocr, owner->graph)) {
        throw Error("failed to allocate vocoder conv_pre graph tensors");
    }
    return owner;
}

std::vector<float> run_vocoder_conv_pre_owner(
    VocoderConvPreGraphOwner & owner,
    DotsTtsLoadedModel & model,
    const std::vector<float> & decoder_inputs,
    const std::function<void(const TraceEvent &)> * trace = nullptr) {
    const int64_t frames = owner.frames;
    const int64_t latent_dim = owner.latent_dim;
    const int64_t out_channels = owner.out_channels;
    if (frames <= 0 || latent_dim <= 0 || out_channels <= 0) {
        throw Error("vocoder conv_pre owner run requires positive dimensions");
    }
    if (decoder_inputs.size() != static_cast<size_t>(frames) * static_cast<size_t>(latent_dim)) {
        throw Error("vocoder conv_pre decoder input size must be frames * latent_dim");
    }
    std::vector<float> input_ggml;
    {
        ScopedTrace stage_trace(trace, "vocoder.conv_pre", "host_pack");
        input_ggml = source_to_ggml_2d(decoder_inputs, frames, latent_dim);
    }
    {
        ScopedTrace stage_trace(trace, "vocoder.conv_pre", "tensor_set");
        ggml_backend_tensor_set(owner.input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    }
    enum ggml_status status;
    {
        ScopedTrace stage_trace(trace, "vocoder.conv_pre", "compute");
        status = ggml_backend_graph_compute(model.backend, owner.graph);
    }
    if (status != GGML_STATUS_SUCCESS) {
        throw Error("vocoder conv_pre owner graph compute failed");
    }
    std::vector<float> hidden_ggml(static_cast<size_t>(out_channels) * static_cast<size_t>(frames));
    {
        ScopedTrace stage_trace(trace, "vocoder.conv_pre", "tensor_get");
        ggml_backend_tensor_get(owner.hidden, hidden_ggml.data(), 0, hidden_ggml.size() * sizeof(float));
    }
    {
        ScopedTrace stage_trace(trace, "vocoder.conv_pre", "host_unpack");
        return ggml_to_source_2d(hidden_ggml, out_channels, frames);
    }
}

#include "audio_vae_vocoder_stages.inc"

VocoderDecodeOwnerCache & require_vocoder_decode_cache(
    std::shared_ptr<void> * cache_ptr,
    DotsTtsLoadedModel & model) {
    if (cache_ptr == nullptr) {
        throw Error("vocoder decode cache pointer is null");
    }
    std::shared_ptr<VocoderDecodeOwnerCache> typed =
        std::static_pointer_cast<VocoderDecodeOwnerCache>(*cache_ptr);
    if (!typed || typed->backend != model.backend) {
        typed = std::make_shared<VocoderDecodeOwnerCache>();
        typed->backend = model.backend;
        *cache_ptr = typed;
    }
    return *typed;
}

VocoderDecoderInputStepOwner & ensure_vocoder_decoder_input_owner(
    VocoderDecodeOwnerCache & cache,
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model) {
    const int64_t latent_dim = spec.vocoder.latent_dim;
    const int64_t hidden_dim = latent_dim * 4;
    const int64_t layer_count = spec.vocoder.mi_num_layers;
    if (!cache.decoder_input ||
        cache.decoder_input->latent_dim != latent_dim ||
        cache.decoder_input->hidden_dim != hidden_dim ||
        cache.decoder_input->layer_count != layer_count) {
        cache.decoder_input = build_vocoder_decoder_input_step_owner(spec, model);
    }
    return *cache.decoder_input;
}

VocoderConvPreGraphOwner & ensure_vocoder_conv_pre_owner(
    VocoderDecodeOwnerCache & cache,
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int64_t frames) {
    const int64_t latent_dim = spec.vocoder.latent_dim;
    const int64_t out_channels = spec.vocoder.upsample_initial_channel;
    if (!cache.conv_pre ||
        cache.conv_pre->frames != frames ||
        cache.conv_pre->latent_dim != latent_dim ||
        cache.conv_pre->out_channels != out_channels) {
        cache.conv_pre = build_vocoder_conv_pre_graph_owner(spec, model, frames);
    }
    return *cache.conv_pre;
}

std::unique_ptr<VocoderUpsampleResblockStageOwner> build_vocoder_upsample_resblock_stage_owner(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int stage_index,
    const int64_t input_frames) {
    if (stage_index < 0 || stage_index >= static_cast<int>(spec.vocoder.upsample_rates.size())) {
        throw Error("vocoder stage owner stage_index is outside metadata stage count");
    }
    const int64_t stride = spec.vocoder.upsample_rates[static_cast<size_t>(stage_index)];
    const int64_t kernel = spec.vocoder.upsample_kernel_sizes[static_cast<size_t>(stage_index)];
    const int64_t in_channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << stage_index);
    const int64_t out_channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << (stage_index + 1));
    const int64_t output_frames = input_frames * stride;
    if (input_frames <= 0 || stride <= 0 || kernel <= 0 || in_channels <= 0 || out_channels <= 0) {
        throw Error("vocoder stage owner requires positive dimensions");
    }
    const std::string up_prefix = "vocoder.decoder.ups." + std::to_string(stage_index) + ".0";
    ggml_tensor * up_weight = model.require_tensor(up_prefix + ".weight");
    ggml_tensor * up_bias = model.require_tensor(up_prefix + ".bias");
    validate_ne(up_prefix + ".weight", tensor_ne(up_weight), {kernel, out_channels, in_channels, 1});
    validate_ne(up_prefix + ".bias", tensor_ne(up_bias), {out_channels, 1, 1, 1});
    const int kernel_count = static_cast<int>(spec.vocoder.resblock_kernel_sizes.size());
    if (kernel_count <= 0) {
        throw Error("vocoder stage owner requires at least one resblock kernel");
    }

    std::vector<AmpBlock1Tensors> blocks;
    std::vector<std::vector<int>> dilations;
    blocks.reserve(static_cast<size_t>(kernel_count));
    dilations.reserve(static_cast<size_t>(kernel_count));
    for (int kernel_index = 0; kernel_index < kernel_count; ++kernel_index) {
        const int block_index = stage_index * kernel_count + kernel_index;
        blocks.push_back(require_amp_block1_tensors(spec, model, block_index, kernel_index, out_channels));
        dilations.push_back(resblock_dilations_for_kernel(spec, kernel_index));
    }

    std::unique_ptr<VocoderUpsampleResblockStageOwner> owner(new VocoderUpsampleResblockStageOwner());
    owner->stage_index = stage_index;
    owner->input_frames = input_frames;
    owner->output_frames = output_frames;
    owner->in_channels = in_channels;
    owner->out_channels = out_channels;
    const size_t mem_size = 1536ull * 1024ull * 1024ull;
    owner->mem.resize(mem_size);
    ggml_init_params params;
    params.mem_size = owner->mem.size();
    params.mem_buffer = owner->mem.data();
    params.no_alloc = true;
    owner->ctx = ggml_init(params);
    if (owner->ctx == nullptr) {
        throw Error("failed to create vocoder upsample/resblock stage owner context");
    }
    ggml_context * ctx = owner->ctx;
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in_channels, input_frames);
    ggml_set_name(input, "dots.vocoder.stage.hidden");
    ggml_set_input(input);
    ggml_tensor * upsampled = upsample_stage_2d(ctx, input, up_weight, up_bias, stride, kernel);
    validate_ne("vocoder.stage.upsampled", tensor_ne(upsampled), {out_channels, output_frames, 1, 1});

    ggml_tensor * total = nullptr;
    for (int kernel_index = 0; kernel_index < kernel_count; ++kernel_index) {
        ggml_tensor * branch = amp_block1_2d(
            ctx,
            upsampled,
            blocks[static_cast<size_t>(kernel_index)],
            dilations[static_cast<size_t>(kernel_index)],
            spec.vocoder.causal,
            backend_uses_cuda(model.backend));
        validate_ne("vocoder.stage.resblock.branch", tensor_ne(branch), {out_channels, output_frames, 1, 1});
        total = total == nullptr ? branch : ggml_add(ctx, total, branch);
    }
    if (total == nullptr) {
        throw Error("vocoder stage owner produced no resblock branches");
    }
    ggml_tensor * averaged = ggml_scale(ctx, total, 1.0f / static_cast<float>(kernel_count));
    ggml_tensor * output = ggml_dup(ctx, averaged);
    ggml_set_name(output, "dots.vocoder.stage.output");
    ggml_set_output(output);
    validate_ne("vocoder.stage.output", tensor_ne(output), {out_channels, output_frames, 1, 1});

    owner->graph = ggml_new_graph_custom(ctx, 32768, false);
    ggml_build_forward_expand(owner->graph, output);
    owner->input = input;
    owner->output = output;
    owner->allocr = ggml_gallocr_new(backend_default_buffer_type_checked(model.backend, model.options, "persistent graph owner"));
    if (owner->allocr == nullptr) {
        throw Error("failed to create vocoder stage graph allocator");
    }
    if (!ggml_gallocr_reserve(owner->allocr, owner->graph) ||
        !ggml_gallocr_alloc_graph(owner->allocr, owner->graph)) {
        throw Error("failed to allocate vocoder stage graph tensors");
    }
    return owner;
}

std::unique_ptr<VocoderUpsampleGraphOwner> build_vocoder_upsample_graph_owner(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int stage_index,
    const int64_t input_frames) {
    if (stage_index < 0 || stage_index >= static_cast<int>(spec.vocoder.upsample_rates.size())) {
        throw Error("vocoder split upsample owner stage_index is outside metadata stage count");
    }
    const int64_t stride = spec.vocoder.upsample_rates[static_cast<size_t>(stage_index)];
    const int64_t kernel = spec.vocoder.upsample_kernel_sizes[static_cast<size_t>(stage_index)];
    const int64_t in_channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << stage_index);
    const int64_t out_channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << (stage_index + 1));
    const int64_t output_frames = input_frames * stride;
    if (input_frames <= 0 || stride <= 0 || kernel <= 0 || in_channels <= 0 || out_channels <= 0) {
        throw Error("vocoder split upsample owner requires positive dimensions");
    }
    const std::string prefix = "vocoder.decoder.ups." + std::to_string(stage_index) + ".0";
    ggml_tensor * weight = model.require_tensor(prefix + ".weight");
    ggml_tensor * bias = model.require_tensor(prefix + ".bias");
    validate_ne(prefix + ".weight", tensor_ne(weight), {kernel, out_channels, in_channels, 1});
    validate_ne(prefix + ".bias", tensor_ne(bias), {out_channels, 1, 1, 1});

    std::unique_ptr<VocoderUpsampleGraphOwner> owner(new VocoderUpsampleGraphOwner());
    owner->stage_index = stage_index;
    owner->input_frames = input_frames;
    owner->output_frames = output_frames;
    owner->in_channels = in_channels;
    owner->out_channels = out_channels;
    const size_t mem_size = 256ull * 1024ull * 1024ull;
    owner->mem.resize(mem_size);
    ggml_init_params params;
    params.mem_size = owner->mem.size();
    params.mem_buffer = owner->mem.data();
    params.no_alloc = true;
    owner->ctx = ggml_init(params);
    if (owner->ctx == nullptr) {
        throw Error("failed to create vocoder split upsample owner context");
    }
    ggml_context * ctx = owner->ctx;
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in_channels, input_frames);
    ggml_set_name(input, "dots.vocoder.split.upsample.input");
    ggml_set_input(input);
    ggml_tensor * cur = upsample_stage_2d(ctx, input, weight, bias, stride, kernel);
    ggml_tensor * output = ggml_dup(ctx, cur);
    ggml_set_name(output, "dots.vocoder.split.upsample.output");
    ggml_set_output(output);
    validate_ne("vocoder.split.upsample.output", tensor_ne(output), {out_channels, output_frames, 1, 1});
    owner->graph = ggml_new_graph_custom(ctx, 4096, false);
    ggml_build_forward_expand(owner->graph, output);
    owner->input = input;
    owner->output = output;
    owner->allocr = ggml_gallocr_new(backend_default_buffer_type_checked(model.backend, model.options, "persistent graph owner"));
    if (owner->allocr == nullptr) {
        throw Error("failed to create vocoder split upsample graph allocator");
    }
    if (!ggml_gallocr_reserve(owner->allocr, owner->graph) ||
        !ggml_gallocr_alloc_graph(owner->allocr, owner->graph)) {
        throw Error("failed to allocate vocoder split upsample graph tensors");
    }
    return owner;
}

std::vector<float> run_vocoder_upsample_owner(
    VocoderUpsampleGraphOwner & owner,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden) {
    if (hidden.size() != static_cast<size_t>(owner.input_frames) * static_cast<size_t>(owner.in_channels)) {
        throw Error("vocoder split upsample owner hidden size must be input_frames * in_channels");
    }
    const std::vector<float> input_ggml = source_to_ggml_2d(hidden, owner.input_frames, owner.in_channels);
    ggml_backend_tensor_set(owner.input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, owner.graph);
    if (status != GGML_STATUS_SUCCESS) {
        throw Error("vocoder split upsample graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(owner.out_channels) * static_cast<size_t>(owner.output_frames));
    ggml_backend_tensor_get(owner.output, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    return ggml_to_source_2d(out_ggml, owner.out_channels, owner.output_frames);
}

std::unique_ptr<VocoderAmpBlockGraphOwner> build_vocoder_amp_block_graph_owner(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int stage_index,
    const int kernel_index,
    const int64_t frames) {
    const int kernel_count = static_cast<int>(spec.vocoder.resblock_kernel_sizes.size());
    if (kernel_count <= 0) {
        throw Error("vocoder split amp owner requires at least one resblock kernel");
    }
    if (stage_index < 0 || stage_index >= static_cast<int>(spec.vocoder.upsample_rates.size())) {
        throw Error("vocoder split amp owner stage_index is outside metadata stage count");
    }
    if (kernel_index < 0 || kernel_index >= kernel_count) {
        throw Error("vocoder split amp owner kernel_index is outside metadata kernel count");
    }
    const int64_t channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << (stage_index + 1));
    if (frames <= 0 || channels <= 0) {
        throw Error("vocoder split amp owner requires positive dimensions");
    }
    const int block_index = stage_index * kernel_count + kernel_index;
    const AmpBlock1Tensors tensors = require_amp_block1_tensors(spec, model, block_index, kernel_index, channels);
    const std::vector<int> dilations = resblock_dilations_for_kernel(spec, kernel_index);

    std::unique_ptr<VocoderAmpBlockGraphOwner> owner(new VocoderAmpBlockGraphOwner());
    owner->stage_index = stage_index;
    owner->kernel_index = kernel_index;
    owner->block_index = block_index;
    owner->frames = frames;
    owner->channels = channels;
    const size_t mem_size = 1024ull * 1024ull * 1024ull;
    owner->mem.resize(mem_size);
    ggml_init_params params;
    params.mem_size = owner->mem.size();
    params.mem_buffer = owner->mem.data();
    params.no_alloc = true;
    owner->ctx = ggml_init(params);
    if (owner->ctx == nullptr) {
        throw Error("failed to create vocoder split amp owner context");
    }
    ggml_context * ctx = owner->ctx;
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, channels, frames);
    ggml_set_name(input, "dots.vocoder.split.amp.input");
    ggml_set_input(input);
    ggml_tensor * cur = amp_block1_2d(
        ctx,
        input,
        tensors,
        dilations,
        spec.vocoder.causal,
        backend_uses_cuda(model.backend));
    ggml_tensor * output = ggml_dup(ctx, cur);
    ggml_set_name(output, "dots.vocoder.split.amp.output");
    ggml_set_output(output);
    validate_ne("vocoder.split.amp.output", tensor_ne(output), {channels, frames, 1, 1});
    owner->graph = ggml_new_graph_custom(ctx, 16384, false);
    ggml_build_forward_expand(owner->graph, output);
    owner->input = input;
    owner->output = output;
    owner->allocr = ggml_gallocr_new(backend_default_buffer_type_checked(model.backend, model.options, "persistent graph owner"));
    if (owner->allocr == nullptr) {
        throw Error("failed to create vocoder split amp graph allocator");
    }
    if (!ggml_gallocr_reserve(owner->allocr, owner->graph) ||
        !ggml_gallocr_alloc_graph(owner->allocr, owner->graph)) {
        throw Error("failed to allocate vocoder split amp graph tensors");
    }
    return owner;
}

std::vector<float> run_vocoder_amp_block_owner(
    VocoderAmpBlockGraphOwner & owner,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden) {
    if (hidden.size() != static_cast<size_t>(owner.frames) * static_cast<size_t>(owner.channels)) {
        throw Error("vocoder split amp owner hidden size must be frames * channels");
    }
    const std::vector<float> input_ggml = source_to_ggml_2d(hidden, owner.frames, owner.channels);
    ggml_backend_tensor_set(owner.input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, owner.graph);
    if (status != GGML_STATUS_SUCCESS) {
        throw Error("vocoder split amp graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(owner.channels) * static_cast<size_t>(owner.frames));
    ggml_backend_tensor_get(owner.output, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    return ggml_to_source_2d(out_ggml, owner.channels, owner.frames);
}

std::vector<float> run_vocoder_upsample_resblock_stage_owner(
    VocoderUpsampleResblockStageOwner & owner,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden,
    const std::function<void(const TraceEvent &)> * trace = nullptr) {
    if (hidden.size() != static_cast<size_t>(owner.input_frames) * static_cast<size_t>(owner.in_channels)) {
        throw Error("vocoder stage owner hidden size must be input_frames * in_channels");
    }
    std::vector<float> input_ggml;
    const std::string phase = "vocoder.upsample_resblock_stage" + std::to_string(owner.stage_index);
    {
        ScopedTrace stage_trace(trace, phase, "host_pack");
        input_ggml = source_to_ggml_2d(hidden, owner.input_frames, owner.in_channels);
    }
    {
        ScopedTrace stage_trace(trace, phase, "tensor_set");
        ggml_backend_tensor_set(owner.input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    }
    enum ggml_status status;
    {
        ScopedTrace stage_trace(trace, phase, "compute");
        status = ggml_backend_graph_compute(model.backend, owner.graph);
    }
    if (status != GGML_STATUS_SUCCESS) {
        throw Error("vocoder stage owner graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(owner.out_channels) * static_cast<size_t>(owner.output_frames));
    {
        ScopedTrace stage_trace(trace, phase, "tensor_get");
        ggml_backend_tensor_get(owner.output, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    }
    {
        ScopedTrace stage_trace(trace, phase, "host_unpack");
        return ggml_to_source_2d(out_ggml, owner.out_channels, owner.output_frames);
    }
}

std::unique_ptr<VocoderTailGraphOwner> build_vocoder_tail_graph_owner(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int64_t frames) {
    const int64_t channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << spec.vocoder.upsample_rates.size());
    if (frames <= 0 || channels <= 0) {
        throw Error("vocoder tail owner requires positive frames and channels");
    }
    Activation1dTensors activation = require_activation_tensors(model, "vocoder.decoder.activation_post", channels);
    ggml_tensor * conv_post_weight = model.require_tensor("vocoder.decoder.conv_post.weight");
    validate_ne("vocoder.decoder.conv_post.weight", tensor_ne(conv_post_weight), {7, channels, 1, 1});

    std::unique_ptr<VocoderTailGraphOwner> owner(new VocoderTailGraphOwner());
    owner->frames = frames;
    owner->channels = channels;
    const size_t mem_size = 1024 * 1024 * 1024;
    owner->mem.resize(mem_size);
    ggml_init_params params;
    params.mem_size = owner->mem.size();
    params.mem_buffer = owner->mem.data();
    params.no_alloc = true;
    owner->ctx = ggml_init(params);
    if (owner->ctx == nullptr) {
        throw Error("failed to create vocoder tail owner context");
    }
    ggml_context * ctx = owner->ctx;
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, channels, frames);
    ggml_set_name(input, "dots.vocoder.tail.hidden");
    ggml_set_input(input);
    ggml_tensor * cur = activation_1d_2d(ctx, input, activation, spec.vocoder.causal, backend_uses_cuda(model.backend));
    validate_ne("vocoder.tail.activation_downsampled", tensor_ne(cur), {channels, frames, 1, 1});
    cur = conv_post_2d(ctx, spec, cur, conv_post_weight);
    cur = final_activation_2d(ctx, cur);
    ggml_tensor * waveform = ggml_dup(ctx, cur);
    ggml_set_name(waveform, "dots.vocoder.tail.waveform");
    ggml_set_output(waveform);
    validate_ne("vocoder.tail.waveform", tensor_ne(waveform), {1, frames, 1, 1});

    owner->graph = ggml_new_graph_custom(ctx, 2048, false);
    ggml_build_forward_expand(owner->graph, waveform);
    owner->input = input;
    owner->waveform = waveform;
    owner->allocr = ggml_gallocr_new(backend_default_buffer_type_checked(model.backend, model.options, "persistent graph owner"));
    if (owner->allocr == nullptr) {
        throw Error("failed to create vocoder tail graph allocator");
    }
    if (!ggml_gallocr_reserve(owner->allocr, owner->graph) ||
        !ggml_gallocr_alloc_graph(owner->allocr, owner->graph)) {
        throw Error("failed to allocate vocoder tail graph tensors");
    }
    return owner;
}

std::vector<float> run_vocoder_tail_owner(
    VocoderTailGraphOwner & owner,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden,
    const std::function<void(const TraceEvent &)> * trace = nullptr) {
    if (hidden.size() != static_cast<size_t>(owner.frames) * static_cast<size_t>(owner.channels)) {
        throw Error("vocoder tail owner hidden size must be frames * channels");
    }
    std::vector<float> input_ggml;
    {
        ScopedTrace stage_trace(trace, "vocoder.tail", "host_pack");
        input_ggml = source_to_ggml_2d(hidden, owner.frames, owner.channels);
    }
    {
        ScopedTrace stage_trace(trace, "vocoder.tail", "tensor_set");
        ggml_backend_tensor_set(owner.input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    }
    enum ggml_status status;
    {
        ScopedTrace stage_trace(trace, "vocoder.tail", "compute");
        status = ggml_backend_graph_compute(model.backend, owner.graph);
    }
    if (status != GGML_STATUS_SUCCESS) {
        throw Error("vocoder tail owner graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(owner.frames));
    {
        ScopedTrace stage_trace(trace, "vocoder.tail", "tensor_get");
        ggml_backend_tensor_get(owner.waveform, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    }
    {
        ScopedTrace stage_trace(trace, "vocoder.tail", "host_unpack");
        return ggml_to_source_2d(out_ggml, 1, owner.frames);
    }
}

std::unique_ptr<VocoderWindowGraphOwner> build_vocoder_window_graph_owner(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int64_t frames) {
    const int64_t latent_dim = spec.vocoder.latent_dim;
    const int64_t initial_channels = spec.vocoder.upsample_initial_channel;
    if (frames <= 0 || latent_dim <= 0 || initial_channels <= 0) {
        throw Error("vocoder window owner requires positive frames, latent_dim, and channels");
    }
    ggml_tensor * conv_pre_weight = model.require_tensor("vocoder.decoder.conv_pre.weight");
    ggml_tensor * conv_pre_bias = model.require_tensor("vocoder.decoder.conv_pre.bias");
    validate_ne("vocoder.decoder.conv_pre.weight", tensor_ne(conv_pre_weight), {5, latent_dim, initial_channels, 1});
    validate_ne("vocoder.decoder.conv_pre.bias", tensor_ne(conv_pre_bias), {initial_channels, 1, 1, 1});

    struct StageWeights {
        ggml_tensor * up_weight = nullptr;
        ggml_tensor * up_bias = nullptr;
        std::vector<AmpBlock1Tensors> blocks;
        std::vector<std::vector<int>> dilations;
    };
    const int kernel_count = static_cast<int>(spec.vocoder.resblock_kernel_sizes.size());
    if (kernel_count <= 0) {
        throw Error("vocoder window owner requires at least one resblock kernel");
    }
    std::vector<StageWeights> stages;
    stages.reserve(spec.vocoder.upsample_rates.size());
    for (int stage_index = 0; stage_index < static_cast<int>(spec.vocoder.upsample_rates.size()); ++stage_index) {
        const int64_t stride = spec.vocoder.upsample_rates[static_cast<size_t>(stage_index)];
        const int64_t kernel = spec.vocoder.upsample_kernel_sizes[static_cast<size_t>(stage_index)];
        const int64_t in_channels = initial_channels / (int64_t{1} << stage_index);
        const int64_t out_channels = initial_channels / (int64_t{1} << (stage_index + 1));
        if (stride <= 0 || kernel <= 0 || in_channels <= 0 || out_channels <= 0) {
            throw Error("vocoder window owner stage dimensions must be positive");
        }
        const std::string up_prefix = "vocoder.decoder.ups." + std::to_string(stage_index) + ".0";
        StageWeights stage;
        stage.up_weight = model.require_tensor(up_prefix + ".weight");
        stage.up_bias = model.require_tensor(up_prefix + ".bias");
        validate_ne(up_prefix + ".weight", tensor_ne(stage.up_weight), {kernel, out_channels, in_channels, 1});
        validate_ne(up_prefix + ".bias", tensor_ne(stage.up_bias), {out_channels, 1, 1, 1});
        stage.blocks.reserve(static_cast<size_t>(kernel_count));
        stage.dilations.reserve(static_cast<size_t>(kernel_count));
        for (int kernel_index = 0; kernel_index < kernel_count; ++kernel_index) {
            const int block_index = stage_index * kernel_count + kernel_index;
            stage.blocks.push_back(require_amp_block1_tensors(spec, model, block_index, kernel_index, out_channels));
            stage.dilations.push_back(resblock_dilations_for_kernel(spec, kernel_index));
        }
        stages.push_back(std::move(stage));
    }
    const int64_t final_channels = initial_channels / (int64_t{1} << spec.vocoder.upsample_rates.size());
    Activation1dTensors activation = require_activation_tensors(model, "vocoder.decoder.activation_post", final_channels);
    ggml_tensor * conv_post_weight = model.require_tensor("vocoder.decoder.conv_post.weight");
    validate_ne("vocoder.decoder.conv_post.weight", tensor_ne(conv_post_weight), {7, final_channels, 1, 1});

    std::unique_ptr<VocoderWindowGraphOwner> owner(new VocoderWindowGraphOwner());
    owner->frames = frames;
    owner->latent_dim = latent_dim;
    owner->output_samples = frames * vocoder_hop_size(spec.vocoder);
    const size_t mem_size = 4096ULL * 1024ULL * 1024ULL;
    owner->mem.resize(mem_size);
    ggml_init_params params;
    params.mem_size = owner->mem.size();
    params.mem_buffer = owner->mem.data();
    params.no_alloc = true;
    owner->ctx = ggml_init(params);
    if (owner->ctx == nullptr) {
        throw Error("failed to create vocoder window owner context");
    }
    ggml_context * ctx = owner->ctx;

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent_dim, frames);
    ggml_set_name(input, "dots.vocoder.window.decoder_inputs");
    ggml_set_input(input);
    ggml_tensor * time_channels = ggml_cont_2d(ctx, ggml_transpose(ctx, input), frames, latent_dim);
    ggml_tensor * conv_input = ggml_reshape_3d(ctx, time_channels, frames, latent_dim, 1);
    ggml_tensor * cur = conv_1d_f32(ctx, conv_pre_weight, conv_input, 1, 2, 1);
    cur = ggml_add(ctx, cur, broadcast_bias_3d(ctx, conv_pre_bias, cur));
    cur = ggml_cont_2d(ctx, ggml_permute(ctx, cur, 1, 0, 2, 3), initial_channels, frames);
    int64_t current_frames = frames;
    int64_t current_channels = initial_channels;

    for (int stage_index = 0; stage_index < static_cast<int>(spec.vocoder.upsample_rates.size()); ++stage_index) {
        const int64_t stride = spec.vocoder.upsample_rates[static_cast<size_t>(stage_index)];
        const int64_t out_channels = initial_channels / (int64_t{1} << (stage_index + 1));
        cur = upsample_stage_2d(
            ctx,
            cur,
            stages[static_cast<size_t>(stage_index)].up_weight,
            stages[static_cast<size_t>(stage_index)].up_bias,
            stride,
            spec.vocoder.upsample_kernel_sizes[static_cast<size_t>(stage_index)]);
        current_frames *= stride;
        current_channels = out_channels;
        validate_ne("vocoder.window.stage.upsampled", tensor_ne(cur), {current_channels, current_frames, 1, 1});

        ggml_tensor * total = nullptr;
        const StageWeights & stage = stages[static_cast<size_t>(stage_index)];
        for (int kernel_index = 0; kernel_index < kernel_count; ++kernel_index) {
            ggml_tensor * branch = amp_block1_2d(
                ctx,
                cur,
                stage.blocks[static_cast<size_t>(kernel_index)],
                stage.dilations[static_cast<size_t>(kernel_index)],
                spec.vocoder.causal,
                backend_uses_cuda(model.backend));
            validate_ne("vocoder.window.stage.resblock.branch", tensor_ne(branch), {current_channels, current_frames, 1, 1});
            total = total == nullptr ? branch : ggml_add(ctx, total, branch);
        }
        cur = ggml_scale(ctx, total, 1.0f / static_cast<float>(kernel_count));
    }

    cur = activation_1d_2d(ctx, cur, activation, spec.vocoder.causal, backend_uses_cuda(model.backend));
    validate_ne("vocoder.window.tail.activation_downsampled", tensor_ne(cur), {final_channels, current_frames, 1, 1});
    cur = conv_post_2d(ctx, spec, cur, conv_post_weight);
    cur = final_activation_2d(ctx, cur);
    ggml_tensor * waveform = ggml_dup(ctx, cur);
    ggml_set_name(waveform, "dots.vocoder.window.waveform");
    ggml_set_output(waveform);
    validate_ne("vocoder.window.waveform", tensor_ne(waveform), {1, owner->output_samples, 1, 1});

    owner->input = input;
    owner->waveform = waveform;
    owner->graph = ggml_new_graph_custom(ctx, 262144, false);
    ggml_build_forward_expand(owner->graph, waveform);
    owner->allocr = ggml_gallocr_new(backend_default_buffer_type_checked(model.backend, model.options, "persistent graph owner"));
    if (owner->allocr == nullptr) {
        throw Error("failed to create vocoder window graph allocator");
    }
    if (!ggml_gallocr_reserve(owner->allocr, owner->graph) ||
        !ggml_gallocr_alloc_graph(owner->allocr, owner->graph)) {
        throw Error("failed to allocate vocoder window graph tensors");
    }
    return owner;
}

std::vector<float> run_vocoder_window_owner(
    VocoderWindowGraphOwner & owner,
    DotsTtsLoadedModel & model,
    const std::vector<float> & decoder_inputs) {
    if (decoder_inputs.size() != static_cast<size_t>(owner.frames) * static_cast<size_t>(owner.latent_dim)) {
        throw Error("vocoder window owner decoder input size must be frames * latent_dim");
    }
    const std::vector<float> input_ggml = source_to_ggml_2d(decoder_inputs, owner.frames, owner.latent_dim);
    ggml_backend_tensor_set(owner.input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, owner.graph);
    if (status != GGML_STATUS_SUCCESS) {
        throw Error("vocoder window owner graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(owner.output_samples));
    ggml_backend_tensor_get(owner.waveform, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    return ggml_to_source_2d(out_ggml, 1, owner.output_samples);
}

VocoderWindowGraphOwner & ensure_vocoder_window_owner(
    VocoderDecodeOwnerCache & cache,
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int64_t frames) {
    if (!cache.window ||
        cache.window->frames != frames ||
        cache.window->latent_dim != spec.vocoder.latent_dim) {
        cache.window = build_vocoder_window_graph_owner(spec, model, frames);
    }
    return *cache.window;
}

VocoderUpsampleResblockStageOwner & ensure_vocoder_stage_owner(
    VocoderDecodeOwnerCache & cache,
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int stage_index,
    const int64_t input_frames) {
    if (stage_index < 0) {
        throw Error("vocoder stage owner stage_index must be non-negative");
    }
    if (cache.stages.size() < static_cast<size_t>(stage_index + 1)) {
        cache.stages.resize(static_cast<size_t>(stage_index + 1));
    }
    std::unique_ptr<VocoderUpsampleResblockStageOwner> & owner =
        cache.stages[static_cast<size_t>(stage_index)];
    if (!owner ||
        owner->stage_index != stage_index ||
        owner->input_frames != input_frames) {
        owner = build_vocoder_upsample_resblock_stage_owner(spec, model, stage_index, input_frames);
    }
    return *owner;
}

VocoderUpsampleGraphOwner & ensure_vocoder_split_upsample_owner(
    VocoderDecodeOwnerCache & cache,
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int stage_index,
    const int64_t input_frames) {
    if (stage_index < 0) {
        throw Error("vocoder split upsample owner stage_index must be non-negative");
    }
    if (stage_index >= static_cast<int>(spec.vocoder.upsample_rates.size())) {
        throw Error("vocoder split upsample owner stage_index is outside metadata stage count");
    }
    if (cache.split_upsamples.size() < static_cast<size_t>(stage_index + 1)) {
        cache.split_upsamples.resize(static_cast<size_t>(stage_index + 1));
    }
    const int64_t in_channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << stage_index);
    const int64_t out_channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << (stage_index + 1));
    const int64_t output_frames = input_frames * spec.vocoder.upsample_rates[static_cast<size_t>(stage_index)];
    std::unique_ptr<VocoderUpsampleGraphOwner> & owner =
        cache.split_upsamples[static_cast<size_t>(stage_index)];
    if (!owner ||
        owner->stage_index != stage_index ||
        owner->input_frames != input_frames ||
        owner->output_frames != output_frames ||
        owner->in_channels != in_channels ||
        owner->out_channels != out_channels) {
        owner = build_vocoder_upsample_graph_owner(spec, model, stage_index, input_frames);
    }
    return *owner;
}

VocoderAmpBlockGraphOwner & ensure_vocoder_split_amp_block_owner(
    VocoderDecodeOwnerCache & cache,
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int stage_index,
    const int kernel_index,
    const int64_t frames) {
    if (stage_index < 0 || kernel_index < 0) {
        throw Error("vocoder split amp owner indexes must be non-negative");
    }
    if (stage_index >= static_cast<int>(spec.vocoder.upsample_rates.size())) {
        throw Error("vocoder split amp owner stage_index is outside metadata stage count");
    }
    if (cache.split_amp_blocks.size() < static_cast<size_t>(stage_index + 1)) {
        cache.split_amp_blocks.resize(static_cast<size_t>(stage_index + 1));
    }
    std::vector<std::unique_ptr<VocoderAmpBlockGraphOwner>> & stage_blocks =
        cache.split_amp_blocks[static_cast<size_t>(stage_index)];
    if (stage_blocks.size() < static_cast<size_t>(kernel_index + 1)) {
        stage_blocks.resize(static_cast<size_t>(kernel_index + 1));
    }
    const int kernel_count = static_cast<int>(spec.vocoder.resblock_kernel_sizes.size());
    const int block_index = stage_index * kernel_count + kernel_index;
    const int64_t channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << (stage_index + 1));
    std::unique_ptr<VocoderAmpBlockGraphOwner> & owner =
        stage_blocks[static_cast<size_t>(kernel_index)];
    if (!owner ||
        owner->stage_index != stage_index ||
        owner->kernel_index != kernel_index ||
        owner->block_index != block_index ||
        owner->frames != frames ||
        owner->channels != channels) {
        owner = build_vocoder_amp_block_graph_owner(spec, model, stage_index, kernel_index, frames);
    }
    return *owner;
}

VocoderTailGraphOwner & ensure_vocoder_tail_owner(
    VocoderDecodeOwnerCache & cache,
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int64_t frames) {
    const int64_t channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << spec.vocoder.upsample_rates.size());
    if (!cache.tail ||
        cache.tail->frames != frames ||
        cache.tail->channels != channels) {
        cache.tail = build_vocoder_tail_graph_owner(spec, model, frames);
    }
    return *cache.tail;
}

std::vector<float> decode_vocoder_decoder_inputs_to_waveform(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & decoder_inputs,
    const int64_t frames,
    const std::function<void(const TraceEvent &)> * trace,
    std::shared_ptr<void> * decode_cache,
    const bool use_fused_window = false) {
    if (frames <= 0 || spec.vocoder.latent_dim <= 0) {
        throw Error("vocoder decoder window decode requires positive frames and latent_dim");
    }
    if (decoder_inputs.size() != static_cast<size_t>(frames) * static_cast<size_t>(spec.vocoder.latent_dim)) {
        throw Error("vocoder decoder window input size must be frames * latent_dim");
    }
    VocoderDecodeOwnerCache * cache = nullptr;
    if (decode_cache != nullptr) {
        cache = &require_vocoder_decode_cache(decode_cache, model);
    }
    if (use_fused_window) {
        ScopedTrace stage_trace(trace, "vocoder", "window_fused");
        std::unique_ptr<VocoderWindowGraphOwner> local_owner;
        VocoderWindowGraphOwner * owner = nullptr;
        if (cache != nullptr) {
            owner = &ensure_vocoder_window_owner(*cache, spec, model, frames);
        } else {
            local_owner = build_vocoder_window_graph_owner(spec, model, frames);
            owner = local_owner.get();
        }
        std::vector<float> waveform = run_vocoder_window_owner(*owner, model, decoder_inputs);
        const int64_t expected_samples = frames * vocoder_hop_size(spec.vocoder);
        if (static_cast<int64_t>(waveform.size()) != expected_samples) {
            throw Error("vocoder decoder window waveform size does not match frame count * hop size");
        }
        return waveform;
    }
    std::vector<float> current;
    {
        ScopedTrace stage_trace(trace, "vocoder", "conv_pre");
        std::unique_ptr<VocoderConvPreGraphOwner> local_owner;
        VocoderConvPreGraphOwner * conv_pre_owner = nullptr;
        if (cache != nullptr) {
            ScopedTrace build_trace(trace, "vocoder.conv_pre", "owner_build");
            conv_pre_owner = &ensure_vocoder_conv_pre_owner(*cache, spec, model, frames);
        } else {
            ScopedTrace build_trace(trace, "vocoder.conv_pre", "owner_build");
            local_owner = build_vocoder_conv_pre_graph_owner(spec, model, frames);
            conv_pre_owner = local_owner.get();
        }
        current = run_vocoder_conv_pre_owner(*conv_pre_owner, model, decoder_inputs, trace);
    }
    int64_t current_frames = frames;
    for (int stage = 0; stage < static_cast<int>(spec.vocoder.upsample_rates.size()); ++stage) {
        ScopedTrace stage_trace(trace, "vocoder", "upsample_resblock_stage" + std::to_string(stage));
        if (backend_uses_cuda(model.backend)) {
            {
                ScopedTrace split_trace(trace, "vocoder.upsample_resblock_stage" + std::to_string(stage), "upsample_split");
                if (cache != nullptr) {
                    VocoderUpsampleGraphOwner & upsample_owner =
                        ensure_vocoder_split_upsample_owner(*cache, spec, model, stage, current_frames);
                    current = run_vocoder_upsample_owner(upsample_owner, model, current);
                } else {
                    current = run_vocoder_upsample(spec, model, current, stage, current_frames);
                }
            }
            current_frames *= spec.vocoder.upsample_rates[static_cast<size_t>(stage)];
            const int kernel_count = static_cast<int>(spec.vocoder.resblock_kernel_sizes.size());
            if (kernel_count <= 0) {
                throw Error("vocoder split stage requires at least one resblock kernel");
            }
            std::vector<float> total;
            for (int kernel_index = 0; kernel_index < kernel_count; ++kernel_index) {
                const int block_index = stage * kernel_count + kernel_index;
                std::vector<float> branch;
                {
                    ScopedTrace split_trace(
                        trace,
                        "vocoder.upsample_resblock_stage" + std::to_string(stage),
                        "amp_block" + std::to_string(kernel_index));
                    if (cache != nullptr) {
                        VocoderAmpBlockGraphOwner & amp_owner =
                            ensure_vocoder_split_amp_block_owner(*cache, spec, model, stage, kernel_index, current_frames);
                        branch = run_vocoder_amp_block_owner(amp_owner, model, current);
                    } else {
                        branch = run_vocoder_amp_block1(
                            spec,
                            model,
                            current,
                            block_index,
                            kernel_index,
                            current_frames);
                    }
                }
                if (total.empty()) {
                    total = std::move(branch);
                } else if (total.size() != branch.size()) {
                    throw Error("vocoder split stage branch output size mismatch");
                } else {
                    for (size_t i = 0; i < total.size(); ++i) {
                        total[i] += branch[i];
                    }
                }
            }
            const float inv = 1.0f / static_cast<float>(kernel_count);
            for (float & value : total) {
                value *= inv;
            }
            current = std::move(total);
            continue;
        }
        std::unique_ptr<VocoderUpsampleResblockStageOwner> local_owner;
        VocoderUpsampleResblockStageOwner * stage_owner = nullptr;
        if (cache != nullptr) {
            ScopedTrace build_trace(trace, "vocoder.upsample_resblock_stage" + std::to_string(stage), "owner_build");
            stage_owner = &ensure_vocoder_stage_owner(*cache, spec, model, stage, current_frames);
        } else {
            ScopedTrace build_trace(trace, "vocoder.upsample_resblock_stage" + std::to_string(stage), "owner_build");
            local_owner = build_vocoder_upsample_resblock_stage_owner(spec, model, stage, current_frames);
            stage_owner = local_owner.get();
        }
        current = run_vocoder_upsample_resblock_stage_owner(*stage_owner, model, current, trace);
        current_frames = stage_owner->output_frames;
    }
    std::vector<float> waveform;
    {
        ScopedTrace stage_trace(trace, "vocoder", "tail");
        std::unique_ptr<VocoderTailGraphOwner> local_owner;
        VocoderTailGraphOwner * tail_owner = nullptr;
        if (cache != nullptr) {
            ScopedTrace build_trace(trace, "vocoder.tail", "owner_build");
            tail_owner = &ensure_vocoder_tail_owner(*cache, spec, model, current_frames);
        } else {
            ScopedTrace build_trace(trace, "vocoder.tail", "owner_build");
            local_owner = build_vocoder_tail_graph_owner(spec, model, current_frames);
            tail_owner = local_owner.get();
        }
        waveform = run_vocoder_tail_owner(*tail_owner, model, current, trace);
    }
    const int64_t expected_samples = frames * vocoder_hop_size(spec.vocoder);
    if (static_cast<int64_t>(waveform.size()) != expected_samples) {
        throw Error("vocoder decoder window waveform size does not match frame count * hop size");
    }
    return waveform;
}

Audio run_audio_vae_decode_generated_latents(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const LatentGenerationInfo & latent,
    const std::function<void(const TraceEvent &)> * trace,
    std::shared_ptr<void> * decode_cache,
    const bool use_fused_window) {
    ScopedTrace total_trace(trace, "vocoder", "total");
    if (latent.emitted_audio_patch_count <= 0) {
        throw Error("vocoder decode requires at least one generated audio patch");
    }
    if (latent.patch_size != spec.patch_size || latent.latent_dim != spec.latent_dim) {
        throw Error("vocoder decode latent metadata does not match model spec");
    }
    const int64_t patch_values = static_cast<int64_t>(spec.patch_size) * static_cast<int64_t>(spec.latent_dim);
    const int64_t expected_values = latent.emitted_audio_patch_count * patch_values;
    if (patch_values <= 0 || static_cast<int64_t>(latent.audio_patches_denormalized.size()) != expected_values) {
        throw Error("vocoder decode latent payload size must match patch_count * patch_size * latent_dim");
    }

    require_generated_vocoder_tensor_inventory(spec, model);

    const int64_t frames = latent.emitted_audio_patch_count * static_cast<int64_t>(spec.patch_size);
    const int64_t hop = vocoder_hop_size(spec.vocoder);
    const int64_t sample_count = frames * hop;
    if (sample_count <= 0) {
        throw Error("vocoder decode produced a non-positive sample count");
    }

    VocoderDecodeOwnerCache * cache = nullptr;
    if (decode_cache != nullptr) {
        cache = &require_vocoder_decode_cache(decode_cache, model);
    }
    std::vector<float> decoder_inputs;
    {
        ScopedTrace stage_trace(trace, "vocoder", "decoder_input");
        std::unique_ptr<VocoderDecoderInputStepOwner> local_owner;
        VocoderDecoderInputStepOwner * decoder_owner = nullptr;
        if (cache != nullptr) {
            ScopedTrace build_trace(trace, "vocoder.decoder_input", "owner_build");
            decoder_owner = &ensure_vocoder_decoder_input_owner(*cache, spec, model);
        } else {
            ScopedTrace build_trace(trace, "vocoder.decoder_input", "owner_build");
            local_owner = build_vocoder_decoder_input_step_owner(spec, model);
            decoder_owner = local_owner.get();
        }
        decoder_inputs = run_vocoder_decoder_inputs_owner(
            *decoder_owner,
            model,
            latent.audio_patches_denormalized,
            frames,
            nullptr,
            nullptr,
            trace);
    }
    std::vector<float> waveform = decode_vocoder_decoder_inputs_to_waveform(
        spec,
        model,
        decoder_inputs,
        frames,
        trace,
        decode_cache,
        use_fused_window);
    if (static_cast<int64_t>(waveform.size()) != sample_count) {
        throw Error("vocoder waveform size does not match generated frame count * hop size");
    }

    Audio audio;
    audio.sample_rate = spec.vocoder.sample_rate;
    audio.samples = std::move(waveform);
    return audio;
}

#include "audio_vae_stream.inc"

} // namespace dots_tts

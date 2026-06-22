#include "dots_tts_internal.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <algorithm>
#include <array>
#include <string>
#include <utility>
#include <vector>

namespace dots_tts {
namespace {

ggml_tensor * bn2d(
    ggml_context * ctx,
    ggml_tensor * cur,
    ggml_tensor * scale,
    ggml_tensor * bias,
    const int64_t channels) {
    ggml_tensor * scale_4d = ggml_reshape_4d(ctx, scale, 1, 1, channels, 1);
    ggml_tensor * bias_4d = ggml_reshape_4d(ctx, bias, 1, 1, channels, 1);
    return ggml_add(ctx, ggml_mul(ctx, cur, scale_4d), bias_4d);
}

ggml_tensor * bn1d(
    ggml_context * ctx,
    ggml_tensor * cur,
    ggml_tensor * scale,
    ggml_tensor * bias,
    const int64_t channels) {
    ggml_tensor * scale_3d = ggml_reshape_3d(ctx, scale, 1, channels, 1);
    ggml_tensor * bias_3d = ggml_reshape_3d(ctx, bias, 1, channels, 1);
    return ggml_add(ctx, ggml_mul(ctx, cur, scale_3d), bias_3d);
}

ggml_tensor * bias1d(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * bias, const int64_t channels) {
    ggml_tensor * bias_3d = ggml_reshape_3d(ctx, bias, 1, channels, 1);
    return ggml_add(ctx, cur, bias_3d);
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
        ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1]),
        ggml_reshape_2d(ctx, kernel, kernel->ne[0] * kernel->ne[1], kernel->ne[2]));
    return ggml_reshape_3d(ctx, out, im2col->ne[1], kernel->ne[2], im2col->ne[2]);
}

bool starts_with(const std::string & value, const std::string & prefix) {
    return value.size() >= prefix.size() && value.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(const std::string & value, const std::string & suffix) {
    return value.size() >= suffix.size() && value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

uint32_t rotl32(const uint32_t value, const int bits) {
    return (value << bits) | (value >> (32 - bits));
}

std::string sha1_hex10(const std::string & text) {
    std::vector<uint8_t> msg(text.begin(), text.end());
    const uint64_t bit_len = static_cast<uint64_t>(msg.size()) * 8;
    msg.push_back(0x80);
    while ((msg.size() % 64) != 56) {
        msg.push_back(0);
    }
    for (int shift = 56; shift >= 0; shift -= 8) {
        msg.push_back(static_cast<uint8_t>((bit_len >> shift) & 0xff));
    }
    uint32_t h0 = 0x67452301;
    uint32_t h1 = 0xefcdab89;
    uint32_t h2 = 0x98badcfe;
    uint32_t h3 = 0x10325476;
    uint32_t h4 = 0xc3d2e1f0;
    for (size_t chunk = 0; chunk < msg.size(); chunk += 64) {
        std::array<uint32_t, 80> w{};
        for (int i = 0; i < 16; ++i) {
            const size_t j = chunk + static_cast<size_t>(i) * 4;
            w[static_cast<size_t>(i)] =
                (static_cast<uint32_t>(msg[j]) << 24) |
                (static_cast<uint32_t>(msg[j + 1]) << 16) |
                (static_cast<uint32_t>(msg[j + 2]) << 8) |
                static_cast<uint32_t>(msg[j + 3]);
        }
        for (int i = 16; i < 80; ++i) {
            w[static_cast<size_t>(i)] = rotl32(
                w[static_cast<size_t>(i - 3)] ^
                    w[static_cast<size_t>(i - 8)] ^
                    w[static_cast<size_t>(i - 14)] ^
                    w[static_cast<size_t>(i - 16)],
                1);
        }
        uint32_t a = h0;
        uint32_t b = h1;
        uint32_t c = h2;
        uint32_t d = h3;
        uint32_t e = h4;
        for (int i = 0; i < 80; ++i) {
            uint32_t f = 0;
            uint32_t k = 0;
            if (i < 20) {
                f = (b & c) | ((~b) & d);
                k = 0x5a827999;
            } else if (i < 40) {
                f = b ^ c ^ d;
                k = 0x6ed9eba1;
            } else if (i < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8f1bbcdc;
            } else {
                f = b ^ c ^ d;
                k = 0xca62c1d6;
            }
            const uint32_t temp = rotl32(a, 5) + f + e + k + w[static_cast<size_t>(i)];
            e = d;
            d = c;
            c = rotl32(b, 30);
            b = a;
            a = temp;
        }
        h0 += a;
        h1 += b;
        h2 += c;
        h3 += d;
        h4 += e;
    }
    const std::array<uint32_t, 5> digest{h0, h1, h2, h3, h4};
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(40);
    for (const uint32_t word : digest) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(hex[(word >> shift) & 0xf]);
        }
    }
    return out.substr(0, 10);
}

std::string shorten_gguf_name(const std::string & source_name, const std::string & mapped) {
    constexpr size_t gguf_tensor_name_max_bytes = 63;
    if (mapped.size() <= gguf_tensor_name_max_bytes) {
        return mapped;
    }
    const std::string digest = sha1_hex10(source_name);
    const size_t prefix_bytes = gguf_tensor_name_max_bytes - 1 - digest.size();
    std::string prefix = mapped.substr(0, std::min(prefix_bytes, mapped.size()));
    while (!prefix.empty() && prefix.back() == '.') {
        prefix.pop_back();
    }
    return prefix + "." + digest;
}

std::string speaker_tensor_name(DotsTtsLoadedModel & model, const std::string & source_name) {
    const std::string direct = shorten_gguf_name(source_name, "speaker." + source_name);
    if (model.tensors.find(direct) != model.tensors.end()) {
        return direct;
    }
    const std::string unshortened = "speaker." + source_name;
    const size_t start = std::min<size_t>(53, unshortened.size());
    for (size_t len = start; len >= 24; --len) {
        std::string prefix = unshortened.substr(0, len);
        while (!prefix.empty() && prefix.back() == '.') {
            prefix.pop_back();
        }
        const std::string match_prefix = prefix + ".";
        std::string found;
        for (const auto & item : model.tensors) {
            if (!starts_with(item.first, match_prefix)) {
                continue;
            }
            if (!found.empty()) {
                found.clear();
                break;
            }
            found = item.first;
        }
        if (!found.empty()) {
            return found;
        }
        if (len == 24) {
            break;
        }
    }
    throw Error("GGUF tensor is not loaded: " + unshortened);
}

ggml_tensor * require_speaker_tensor(DotsTtsLoadedModel & model, const std::string & source_name) {
    return model.require_tensor(speaker_tensor_name(model, source_name));
}

std::vector<float> fold_batch_norm_1d(
    DotsTtsLoadedModel & model,
    const std::string & prefix,
    const int64_t channels,
    const bool bias_out) {
    ggml_tensor * gamma = model.require_tensor(prefix + ".weight");
    ggml_tensor * beta = model.require_tensor(prefix + ".bias");
    ggml_tensor * mean = model.require_tensor(prefix + ".running_mean");
    ggml_tensor * var = model.require_tensor(prefix + ".running_var");
    validate_ne(prefix + ".weight", tensor_ne(gamma), {channels, 1, 1, 1});
    validate_ne(prefix + ".bias", tensor_ne(beta), {channels, 1, 1, 1});
    validate_ne(prefix + ".running_mean", tensor_ne(mean), {channels, 1, 1, 1});
    validate_ne(prefix + ".running_var", tensor_ne(var), {channels, 1, 1, 1});

    std::vector<float> gamma_host(static_cast<size_t>(channels));
    std::vector<float> beta_host(static_cast<size_t>(channels));
    std::vector<float> mean_host(static_cast<size_t>(channels));
    std::vector<float> var_host(static_cast<size_t>(channels));
    ggml_backend_tensor_get(gamma, gamma_host.data(), 0, gamma_host.size() * sizeof(float));
    ggml_backend_tensor_get(beta, beta_host.data(), 0, beta_host.size() * sizeof(float));
    ggml_backend_tensor_get(mean, mean_host.data(), 0, mean_host.size() * sizeof(float));
    ggml_backend_tensor_get(var, var_host.data(), 0, var_host.size() * sizeof(float));

    std::vector<float> out(static_cast<size_t>(channels));
    for (int64_t i = 0; i < channels; ++i) {
        const float scale = gamma_host[static_cast<size_t>(i)] /
            std::sqrt(var_host[static_cast<size_t>(i)] + 1e-5f);
        out[static_cast<size_t>(i)] =
            bias_out ? beta_host[static_cast<size_t>(i)] - mean_host[static_cast<size_t>(i)] * scale : scale;
    }
    return out;
}

std::vector<float> fold_speaker_batch_norm_1d(
    DotsTtsLoadedModel & model,
    const std::string & source_prefix,
    const int64_t channels,
    const bool bias_out) {
    ggml_tensor * gamma = require_speaker_tensor(model, source_prefix + ".weight");
    ggml_tensor * beta = require_speaker_tensor(model, source_prefix + ".bias");
    ggml_tensor * mean = require_speaker_tensor(model, source_prefix + ".running_mean");
    ggml_tensor * var = require_speaker_tensor(model, source_prefix + ".running_var");
    validate_ne(source_prefix + ".weight", tensor_ne(gamma), {channels, 1, 1, 1});
    validate_ne(source_prefix + ".bias", tensor_ne(beta), {channels, 1, 1, 1});
    validate_ne(source_prefix + ".running_mean", tensor_ne(mean), {channels, 1, 1, 1});
    validate_ne(source_prefix + ".running_var", tensor_ne(var), {channels, 1, 1, 1});

    std::vector<float> gamma_host(static_cast<size_t>(channels));
    std::vector<float> beta_host(static_cast<size_t>(channels));
    std::vector<float> mean_host(static_cast<size_t>(channels));
    std::vector<float> var_host(static_cast<size_t>(channels));
    ggml_backend_tensor_get(gamma, gamma_host.data(), 0, gamma_host.size() * sizeof(float));
    ggml_backend_tensor_get(beta, beta_host.data(), 0, beta_host.size() * sizeof(float));
    ggml_backend_tensor_get(mean, mean_host.data(), 0, mean_host.size() * sizeof(float));
    ggml_backend_tensor_get(var, var_host.data(), 0, var_host.size() * sizeof(float));

    std::vector<float> out(static_cast<size_t>(channels));
    for (int64_t i = 0; i < channels; ++i) {
        const float scale = gamma_host[static_cast<size_t>(i)] /
            std::sqrt(var_host[static_cast<size_t>(i)] + 1e-5f);
        out[static_cast<size_t>(i)] =
            bias_out ? beta_host[static_cast<size_t>(i)] - mean_host[static_cast<size_t>(i)] * scale : scale;
    }
    return out;
}

std::pair<std::vector<float>, std::vector<float>> fold_batch_norm_pair(
    DotsTtsLoadedModel & model,
    const std::string & prefix,
    const int64_t channels) {
    return {
        fold_batch_norm_1d(model, prefix, channels, false),
        fold_batch_norm_1d(model, prefix, channels, true),
    };
}

std::pair<std::vector<float>, std::vector<float>> fold_speaker_batch_norm_pair(
    DotsTtsLoadedModel & model,
    const std::string & source_prefix,
    const int64_t channels) {
    return {
        fold_speaker_batch_norm_1d(model, source_prefix, channels, false),
        fold_speaker_batch_norm_1d(model, source_prefix, channels, true),
    };
}

std::pair<std::vector<float>, std::vector<float>> fold_speaker_batch_norm_no_affine_pair(
    DotsTtsLoadedModel & model,
    const std::string & source_prefix,
    const int64_t channels) {
    ggml_tensor * mean = require_speaker_tensor(model, source_prefix + ".running_mean");
    ggml_tensor * var = require_speaker_tensor(model, source_prefix + ".running_var");
    validate_ne(source_prefix + ".running_mean", tensor_ne(mean), {channels, 1, 1, 1});
    validate_ne(source_prefix + ".running_var", tensor_ne(var), {channels, 1, 1, 1});
    std::vector<float> mean_host(static_cast<size_t>(channels));
    std::vector<float> var_host(static_cast<size_t>(channels));
    ggml_backend_tensor_get(mean, mean_host.data(), 0, mean_host.size() * sizeof(float));
    ggml_backend_tensor_get(var, var_host.data(), 0, var_host.size() * sizeof(float));
    std::vector<float> scale(static_cast<size_t>(channels));
    std::vector<float> bias(static_cast<size_t>(channels));
    for (int64_t i = 0; i < channels; ++i) {
        scale[static_cast<size_t>(i)] = 1.0f / std::sqrt(var_host[static_cast<size_t>(i)] + 1e-5f);
        bias[static_cast<size_t>(i)] = -mean_host[static_cast<size_t>(i)] * scale[static_cast<size_t>(i)];
    }
    return {scale, bias};
}

void set_bn_pair(
    ggml_tensor * scale,
    ggml_tensor * bias,
    const std::pair<std::vector<float>, std::vector<float>> & values) {
    ggml_backend_tensor_set(scale, values.first.data(), 0, values.first.size() * sizeof(float));
    ggml_backend_tensor_set(bias, values.second.data(), 0, values.second.size() * sizeof(float));
}

std::vector<float> read_tensor_f32(ggml_tensor * tensor, const size_t count) {
    std::vector<float> values(count);
    ggml_backend_tensor_get(tensor, values.data(), 0, values.size() * sizeof(float));
    return values;
}

void set_tensor_from_model(ggml_tensor * dst, ggml_tensor * src) {
    const size_t bytes = ggml_nbytes(src);
    if (ggml_nbytes(dst) != bytes) {
        throw Error("CAMPPlus tensor byte-size mismatch while copying model tensor");
    }
    std::vector<uint8_t> values(bytes);
    ggml_backend_tensor_get(src, values.data(), 0, values.size());
    ggml_backend_tensor_set(dst, values.data(), 0, values.size());
}

ggml_tensor * require_conv2d_weight(
    DotsTtsLoadedModel & model,
    const std::string & name,
    const int64_t kernel,
    const int64_t in_channels,
    const int64_t out_channels) {
    ggml_tensor * tensor = model.require_tensor(name);
    validate_ne(name, tensor_ne(tensor), {kernel, kernel, in_channels, out_channels});
    return tensor;
}

ggml_tensor * fcm_resblock(
    ggml_context * ctx,
    DotsTtsLoadedModel & model,
    ggml_tensor * cur,
    const std::string & block_prefix,
    const int64_t stride,
    const int64_t channels,
    ggml_tensor * bn1_scale,
    ggml_tensor * bn1_bias,
    ggml_tensor * bn2_scale,
    ggml_tensor * bn2_bias,
    ggml_tensor * shortcut_scale,
    ggml_tensor * shortcut_bias) {
    ggml_tensor * residual = cur;
    ggml_tensor * conv1_weight = require_conv2d_weight(model, block_prefix + ".conv1.weight", 3, channels, channels);
    ggml_tensor * conv2_weight = require_conv2d_weight(model, block_prefix + ".conv2.weight", 3, channels, channels);
    ggml_tensor * out = ggml_conv_2d(ctx, conv1_weight, cur, stride, 1, 1, 1, 1, 1);
    out = ggml_relu(ctx, bn2d(ctx, out, bn1_scale, bn1_bias, channels));
    out = ggml_conv_2d(ctx, conv2_weight, out, 1, 1, 1, 1, 1, 1);
    out = bn2d(ctx, out, bn2_scale, bn2_bias, channels);
    if (stride != 1) {
        if (shortcut_scale == nullptr || shortcut_bias == nullptr) {
            throw Error("CAMPPlus FCM stride block requires shortcut BN");
        }
        ggml_tensor * shortcut_weight = require_conv2d_weight(
            model,
            block_prefix + ".shortcut.0.weight",
            1,
            channels,
            channels);
        residual = ggml_conv_2d(ctx, shortcut_weight, cur, stride, 1, 0, 0, 1, 1);
        residual = bn2d(ctx, residual, shortcut_scale, shortcut_bias, channels);
    }
    return ggml_relu(ctx, ggml_add(ctx, out, residual));
}

ggml_tensor * fcm_resblock_with_weights(
    ggml_context * ctx,
    ggml_tensor * cur,
    ggml_tensor * conv1_weight,
    ggml_tensor * conv2_weight,
    ggml_tensor * shortcut_weight,
    const int64_t stride,
    const int64_t channels,
    ggml_tensor * bn1_scale,
    ggml_tensor * bn1_bias,
    ggml_tensor * bn2_scale,
    ggml_tensor * bn2_bias,
    ggml_tensor * shortcut_scale,
    ggml_tensor * shortcut_bias) {
    ggml_tensor * residual = cur;
    ggml_tensor * out = ggml_conv_2d(ctx, conv1_weight, cur, stride, 1, 1, 1, 1, 1);
    out = ggml_relu(ctx, bn2d(ctx, out, bn1_scale, bn1_bias, channels));
    out = ggml_conv_2d(ctx, conv2_weight, out, 1, 1, 1, 1, 1, 1);
    out = bn2d(ctx, out, bn2_scale, bn2_bias, channels);
    if (stride != 1) {
        if (shortcut_weight == nullptr || shortcut_scale == nullptr || shortcut_bias == nullptr) {
            throw Error("CAMPPlus FCM weighted stride block requires shortcut inputs");
        }
        residual = ggml_conv_2d(ctx, shortcut_weight, cur, stride, 1, 0, 0, 1, 1);
        residual = bn2d(ctx, residual, shortcut_scale, shortcut_bias, channels);
    }
    return ggml_relu(ctx, ggml_add(ctx, out, residual));
}

std::vector<float> conv2d_kernel_swap_host(
    ggml_tensor * src,
    const int64_t kernel,
    const int64_t in_channels,
    const int64_t out_channels) {
    const size_t count =
        static_cast<size_t>(kernel) * static_cast<size_t>(kernel) *
        static_cast<size_t>(in_channels) * static_cast<size_t>(out_channels);
    std::vector<float> raw(count);
    ggml_backend_tensor_get(src, raw.data(), 0, raw.size() * sizeof(float));
    std::vector<float> out(count);
    for (int64_t oc = 0; oc < out_channels; ++oc) {
        for (int64_t ic = 0; ic < in_channels; ++ic) {
            for (int64_t kh = 0; kh < kernel; ++kh) {
                for (int64_t kw = 0; kw < kernel; ++kw) {
                    const size_t src_index =
                        static_cast<size_t>(kw) +
                        static_cast<size_t>(kernel) * static_cast<size_t>(kh) +
                        static_cast<size_t>(kernel * kernel) * static_cast<size_t>(ic) +
                        static_cast<size_t>(kernel * kernel * in_channels) * static_cast<size_t>(oc);
                    const size_t dst_index =
                        static_cast<size_t>(kh) +
                        static_cast<size_t>(kernel) * static_cast<size_t>(kw) +
                        static_cast<size_t>(kernel * kernel) * static_cast<size_t>(ic) +
                        static_cast<size_t>(kernel * kernel * in_channels) * static_cast<size_t>(oc);
                    out[dst_index] = raw[src_index];
                }
            }
        }
    }
    return out;
}

std::vector<float> source_fbank_to_ggml_4d(const std::vector<float> & fbank, const int64_t frames, const int64_t freq_bins) {
    if (fbank.size() != static_cast<size_t>(frames) * static_cast<size_t>(freq_bins)) {
        throw Error("CAMPPlus fbank size must be frames * freq_bins");
    }
    std::vector<float> out(fbank.size());
    for (int64_t frame = 0; frame < frames; ++frame) {
        for (int64_t freq = 0; freq < freq_bins; ++freq) {
            out[static_cast<size_t>(freq) + static_cast<size_t>(freq_bins) * static_cast<size_t>(frame)] =
                fbank[static_cast<size_t>(frame) * static_cast<size_t>(freq_bins) + static_cast<size_t>(freq)];
        }
    }
    return out;
}

std::vector<float> ggml_4d_to_source_fcm(
    const std::vector<float> & values,
    const int64_t freq_bins,
    const int64_t frames,
    const int64_t channels) {
    if (values.size() != static_cast<size_t>(freq_bins) * static_cast<size_t>(frames) * static_cast<size_t>(channels)) {
        throw Error("CAMPPlus output size must be freq_bins * frames * channels");
    }
    std::vector<float> out(values.size());
    for (int64_t frame = 0; frame < frames; ++frame) {
        for (int64_t freq = 0; freq < freq_bins; ++freq) {
            for (int64_t ch = 0; ch < channels; ++ch) {
                const size_t ggml_index =
                    static_cast<size_t>(freq) +
                    static_cast<size_t>(freq_bins) * static_cast<size_t>(frame) +
                    static_cast<size_t>(freq_bins) * static_cast<size_t>(frames) * static_cast<size_t>(ch);
                const size_t source_index =
                    (static_cast<size_t>(frame) * static_cast<size_t>(freq_bins) + static_cast<size_t>(freq)) *
                    static_cast<size_t>(channels) + static_cast<size_t>(ch);
                out[source_index] = values[ggml_index];
            }
        }
    }
    return out;
}

std::vector<float> source_time_channels_to_ggml_3d(
    const std::vector<float> & values,
    const int64_t frames,
    const int64_t channels) {
    if (values.size() != static_cast<size_t>(frames) * static_cast<size_t>(channels)) {
        throw Error("CAMPPlus 1D input size must be frames * channels");
    }
    std::vector<float> out(values.size());
    for (int64_t frame = 0; frame < frames; ++frame) {
        for (int64_t ch = 0; ch < channels; ++ch) {
            out[static_cast<size_t>(frame) + static_cast<size_t>(frames) * static_cast<size_t>(ch)] =
                values[static_cast<size_t>(frame) * static_cast<size_t>(channels) + static_cast<size_t>(ch)];
        }
    }
    return out;
}

std::vector<float> ggml_3d_to_source_time_channels(
    const std::vector<float> & values,
    const int64_t frames,
    const int64_t channels) {
    if (values.size() != static_cast<size_t>(frames) * static_cast<size_t>(channels)) {
        throw Error("CAMPPlus 1D output size must be frames * channels");
    }
    std::vector<float> out(values.size());
    for (int64_t frame = 0; frame < frames; ++frame) {
        for (int64_t ch = 0; ch < channels; ++ch) {
            out[static_cast<size_t>(frame) * static_cast<size_t>(channels) + static_cast<size_t>(ch)] =
                values[static_cast<size_t>(frame) + static_cast<size_t>(frames) * static_cast<size_t>(ch)];
        }
    }
    return out;
}

std::vector<float> seg_avg_pool_expand_source(
    const std::vector<float> & values,
    const int64_t frames,
    const int64_t channels,
    const int64_t seg_len = 100) {
    if (frames <= 0 || channels <= 0 || seg_len <= 0) {
        throw Error("CAMPPlus seg_avg_pool requires positive frames, channels, and seg_len");
    }
    if (values.size() != static_cast<size_t>(frames) * static_cast<size_t>(channels)) {
        throw Error("CAMPPlus seg_avg_pool input size must be frames * channels");
    }
    std::vector<float> out(values.size(), 0.0f);
    for (int64_t start = 0; start < frames; start += seg_len) {
        const int64_t end = std::min(start + seg_len, frames);
        const int64_t count = end - start;
        for (int64_t ch = 0; ch < channels; ++ch) {
            double sum = 0.0;
            for (int64_t frame = start; frame < end; ++frame) {
                sum += values[static_cast<size_t>(frame) * static_cast<size_t>(channels) + static_cast<size_t>(ch)];
            }
            const float mean = static_cast<float>(sum / static_cast<double>(count));
            for (int64_t frame = start; frame < end; ++frame) {
                out[static_cast<size_t>(frame) * static_cast<size_t>(channels) + static_cast<size_t>(ch)] = mean;
            }
        }
    }
    return out;
}

std::vector<float> concat_time_channels_source(
    const std::vector<float> & left,
    const int64_t left_channels,
    const std::vector<float> & right,
    const int64_t right_channels,
    const int64_t frames) {
    if (frames <= 0 || left_channels <= 0 || right_channels <= 0) {
        throw Error("CAMPPlus concat requires positive frames and channels");
    }
    if (left.size() != static_cast<size_t>(frames) * static_cast<size_t>(left_channels) ||
        right.size() != static_cast<size_t>(frames) * static_cast<size_t>(right_channels)) {
        throw Error("CAMPPlus concat input sizes do not match frames * channels");
    }
    std::vector<float> out(static_cast<size_t>(frames) * static_cast<size_t>(left_channels + right_channels));
    for (int64_t frame = 0; frame < frames; ++frame) {
        const size_t out_base = static_cast<size_t>(frame) * static_cast<size_t>(left_channels + right_channels);
        const size_t left_base = static_cast<size_t>(frame) * static_cast<size_t>(left_channels);
        const size_t right_base = static_cast<size_t>(frame) * static_cast<size_t>(right_channels);
        std::copy(left.begin() + static_cast<ptrdiff_t>(left_base),
                  left.begin() + static_cast<ptrdiff_t>(left_base + static_cast<size_t>(left_channels)),
                  out.begin() + static_cast<ptrdiff_t>(out_base));
        std::copy(right.begin() + static_cast<ptrdiff_t>(right_base),
                  right.begin() + static_cast<ptrdiff_t>(right_base + static_cast<size_t>(right_channels)),
                  out.begin() + static_cast<ptrdiff_t>(out_base + static_cast<size_t>(left_channels)));
    }
    return out;
}

std::vector<float> fcm_head_to_tdnn_input(const std::vector<float> & fcm, const int64_t frames) {
    constexpr int64_t freq_bins = 10;
    constexpr int64_t channels = 32;
    if (fcm.size() != static_cast<size_t>(frames) * static_cast<size_t>(freq_bins) * static_cast<size_t>(channels)) {
        throw Error("CAMPPlus FCM head output must be frames * 10 * 32");
    }
    std::vector<float> out(static_cast<size_t>(frames) * static_cast<size_t>(freq_bins) * static_cast<size_t>(channels));
    for (int64_t frame = 0; frame < frames; ++frame) {
        for (int64_t ch = 0; ch < channels; ++ch) {
            for (int64_t freq = 0; freq < freq_bins; ++freq) {
                const size_t src =
                    (static_cast<size_t>(frame) * static_cast<size_t>(freq_bins) + static_cast<size_t>(freq)) *
                        static_cast<size_t>(channels) +
                    static_cast<size_t>(ch);
                const size_t dst =
                    static_cast<size_t>(frame) * static_cast<size_t>(channels * freq_bins) +
                    static_cast<size_t>(ch * freq_bins + freq);
                out[dst] = fcm[src];
            }
        }
    }
    return out;
}

} // namespace

void touch_campplus_component() {}

std::vector<float> run_campplus_fcm_conv1_debug(
    const DotsTtsSpec &,
    DotsTtsLoadedModel & model,
    const std::vector<float> & fbank,
    const int64_t frames) {
    constexpr int64_t freq_bins = 80;
    constexpr int64_t channels = 32;
    if (frames <= 0) {
        throw Error("CAMPPlus FCM conv1 debug requires positive frames");
    }
    ggml_tensor * conv_weight = model.require_tensor("speaker.model.head.conv1.weight");
    validate_ne("speaker.model.head.conv1.weight", tensor_ne(conv_weight), {3, 3, 1, channels});
    const std::vector<float> bn_scale_host = fold_batch_norm_1d(model, "speaker.model.head.bn1", channels, false);
    const std::vector<float> bn_bias_host = fold_batch_norm_1d(model, "speaker.model.head.bn1", channels, true);

    const size_t mem_size = 128 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create CAMPPlus FCM conv1 context");
    }

    ggml_tensor * input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, freq_bins, frames, 1, 1);
    ggml_set_name(input, "dots.speaker.campplus.fcm.conv1_bn_relu.fbank");
    ggml_set_input(input);
    ggml_tensor * bn_scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
    ggml_set_name(bn_scale, "dots.speaker.campplus.fcm.conv1_bn_relu.bn_scale");
    ggml_set_input(bn_scale);
    ggml_tensor * bn_bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
    ggml_set_name(bn_bias, "dots.speaker.campplus.fcm.conv1_bn_relu.bn_bias");
    ggml_set_input(bn_bias);

    ggml_tensor * cur = ggml_conv_2d(ctx, conv_weight, input, 1, 1, 1, 1, 1, 1);
    cur = bn2d(ctx, cur, bn_scale, bn_bias, channels);
    cur = ggml_relu(ctx, cur);
    ggml_tensor * output = ggml_dup(ctx, cur);
    ggml_set_name(output, "dots.speaker.campplus.fcm.conv1_bn_relu.output");
    ggml_set_output(output);
    validate_ne("speaker.campplus.fcm.conv1_bn_relu.output", tensor_ne(output), {freq_bins, frames, channels, 1});

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate CAMPPlus FCM conv1 graph tensors");
    }
    const std::vector<float> input_ggml = source_fbank_to_ggml_4d(fbank, frames, freq_bins);
    ggml_backend_tensor_set(input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    ggml_backend_tensor_set(bn_scale, bn_scale_host.data(), 0, bn_scale_host.size() * sizeof(float));
    ggml_backend_tensor_set(bn_bias, bn_bias_host.data(), 0, bn_bias_host.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("CAMPPlus FCM conv1 graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(freq_bins) * static_cast<size_t>(frames) * static_cast<size_t>(channels));
    ggml_backend_tensor_get(output, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ggml_4d_to_source_fcm(out_ggml, freq_bins, frames, channels);
}

std::vector<float> run_campplus_fcm_head_debug(
    const DotsTtsSpec &,
    DotsTtsLoadedModel & model,
    const std::vector<float> & fbank,
    const int64_t frames) {
    constexpr int64_t freq_bins = 80;
    constexpr int64_t out_freq_bins = 10;
    constexpr int64_t channels = 32;
    if (frames <= 0) {
        throw Error("CAMPPlus FCM head debug requires positive frames");
    }
    require_conv2d_weight(model, "speaker.model.head.conv1.weight", 3, 1, channels);
    require_conv2d_weight(model, "speaker.model.head.conv2.weight", 3, channels, channels);

    const std::pair<std::vector<float>, std::vector<float>> bn0 =
        fold_batch_norm_pair(model, "speaker.model.head.bn1", channels);
    const std::pair<std::vector<float>, std::vector<float>> bn1 =
        fold_batch_norm_pair(model, "speaker.model.head.layer1.0.bn1", channels);
    const std::pair<std::vector<float>, std::vector<float>> bn2 =
        fold_batch_norm_pair(model, "speaker.model.head.layer1.0.bn2", channels);
    const std::pair<std::vector<float>, std::vector<float>> bn3 =
        fold_batch_norm_pair(model, "speaker.model.head.layer1.0.shortcut.1", channels);
    const std::pair<std::vector<float>, std::vector<float>> bn4 =
        fold_batch_norm_pair(model, "speaker.model.head.layer1.1.bn1", channels);
    const std::pair<std::vector<float>, std::vector<float>> bn5 =
        fold_batch_norm_pair(model, "speaker.model.head.layer1.1.bn2", channels);
    const std::pair<std::vector<float>, std::vector<float>> bn6 =
        fold_batch_norm_pair(model, "speaker.model.head.layer2.0.bn1", channels);
    const std::pair<std::vector<float>, std::vector<float>> bn7 =
        fold_batch_norm_pair(model, "speaker.model.head.layer2.0.bn2", channels);
    const std::pair<std::vector<float>, std::vector<float>> bn8 =
        fold_batch_norm_pair(model, "speaker.model.head.layer2.0.shortcut.1", channels);
    const std::pair<std::vector<float>, std::vector<float>> bn9 =
        fold_batch_norm_pair(model, "speaker.model.head.layer2.1.bn1", channels);
    const std::pair<std::vector<float>, std::vector<float>> bn10 =
        fold_batch_norm_pair(model, "speaker.model.head.layer2.1.bn2", channels);
    const std::pair<std::vector<float>, std::vector<float>> bn11 =
        fold_batch_norm_pair(model, "speaker.model.head.bn2", channels);

    const size_t mem_size = 512 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create CAMPPlus FCM head context");
    }

    ggml_tensor * input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, freq_bins, frames, 1, 1);
    ggml_set_name(input, "dots.speaker.campplus.fcm.head.fbank");
    ggml_set_input(input);
    std::vector<ggml_tensor *> scales;
    std::vector<ggml_tensor *> biases;
    scales.reserve(12);
    biases.reserve(12);
    for (int i = 0; i < 12; ++i) {
        ggml_tensor * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
        ggml_set_name(scale, ("dots.speaker.campplus.fcm.head.bn" + std::to_string(i) + ".scale").c_str());
        ggml_set_input(scale);
        ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
        ggml_set_name(bias, ("dots.speaker.campplus.fcm.head.bn" + std::to_string(i) + ".bias").c_str());
        ggml_set_input(bias);
        scales.push_back(scale);
        biases.push_back(bias);
    }
    std::vector<ggml_tensor *> convs;
    convs.reserve(12);
    const int64_t kernels[12] = {3, 3, 3, 1, 3, 3, 3, 3, 1, 3, 3, 3};
    const int64_t in_chans[12] = {1, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32};
    for (int i = 0; i < 12; ++i) {
        ggml_tensor * weight = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kernels[i], kernels[i], in_chans[i], channels);
        ggml_set_input(weight);
        convs.push_back(weight);
    }

    ggml_tensor * cur = ggml_conv_2d(ctx, convs[0], input, 1, 1, 1, 1, 1, 1);
    cur = ggml_relu(ctx, bn2d(ctx, cur, scales[0], biases[0], channels));
    cur = fcm_resblock_with_weights(
        ctx,
        cur,
        convs[1],
        convs[2],
        convs[3],
        2,
        channels,
        scales[1],
        biases[1],
        scales[2],
        biases[2],
        scales[3],
        biases[3]);
    cur = fcm_resblock_with_weights(
        ctx,
        cur,
        convs[4],
        convs[5],
        nullptr,
        1,
        channels,
        scales[4],
        biases[4],
        scales[5],
        biases[5],
        nullptr,
        nullptr);
    cur = fcm_resblock_with_weights(
        ctx,
        cur,
        convs[6],
        convs[7],
        convs[8],
        2,
        channels,
        scales[6],
        biases[6],
        scales[7],
        biases[7],
        scales[8],
        biases[8]);
    cur = fcm_resblock_with_weights(
        ctx,
        cur,
        convs[9],
        convs[10],
        nullptr,
        1,
        channels,
        scales[9],
        biases[9],
        scales[10],
        biases[10],
        nullptr,
        nullptr);
    cur = ggml_conv_2d(ctx, convs[11], cur, 2, 1, 1, 1, 1, 1);
    cur = ggml_relu(ctx, bn2d(ctx, cur, scales[11], biases[11], channels));
    ggml_tensor * output = ggml_dup(ctx, cur);
    ggml_set_name(output, "dots.speaker.campplus.fcm.head.output");
    ggml_set_output(output);
    validate_ne("speaker.campplus.fcm.head.output", tensor_ne(output), {out_freq_bins, frames, channels, 1});

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 512, false);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate CAMPPlus FCM head graph tensors");
    }
    const std::vector<float> input_ggml = source_fbank_to_ggml_4d(fbank, frames, freq_bins);
    ggml_backend_tensor_set(input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    set_bn_pair(scales[0], biases[0], bn0);
    set_bn_pair(scales[1], biases[1], bn1);
    set_bn_pair(scales[2], biases[2], bn2);
    set_bn_pair(scales[3], biases[3], bn3);
    set_bn_pair(scales[4], biases[4], bn4);
    set_bn_pair(scales[5], biases[5], bn5);
    set_bn_pair(scales[6], biases[6], bn6);
    set_bn_pair(scales[7], biases[7], bn7);
    set_bn_pair(scales[8], biases[8], bn8);
    set_bn_pair(scales[9], biases[9], bn9);
    set_bn_pair(scales[10], biases[10], bn10);
    set_bn_pair(scales[11], biases[11], bn11);
    const std::string conv_names[12] = {
        "speaker.model.head.conv1.weight",
        "speaker.model.head.layer1.0.conv1.weight",
        "speaker.model.head.layer1.0.conv2.weight",
        "speaker.model.head.layer1.0.shortcut.0.weight",
        "speaker.model.head.layer1.1.conv1.weight",
        "speaker.model.head.layer1.1.conv2.weight",
        "speaker.model.head.layer2.0.conv1.weight",
        "speaker.model.head.layer2.0.conv2.weight",
        "speaker.model.head.layer2.0.shortcut.0.weight",
        "speaker.model.head.layer2.1.conv1.weight",
        "speaker.model.head.layer2.1.conv2.weight",
        "speaker.model.head.conv2.weight",
    };
    for (int i = 0; i < 12; ++i) {
        ggml_tensor * src = model.require_tensor(conv_names[i]);
        const std::vector<float> swapped = conv2d_kernel_swap_host(src, kernels[i], in_chans[i], channels);
        ggml_backend_tensor_set(convs[static_cast<size_t>(i)], swapped.data(), 0, swapped.size() * sizeof(float));
    }
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("CAMPPlus FCM head graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(out_freq_bins) * static_cast<size_t>(frames) * static_cast<size_t>(channels));
    ggml_backend_tensor_get(output, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ggml_4d_to_source_fcm(out_ggml, out_freq_bins, frames, channels);
}

std::vector<float> run_campplus_tdnn_debug(
    const DotsTtsSpec &,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    const int64_t frames) {
    constexpr int64_t in_channels = 320;
    constexpr int64_t out_channels = 128;
    constexpr int64_t kernel_size = 5;
    constexpr int64_t stride = 2;
    constexpr int64_t padding = 2;
    constexpr int64_t dilation = 1;
    if (frames <= 0) {
        throw Error("CAMPPlus TDNN debug requires positive frames");
    }
    const int64_t out_frames = (frames + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    ggml_tensor * weight = model.require_tensor("speaker.model.xvector.tdnn.linear.weight");
    validate_ne("speaker.model.xvector.tdnn.linear.weight", tensor_ne(weight), {kernel_size, in_channels, out_channels, 1});
    const std::pair<std::vector<float>, std::vector<float>> bn =
        fold_batch_norm_pair(model, "speaker.model.xvector.tdnn.nonlinear.batchnorm", out_channels);

    const size_t mem_size = 128 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create CAMPPlus TDNN context");
    }

    ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frames, in_channels, 1);
    ggml_set_name(input, "dots.speaker.campplus.tdnn.x");
    ggml_set_input(input);
    ggml_tensor * bn_scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out_channels);
    ggml_set_name(bn_scale, "dots.speaker.campplus.tdnn.bn_scale");
    ggml_set_input(bn_scale);
    ggml_tensor * bn_bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out_channels);
    ggml_set_name(bn_bias, "dots.speaker.campplus.tdnn.bn_bias");
    ggml_set_input(bn_bias);

    ggml_tensor * cur = conv_1d_f32(ctx, weight, input, stride, padding, dilation);
    cur = ggml_relu(ctx, bn1d(ctx, cur, bn_scale, bn_bias, out_channels));
    ggml_tensor * output = ggml_dup(ctx, cur);
    ggml_set_name(output, "dots.speaker.campplus.tdnn.output");
    ggml_set_output(output);
    validate_ne("speaker.campplus.tdnn.output", tensor_ne(output), {out_frames, out_channels, 1, 1});

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 96, false);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate CAMPPlus TDNN graph tensors");
    }
    const std::vector<float> input_ggml = source_time_channels_to_ggml_3d(values, frames, in_channels);
    ggml_backend_tensor_set(input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    set_bn_pair(bn_scale, bn_bias, bn);
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("CAMPPlus TDNN graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(out_frames) * static_cast<size_t>(out_channels));
    ggml_backend_tensor_get(output, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ggml_3d_to_source_time_channels(out_ggml, out_frames, out_channels);
}

std::vector<float> run_campplus_camdense_layer_short_debug(
    const DotsTtsSpec &,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    const int64_t frames,
    const int64_t in_channels,
    const std::string & layer_prefix,
    const int dilation) {
    constexpr int64_t bn_channels = 128;
    constexpr int64_t hidden_channels = 64;
    constexpr int64_t growth_rate = 32;
    constexpr int64_t kernel_size = 3;
    constexpr int64_t seg_len = 100;
    if (frames <= 0 || in_channels <= 0) {
        throw Error("CAMPPlus CAMDense short layer requires positive frames and channels");
    }
    if (frames > seg_len) {
        throw Error("CAMPPlus CAMDense short layer currently requires frames <= 100");
    }
    if (dilation <= 0) {
        throw Error("CAMPPlus CAMDense short layer requires positive dilation");
    }
    const auto n1_bn = fold_speaker_batch_norm_pair(model, layer_prefix + ".nonlinear1.batchnorm", in_channels);
    const auto n2_bn = fold_speaker_batch_norm_pair(model, layer_prefix + ".nonlinear2.batchnorm", bn_channels);
    ggml_tensor * linear1_model = require_speaker_tensor(model, layer_prefix + ".linear1.weight");
    ggml_tensor * local_model = require_speaker_tensor(model, layer_prefix + ".cam_layer.linear_local.weight");
    ggml_tensor * gate_w1_model = require_speaker_tensor(model, layer_prefix + ".cam_layer.linear1.weight");
    ggml_tensor * gate_b1_model = require_speaker_tensor(model, layer_prefix + ".cam_layer.linear1.bias");
    ggml_tensor * gate_w2_model = require_speaker_tensor(model, layer_prefix + ".cam_layer.linear2.weight");
    ggml_tensor * gate_b2_model = require_speaker_tensor(model, layer_prefix + ".cam_layer.linear2.bias");
    validate_ne(layer_prefix + ".linear1.weight", tensor_ne(linear1_model), {1, in_channels, bn_channels, 1});
    validate_ne(layer_prefix + ".cam_layer.linear_local.weight", tensor_ne(local_model), {kernel_size, bn_channels, growth_rate, 1});
    validate_ne(layer_prefix + ".cam_layer.linear1.weight", tensor_ne(gate_w1_model), {1, bn_channels, hidden_channels, 1});
    validate_ne(layer_prefix + ".cam_layer.linear1.bias", tensor_ne(gate_b1_model), {hidden_channels, 1, 1, 1});
    validate_ne(layer_prefix + ".cam_layer.linear2.weight", tensor_ne(gate_w2_model), {1, hidden_channels, growth_rate, 1});
    validate_ne(layer_prefix + ".cam_layer.linear2.bias", tensor_ne(gate_b2_model), {growth_rate, 1, 1, 1});

    const size_t mem_size = 256 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create CAMPPlus CAMDense short layer context");
    }

    ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frames, in_channels, 1);
    ggml_set_name(input, "dots.speaker.campplus.camdense.layer_short.x");
    ggml_set_input(input);
    ggml_tensor * n1_scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, in_channels);
    ggml_tensor * n1_bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, in_channels);
    ggml_tensor * linear1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, in_channels, bn_channels);
    ggml_tensor * n2_scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, bn_channels);
    ggml_tensor * n2_bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, bn_channels);
    ggml_tensor * local = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kernel_size, bn_channels, growth_rate);
    ggml_tensor * gate_w1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, bn_channels, hidden_channels);
    ggml_tensor * gate_b1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden_channels);
    ggml_tensor * gate_w2 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, hidden_channels, growth_rate);
    ggml_tensor * gate_b2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, growth_rate);
    for (ggml_tensor * tensor : {n1_scale, n1_bias, linear1, n2_scale, n2_bias, local, gate_w1, gate_b1, gate_w2, gate_b2}) {
        ggml_set_input(tensor);
    }

    ggml_tensor * bottleneck = ggml_relu(ctx, bn1d(ctx, input, n1_scale, n1_bias, in_channels));
    bottleneck = conv_1d_f32(ctx, linear1, bottleneck, 1, 0, 1);
    ggml_tensor * cam_input = ggml_relu(ctx, bn1d(ctx, bottleneck, n2_scale, n2_bias, bn_channels));
    const int padding = (static_cast<int>(kernel_size) - 1) / 2 * dilation;
    ggml_tensor * local_out = conv_1d_f32(ctx, local, cam_input, 1, padding, dilation);
    ggml_tensor * context = ggml_mean(ctx, cam_input);
    context = ggml_reshape_3d(ctx, context, 1, bn_channels, 1);
    context = ggml_repeat(ctx, context, cam_input);
    context = ggml_add(ctx, context, context);
    ggml_tensor * gate = conv_1d_f32(ctx, gate_w1, context, 1, 0, 1);
    gate = ggml_relu(ctx, bias1d(ctx, gate, gate_b1, hidden_channels));
    gate = conv_1d_f32(ctx, gate_w2, gate, 1, 0, 1);
    gate = ggml_sigmoid(ctx, bias1d(ctx, gate, gate_b2, growth_rate));
    ggml_tensor * layer_output = ggml_mul(ctx, local_out, gate);
    ggml_tensor * cur = ggml_concat(ctx, input, layer_output, 1);
    ggml_tensor * output = ggml_dup(ctx, cur);
    ggml_set_name(output, "dots.speaker.campplus.camdense.layer_short.output");
    ggml_set_output(output);
    validate_ne("speaker.campplus.camdense.layer_short.output", tensor_ne(output), {frames, in_channels + growth_rate, 1, 1});

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 384, false);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate CAMPPlus CAMDense short layer graph tensors");
    }
    const std::vector<float> input_ggml = source_time_channels_to_ggml_3d(values, frames, in_channels);
    ggml_backend_tensor_set(input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    set_bn_pair(n1_scale, n1_bias, n1_bn);
    set_tensor_from_model(linear1, linear1_model);
    set_bn_pair(n2_scale, n2_bias, n2_bn);
    set_tensor_from_model(local, local_model);
    set_tensor_from_model(gate_w1, gate_w1_model);
    set_tensor_from_model(gate_b1, gate_b1_model);
    set_tensor_from_model(gate_w2, gate_w2_model);
    set_tensor_from_model(gate_b2, gate_b2_model);
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("CAMPPlus CAMDense short layer graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(frames) * static_cast<size_t>(in_channels + growth_rate));
    ggml_backend_tensor_get(output, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ggml_3d_to_source_time_channels(out_ggml, frames, in_channels + growth_rate);
}

std::vector<float> run_campplus_camdense_bn_function(
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    const int64_t frames,
    const int64_t in_channels,
    const std::string & layer_prefix) {
    constexpr int64_t bn_channels = 128;
    const auto n1_bn = fold_speaker_batch_norm_pair(model, layer_prefix + ".nonlinear1.batchnorm", in_channels);
    ggml_tensor * linear1_model = require_speaker_tensor(model, layer_prefix + ".linear1.weight");
    validate_ne(layer_prefix + ".linear1.weight", tensor_ne(linear1_model), {1, in_channels, bn_channels, 1});

    const size_t mem_size = 128 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create CAMPPlus CAMDense bn_function context");
    }
    ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frames, in_channels, 1);
    ggml_set_input(input);
    ggml_tensor * n1_scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, in_channels);
    ggml_tensor * n1_bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, in_channels);
    ggml_tensor * linear1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, in_channels, bn_channels);
    for (ggml_tensor * tensor : {n1_scale, n1_bias, linear1}) {
        ggml_set_input(tensor);
    }
    ggml_tensor * cur = ggml_relu(ctx, bn1d(ctx, input, n1_scale, n1_bias, in_channels));
    cur = conv_1d_f32(ctx, linear1, cur, 1, 0, 1);
    ggml_tensor * output = ggml_dup(ctx, cur);
    ggml_set_name(output, "dots.speaker.campplus.camdense.bn_function.output");
    ggml_set_output(output);
    validate_ne("speaker.campplus.camdense.bn_function.output", tensor_ne(output), {frames, bn_channels, 1, 1});
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 128, false);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate CAMPPlus CAMDense bn_function graph tensors");
    }
    const std::vector<float> input_ggml = source_time_channels_to_ggml_3d(values, frames, in_channels);
    ggml_backend_tensor_set(input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    set_bn_pair(n1_scale, n1_bias, n1_bn);
    set_tensor_from_model(linear1, linear1_model);
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("CAMPPlus CAMDense bn_function graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(frames) * static_cast<size_t>(bn_channels));
    ggml_backend_tensor_get(output, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ggml_3d_to_source_time_channels(out_ggml, frames, bn_channels);
}

std::vector<float> run_campplus_camdense_local(
    DotsTtsLoadedModel & model,
    const std::vector<float> & bottleneck,
    const int64_t frames,
    const std::string & layer_prefix,
    const int dilation) {
    constexpr int64_t bn_channels = 128;
    constexpr int64_t growth_rate = 32;
    constexpr int64_t kernel_size = 3;
    const auto n2_bn = fold_speaker_batch_norm_pair(model, layer_prefix + ".nonlinear2.batchnorm", bn_channels);
    ggml_tensor * local_model = require_speaker_tensor(model, layer_prefix + ".cam_layer.linear_local.weight");
    validate_ne(layer_prefix + ".cam_layer.linear_local.weight", tensor_ne(local_model), {kernel_size, bn_channels, growth_rate, 1});

    const size_t mem_size = 128 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create CAMPPlus CAMDense local context");
    }
    ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frames, bn_channels, 1);
    ggml_set_input(input);
    ggml_tensor * n2_scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, bn_channels);
    ggml_tensor * n2_bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, bn_channels);
    ggml_tensor * local = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kernel_size, bn_channels, growth_rate);
    for (ggml_tensor * tensor : {n2_scale, n2_bias, local}) {
        ggml_set_input(tensor);
    }
    ggml_tensor * cur = ggml_relu(ctx, bn1d(ctx, input, n2_scale, n2_bias, bn_channels));
    const int padding = (static_cast<int>(kernel_size) - 1) / 2 * dilation;
    cur = conv_1d_f32(ctx, local, cur, 1, padding, dilation);
    ggml_tensor * output = ggml_dup(ctx, cur);
    ggml_set_name(output, "dots.speaker.campplus.camdense.local.output");
    ggml_set_output(output);
    validate_ne("speaker.campplus.camdense.local.output", tensor_ne(output), {frames, growth_rate, 1, 1});
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 128, false);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate CAMPPlus CAMDense local graph tensors");
    }
    const std::vector<float> input_ggml = source_time_channels_to_ggml_3d(bottleneck, frames, bn_channels);
    ggml_backend_tensor_set(input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    set_bn_pair(n2_scale, n2_bias, n2_bn);
    set_tensor_from_model(local, local_model);
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("CAMPPlus CAMDense local graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(frames) * static_cast<size_t>(growth_rate));
    ggml_backend_tensor_get(output, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ggml_3d_to_source_time_channels(out_ggml, frames, growth_rate);
}

std::vector<float> run_campplus_camdense_gate(
    DotsTtsLoadedModel & model,
    const std::vector<float> & context,
    const int64_t frames,
    const std::string & layer_prefix) {
    constexpr int64_t bn_channels = 128;
    constexpr int64_t hidden_channels = 64;
    constexpr int64_t growth_rate = 32;
    ggml_tensor * gate_w1_model = require_speaker_tensor(model, layer_prefix + ".cam_layer.linear1.weight");
    ggml_tensor * gate_b1_model = require_speaker_tensor(model, layer_prefix + ".cam_layer.linear1.bias");
    ggml_tensor * gate_w2_model = require_speaker_tensor(model, layer_prefix + ".cam_layer.linear2.weight");
    ggml_tensor * gate_b2_model = require_speaker_tensor(model, layer_prefix + ".cam_layer.linear2.bias");
    validate_ne(layer_prefix + ".cam_layer.linear1.weight", tensor_ne(gate_w1_model), {1, bn_channels, hidden_channels, 1});
    validate_ne(layer_prefix + ".cam_layer.linear1.bias", tensor_ne(gate_b1_model), {hidden_channels, 1, 1, 1});
    validate_ne(layer_prefix + ".cam_layer.linear2.weight", tensor_ne(gate_w2_model), {1, hidden_channels, growth_rate, 1});
    validate_ne(layer_prefix + ".cam_layer.linear2.bias", tensor_ne(gate_b2_model), {growth_rate, 1, 1, 1});

    const size_t mem_size = 128 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create CAMPPlus CAMDense gate context");
    }
    ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frames, bn_channels, 1);
    ggml_set_input(input);
    ggml_tensor * gate_w1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, bn_channels, hidden_channels);
    ggml_tensor * gate_b1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden_channels);
    ggml_tensor * gate_w2 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, hidden_channels, growth_rate);
    ggml_tensor * gate_b2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, growth_rate);
    for (ggml_tensor * tensor : {gate_w1, gate_b1, gate_w2, gate_b2}) {
        ggml_set_input(tensor);
    }
    ggml_tensor * cur = conv_1d_f32(ctx, gate_w1, input, 1, 0, 1);
    cur = ggml_relu(ctx, bias1d(ctx, cur, gate_b1, hidden_channels));
    cur = conv_1d_f32(ctx, gate_w2, cur, 1, 0, 1);
    cur = ggml_sigmoid(ctx, bias1d(ctx, cur, gate_b2, growth_rate));
    ggml_tensor * output = ggml_dup(ctx, cur);
    ggml_set_name(output, "dots.speaker.campplus.camdense.gate.output");
    ggml_set_output(output);
    validate_ne("speaker.campplus.camdense.gate.output", tensor_ne(output), {frames, growth_rate, 1, 1});
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 128, false);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate CAMPPlus CAMDense gate graph tensors");
    }
    const std::vector<float> input_ggml = source_time_channels_to_ggml_3d(context, frames, bn_channels);
    ggml_backend_tensor_set(input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    set_tensor_from_model(gate_w1, gate_w1_model);
    set_tensor_from_model(gate_b1, gate_b1_model);
    set_tensor_from_model(gate_w2, gate_w2_model);
    set_tensor_from_model(gate_b2, gate_b2_model);
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("CAMPPlus CAMDense gate graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(frames) * static_cast<size_t>(growth_rate));
    ggml_backend_tensor_get(output, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ggml_3d_to_source_time_channels(out_ggml, frames, growth_rate);
}

std::vector<float> run_campplus_camdense_apply_gate(
    DotsTtsLoadedModel & model,
    const std::vector<float> & local,
    const std::vector<float> & gate,
    const int64_t frames) {
    constexpr int64_t growth_rate = 32;
    const size_t mem_size = 64 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create CAMPPlus CAMDense apply-gate context");
    }
    ggml_tensor * local_tensor = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frames, growth_rate, 1);
    ggml_tensor * gate_tensor = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frames, growth_rate, 1);
    ggml_set_input(local_tensor);
    ggml_set_input(gate_tensor);
    ggml_tensor * output = ggml_dup(ctx, ggml_mul(ctx, local_tensor, gate_tensor));
    ggml_set_name(output, "dots.speaker.campplus.camdense.apply_gate.output");
    ggml_set_output(output);
    validate_ne("speaker.campplus.camdense.apply_gate.output", tensor_ne(output), {frames, growth_rate, 1, 1});
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate CAMPPlus CAMDense apply-gate graph tensors");
    }
    const std::vector<float> local_ggml = source_time_channels_to_ggml_3d(local, frames, growth_rate);
    const std::vector<float> gate_ggml = source_time_channels_to_ggml_3d(gate, frames, growth_rate);
    ggml_backend_tensor_set(local_tensor, local_ggml.data(), 0, local_ggml.size() * sizeof(float));
    ggml_backend_tensor_set(gate_tensor, gate_ggml.data(), 0, gate_ggml.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("CAMPPlus CAMDense apply-gate graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(frames) * static_cast<size_t>(growth_rate));
    ggml_backend_tensor_get(output, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ggml_3d_to_source_time_channels(out_ggml, frames, growth_rate);
}

std::vector<float> run_campplus_camdense_layer_long_debug(
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    const int64_t frames,
    const int64_t in_channels,
    const std::string & layer_prefix,
    const int dilation) {
    constexpr int64_t bn_channels = 128;
    constexpr int64_t growth_rate = 32;
    if (frames <= 0 || in_channels <= 0) {
        throw Error("CAMPPlus CAMDense long layer requires positive frames and channels");
    }
    std::vector<float> bottleneck = run_campplus_camdense_bn_function(model, values, frames, in_channels, layer_prefix);
    std::vector<float> local = run_campplus_camdense_local(model, bottleneck, frames, layer_prefix, dilation);
    const auto n2_bn = fold_speaker_batch_norm_pair(model, layer_prefix + ".nonlinear2.batchnorm", bn_channels);
    std::vector<float> cam_input(static_cast<size_t>(frames) * static_cast<size_t>(bn_channels));
    std::vector<double> mean(static_cast<size_t>(bn_channels), 0.0);
    for (int64_t frame = 0; frame < frames; ++frame) {
        for (int64_t ch = 0; ch < bn_channels; ++ch) {
            float value = bottleneck[static_cast<size_t>(frame) * static_cast<size_t>(bn_channels) + static_cast<size_t>(ch)];
            value = value * n2_bn.first[static_cast<size_t>(ch)] + n2_bn.second[static_cast<size_t>(ch)];
            value = std::max(value, 0.0f);
            cam_input[static_cast<size_t>(frame) * static_cast<size_t>(bn_channels) + static_cast<size_t>(ch)] = value;
            mean[static_cast<size_t>(ch)] += static_cast<double>(value);
        }
    }
    for (double & value : mean) {
        value /= static_cast<double>(frames);
    }
    std::vector<float> context = seg_avg_pool_expand_source(cam_input, frames, bn_channels);
    for (int64_t frame = 0; frame < frames; ++frame) {
        for (int64_t ch = 0; ch < bn_channels; ++ch) {
            context[static_cast<size_t>(frame) * static_cast<size_t>(bn_channels) + static_cast<size_t>(ch)] +=
                static_cast<float>(mean[static_cast<size_t>(ch)]);
        }
    }
    std::vector<float> gate = run_campplus_camdense_gate(model, context, frames, layer_prefix);
    return run_campplus_camdense_apply_gate(model, local, gate, frames);
}

std::vector<float> run_campplus_camdense_block_short_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    const int64_t frames,
    const int64_t in_channels,
    const std::string & block_name,
    const int layer_count,
    const int dilation) {
    constexpr int64_t growth_rate = 32;
    if (layer_count <= 0) {
        throw Error("CAMPPlus CAMDense short block requires positive layer_count");
    }
    std::vector<float> cur = values;
    int64_t cur_channels = in_channels;
    for (int layer = 1; layer <= layer_count; ++layer) {
        const std::string layer_prefix =
            "model.xvector." + block_name + ".tdnnd" + std::to_string(layer);
        if (frames <= 100) {
            cur = run_campplus_camdense_layer_short_debug(
                spec,
                model,
                cur,
                frames,
                cur_channels,
                layer_prefix,
                dilation);
        } else {
            std::vector<float> layer_output = run_campplus_camdense_layer_long_debug(
                model,
                cur,
                frames,
                cur_channels,
                layer_prefix,
                dilation);
            cur = concat_time_channels_source(cur, cur_channels, layer_output, growth_rate, frames);
        }
        cur_channels += growth_rate;
    }
    return cur;
}

std::vector<float> run_campplus_transit_debug(
    const DotsTtsSpec &,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    const int64_t frames,
    const int64_t in_channels,
    const int64_t out_channels,
    const std::string & transit_name) {
    if (frames <= 0 || in_channels <= 0 || out_channels <= 0) {
        throw Error("CAMPPlus Transit requires positive frames and channel counts");
    }
    const std::string prefix = "model.xvector." + transit_name;
    const auto bn = fold_speaker_batch_norm_pair(model, prefix + ".nonlinear.batchnorm", in_channels);
    ggml_tensor * weight_model = require_speaker_tensor(model, prefix + ".linear.weight");
    validate_ne(prefix + ".linear.weight", tensor_ne(weight_model), {1, in_channels, out_channels, 1});

    const size_t mem_size = 128 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create CAMPPlus Transit context");
    }

    ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frames, in_channels, 1);
    ggml_set_name(input, "dots.speaker.campplus.transit.x");
    ggml_set_input(input);
    ggml_tensor * bn_scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, in_channels);
    ggml_set_input(bn_scale);
    ggml_tensor * bn_bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, in_channels);
    ggml_set_input(bn_bias);
    ggml_tensor * weight = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, in_channels, out_channels);
    ggml_set_input(weight);
    ggml_tensor * cur = ggml_relu(ctx, bn1d(ctx, input, bn_scale, bn_bias, in_channels));
    cur = conv_1d_f32(ctx, weight, cur, 1, 0, 1);
    ggml_tensor * output = ggml_dup(ctx, cur);
    ggml_set_name(output, "dots.speaker.campplus.transit.output");
    ggml_set_output(output);
    validate_ne("speaker.campplus.transit.output", tensor_ne(output), {frames, out_channels, 1, 1});

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 96, false);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate CAMPPlus Transit graph tensors");
    }
    const std::vector<float> input_ggml = source_time_channels_to_ggml_3d(values, frames, in_channels);
    ggml_backend_tensor_set(input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    set_bn_pair(bn_scale, bn_bias, bn);
    set_tensor_from_model(weight, weight_model);
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("CAMPPlus Transit graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(frames) * static_cast<size_t>(out_channels));
    ggml_backend_tensor_get(output, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ggml_3d_to_source_time_channels(out_ggml, frames, out_channels);
}

std::vector<float> run_campplus_stats_dense_debug(
    const DotsTtsSpec &,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    const int64_t frames) {
    constexpr int64_t channels = 512;
    constexpr int64_t stats_channels = 1024;
    if (frames <= 0) {
        throw Error("CAMPPlus stats/dense requires positive frames");
    }
    if (values.size() != static_cast<size_t>(frames) * static_cast<size_t>(channels)) {
        throw Error("CAMPPlus stats/dense input must be frames * 512");
    }
    const auto out_bn = fold_speaker_batch_norm_pair(model, "model.xvector.out_nonlinear.batchnorm", channels);
    const auto dense_bn = fold_speaker_batch_norm_no_affine_pair(model, "model.xvector.dense.nonlinear.batchnorm", channels);
    ggml_tensor * dense_weight_model = require_speaker_tensor(model, "model.xvector.dense.linear.weight");
    validate_ne("model.xvector.dense.linear.weight", tensor_ne(dense_weight_model), {1, stats_channels, channels, 1});

    std::vector<float> out_activated(values.size());
    for (int64_t frame = 0; frame < frames; ++frame) {
        for (int64_t ch = 0; ch < channels; ++ch) {
            const size_t idx = static_cast<size_t>(frame) * static_cast<size_t>(channels) + static_cast<size_t>(ch);
            float v = values[idx] * out_bn.first[static_cast<size_t>(ch)] + out_bn.second[static_cast<size_t>(ch)];
            out_activated[idx] = v > 0.0f ? v : 0.0f;
        }
    }
    std::vector<float> stats(static_cast<size_t>(stats_channels), 0.0f);
    for (int64_t ch = 0; ch < channels; ++ch) {
        double sum = 0.0;
        for (int64_t frame = 0; frame < frames; ++frame) {
            sum += out_activated[static_cast<size_t>(frame) * static_cast<size_t>(channels) + static_cast<size_t>(ch)];
        }
        const float mean = static_cast<float>(sum / static_cast<double>(frames));
        stats[static_cast<size_t>(ch)] = mean;
        double var_sum = 0.0;
        for (int64_t frame = 0; frame < frames; ++frame) {
            const float v = out_activated[static_cast<size_t>(frame) * static_cast<size_t>(channels) + static_cast<size_t>(ch)];
            const double d = static_cast<double>(v - mean);
            var_sum += d * d;
        }
        const double denom = frames > 1 ? static_cast<double>(frames - 1) : static_cast<double>(frames);
        stats[static_cast<size_t>(channels + ch)] = static_cast<float>(std::sqrt(var_sum / denom));
    }

    const size_t mem_size = 64 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create CAMPPlus dense context");
    }
    ggml_tensor * stats_tensor = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, stats_channels, 1);
    ggml_set_input(stats_tensor);
    ggml_tensor * weight = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, stats_channels, channels);
    ggml_set_input(weight);
    ggml_tensor * bn_scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
    ggml_set_input(bn_scale);
    ggml_tensor * bn_bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
    ggml_set_input(bn_bias);
    ggml_tensor * cur = conv_1d_f32(ctx, weight, stats_tensor, 1, 0, 1);
    cur = bn1d(ctx, cur, bn_scale, bn_bias, channels);
    ggml_tensor * output = ggml_dup(ctx, cur);
    ggml_set_name(output, "dots.speaker.campplus.stats_dense.output");
    ggml_set_output(output);
    validate_ne("speaker.campplus.stats_dense.output", tensor_ne(output), {1, channels, 1, 1});
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 96, false);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate CAMPPlus dense graph tensors");
    }
    ggml_backend_tensor_set(stats_tensor, stats.data(), 0, stats.size() * sizeof(float));
    set_tensor_from_model(weight, dense_weight_model);
    set_bn_pair(bn_scale, bn_bias, dense_bn);
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("CAMPPlus dense graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(channels));
    ggml_backend_tensor_get(output, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ggml_3d_to_source_time_channels(out_ggml, 1, channels);
}

std::vector<float> run_campplus_xvector_from_fbank_debug(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & fbank,
    const int64_t frames) {
    std::vector<float> cur4 = run_campplus_fcm_head_debug(spec, model, fbank, frames);
    std::vector<float> cur = fcm_head_to_tdnn_input(cur4, frames);
    cur = run_campplus_tdnn_debug(spec, model, cur, frames);
    int64_t cur_frames = (frames + 2 * 2 - (5 - 1) - 1) / 2 + 1;
    cur = run_campplus_camdense_block_short_debug(spec, model, cur, cur_frames, 128, "block1", 12, 1);
    cur = run_campplus_transit_debug(spec, model, cur, cur_frames, 512, 256, "transit1");
    cur = run_campplus_camdense_block_short_debug(spec, model, cur, cur_frames, 256, "block2", 24, 2);
    cur = run_campplus_transit_debug(spec, model, cur, cur_frames, 1024, 512, "transit2");
    cur = run_campplus_camdense_block_short_debug(spec, model, cur, cur_frames, 512, "block3", 16, 2);
    cur = run_campplus_transit_debug(spec, model, cur, cur_frames, 1024, 512, "transit3");
    return run_campplus_stats_dense_debug(spec, model, cur, cur_frames);
}

} // namespace dots_tts

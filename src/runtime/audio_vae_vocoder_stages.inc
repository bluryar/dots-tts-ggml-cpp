std::vector<float> run_vocoder_conv_pre(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & decoder_inputs,
    const int64_t frames) {
    std::unique_ptr<VocoderConvPreGraphOwner> owner = build_vocoder_conv_pre_graph_owner(spec, model, frames);
    return run_vocoder_conv_pre_owner(*owner, model, decoder_inputs);
}

std::vector<float> run_vocoder_upsample(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden,
    const int stage_index,
    const int64_t frames) {
    if (stage_index < 0 || stage_index >= static_cast<int>(spec.vocoder.upsample_rates.size())) {
        throw Error("vocoder upsample stage_index is outside metadata stage count");
    }
    const int64_t stride = spec.vocoder.upsample_rates[static_cast<size_t>(stage_index)];
    const int64_t kernel = spec.vocoder.upsample_kernel_sizes[static_cast<size_t>(stage_index)];
    const int64_t in_channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << stage_index);
    const int64_t out_channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << (stage_index + 1));
    const int64_t output_frames = frames * stride;
    const int64_t raw_output_frames = (frames - 1) * stride + kernel;
    if (frames <= 0 || stride <= 0 || kernel <= 0 || in_channels <= 0 || out_channels <= 0) {
        throw Error("vocoder upsample requires positive dimensions");
    }
    if (hidden.size() != static_cast<size_t>(frames) * static_cast<size_t>(in_channels)) {
        throw Error("vocoder upsample hidden size must be frames * in_channels");
    }
    const std::string prefix = "vocoder.decoder.ups." + std::to_string(stage_index) + ".0";
    ggml_tensor * weight = model.require_tensor(prefix + ".weight");
    ggml_tensor * bias = model.require_tensor(prefix + ".bias");
    validate_ne(prefix + ".weight", tensor_ne(weight), {kernel, out_channels, in_channels, 1});
    validate_ne(prefix + ".bias", tensor_ne(bias), {out_channels, 1, 1, 1});

    const size_t mem_size = 256 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create vocoder upsample ggml context");
    }

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in_channels, frames);
    ggml_set_name(input, "dots.vocoder.decoder.ups.hidden");
    ggml_set_input(input);
    ggml_tensor * time_channels = ggml_cont_2d(ctx, ggml_transpose(ctx, input), frames, in_channels);
    ggml_tensor * conv_input = ggml_reshape_3d(ctx, time_channels, frames, in_channels, 1);
    ggml_tensor * cur = ggml_conv_transpose_1d(ctx, weight, conv_input, static_cast<int>(stride), 0, 1);
    validate_ne(prefix + ".raw", tensor_ne(cur), {raw_output_frames, out_channels, 1, 1});
    cur = ggml_cont_2d(ctx, ggml_permute(ctx, cur, 1, 0, 2, 3), out_channels, raw_output_frames);
    cur = ggml_add(ctx, cur, ggml_repeat(ctx, bias, cur));
    cur = ggml_view_2d(ctx, cur, out_channels, output_frames, cur->nb[1], 0);
    cur = ggml_cont_2d(ctx, cur, out_channels, output_frames);
    ggml_tensor * out = ggml_dup(ctx, cur);
    ggml_set_name(out, "dots.vocoder.decoder.ups.upsampled");
    ggml_set_output(out);
    validate_ne(prefix + ".upsampled", tensor_ne(out), {out_channels, output_frames, 1, 1});

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate vocoder upsample graph tensors");
    }
    const std::vector<float> input_ggml = source_to_ggml_2d(hidden, frames, in_channels);
    ggml_backend_tensor_set(input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("vocoder upsample graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(out_channels) * static_cast<size_t>(output_frames));
    ggml_backend_tensor_get(out, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ggml_to_source_2d(out_ggml, out_channels, output_frames);
}

std::vector<float> run_vocoder_amp_block1(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden,
    const int block_index,
    const int kernel_index,
    const int64_t frames) {
    if (kernel_index < 0 || kernel_index >= static_cast<int>(spec.vocoder.resblock_kernel_sizes.size())) {
        throw Error("vocoder AMPBlock1 kernel_index is outside metadata kernel count");
    }
    const int kernel_count = static_cast<int>(spec.vocoder.resblock_kernel_sizes.size());
    if (kernel_count <= 0) {
        throw Error("vocoder AMPBlock1 requires at least one resblock kernel");
    }
    if (block_index < 0 || block_index % kernel_count != kernel_index) {
        throw Error("vocoder AMPBlock1 block_index must equal stage_index * kernel_count + kernel_index");
    }
    const int stage_index = block_index / kernel_count;
    if (stage_index < 0 || stage_index >= static_cast<int>(spec.vocoder.upsample_rates.size())) {
        throw Error("vocoder AMPBlock1 block_index maps outside upsample stage count");
    }
    const int64_t channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << (stage_index + 1));
    if (frames <= 0 || channels <= 0) {
        throw Error("vocoder AMPBlock1 requires positive frames and channels");
    }
    if (hidden.size() != static_cast<size_t>(frames) * static_cast<size_t>(channels)) {
        throw Error("vocoder AMPBlock1 hidden size must be frames * channels");
    }
    const AmpBlock1Tensors tensors = require_amp_block1_tensors(spec, model, block_index, kernel_index, channels);
    const std::vector<int> dilations = resblock_dilations_for_kernel(spec, kernel_index);

    const size_t mem_size = 1024 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create vocoder AMPBlock1 ggml context");
    }

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, channels, frames);
    ggml_set_name(input, "dots.vocoder.decoder.resblock.hidden");
    ggml_set_input(input);
    ggml_tensor * cur = amp_block1_2d(
        ctx,
        input,
        tensors,
        dilations,
        spec.vocoder.causal,
        backend_uses_cuda(model.backend));
    ggml_tensor * out = ggml_dup(ctx, cur);
    ggml_set_name(out, "dots.vocoder.decoder.resblock.output");
    ggml_set_output(out);
    validate_ne("vocoder.amp_block1.output", tensor_ne(out), {channels, frames, 1, 1});

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate vocoder AMPBlock1 graph tensors");
    }
    const std::vector<float> input_ggml = source_to_ggml_2d(hidden, frames, channels);
    ggml_backend_tensor_set(input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("vocoder AMPBlock1 graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(channels) * static_cast<size_t>(frames));
    ggml_backend_tensor_get(out, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ggml_to_source_2d(out_ggml, channels, frames);
}

std::vector<float> run_vocoder_resblock_activation(
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden,
    const Activation1dTensors & tensors,
    const int64_t channels,
    const int64_t frames,
    const bool causal,
    const std::function<void(const TraceEvent &)> * trace,
    const std::string & phase) {
    if (frames <= 0 || channels <= 0) {
        throw Error("vocoder profiled activation requires positive frames and channels");
    }
    if (hidden.size() != static_cast<size_t>(frames) * static_cast<size_t>(channels)) {
        throw Error("vocoder profiled activation hidden size must be frames * channels");
    }
    const size_t mem_size = 512ull * 1024ull * 1024ull;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params{mem.size(), mem.data(), true};
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create vocoder profiled activation context");
    }
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, channels, frames);
    ggml_set_input(input);
    ggml_tensor * out = ggml_dup(ctx, activation_1d_2d(ctx, input, tensors, causal, backend_uses_cuda(model.backend)));
    ggml_set_output(out);
    validate_ne("vocoder.profiled.activation.output", tensor_ne(out), {channels, frames, 1, 1});
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate vocoder profiled activation graph tensors");
    }
    const std::vector<float> input_ggml = source_to_ggml_2d(hidden, frames, channels);
    ggml_backend_tensor_set(input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    enum ggml_status status;
    {
        ScopedTrace compute_trace(trace, phase, "compute");
        status = ggml_backend_graph_compute(model.backend, graph);
    }
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("vocoder profiled activation graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(channels) * static_cast<size_t>(frames));
    ggml_backend_tensor_get(out, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ggml_to_source_2d(out_ggml, channels, frames);
}

std::vector<float> run_vocoder_resblock_causal_conv(
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden,
    const Conv1dTensors & tensors,
    const int64_t channels,
    const int64_t frames,
    const int dilation,
    const bool causal,
    const std::function<void(const TraceEvent &)> * trace,
    const std::string & phase) {
    if (frames <= 0 || channels <= 0) {
        throw Error("vocoder profiled causal conv requires positive frames and channels");
    }
    if (hidden.size() != static_cast<size_t>(frames) * static_cast<size_t>(channels)) {
        throw Error("vocoder profiled causal conv hidden size must be frames * channels");
    }
    const size_t mem_size = 512ull * 1024ull * 1024ull;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params{mem.size(), mem.data(), true};
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create vocoder profiled causal conv context");
    }
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, channels, frames);
    ggml_set_input(input);
    ggml_tensor * out = ggml_dup(ctx, causal_conv_1d_2d(ctx, input, tensors, dilation, causal));
    ggml_set_output(out);
    validate_ne("vocoder.profiled.causal_conv.output", tensor_ne(out), {channels, frames, 1, 1});
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate vocoder profiled causal conv graph tensors");
    }
    const std::vector<float> input_ggml = source_to_ggml_2d(hidden, frames, channels);
    ggml_backend_tensor_set(input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    enum ggml_status status;
    {
        ScopedTrace compute_trace(trace, phase, "compute");
        status = ggml_backend_graph_compute(model.backend, graph);
    }
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("vocoder profiled causal conv graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(channels) * static_cast<size_t>(frames));
    ggml_backend_tensor_get(out, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ggml_to_source_2d(out_ggml, channels, frames);
}

std::vector<float> run_vocoder_amp_block1_profiled(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden,
    const int block_index,
    const int kernel_index,
    const int64_t frames,
    const std::function<void(const TraceEvent &)> * trace,
    const std::string & phase) {
    const int kernel_count = static_cast<int>(spec.vocoder.resblock_kernel_sizes.size());
    if (kernel_count <= 0) {
        throw Error("vocoder profiled AMPBlock1 requires at least one resblock kernel");
    }
    const int stage_index = block_index / kernel_count;
    const int64_t channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << (stage_index + 1));
    const AmpBlock1Tensors tensors = require_amp_block1_tensors(spec, model, block_index, kernel_index, channels);
    const std::vector<int> dilations = resblock_dilations_for_kernel(spec, kernel_index);
    std::vector<float> cur = hidden;
    for (int layer = 0; layer < 3; ++layer) {
        const std::vector<float> residual = cur;
        cur = run_vocoder_resblock_activation(
            model,
            cur,
            tensors.activations[static_cast<size_t>(layer * 2)],
            channels,
            frames,
            spec.vocoder.causal,
            trace,
            phase + ".layer" + std::to_string(layer) + ".act0");
        cur = run_vocoder_resblock_causal_conv(
            model,
            cur,
            tensors.convs1[static_cast<size_t>(layer)],
            channels,
            frames,
            dilations[static_cast<size_t>(layer)],
            spec.vocoder.causal,
            trace,
            phase + ".layer" + std::to_string(layer) + ".conv1");
        cur = run_vocoder_resblock_activation(
            model,
            cur,
            tensors.activations[static_cast<size_t>(layer * 2 + 1)],
            channels,
            frames,
            spec.vocoder.causal,
            trace,
            phase + ".layer" + std::to_string(layer) + ".act1");
        cur = run_vocoder_resblock_causal_conv(
            model,
            cur,
            tensors.convs2[static_cast<size_t>(layer)],
            channels,
            frames,
            1,
            spec.vocoder.causal,
            trace,
            phase + ".layer" + std::to_string(layer) + ".conv2");
        if (cur.size() != residual.size()) {
            throw Error("vocoder profiled AMPBlock1 residual size mismatch");
        }
        for (size_t i = 0; i < cur.size(); ++i) {
            cur[i] += residual[i];
        }
    }
    return cur;
}

std::vector<float> run_vocoder_resblock_stage(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden,
    const int stage_index,
    const int64_t frames) {
    if (stage_index < 0 || stage_index >= static_cast<int>(spec.vocoder.upsample_rates.size())) {
        throw Error("vocoder resblock stage_index is outside metadata stage count");
    }
    const int kernel_count = static_cast<int>(spec.vocoder.resblock_kernel_sizes.size());
    if (kernel_count <= 0) {
        throw Error("vocoder resblock stage requires at least one resblock kernel");
    }
    std::vector<float> total;
    for (int kernel_index = 0; kernel_index < kernel_count; ++kernel_index) {
        const int block_index = stage_index * kernel_count + kernel_index;
        std::vector<float> block_output = run_vocoder_amp_block1(
            spec,
            model,
            hidden,
            block_index,
            kernel_index,
            frames);
        if (total.empty()) {
            total = std::move(block_output);
        } else if (total.size() != block_output.size()) {
            throw Error("vocoder resblock stage block output size mismatch");
        } else {
            for (size_t i = 0; i < total.size(); ++i) {
                total[i] += block_output[i];
            }
        }
    }
    const float inv = 1.0f / static_cast<float>(kernel_count);
    for (float & value : total) {
        value *= inv;
    }
    return total;
}

std::vector<float> run_vocoder_conv_post(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & hidden,
    const int64_t frames) {
    const int64_t final_channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << spec.vocoder.upsample_rates.size());
    if (frames <= 0 || final_channels <= 0) {
        throw Error("vocoder conv_post requires positive frames and channels");
    }
    if (hidden.size() != static_cast<size_t>(frames) * static_cast<size_t>(final_channels)) {
        throw Error("vocoder conv_post hidden size must be frames * final_channels");
    }
    ggml_tensor * weight = model.require_tensor("vocoder.decoder.conv_post.weight");
    validate_ne("vocoder.decoder.conv_post.weight", tensor_ne(weight), {7, final_channels, 1, 1});
    const int64_t kernel = weight->ne[0];
    const int64_t padded_frames = frames + (spec.vocoder.causal ? kernel - 1 : 0);

    const size_t mem_size = 256 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create vocoder conv_post ggml context");
    }

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, final_channels, frames);
    ggml_set_name(input, "dots.vocoder.decoder.conv_post.hidden");
    ggml_set_input(input);
    ggml_tensor * time_channels = ggml_cont_2d(ctx, ggml_transpose(ctx, input), frames, final_channels);
    ggml_tensor * conv_input = ggml_reshape_3d(ctx, time_channels, frames, final_channels, 1);
    int padding = static_cast<int>((kernel - 1) / 2);
    if (spec.vocoder.causal) {
        conv_input = ggml_pad_ext(ctx, conv_input, kernel - 1, 0, 0, 0, 0, 0, 0, 0);
        padding = 0;
        validate_ne("vocoder.decoder.conv_post.padded", tensor_ne(conv_input), {padded_frames, final_channels, 1, 1});
    }
    ggml_tensor * cur = conv_1d_f32(ctx, weight, conv_input, 1, padding, 1);
    validate_ne("vocoder.decoder.conv_post.conv", tensor_ne(cur), {frames, 1, 1, 1});
    cur = ggml_cont_2d(ctx, ggml_permute(ctx, cur, 1, 0, 2, 3), 1, frames);
    ggml_tensor * out = ggml_dup(ctx, cur);
    ggml_set_name(out, "dots.vocoder.decoder.conv_post.waveform");
    ggml_set_output(out);
    validate_ne("vocoder.decoder.conv_post.waveform", tensor_ne(out), {1, frames, 1, 1});

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate vocoder conv_post graph tensors");
    }
    const std::vector<float> input_ggml = source_to_ggml_2d(hidden, frames, final_channels);
    ggml_backend_tensor_set(input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("vocoder conv_post graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(frames));
    ggml_backend_tensor_get(out, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ggml_to_source_2d(out_ggml, 1, frames);
}

std::vector<float> run_vocoder_activation_post_upsample(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    const int64_t frames) {
    const int64_t channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << spec.vocoder.upsample_rates.size());
    constexpr int64_t stride = 2;
    if (frames <= 0 || channels <= 0) {
        throw Error("vocoder activation upsample requires positive frames and channels");
    }
    if (values.size() != static_cast<size_t>(frames) * static_cast<size_t>(channels)) {
        throw Error("vocoder activation upsample values size must be frames * channels");
    }
    ggml_tensor * filter = model.require_tensor("vocoder.decoder.activation_post.upsample.filter");
    const int64_t kernel_width = filter->ne[0];
    const int64_t raw_output_frames = (frames - 1) * stride + kernel_width;
    const int64_t output_frames = raw_output_frames - (kernel_width - stride);

    const size_t mem_size = 512 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params{mem.size(), mem.data(), true};
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create vocoder activation upsample context");
    }
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, channels, frames);
    ggml_set_input(input);
    ggml_tensor * kernel = activation_filter_diagonal_kernel(ctx, filter, channels, "activation upsample");
    ggml_tensor * conv_input = ggml_cont_2d(ctx, ggml_transpose(ctx, input), frames, channels);
    ggml_tensor * cur = ggml_conv_transpose_1d(ctx, kernel, conv_input, stride, 0, 1);
    validate_ne("vocoder.activation.upsample.raw", tensor_ne(cur), {raw_output_frames, channels, 1, 1});
    cur = ggml_scale(ctx, ggml_reshape_2d(ctx, cur, raw_output_frames, channels), static_cast<float>(stride));
    cur = ggml_view_2d(ctx, cur, output_frames, channels, cur->nb[1], 0);
    cur = ggml_cont_2d(ctx, ggml_transpose(ctx, cur), channels, output_frames);
    ggml_tensor * out = ggml_dup(ctx, cur);
    ggml_set_output(out);
    validate_ne("vocoder.activation_post.upsampled", tensor_ne(out), {channels, output_frames, 1, 1});

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate vocoder activation upsample graph tensors");
    }
    const std::vector<float> input_ggml = source_to_ggml_2d(values, frames, channels);
    ggml_backend_tensor_set(input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("vocoder activation upsample graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(channels) * static_cast<size_t>(output_frames));
    ggml_backend_tensor_get(out, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ggml_to_source_2d(out_ggml, channels, output_frames);
}

std::vector<float> run_vocoder_activation_post_snake(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    const int64_t frames) {
    const int64_t channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << spec.vocoder.upsample_rates.size());
    if (frames <= 0 || channels <= 0) {
        throw Error("vocoder activation snake requires positive frames and channels");
    }
    if (values.size() != static_cast<size_t>(frames) * static_cast<size_t>(channels)) {
        throw Error("vocoder activation snake values size must be frames * channels");
    }
    ggml_tensor * alpha = model.require_tensor("vocoder.decoder.activation_post.act.alpha");
    ggml_tensor * beta = model.require_tensor("vocoder.decoder.activation_post.act.beta");
    validate_ne("vocoder.decoder.activation_post.act.alpha", tensor_ne(alpha), {channels, 1, 1, 1});
    validate_ne("vocoder.decoder.activation_post.act.beta", tensor_ne(beta), {channels, 1, 1, 1});

    const size_t mem_size = 256 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params{mem.size(), mem.data(), true};
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create vocoder activation snake context");
    }
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, channels, frames);
    ggml_set_input(input);
    ggml_tensor * out = ggml_dup(ctx, snake_beta_2d(ctx, input, alpha, beta));
    ggml_set_output(out);
    validate_ne("vocoder.activation_post.snake", tensor_ne(out), {channels, frames, 1, 1});

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate vocoder activation snake graph tensors");
    }
    const std::vector<float> input_ggml = source_to_ggml_2d(values, frames, channels);
    ggml_backend_tensor_set(input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("vocoder activation snake graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(channels) * static_cast<size_t>(frames));
    ggml_backend_tensor_get(out, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ggml_to_source_2d(out_ggml, channels, frames);
}

std::vector<float> run_vocoder_activation_post_downsample(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    const int64_t frames) {
    const int64_t channels = spec.vocoder.upsample_initial_channel / (int64_t{1} << spec.vocoder.upsample_rates.size());
    constexpr int stride = 2;
    if (frames <= 0 || channels <= 0) {
        throw Error("vocoder activation downsample requires positive frames and channels");
    }
    if (values.size() != static_cast<size_t>(frames) * static_cast<size_t>(channels)) {
        throw Error("vocoder activation downsample values size must be frames * channels");
    }
    ggml_tensor * filter = model.require_tensor("vocoder.decoder.activation_post.downsample.lowpass.filter");
    const int64_t kernel_width = filter->ne[0];
    const int64_t left_pad = spec.vocoder.causal ? kernel_width - 1 : kernel_width / 2 - (kernel_width % 2 == 0 ? 1 : 0);
    const int64_t right_pad = spec.vocoder.causal ? 0 : kernel_width / 2;
    const int64_t padded_frames = frames + left_pad + right_pad;
    const int64_t output_frames = (padded_frames - kernel_width) / stride + 1;

    const size_t mem_size = 512 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params{mem.size(), mem.data(), true};
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create vocoder activation downsample context");
    }
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, channels, frames);
    ggml_set_input(input);
    ggml_tensor * kernel = activation_filter_diagonal_kernel(ctx, filter, channels, "activation downsample");
    ggml_tensor * time_channels = ggml_cont_2d(ctx, ggml_transpose(ctx, input), frames, channels);
    ggml_tensor * conv_input = ggml_reshape_3d(ctx, time_channels, frames, channels, 1);
    conv_input = replicate_pad_time_3d(ctx, conv_input, frames, channels, left_pad, right_pad);
    ggml_tensor * cur = conv_1d_f32(ctx, kernel, conv_input, stride, 0, 1);
    validate_ne("vocoder.activation.downsample.conv", tensor_ne(cur), {output_frames, channels, 1, 1});
    cur = ggml_cont_2d(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, cur, output_frames, channels)), channels, output_frames);
    ggml_tensor * out = ggml_dup(ctx, cur);
    ggml_set_output(out);
    validate_ne("vocoder.activation_post.downsampled", tensor_ne(out), {channels, output_frames, 1, 1});

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate vocoder activation downsample graph tensors");
    }
    const std::vector<float> input_ggml = source_to_ggml_2d(values, frames, channels);
    ggml_backend_tensor_set(input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("vocoder activation downsample graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(channels) * static_cast<size_t>(output_frames));
    ggml_backend_tensor_get(out, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ggml_to_source_2d(out_ggml, channels, output_frames);
}

std::vector<float> run_prompt_encoder_pre(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & waveform,
    const int64_t frames,
    int64_t * out_frames) {
    if (frames <= 0) {
        throw Error("prompt encoder pre requires positive frames");
    }
    if (waveform.size() != static_cast<size_t>(frames)) {
        throw Error("prompt encoder pre waveform size must be frames");
    }
    if (spec.vocoder.encoder_channels.empty()) {
        throw Error("prompt encoder pre requires encoder_channels metadata");
    }
    constexpr int64_t in_channels = 1;
    const int64_t out_channels = spec.vocoder.encoder_channels.front();
    ggml_tensor * weight = model.require_tensor("vocoder.audio_encoder.generator.0.layer.weight");
    ggml_tensor * bias = model.require_tensor("vocoder.audio_encoder.generator.0.layer.bias");
    const int64_t kernel_width = spec.vocoder.encoder_proj_kernel_size;
    validate_ne("vocoder.audio_encoder.generator.0.layer.weight", tensor_ne(weight), {kernel_width, in_channels, out_channels, 1});
    validate_ne("vocoder.audio_encoder.generator.0.layer.bias", tensor_ne(bias), {out_channels, 1, 1, 1});

    const size_t mem_size = 128 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create prompt encoder pre context");
    }
    ggml_tensor * values = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in_channels, frames);
    ggml_set_name(values, "dots.vocoder.audio_encoder.pre.waveform");
    ggml_set_input(values);
    int64_t output_frames = 0;
    ggml_tensor * cur = conv1d_s_2d(
        ctx,
        values,
        weight,
        bias,
        frames,
        out_channels,
        1,
        static_cast<int>(kernel_width),
        1,
        spec.vocoder.causal_encoder,
        &output_frames);
    cur = ggml_leaky_relu(ctx, cur, 0.2f, false);
    ggml_tensor * output = ggml_dup(ctx, cur);
    ggml_set_name(output, "dots.vocoder.audio_encoder.pre.output");
    ggml_set_output(output);
    validate_ne("vocoder.audio_encoder.pre.output", tensor_ne(output), {out_channels, output_frames, 1, 1});

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate prompt encoder pre graph tensors");
    }
    ggml_backend_tensor_set(values, waveform.data(), 0, waveform.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("prompt encoder pre graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(out_channels) * static_cast<size_t>(output_frames));
    ggml_backend_tensor_get(output, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    if (out_frames != nullptr) {
        *out_frames = output_frames;
    }
    return ggml_to_source_2d(out_ggml, out_channels, output_frames);
}

std::vector<float> run_prompt_encoder_stage(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    const int stage_index,
    const int64_t frames,
    int64_t * out_frames) {
    if (stage_index < 0 || stage_index >= static_cast<int>(spec.vocoder.encoder_downsample_factors.size())) {
        throw Error("prompt encoder stage_index is outside metadata stage count");
    }
    if (static_cast<size_t>(stage_index + 1) >= spec.vocoder.encoder_channels.size()) {
        throw Error("prompt encoder stage requires encoder_channels metadata for input and output");
    }
    const int64_t in_channels = spec.vocoder.encoder_channels[static_cast<size_t>(stage_index)];
    const int64_t out_channels = spec.vocoder.encoder_channels[static_cast<size_t>(stage_index + 1)];
    const int downsample_factor = spec.vocoder.encoder_downsample_factors[static_cast<size_t>(stage_index)];
    if (frames <= 0 || in_channels <= 0 || out_channels <= 0 || downsample_factor <= 0) {
        throw Error("prompt encoder stage requires positive dimensions");
    }
    if (values.size() != static_cast<size_t>(frames) * static_cast<size_t>(in_channels)) {
        throw Error("prompt encoder stage input size must be frames * in_channels");
    }
    const int generator_index = 2 + stage_index * 3;
    const std::string down_prefix = "vocoder.audio_encoder.generator." + std::to_string(generator_index) + ".layer";
    ggml_tensor * down_weight = model.require_tensor(down_prefix + ".weight");
    ggml_tensor * down_bias = model.require_tensor(down_prefix + ".bias");
    validate_ne(down_prefix + ".weight", tensor_ne(down_weight), {downsample_factor * 2, in_channels, out_channels, 1});
    validate_ne(down_prefix + ".bias", tensor_ne(down_bias), {out_channels, 1, 1, 1});
    const int stack_count = spec.vocoder.encoder_stacks;
    if (stack_count <= 0) {
        throw Error("prompt encoder stage requires positive encoder_stacks metadata");
    }
    const int stack_generator_index = 3 + stage_index * 3;
    std::vector<Conv1dTensors> dilated;
    std::vector<Conv1dTensors> point;
    dilated.reserve(static_cast<size_t>(stack_count));
    point.reserve(static_cast<size_t>(stack_count));
    for (int layer = 0; layer < stack_count; ++layer) {
        const std::string layer_prefix =
            "vocoder.audio_encoder.generator." + std::to_string(stack_generator_index) +
            ".layers." + std::to_string(layer);
        Conv1dTensors conv_dilated{
            model.require_tensor(layer_prefix + ".2.weight"),
            model.require_tensor(layer_prefix + ".2.bias"),
        };
        Conv1dTensors conv_point{
            model.require_tensor(layer_prefix + ".5.weight"),
            model.require_tensor(layer_prefix + ".5.bias"),
        };
        validate_ne(layer_prefix + ".2.weight", tensor_ne(conv_dilated.weight), {spec.vocoder.encoder_stack_kernel_size, out_channels, out_channels, 1});
        validate_ne(layer_prefix + ".2.bias", tensor_ne(conv_dilated.bias), {out_channels, 1, 1, 1});
        validate_ne(layer_prefix + ".5.weight", tensor_ne(conv_point.weight), {spec.vocoder.encoder_stack_kernel_size, out_channels, out_channels, 1});
        validate_ne(layer_prefix + ".5.bias", tensor_ne(conv_point.bias), {out_channels, 1, 1, 1});
        dilated.push_back(conv_dilated);
        point.push_back(conv_point);
    }

    const size_t mem_size = 384 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create prompt encoder stage context");
    }
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in_channels, frames);
    ggml_set_name(input, "dots.vocoder.audio_encoder.stage.values");
    ggml_set_input(input);
    int64_t cur_frames = 0;
    ggml_tensor * cur = conv1d_s_2d(
        ctx,
        input,
        down_weight,
        down_bias,
        frames,
        out_channels,
        downsample_factor,
        downsample_factor * 2,
        1,
        spec.vocoder.causal_encoder,
        &cur_frames);
    for (int layer = 0; layer < stack_count; ++layer) {
        ggml_tensor * residual = cur;
        ggml_tensor * branch = ggml_leaky_relu(ctx, cur, 0.01f, false);
        int64_t branch_frames = 0;
        int dilation = 1;
        for (int i = 0; i < layer; ++i) {
            dilation *= spec.vocoder.encoder_stack_dilation_base;
        }
        branch = conv1d_s_2d(
            ctx,
            branch,
            dilated[static_cast<size_t>(layer)].weight,
            dilated[static_cast<size_t>(layer)].bias,
            cur_frames,
            out_channels,
            1,
            spec.vocoder.encoder_stack_kernel_size,
            dilation,
            spec.vocoder.causal_encoder,
            &branch_frames);
        if (branch_frames != cur_frames) {
            ggml_free(ctx);
            throw Error("prompt encoder ResStack dilated conv changed frame count");
        }
        branch = ggml_leaky_relu(ctx, branch, 0.01f, false);
        branch = conv1d_s_2d(
            ctx,
            branch,
            point[static_cast<size_t>(layer)].weight,
            point[static_cast<size_t>(layer)].bias,
            cur_frames,
            out_channels,
            1,
            spec.vocoder.encoder_stack_kernel_size,
            1,
            spec.vocoder.causal_encoder,
            &branch_frames);
        if (branch_frames != cur_frames) {
            ggml_free(ctx);
            throw Error("prompt encoder ResStack point conv changed frame count");
        }
        cur = ggml_add(ctx, residual, branch);
    }
    ggml_tensor * output = ggml_dup(ctx, cur);
    ggml_set_name(output, "dots.vocoder.audio_encoder.stage.output");
    ggml_set_output(output);
    validate_ne("vocoder.audio_encoder.stage.output", tensor_ne(output), {out_channels, cur_frames, 1, 1});

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 2048, false);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate prompt encoder stage graph tensors");
    }
    const std::vector<float> input_ggml = source_to_ggml_2d(values, frames, in_channels);
    ggml_backend_tensor_set(input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("prompt encoder stage graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(out_channels) * static_cast<size_t>(cur_frames));
    ggml_backend_tensor_get(output, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    if (out_frames != nullptr) {
        *out_frames = cur_frames;
    }
    return ggml_to_source_2d(out_ggml, out_channels, cur_frames);
}

std::vector<float> run_prompt_encoder_post(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & values,
    const int64_t frames,
    int64_t * out_frames) {
    if (spec.vocoder.encoder_channels.empty()) {
        throw Error("prompt encoder post requires encoder_channels metadata");
    }
    const int64_t in_channels = spec.vocoder.encoder_channels.back();
    const int64_t out_channels = spec.vocoder.latent_dim;
    if (frames <= 0 || in_channels <= 0 || out_channels <= 0) {
        throw Error("prompt encoder post requires positive dimensions");
    }
    if (values.size() != static_cast<size_t>(frames) * static_cast<size_t>(in_channels)) {
        throw Error("prompt encoder post input size must be frames * in_channels");
    }
    const int stage_count = static_cast<int>(spec.vocoder.encoder_downsample_factors.size());
    const int generator_index = 2 + stage_count * 3;
    const std::string prefix = "vocoder.audio_encoder.generator." + std::to_string(generator_index) + ".layer";
    ggml_tensor * weight = model.require_tensor(prefix + ".weight");
    ggml_tensor * bias = model.require_tensor(prefix + ".bias");
    const int64_t kernel_width =
        spec.vocoder.encoder_lookahead > 0 ?
            static_cast<int64_t>(spec.vocoder.encoder_lookahead) * 2 + 1 :
            static_cast<int64_t>(spec.vocoder.encoder_proj_kernel_size);
    const bool causal = spec.vocoder.encoder_lookahead > 0 ? false : spec.vocoder.causal_encoder;
    validate_ne(prefix + ".weight", tensor_ne(weight), {kernel_width, in_channels, out_channels, 1});
    validate_ne(prefix + ".bias", tensor_ne(bias), {out_channels, 1, 1, 1});

    const size_t mem_size = 128 * 1024 * 1024;
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params params;
    params.mem_size = mem.size();
    params.mem_buffer = mem.data();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw Error("failed to create prompt encoder post context");
    }
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in_channels, frames);
    ggml_set_name(input, "dots.vocoder.audio_encoder.post.values");
    ggml_set_input(input);
    int64_t encoded_frames = 0;
    ggml_tensor * cur = conv1d_s_2d(
        ctx,
        input,
        weight,
        bias,
        frames,
        out_channels,
        1,
        static_cast<int>(kernel_width),
        1,
        causal,
        &encoded_frames);
    ggml_tensor * output = ggml_dup(ctx, cur);
    ggml_set_name(output, "dots.vocoder.audio_encoder.post.encoded");
    ggml_set_output(output);
    validate_ne("vocoder.audio_encoder.post.encoded", tensor_ne(output), {out_channels, encoded_frames, 1, 1});
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t buffer = alloc_backend_ctx_tensors_checked(ctx, model.backend, model.options, "runtime graph");
    if (buffer == nullptr) {
        ggml_free(ctx);
        throw Error("failed to allocate prompt encoder post graph tensors");
    }
    const std::vector<float> input_ggml = source_to_ggml_2d(values, frames, in_channels);
    ggml_backend_tensor_set(input, input_ggml.data(), 0, input_ggml.size() * sizeof(float));
    const enum ggml_status status = ggml_backend_graph_compute(model.backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        throw Error("prompt encoder post graph compute failed");
    }
    std::vector<float> out_ggml(static_cast<size_t>(out_channels) * static_cast<size_t>(encoded_frames));
    ggml_backend_tensor_get(output, out_ggml.data(), 0, out_ggml.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    if (out_frames != nullptr) {
        *out_frames = encoded_frames;
    }
    return ggml_to_source_2d(out_ggml, out_channels, encoded_frames);
}

std::vector<float> run_prompt_encoder_mi_pre_proj(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & encoded,
    const int64_t frames) {
    std::unique_ptr<PromptEncoderMiPreProjStepOwner> owner = build_prompt_encoder_mi_pre_proj_step_owner(spec, model);
    return run_prompt_encoder_mi_pre_proj_owner(*owner, model, encoded, frames);
}

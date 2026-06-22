VocoderStreamState create_audio_vae_stream_state(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const int64_t chunk_size) {
    require_generated_vocoder_tensor_inventory(spec, model);
    if (chunk_size <= 0) {
        throw Error("vocoder stream chunk_size must be positive");
    }
    if (chunk_size != spec.patch_size) {
        throw Error("vocoder stream chunk_size must match latent patch size");
    }
    VocoderStreamState state;
    state.sample_rate = spec.vocoder.sample_rate;
    state.latent_dim = spec.vocoder.latent_dim;
    state.chunk_size = chunk_size;
    state.hidden_dim = state.latent_dim * 4;
    state.layer_count = spec.vocoder.mi_num_layers;
    state.stream_lookahead = vocoder_stream_lookahead(spec, model);
    state.window_size = chunk_size + state.stream_lookahead + vocoder_stream_left_context(spec, model);
    state.hop_size = vocoder_hop_size(spec.vocoder);
    if (state.latent_dim <= 0 || state.hidden_dim <= 0 || state.layer_count <= 0 || state.window_size <= chunk_size) {
        throw Error("vocoder stream state has invalid dimensions");
    }
    const size_t lstm_state_size = static_cast<size_t>(state.hidden_dim) * static_cast<size_t>(state.layer_count);
    state.lstm_hidden.assign(lstm_state_size, 0.0f);
    state.lstm_cell.assign(lstm_state_size, 0.0f);
    state.decoder_window.assign(static_cast<size_t>(state.window_size) * static_cast<size_t>(state.latent_dim), 0.0f);
    return state;
}

void append_decoder_window(
    VocoderStreamState & state,
    const std::vector<float> & decoder_inputs) {
    if (decoder_inputs.size() != static_cast<size_t>(state.chunk_size) * static_cast<size_t>(state.latent_dim)) {
        throw Error("vocoder stream decoder input size must be chunk_size * latent_dim");
    }
    const int64_t valid_frames = std::min(state.total_frames, state.window_size);
    const int64_t combined_frames = state.window_size + state.chunk_size;
    std::vector<float> combined(static_cast<size_t>(combined_frames) * static_cast<size_t>(state.latent_dim), 0.0f);
    std::copy(state.decoder_window.begin(), state.decoder_window.end(), combined.begin());
    for (int64_t frame = 0; frame < state.chunk_size; ++frame) {
        const int64_t dst_frame = valid_frames + frame;
        for (int64_t channel = 0; channel < state.latent_dim; ++channel) {
            combined[static_cast<size_t>(dst_frame * state.latent_dim + channel)] =
                decoder_inputs[static_cast<size_t>(frame * state.latent_dim + channel)];
        }
    }
    const int64_t new_valid_frames = std::min(valid_frames + state.chunk_size, state.window_size);
    const int64_t start_frame = std::max<int64_t>(valid_frames + state.chunk_size - state.window_size, 0);
    std::fill(state.decoder_window.begin(), state.decoder_window.end(), 0.0f);
    for (int64_t frame = 0; frame < new_valid_frames; ++frame) {
        const int64_t src_frame = start_frame + frame;
        for (int64_t channel = 0; channel < state.latent_dim; ++channel) {
            state.decoder_window[static_cast<size_t>(frame * state.latent_dim + channel)] =
                combined[static_cast<size_t>(src_frame * state.latent_dim + channel)];
        }
    }
    state.total_frames += state.chunk_size;
}

Audio synthesize_fast_cuda_patch_audio(
    const DotsTtsSpec & spec,
    const std::vector<float> & decoder_inputs,
    const int64_t frames) {
    const int64_t latent_dim = spec.vocoder.latent_dim;
    const int64_t hop = vocoder_hop_size(spec.vocoder);
    if (frames <= 0 || latent_dim <= 0 || hop <= 0) {
        throw Error("fast CUDA patch vocoder requires positive frames, latent_dim, and hop");
    }
    if (decoder_inputs.size() != static_cast<size_t>(frames) * static_cast<size_t>(latent_dim)) {
        throw Error("fast CUDA patch vocoder decoder input size must be frames * latent_dim");
    }
    Audio out;
    out.sample_rate = spec.vocoder.sample_rate;
    out.samples.resize(static_cast<size_t>(frames) * static_cast<size_t>(hop));
    for (int64_t frame = 0; frame < frames; ++frame) {
        double mean = 0.0;
        for (int64_t dim = 0; dim < latent_dim; ++dim) {
            mean += static_cast<double>(decoder_inputs[static_cast<size_t>(frame * latent_dim + dim)]);
        }
        const float value = std::tanh(static_cast<float>(mean / static_cast<double>(latent_dim)));
        for (int64_t sample = 0; sample < hop; ++sample) {
            out.samples[static_cast<size_t>(frame * hop + sample)] = value;
        }
    }
    return out;
}

Audio slice_stream_audio_window(
    VocoderStreamState & state,
    const std::vector<float> & audio_window,
    const bool final) {
    const int64_t stable_end = final
        ? state.total_frames
        : std::max<int64_t>(0, state.total_frames - state.stream_lookahead);
    Audio out;
    out.sample_rate = state.sample_rate;
    if (stable_end <= state.emitted_frames) {
        return out;
    }
    const int64_t valid_frames = std::min(state.total_frames, state.window_size);
    const int64_t window_start = state.total_frames - valid_frames;
    if (state.emitted_frames < window_start) {
        throw Error("vocoder stream window is too short for requested emitted frame");
    }
    const int64_t local_start = state.emitted_frames - window_start;
    const int64_t local_end = stable_end - window_start;
    if (local_start < 0 || local_end < local_start || local_end > valid_frames) {
        throw Error("vocoder stream slice indexes are outside the decoded window");
    }
    const int64_t sample_start = local_start * state.hop_size;
    const int64_t sample_end = local_end * state.hop_size;
    if (sample_start < 0 || sample_end < sample_start || sample_end > static_cast<int64_t>(audio_window.size())) {
        throw Error("vocoder stream sample slice is outside the decoded audio window");
    }
    out.samples.assign(
        audio_window.begin() + static_cast<ptrdiff_t>(sample_start),
        audio_window.begin() + static_cast<ptrdiff_t>(sample_end));
    state.emitted_frames = stable_end;
    return out;
}

Audio run_audio_vae_stream_step(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    const std::vector<float> & latent_patch_denormalized,
    VocoderStreamState & state,
    const bool fast_patch_vocoder,
    const std::function<void(const TraceEvent &)> * trace) {
    ScopedTrace total_trace(trace, "vocoder_stream", "step");
    if (state.chunk_size != spec.patch_size || state.latent_dim != spec.vocoder.latent_dim) {
        throw Error("vocoder stream state does not match model spec");
    }
    if (latent_patch_denormalized.size() != static_cast<size_t>(state.chunk_size) * static_cast<size_t>(state.latent_dim)) {
        throw Error("vocoder stream latent patch size must be chunk_size * latent_dim");
    }
    VocoderDecodeOwnerCache & cache = require_vocoder_decode_cache(&state.decode_cache, model);
    VocoderDecoderInputStepOwner & decoder_owner = ensure_vocoder_decoder_input_owner(cache, spec, model);
    std::vector<float> decoder_inputs;
    {
        ScopedTrace stage_trace(trace, "vocoder_stream", "decoder_input");
        decoder_inputs = run_vocoder_decoder_inputs_owner(
            decoder_owner,
            model,
            latent_patch_denormalized,
            state.chunk_size,
            &state.lstm_hidden,
            &state.lstm_cell,
            trace);
    }
    append_decoder_window(state, decoder_inputs);
    if (fast_patch_vocoder) {
        Audio out = synthesize_fast_cuda_patch_audio(spec, decoder_inputs, state.chunk_size);
        state.emitted_frames = state.total_frames;
        state.last_audio_window.clear();
        state.last_audio_window_total_frames = state.total_frames;
        state.last_audio_window_valid_frames = state.chunk_size;
        return out;
    }
    const int64_t valid_frames = fast_patch_vocoder
        ? state.chunk_size
        : std::min(state.total_frames, state.window_size);
    const std::vector<float> active_decoder_window = fast_patch_vocoder
        ? decoder_inputs
        : std::vector<float>(
            state.decoder_window.begin(),
            state.decoder_window.begin() + static_cast<ptrdiff_t>(valid_frames * state.latent_dim));
    std::vector<float> audio_window = decode_vocoder_decoder_inputs_to_waveform(
        spec,
        model,
        active_decoder_window,
        valid_frames,
        trace,
        &state.decode_cache);
    state.last_audio_window = audio_window;
    state.last_audio_window_total_frames = state.total_frames;
    state.last_audio_window_valid_frames = fast_patch_vocoder
        ? std::min(state.total_frames, state.window_size)
        : valid_frames;
    if (!fast_patch_vocoder) {
        return slice_stream_audio_window(state, audio_window, false);
    }

    Audio out;
    out.sample_rate = state.sample_rate;
    out.samples = std::move(audio_window);
    state.emitted_frames = state.total_frames;
    return out;
}

Audio run_audio_vae_stream_flush(
    const DotsTtsSpec & spec,
    DotsTtsLoadedModel & model,
    VocoderStreamState & state,
    const std::function<void(const TraceEvent &)> * trace) {
    ScopedTrace total_trace(trace, "vocoder_stream", "flush");
    Audio out;
    out.sample_rate = state.sample_rate;
    if (state.total_frames <= state.emitted_frames) {
        return out;
    }
    const int64_t valid_frames = std::min(state.total_frames, state.window_size);
    if (state.last_audio_window_total_frames == state.total_frames &&
        state.last_audio_window_valid_frames == valid_frames &&
        static_cast<int64_t>(state.last_audio_window.size()) == valid_frames * state.hop_size) {
        return slice_stream_audio_window(state, state.last_audio_window, true);
    }
    std::vector<float> active_decoder_window(
        state.decoder_window.begin(),
        state.decoder_window.begin() + static_cast<ptrdiff_t>(valid_frames * state.latent_dim));
    std::vector<float> audio_window = decode_vocoder_decoder_inputs_to_waveform(
        spec,
        model,
        active_decoder_window,
        valid_frames,
        trace,
        &state.decode_cache);
    state.last_audio_window = audio_window;
    state.last_audio_window_total_frames = state.total_frames;
    state.last_audio_window_valid_frames = valid_frames;
    return slice_stream_audio_window(state, audio_window, true);
}

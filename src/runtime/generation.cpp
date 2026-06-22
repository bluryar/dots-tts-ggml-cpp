#include "dots_tts_internal.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace dots_tts {
StreamingScheduleOutput DotsTtsRuntime::run_streaming_schedule_with_callback(
    const std::vector<int32_t> & schedule_ids,
    const std::vector<int32_t> & audio_placeholder_ids,
    const std::vector<float> & z0_patches,
    const std::vector<float> & time_hiddens,
    const float guidance_scale,
    const float eos_threshold,
    int64_t max_audio_patch_count,
    const bool optimized_decode_inputs,
    const std::vector<float> & global_condition,
    const RuntimeLatentPatchCallback * patch_callback) const {
    if (schedule_ids.empty()) {
        throw Error("streaming schedule_ids must not be empty");
    }
    if (audio_placeholder_ids.empty()) {
        throw Error("streaming audio_placeholder_ids must not be empty");
    }
    const int64_t patch_values = impl_->spec.patch_size * impl_->spec.latent_dim;
    if (patch_values <= 0 || z0_patches.empty() ||
        z0_patches.size() % static_cast<size_t>(patch_values) != 0) {
        throw Error("streaming z0_patches size must be patch_count * patch_size * latent_dim");
    }
    const int64_t patch_count = static_cast<int64_t>(z0_patches.size() / static_cast<size_t>(patch_values));
    if (max_audio_patch_count <= 0) {
        max_audio_patch_count = patch_count;
    }
    if (max_audio_patch_count < patch_count) {
        throw Error("streaming max_audio_patch_count must cover all z0 patches");
    }
    const int64_t step_count = static_cast<int64_t>(time_hiddens.size()) / impl_->spec.dit.time_freq_embedding_length;
    if (step_count <= 0 ||
        time_hiddens.size() != static_cast<size_t>(step_count) * static_cast<size_t>(impl_->spec.dit.time_freq_embedding_length)) {
        throw Error("streaming time_hiddens size must be steps * time_freq_embedding_length");
    }

    StreamingScheduleOutput out;
    out.schedule_ids = schedule_ids;
    for (size_t i = 0; i < schedule_ids.size(); ++i) {
        if (std::find(audio_placeholder_ids.begin(), audio_placeholder_ids.end(), schedule_ids[i]) != audio_placeholder_ids.end()) {
            out.span_positions.push_back(static_cast<int32_t>(i));
        }
    }
    if (out.span_positions.empty()) {
        throw Error("streaming schedule must contain at least one audio placeholder");
    }
    if (patch_count > static_cast<int64_t>(out.span_positions.size())) {
        throw Error("streaming z0 patches cannot exceed audio placeholders");
    }
    const int64_t prefill_end = out.span_positions.front();
    if (prefill_end <= 0) {
        throw Error("streaming schedule requires a non-empty prefix before first audio span");
    }

    std::vector<int32_t> prefill_ids(schedule_ids.begin(), schedule_ids.begin() + static_cast<ptrdiff_t>(prefill_end));
    std::vector<int32_t> prefill_positions(static_cast<size_t>(prefill_end));
    for (int64_t i = 0; i < prefill_end; ++i) {
        prefill_positions[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    }
    {
        RuntimeTraceScope trace(&impl_->options.trace, "generation", "qwen2_prefill");
        out.prefill = qwen2_prefill(prefill_ids, prefill_positions);
    }

    const size_t llm_hidden = static_cast<size_t>(impl_->spec.llm.hidden_size);
    const int64_t dit_hidden = impl_->spec.dit.hidden_size;
    std::vector<float> last_hidden(llm_hidden);
    {
        RuntimeTraceScope trace(&impl_->options.trace, "generation", "qwen2_prefill_materialize");
        std::copy(
            out.prefill.final_hidden.end() - static_cast<ptrdiff_t>(llm_hidden),
            out.prefill.final_hidden.end(),
            last_hidden.begin());
    }
    {
        RuntimeTraceScope trace(&impl_->options.trace, "generation", "initial_core_projection");
        out.initial_projected_hidden = core_project_hidden(last_hidden, 1);
        out.initial_null_projected_hidden = core_project_hidden(std::vector<float>(llm_hidden, 0.0f), 1);
    }

    std::vector<float> history_projected;
    std::vector<float> cfg_history_projected;
    int64_t history_frames = 0;
    {
        RuntimeTraceScope trace(&impl_->options.trace, "generation", "generation_state_from_prefill");
        out.final_state = generation_state_from_prefill(
            out.prefill.layer_keys,
            out.prefill.layer_values,
            prefill_end,
            static_cast<int64_t>(schedule_ids.size()),
            impl_->spec.patch_encoder.out_ds_rate * max_audio_patch_count,
            last_hidden,
            out.prefill.logits);
    }

    int64_t position = prefill_end;
    size_t span_cursor = 0;
    int64_t audio_index = 0;
    while (position < static_cast<int64_t>(schedule_ids.size()) && audio_index < patch_count) {
        const int32_t token_id = schedule_ids[static_cast<size_t>(position)];
        const bool is_audio = std::find(audio_placeholder_ids.begin(), audio_placeholder_ids.end(), token_id) != audio_placeholder_ids.end();
        if (is_audio) {
            StreamingScheduleEventOutput event;
            event.kind = "audio";
            event.audio.schedule_position = position;
            event.audio.audio_index = audio_index;
            event.audio.eos = should_stop_after_current_audio(
                out.final_state.llm_state.last_hidden,
                1,
                eos_threshold,
                out.stopped_by_eos);
            event.audio.stop_after_current_audio = event.audio.eos.stop;

            ScheduledLatentChainStepOutput & step = event.audio.latent_step;
            FmAssemblyInput assembly;
            assembly.hidden_projected = out.initial_projected_hidden;
            assembly.null_hidden_projected = out.initial_null_projected_hidden;
            assembly.history_projected = history_projected;
            assembly.cfg_history_projected = cfg_history_projected;
            assembly.history_frames = history_frames;
            assembly.max_audio_patch_count = max_audio_patch_count;
            assembly.optimized = optimized_decode_inputs;
            step.decode_inputs = fm_assemble_from_projected(assembly);
            const std::vector<float> additive_mask = attention_mask_to_ggml_additive(
                impl_->spec,
                step.decode_inputs.attention_mask,
                step.decode_inputs.total_len);
            const auto z_begin = z0_patches.begin() + static_cast<ptrdiff_t>(audio_index * patch_values);
            const std::vector<float> z0(z_begin, z_begin + static_cast<ptrdiff_t>(patch_values));
            {
                RuntimeTraceScope trace(&impl_->options.trace, "generation", "dit_solver");
                step.solver = run_dit_euler_solver(
                    z0,
                    step.decode_inputs.input_sequence,
                    step.decode_inputs.cfg_sequence,
                    time_hiddens,
                    step.decode_inputs.positions,
                    step.decode_inputs.total_len,
                    step_count,
                    guidance_scale,
                    additive_mask,
                    global_condition);
            }
            step.audio_patch_denormalized = denormalize_latent(step.solver.final_z);
            {
                RuntimeTraceScope trace(&impl_->options.trace, "generation", "latent_core_projection");
                step.history_projected = core_project_latent(step.solver.final_z, impl_->spec.patch_size);
            }
            history_projected.insert(history_projected.end(), step.history_projected.begin(), step.history_projected.end());
            cfg_history_projected.insert(cfg_history_projected.end(), step.history_projected.begin(), step.history_projected.end());
            history_frames += impl_->spec.patch_size;

            GenerationStepResult feedback;
            {
                RuntimeTraceScope trace(&impl_->options.trace, "generation", "audio_feedback");
                feedback = generation_consume_audio_patch(out.final_state, step.audio_patch_denormalized);
            }
            if (!feedback.patch_step) {
                throw Error("streaming audio patch did not produce a patch encoder step");
            }
            step.patch_step = *feedback.patch_step;
            step.feedback_step = std::move(feedback.llm_step);
            step.state_after_step = out.final_state;

            const int64_t next_position = position + 1;
            const bool next_is_audio =
                next_position < static_cast<int64_t>(schedule_ids.size()) &&
                std::find(audio_placeholder_ids.begin(), audio_placeholder_ids.end(), schedule_ids[static_cast<size_t>(next_position)]) != audio_placeholder_ids.end() &&
                audio_index + 1 < patch_count;
            if (next_is_audio) {
                RuntimeTraceScope trace(&impl_->options.trace, "generation", "feedback_core_projection");
                step.appended_projected_hidden = core_project_hidden(step.feedback_step.final_hidden, 1);
                step.appended_null_projected_hidden = core_project_hidden(std::vector<float>(llm_hidden, 0.0f), 1);
                history_projected.insert(history_projected.end(), step.appended_projected_hidden.begin(), step.appended_projected_hidden.end());
                cfg_history_projected.insert(cfg_history_projected.end(), step.appended_null_projected_hidden.begin(), step.appended_null_projected_hidden.end());
                history_frames += 1;
            }
            if (static_cast<int64_t>(history_projected.size()) != history_frames * dit_hidden ||
                static_cast<int64_t>(cfg_history_projected.size()) != history_frames * dit_hidden) {
                throw Error("streaming projected history size mismatch after audio");
            }
            out.events.push_back(std::move(event));
            out.emitted_audio_patch_count += 1;
            if (patch_callback != nullptr &&
                !(*patch_callback)(
                    out.events.back().audio.latent_step.audio_patch_denormalized,
                    out.events.back().audio.audio_index,
                    true)) {
                out.payload_audio_patch_count = out.emitted_audio_patch_count;
                return out;
            }
            position += 1;
            span_cursor += 1;
            audio_index += 1;
            if (out.events.back().audio.stop_after_current_audio) {
                out.stopped_by_eos = true;
                out.stop_position = position - 1;
                break;
            }
            continue;
        }

        while (span_cursor < out.span_positions.size() && out.span_positions[span_cursor] < position) {
            span_cursor += 1;
        }
        const int64_t next_audio_position =
            span_cursor < out.span_positions.size() ? out.span_positions[span_cursor] : static_cast<int64_t>(schedule_ids.size());
        if (next_audio_position <= position) {
            throw Error("streaming text chunk did not advance");
        }
        StreamingScheduleEventOutput event;
        event.kind = "text";
        event.text.start_position = position;
        event.text.end_position = next_audio_position;
        event.text.token_ids.assign(
            schedule_ids.begin() + static_cast<ptrdiff_t>(position),
            schedule_ids.begin() + static_cast<ptrdiff_t>(next_audio_position));
        {
            RuntimeTraceScope trace(&impl_->options.trace, "generation", "text_feedback");
            for (const int32_t text_token_id : event.text.token_ids) {
                GenerationStepResult text_step = generation_consume_text_token(out.final_state, text_token_id);
                event.text.token_steps.push_back(std::move(text_step.llm_step));
            }
        }
        {
            RuntimeTraceScope trace(&impl_->options.trace, "generation", "text_core_projection");
            event.text.appended_projected_hidden = core_project_hidden(out.final_state.llm_state.last_hidden, 1);
            event.text.appended_null_projected_hidden = core_project_hidden(std::vector<float>(llm_hidden, 0.0f), 1);
        }
        history_projected.insert(history_projected.end(), event.text.appended_projected_hidden.begin(), event.text.appended_projected_hidden.end());
        cfg_history_projected.insert(cfg_history_projected.end(), event.text.appended_null_projected_hidden.begin(), event.text.appended_null_projected_hidden.end());
        history_frames += 1;
        event.text.state_after_text = out.final_state;
        out.events.push_back(std::move(event));
        position = next_audio_position;
    }
    out.payload_audio_patch_count = out.emitted_audio_patch_count;
    return out;
}

StreamingScheduleOutput DotsTtsRuntime::run_streaming_schedule(
    const std::vector<int32_t> & schedule_ids,
    const std::vector<int32_t> & audio_placeholder_ids,
    const std::vector<float> & z0_patches,
    const std::vector<float> & time_hiddens,
    const float guidance_scale,
    const float eos_threshold,
    const int64_t max_audio_patch_count,
    const bool optimized_decode_inputs,
    const std::vector<float> & global_condition) const {
    return run_streaming_schedule_with_callback(
        schedule_ids,
        audio_placeholder_ids,
        z0_patches,
        time_hiddens,
        guidance_scale,
        eos_threshold,
        max_audio_patch_count,
        optimized_decode_inputs,
        global_condition,
        nullptr);
}

StreamingScheduleOutput DotsTtsRuntime::run_prompt_prefilled_streaming_schedule_with_callback(
    const std::vector<int32_t> & schedule_ids,
    const std::vector<int32_t> & audio_placeholder_ids,
    const std::vector<float> & prompt_patches,
    const std::vector<float> & prompt_latents,
    const int64_t prompt_patch_count,
    const std::vector<float> & z0_patches,
    const std::vector<float> & time_hiddens,
    const float guidance_scale,
    const float eos_threshold,
    int64_t max_audio_patch_count,
    const bool optimized_decode_inputs,
    const std::vector<float> & global_condition,
    const RuntimeLatentPatchCallback * patch_callback) const {
    if (schedule_ids.empty()) {
        throw Error("prompt streaming schedule_ids must not be empty");
    }
    if (audio_placeholder_ids.empty()) {
        throw Error("prompt streaming audio_placeholder_ids must not be empty");
    }
    if (prompt_patch_count <= 0) {
        throw Error("prompt streaming requires positive prompt_patch_count");
    }
    const int64_t patch_values = impl_->spec.patch_size * impl_->spec.latent_dim;
    if (patch_values <= 0 || z0_patches.empty() ||
        z0_patches.size() % static_cast<size_t>(patch_values) != 0) {
        throw Error("prompt streaming z0_patches size must be patch_count * patch_size * latent_dim");
    }
    const int64_t decode_patch_count = static_cast<int64_t>(z0_patches.size() / static_cast<size_t>(patch_values));
    if (max_audio_patch_count <= 0) {
        max_audio_patch_count = prompt_patch_count + decode_patch_count;
    }
    if (max_audio_patch_count < prompt_patch_count + decode_patch_count) {
        throw Error("prompt streaming max_audio_patch_count must cover prompt plus decode patches");
    }
    const int64_t step_count = static_cast<int64_t>(time_hiddens.size()) / impl_->spec.dit.time_freq_embedding_length;
    if (step_count <= 0 ||
        time_hiddens.size() != static_cast<size_t>(step_count) * static_cast<size_t>(impl_->spec.dit.time_freq_embedding_length)) {
        throw Error("prompt streaming time_hiddens size must be steps * time_freq_embedding_length");
    }

    ScheduledPromptPrefillOutput prompt = prompt_prefill_schedule(
        schedule_ids,
        audio_placeholder_ids,
        prompt_patches,
        prompt_latents,
        prompt_patch_count,
        max_audio_patch_count);

    StreamingScheduleOutput out;
    out.schedule_ids = schedule_ids;
    out.span_positions = prompt.span_positions;
    out.prefill = std::move(prompt.prefill);
    out.final_state = std::move(prompt.final_state);
    out.dropped_regenerated_prompt_patch_count = 1;
    if (decode_patch_count > static_cast<int64_t>(out.span_positions.size()) - prompt_patch_count) {
        throw Error("prompt streaming z0 patches cannot exceed remaining audio placeholders");
    }

    const size_t llm_hidden = static_cast<size_t>(impl_->spec.llm.hidden_size);
    const int64_t dit_hidden = impl_->spec.dit.hidden_size;
    std::vector<float> prefix_sequence;
    std::vector<float> cfg_prefix_sequence;
    int64_t prefix_frames = 0;
    std::vector<float> last_appended_hidden_projected;
    std::vector<float> last_appended_null_projected;
    auto append_hidden_history = [&](const int64_t row) {
        if (row < 0 || row >= prompt.prefill_end) {
            throw Error("prompt streaming hidden history row is outside prefill");
        }
        const size_t offset = static_cast<size_t>(row) * llm_hidden;
        const std::vector<float> hidden(
            out.prefill.final_hidden.begin() + static_cast<ptrdiff_t>(offset),
            out.prefill.final_hidden.begin() + static_cast<ptrdiff_t>(offset + llm_hidden));
        const std::vector<float> projected = core_project_hidden(hidden, 1);
        const std::vector<float> null_projected = core_project_hidden(std::vector<float>(llm_hidden, 0.0f), 1);
        last_appended_hidden_projected = projected;
        last_appended_null_projected = null_projected;
        prefix_sequence.insert(prefix_sequence.end(), projected.begin(), projected.end());
        cfg_prefix_sequence.insert(cfg_prefix_sequence.end(), null_projected.begin(), null_projected.end());
        prefix_frames += 1;
    };
    auto append_prompt_patch_history = [&](const int64_t prompt_index) {
        const auto begin = prompt_patches.begin() + static_cast<ptrdiff_t>(prompt_index * patch_values);
        const std::vector<float> prompt_patch(begin, begin + static_cast<ptrdiff_t>(patch_values));
        const std::vector<float> projected = core_project_latent(prompt_patch, impl_->spec.patch_size);
        prefix_sequence.insert(prefix_sequence.end(), projected.begin(), projected.end());
        cfg_prefix_sequence.insert(cfg_prefix_sequence.end(), projected.begin(), projected.end());
        prefix_frames += impl_->spec.patch_size;
    };
    int64_t prompt_cursor = 0;
    for (int64_t prompt_index = 0; prompt_index < prompt_patch_count; ++prompt_index) {
        const int64_t span_position = prompt.prompt_span_positions[static_cast<size_t>(prompt_index)];
        if (span_position > prompt_cursor) {
            append_hidden_history(span_position - 1);
        }
        append_prompt_patch_history(prompt_index);
        const int64_t next_position = span_position + 1;
        const bool next_is_audio_span =
            next_position < static_cast<int64_t>(schedule_ids.size()) &&
            std::find(
                audio_placeholder_ids.begin(),
                audio_placeholder_ids.end(),
                schedule_ids[static_cast<size_t>(next_position)]) != audio_placeholder_ids.end();
        if (next_is_audio_span) {
            append_hidden_history(span_position);
        }
        prompt_cursor = span_position + 1;
    }
    if (prompt.prefill_end > prompt_cursor) {
        append_hidden_history(prompt.prefill_end - 1);
    }
    if (last_appended_hidden_projected.empty()) {
        throw Error("prompt streaming prefill did not append an FM hidden state");
    }
    out.initial_projected_hidden = last_appended_hidden_projected;
    out.initial_null_projected_hidden = last_appended_null_projected;

    int64_t position = prompt.prefill_end;
    size_t span_cursor = static_cast<size_t>(prompt_patch_count);
    int64_t audio_index = 0;
    while (position < static_cast<int64_t>(schedule_ids.size()) && audio_index < decode_patch_count) {
        const int32_t token_id = schedule_ids[static_cast<size_t>(position)];
        const bool is_audio = std::find(audio_placeholder_ids.begin(), audio_placeholder_ids.end(), token_id) != audio_placeholder_ids.end();
        if (is_audio) {
            StreamingScheduleEventOutput event;
            event.kind = "audio";
            event.audio.schedule_position = position;
            event.audio.audio_index = audio_index;
            event.audio.eos = should_stop_after_current_audio(
                out.final_state.llm_state.last_hidden,
                1,
                eos_threshold,
                out.stopped_by_eos);
            event.audio.stop_after_current_audio = event.audio.eos.stop;

            ScheduledLatentChainStepOutput & step = event.audio.latent_step;
            FmPrefixAssemblyInput assembly;
            assembly.prefix_sequence = prefix_sequence;
            assembly.cfg_prefix_sequence = cfg_prefix_sequence;
            assembly.prefix_frames = prefix_frames;
            assembly.max_audio_patch_count = max_audio_patch_count;
            assembly.optimized = optimized_decode_inputs;
            step.decode_inputs = assemble_fm_from_prefix_host(impl_->spec, assembly);
            const std::vector<float> additive_mask = attention_mask_to_ggml_additive(
                impl_->spec,
                step.decode_inputs.attention_mask,
                step.decode_inputs.total_len);
            const auto z_begin = z0_patches.begin() + static_cast<ptrdiff_t>(audio_index * patch_values);
            const std::vector<float> z0(z_begin, z_begin + static_cast<ptrdiff_t>(patch_values));
            step.solver = run_dit_euler_solver(
                z0,
                step.decode_inputs.input_sequence,
                step.decode_inputs.cfg_sequence,
                time_hiddens,
                step.decode_inputs.positions,
                step.decode_inputs.total_len,
                step_count,
                guidance_scale,
                additive_mask,
                global_condition);
            step.audio_patch_denormalized = denormalize_latent(step.solver.final_z);
            step.history_projected = core_project_latent(step.solver.final_z, impl_->spec.patch_size);
            prefix_sequence.insert(prefix_sequence.end(), step.history_projected.begin(), step.history_projected.end());
            cfg_prefix_sequence.insert(cfg_prefix_sequence.end(), step.history_projected.begin(), step.history_projected.end());
            prefix_frames += impl_->spec.patch_size;

            GenerationStepResult feedback = generation_consume_audio_patch(out.final_state, step.audio_patch_denormalized);
            if (!feedback.patch_step) {
                throw Error("prompt streaming audio patch did not produce a patch encoder step");
            }
            step.patch_step = *feedback.patch_step;
            step.feedback_step = std::move(feedback.llm_step);
            step.state_after_step = out.final_state;

            const int64_t next_position = position + 1;
            const bool next_is_audio =
                next_position < static_cast<int64_t>(schedule_ids.size()) &&
                std::find(audio_placeholder_ids.begin(), audio_placeholder_ids.end(), schedule_ids[static_cast<size_t>(next_position)]) != audio_placeholder_ids.end() &&
                audio_index + 1 < decode_patch_count;
            if (next_is_audio) {
                step.appended_projected_hidden = core_project_hidden(step.feedback_step.final_hidden, 1);
                step.appended_null_projected_hidden = core_project_hidden(std::vector<float>(llm_hidden, 0.0f), 1);
                prefix_sequence.insert(prefix_sequence.end(), step.appended_projected_hidden.begin(), step.appended_projected_hidden.end());
                cfg_prefix_sequence.insert(cfg_prefix_sequence.end(), step.appended_null_projected_hidden.begin(), step.appended_null_projected_hidden.end());
                prefix_frames += 1;
            }
            if (static_cast<int64_t>(prefix_sequence.size()) != prefix_frames * dit_hidden ||
                static_cast<int64_t>(cfg_prefix_sequence.size()) != prefix_frames * dit_hidden) {
                throw Error("prompt streaming FM prefix size mismatch after audio");
            }
            out.events.push_back(std::move(event));
            out.emitted_audio_patch_count += 1;
            if (patch_callback != nullptr) {
                const bool payload_patch =
                    out.events.back().audio.audio_index >= out.dropped_regenerated_prompt_patch_count;
                if (!(*patch_callback)(
                        out.events.back().audio.latent_step.audio_patch_denormalized,
                        out.events.back().audio.audio_index,
                        payload_patch)) {
                    out.payload_audio_patch_count = std::max<int64_t>(
                        0,
                        out.emitted_audio_patch_count - out.dropped_regenerated_prompt_patch_count);
                    return out;
                }
            }
            position += 1;
            span_cursor += 1;
            audio_index += 1;
            if (out.events.back().audio.stop_after_current_audio) {
                out.stopped_by_eos = true;
                out.stop_position = position - 1;
                break;
            }
            continue;
        }

        while (span_cursor < out.span_positions.size() && out.span_positions[span_cursor] < position) {
            span_cursor += 1;
        }
        const int64_t next_audio_position =
            span_cursor < out.span_positions.size() ? out.span_positions[span_cursor] : static_cast<int64_t>(schedule_ids.size());
        if (next_audio_position <= position) {
            throw Error("prompt streaming text chunk did not advance");
        }
        StreamingScheduleEventOutput event;
        event.kind = "text";
        event.text.start_position = position;
        event.text.end_position = next_audio_position;
        event.text.token_ids.assign(
            schedule_ids.begin() + static_cast<ptrdiff_t>(position),
            schedule_ids.begin() + static_cast<ptrdiff_t>(next_audio_position));
        for (const int32_t text_token_id : event.text.token_ids) {
            GenerationStepResult text_step = generation_consume_text_token(out.final_state, text_token_id);
            event.text.token_steps.push_back(std::move(text_step.llm_step));
        }
        event.text.appended_projected_hidden = core_project_hidden(out.final_state.llm_state.last_hidden, 1);
        event.text.appended_null_projected_hidden = core_project_hidden(std::vector<float>(llm_hidden, 0.0f), 1);
        prefix_sequence.insert(prefix_sequence.end(), event.text.appended_projected_hidden.begin(), event.text.appended_projected_hidden.end());
        cfg_prefix_sequence.insert(cfg_prefix_sequence.end(), event.text.appended_null_projected_hidden.begin(), event.text.appended_null_projected_hidden.end());
        prefix_frames += 1;
        event.text.state_after_text = out.final_state;
        out.events.push_back(std::move(event));
        position = next_audio_position;
    }
    out.payload_audio_patch_count = std::max<int64_t>(
        0,
        out.emitted_audio_patch_count - out.dropped_regenerated_prompt_patch_count);
    return out;
}

StreamingScheduleOutput DotsTtsRuntime::run_prompt_prefilled_streaming_schedule(
    const std::vector<int32_t> & schedule_ids,
    const std::vector<int32_t> & audio_placeholder_ids,
    const std::vector<float> & prompt_patches,
    const std::vector<float> & prompt_latents,
    const int64_t prompt_patch_count,
    const std::vector<float> & z0_patches,
    const std::vector<float> & time_hiddens,
    const float guidance_scale,
    const float eos_threshold,
    const int64_t max_audio_patch_count,
    const bool optimized_decode_inputs,
    const std::vector<float> & global_condition) const {
    return run_prompt_prefilled_streaming_schedule_with_callback(
        schedule_ids,
        audio_placeholder_ids,
        prompt_patches,
        prompt_latents,
        prompt_patch_count,
        z0_patches,
        time_hiddens,
        guidance_scale,
        eos_threshold,
        max_audio_patch_count,
        optimized_decode_inputs,
        global_condition,
        nullptr);
}


LatentGenerationInfo DotsTtsRuntime::generate_latent_info(const GenerationParams & params) {
    if (params.text.empty()) {
        throw Error("dots.tts generation requires non-empty text");
    }
    if (params.config.max_audio_tokens <= 0) {
        throw Error("max_audio_tokens must be positive");
    }
    if (params.config.steps <= 0) {
        throw Error("steps must be positive");
    }
    (void) impl_->ensure_loaded_model();
    PromptLatentsFromAudioOutput prompt_latents;
    const bool use_prompt_prefill = !params.prompt_audio_path.empty() && !params.prompt_text.empty();
    int64_t prompt_patch_count = 0;
    if (use_prompt_prefill) {
        prompt_latents = prepare_prompt_latents_from_audio(params.prompt_audio_path, params.config.seed);
        prompt_patch_count = prompt_latents.latents.patch_count;
        if (prompt_patch_count <= 0) {
            throw Error("prompt prefill produced no prompt audio patches");
        }
    }
    GenerationParams schedule_params = params;
    if (use_prompt_prefill) {
        const int64_t effective_audio_tokens =
            static_cast<int64_t>(params.config.max_audio_tokens) + prompt_patch_count + 1;
        if (effective_audio_tokens > static_cast<int64_t>(std::numeric_limits<int>::max())) {
            throw Error("prompt generation requested too many effective audio tokens");
        }
        schedule_params.config.max_audio_tokens = static_cast<int>(effective_audio_tokens);
    }
    const GenerationSchedule schedule = build_schedule(schedule_params);
    std::vector<int32_t> audio_ids;
    if (!params.tokenizer_path.empty()) {
        DotsTtsTokenizer tokenizer(params.tokenizer_path);
        audio_ids = audio_placeholder_token_ids(tokenizer);
    } else {
        DotsTtsTokenizer tokenizer = DotsTtsTokenizer::from_json(impl_->model_info.tokenizer_json);
        audio_ids = audio_placeholder_token_ids(tokenizer);
    }
    const int64_t available_spans = count_audio_spans(schedule.schedule_ids, audio_ids);
    if (available_spans <= 0) {
        throw Error("generation schedule must contain at least one audio placeholder");
    }
    if (use_prompt_prefill && available_spans <= prompt_patch_count + 1) {
        throw Error("generation schedule must contain prompt spans, regenerated prompt-tail span, and at least one payload span");
    }
    const int64_t decode_available_spans = available_spans - prompt_patch_count;
    const int64_t requested_payload_patch_count = std::min<int64_t>(
        static_cast<int64_t>(params.config.max_audio_tokens),
        decode_available_spans - (use_prompt_prefill ? 1 : 0));
    const int64_t requested_patch_count =
        use_prompt_prefill ? requested_payload_patch_count + 1 : requested_payload_patch_count;
    const std::vector<float> z0_patches = sample_latent_noise_patches(
        impl_->spec,
        requested_patch_count,
        params.config.seed);
    const std::vector<float> time_hiddens = flow_matching_time_hiddens(params.config.steps);
    const std::vector<float> global_condition = impl_->build_prompt_global_condition(params);
    const StreamingScheduleOutput streaming = use_prompt_prefill ?
        run_prompt_prefilled_streaming_schedule_with_callback(
            schedule.schedule_ids,
            audio_ids,
            prompt_latents.latents.prompt_patches,
            prompt_latents.latents.prompt_latents,
            prompt_patch_count,
            z0_patches,
            time_hiddens,
            params.config.cfg_strength,
            params.config.eos_threshold,
            prompt_patch_count + requested_patch_count,
            true,
            global_condition,
            nullptr) :
        run_streaming_schedule_with_callback(
            schedule.schedule_ids,
            audio_ids,
            z0_patches,
            time_hiddens,
            params.config.cfg_strength,
            params.config.eos_threshold,
            requested_patch_count,
            true,
            global_condition,
            nullptr);

    LatentGenerationInfo latent;
    latent.schedule = schedule;
    latent.patch_size = impl_->spec.patch_size;
    latent.latent_dim = impl_->spec.latent_dim;
    latent.emitted_audio_patch_count = streaming.emitted_audio_patch_count;
    latent.dropped_regenerated_prompt_patch_count = streaming.dropped_regenerated_prompt_patch_count;
    latent.payload_audio_patch_count = streaming.payload_audio_patch_count;
    latent.stopped_by_eos = streaming.stopped_by_eos;
    latent.stop_position = streaming.stop_position;
    latent.event_count = static_cast<int64_t>(streaming.events.size());
    latent.final_llm_position = streaming.final_state.llm_state.position;
    latent.final_patch_seq_len = streaming.final_state.patch_state.seq_len;
    const size_t patch_values = static_cast<size_t>(impl_->spec.patch_size) * static_cast<size_t>(impl_->spec.latent_dim);
    latent.audio_patches_denormalized.reserve(static_cast<size_t>(latent.payload_audio_patch_count) * patch_values);
    int64_t drop_remaining = latent.dropped_regenerated_prompt_patch_count;
    for (const StreamingScheduleEventOutput & event : streaming.events) {
        if (event.kind != "audio") {
            continue;
        }
        if (drop_remaining > 0) {
            drop_remaining -= 1;
            continue;
        }
        const std::vector<float> & patch = event.audio.latent_step.audio_patch_denormalized;
        if (patch.size() != patch_values) {
            throw Error("generated latent patch size does not match patch_size * latent_dim");
        }
        latent.audio_patches_denormalized.insert(latent.audio_patches_denormalized.end(), patch.begin(), patch.end());
    }
    latent.emitted_audio_patch_count = latent.payload_audio_patch_count;
    DotsTtsLoadedModel & model = impl_->ensure_loaded_model();
    return latent;
}

Audio DotsTtsRuntime::generate(const GenerationParams & params) {
    if (params.config.fast_stream_patch_vocoder) {
        Audio audio;
        audio.sample_rate = impl_->spec.vocoder.sample_rate;
        generate_stream(params, [&](const AudioChunk & chunk) {
            if (!chunk.samples.empty()) {
                audio.sample_rate = chunk.sample_rate;
                audio.samples.insert(audio.samples.end(), chunk.samples.begin(), chunk.samples.end());
            }
            return true;
        });
        return audio;
    }
    LatentGenerationInfo latent = generate_latent_info(params);
    DotsTtsLoadedModel & model = impl_->ensure_loaded_model();
    return run_audio_vae_decode_generated_latents(
        impl_->spec,
        model,
        latent,
        &impl_->options.trace,
        nullptr,
        params.config.experimental_fused_vocoder_window);
}


void DotsTtsRuntime::generate_stream(const GenerationParams & params, const AudioChunkCallback & callback) {
    if (!callback) {
        throw Error("generate_stream requires a callback");
    }
    if (params.text.empty()) {
        throw Error("dots.tts generation requires non-empty text");
    }
    if (params.config.max_audio_tokens <= 0) {
        throw Error("max_audio_tokens must be positive");
    }
    if (params.config.steps <= 0) {
        throw Error("steps must be positive");
    }
    DotsTtsLoadedModel & model = impl_->ensure_loaded_model();
    PromptLatentsFromAudioOutput prompt_latents;
    const bool use_prompt_prefill = !params.prompt_audio_path.empty() && !params.prompt_text.empty();
    int64_t prompt_patch_count = 0;
    if (use_prompt_prefill) {
        prompt_latents = prepare_prompt_latents_from_audio(params.prompt_audio_path, params.config.seed);
        prompt_patch_count = prompt_latents.latents.patch_count;
        if (prompt_patch_count <= 0) {
            throw Error("prompt prefill produced no prompt audio patches");
        }
    }
    GenerationParams schedule_params = params;
    if (use_prompt_prefill) {
        const int64_t effective_audio_tokens =
            static_cast<int64_t>(params.config.max_audio_tokens) + prompt_patch_count + 1;
        if (effective_audio_tokens > static_cast<int64_t>(std::numeric_limits<int>::max())) {
            throw Error("prompt generation requested too many effective audio tokens");
        }
        schedule_params.config.max_audio_tokens = static_cast<int>(effective_audio_tokens);
    }
    const GenerationSchedule schedule = build_schedule(schedule_params);
    std::vector<int32_t> audio_ids;
    if (!params.tokenizer_path.empty()) {
        DotsTtsTokenizer tokenizer(params.tokenizer_path);
        audio_ids = audio_placeholder_token_ids(tokenizer);
    } else {
        DotsTtsTokenizer tokenizer = DotsTtsTokenizer::from_json(impl_->model_info.tokenizer_json);
        audio_ids = audio_placeholder_token_ids(tokenizer);
    }
    const int64_t available_spans = count_audio_spans(schedule.schedule_ids, audio_ids);
    if (available_spans <= 0) {
        throw Error("generation schedule must contain at least one audio placeholder");
    }
    if (use_prompt_prefill && available_spans <= prompt_patch_count + 1) {
        throw Error("generation schedule must contain prompt spans, regenerated prompt-tail span, and at least one payload span");
    }
    const int64_t decode_available_spans = available_spans - prompt_patch_count;
    const int64_t requested_payload_patch_count = std::min<int64_t>(
        static_cast<int64_t>(params.config.max_audio_tokens),
        decode_available_spans - (use_prompt_prefill ? 1 : 0));
    const int64_t requested_patch_count =
        use_prompt_prefill ? requested_payload_patch_count + 1 : requested_payload_patch_count;
    const std::vector<float> z0_patches = sample_latent_noise_patches(
        impl_->spec,
        requested_patch_count,
        params.config.seed);
    const std::vector<float> time_hiddens = flow_matching_time_hiddens(params.config.steps);
    const std::vector<float> global_condition = impl_->build_prompt_global_condition(params);

    VocoderStreamState stream_state = create_audio_vae_stream_state(
        impl_->spec,
        model,
        impl_->spec.patch_size);
    int64_t payload_patch_index = 0;
    bool callback_open = true;
    RuntimeLatentPatchCallback latent_callback =
        [&](const std::vector<float> & patch, const int64_t, const bool payload_patch) {
        if (!payload_patch || !callback_open) {
            return callback_open;
        }
        Audio audio = run_audio_vae_stream_step(
            impl_->spec,
            model,
            patch,
            stream_state,
            params.config.fast_stream_patch_vocoder,
            &impl_->options.trace);
        AudioChunk chunk;
        chunk.sample_rate = audio.sample_rate;
        chunk.patch_index = payload_patch_index;
        chunk.final = false;
        chunk.samples = std::move(audio.samples);
        payload_patch_index += 1;
        if (!chunk.samples.empty()) {
            callback_open = callback(chunk);
        }
        return callback_open;
    };
    if (use_prompt_prefill) {
        (void) run_prompt_prefilled_streaming_schedule_with_callback(
            schedule.schedule_ids,
            audio_ids,
            prompt_latents.latents.prompt_patches,
            prompt_latents.latents.prompt_latents,
            prompt_patch_count,
            z0_patches,
            time_hiddens,
            params.config.cfg_strength,
            params.config.eos_threshold,
            prompt_patch_count + requested_patch_count,
            true,
            global_condition,
            &latent_callback);
    } else {
        (void) run_streaming_schedule_with_callback(
            schedule.schedule_ids,
            audio_ids,
            z0_patches,
            time_hiddens,
            params.config.cfg_strength,
            params.config.eos_threshold,
            requested_patch_count,
            true,
            global_condition,
            &latent_callback);
    }
    if (!callback_open) {
        return;
    }
    Audio tail = run_audio_vae_stream_flush(
        impl_->spec,
        model,
        stream_state,
        &impl_->options.trace);
    if (!tail.samples.empty()) {
        AudioChunk tail_chunk;
        tail_chunk.sample_rate = tail.sample_rate;
        tail_chunk.patch_index = payload_patch_index;
        tail_chunk.final = true;
        tail_chunk.samples = std::move(tail.samples);
        if (!callback(tail_chunk)) {
            return;
        }
    }
    AudioChunk final_chunk;
    final_chunk.sample_rate = impl_->spec.vocoder.sample_rate;
    final_chunk.patch_index = payload_patch_index;
    final_chunk.final = true;
    if (!callback(final_chunk)) {
        return;
    }
}

ScheduledLatentOutput DotsTtsRuntime::prefill_and_generate_latent(
    const std::vector<int32_t> & prefill_token_ids,
    const std::vector<int32_t> & prefill_positions,
    const std::vector<float> & z0,
    const std::vector<float> & time_hiddens,
    const float guidance_scale,
    const int64_t max_audio_patch_count,
    const bool optimized_decode_inputs,
    const std::vector<float> & global_condition) const {
    if (prefill_token_ids.empty()) {
        throw Error("scheduled latent prefill_token_ids must not be empty");
    }
    if (prefill_positions.size() != prefill_token_ids.size()) {
        throw Error("scheduled latent prefill_positions size must match token count");
    }
    if (max_audio_patch_count <= 0) {
        throw Error("scheduled latent max_audio_patch_count must be positive");
    }
    const int64_t step_count = static_cast<int64_t>(time_hiddens.size()) / impl_->spec.dit.time_freq_embedding_length;
    if (step_count <= 0 ||
        time_hiddens.size() != static_cast<size_t>(step_count) * static_cast<size_t>(impl_->spec.dit.time_freq_embedding_length)) {
        throw Error("scheduled latent time_hiddens size must be steps * time_freq_embedding_length");
    }

    ScheduledLatentOutput out;
    out.prefill = qwen2_prefill(prefill_token_ids, prefill_positions);
    const int64_t token_count = static_cast<int64_t>(prefill_token_ids.size());
    const size_t llm_hidden = static_cast<size_t>(impl_->spec.llm.hidden_size);
    std::vector<float> last_hidden(llm_hidden);
    {
        RuntimeTraceScope trace(&impl_->options.trace, "generation", "qwen2_prefill_materialize");
        std::copy(
            out.prefill.final_hidden.end() - static_cast<ptrdiff_t>(llm_hidden),
            out.prefill.final_hidden.end(),
            last_hidden.begin());
    }

    out.projected_hidden = core_project_hidden(last_hidden, 1);
    out.null_projected_hidden = core_project_hidden(std::vector<float>(llm_hidden, 0.0f), 1);
    FmAssemblyInput assembly;
    assembly.hidden_projected = out.projected_hidden;
    assembly.null_hidden_projected = out.null_projected_hidden;
    assembly.history_frames = 0;
    assembly.max_audio_patch_count = max_audio_patch_count;
    assembly.optimized = optimized_decode_inputs;
    out.decode_inputs = fm_assemble_from_projected(assembly);

    const std::vector<float> additive_mask = attention_mask_to_ggml_additive(
        impl_->spec,
        out.decode_inputs.attention_mask,
        out.decode_inputs.total_len);
    out.solver = run_dit_euler_solver(
        z0,
        out.decode_inputs.input_sequence,
        out.decode_inputs.cfg_sequence,
        time_hiddens,
        out.decode_inputs.positions,
        out.decode_inputs.total_len,
        step_count,
        guidance_scale,
        additive_mask,
        global_condition);
    out.audio_patch_denormalized = denormalize_latent(out.solver.final_z);
    {
        RuntimeTraceScope trace(&impl_->options.trace, "generation", "generation_state_from_prefill");
        out.final_state = generation_state_from_prefill(
            out.prefill.layer_keys,
            out.prefill.layer_values,
            token_count,
            token_count + 1,
            impl_->spec.patch_encoder.out_ds_rate * max_audio_patch_count,
            last_hidden,
            out.prefill.logits);
    }
    GenerationStepResult feedback = generation_consume_audio_patch(out.final_state, out.audio_patch_denormalized);
    if (!feedback.patch_step) {
        throw Error("scheduled latent audio patch did not produce a patch encoder step");
    }
    out.patch_step = *feedback.patch_step;
    out.feedback_step = std::move(feedback.llm_step);
    return out;
}

ScheduledLatentChainOutput DotsTtsRuntime::forced_audio_chain(
    const std::vector<int32_t> & prefill_token_ids,
    const std::vector<int32_t> & prefill_positions,
    const std::vector<float> & z0_patches,
    const std::vector<float> & time_hiddens,
    const float guidance_scale,
    int64_t max_audio_patch_count,
    const bool optimized_decode_inputs,
    const std::vector<float> & global_condition) const {
    if (prefill_token_ids.empty()) {
        throw Error("scheduled chain prefill_token_ids must not be empty");
    }
    if (prefill_positions.size() != prefill_token_ids.size()) {
        throw Error("scheduled chain prefill_positions size must match token count");
    }
    const int64_t patch_values = impl_->spec.patch_size * impl_->spec.latent_dim;
    if (patch_values <= 0 || z0_patches.empty() ||
        z0_patches.size() % static_cast<size_t>(patch_values) != 0) {
        throw Error("scheduled chain z0_patches size must be patch_count * patch_size * latent_dim");
    }
    const int64_t patch_count = static_cast<int64_t>(z0_patches.size() / static_cast<size_t>(patch_values));
    if (max_audio_patch_count <= 0) {
        max_audio_patch_count = patch_count;
    }
    if (max_audio_patch_count < patch_count) {
        throw Error("scheduled chain max_audio_patch_count must cover all z0 patches");
    }
    const int64_t step_count = static_cast<int64_t>(time_hiddens.size()) / impl_->spec.dit.time_freq_embedding_length;
    if (step_count <= 0 ||
        time_hiddens.size() != static_cast<size_t>(step_count) * static_cast<size_t>(impl_->spec.dit.time_freq_embedding_length)) {
        throw Error("scheduled chain time_hiddens size must be steps * time_freq_embedding_length");
    }

    ScheduledLatentChainOutput out;
    out.prefill = qwen2_prefill(prefill_token_ids, prefill_positions);
    const int64_t token_count = static_cast<int64_t>(prefill_token_ids.size());
    const int64_t llm_hidden_i64 = impl_->spec.llm.hidden_size;
    const size_t llm_hidden = static_cast<size_t>(llm_hidden_i64);
    const int64_t dit_hidden = impl_->spec.dit.hidden_size;
    std::vector<float> last_hidden(llm_hidden);
    {
        RuntimeTraceScope trace(&impl_->options.trace, "generation", "qwen2_prefill_materialize");
        std::copy(
            out.prefill.final_hidden.end() - static_cast<ptrdiff_t>(llm_hidden),
            out.prefill.final_hidden.end(),
            last_hidden.begin());
    }

    out.initial_projected_hidden = core_project_hidden(last_hidden, 1);
    out.initial_null_projected_hidden = core_project_hidden(std::vector<float>(llm_hidden, 0.0f), 1);
    std::vector<float> history_projected;
    std::vector<float> cfg_history_projected;
    int64_t history_frames = 0;

    {
        RuntimeTraceScope trace(&impl_->options.trace, "generation", "generation_state_from_prefill");
        out.final_state = generation_state_from_prefill(
            out.prefill.layer_keys,
            out.prefill.layer_values,
            token_count,
            token_count + patch_count,
            impl_->spec.patch_encoder.out_ds_rate * max_audio_patch_count,
            last_hidden,
            out.prefill.logits);
    }

    out.steps.reserve(static_cast<size_t>(patch_count));
    for (int64_t patch_index = 0; patch_index < patch_count; ++patch_index) {
        ScheduledLatentChainStepOutput step;
        FmAssemblyInput assembly;
        assembly.hidden_projected = out.initial_projected_hidden;
        assembly.null_hidden_projected = out.initial_null_projected_hidden;
        assembly.history_projected = history_projected;
        assembly.cfg_history_projected = cfg_history_projected;
        assembly.history_frames = history_frames;
        assembly.max_audio_patch_count = max_audio_patch_count;
        assembly.optimized = optimized_decode_inputs;
        step.decode_inputs = fm_assemble_from_projected(assembly);

        const std::vector<float> additive_mask = attention_mask_to_ggml_additive(
            impl_->spec,
            step.decode_inputs.attention_mask,
            step.decode_inputs.total_len);
        const auto z_begin = z0_patches.begin() + static_cast<ptrdiff_t>(patch_index * patch_values);
        const std::vector<float> z0(z_begin, z_begin + static_cast<ptrdiff_t>(patch_values));
        step.solver = run_dit_euler_solver(
            z0,
            step.decode_inputs.input_sequence,
            step.decode_inputs.cfg_sequence,
            time_hiddens,
            step.decode_inputs.positions,
            step.decode_inputs.total_len,
            step_count,
            guidance_scale,
            additive_mask,
            global_condition);
        step.audio_patch_denormalized = denormalize_latent(step.solver.final_z);
        step.history_projected = core_project_latent(step.solver.final_z, impl_->spec.patch_size);
        history_projected.insert(history_projected.end(), step.history_projected.begin(), step.history_projected.end());
        cfg_history_projected.insert(cfg_history_projected.end(), step.history_projected.begin(), step.history_projected.end());
        history_frames += impl_->spec.patch_size;

        GenerationStepResult feedback = generation_consume_audio_patch(out.final_state, step.audio_patch_denormalized);
        if (!feedback.patch_step) {
            throw Error("scheduled chain audio patch did not produce a patch encoder step");
        }
        step.patch_step = *feedback.patch_step;
        step.feedback_step = std::move(feedback.llm_step);
        step.state_after_step = out.final_state;

        if (patch_index + 1 < patch_count) {
            step.appended_projected_hidden = core_project_hidden(step.feedback_step.final_hidden, 1);
            step.appended_null_projected_hidden = core_project_hidden(std::vector<float>(llm_hidden, 0.0f), 1);
            history_projected.insert(
                history_projected.end(),
                step.appended_projected_hidden.begin(),
                step.appended_projected_hidden.end());
            cfg_history_projected.insert(
                cfg_history_projected.end(),
                step.appended_null_projected_hidden.begin(),
                step.appended_null_projected_hidden.end());
            history_frames += 1;
        }
        if (static_cast<int64_t>(history_projected.size()) != history_frames * dit_hidden ||
            static_cast<int64_t>(cfg_history_projected.size()) != history_frames * dit_hidden) {
            throw Error("scheduled chain projected history size mismatch");
        }
        out.steps.push_back(std::move(step));
    }
    return out;
}

} // namespace dots_tts

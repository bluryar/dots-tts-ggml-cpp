#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PROJECT_DIR="${ROOT_DIR}/dots-tts-ggml-cpp"
BUILD_DIR="${PROJECT_DIR}/build"
MODEL_PATH="${DOTS_TTS_MODEL:-/root/code/ggbond/models/dots-tts-base-f32.gguf}"
TOKENIZER_PATH="${DOTS_TTS_TOKENIZER:-/root/code/ggbond/models/rednote-hilab/dots.tts-base/tokenizer.json}"
SERVER_PORT="${DOTS_TTS_SMOKE_PORT:-18080}"
BACKEND="${DOTS_TTS_BACKEND:-cpu}"
THREADS="${DOTS_TTS_THREADS:-4}"
DEVICE="${DOTS_TTS_DEVICE:-0}"

assert_wav_file() {
    local path="$1"
    if [[ ! -s "${path}" ]]; then
        echo "expected WAV output at ${path}" >&2
        exit 1
    fi
    local riff
    local wave
    riff="$(dd if="${path}" bs=1 count=4 2>/dev/null)"
    wave="$(dd if="${path}" bs=1 skip=8 count=4 2>/dev/null)"
    if [[ "${riff}" != "RIFF" || "${wave}" != "WAVE" ]]; then
        echo "expected ${path} to be a WAV file" >&2
        exit 1
    fi
}

cmake -S "${PROJECT_DIR}" -B "${BUILD_DIR}" -DDOTS_TTS_ALLOW_WORKBENCH_GGML_FALLBACK=ON
cmake --build "${BUILD_DIR}" --parallel 8

if [[ -f "${MODEL_PATH}" ]]; then
    TOKENIZER_ARGS=()
    if [[ -f "${TOKENIZER_PATH}" ]]; then
        TOKENIZER_ARGS=(--tokenizer "${TOKENIZER_PATH}")
    fi
    OUTPUT="$("${BUILD_DIR}/dots-tts-cli" --model "${MODEL_PATH}" --backend "${BACKEND}" --threads "${THREADS}" --device "${DEVICE}" --text "Hello." --out "${BUILD_DIR}/dots-tts-smoke.wav" --debug-token-embedding --debug-qwen2-logits --debug-qwen2-block0-weights --debug-qwen2-scheduler "${TOKENIZER_ARGS[@]}" 2>&1)"
    printf '%s\n' "${OUTPUT}"
    assert_wav_file "${BUILD_DIR}/dots-tts-smoke.wav"
    if [[ -f "${TOKENIZER_PATH}" ]] && ! grep -q "loaded HuggingFace tokenizer" <<<"${OUTPUT}"; then
        echo "expected HuggingFace tokenizer load smoke" >&2
        exit 1
    fi
    if ! grep -q "built dots.tts schedule" <<<"${OUTPUT}"; then
        echo "expected schedule construction smoke" >&2
        exit 1
    fi
    if ! grep -q "ran Qwen2 token embedding debug graph" <<<"${OUTPUT}"; then
        echo "expected Qwen2 token embedding debug graph smoke" >&2
        exit 1
    fi
    if ! grep -q "ran Qwen2 logits debug graph" <<<"${OUTPUT}"; then
        echo "expected Qwen2 logits debug graph smoke" >&2
        exit 1
    fi
    if ! grep -q "validated Qwen2 block0 weight tensors" <<<"${OUTPUT}"; then
        echo "expected Qwen2 block0 weight tensor validation smoke" >&2
        exit 1
    fi
    if ! grep -q "ran generation scheduler-state debug smoke" <<<"${OUTPUT}"; then
        echo "expected generation scheduler-state debug smoke" >&2
        exit 1
    fi

    if [[ -f "${TOKENIZER_PATH}" ]]; then
        INTERLEAVE_OUTPUT="$("${BUILD_DIR}/dots-tts-cli" --model "${MODEL_PATH}" --backend "${BACKEND}" --threads "${THREADS}" --device "${DEVICE}" --tokenizer "${TOKENIZER_PATH}" --text "Hi" --template-name tts_interleave --max-audio-tokens 4 --out "${BUILD_DIR}/dots-tts-interleave.wav" 2>&1)"
        printf '%s\n' "${INTERLEAVE_OUTPUT}"
        assert_wav_file "${BUILD_DIR}/dots-tts-interleave.wav"
        if ! grep -q "interleave: true" <<<"${INTERLEAVE_OUTPUT}"; then
            echo "expected interleave schedule construction" >&2
            exit 1
        fi
    fi
    if [[ "${DOTS_TTS_RUN_PROMPT_GENERATE_SMOKE:-0}" == "1" ]]; then
        PROMPT_WAV="${BUILD_DIR}/dots-tts-short-prompt.wav"
        uv run --no-project --script - "${PROMPT_WAV}" <<'PY'
# /// script
# ///
import math
import struct
import sys
import wave

path = sys.argv[1]
sample_rate = 16000
samples = int(sample_rate * 0.7)
with wave.open(path, "wb") as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(sample_rate)
    frames = []
    for i in range(samples):
        value = 0.15 * math.sin(2.0 * math.pi * 220.0 * i / sample_rate)
        frames.append(struct.pack("<h", int(max(-1.0, min(1.0, value)) * 32767.0)))
    wav.writeframes(b"".join(frames))
PY
        PROMPT_OUTPUT="$("${BUILD_DIR}/dots-tts-cli" --model "${MODEL_PATH}" --backend "${BACKEND}" --threads "${THREADS}" --device "${DEVICE}" --text "继续。" --prompt-text "提示。" --prompt-audio "${PROMPT_WAV}" --max-audio-tokens 2 --steps 1 --seed 123 --trace --out "${BUILD_DIR}/dots-tts-prompt-smoke.wav" 2>&1)"
        printf '%s\n' "${PROMPT_OUTPUT}"
        assert_wav_file "${BUILD_DIR}/dots-tts-prompt-smoke.wav"
        if ! grep -q "trace prompt.speaker_global_condition" <<<"${PROMPT_OUTPUT}"; then
            echo "expected prompt speaker global_condition trace" >&2
            exit 1
        fi
        if ! grep -q "trace prompt.audio_vae_latents" <<<"${PROMPT_OUTPUT}"; then
            echo "expected prompt AudioVAE latent trace" >&2
            exit 1
        fi
    fi
else
    echo "model not found at ${MODEL_PATH}; build smoke passed, model load smoke skipped"
fi

if [[ -f "${MODEL_PATH}" && -f "${TOKENIZER_PATH}" && -x "${BUILD_DIR}/dots-tts-server" && -x "$(command -v curl)" ]]; then
    SERVER_LOG="${BUILD_DIR}/dots-tts-server-smoke.log"
    "${BUILD_DIR}/dots-tts-server" --model "${MODEL_PATH}" --tokenizer "${TOKENIZER_PATH}" --backend "${BACKEND}" --threads "${THREADS}" --device "${DEVICE}" --host 127.0.0.1 --port "${SERVER_PORT}" >"${SERVER_LOG}" 2>&1 &
    SERVER_PID=$!
    cleanup_server() {
        if kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
            kill "${SERVER_PID}" >/dev/null 2>&1 || true
            wait "${SERVER_PID}" >/dev/null 2>&1 || true
        fi
    }
    trap cleanup_server EXIT

    READY=0
    for _ in $(seq 1 50); do
        if curl -fsS "http://127.0.0.1:${SERVER_PORT}/health" >/dev/null 2>&1; then
            READY=1
            break
        fi
        sleep 0.1
    done
    if [[ "${READY}" != "1" ]]; then
        cat "${SERVER_LOG}" >&2 || true
        echo "server did not become ready" >&2
        exit 1
    fi

    curl -fsS "http://127.0.0.1:${SERVER_PORT}/v1/models" | grep -q '"dots_tts"'
    SPEECH_WAV="${BUILD_DIR}/dots-tts-server-smoke.wav"
    curl -fsS -X POST "http://127.0.0.1:${SERVER_PORT}/v1/audio/speech" -H 'Content-Type: application/json' -d '{"input":"Hello.","max_audio_tokens":2}' -o "${SPEECH_WAV}"
    assert_wav_file "${SPEECH_WAV}"
    if [[ "${DOTS_TTS_RUN_PROMPT_GENERATE_SMOKE:-0}" == "1" ]]; then
        PROMPT_WAV="${BUILD_DIR}/dots-tts-short-prompt.wav"
        if [[ ! -f "${PROMPT_WAV}" ]]; then
            uv run --no-project --script - "${PROMPT_WAV}" <<'PY'
# /// script
# ///
import math
import struct
import sys
import wave

path = sys.argv[1]
sample_rate = 16000
samples = int(sample_rate * 0.7)
with wave.open(path, "wb") as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(sample_rate)
    frames = []
    for i in range(samples):
        value = 0.15 * math.sin(2.0 * math.pi * 220.0 * i / sample_rate)
        frames.append(struct.pack("<h", int(max(-1.0, min(1.0, value)) * 32767.0)))
    wav.writeframes(b"".join(frames))
PY
        fi
        PROMPT_SPEECH_WAV="${BUILD_DIR}/dots-tts-server-prompt-smoke.wav"
        curl -fsS -X POST "http://127.0.0.1:${SERVER_PORT}/v1/audio/speech" -H 'Content-Type: application/json' \
            -d "{\"text\":\"继续。\",\"prompt_text\":\"提示。\",\"prompt_audio\":\"${PROMPT_WAV}\",\"response_format\":\"wav\",\"max_audio_tokens\":2,\"steps\":1,\"seed\":123}" \
            -o "${PROMPT_SPEECH_WAV}"
        assert_wav_file "${PROMPT_SPEECH_WAV}"
    fi
    curl -fsS "http://127.0.0.1:${SERVER_PORT}/v1/metrics" | grep -q '"requests"'
    QWEN2_DEBUG_OUTPUT="$(curl -sS -X POST "http://127.0.0.1:${SERVER_PORT}/debug/qwen2/scheduler-smoke" -H 'Content-Type: application/json' -d '{"input":"Hello.","max_audio_tokens":2}')"
    printf '%s\n' "${QWEN2_DEBUG_OUTPUT}"
    if ! grep -q '"generation_scheduler_smoke"' <<<"${QWEN2_DEBUG_OUTPUT}"; then
        echo "expected generation scheduler smoke server response" >&2
        exit 1
    fi
    if ! grep -q '"scheduler_position"' <<<"${QWEN2_DEBUG_OUTPUT}"; then
        echo "expected scheduler position in Qwen2 debug response" >&2
        exit 1
    fi
    cleanup_server
    trap - EXIT
elif [[ ! -x "$(command -v curl)" ]]; then
    echo "curl not found; server smoke skipped"
fi

if [[ -f "${MODEL_PATH}" && -f "${TOKENIZER_PATH}" ]]; then
    uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --with tokenizers python "${PROJECT_DIR}/scripts/dev/check_dots_tts_schedule_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-cli" \
        --model "${MODEL_PATH}" \
        --tokenizer "${TOKENIZER_PATH}"
fi

if [[ -f "${MODEL_PATH}" ]]; then
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_latent_contract_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-latent-contract-fixture" \
        --model "${MODEL_PATH}"
    uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_prompt_latent_sampling_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-prompt-latent-sampling-fixture" \
        --model "${MODEL_PATH}" \
        --backend "${BACKEND}" \
        --threads "${THREADS}" \
        --device "${DEVICE}"
    uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_prompt_encoder_pre_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-prompt-encoder-pre-fixture" \
        --model "${MODEL_PATH}" \
        --backend "${BACKEND}" \
        --threads "${THREADS}" \
        --device "${DEVICE}"
    uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_prompt_encoder_stage_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-prompt-encoder-stage-fixture" \
        --model "${MODEL_PATH}" \
        --stage-index 0 \
        --backend "${BACKEND}" \
        --threads "${THREADS}" \
        --device "${DEVICE}"
    uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_prompt_encoder_post_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-prompt-encoder-post-fixture" \
        --model "${MODEL_PATH}" \
        --backend "${BACKEND}" \
        --threads "${THREADS}" \
        --device "${DEVICE}"
    uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_prompt_encoder_mi_pre_proj_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-prompt-encoder-mi-pre-proj-fixture" \
        --model "${MODEL_PATH}" \
        --backend "${BACKEND}" \
        --threads "${THREADS}" \
        --device "${DEVICE}"
    if [[ -f "/root/code/ggbond/models/test.wav" ]]; then
        uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_prompt_latents_from_audio_parity.py" \
            --binary "${BUILD_DIR}/dots-tts-prompt-latents-from-audio-fixture" \
            --model "${MODEL_PATH}" \
            --audio "/root/code/ggbond/models/test.wav" \
            --backend "${BACKEND}" \
            --threads "${THREADS}" \
            --device "${DEVICE}"
        uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_prompt_prefill_parity.py" \
            --binary "${BUILD_DIR}/dots-tts-prompt-prefill-fixture" \
            --latents-binary "${BUILD_DIR}/dots-tts-prompt-latents-from-audio-fixture" \
            --model "${MODEL_PATH}" \
            --audio "/root/code/ggbond/models/test.wav" \
            --backend "${BACKEND}" \
            --threads "${THREADS}" \
            --device "${DEVICE}" \
            --prompt-patch-count 1
        uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_prompt_streaming_parity.py" \
            --binary "${BUILD_DIR}/dots-tts-prompt-streaming-fixture" \
            --model "${MODEL_PATH}" \
            --audio "/root/code/ggbond/models/test.wav" \
            --backend "${BACKEND}" \
            --threads "${THREADS}" \
            --device "${DEVICE}" \
            --prompt-patch-count 1 \
            --decode-patch-count 2 \
            --steps 1
    fi
    if [[ "${DOTS_TTS_RUN_LONG_PROMPT_ENCODER_PARITY:-0}" == "1" ]]; then
        for stage_index in 0 1 2 3 4 5; do
            uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_prompt_encoder_stage_parity.py" \
                --binary "${BUILD_DIR}/dots-tts-prompt-encoder-stage-fixture" \
                --model "${MODEL_PATH}" \
                --stage-index "${stage_index}" \
                --backend "${BACKEND}" \
                --threads "${THREADS}" \
                --device "${DEVICE}"
        done
    fi
    if [[ -f "/root/code/ggbond/models/rednote-hilab/dots.tts-base/vocoder.safetensors" ]]; then
        uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --with safetensors --with torch --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_vocoder_front_parity.py" \
            --binary "${BUILD_DIR}/dots-tts-vocoder-front-fixture" \
            --model "${MODEL_PATH}" \
            --frames 5
        uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --with safetensors --with torch --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_vocoder_full_parity.py" \
            --binary "${BUILD_DIR}/dots-tts-vocoder-full-fixture" \
            --model "${MODEL_PATH}" \
            --frames 4
        if [[ "${DOTS_TTS_RUN_LONG_VOCODER_PARITY:-0}" == "1" ]]; then
            uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --with safetensors --with torch --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_vocoder_full_parity.py" \
                --binary "${BUILD_DIR}/dots-tts-vocoder-full-fixture" \
                --model "${MODEL_PATH}" \
                --frames 8 \
                --backend "${BACKEND}" \
                --threads "${THREADS}" \
                --device "${DEVICE}"
        fi
    fi
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_fm_assembly_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-fm-assembly-fixture" \
        --model "${MODEL_PATH}"
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_core_projection_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-core-projection-fixture" \
        --model "${MODEL_PATH}"
    uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_campplus_fcm_conv1_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-campplus-fcm-conv1-fixture" \
        --model "${MODEL_PATH}" \
        --backend "${BACKEND}" \
        --threads "${THREADS}" \
        --device "${DEVICE}"
    uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_campplus_fcm_head_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-campplus-fcm-head-fixture" \
        --model "${MODEL_PATH}" \
        --backend "${BACKEND}" \
        --threads "${THREADS}" \
        --device "${DEVICE}"
    uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_campplus_tdnn_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-campplus-tdnn-fixture" \
        --model "${MODEL_PATH}" \
        --backend "${BACKEND}" \
        --threads "${THREADS}" \
        --device "${DEVICE}"
    uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_campplus_camdense_layer_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-campplus-camdense-layer-fixture" \
        --model "${MODEL_PATH}" \
        --backend "${BACKEND}" \
        --threads "${THREADS}" \
        --device "${DEVICE}"
    uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_campplus_camdense_block_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-campplus-camdense-block-fixture" \
        --model "${MODEL_PATH}" \
        --backend "${BACKEND}" \
        --threads "${THREADS}" \
        --device "${DEVICE}"
    uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_campplus_transit_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-campplus-transit-fixture" \
        --model "${MODEL_PATH}" \
        --backend "${BACKEND}" \
        --threads "${THREADS}" \
        --device "${DEVICE}"
    uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_campplus_stats_dense_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-campplus-stats-dense-fixture" \
        --model "${MODEL_PATH}" \
        --backend "${BACKEND}" \
        --threads "${THREADS}" \
        --device "${DEVICE}"
    if [[ "${DOTS_TTS_RUN_LONG_CAMPPLUS_PARITY:-0}" == "1" ]]; then
        uv run --project "${ROOT_DIR}/dots-tts-ggml-py" --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_campplus_xvector_parity.py" \
            --binary "${BUILD_DIR}/dots-tts-campplus-xvector-fixture" \
            --model "${MODEL_PATH}" \
            --frames 240 \
            --atol 5e-4 \
            --rtol 5e-4 \
            --backend "${BACKEND}" \
            --threads "${THREADS}" \
            --device "${DEVICE}"
    fi
fi

EOS_FIXTURE="${DOTS_TTS_EOS_FIXTURE:-/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/eos_predictor_f32/fixture.npz}"
if [[ -f "${MODEL_PATH}" && -f "${EOS_FIXTURE}" ]]; then
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_eos_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-eos-fixture" \
        --model "${MODEL_PATH}" \
        --fixture "${EOS_FIXTURE}"
fi

DIT_FIXTURE="${DOTS_TTS_DIT_FIXTURE:-/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/dit_f32/fixture.npz}"
if [[ -f "${MODEL_PATH}" && -f "${DIT_FIXTURE}" ]]; then
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_dit_basic_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-dit-basic-fixture" \
        --model "${MODEL_PATH}" \
        --fixture "${DIT_FIXTURE}"
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_dit_block_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-dit-block-fixture" \
        --model "${MODEL_PATH}" \
        --fixture "${DIT_FIXTURE}" \
        --block-indexes 0,1,17
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_dit_velocity_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-dit-velocity-fixture" \
        --model "${MODEL_PATH}" \
        --fixture "${DIT_FIXTURE}"
fi

DIT_SOLVER_FIXTURE="${DOTS_TTS_DIT_SOLVER_FIXTURE:-/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/dit_solver_f32/fixture.npz}"
if [[ -f "${MODEL_PATH}" && -f "${DIT_SOLVER_FIXTURE}" ]]; then
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_dit_solver_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-dit-solver-fixture" \
        --model "${MODEL_PATH}" \
        --fixture "${DIT_SOLVER_FIXTURE}"
fi

SCHEDULER_LATENT_FIXTURE="${DOTS_TTS_SCHEDULER_LATENT_FIXTURE:-/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/scheduler_latent_f32/fixture.npz}"
if [[ -f "${MODEL_PATH}" && -f "${SCHEDULER_LATENT_FIXTURE}" ]]; then
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_scheduler_latent_parity.py" \
        --build-dir "${BUILD_DIR}" \
        --model "${MODEL_PATH}" \
        --fixture "${SCHEDULER_LATENT_FIXTURE}"
fi

SCHEDULER_CHAIN_FIXTURE="${DOTS_TTS_SCHEDULER_CHAIN_FIXTURE:-/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/scheduler_chain_f32/fixture.npz}"
if [[ -f "${MODEL_PATH}" && -f "${SCHEDULER_CHAIN_FIXTURE}" ]]; then
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_scheduler_chain_parity.py" \
        --build-dir "${BUILD_DIR}" \
        --model "${MODEL_PATH}" \
        --fixture "${SCHEDULER_CHAIN_FIXTURE}"
fi

STREAMING_FIXTURE="${DOTS_TTS_STREAMING_FIXTURE:-/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/scheduler_interleave_f32/fixture.npz}"
if [[ -f "${MODEL_PATH}" && -f "${STREAMING_FIXTURE}" ]]; then
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_streaming_schedule_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-streaming-schedule-fixture" \
        --model "${MODEL_PATH}" \
        --fixture "${STREAMING_FIXTURE}"
fi

QWEN2_FIXTURE="${DOTS_TTS_QWEN2_FIXTURE:-/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/qwen2_prefill_f32/fixture.npz}"
if [[ -f "${MODEL_PATH}" && -f "${QWEN2_FIXTURE}" ]]; then
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_qwen2_logits_fixture_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-qwen2-logits-fixture" \
        --model "${MODEL_PATH}" \
        --fixture "${QWEN2_FIXTURE}"
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_qwen2_prefill_block0_fixture_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-qwen2-prefill-block0-fixture" \
        --model "${MODEL_PATH}" \
        --fixture "${QWEN2_FIXTURE}" \
        --block-indexes 0,1,27
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_qwen2_prefill_fixture_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-qwen2-prefill-fixture" \
        --model "${MODEL_PATH}" \
        --fixture "${QWEN2_FIXTURE}" \
        --layers 0,1,27
fi

QWEN2_CHAIN_FIXTURE="${DOTS_TTS_QWEN2_CHAIN_FIXTURE:-/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/scheduler_chain_f32/fixture.npz}"
if [[ -f "${MODEL_PATH}" && -f "${QWEN2_CHAIN_FIXTURE}" ]]; then
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_qwen2_fixed_cache_block_fixture_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-qwen2-fixed-cache-block-fixture" \
        --model "${MODEL_PATH}" \
        --fixture "${QWEN2_CHAIN_FIXTURE}" \
        --step-indexes 0,1 \
        --block-index 0 \
        --max-n-past 13
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_qwen2_fixed_cache_fixture_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-qwen2-fixed-cache-fixture" \
        --model "${MODEL_PATH}" \
        --fixture "${QWEN2_CHAIN_FIXTURE}" \
        --events step:0,step:1 \
        --layers 0,1,27 \
        --max-n-past 13
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_patch_qwen2_feedback_fixture_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-patch-qwen2-feedback-fixture" \
        --model "${MODEL_PATH}" \
        --fixture "${QWEN2_CHAIN_FIXTURE}" \
        --events 0,1 \
        --patch-layers 0,1,23 \
        --llm-layers 0,1,27 \
        --patch-max-n-past 4 \
        --llm-max-n-past 13
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_patch_qwen2_feedback_fixture_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-patch-qwen2-feedback-fixture" \
        --model "${MODEL_PATH}" \
        --fixture "${QWEN2_CHAIN_FIXTURE}" \
        --events 0,1 \
        --patch-layers 0,1,23 \
        --llm-layers 0,1,27 \
        --patch-max-n-past 4 \
        --llm-max-n-past 13 \
        --chain-state
fi

QWEN2_INTERLEAVE_FIXTURE="${DOTS_TTS_QWEN2_INTERLEAVE_FIXTURE:-/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/scheduler_interleave_f32/fixture.npz}"
if [[ -f "${MODEL_PATH}" && -f "${QWEN2_INTERLEAVE_FIXTURE}" ]]; then
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_qwen2_fixed_cache_fixture_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-qwen2-fixed-cache-fixture" \
        --model "${MODEL_PATH}" \
        --fixture "${QWEN2_INTERLEAVE_FIXTURE}" \
        --events audio:0,text:0,audio:1 \
        --layers 0,1,27 \
        --max-n-past 10 \
        --chain-state
fi

PATCH_FIXTURE="${DOTS_TTS_PATCH_FIXTURE:-/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/bridge_patch_qwen2_f32/fixture.npz}"
if [[ -f "${MODEL_PATH}" && -f "${PATCH_FIXTURE}" ]]; then
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_patch_downsample_fixture_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-patch-downsample-fixture" \
        --model "${MODEL_PATH}" \
        --fixture "${PATCH_FIXTURE}"
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_patch_fixed_cache_block_fixture_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-patch-fixed-cache-block-fixture" \
        --model "${MODEL_PATH}" \
        --fixture "${PATCH_FIXTURE}" \
        --block-indexes 0,1,23 \
        --max-n-past 4
    uv run --no-project --script "${PROJECT_DIR}/scripts/dev/check_dots_tts_patch_fixed_cache_fixture_parity.py" \
        --binary "${BUILD_DIR}/dots-tts-patch-fixed-cache-fixture" \
        --model "${MODEL_PATH}" \
        --fixture "${PATCH_FIXTURE}" \
        --layers 0,1,23 \
        --max-n-past 4
fi

set +e
MISSING_OUTPUT="$("${BUILD_DIR}/dots-tts-cli" --model "${BUILD_DIR}/missing.gguf" --text "Hello." --out "${BUILD_DIR}/missing.wav" 2>&1)"
MISSING_STATUS=$?
set -e
printf '%s\n' "${MISSING_OUTPUT}"
if [[ ${MISSING_STATUS} -eq 0 ]]; then
    echo "expected missing model to fail" >&2
    exit 1
fi
if ! grep -q "model file does not exist" <<<"${MISSING_OUTPUT}"; then
    echo "expected missing model error" >&2
    exit 1
fi

echo "dots.tts.cpp v0 smoke passed"

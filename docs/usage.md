# dots.tts.cpp CLI and Server Usage

This document describes the current user-facing CLI and server interfaces for
`dots-tts-ggml-cpp`.

## Current Status

- Standalone C++/GGML inference runtime. Python, Torch, torchaudio, and NumPy
  are not required at inference time.
- Example commands use `/path/to/dots-tts-base-f32.gguf` as a placeholder for
  the exported GGUF model path.
- Supported runtime backends depend on the build. CPU is always available;
  CUDA is available in `build-cuda` when configured with GGML CUDA.
- Supported output formats:
  - `wav`: complete WAV/RIFF PCM16 mono response or file.
  - `mp3`: MP3 via vendored Shine. Streaming paths use one persistent encoder
    per request/session.
  - `pcm`: raw signed PCM16 little-endian mono at the model sample rate.
- Streaming support:
  - `/v1/audio/speech` supports OpenAI-style HTTP chunked streaming for `mp3`
    and `pcm`.
  - `/v1/audio/stream-session` exposes HTTP chunked 1T1A token/session
    streaming.
  - `/v1/audio/stream-session/ws` exposes interactive WebSocket 1T1A token
    streaming.

## Build

```bash
cmake -S projects/dots-tts-ggml-cpp -B projects/dots-tts-ggml-cpp/build
cmake --build projects/dots-tts-ggml-cpp/build --parallel 8
```

CUDA build, if already configured:

```bash
cmake --build projects/dots-tts-ggml-cpp/build-cuda --parallel 8
```

Do not delete `build` or `build-cuda` unless there is a real cache problem;
the CUDA build cache is expensive to recreate.

## CLI

Executable:

```bash
projects/dots-tts-ggml-cpp/build/dots-tts-cli
```

Required arguments:

- `--model PATH`: GGUF model path.
- `--text TEXT`: input text.
- `--out PATH`: output file path.

Runtime options:

- `--backend NAME`: backend name, default `cpu`.
- `--threads N`: CPU thread count, default `4`.
- `--device N`: backend device index, default `0`.
- `--trace`: print runtime stage timings to stderr.

Generation options:

- `--prompt-audio PATH`: reference/prompt audio path. Decoded with vendored
  miniaudio.
- `--prompt-text TEXT`: prompt text. When paired with `--prompt-audio`, enables
  prompt-prefill conditioning.
- `--max-audio-tokens N`: maximum generated audio patches.
- `--steps N`: flow matching step count.
- `--cfg-strength VALUE`: classifier-free guidance strength.
- `--eos-threshold VALUE`: EOS stop threshold.
- `--speaker-scale VALUE`: prompt speaker scale.
- `--template-name NAME`: `tts`, `instruction_tts`, `text_to_audio`, or
  `tts_interleave`.
- `--response-format FMT`: `wav`, `mp3`, or `pcm`.
- `--seed N`: deterministic seed.
- `--tokenizer PATH`: optional HuggingFace tokenizer JSON path.

Debug/smoke options:

- `--dry-run-schedule`: stop after schedule construction.
- `--debug-token-embedding`: run Qwen2 token embedding debug graph.
- `--debug-qwen2-logits`: run Qwen2 final RMSNorm + logits debug graph.
- `--debug-qwen2-block0-weights`: validate Qwen2 block0 tensor shapes.
- `--debug-qwen2-scheduler`: run Qwen2 scheduler-state smoke.

Examples:

```bash
projects/dots-tts-ggml-cpp/build/dots-tts-cli \
  --model /path/to/dots-tts-base-f32.gguf \
  --text "你好。" \
  --out /tmp/dots.wav \
  --backend cpu \
  --threads 4 \
  --response-format wav
```

```bash
projects/dots-tts-ggml-cpp/build/dots-tts-cli \
  --model /path/to/dots-tts-base-f32.gguf \
  --text "你好。" \
  --out /tmp/dots.mp3 \
  --response-format mp3 \
  --max-audio-tokens 16 \
  --steps 4 \
  --seed 123
```

```bash
projects/dots-tts-ggml-cpp/build/dots-tts-cli \
  --model /path/to/dots-tts-base-f32.gguf \
  --text "你好。" \
  --out /tmp/dots.pcm \
  --response-format pcm
```

Prompt-conditioned example:

```bash
projects/dots-tts-ggml-cpp/build/dots-tts-cli \
  --model /path/to/dots-tts-base-f32.gguf \
  --text "继续说这句话。" \
  --prompt-audio /path/to/reference.wav \
  --prompt-text "参考音频对应文本。" \
  --out /tmp/prompted.wav \
  --response-format wav
```

## Server

Executable:

```bash
projects/dots-tts-ggml-cpp/build/dots-tts-server
```

Required arguments:

- `--model PATH`: GGUF model path.

Options:

- `--tokenizer PATH`: HuggingFace tokenizer JSON path. Optional when tokenizer
  JSON is embedded in GGUF metadata.
- `--host HOST`: listen host, default `0.0.0.0`.
- `--port PORT`: listen port, default `8000`.
- `--backend NAME`: backend name, default `cpu`.
- `--threads N`: CPU thread count, default `4`.
- `--device N`: backend device index, default `0`.
- `--trace`: print runtime stage timings to stderr.

Start server:

```bash
projects/dots-tts-ggml-cpp/build/dots-tts-server \
  --model /path/to/dots-tts-base-f32.gguf \
  --host 127.0.0.1 \
  --port 8000 \
  --backend cpu \
  --threads 4
```

## Server Endpoints

### `GET /health`

Returns health and loaded model metadata.

```bash
curl http://127.0.0.1:8000/health
```

### `GET /v1/models`

Returns an OpenAI-style model list with the loaded dots.tts model.

```bash
curl http://127.0.0.1:8000/v1/models
```

### `GET /v1/metrics`

Returns basic counters:

- `requests`
- `errors`
- `schedules`

```bash
curl http://127.0.0.1:8000/v1/metrics
```

### `POST /v1/audio/speech`

OpenAI-style speech endpoint.

Required JSON:

- `input` or `text`: text to synthesize.

Common JSON fields:

- `model`: accepted for OpenAI compatibility. The current server has one loaded
  model.
- `voice`: `default` or a prompt-audio path. If `prompt_audio` is empty and
  `voice` is not `default`, the server treats `voice` as a prompt audio path.
- `response_format`: `wav`, `mp3`, or `pcm`. Default is `wav`.
- `stream`: `true` enables HTTP chunked streaming for `mp3` and `pcm`.
- `prompt_audio` or `prompt_audio_path`: reference audio path.
- `prompt_text`: prompt/reference text.
- `tokenizer` or `tokenizer_path`: tokenizer JSON path.
- `template_name`: `tts`, `instruction_tts`, `text_to_audio`, or
  `tts_interleave`.
- `max_audio_tokens`
- `steps`
- `cfg_strength`
- `eos_threshold`
- `speaker_scale`
- `seed`

Complete WAV response:

```bash
curl http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "dots_tts",
    "input": "你好。",
    "voice": "default",
    "response_format": "wav",
    "max_audio_tokens": 16,
    "steps": 4,
    "seed": 123
  }' \
  --output /tmp/dots.wav
```

HTTP chunked MP3 stream:

```bash
curl http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "dots_tts",
    "input": "你好。",
    "response_format": "mp3",
    "stream": true,
    "max_audio_tokens": 16,
    "steps": 4,
    "seed": 123
  }' \
  --output /tmp/dots-stream.mp3
```

HTTP chunked PCM stream:

```bash
curl http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "input": "你好。",
    "response_format": "pcm",
    "stream": true,
    "max_audio_tokens": 16,
    "steps": 4,
    "seed": 123
  }' \
  --output /tmp/dots-stream.pcm
```

For `stream=true` and `response_format=wav`, the server currently returns a
complete WAV response instead of chunked RIFF data.

### `POST /v1/audio/stream-session`

HTTP chunked 1T1A token/session streaming endpoint.

Input JSON accepts either:

- `input` or `text`: server tokenizes text and pushes tokens one by one.
- `token_ids`: explicit integer token IDs.

Supported output formats:

- `mp3`
- `pcm`

Fields:

- `response_format`: `mp3` or `pcm`. Default is `mp3`.
- `tokenizer` or `tokenizer_path`
- `prompt_audio` or `prompt_audio_path`
- `voice`: `default` or prompt-audio path.
- `max_audio_tokens`
- `steps`
- `cfg_strength`
- `eos_threshold`
- `speaker_scale`
- `initial_silence_audio_tokens`
- `seed`

Example:

```bash
curl http://127.0.0.1:8000/v1/audio/stream-session \
  -H 'Content-Type: application/json' \
  -d '{
    "input": "你好。",
    "response_format": "mp3",
    "max_audio_tokens": 8,
    "steps": 4,
    "seed": 123
  }' \
  --output /tmp/dots-session.mp3
```

Explicit token IDs:

```bash
curl http://127.0.0.1:8000/v1/audio/stream-session \
  -H 'Content-Type: application/json' \
  -d '{
    "token_ids": [123, 456],
    "response_format": "pcm",
    "max_audio_tokens": 8,
    "steps": 4
  }' \
  --output /tmp/dots-session.pcm
```

### `WebSocket /v1/audio/stream-session/ws`

Interactive 1T1A token/session streaming endpoint.

The client sends JSON text frames. The server sends:

- JSON text status frames.
- Binary audio frames containing MP3 or PCM bytes.

Client frames:

- Start/options frame. May also include `input`, `text`, `token_id`, or
  `token_ids`.
- Additional token frames with `input`, `text`, `token_id`, or `token_ids`.
- Finish frame: `{"finish": true}`.

Start/options fields:

- `response_format`: `mp3` or `pcm`. Default is `mp3`.
- `tokenizer` or `tokenizer_path`
- `prompt_audio` or `prompt_audio_path`
- `voice`
- `max_audio_tokens`
- `steps`
- `cfg_strength`
- `eos_threshold`
- `speaker_scale`
- `initial_silence_audio_tokens`
- `seed`

Server status frames:

- `{"type":"ready", ...}`
- `{"type":"started", "response_format":"...", "sample_rate":48000}`
- `{"type":"tokens_consumed", "tokens":N, "audio_chunks":M}`
- `{"type":"finished", "audio_chunks":M}`
- Error frames use the same top-level `error` object as HTTP JSON errors.

Example using the dev client:

```bash
projects/dots-tts-ggml-cpp/build/dots-tts-streaming-session-ws-client \
  --url ws://127.0.0.1:8000/v1/audio/stream-session/ws \
  --text "你好。" \
  --response-format mp3 \
  --out /tmp/dots-ws.mp3 \
  --max-audio-tokens 8 \
  --steps 4 \
  --seed 123
```

PCM WebSocket example:

```bash
projects/dots-tts-ggml-cpp/build/dots-tts-streaming-session-ws-client \
  --url ws://127.0.0.1:8000/v1/audio/stream-session/ws \
  --text "你好。" \
  --response-format pcm \
  --out /tmp/dots-ws.pcm \
  --max-audio-tokens 8 \
  --steps 4
```

## Audio Format Details

### WAV

- MIME: `audio/wav`
- RIFF/WAVE PCM16 mono.
- Complete response/file only.

### MP3

- MIME: `audio/mpeg`
- Encoded with vendored Shine.
- Server streaming uses a persistent encoder per request/session and flushes
  once at the end.

### PCM

- MIME:
  `audio/pcm;rate=48000;channels=1;encoding=signed-integer;bits=16`
- Raw signed PCM16 little-endian mono.
- No header and no container.
- Best suited for lowest-latency clients that already know the sample rate.

## Error Format

Most server errors return JSON:

```json
{
  "error": {
    "message": "human readable message",
    "type": "invalid_request_error"
  }
}
```

Unsupported format errors use type `unsupported_response_format`.

## Debug Endpoint

### `POST /debug/qwen2/scheduler-smoke`

Runs a small Qwen2 scheduler-state debug smoke. This is intended for
development and parity checks, not normal inference.

Required JSON:

- `input` or `text`

Optional JSON:

- `tokenizer` or `tokenizer_path`
- `template_name`
- `max_audio_tokens`

Example:

```bash
curl http://127.0.0.1:8000/debug/qwen2/scheduler-smoke \
  -H 'Content-Type: application/json' \
  -d '{"input":"你好。","max_audio_tokens":4}'
```

## Operational Notes

- CPU smoke/regression should use `--threads 4`.
- CUDA testing should reuse `projects/dots-tts-ggml-cpp/build-cuda`.
- Prompt/reference audio decode uses vendored miniaudio.
- The official-style 1T1A session path mirrors upstream
  `DoubleStreamingSession`: it supports prompt-audio speaker conditioning, but
  not `prompt_text`.
- For strict numerical investigations on CUDA, remember that GGML/cuBLAS TF32
  behavior may affect small parity differences.

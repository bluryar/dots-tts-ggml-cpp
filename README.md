# dots-tts-ggml-cpp

Standalone C++/GGML runtime target for `rednote-hilab/dots.tts`.

This project starts from the validated contracts in
`projects/dots-tts-ggml-py`: GGUF metadata, tensor names, component labels,
shape rules, graph owner boundaries, and parity fixtures.

## Build

Release-style builds use the vendored dependencies under `vendor/`:

- `ggml`
- `tokenizers.cpp`
- `miniaudio`
- `nlohmann/json`
- `cpp-httplib`
- `shine`

```bash
cmake -S projects/dots-tts-ggml-cpp -B projects/dots-tts-ggml-cpp/build
cmake --build projects/dots-tts-ggml-cpp/build
```

For local ggbond workbench development, the root `vendor/ggml` can be used
explicitly:

```bash
cmake -S projects/dots-tts-ggml-cpp -B projects/dots-tts-ggml-cpp/build \
  -DDOTS_TTS_ALLOW_WORKBENCH_GGML_FALLBACK=ON
cmake --build projects/dots-tts-ggml-cpp/build
```

## Smoke

```bash
projects/dots-tts-ggml-cpp/scripts/dev/check_dots_tts_cpp_v0_smoke.sh
```

The smoke checks metadata loading, tokenizer/schedule construction, CLI/server
startup, and focused graph/runtime parity slices.

## Usage Docs

See [docs/usage.md](docs/usage.md) for the current CLI, HTTP, WebSocket,
streaming, response format, and error contracts.

## Example

```bash
projects/dots-tts-ggml-cpp/build/dots-tts-cli \
  --model /path/to/dots-tts-base-f32.gguf \
  --tokenizer /path/to/dots.tts-base/tokenizer.json \
  --text "Hello." \
  --out /tmp/dots-tts.wav \
  --response-format wav
```

```bash
projects/dots-tts-ggml-cpp/build/dots-tts-cli \
  --model /path/to/dots-tts-base-f32.gguf \
  --text "Hello." \
  --out /tmp/dots-tts.mp3 \
  --response-format mp3
```

```bash
projects/dots-tts-ggml-cpp/build/dots-tts-server \
  --model /path/to/dots-tts-base-f32.gguf \
  --tokenizer /path/to/dots.tts-base/tokenizer.json \
  --host 127.0.0.1 \
  --port 8000
```

OpenAI-compatible speech request:

```bash
curl http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "dots_tts",
    "input": "Hello.",
    "voice": "default",
    "response_format": "mp3",
    "stream": true,
    "max_audio_tokens": 16,
    "steps": 4
  }' \
  --output /tmp/dots-tts-stream.mp3
```

1T1A token/session streaming request:

```bash
curl http://127.0.0.1:8000/v1/audio/stream-session \
  -H 'Content-Type: application/json' \
  -d '{
    "input": "Hello.",
    "response_format": "mp3",
    "max_audio_tokens": 8,
    "steps": 4
  }' \
  --output /tmp/dots-tts-session-stream.mp3
```

Interactive WebSocket 1T1A endpoint:

- URL: `ws://127.0.0.1:8000/v1/audio/stream-session/ws`
- Text JSON frames:
  - start/options plus optional `input`, `text`, `token_id`, or `token_ids`
  - additional `token_id`, `token_ids`, `input`, or `text`
  - `{"finish": true}`
- Binary frames: MP3 audio chunks.
- Text JSON frames from the server report `ready`, `started`,
  `tokens_consumed`, and `finished`.

## Current Boundary

- Standalone C++/GGML runtime with no Python/Torch dependency at inference time.
- Executes Qwen2, PatchEncoder, DiT, AudioVAE/BigVGAN, CAMPPlus speaker
  conditioning, prompt AudioVAE latents, prompt prefill, and vocoder WAV/MP3
  output.
- `/v1/audio/speech` accepts OpenAI-style `model`, `input`, `voice`,
  `response_format`, and `stream` fields plus dots-specific prompt/generation
  controls.
- `response_format=wav` returns a complete WAV response. `response_format=mp3`
  uses vendored Shine; with `stream=true`, the server sends HTTP chunked MP3
  bytes. `response_format=pcm` returns raw PCM16 little-endian mono bytes and
  is available on all streaming endpoints for lowest-latency clients.
- Prompt/reference audio decoding uses vendored miniaudio.
- Current streaming uses a BigVGAN rolling-window vocoder state mirroring the
  official Torch `stream_step/stream_flush` path: persistent decoder-input LSTM
  state, decoder window, lookahead-aware stable slicing, and final flush. The
  schedule-driven latent loop now calls the vocoder stream as each payload
  latent patch is solved, so `generate_stream()` does not wait for the full
  latent list before producing audio chunks.
- A first official-style 1T1A C++ session API is available through
  `DotsTtsRuntime::start_streaming_session()`,
  `DotsTtsStreamingSession::push_text_token()`, and `finish_text()`. It mirrors
  the upstream `DoubleStreamingSession` shape and currently supports optional
  prompt-audio speaker conditioning, not `prompt_text`.
- The server exposes `/v1/audio/stream-session` as a simple HTTP chunked 1T1A
  endpoint. It accepts either `input`/`text` or `token_ids`, pushes tokens
  through `DotsTtsStreamingSession`, and streams MP3 chunks.
- The server also exposes `/v1/audio/stream-session/ws` for interactive
  WebSocket token push. JSON text frames carry tokens/control messages, and
  binary frames carry MP3 or PCM audio chunks.
- Streaming MP3 responses use a persistent Shine encoder per request/session,
  so audio chunks are encoded as one continuous MP3 stream and only flushed at
  the end.

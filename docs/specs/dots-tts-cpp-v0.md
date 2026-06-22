# dots.tts C++ v0 Contract

## Runtime Asset Contract

The C++ runtime reads the single GGUF bundle produced by
`dots-tts-ggml-py`.

Example model path:

```text
/path/to/dots-tts-base-f32.gguf
```

Required runtime metadata belongs in the GGUF, not sidecar Python constants.
Graph builders must read Qwen2, DiT, PatchEncoder, AudioVAE/BigVGAN, CAMPPlus,
tokenizer, latent-stat, and mixed-precision fields from GGUF metadata.

## Component Labels

Preserve the Python staging labels and tensor naming policy:

- `core`
- `llm`
- `dit`
- `patch_encoder`
- `vocoder`
- `speaker`

## Public API

The v0 public API exposes:

- `RuntimeOptions { backend, device, threads, trace }`
- `GenerationConfig { max_audio_tokens, cfg_strength, steps, seed,
  eos_threshold, speaker_scale }`
- `GenerationParams { text, prompt_audio_path, prompt_text, config }`
- `Audio { sample_rate, samples }`
- `ModelInfo { architecture, tensor_count, kv_count, sample_rate, patch_size,
  latent_dim, qwen2_layer_count, dit_layer_count, patch_encoder_layer_count }`
- `DotsTtsRuntime(model_path, options)`, `info()`, and `generate(params)`
- `DotsTtsTokenizer(tokenizer_json_path)`, `encode()`, `decode()`, and
  `vocab_size()` as the HuggingFace tokenizer FFI boundary.
- `GenerationSchedule { schedule_ids, interleave }` and
  `build_generation_schedule(...)` mirroring the Python scheduler contract.

## CLI

Required:

```text
dots-tts-cli --model PATH --text TEXT --out OUT.wav
```

Optional:

```text
--backend cpu|cuda|metal
--threads N
--device N
--prompt-audio PATH
--prompt-text TEXT
--max-audio-tokens N
--seed N
--tokenizer PATH
```

The v0 CLI loads model metadata and returns a clear unsupported-generation
error until graph milestones land.

## Server

`dots-tts-server` exposes:

- `GET /health`
- `GET /v1/models`
- `GET /v1/metrics`
- `POST /v1/audio/speech`

The speech endpoint accepts `input` or `text`, plus optional `prompt_audio`,
`prompt_text`, `response_format`, `max_audio_tokens`, `steps`, `cfg_strength`,
`eos_threshold`, `speaker_scale`, `seed`, and `template_name`. It validates the
schedule and returns a structured `not_implemented_error` until graph execution
is ported.

## Shape Policy

All graph-facing shapes are documented in GGML order `(ne0, ne1, ne2, ne3)`.

Representative contracts inherited from Python staging:

- Qwen2 hidden states: `(hidden, seq_len)`.
- Qwen2 cached K/V: `(head_dim, head_count_kv, n_past)`.
- PatchEncoder latent patch input: `(latent_dim, patch_size)`.
- PatchEncoder fixed-cache K/V: `(head_dim, head_count, max_n_past)`.
- DiT sequence tensors: `(hidden, seq_len)`.
- DiT masks: `(key_seq, query_seq, head_count, batch)`.
- AudioVAE generated-latent decoder input: `(latent_dim, frames)`.
- Speaker fbank host output: source-order `(frames, 80)` before CAMPPlus.

## Verification

Initial v0 checks:

- Configure and build with CMake.
- Verify vendored GGML is used by default.
- Verify missing vendored GGML fails unless fallback is explicitly enabled.
- Verify CLI loads an existing GGUF and reports metadata.
- Verify CLI can load the dots.tts HuggingFace `tokenizer.json` through the
  tokenizers.cpp wrapper.
- Verify CLI schedule construction and Python parity for all runtime template
  names.
- Verify server health, model listing, metrics, and structured speech error
  responses.
- Verify Qwen2 tied LM-head parity against the existing Python/Torch
  `qwen2_prefill_f32` fixture by converting source-order `(seq_len, vocab)`
  logits to and from GGML order `(vocab, seq_len)`.
- Verify Qwen2 block0 tensor names and GGML-order shapes match the Python
  `weights/loader.py` contract before the fixed-cache block graph is ported.
- Verify Qwen2 prefill block output and current K/V tensors against the
  existing Python/Torch `qwen2_prefill_f32` fixture for multiple block indexes,
  including the last Qwen2 layer in the default smoke.
- Verify full layerwise Qwen2 prefix prefill against `qwen2_prefill_f32`,
  including token embeddings, final hidden, logits, and selected layer K/V
  tensors.
- Verify the first Qwen2 fixed-cache block0 slice against `scheduler_chain_f32`
  current K/V tensors for multiple scheduler feedback steps, including C++
  construction of the padded cache and additive attention mask. The block0-only
  diagnostic uses scheduler patch embeddings as input; validation of later
  blocks belongs to the full layerwise fixed-cache owner.
- Verify the full layerwise Qwen2 fixed-cache debug path against
  `scheduler_chain_f32` and `scheduler_interleave_f32`, including final hidden,
  tied LM-head logits, selected per-layer current K/V where fixtures expose it,
  and appended-cache tensors for multiple feedback/text events. The graph
  semantics must stay aligned with Python `Qwen2FixedCacheDecodeGraphOwner`.
  Interleave verification should also run in cache-state-chain mode, where C++
  audio0 cache output feeds text0 and text0 cache output feeds audio1.
  Persistent allocation is a later runtime optimization, not a separate graph
  contract.
- Verify PatchEncoder downsample parity against `bridge_patch_qwen2_f32`,
  including GGML-order `step_inputs (hidden, out_ds_rate)` and
  `new_conv_tail (latent_dim, in_ds_rate - 1)`, converted back to the fixture
  source-order arrays for comparison.
- Verify PatchEncoder fixed-cache block parity against `bridge_patch_qwen2_f32`
  for selected blocks. Inputs use `hidden_states (hidden, out_ds_rate)`,
  padded K/V `(head_dim, head_count, max_n_past)`, and additive masks
  `(max_n_past + out_ds_rate, out_ds_rate, head_count, 1)` in GGML order;
  outputs compare block hidden states and current K/V in fixture source order.
- Verify full PatchEncoder fixed-cache decode parity against
  `bridge_patch_qwen2_f32`: downsample, all fixed-cache blocks, `patch.out`
  projection, Qwen2 feedback embedding `(output_dim, 1)`, new conv tail, and
  selected current K/V layers.
- Verify the combined PatchEncoder->Qwen2 feedback path against scheduler-chain
  fixtures: generated latent patch to PatchEncoder embedding, Qwen2 fixed-cache
  decode from that embedding, feedback hidden/logits, and selected appended
  PatchEncoder/Qwen2 cache tensors.
- Verify the combined PatchEncoder->Qwen2 feedback path in cache-state-chain
  mode as well: C++ must own PatchEncoder conv-tail/K/V mutation across
  consecutive audio patches, then feed each resulting embedding through the
  Qwen2 scheduler-state facade without checker-side cache assembly.
- Verify CLI/server scheduler debug smokes route through the shared generation
  scheduler debug facade so later text/audio generation paths do not duplicate
  Qwen2/PatchEncoder state transitions outside the runtime API.
- Verify DiT graph-independent host contracts against the Python scheduler
  formulas before porting the DiT graph: latent stats metadata shape,
  denormalization `(latent * sqrt(var) + mean)` on source-order host tensors,
  and FM timestep sinusoidal rows `(num_steps, time_freq_embedding_length)`.
- Verify FM sequence assembly against Python `FmSequenceAssembler`: source-order
  `input_sequence`/`cfg_sequence`, source-order boolean attention mask
  `(query, key)`, position IDs, and exact/optimized history bucket dimensions.
- Verify core DiT projections against Python/Torch fixtures: hidden projection,
  null-hidden projection, latent history projection, and coordinate projection
  must preserve Python `graphs/core.py` tensor names and GGML order
  `(input_dim, seq_len)` -> `(dit_hidden, seq_len)`.
- Verify the first executable DiT graph slices against `dit_f32`: time
  embedding MLP must preserve `graphs/dit.py` order
  `dit.time.mlp.0 -> silu -> dit.time.mlp.2`, and input layer must preserve
  `dit.inp` linear projection with GGML order `(dit_input_dim, seq_len)` ->
  `(dit_hidden, seq_len)`. Final layer must preserve `dit.out.ada`, `norm`,
  AdaLN modulation, and `dit.out` projection with GGML order
  `(dit_hidden, seq_len)` -> `(latent_dim, seq_len)`.
- Verify DiT block slices against `dit_f32`: `dit_block_2d()` must preserve
  AdaLN six-way slicing, attention q/k/v/o, q/k RMSNorm, NEOX RoPE, attention
  gate residual, tanh-GELU FFN, and FFN gate residual. Smoke should cover at
  least the first, second, and last DiT blocks. Block-level parity may use a
  wider tolerance than linear-only slices because Python GGML-vs-Torch DiT block
  checks already show `~1e-3` F32 accumulation differences.
- Verify the composed DiT velocity path against `dit_f32` before CFG/Euler:
  `input_sequence + input_time_hidden` should flow through time MLP, input
  layer, all DiT blocks, and final layer to match `torch_final_out`.
- Verify generation returns a deliberate not-implemented error.

Future parity checks must compare C++ graph slices against the fixtures and
tolerances documented in `projects/dots-tts-ggml-py/docs/specs`.

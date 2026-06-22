# dots-tts-ggml-cpp Status

## Runtime/Debug Boundary Refactor

- In progress: separate the production runtime surface from developer-only
  parity/debug tooling without changing graph semantics or numerical behavior.
- Production entrypoints should include only `dots_tts.h` and link
  `dots_tts_ggml_cpp`.
- Fixture and parity tools should include `dots_tts_debug.h` and link
  `dots_tts_ggml_cpp_debug`.
- `dots-tts-debug-cli` is the dev-only home for scheduler/logits/token-embedding
  smoke actions that were removed from the production CLI/server entrypoints.
- Qwen2 fixture-only facades for logits, LM head, block0 weight validation, and
  prefill-block slice checks have moved out of `DotsTtsRuntime`'s production
  class surface into `dots_tts::debug::*` wrappers implemented under
  `src/debug/`. The old member implementations were removed from
  `src/runtime/dots_tts.cpp`.
- CAMPPlus fixture-only facades for FCM, TDNN, CAMDense, transit, stats dense,
  and xvector slice checks have also moved into `dots_tts::debug::*` wrappers
  implemented under `src/debug/`; their old `DotsTtsRuntime::debug_campplus_*`
  members and runtime-file implementations were removed.
- PatchEncoder fixture-only downsample and fixed-cache-block facades moved into
  `dots_tts::debug::*` wrappers under `src/debug/`. The old
  `DotsTtsRuntime::debug_patch_encoder_downsample` and
  `debug_patch_encoder_fixed_cache_block` members and runtime implementations
  were removed. Runtime-owned fixed-cache/decode-state helpers remain in the
  production layer because generation still uses them.
- DiT fixture-only time/input/final/block/velocity slice facades moved into
  `dots_tts::debug::*` wrappers under `src/debug/`; their old
  `DotsTtsRuntime::debug_dit_*` members and runtime implementations were
  removed.
- The DiT Euler solver and generation state mutation helpers are now named as
  runtime operations: `run_dit_euler_solver()`,
  `generation_state_from_prefill()`, `generation_consume_text_token()`, and
  `generation_consume_audio_patch()`. Production generation, streaming session,
  and the remaining dev fixtures all use these names. The old
  `debug_dit_euler_solver()` and `debug_generation_*()` runtime members were
  removed instead of kept as compatibility wrappers.
- Qwen2/PatchEncoder streaming decode state helpers are also now runtime-named:
  `qwen2_decode_*`, `qwen2_scheduler_*`, and `patch_encoder_decode_*`.
  Runtime state types were renamed from `GenerationDebugState` and
  `GenerationDebugStepResult` to `GenerationState` and
  `GenerationStepResult`; the fields and numerical path are unchanged.
- `DotsTtsStreamingSession` and `DotsTtsRuntime::start_streaming_session()` have
  been moved out of the large runtime file into
  `src/runtime/streaming_session.cpp`. Shared helpers needed by both generation
  and the streaming session, including latent-noise sampling and GGML additive
  attention-mask conversion, are now declared in the internal runtime header
  instead of being trapped in a local anonymous namespace.
- `DotsTtsRuntime::generate_latent_info()`, `generate()`, and
  `generate_stream()` have been moved into `src/runtime/generation.cpp`. The
  generation file now owns the public batch and external audio-chunk streaming
  entrypoints.
- The lower-level generation schedule loops,
  `run_streaming_schedule_with_callback()` and
  `run_prompt_prefilled_streaming_schedule_with_callback()`, plus their debug
  fixture wrappers, have also moved into `src/runtime/generation.cpp`.
  `src/runtime/dots_tts.cpp` no longer owns the streaming generation loop.
- Legacy scheduled-latent debug runners, `debug_prefill_and_generate_latent()`
  and `debug_forced_audio_chain()`, have also moved into
  `src/runtime/generation.cpp`. These remain fixture/debug surfaces, but their
  implementation now sits with the generation loop instead of the core runtime
  file.
- Prompt audio latent extraction, prompt encoder debug slices, prompt latent
  sampling, and speaker global-condition construction have moved into
  `src/runtime/prompt_runtime.cpp`. `src/runtime/dots_tts.cpp` no longer owns
  the prompt audio/runtime helper path.
- Prompt prefill schedule assembly, `debug_prompt_prefill_schedule()`, has also
  moved into `src/runtime/prompt_runtime.cpp`, so prompt audio, prompt latent,
  and prompt prefill helpers now share one semantic runtime file.
- Vocoder debug wrapper members, including decoder-input, conv-pre, upsample,
  AMPBlock1/resblock-stage, activation-post, conv-post, final activation, and
  generated-latent decode wrappers, have moved into
  `src/runtime/vocoder_runtime.cpp`. The full graph implementation remains in
  `src/runtime/audio_vae.cpp`; this split only removes vocoder-specific facade
  code from the core runtime file.
- Core/flow/EOS runtime wrappers, including flow-matching time hidden
  construction, FM assembly, core hidden/latent projection, EOS logits, and the
  EOS stop helper, have moved into `src/runtime/core_runtime.cpp`.
- Qwen2 runtime wrappers and decode/scheduler state mutation helpers have moved
  into `src/runtime/qwen2_runtime.cpp`. PatchEncoder fixed-cache wrapper and
  decode-state mutation helpers have moved into
  `src/runtime/patch_encoder_runtime.cpp`. `src/runtime/dots_tts.cpp` now keeps
  only core runtime construction, schedule/stat access, shared generation helper
  utilities, DiT solver dispatch, and high-level generation state glue.
- `include/dots_tts_debug.h` now exposes transition facades for the remaining
  member-level debug/parity calls, including Qwen2/PatchEncoder fixed-cache,
  prompt latent/encoder helpers, vocoder slices, core/FM/EOS helpers, and
  scheduled generation trace runners. Dev tools have been switched to call
  `dots_tts::debug::*` instead of direct `runtime.debug_*` members, while the
  old members remain temporarily as implementation shims until the public class
  surface can be safely trimmed.
- `DotsTtsRuntime`'s public header now explicitly separates the production API
  (`info`, schedule/stat access, `generate`, `generate_stream`, and streaming
  session startup) from the legacy debug/internal transition surface. This is a
  header-only boundary marker for the next removal step; no numerical path or
  linkage behavior changed.
- The monolithic debug aggregate header has been split into component headers
  under `include/dots_tts_debug/` (`qwen2`, `patch_encoder`, `campplus`, `dit`,
  `core`, `prompt`, `vocoder`, and `generation`). `dots_tts_debug.h` remains as
  a compatibility aggregate for fixture tools.
- The remaining `DotsTtsRuntime::debug_*` member shims are now private. Debug
  facades call them through `dots_tts::debug::RuntimeAccess`, while production
  callers only see the runtime methods that are still intentionally public:
  construction, metadata/schedule/stat access, generation, streaming, and the
  runtime-named decode/generation state helpers that still need an internal
  owner split.
- Runtime-named decode/generation helpers (`run_dit_euler_solver`,
  `qwen2_scheduler_*`, `generation_state_from_prefill`, and
  `generation_consume_*`) now also have `dots_tts::debug::*` facades for dev
  tools. Fixture/debug callers have been switched to those facades, allowing
  the helper members to move out of the production public `DotsTtsRuntime`
  surface and into the private/internal section.
- Vocoder debug wrapper implementation (`DotsTtsRuntime::debug_vocoder_*`) has
  moved out of the production target link set and into
  `src/debug/debug_vocoder_runtime.cpp`, compiled only by
  `dots_tts_ggml_cpp_debug`. The production runtime still owns the real
  generated-latent and streaming vocoder implementation in
  `src/runtime/audio_vae.cpp`.
- Current first phase still leaves several historical debug declarations in
  `dots_tts.h` for paths that have not yet moved behind `dots_tts_debug.h`.
  Do not add new debug declarations to `dots_tts.h`.
- Keep reusing `build/` and `build-cuda/`; do not remove either directory unless
  there is a concrete CMake/cache problem or an explicit user request.

## Current State

- Project scaffold exists as a standalone CMake target.
- Public API and CLI are defined for v0 load smoke.
- Local vendor sources are present for GGML `v0.14.0`, tokenizers.cpp,
  miniaudio, nlohmann/json, cpp-httplib, and shine.
- GGUF metadata/tensor inventory loading is the first executable boundary.
- HuggingFace tokenizer JSON can be loaded through a local C++ wrapper around
  tokenizers.cpp.
- C++ schedule construction mirrors `dots_tts_ggml_py/schedule.py` and has a
  parity checker for `tts`, `instruction_tts`, `text_to_audio`, and
  `tts_interleave`.
- `dots-tts-server` exposes `/health`, `/v1/models`, `/v1/audio/speech`, and
  `/v1/metrics`. The speech endpoint accepts the OpenAI-compatible request
  fields `model`, `input`, `voice`, `response_format`, and `stream`, while also
  preserving dots-specific `prompt_audio`, `prompt_text`, `template_name`,
  `max_audio_tokens`, `steps`, `cfg_strength`, `eos_threshold`,
  `speaker_scale`, and `seed`.
- Output formats are now `wav` and `mp3`: WAV uses the built-in PCM16 encoder,
  and MP3 uses vendored `shine` at 128 kbps mono. CLI `--response-format` also
  writes either WAV or MP3.
- Reference/prompt audio decode now goes through vendored `miniaudio` instead
  of the old hand-written PCM-WAV parser, so prompt audio is no longer limited
  to simple RIFF/WAVE PCM files.
- The runtime now exposes `generate_stream(params, callback)`. It reuses the
  validated schedule-driven latent loop and emits audio chunks through a
  BigVGAN rolling-window vocoder state ported from the official Torch
  `stream_step/stream_flush` design: persistent decoder-input LSTM hidden/cell
  state, fixed decoder window, lookahead-aware stable slicing, and final flush.
  The schedule loop now invokes an internal latent-patch callback immediately
  after each payload audio patch is solved and state-updated, so the vocoder
  stream no longer waits for a fully materialized `LatentGenerationInfo`.
  `/v1/audio/speech` uses HTTP chunked transfer for `stream=true` with
  `response_format=mp3`; `wav` still returns a complete WAV response to avoid
  invalid multi-header WAV chunks.
- A first official-style 1T1A session API is now present:
  `DotsTtsRuntime::start_streaming_session()`,
  `DotsTtsStreamingSession::push_text_token()`, and `finish_text()`. The C++
  session mirrors upstream `runtime_double_streaming.py`: it prefills the
  interleave prefix, consumes pushed text tokens through the reusable
  Qwen2/PatchEncoder generation state, decodes one audio patch per push,
  streams that patch through the rolling-window vocoder, and flushes remaining
  audio in `finish_text()`. Like upstream, this path does not support
  `prompt_text`; it supports optional prompt-audio speaker conditioning. The
  new `dots-tts-streaming-session-fixture` verifies token push, finish, finite
  chunks, and session closure.
- The server now exposes `POST /v1/audio/stream-session` as a simple HTTP
  chunked 1T1A endpoint. The endpoint accepts either `input`/`text` or explicit
  `token_ids`, creates a `DotsTtsStreamingSession`, pushes tokens one at a time,
  and writes each non-empty MP3 audio chunk as it is produced.
- The server also exposes `WebSocket /v1/audio/stream-session/ws` for
  interactive 1T1A token push. Clients send JSON text frames containing start
  options, `input`/`text`, `token_id`, `token_ids`, or `finish=true`; the server
  sends JSON status frames and binary MP3 audio frames. The
  `dots-tts-streaming-session-ws-client` dev tool validates this transport; the
  latest smoke received three binary MP3 frames and wrote a valid 48 kHz mono
  MP3 file.
- Streaming MP3 responses now use a persistent Shine encoder per
  request/session through `Mp3StreamEncoder`. HTTP chunked and WebSocket streams
  call `encode()` for each audio chunk and `finish()` once at the end, avoiding
  per-chunk encoder reinitialization and repeated flush padding. The latest
  one-token 1T1A smokes produced valid MP3 output with fewer bytes than the
  previous per-chunk flush path.
- `response_format=pcm` is now implemented for CLI/non-streaming output and all
  streaming server paths. PCM output is raw signed 16-bit little-endian mono at
  the model sample rate. The latest CPU smokes passed for ordinary
  `/v1/audio/speech stream=true`, HTTP 1T1A `/v1/audio/stream-session`, and
  WebSocket `/v1/audio/stream-session/ws`; the one-patch speech stream produced
  15,360 bytes and the two-token 1T1A smokes produced 30,720 bytes.
- Initial graph helper scaffolding exists for GGML-order shape validation and
  future persistent graph/allocr owners.
- Internal `DotsTtsSpec` now reads the core Qwen2, DiT, PatchEncoder,
  AudioVAE/BigVGAN, latent-stat, component-label, and tensor-inventory metadata
  needed before graph porting. Runtime construction verifies the first Qwen2
  required tensors (`llm.tok_emb.weight`, `llm.output_norm.weight`) are present.
- The first C++ Qwen2 graph slice executes: `debug_token_embeddings()` loads
  GGUF tensor payloads onto the CPU backend and runs the
  `Qwen2TokenEmbeddingGraph` equivalent from Python
  (`token_ids -> ggml_get_rows(llm.tok_emb.weight, token_ids)`). CLI smoke runs
  this path with four schedule tokens and validates finite output dimensions.
- The second C++ Qwen2 graph slice executes: `debug_qwen2_logits()` mirrors the
  Python `Qwen2LogitsGraph` host contract by running token embeddings, final
  RMSNorm affine (`ggml_rms_norm`, `ggml_repeat`, `ggml_mul`), and the tied LM
  head (`ggml_mul_mat(llm.tok_emb.weight, final_hidden)`). CLI smoke runs this
  path with two schedule tokens and validates the `(vocab, seq_len)` logits
  output in GGML order.
- A fixture-driven Qwen2 LM-head parity path exists:
  `dots-tts-qwen2-logits-fixture` reads final hidden states exported by the
  Python/Torch `qwen2_prefill_f32` fixture, runs the C++ tied embedding
  `ggml_mul_mat` head, and compares logits through
  `scripts/dev/check_dots_tts_qwen2_logits_fixture_parity.py`. Current smoke
  observes `max_abs=5.30853868e-07` for logits converted between source order
  `(seq_len, vocab)` and GGML order `(vocab, seq_len)`.
- Qwen2 block0 GGUF tensor names and shapes are now validated in C++ against
  the Python `weights/loader.py` contract before porting the block graph:
  `llm.blk.0.attn_norm`, Q/K/V/O projections, `ffn_norm`, gate/up/down FFN
  weights, including Qwen2 bias-bearing Q/K/V projections.
- The first full Qwen2 block graph slice is ported and generalized by block
  index for prefill blocks. It mirrors Python `Qwen2PrefillBlockGraph`: RMSNorm,
  Q/K/V linear projections, Qwen2 NEOX RoPE, GQA KV repeat, causal attention
  softmax, output projection, residual, FFN gate/up/down, and current K/V
  outputs. The C++ `dots-tts-qwen2-prefill-block0-fixture` checker compares
  against the existing Python/Torch `qwen2_prefill_f32` fixture. Current smoke
  validates block0 with `max_abs=1.43051147e-06` for block output,
  `7.62939453e-06` for current key, and `1.1920929e-07` for current value; it
  also validates block1 with `max_abs=0.000427246094` for block output,
  `2.20537186e-06` for current key, and `1.49011612e-07` for current value.
  The checker now accepts comma-separated block indexes or `all`; v0 smoke
  covers block0, block1, and block27. The latest block27 smoke observes
  `max_abs=9.53674316e-07` for block output, `2.14576721e-06` for current key,
  and `7.15255737e-07` for current value.
- Full layerwise Qwen2 prefix prefill is now ported as a runtime debug path,
  following Python `runtime/bridge.py`: token embedding, all 28 prefill blocks,
  final RMSNorm, tied LM-head logits, and all layer current K/V outputs. The
  `dots-tts-qwen2-prefill-fixture` dev tool and
  `check_dots_tts_qwen2_prefill_fixture_parity.py` compare against the existing
  `qwen2_prefill_f32` fixture. Current smoke observes exact token embedding
  parity, `max_abs=1.28746033e-05` for final hidden,
  `5.84125519e-06` for logits, and selected K/V layer checks for layers 0, 1,
  and 27.
- The first Qwen2 fixed-cache block slice is ported for scheduler feedback
  decode. It mirrors Python `Qwen2FixedCacheBlockGraph` for a single block with
  max-capacity padded K/V, position input, and additive attention mask. The
  `dots-tts-qwen2-fixed-cache-block-fixture` dev tool compares scheduler-chain
  step0 and step1 block0 current K/V against the existing
  `scheduler_chain_f32` fixture. Current smoke observes step0
  `max_abs=2.38418579e-06` for current key and `3.91155481e-08` for current
  value, plus step1 `max_abs=2.92062759e-06` for current key and
  `4.84287739e-08` for current value. Block output is checked for finite shape
  until the full fixed-cache owner is wired. This single-block diagnostic is
  intentionally limited to block0 because it uses the scheduler patch embedding
  as input, matching the Python parity checker boundary.
- A full layerwise Qwen2 fixed-cache debug path is now ported against Python
  `Qwen2FixedCacheDecodeGraphOwner`: it feeds each block with the previous
  block output, consumes per-layer fixed-capacity past K/V, returns per-layer
  current K/V, then runs final RMSNorm and tied LM-head logits for seq_len=1.
  The `dots-tts-qwen2-fixed-cache-fixture` dev tool and
  `check_dots_tts_qwen2_fixed_cache_fixture_parity.py` compare against the
  existing `scheduler_chain_f32` and `scheduler_interleave_f32` fixtures.
  Current chain parity covers step0 and step1 with selected layers 0, 1, and
  27; observed maxima include step0 final hidden `3.87430191e-06`, step0
  logits `2.08616257e-06`, step1 final hidden `7.87782483e-06`, and step1
  logits `3.57627869e-06`. Current interleave parity covers audio0, text0, and
  audio1. The default smoke now runs this interleave check as a C++ cache state
  chain: audio0 output cache feeds text0, then text0 output cache feeds audio1.
  Observed maxima in state-chain mode include audio0 final hidden
  `3.81469727e-06`, audio0 logits `1.49011612e-06`, text0 final hidden
  `3.81469727e-06`, text0 logits `1.07288361e-06`, audio1 final hidden
  `1.84178352e-05`, and audio1 logits `6.01634383e-06`. Chain fixtures compare
  selected current K/V directly; interleave fixtures validate the same current
  K/V contribution through appended-cache tensors.
- The Qwen2 fixed-cache state flow now has a reusable C++ runtime API:
  `Qwen2DecodeState`, `qwen2_decode_state_from_prefill()`,
  `qwen2_decode_embedding_step()`, and `qwen2_decode_token_step()`.
- A first Qwen2 scheduler-state facade now wraps that state flow:
  `Qwen2SchedulerState`,
  `qwen2_scheduler_state_from_prefill()`,
  `qwen2_scheduler_consume_audio_embedding()`, and
  `qwen2_scheduler_consume_text_token()`. The interleave parity tool uses
  this facade in one process, so the smoke verifies C++ scheduler position,
  last hidden/logits, and cache mutation rather than checker-side cache
  concatenation.
- CLI and server now expose a controlled Qwen2 scheduler-state debug smoke.
  CLI flag `--debug-qwen2-scheduler` now routes through the shared generation
  scheduler debug facade before the deliberate generation-not-implemented
  error. Server endpoint `POST /debug/qwen2/scheduler-smoke` returns schedule
  length, consumed token, scheduler position, PatchEncoder sequence length,
  final-hidden stats, and logits size.
- The first PatchEncoder graph slice is now ported: C++ mirrors Python
  `patch_encoder_downsample_step` from `graphs/patch_encoder.py` with GGML-order
  inputs `latent_patch (latent_dim, patch_size)` and
  `conv_tail (latent_dim, in_ds_rate - 1)`, causal `ggml_im2col` Conv1d,
  `patch.in` projection, and new tail slicing. The
  `dots-tts-patch-downsample-fixture` dev tool and
  `check_dots_tts_patch_downsample_fixture_parity.py` compare against
  `bridge_patch_qwen2_f32`. Current parity observes
  `max_abs=7.4505806e-09` for `step_inputs` and exact `new_conv_tail` parity.
- The first PatchEncoder fixed-cache block slice is now ported directly from
  Python `patch_encoder_fixed_cache_block_2d`. It uses PatchEncoder RMSNorm,
  optional q/k norm tensors, optional rotary metadata, fixed-capacity K/V,
  additive score masks in GGML order
  `(max_n_past + out_ds_rate, out_ds_rate, head_count, 1)`, attention output,
  residual, and up/silu/down FFN. The
  `dots-tts-patch-fixed-cache-block-fixture` dev tool and checker validate
  blocks 0, 1, and 23 against `bridge_patch_qwen2_f32`. Current observed
  maxima include block0 output `8.94069672e-08`, block1 output
  `1.1920929e-07`, and block23 output `2.98023224e-08`, with current K/V
  tensors also within `~1e-7`.
- Full PatchEncoder fixed-cache decode is now ported as a reusable runtime
  debug path matching Python `PatchEncoderFixedCacheDecodeGraphOwner`:
  downsample, all 24 fixed-cache blocks, and `patch.out` output projection.
  The `dots-tts-patch-fixed-cache-fixture` dev tool compares embedding,
  new conv tail, and selected layer current K/V against `bridge_patch_qwen2_f32`.
  Current parity observes `max_abs=5.96046448e-08` for the Qwen2 feedback
  embedding, exact new-tail parity, and selected current K/V checks for layers
  0, 1, and 23 within `~1e-7`.
- PatchEncoder feedback is now wired into the validated Qwen2 fixed-cache
  runtime path through the `dots-tts-patch-qwen2-feedback-fixture` dev tool.
  This tool computes a generated audio patch embedding with the C++ full
  PatchEncoder fixed-cache path, immediately feeds that embedding to the C++
  Qwen2 fixed-cache decode path, and compares against scheduler-chain fixtures.
  Current step0/step1 parity observes PatchEncoder embedding max errors
  `3.7252903e-08` and `5.96046448e-08`, Qwen2 feedback hidden max errors
  `4.05311584e-06` and `1.15334988e-05`, and selected PatchEncoder/Qwen2 cache
  checks through appended cache tensors.
- PatchEncoder now has a C++ cache-state facade mirroring Python
  `runtime/bridge.py` `PatchEncoderDecodeState`: `PatchEncoderDecodeState`,
  `patch_encoder_decode_state_zeros()`, and
  `patch_encoder_decode_patch_step()`. The combined
  PatchEncoder->Qwen2 feedback fixture can run in `--chain-state` mode, where
  C++ owns and mutates PatchEncoder conv-tail/K/V state across consecutive audio
  patches before feeding each embedding into the existing Qwen2 scheduler-state
  facade. Current chain-state parity over step0/step1 observes PatchEncoder
  embedding max errors `3.7252903e-08` and `5.96046448e-08`, Qwen2 feedback
  hidden max errors `4.05311584e-06` and `1.07288361e-05`, and appended
  PatchEncoder/Qwen2 cache tensors aligned with scheduler-chain fixtures.
- A first combined generation scheduler runtime facade now owns both state
  machines: `GenerationState`,
  `generation_state_from_prefill()`,
  `generation_consume_text_token()`, and
  `generation_consume_audio_patch()`. The PatchEncoder->Qwen2 chain-state
  fixture now calls this runtime API instead of hand-wiring PatchEncoder and
  Qwen2 state in the dev tool.
- DiT graph-independent host contracts have started landing from Python
  `runtime/scheduler.py`: latent stats are exposed through `latent_stats()`,
  normalized latent patches can be denormalized with
  `debug_denormalize_latent()`, and upstream FM timestep sinusoidal rows are
  available through `debug_flow_matching_time_hiddens()`. The
  `dots-tts-latent-contract-fixture` dev tool validates denormalization and
  time-hidden construction before DiT graph execution is ported.
- FM sequence assembly host contracts are now ported from Python
  `runtime/dit.py` `FmSequenceAssembler`. `debug_fm_assemble_from_projected()`
  accepts already-projected source-order DiT hidden/history rows and returns
  source-order `input_sequence`, `cfg_sequence`, boolean `(query, key)`
  attention masks, positions, and exact/optimized history bucket dimensions.
  The `dots-tts-fm-assembly-fixture` dev tool validates exact and optimized
  bucket modes against the Python assembler rules.
- Core projection graphs are now ported from Python `graphs/core.py` for the
  DiT path: `core.proj.hidden`, `core.proj.latent`, and `core.proj.coord`.
  Public debug methods `debug_core_project_hidden()`,
  `debug_core_project_latent()`, and `debug_core_project_coord()` run
  GGML-order `(input_dim, seq_len)` linear projections and return source-order
  host rows. The `dots-tts-core-projection-fixture` dev tool validates hidden,
  null-hidden, latent, and coordinate projections against `fm_sequence_f32` and
  `scheduler_latent_f32` fixture tensors.
- The first executable DiT graph slices are now ported from Python
  `graphs/dit.py`: `DiTTimeEmbeddingGraph` (`dit.time.mlp.0 -> silu ->
  dit.time.mlp.2`), `DiTInputLayerGraph` (`dit.inp`), and
  `DiTFinalLayerGraph` (`dit.out.ada`, `norm`, AdaLN modulation, `dit.out`).
  Public debug methods `debug_dit_time_embedding()`,
  `debug_dit_input_layer()`, and `debug_dit_final_layer()` run GGML-order
  `(time_freq_dim, batch)`, `(dit_input_dim, seq_len)`, and
  `(dit_hidden, seq_len)` inputs. The `dots-tts-dit-basic-fixture` dev tool
  validates `torch_time_embed`, `torch_input_embed`, and `torch_final_out`
  against the existing Python/Torch `dit_f32` fixture.
- The first DiT block graph slice is now ported from Python `dit_block_2d()`:
  AdaLN six-way modulation, attention q/k/v/o with q/k RMSNorm and NEOX RoPE,
  attention gate residual, tanh-GELU feed-forward, and FFN gate residual.
  The `dots-tts-dit-block-fixture` dev tool validates selected blocks against
  `dit_f32`, currently block0, block1, and block17. This checker uses a
  block-level `1e-3` tolerance, matching the observed Python GGML-vs-Torch DiT
  block accumulation scale.
- A first full DiT velocity debug path now runs the validated time MLP, input
  layer, all 18 DiT blocks, and final layer in one GGML graph. Its C++ graph
  signature now mirrors Python `DiTVelocityPredictorGraph` for optional
  additive attention masks and global condition input. The implementation now
  uses an internal allocator-stable GGML owner that mirrors Python
  `_PersistentGraphExecution`: fixed-shape graph construction is separated from
  input upload/compute/readback, and `ggml_gallocr` reserves/allocates the graph
  before execution. The
  `dots-tts-dit-velocity-fixture` dev tool validates the currently available
  no-mask/no-global-condition case,
  `input_sequence + input_time_hidden -> torch_final_out`, against the existing
  `dit_f32` fixture.
- The first C++ DiT Euler latent solver debug path now mirrors Python
  `DotsTtsDiTRunner.fm_solver_velocity()` and `euler_flow_matching()`: each
  step projects `z` with `core.proj.coord`, patches the conditioned and
  unconditioned FM sequences, evaluates the allocator-stable velocity owner for
  CFG, and applies fixed-step Euler. The `dots-tts-dit-solver-fixture` dev tool
  validates final `z`, per-step velocity, per-step `z_after`, and per-step
  projected `z` against the Python/Torch `dit_solver_f32` fixture.
- The first scheduler-level latent prefix path is now promoted into reusable
  runtime/debug glue, following Python `prefill_and_generate_latent()` instead
  of checker-side graph composition. `debug_prefill_and_generate_latent()` runs
  Qwen2 prefix prefill, hidden/null projection, FM sequence/mask/position
  assembly, masked DiT Euler solver, latent denormalization, PatchEncoder
  decode, and feedback embedding into Qwen2 fixed-cache decode. The
  `dots-tts-scheduler-latent-fixture` dev tool and
  `check_dots_tts_scheduler_latent_parity.py` validate this single C++ runtime
  entry against Python/Torch `scheduler_latent_f32`, including feedback hidden,
  logits, selected PatchEncoder cache slices, and the newly appended Qwen2
  cache slice. Current smoke observes DiT velocity/audio normalized
  `max_abs=5.24520874e-06`, denormalized audio patch
  `max_abs=2.28881836e-05`, PatchEncoder embedding
  `max_abs=2.98023224e-07`, feedback hidden `max_abs=3.10540199e-05`, and
  feedback logits `max_abs=1.00135803e-05`.
- A deterministic multi-patch scheduler chain runtime/debug path is now
  available through `debug_forced_audio_chain()`, mirroring Python
  `run_forced_audio_chain()` over consecutive audio spans. This keeps
  PatchEncoder and Qwen2 cache mutation inside C++, maintains separate
  conditioned and CFG FM histories, and preserves the Python assembler contract
  where the initial projected prefill hidden remains row 0 while generated
  latent history and feedback hidden rows accumulate behind it. The
  `dots-tts-scheduler-chain-fixture` dev tool and
  `check_dots_tts_scheduler_chain_parity.py` validate the two-patch
  `scheduler_chain_f32` fixture, including per-step FM sequences/masks,
  DiT velocity/latent updates, latent denormalization, PatchEncoder embeddings,
  feedback logits, and selected PatchEncoder/Qwen2 cache tensors. Current
  parity observes step1 FM input `max_abs=7.15255737e-05`, step1 velocity
  `max_abs=7.39097595e-06`, step1 denormalized audio patch
  `max_abs=3.14712524e-05`, and step1 feedback hidden
  `max_abs=2.82153487e-05`.
- The core EOS predictor graph is now ported from Python
  `CoreEosPredictorGraph`: `core.eos.0` linear, `ggml_silu`, and
  `core.eos.2` linear, with host softmax/threshold policy matching
  `should_stop_after_current_audio()`. The `dots-tts-eos-fixture` dev tool and
  `check_dots_tts_eos_parity.py` validate logits, probabilities, and stop
  decisions against the existing `eos_predictor_f32` fixture. Current parity
  observes logits within `2.86102295e-06`, probabilities within
  `2.38418579e-07`, and exact stop-flag matches across all exported cases.
- A first schedule-driven streaming latent loop is now ported from Python
  `DotsTtsScheduledLatentRunner._run_streaming_loop_from_state()`. The C++
  `debug_run_streaming_schedule()` path owns Qwen2 and PatchEncoder state,
  predicts EOS before each current audio patch, still generates and consumes
  that current patch before applying the stop decision, handles interleaved
  cached text-token chunks, and keeps separate conditioned/CFG FM histories.
  The `dots-tts-streaming-schedule-fixture` dev tool and
  `check_dots_tts_streaming_schedule_parity.py` validate the
  `scheduler_interleave_f32` fixture. Current parity observes prefill hidden
  `max_abs=4.35113907e-06`, audio0 feedback hidden
  `2.62260437e-05`, audio1 feedback hidden `4.27365303e-05`,
  text0 hidden `1.47819519e-05`, exact text token IDs, exact audio/text event
  counts, and exact EOS stop flags for the exported interleave schedule.
- `DotsTtsRuntime::generate()` now routes through the validated streaming
  latent path instead of stopping at schedule validation. It builds the
  tokenizer-backed schedule, discovers audio placeholder IDs, samples
  source-order latent noise patches `(patch_count, patch_size, latent_dim)` with
  optional seed control, constructs flow-matching time hiddens, runs
  `debug_run_streaming_schedule()`, and hands generated denormalized latents to
  the AudioVAE/BigVGAN runtime boundary. CLI and `/v1/audio/speech` now call
  this shared API and receive real `Audio`: CLI writes i16 WAV, while the
  server returns `audio/wav` bytes for `response_format=wav`. A CLI
  `--dry-run-schedule` flag keeps schedule parity checks lightweight without
  bypassing the normal generation path.
- Generated denormalized latent patch payloads are now preserved across the
  `generate()` boundary in source order `(patch_count, patch_size, latent_dim)`.
  `LatentGenerationInfo` carries the payload, `patch_size`, `latent_dim`, and
  value count so the AudioVAE/BigVGAN decoder can consume generated latents
  directly without rerunning the scheduler.
- A first generated-latent-to-waveform runtime boundary now exists in
  `run_audio_vae_decode_generated_latents()`. It consumes
  `LatentGenerationInfo.audio_patches_denormalized`, validates the generated
  vocoder tensor inventory from GGUF using Python `weights/schema.py` names, and
  returns `Audio`. The generated-latent decoder is now implemented through the
  full BigVGAN tail and validated with both stage-slice and full-waveform
  parity checks.
- The first real generated-latent vocoder graph slices are now ported in C++:
  `debug_vocoder_decoder_inputs()` mirrors Python
  `AudioVAEDecoderInputStepGraph` over all generated frames
  (`post_proj -> dec_mi_layer.0 -> streaming LSTM -> dec_mi_layer.2`), and
  `debug_vocoder_conv_pre()` mirrors Python `AudioVAEDecoderConvPreGraph`.
  The `dots-tts-vocoder-front-fixture` dev tool plus
  `check_dots_tts_vocoder_front_parity.py` compare against Torch
  `vocoder.safetensors`; current parity over five frames observes decoder input
  `max_abs=7.15255737e-07` and `decoder.conv_pre`
  `max_abs=5.96046448e-07`. `generate()` now uses this validated vocoder
  front half before the remaining decoder middle/tail stages.
- The generated-latent vocoder tail now uses real GGML stages for the full
  BigVGAN generated-latent decoder order from Python `graphs/vocoder.py`:
  decoder input, `conv_pre`, every `upsample -> resblock_stage`, activation-post
  upsample/SnakeBeta/downsample, `conv_post`, and final clamp activation.
  Resblock activation tensors use the Python GGUF manifest mapping
  `vocoder.decoder.resblocks.N.act.M.{up.filter,alpha,beta,down.filter}`.
  `debug_vocoder_amp_block1()` and `debug_vocoder_resblock_stage()` are covered
  by the same `dots-tts-vocoder-front-fixture` parity checker across every
  upsample stage. Current parity covers each stage's first AMPBlock, every
  stage-average resblock output, and the final stage's last AMPBlock. Observed
  maxima include `vocoder_amp_stage0_kernel0 max_abs=2.38418579e-06`,
  `vocoder_resblock_stage1 max_abs=2.2649765e-06`,
  `vocoder_resblock_stage5 max_abs=1.1920929e-07`, and
  `vocoder_amp_stage5_kernel2 max_abs=3.27825546e-07`. Full fixed-latent
  waveform parity is now covered by `dots-tts-vocoder-full-fixture` plus
  `check_dots_tts_vocoder_full_parity.py`; over one generated patch
  (`frames=4`) it observes checksum delta `7.55985013e-06` and waveform
  `max_abs=4.20026481e-07`. The same checker now supports `--backend`,
  `--threads`, and `--device`; a two-patch CPU run (`frames=8`, 4 threads)
  observes checksum delta `1.47641726e-05` and waveform
  `max_abs=4.20026481e-07`. CUDA full-waveform parity is numerically strict
  when `NVIDIA_TF32_OVERRIDE=0` is set, observing checksum delta
  `5.18464287e-06` and waveform `max_abs=5.58793545e-07`; with TF32 enabled,
  the same graph can drift to about `3e-4` max_abs, so CUDA strict parity should
  use that diagnostic override. `generate()` now returns WAV-capable `Audio`
  after this full generated-latent BigVGAN tail.
- The first vocoder persistent owner is now in the runtime path:
  `VocoderTailGraphOwner` fuses activation-post upsample, SnakeBeta,
  activation-post downsample, `decoder.conv_post`, and final clamp activation
  into one fixed-shape `ggml_gallocr` graph. The stage-slice debug methods
  remain available for parity, but `run_audio_vae_decode_generated_latents()`
  now uses the owner for the final tail instead of rebuilding three activation
  graphs plus conv_post for every decode. CPU full-waveform parity remains
  unchanged at `frames=4` and `frames=8`, and CUDA strict parity with
  `NVIDIA_TF32_OVERRIDE=0` still observes waveform `max_abs=5.58793545e-07`.
- The high-impact BigVGAN middle tail is now also fused by stage:
  `VocoderUpsampleResblockStageOwner` builds one fixed-shape `ggml_gallocr`
  graph per upsample stage, containing transposed-conv upsample, bias/trim,
  all three AMPBlock1 branches, and stage-average resblock output. The runtime
  decode loop now executes six stage owners before the persistent tail owner.
  Existing stage-slice debug methods remain separate for parity. CPU full
  waveform parity remains unchanged for `frames=4` and `frames=8`, front/slice
  parity across all stages still passes, CUDA strict full parity still observes
  waveform `max_abs=5.58793545e-07`, and CUDA CLI short generation writes a
  valid 48 kHz mono WAV.
- The generated-latent vocoder front stream is now owner-backed too:
  `VocoderDecoderInputStepOwner` builds one fixed-shape `ggml_gallocr` graph
  for a single latent frame step
  (`post_proj -> dec_mi_layer.0 -> streaming LSTM -> dec_mi_layer.2`) with
  latent, hidden-state, and cell-state inputs plus decoder-input and next-state
  outputs. The runtime reuses that graph across all generated frames instead of
  rebuilding the decoder-input graph per frame. Decoder-input slice parity still
  observes `max_abs=7.15255737e-07`; CPU full-waveform parity still passes for
  `frames=4` and `frames=8`; CUDA strict parity still observes waveform
  `max_abs=5.58793545e-07`; and CUDA CLI short generation writes a valid
  48 kHz mono WAV.
- The remaining generated-latent vocoder front convolution is now owner-backed:
  `VocoderConvPreGraphOwner` builds one fixed-shape `ggml_gallocr` graph for
  `decoder.conv_pre`, and both the debug fixture path and
  `run_audio_vae_decode_generated_latents()` use that shared implementation.
  The generated-latent vocoder main path is therefore owner-backed across
  decoder input, `conv_pre`, all six upsample/resblock stages, and final tail.
  CPU front/slice parity still passes, CPU full-waveform parity still observes
  waveform `max_abs=4.20026481e-07` for both `frames=4` and `frames=8`, and
  CUDA strict full-waveform parity still observes waveform
  `max_abs=5.58793545e-07`.
- Runtime vocoder timing is now wired through `RuntimeOptions.trace`.
  `run_audio_vae_decode_generated_latents()` emits stage begin/end events for
  total vocoder decode, decoder input, `conv_pre`, each
  `upsample_resblock_stageN`, and tail. `dots-tts-cli --trace` and
  `dots-tts-server --trace` print stage-end timings to stderr. A short CUDA
  CLI generation with `--backend cuda --device 0 --threads 4 --trace` wrote a
  valid 48 kHz mono WAV and reported the expected vocoder trace stages.
- Runtime/session-level vocoder owner reuse is now in place. `DotsTtsRuntime`
  carries an opaque decode cache that `audio_vae.cpp` resolves to
  `VocoderDecodeOwnerCache`. The cache is keyed by backend pointer and fixed
  GGML graph shapes: decoder-input owner dimensions, `conv_pre` frame count,
  each upsample/resblock stage input frame count, and tail frame/channel count.
  Shape or backend changes rebuild only the affected cached owner. Debug
  fixture paths remain isolated without the runtime cache. CPU full-waveform
  parity remains unchanged at waveform `max_abs=4.20026481e-07`, CUDA strict
  parity remains `max_abs=5.58793545e-07`, and both CPU/CUDA CLI trace smokes
  write valid 48 kHz mono WAV files through the cached runtime path.
- The first prompt-conditioning host frontend is now ported from Python
  `runtime/speaker_features.py` into C++. Public helpers cover RIFF/WAVE PCM
  decode, source-order `(channels, samples)` audio loading, mono mixing,
  `trim_top_db`, linear resampling, Kaldi/HTK-style mel filterbank generation,
  Povey/Hamming/rectangular windows, and speaker fbank extraction as source
  order `(frames, 80)`. The `dots-tts-speaker-fbank-fixture` dev tool and
  `check_dots_tts_speaker_fbank_parity.py` compare C++ against the Python
  no-Torch frontend on a deterministic stereo PCM16 WAV. Mono/resample parity
  is exact on the test fixture; fbank parity currently observes
  `max_abs=0.000843048096`, reflecting the local deterministic FFT/float math
  implementation without adding an external FFT dependency.
- The prompt xvector global-condition projection is now ported from Python
  `graphs/core.py::CoreXVectorProjectionGraph`. C++ reads
  `core.xvec.proj.*` and `core.xvec.norm.*` from GGUF, applies
  `Linear -> ggml_norm(eps=1e-5) -> scale/bias`, and exposes
  `debug_core_project_xvector()`. The existing
  `dots-tts-core-projection-fixture` now supports `--kind xvec`; the parity
  checker compares against Python `project_xvector_ggml()` and observes exact
  xvec global-condition parity (`max_abs=0`) on CPU and CUDA builds.
- The first CAMPPlus speaker encoder slice is now ported directly from Python
  `graphs/speaker.py::CampPlusFcmConv1BnReluGraph`. Source fbank
  `(frames, 80)` is uploaded as GGML `(80, frames, 1, 1)`,
  `speaker.model.head.conv1.weight` runs through `ggml_conv_2d`, folded BN
  scale/bias are applied in GGML `(1, 1, 32, 1)` broadcast order, and ReLU
  output is read back as source `(frames, 80, 32)`. The new
  `dots-tts-campplus-fcm-conv1-fixture` checker compares against the Python
  no-Torch oracle with CPU and CUDA both observing `max_abs=3.57627869e-07`
  for `frames=17`.
- The full CAMPPlus FCM head is now ported from Python
  `graphs/speaker.py::CampPlusFcmHeadGraph`. It runs conv1, four
  BasicResBlock residual stages with stride/shortcut behavior preserved, and
  final stride-2 `head.conv2/bn2/relu`. The graph-facing shape is
  `(80, frames, 1, 1) -> (10, frames, 32, 1)`, with fixture output read back
  as source `(frames, 10, 32)`. CPU parity observes
  `max_abs=4.17232513e-07`; CUDA strict FP32 with `NVIDIA_TF32_OVERRIDE=0`
  observes `max_abs=4.76837158e-07`. Default CUDA TF32 was diagnosed at about
  `1.9e-3` after stacked convolutions, so strict numerical CUDA parity should
  keep TF32 disabled for this slice.
- The CAMPPlus `xvector.tdnn` slice is now ported from Python
  `graphs/speaker.py::CampPlusTdnnGraph`. Source `(frames, 320)` is uploaded
  as GGML `(frames, 320, 1)`, runs `conv_1d_f32` with kernel 5, stride 2,
  padding 2, folded BN, and ReLU, then reads back source `(ceil(frames/2),
  128)`. CPU parity observes `max_abs=1.63912773e-07`; CUDA strict FP32
  observes `max_abs=1.78813934e-07`.
- The first CAMDense speaker slice is now ported as a fused short-frame layer
  from Python `graphs/speaker.py::CampPlusCamDenseLayerShortGraph`. This covers
  `nonlinear1 -> linear1 -> nonlinear2 -> local Conv1d`, short-prompt context
  gate (`mean + seg_pooling` as two repeated global means for `frames <= 100`),
  `local * gate`, and dense channel concat. The C++ path now includes a local
  `_shorten_gguf_name` equivalent using SHA1 prefix hashing so long speaker
  tensor names match the Python GGUF exporter. Default parity checks
  `model.xvector.block1.tdnnd1` with `(frames=24, in_channels=128)` and output
  `(24, 160)`: CPU observes `max_abs=1.90734863e-06`; CUDA strict FP32 observes
  `max_abs=1.1920929e-06`.
- The first full short-frame CAMDense block is now ported as a reusable C++
  debug path. It mirrors Python `CampPlusCamDenseBlockShortGraph` semantics by
  running 12 fused short layers in sequence, growing channels by 32 per layer.
  Default parity checks `model.xvector.block1` from `(frames=24,
  in_channels=128)` to `(24, 512)`: CPU observes
  `max_abs=1.90734863e-06`; CUDA strict FP32 observes
  `max_abs=1.90734863e-06`. This path currently reuses the validated fused
  layer graph per layer; a single fused block owner can be added later for
  performance once the remaining speaker encoder path is connected.
- CAMPPlus TransitLayer is now ported from Python
  `graphs/speaker.py::CampPlusTransitGraph`. It runs folded BN, ReLU, and
  kernel-1 Conv1d for `model.xvector.transit1`, with source
  `(frames=37, 512) -> (37, 256)`. CPU and CUDA strict FP32 parity both
  observe `max_abs=3.81469727e-05`.
- The CAMPPlus xvector tail boundary is now ported for
  `out_nonlinear -> StatsPool -> dense`. C++ applies out-nonlinear BN/ReLU,
  host stats pooling with `ddof=1`, then runs `dense.linear` and affine-free
  dense BN through GGML. The checker validates `(frames=19, 512) -> (1, 512)`;
  CPU observes `max_abs=1.33514404e-05`, and CUDA strict FP32 observes
  `max_abs=1.09672546e-05`.
- Runtime backend selection now supports `backend=cpu` and `backend=cuda`.
  CPU execution keeps the configured thread count, defaulting to 4 threads.
  CUDA execution initializes `ggml_backend_cuda_init(device)` when the project
  is built with `GGML_CUDA=ON`; otherwise it fails with a clear configuration
  error. CUDA configure/build was validated with GGML `v0.14.0`, CUDA 12.9, and
  an RTX 4060 Ti using `cmake --build ... --parallel 8`. A CUDA CLI smoke with
  `--backend cuda --device 0 --threads 4 --max-audio-tokens 2 --steps 2` now
  exercises latent generation through the waveform handoff. The full CPU v0
  smoke remains the stable regression path with
  `DOTS_TTS_BACKEND=cpu DOTS_TTS_THREADS=4`.

## Reference Sources

- Python staging project: `projects/dots-tts-ggml-py`
- Default F32 GGUF: `/root/code/ggbond/models/dots-tts-base-f32.gguf`
- Upstream source checkout noted by the Python project:
  `/tmp/ggbond-dots-tts/dots.tts`
- Model assets noted by the Python project:
  `/root/code/ggbond/models/rednote-hilab/dots.tts-base`

## Next Actions

- The generated-latent vocoder graph path is now owner-backed across decoder
  input, `conv_pre`, stage upsample/resblocks, and final tail, with
  runtime/session owner cache reuse plus trace timing exposed through
  CLI/server. Next performance work should use the trace data to decide whether
  DiT velocity owners, PatchEncoder feedback, or host/device transfer paths
  should receive similar session-scope caching.
- Keep full generated-latent vocoder parity in two layers: default CPU
  `frames=4`, optional long CPU/CUDA sweeps through
  `DOTS_TTS_RUN_LONG_VOCODER_PARITY=1` and explicit CUDA runs with
  `NVIDIA_TF32_OVERRIDE=0`.
- Prompt WAV/resample/fbank host preprocessing is now available in C++, and
  CAMPPlus is aligned through a full `fbank -> 512-d xvector` runtime path.
  The full path chains the Python-mirrored FCM head, TDNN, CAMDense
  block/transit sequence, and StatsPool/Dense tail, then validates the
  projected Core xvector global-condition shape `(1, 1024)`. CPU parity is
  `max_abs=8.03172588e-06`; CUDA strict-FP32 parity is
  `max_abs=7.86781311e-06`. The smoke keeps slice-level CAMPPlus checks in the
  default path and gates full xvector parity behind
  `DOTS_TTS_RUN_LONG_CAMPPLUS_PARITY=1`. `DotsTtsRuntime::generate()` now
  consumes `prompt_audio_path` by running prompt WAV/resample/fbank, CAMPPlus
  xvector, `speaker_scale`, and Core xvector projection, then passes the
  resulting DiT `global_condition` through the existing streaming latent
  scheduler. A short-prompt CLI smoke with `--prompt-audio`, CPU 4 threads,
  one audio token, and one DiT step writes a valid WAV and emits
  `trace prompt.speaker_global_condition`. The Python long-prompt CAMDense
  fallback is also ported for post-TDNN frame counts above 100 by splitting
  each CAMDense layer into BN/function, local, host `seg_avg_pool_expand`,
  gate, apply-gate, and channel concat stages. Long xvector parity at
  `frames=240` passes on CPU with `max_abs=2.24113464e-05` and CUDA strict FP32
  with `max_abs=2.43186951e-05`; a real longer prompt WAV now runs end to end
  through CLI and writes a valid WAV. The prompt latent sampling tail contract
  is now implemented as
  `debug_sample_prompt_latents_from_distribution()`: it accepts source-order
  AudioVAE latent distribution `(frames, 2 * latent_dim)` plus explicit noise,
  samples mean/log-std, drops the regenerated prompt-tail patch, normalizes by
  GGUF latent stats, and emits source-order prompt patches
  `(patch_count, patch_size, latent_dim)`. CPU/CUDA parity both pass with
  `max_abs=2.38418579e-07`. The AudioVAE encoder distribution path now
  covers the encoder pre Conv1d_S/leaky-ReLU slice, all encoder stage graphs,
  encoder post Conv1d_S, and the MI/pre-proj streaming LSTM tail. These are
  ported directly from Python `graphs/vocoder.py` and validate exactly against
  `AudioVAEEncoderPreGraph`, `AudioVAEEncoderStageGraph`,
  `AudioVAEEncoderPostGraph`, and `AudioVAEEncoderMiPreProjStepGraph`. Current
  post parity observes CPU/CUDA `max_abs=0`, and MI/pre-proj distribution
  extraction observes CPU/CUDA `max_abs=0`. The full prompt waveform -> padded
  vocoder-rate audio -> encoded distribution -> sampled prompt latents/patches
  helper is now exposed as `debug_prepare_prompt_latents_from_audio()` and
  validates against Python `prepare_prompt_latents_ggml()` on a real prompt WAV
  with CPU/CUDA distribution `max_abs=0` and `patch_count=49`. Scheduler prompt
  prefill is now available as `debug_prompt_prefill_schedule()`: it runs prompt
  latents through the C++ PatchEncoder state path, replaces prompt audio spans
  in Qwen2 input embeddings, runs Qwen2 prefill from inputs_embeds, and returns
  the initialized LLM/PatchEncoder state. The new prompt-prefill fixture aligns
  with Python `init_prompt_chain()` for one prompt patch on CPU/CUDA. Default
  smoke covers pre, stage0, post, MI/pre-proj, the full prompt-audio helper,
  and prompt scheduler prefill; all-stage sweeps remain gated by
  `DOTS_TTS_RUN_LONG_PROMPT_ENCODER_PARITY=1`. Prompt-prefilled streaming decode
  is now wired into `generate()` when both `prompt_audio_path` and `prompt_text`
  are present: the schedule is expanded for prompt spans plus regenerated tail,
  decoding continues from the initialized LLM/PatchEncoder state, and the first
  regenerated prompt-tail audio patch is dropped from the payload before vocoder
  decode. A short prompt-conditioned CLI smoke writes a valid 48 kHz mono WAV.
  Full prompt-prefilled streaming parity is now covered against Python
  `run_prompt_free_streaming_schedule()` with matching emitted/payload/drop
  counts and CPU `max_abs=1.8119812e-05` for the payload latent slice. The
  CUDA fixture also matches emitted/payload/drop counts and final state, and
  passes a backend-tolerant latent check under `NVIDIA_TF32_OVERRIDE=0`. With
  exact FM sequence length, CUDA payload drift is currently `max_abs=0.00883388519`.
  The new prompt-streaming debug slice dump localizes this drift: audio event 0
  has exact CUDA parity through decode inputs, DiT velocity, `z_after`,
  denormalized latent, PatchEncoder embedding, and Qwen2 feedback; audio event
  1 enters DiT with decode input `max_abs=2.20537186e-06`, then first velocity
  drifts to `max_abs=0.0019094944`, denormalized latent to
  `max_abs=0.00883388519`, PatchEncoder embedding to
  `max_abs=0.000215142965`, and feedback hidden to `max_abs=0.00139924884`.
  The latest branch split shows the audio-event-1 drift is isolated to the
  conditioned DiT branch: `velocity_c0 max_abs=0.0009547472`, while
  `velocity_u0 max_abs=0`; CFG composition doubles that conditioned-branch
  delta into the final velocity. This fixture does not pass speaker xvector
  global condition, so the branch split is about conditioned-vs-CFG sequence
  inputs rather than speaker conditioning. A follow-up prompt DiT branch
  checker now runs C++ `time/input/block/final` fixtures with additive masks
  against Python GGML for audio event 1. Given the same Python CUDA conditioned
  input, C++ CUDA is exact through time embedding, input layer, block0, block1,
  block17, and final layer (`max_abs=0` for reported slices). The remaining
  strict drift therefore points to sensitivity from the tiny C++/Python audio1
  conditioned input delta (`decode_input_sequence max_abs=2.20537186e-06`) or
  to the single-owner full velocity execution path, not to a standalone DiT
  block operator mismatch. The prompt streaming fixture now also writes the
  exact DiT branch inputs used by the C++ runtime for that audio event:
  `z_projected0.f32`, `conditioned_sequence0.f32`, and
  `unconditioned_sequence0.f32`, alongside the existing mask, positions,
  velocity, latent, PatchEncoder, and Qwen2 feedback slices. It also dumps
  FM-prefix boundary slices: `history_projected.f32`,
  `appended_projected_hidden.f32`, and `appended_null_projected_hidden.f32`
  when present.
  This makes the first audio event's PatchEncoder-to-Qwen2 feedback and its
  projected hidden-state append the current strict CUDA parity target. The
  server path also shares the same runtime: `/health` and
  `/v1/models` report the loaded GGUF metadata, and a prompt-conditioned
  `POST /v1/audio/speech` with `response_format=wav`, CPU 4 threads, two max
  audio tokens, and one DiT step returns a valid 48 kHz mono WAV. The CUDA CLI
  prompt-conditioned path now also writes a valid 48 kHz mono WAV from the
  existing `build-cuda` cache. The latest CPU 4-thread prompt streaming
  regression still passes with emitted=2, payload=1, dropped=1, and payload
  `max_abs=1.00135803e-05`; the CUDA debug run still shows the known strict
  payload drift `max_abs=0.00883388519` but now produces the branch input dumps
  needed for the next isolation step. Feeding the C++-dumped audio1
  `conditioned_sequence0.f32` back through the standalone CUDA DiT branch
  checker now matches the C++ full velocity owner exactly: time embedding,
  input layer, block0, block1, block17, final layer, final latent tail, and
  `velocity_c0` all report `max_abs=0`. The remaining CUDA strict drift is
  therefore upstream of the DiT owner/block execution path, in the small
  C++/Python state/input delta before audio event 1 enters DiT. The newest
  CUDA debug slice shows that audio event 0 is exact through DiT velocity,
  normalized/denormalized latent, latent history projection, and PatchEncoder
  embedding. The first non-zero CUDA drift appears at the Qwen2 feedback hidden
  boundary (`feedback_hidden max_abs=9.53674316e-07`) and is then amplified by
  core hidden projection into `appended_projected_hidden max_abs=2.20537186e-06`,
  which becomes the event1 `decode_input_sequence` delta. Event1
  `decode_cfg_sequence`, attention mask, and positions remain exact. Next prompt
  work is to decide whether this should be treated as CUDA backend numerical
  sensitivity in the Qwen2 feedback path or narrowed further inside the
  first-audio feedback fixed-cache decode. Selected Qwen2 feedback cache slices
  now show the drift behaves like CUDA layerwise accumulation rather than cache
  append mis-ordering: layer0 K/V are exact, layer1 current/appended cache begins
  at `llm_cache_key.1 max_abs=4.76837158e-07`, and layer27 reaches
  `llm_cache_key.27 max_abs=1.43051147e-06` before final hidden reports
  `9.53674316e-07`. Add a compact end-to-end prompt fixture for emitted payload
  count, dropped prompt-tail count, final state, and WAV shape/checksum.

- Runtime/debug layering cleanup continued. Production generation and streaming
  session paths no longer call the historical `debug_core_*`,
  `debug_flow_matching_*`, `debug_fm_assemble_*`, `debug_denormalize_latent`,
  or `debug_should_stop_*` helpers directly. These now have private runtime
  names (`core_project_hidden`, `core_project_latent`,
  `flow_matching_time_hiddens`, `fm_assemble_from_projected`,
  `denormalize_latent`, `should_stop_after_current_audio`), while the legacy
  `debug_*` methods remain as private shims for `dots_tts::debug::RuntimeAccess`
  and fixture tools. This preserves behavior but makes the main `generate()`,
  `generate_stream()`, and 1T1A streaming session code read as production
  runtime code instead of fixture code. CPU targeted build passed for
  `dots-tts-cli`, `dots-tts-server`, `dots-tts-vocoder-front-fixture`, and
  `dots-tts-vocoder-full-fixture`.

- AudioVAE/vocoder debug naming cleanup started. The reusable vocoder and
  prompt-audio encoder helpers in `src/runtime/audio_vae.cpp` now use runtime
  names (`run_vocoder_decoder_inputs`, `run_vocoder_conv_pre`,
  `run_vocoder_upsample`, `run_vocoder_amp_block1`,
  `run_vocoder_resblock_stage`, activation-post helpers, `run_vocoder_conv_post`,
  `run_vocoder_final_activation`, and `run_prompt_encoder_*`) instead of
  `_debug` names. The fixture/debug API remains available through
  `src/debug/debug_vocoder_runtime.cpp` and private runtime shims. Prompt
  conditioned generation now calls `prepare_prompt_latents_from_audio()` rather
  than the legacy `debug_prepare_prompt_latents_from_audio()` shim. CPU full
  build passed, and CUDA targeted build passed for `dots-tts-cli`,
  `dots-tts-server`, `dots-tts-vocoder-front-fixture`,
  `dots-tts-vocoder-full-fixture`, and
  `dots-tts-prompt-latents-from-audio-fixture` while preserving existing
  `build/` and `build-cuda/` caches.

- Vocoder debug facade was further separated from the production runtime class.
  The private `DotsTtsRuntime::debug_vocoder_*` declarations were removed from
  `include/dots_tts.h`; `dots_tts::debug::RuntimeAccess` now implements the
  vocoder fixture entrypoints directly in `src/debug/debug_runtime_facades.cpp`
  using internal runtime helpers. The old `src/debug/debug_vocoder_runtime.cpp`
  shim file was deleted and removed from `dots_tts_ggml_cpp_debug`, so the move
  is a cleanup rather than a duplicate-code addition. CPU targeted build and
  CUDA targeted build passed for CLI, server, and vocoder fixtures.

- Prompt/audio debug shims were further removed from the production runtime
  class. `DotsTtsRuntime::debug_prompt_encoder_*`,
  `debug_sample_prompt_latents_from_distribution`,
  `debug_prepare_prompt_latents_from_audio`, and `debug_denormalize_latent`
  were removed from `include/dots_tts.h`; the debug facade now calls
  `denormalize_latent`, `sample_prompt_latents_from_distribution`,
  `prepare_prompt_latents_from_audio`, and the internal `run_prompt_encoder_*`
  helpers directly. `src/runtime/audio_vae.cpp` now has no `debug` references
  in function names or runtime error strings. CPU and CUDA prompt encoder
  fixture targets passed.

- AudioVAE file-size split started after debug cleanup. The standalone vocoder
  utility functions `vocoder_hop_size()` and `run_vocoder_final_activation()`
  were moved from `src/runtime/audio_vae.cpp` into
  `src/runtime/audio_vae_utils.cpp`, which is now part of the production
  `dots_tts_ggml_cpp` target. This is intentionally a small mechanical split:
  the larger batch/streaming decoder owners still share many anonymous-namespace
  graph helpers, so moving those wholesale should happen only after extracting
  shared owner/helper declarations. CPU targeted build and CUDA targeted build
  passed for CLI, server, and vocoder fixtures.

- AudioVAE streaming code was mechanically split out of the large runtime file.
  `create_audio_vae_stream_state()`, `run_audio_vae_stream_step()`,
  `run_audio_vae_stream_flush()`, and their small stream-window helpers now live
  in private `src/runtime/audio_vae_stream.inc`, included only by
  `src/runtime/audio_vae.cpp`. This keeps the existing anonymous-namespace graph
  owners and helper functions private to the same translation unit while making
  the file structure more semantic. `AGENTS.md` now documents that `.inc`
  fragments are allowed only for private same-translation-unit subdivision and
  must not be treated as public headers or standalone CMake sources. CPU and
  CUDA targeted builds passed for CLI, server, streaming session fixture, and
  vocoder full fixture.

- AudioVAE prompt encoder runtime code was mechanically split out as another
  private same-translation-unit fragment. `run_prompt_encoder_pre()`,
  `run_prompt_encoder_stage()`, `run_prompt_encoder_post()`, and
  `run_prompt_encoder_mi_pre_proj()` now live in
  `src/runtime/audio_vae_prompt_encoder.inc`, included only by
  `src/runtime/audio_vae.cpp`. The MI/pre-proj owner construction and shared
  low-level GGML helpers remain in `audio_vae.cpp` for now because they are
  tightly coupled to anonymous-namespace graph helpers. CPU and CUDA targeted
  builds passed for CLI, server, prompt-latents-from-audio,
  prompt-encoder-mi-pre-proj, and vocoder full fixtures. The runtime AudioVAE
  files/segments now have no `debug` string references.

- AudioVAE vocoder stage helpers were split out of the large runtime file.
  `run_vocoder_conv_pre()`, standalone upsample/AMPBlock1/resblock-stage
  helpers, activation-post helpers, and `run_vocoder_conv_post()` now live in
  private `src/runtime/audio_vae_vocoder_stages.inc`, included only by
  `src/runtime/audio_vae.cpp`. This keeps these formal runtime helpers out of
  `src/debug/` while shrinking `audio_vae.cpp` from the previous 2278 lines to
  1839 lines. CPU and CUDA targeted builds passed for `dots-tts-cli`,
  `dots-tts-server`, `dots-tts-vocoder-front-fixture`, and
  `dots-tts-vocoder-full-fixture`.

- The production runtime class-level legacy debug shims were removed. Private
  `DotsTtsRuntime::debug_*` members for Qwen2, PatchEncoder, core projections,
  prompt prefill, latent generation, and streaming schedule were renamed to
  runtime/internal names such as `qwen2_prefill()`,
  `patch_encoder_fixed_cache()`, `prompt_prefill_schedule()`,
  `prefill_and_generate_latent()`, `forced_audio_chain()`,
  `run_streaming_schedule()`, and
  `run_prompt_prefilled_streaming_schedule()`. The developer API in
  `dots_tts::debug::RuntimeAccess` still exposes debug-named fixture entrypoints,
  but it now calls these runtime/internal helpers or graph-level debug runners
  directly instead of relying on `DotsTtsRuntime::debug_*` methods. Product
  `apps/` remain free of `debug_` and `/debug`. CPU full build passed, and CUDA
  targeted build passed for `dots_tts_ggml_cpp`, `dots_tts_ggml_cpp_debug`,
  `dots-tts-cli`, and `dots-tts-server`. The remaining public-header cleanup is
  to move or rename the historical `*DebugOutput` struct types that are still
  used by runtime internals and fixture traces.

- Public runtime trace/state type names were normalized. The historical
  `*DebugOutput` / `*DebugInput` names in `include/dots_tts.h` were renamed to
  runtime names such as `Qwen2PrefillOutput`, `PatchEncoderFixedCacheOutput`,
  `FmAssemblyInput`, `FmAssemblyOutput`, `DiTSolverOutput`,
  `ScheduledLatentOutput`, and `StreamingScheduleOutput`. To preserve existing
  fixture source compatibility, `include/dots_tts_debug.h` now provides
  developer-only `using ...DebugOutput = ...Output` aliases. A boundary scan for
  `DebugOutput`, `DebugInput`, `debug_`, and `/debug` is now clean across
  `include/dots_tts.h`, `apps/dots_tts_cli.cpp`, and
  `apps/dots_tts_server.cpp`. CPU full build passed, and CUDA targeted build
  passed for `dots_tts_ggml_cpp`, `dots_tts_ggml_cpp_debug`, `dots-tts-cli`,
  and `dots-tts-server`.

- Full CLI generation was checked with a real prompt WAV and Chinese text:
  prompt `/root/code/ggbond/models/可哪怕位于堂堂超一品官职,在十二郡一言九鼎的大柱国口干舌燥了,这少年还是没什么反应.wav`
  and text `减脂总失败？因为这4个错误你一直在犯！运动学博士的深度解析`.
  The first CUDA run initialized GGML CUDA and loaded weights, but runtime
  behavior showed one hot CPU core and low GPU utilization because the
  generation path still performed host-driven per-token/per-patch scheduling
  with many small GGML graphs and tensor readbacks. CUDA generation is no
  longer guarded off after the backend contract and fusion work below; it now
  runs on checked CUDA buffers, but further owner/session-level work is still
  needed before long prompts are production-fast.

- CUDA backend contract enforcement was added. `DotsTtsLoadedModel` now records
  `RuntimeOptions`; GGUF weight buffers, temporary graph buffers, and persistent
  graph-owner buffer types are allocated through checked helpers that reject
  host buffers when `backend=cuda` is requested. This prevents silent CPU/host
  fallback at the GGML buffer level while preserving explicit CPU execution.
  After this change a minimal CUDA CLI probe (`--text 测试 --max-audio-tokens 1
  --steps 1`) completes and writes a WAV. New trace points show the current
  performance bottlenecks on CUDA: Qwen2 prefill about 15s, audio feedback
  (PatchEncoder + Qwen2 decode) about 11s, DiT solver below 1s for one step, and
  vocoder about 14s. Conclusion: tensors are now forced onto the requested CUDA
  backend, but Qwen2/PatchEncoder decode and vocoder still need persistent
  owner/session-level fusion to reduce graph rebuilds and host-device
  readbacks.

- Qwen2 prefill was fused from a per-layer host loop into a single GGML graph.
  The new graph keeps all 28 LLM blocks on the selected backend, then reads back
  final hidden/logits and layer K/V caches once. On the minimal CUDA probe
  (`--text 测试 --max-audio-tokens 1 --steps 1`) `generation.qwen2_prefill`
  dropped from about 15s to roughly 6-9s depending on run. Additional trace
  points split `audio_feedback` into `patch_encoder_feedback` and
  `qwen2_audio_feedback`; the same probe now shows PatchEncoder feedback around
  4.9s and Qwen2 audio feedback around 6.5s. Next optimization target is Qwen2
  fixed-cache decode fusion, followed by PatchEncoder fixed-cache fusion and
  vocoder stage/stream owner work.

- Qwen2 fixed-cache decode was fused from per-layer graphs into a single
  backend graph for all 28 layers. The graph uploads the single-step hidden
  input, position, attention mask, and padded per-layer cache tensors once,
  computes final hidden/logits plus all current K/V slices on the selected
  backend, and reads back only those outputs. On the minimal CUDA probe,
  `generation.qwen2_audio_feedback` dropped from about 6.5s to about 1.3s.

- PatchEncoder fixed-cache decode was fused in the same direction. The runtime
  wrapper now builds one graph covering causal downsample, all 24 fixed-cache
  PatchEncoder blocks, output projection, new conv tail, and current K/V slices.
  On the minimal CUDA probe, `generation.patch_encoder_feedback` dropped from
  about 4.8s to about 1.0s, and the combined `generation.audio_feedback` stage
  dropped from about 6.1s to about 2.1s after Qwen2 fixed-cache fusion.

- Generated-latent vocoder decode now has a fused decoder-window owner for the
  production cache path. The owner keeps conv_pre, all six upsample/resblock
  stages, activation_post, conv_post, and final activation inside one persistent
  GGML graph for a fixed decoder-window frame count, so CUDA no longer reads
  each stage output back to host before uploading it into the next stage. On the
  minimal CUDA probe, the trace changed from six
  `vocoder.upsample_resblock_stage*` host-separated stages totaling about
  13.2s to one `vocoder.window_fused` stage of about 9.5s, with
  `vocoder.total` about 9.6s. The old per-stage owners remain available for
  uncached/debug paths.

- Latest CUDA minimal probe with checked backend buffers and fused Qwen2
  prefill, Qwen2 fixed-cache, PatchEncoder fixed-cache, and vocoder window:
  `generation.qwen2_prefill=4.62s`, `generation.dit_solver=0.40s`,
  `generation.patch_encoder_feedback=0.83s`,
  `generation.qwen2_audio_feedback=0.72s`,
  `generation.audio_feedback=1.54s`, `vocoder.window_fused=9.47s`, and
  `vocoder.total=9.56s`. CPU and CUDA targeted builds for `dots-tts-cli` pass
  with `--parallel 8`. Remaining performance work should focus on Qwen2 prefill
  persistent owner/cache reuse and fused vocoder graph latency/memory tuning.

- Qwen2 prefill now has a runtime-level persistent owner cache keyed by backend
  and prefix `seq_len`. Product `qwen2_prefill()` and
  `qwen2_prefill_from_inputs_embeds()` route through this cache, while the
  fixture/debug graph function remains available for parity tools. The trace is
  split into `generation.qwen2_prefill_owner_build` and
  `generation.qwen2_prefill_owner_run` so graph/allocr construction is visible
  separately from compute/readback. On a CUDA server process, two identical
  `/v1/audio/speech` requests with `input=测试`, `max_audio_tokens=1`, and
  `steps=1` measured about `17.1s` for the first request and `11.1s` for the
  second. The second request reused the Qwen2 prefill owner:
  `qwen2_prefill_owner_run=0.031s` and total
  `generation.qwen2_prefill=0.040s`. The same second request reused vocoder
  owners as well: `vocoder.decoder_input=0.0035s`,
  `vocoder.window_fused=7.60s`, and `vocoder.total=7.61s`.

- Qwen2 and PatchEncoder host-side decode states now reserve their full
  `max_seq_len` K/V vector capacity when created. This avoids repeated host
  vector reallocations while preserving the current host-visible state contract.
  It does not yet make the K/V cache device-resident; each fixed-cache step
  still uploads padded past K/V tensors and reads current K/V slices back. The
  next large CUDA utilization step is a device-resident decode-cache owner for
  Qwen2 and PatchEncoder, which will require a runtime-only state contract
  separate from the public/debug host-vector state.

- The CLI now defaults to the streaming vocoder entrypoint:
  `runtime.generate_stream()` collects emitted `AudioChunk` samples and writes a
  normal `wav`, `mp3`, or `pcm` output file. `--stream` keeps this default and
  `--batch` selects the legacy `runtime.generate()` batch-vocoder path. This
  avoids forcing every CLI run through the batch `vocoder.window_fused` final
  decode contract. However, CUDA prompt-conditioned tests show the underlying
  vocoder window graph is still the practical blocker: an 8-token prompt-audio
  run enters `vocoder_stream.decoder_input`, then stalls inside the downstream
  vocoder window decode; forcing the old per-stage fallback made CUDA worse
  (`vocoder.upsample_resblock_stage1` took about 31s for one stream step), so
  that fallback was not kept. Conclusion: the CLI entrypoint is now correctly
  wired to streaming output, but full CUDA synthesis still needs a real BigVGAN
  CUDA graph/operator fix rather than another wrapper change.

- CUDA vocoder utilization was checked directly with `nvidia-smi` during a
  prompt-conditioned one-token CLI run. While the process appeared as one hot
  CPU thread, the GPU reported `100%` utilization, about `10.7 GiB` VRAM in use,
  and about `97-98W` power draw during the vocoder step. This means the current
  bottleneck is not silent CPU fallback: CUDA kernels are running, but the
  BigVGAN/vocoder graph shape is too heavy or launches very long kernels for
  the activation/upsample/resblock path. A trial replacement of activation
  downsample's diagonal-kernel pseudo-depthwise convolution with
  `ggml_conv_2d_dw_direct` compiled but regressed runtime and was reverted.
  Next vocoder CUDA work should use isolated stage/activation microbenchmarks
  and parity fixtures before changing the production path.

- 2026-06-14: Added a dev-only `dots-tts-vocoder-bench` target for isolated
  CUDA/CPU vocoder timing. The first CUDA runs showed that fixture/debug facade
  calls include owner construction time (`decoder_inputs` looked like about
  10s when measured that way), while the production streaming path with cached
  owner runs decoder input in about 5ms. The true production hotspot is the
  downstream `vocoder.window_fused` BigVGAN graph. For `frames=4`, the full
  CUDA decoder measured about 11.46s, with resblock stages dominating the
  component timings (`resblock_stage2` to `resblock_stage5` around 3s each in
  the component bench).

- 2026-06-14: Improved the streaming vocoder path for short/early windows.
  `run_audio_vae_stream_step()` now decodes only the currently valid rolling
  decoder-window prefix instead of always decoding the full left-context window,
  and `run_audio_vae_stream_flush()` reuses the most recent audio window when
  flush only needs to emit samples held back by lookahead. A prompt-conditioned
  CUDA one-token CLI run now completes and writes a valid 48 kHz mono WAV:
  `vocoder_stream.decoder_input=0.0049s`, `vocoder.window_fused=9.50s`,
  `vocoder_stream.step=9.58s`, and `vocoder_stream.flush=0.000005s`. Before
  this change the same one-token stream repeated the window vocoder during
  flush, adding another roughly 7.6s.

- The same CUDA prompt-conditioned CLI command with `max_audio_tokens=4` and
  `steps=1` shows why longer synthesis is still not production-ready: the first
  streaming vocoder window took about 9.48s, the second 31.89s, and the third
  68.79s before the probe was stopped to avoid occupying the GPU. This confirms
  correct CUDA execution but also shows the current streaming implementation is
  still re-decoding a growing BigVGAN window each step. The next required
  performance fix is a true incremental/stable-region vocoder stream path that
  avoids recomputing the whole rolling window for every emitted patch.

- Added an explicit `GenerationConfig::fast_stream_patch_vocoder` flag and CLI
  `--fast-stream-patch-vocoder` escape hatch. This mode keeps the streaming
  latent/LSTM decoder-input state but decodes each generated patch as an
  independent 4-frame vocoder window, so CUDA vocoder work stays constant per
  patch instead of growing with the rolling window. It is a performance/smoke
  mode, not a parity replacement for the context-preserving stream vocoder. With
  the requested prompt audio and text, `max_audio_tokens=4 --steps=1` produced a
  valid 61 KiB WAV, and `max_audio_tokens=16 --steps=1` produced a valid 241 KiB
  WAV. The 16-token run kept `vocoder.window_fused` around 7.6s per patch after
  the first patch and completed without the 9/32/69s window-growth regression.
  CUDA and CPU `dots-tts-cli` targets build with `--parallel 8`.

- GPU utilization diagnostics should use CUDA-aware counters such as
  `nvidia-smi dmon -s pucm`, not only the Windows Task Manager 3D/Copy graphs.
  During the CUDA vocoder step, `dmon` showed SM utilization reaching 99-100%
  with low memory-controller utilization, even when Windows categorized the
  activity under Copy/3D. That said, the runtime still performs too many
  host-visible tensor transfers at module boundaries. A small cleanup removed a
  no-op 2-D layout copy and avoids per-frame latent temporary vectors in the
  vocoder decoder-input loop, but the larger fix remains device-resident
  Qwen2/PatchEncoder/vocoder state and a proper incremental BigVGAN stream.

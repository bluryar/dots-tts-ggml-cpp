# dots-tts-ggml-cpp Roadmap

## Milestone 0: Standalone Skeleton

- Create the CMake project, public C++ API, CLI, docs, and smoke script.
- Load GGUF metadata and tensor inventory with GGML.
- Vendor GGML `v0.14.0` and tokenizers.cpp for the HuggingFace tokenizer JSON
  boundary.
- Add the shared CLI/server schedule construction path and a simple HTTP server.
- Keep `vendor/ggml` required for release builds, with explicit workbench
  fallback for local development only.

## Milestone 1: Runtime Metadata And Token Schedule

- Read all graph-construction metadata from GGUF.
- Port dots-specific generation schedule host behavior on top of the
  tokenizers.cpp wrapper.
- Validate against `dots-tts-ggml-py` schedule fixtures.
- Build tensor inventory and required-tensor checks for the first Qwen2 graph
  slice.

## Milestone 2: Qwen2 Fixed-Cache Decode

- Port token embedding as the first executable graph slice.
- Port final RMSNorm and tied LM-head logits as the second executable graph
  slice, preserving the Python `Qwen2LogitsGraph` operator order.
- Add Python fixture-driven C++ parity checks for the tied LM head before the
  full block stack is ported.
- Validate Qwen2 block tensor registry and GGML-order shapes from the real GGUF
  before executing the first block graph.
- Port and validate Qwen2 prefill block0 against the existing
  `qwen2_prefill_f32` fixture, then generalize the same graph helper by block
  index and validate at least block1 before all-layer prefill and cache modes.
- Extend the fixture checker to validate selected layers such as first, second,
  and last block, with an `all` mode available for manual full-layer sweeps.
- Port full layerwise Qwen2 prefix prefill and validate inputs_embeds,
  final_hidden, logits, and selected layer K/V tensors against
  `qwen2_prefill_f32`.
- Port a first Qwen2 fixed-cache block0 slice with padded K/V and additive
  masks, then validate current K/V for multiple scheduler feedback steps
  against `scheduler_chain_f32`.
- Port the full layerwise fixed-cache decode owner from Python
  `runtime/bridge.py`, preserving per-layer hidden-state flow, cache append
  order, final RMSNorm, tied logits, and GGML-order shapes.
- Compare fixed-cache final hidden, logits, and selected per-layer K/V/cache
  tensors against Qwen2 scheduler-chain and scheduler-interleave fixtures,
  including interleaved audio feedback and text-token cached decode events
  chained through C++ cache state.
- Expose the Qwen2 cache state flow and a small scheduler-state facade as
  reusable runtime API before wiring the higher-level scheduler.
- Add a CLI/server-facing smoke surface for the validated Qwen2 scheduler-state
  event flow while DiT/PatchEncoder generation remains in progress.
- Promote the fixed-cache debug path to persistent graph/allocr ownership so
  runtime decode no longer rebuilds each block graph per step.

## Milestone 3: PatchEncoder Feedback

- Port downsample, fixed-cache PatchEncoder blocks, output projection, conv
  tail state, and PatchEncoder-to-Qwen2 feedback. Downsample and selected
  fixed-cache blocks are already validated against `bridge_patch_qwen2_f32`;
  the full fixed-cache decode owner and output projection are also validated.
  PatchEncoder feedback is now connected to the Qwen2 fixed-cache runtime path,
  and the C++ PatchEncoder decode state now owns conv-tail/K/V mutation across
  consecutive audio patches in chain-state parity checks.
- Compare against PatchEncoder bridge and scheduler-chain fixtures.
- Expose the combined text/audio event flow through a reusable generation
  scheduler debug facade that owns both Qwen2 and PatchEncoder state machines.
- Port the EOS predictor and schedule-driven streaming stop policy once the
  scheduler feedback loop is stable. The EOS predictor graph itself is now
  ported and validated against `eos_predictor_f32`; the streaming interleave
  loop is also validated against `scheduler_interleave_f32`, including
  audio/text event order, EOS stop timing, feedback decode, and cache mutation.

## Milestone 4: DiT Latent Solver

- Port graph-independent host contracts first: latent stats, latent
  denormalization, FM timestep sinusoidal rows, latent buffers, FM sequence
  assembly metadata, and CFG/Euler loop shapes. Latent stats, denormalization,
  timestep rows, FM sequence assembly, and core hidden/latent/coordinate
  projections are now covered by C++ parity tools. The first executable DiT
  graph slices, time embedding MLP, input layer, and final output layer, are
  also covered against the existing `dit_f32` fixture. The first DiT block
  graph slice is covered for selected blocks 0, 1, and 17. A first single-graph
  full-velocity debug path now runs time/input/all-blocks/final through an
  internal `ggml_gallocr` owner against the same fixture, and its graph
  signature now carries the Python optional additive mask/global-condition
  inputs. The first fixed-step Euler latent solver is now covered against
  Python/Torch `dit_solver_f32`, including per-step CFG velocity, `z_after`,
  coordinate projection, and final `z`. Scheduler-level one-patch latent prefix
  parity is now exposed through a reusable C++ runtime/debug entry,
  `debug_prefill_and_generate_latent()`, and validated against
  `scheduler_latent_f32` with a dedicated dev tool. This path chains Qwen2
  prefill, FM assembly, masked DiT solver, latent denormalization,
  PatchEncoder decode, and Qwen2 feedback in one runtime call. The next
  scheduler step, `debug_forced_audio_chain()`, now mirrors Python
  `run_forced_audio_chain()` for deterministic two-patch state mutation against
  `scheduler_chain_f32`, including accumulated FM history and PatchEncoder/Qwen2
  cache growth across consecutive audio spans. The schedule-driven streaming
  debug path now mirrors Python interleave execution over `audio, text, audio`
  events. `DotsTtsRuntime::generate()` now promotes that validated path into
  the shared CLI/server runtime with seeded latent-noise construction, EOS
  stopping, denormalized latent payload handoff, and the first generated-latent
  waveform return path. The runtime can initialize either the CPU backend with
  4-thread default execution or the CUDA backend when built with
  `GGML_CUDA=ON`; CUDA smoke now exercises the same generate path through the
  waveform handoff.
- Port coordinate/hidden/latent projections, FM sequence assembly, DiT velocity
  graph owner, CFG composition, additive masks, and fixed-step Euler updates.
- Move on to waveform decode using the generated latent payload now carried by
  `LatentGenerationInfo`.

## Milestone 5: AudioVAE, BigVGAN, And Prompt Conditioning

- Port generated-latent AudioVAE/BigVGAN waveform decode. The first runtime
  handoff now consumes generated denormalized latent patches, validates the
  vocoder GGUF tensor inventory, and returns WAV-capable `Audio`. The first
  real front-half vocoder slices, decoder input step and `decoder.conv_pre`,
  are now ported and parity checked against Python/Torch. The upsampler stages,
  activation-post upsample/SnakeBeta/downsample, `decoder.conv_post`, and final
  activation are also parity checked and wired into `generate()`. AMPBlock1
  resblocks and per-stage resblock averaging are now ported and inserted after
  each upsampler stage, with all stages covered for first-block/stage-average
  parity and the final stage covered for its last block. Full fixed-latent
  waveform parity is now covered against the Torch bridge for one-patch and
  two-patch CPU inputs, and CUDA strict parity is validated with
  `NVIDIA_TF32_OVERRIDE=0`. The activation-post/conv-post tail is now fused
  into a persistent `ggml_gallocr` owner in the runtime path, and each
  `upsample -> resblock_stage` stage is also fused into its own persistent
  owner. The decoder-input stream step is also owner-backed and reused across
  generated frames, and `decoder.conv_pre` is now owner-backed through the same
  debug/runtime implementation. `RuntimeOptions.trace` now reports vocoder
  total, decoder-input, `conv_pre`, stage-owner, and tail-owner timings, with
  CLI/server `--trace` flags for direct profiling. `DotsTtsRuntime` now also
  owns a runtime/session vocoder decode cache keyed by backend and fixed GGML
  graph shapes so repeated generations can reuse decoder-input, `conv_pre`,
  stage, and tail owners. The next performance work is to use those timings to
  decide whether DiT velocity owners, PatchEncoder feedback, or host/device
  transfers should receive similar session-scope caching.
- Port prompt WAV/resample/fbank, prompt AudioVAE latent extraction, CAMPPlus
  xvector, and xvec global condition. The first host frontend slice is now
  implemented in C++: RIFF/WAVE PCM decode, mono mix, `trim_top_db`, linear
  resample, Kaldi/HTK mel filterbanks, Povey windowing, and speaker fbank
  source-order `(frames, 80)` extraction. The current C++ fbank parity checker
  compares against Python `runtime/speaker_features.py`; mono/resample is exact
  and fbank max_abs is about `8.5e-4` with the built-in deterministic FFT. Core
  xvec projection is also implemented from Python `CoreXVectorProjectionGraph`
  and validates exactly against Python `project_xvector_ggml()` on CPU/CUDA.
  CAMPPlus speaker encoding has started from the Python graph boundary, not a
  redesigned architecture: `CampPlusFcmConv1BnReluGraph` is ported as the first
  GGML-order slice `(80, frames, 1, 1) -> (80, frames, 32, 1)` with folded BN
  and CPU/CUDA parity against the Python no-Torch oracle. The full
  `CampPlusFcmHeadGraph` is also ported through the residual FCM stack to
  `(10, frames, 32, 1)`, and `CampPlusTdnnGraph` is ported as
  `(frames, 320, 1) -> (ceil(frames/2), 128, 1)`. The first fused short
  `CampPlusCamDenseLayerShortGraph` slice is now ported for
  `model.xvector.block1.tdnnd1`, including the short-prompt context gate and
  dense concat. The first 12-layer short CAMDense block path is also ported
  for `model.xvector.block1`, growing `(frames, 128)` to `(frames, 512)` by
  reusing the validated fused layer graph. TransitLayer and the
  out-nonlinear/StatsPool/Dense xvector tail are now ported as separate
  verified boundaries. The full CAMPPlus runtime path now chains FCM head,
  TDNN, all CAMDense block/transit stages, and StatsPool/Dense into a
  `fbank -> 512-d xvector` speaker embedding, with CPU/CUDA parity against
  Python `extract_speaker_xvector_ggml()` and Core xvector projection shape
  validation. The projected speaker condition is now fed into DiT generation
  from `GenerationParams::prompt_audio_path` and `speaker_scale`, so CLI/server
  prompt-audio requests can condition the generated latent path. The Python
  long-prompt CAMDense fallback is also ported for frame counts above 100 and
  validated on CPU/CUDA full xvector parity, so arbitrary-length prompt speaker
  conditioning can proceed through CLI/server. The prompt latent sampling tail
  contract is also ported and parity checked: source-order distribution plus
  explicit noise now produces sampled prompt latents and normalized prompt
  patches with the same tail-drop and latent-stats semantics as Python.
  The AudioVAE encoder distribution path now covers the encoder pre
  Conv1d_S/leaky-ReLU slice, all encoder stage graphs, encoder post Conv1d_S,
  and the MI/pre-proj streaming LSTM tail. Post and MI/pre-proj are validated
  exactly on CPU/CUDA against Python `AudioVAEEncoderPostGraph` and
  `AudioVAEEncoderMiPreProjStepGraph`. The runtime now exposes the full
  prompt-audio helper from waveform loading/padding through sampled prompt
  latents/patches, with real-WAV CPU/CUDA distribution parity at `max_abs=0`.
  Scheduler prompt prefill now mirrors Python `init_prompt_chain()` as a debug
  boundary: prompt latents initialize PatchEncoder state, prompt patch
  embeddings replace Qwen2 audio-placeholder rows, and Qwen2 prefill runs from
  inputs_embeds with CPU/CUDA parity for a one-patch prompt prefix. Prompt
  prefilled streaming is now connected to `generate()`, including schedule
  expansion for prompt spans/regenerated tail and payload dropping before
  vocoder decode. Full prompt-streaming latent parity now matches Python
  `run_prompt_free_streaming_schedule()` for emitted payload, dropped
  regenerated-tail count, final state progression, and payload latent values.
  The HTTP server path now also has prompt-conditioned `/v1/audio/speech`
  smoke coverage returning a valid 48 kHz mono WAV. CUDA prompt-conditioned
  CLI smoke also writes a valid 48 kHz mono WAV from the existing
  `build-cuda` cache. The CUDA prompt-streaming fixture matches
  emitted/payload/drop counts and final state. With exact FM sequence length,
  backend-tolerant payload latent parity is `max_abs=0.00883388519`. Debug
  slices now localize strict CUDA drift to DiT velocity on audio event 1:
  event 0 is exact through velocity/latent/feedback, while event 1 enters DiT
  with decode input `max_abs=2.20537186e-06` and first velocity
  `max_abs=0.0019094944`. Splitting CFG branches shows the drift is isolated
  to the conditioned branch (`velocity_c0 max_abs=0.0009547472`) while the
  unconditioned branch is exact (`velocity_u0 max_abs=0`), and CFG doubles that
  delta. Standalone C++ CUDA DiT branch fixtures are now exact against Python
  CUDA for the same Python conditioned input through time embedding, input
  layer, block0, block1, block17, and final layer, including additive mask use.
  The prompt streaming fixture now dumps the actual C++ runtime branch inputs
  as `conditioned_sequence0.f32`, `unconditioned_sequence0.f32`, and
  `z_projected0.f32`, so this can be checked without reconstructing hidden
  state from chat notes. Feeding the C++-dumped audio1 conditioned input through
  those standalone branch fixtures now matches the C++ full velocity owner
  exactly through final latent tail and `velocity_c0` (`max_abs=0`). The
  remaining CUDA strict prompt drift is upstream of DiT owner execution, in the
  small state/input delta before audio event 1 enters DiT. The latest debug
  slices show audio event 0 is exact through DiT velocity,
  normalized/denormalized latent, latent history projection, and PatchEncoder
  embedding. The first non-zero CUDA drift appears at Qwen2 feedback hidden
  (`max_abs=9.53674316e-07`) and is amplified by core hidden projection into
  `appended_projected_hidden max_abs=2.20537186e-06`, while event1
  `decode_cfg_sequence`, mask, and positions stay exact. Next prompt work is to
  decide whether this should be treated as CUDA backend numerical sensitivity in
  the Qwen2 feedback path or narrowed further inside first-audio fixed-cache
  feedback decode. Selected cache slices point to layerwise CUDA accumulation:
  layer0 K/V exact, layer1 key `max_abs=4.76837158e-07`, and layer27 key
  `max_abs=1.43051147e-06` before final hidden reaches `9.53674316e-07`.
  Then add a compact end-to-end prompt fixture for payload/drop/state/WAV
  checksum.
- Compare against no-Torch prompt and waveform smokes from the Python project.

## Milestone 6: External Streaming Synthesis

- A first public streaming API now exists: `DotsTtsRuntime::generate_stream()`
  emits audio chunks through a callback, and `/v1/audio/speech` supports
  OpenAI-compatible `stream=true` for `response_format=mp3` using HTTP chunked
  transfer. The endpoint also accepts `model`, `input`, `voice`, and
  `response_format`, plus existing dots-specific prompt/generation controls.
- The vocoder stream path now uses the official Torch-style design:
  `init_stream_state()`, per-patch decoder-input LSTM state, rolling decoder
  window, lookahead-aware stable sample slicing, and `stream_flush()`. This
  replaces the earlier prefix-delta vocoder implementation.
- The callback boundary has moved upstream into the schedule-driven latent loop:
  each payload latent patch is handed to the vocoder stream immediately after it
  is solved and the Qwen2/PatchEncoder state has been updated.
- Add true streaming WAV/PCM once there is a container strategy. MP3 streaming
  is simpler because Shine emits frame bytes; WAV is currently kept as a
  complete response to avoid invalid repeated RIFF headers.
- A first `DotsTtsStreamingSession` / 1T1A API equivalent to the official
  `DoubleStreamingSession.push_text_token()` path is now implemented for C++
  embedders.
- The server now has a first token/session streaming protocol:
  `POST /v1/audio/stream-session` accepts `input`/`text` or explicit
  `token_ids`, pushes them through `DotsTtsStreamingSession`, and streams MP3
  chunks over HTTP chunked transfer.
- A WebSocket transport is now available at `/v1/audio/stream-session/ws` for
  truly interactive token push. JSON text frames carry token/control messages;
  binary frames carry MP3 audio chunks.
- Streaming MP3 now uses a persistent Shine encoder per request/session, so
  chunks are encoded as one continuous MP3 stream and only flushed once at the
  end.
- Raw PCM chunk output is now available as `response_format=pcm` across the
  streaming server paths, using raw signed 16-bit little-endian mono samples at
  the model sample rate.
- Next, add a dedicated parity fixture against upstream
  `runtime_double_streaming.py` traces and continue reducing session graph
  rebuild/copy overhead.
- Keep the non-streaming `generate()` path as the deterministic parity baseline.

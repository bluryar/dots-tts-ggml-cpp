# dots-tts-ggml-cpp Vision

## Goal

Move the validated `dots-tts-ggml-py` runtime contracts into a standalone
C++/GGML inference engine for `rednote-hilab/dots.tts`.

The runtime treats dots.tts as a compound model:

- Qwen2 LLM autoregressive text/audio-span generation.
- PatchEncoder decode for generated latent patches back into LLM embeddings.
- DiT flow-matching velocity field for latent patch synthesis.
- BigVGAN AudioVAE vocoder for waveform decode and prompt latent extraction.
- CAMPPlus speaker encoder for prompt speaker conditioning.

## Non-Goals

- This project is not a general TTS library.
- This project must not depend on Python, Torch, torchaudio, NumPy, ggbond
  Python bindings, or llama.cpp runtime code for inference.
- The first C++ milestone is not a quantization pass.
- The first C++ milestone does not promise waveform generation; it establishes
  the standalone load/build/runtime boundary.

## Shape Policy

All graph-facing shape discussion is in GGML order `(ne0, ne1, ne2, ne3)`.
Source-order or host C-order views must be labeled explicitly.

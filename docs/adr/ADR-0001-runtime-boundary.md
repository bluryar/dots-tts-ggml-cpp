# ADR-0001: Runtime Boundary

## Status

Accepted

## Context

`dots-tts-ggml-py` has staged GGML contracts for Qwen2, PatchEncoder, DiT,
AudioVAE/BigVGAN, CAMPPlus, prompt fbank preprocessing, and end-to-end
no-Torch runtime smoke tests. Porting the full stack to C++ in one edit would
hide correctness and lifetime problems.

## Decision

`dots-tts-ggml-cpp` starts as a standalone C++/GGML runtime project with a
buildable API, CLI, GGUF load smoke, and documentation. It will port execution
milestones in the same order as the validated Python runtime contracts:
metadata/token scheduling, Qwen2, PatchEncoder, DiT, AudioVAE/BigVGAN, then
prompt conditioning.

The project owns C++ inference code only. Python staging remains the fixture
and spec source until parity is reached.

## Consequences

- C++ graph builders must read architecture fields from GGUF metadata.
- Shape and tensor documentation stays in GGML order first.
- Release builds use vendored `ggml`; workbench fallback is an explicit local
  development option.
- Generation is intentionally unavailable until graph milestones are ported and
  verified.

# AGENTS.md

## Mission

`dots-tts-ggml-cpp` is the standalone C++/GGML runtime target for
`rednote-hilab/dots.tts`. It may use `dots-tts-ggml-py` as a fixture and spec
source during development, but inference must not depend on Python, Torch,
torchaudio, NumPy, ggbond Python bindings, or llama.cpp runtime code.

## Working Rules

- Keep graph code aligned with upstream GGML C/C++ APIs.
- Preserve GGUF tensor names, component labels, and operand order from the
  Python staging project.
- Document graph-facing shapes in GGML order first: `(ne0, ne1, ne2, ne3)`.
- Do not add Torch/numpy-style aliases, hidden dimension reversals, or
  Pythonic operator sugar.
- Read architecture from GGUF metadata instead of hardcoding checkpoint sizes.
- Treat `dots-tts-ggml-py` as the reference implementation and fixture source
  until this runtime reaches parity.

## Source Layout

Keep files in semantic directories. Do not place every new C++ file directly
under `src/`.

- `include/`: public installed C++ API only. Keep this stable and runtime-facing.
  Production consumers should include `dots_tts.h`. Developer-only parity or
  migration code should include `dots_tts_debug.h`.
- `src/runtime/`: library implementation for `dots_tts_ggml_cpp`. This is where
  GGUF loading, tokenizer/schedule integration, graph builders, runtime
  helpers, audio helpers, and component implementations live. Files here must
  be usable by CLI and server without depending on dev-only fixture tools.
- `src/debug/`: developer-only parity/debug facade code. Debug APIs may call
  runtime graph helpers, but production runtime code must not depend on this
  directory.
- `apps/`: product executables that expose runtime behavior, currently
  `dots-tts-cli` and `dots-tts-server`. Do not add debug-only flags or
  endpoints here; put those in `tools/dev/` or a dev-only app linked against
  `dots_tts_ggml_cpp_debug`.
- `tools/dev/`: developer-only C++ tools for fixture parity, graph diagnostics,
  one-off debug runners, and migration aids. These may be built by default for
  local verification, but they are not runtime library code and should not be
  installed as product binaries.
- `scripts/dev/`: shell/Python verification drivers that call built binaries,
  compare against `dots-tts-ggml-py` fixtures, or orchestrate smoke tests.
- `docs/`: project state, specs, ADRs, and roadmap.
- `vendor/`: vendored third-party C/C++ dependencies only.

When adding a new graph slice, put reusable graph/runtime code in
`src/runtime/`, product entrypoints in `apps/`, and parity/debug entrypoints in
`tools/dev/` plus `scripts/dev/`. If a dev tool needs logic that will eventually
be part of inference, move that logic into `src/runtime/` first and keep the dev
tool as a thin adapter.

Runtime/debug target boundary:

- `dots_tts_ggml_cpp` is the production library. It must build the CLI/server
  runtime path without linking fixture-only code.
- `dots_tts_ggml_cpp_debug` is the developer-only parity/debug target enabled by
  `DOTS_TTS_BUILD_DEV_TOOLS`. Fixture tools must link this target instead of the
  production library directly.
- Do not add new `debug_*` public methods or fixture-only structs to
  `dots_tts.h`. Add them to `dots_tts_debug.h` and implement them under
  `src/debug/`.
- If production generation temporarily needs a helper with a historical
  `debug_*` name, rename it to a runtime verb such as `run_*`, `consume_*`, or
  `project_*` while moving it into the runtime/internal layer. Reserve
  `debug_*` for fixture/parity surfaces.

## Dependencies

- `vendor/ggml` is the intended standalone GGML source.
- A root workbench `vendor/ggml` fallback is allowed only through explicit local
  development opt-in: `-DDOTS_TTS_ALLOW_WORKBENCH_GGML_FALLBACK=ON`.
- Small C++ dependencies are allowed only for runtime-adjacent needs such as
  JSON, WAV/audio decode, FFT/STFT, and deterministic fbank helpers.
- Do not add frontend/G2P dependencies unless dots.tts C++ prompt/text behavior
  later proves it needs them.

## Verification

- Build from this project with CMake.
- Do not delete `build/` or `build-cuda/` by default. Keep these directories as
  reusable CMake/Ninja caches, especially `build-cuda/`, because compiling the
  GGML CUDA backend takes a long time. Remove or recreate them only when there
  is a concrete cache problem, stale CMake configuration, upstream GGML API
  drift, or an explicit user request.
- First milestone verification is schema/load smoke.
- Numerical milestones must compare against fixtures exported by
  `projects/dots-tts-ggml-py`.

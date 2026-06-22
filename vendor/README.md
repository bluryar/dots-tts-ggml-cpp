# Vendor Dependencies

This project vendors the small runtime dependencies used by the C++ scaffold:

- `ggml`: standalone GGML source, updated here to `v0.14.0`.
- `tokenizers.cpp`: C++ inference runtime for HuggingFace tokenizer JSON.
- `miniaudio`: WAV/audio decode and encode support.
- `nlohmann/json`: JSON metadata and future request/config surfaces.
- `httplib`: optional future local HTTP server surface.
- `shine`: optional future MP3 encoding support.

Release-style builds use `vendor/ggml` by default. During local ggbond
workbench development, configure with:

```bash
-DDOTS_TTS_ALLOW_WORKBENCH_GGML_FALLBACK=ON
```

to use the root workbench `../../vendor/ggml` if the project-local GGML vendor
is temporarily unavailable.

`tokenizers.cpp` expects a static ICU4C install under
`vendor/tokenizers.cpp/third_party/icu4c-install`. In local workbench builds,
this project may reuse the existing MinerU ICU install when
`-DDOTS_TTS_ALLOW_WORKBENCH_TOKENIZERS_ICU_FALLBACK=ON` is set.

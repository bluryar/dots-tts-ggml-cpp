#!/usr/bin/env python3
# /// script
# dependencies = ["numpy", "pydantic", "safetensors"]
# ///
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path("/root/code/ggbond")
PY_PROJECT = REPO_ROOT / "projects/dots-tts-ggml-py"
for path in (REPO_ROOT, PY_PROJECT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import ggbond

from dots_tts_ggml_py.graphs import AudioVAEEncoderPreGraph
from dots_tts_ggml_py.paths import DEFAULT_GGUF_PATH
from dots_tts_ggml_py.runtime.core import DotsTtsRuntime
from dots_tts_ggml_py.runtime.dit import _ggml_flat_to_source_2d


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check dots.tts.cpp prompt AudioVAE encoder pre parity",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", default=str(DEFAULT_GGUF_PATH))
    parser.add_argument("--frames", type=int, default=384)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=60751)
    parser.add_argument("--atol", type=float, default=5e-5)
    parser.add_argument("--rtol", type=float, default=5e-5)
    return parser


def _expected(runtime: DotsTtsRuntime, waveform: np.ndarray) -> np.ndarray:
    frames = int(waveform.shape[0])
    spec = runtime.spec.vocoder
    with AudioVAEEncoderPreGraph.build(runtime.spec, runtime.weights.vocoder, frames=frames) as graph:
        with ggbond.GAllocr(runtime.session.backend) as allocr:
            allocr.reserve(graph.graph.raw)
            allocr.alloc(graph.graph.raw)
            runtime.session.backend.tensor_set(graph.waveform, waveform.reshape(frames, 1))
            runtime.session.backend.compute(graph.graph.raw)
            flat = runtime.session.backend.tensor_get(graph.output)
    out_channels = int(spec.encoder_channels[0])
    out_frames = int(np.asarray(flat).size) // out_channels
    return _ggml_flat_to_source_2d(flat, ne0=out_channels, ne1=out_frames).copy()


def _compare(name: str, actual: np.ndarray, expected: np.ndarray, atol: float, rtol: float) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(f"{name} shape mismatch actual={actual.shape} expected={expected.shape}")
    if not np.all(np.isfinite(actual)):
        raise AssertionError(f"{name} contains non-finite values")
    if not np.allclose(actual, expected, atol=atol, rtol=rtol):
        diff = np.abs(actual - expected)
        index = tuple(int(i) for i in np.unravel_index(int(np.argmax(diff)), diff.shape))
        raise AssertionError(
            f"{name} mismatch max_abs={float(diff.max()):.9g} "
            f"atol={atol:g} rtol={rtol:g} index={index} "
            f"actual={float(actual[index]):.9g} expected={float(expected[index]):.9g}"
        )


def main() -> None:
    args = get_parser().parse_args()
    rng = np.random.default_rng(int(args.seed))
    waveform = np.ascontiguousarray(
        0.1 * rng.standard_normal((int(args.frames),), dtype=np.float32),
        dtype=np.float32,
    )
    with ggbond.Session(str(args.backend), n_threads=int(args.threads), device=int(args.device)) as session:
        runtime = DotsTtsRuntime.from_gguf(session, str(Path(args.model)))
        expected = _expected(runtime, waveform)

    with tempfile.TemporaryDirectory(prefix="dots_tts_prompt_encoder_pre_") as tmp:
        tmp_path = Path(tmp)
        waveform_path = tmp_path / "waveform.f32"
        output_path = tmp_path / "out.f32"
        meta_path = tmp_path / "meta.i64"
        waveform.tofile(waveform_path)
        subprocess.run(
            [
                str(args.binary),
                "--model",
                str(args.model),
                "--waveform",
                str(waveform_path),
                "--frames",
                str(args.frames),
                "--out",
                str(output_path),
                "--meta",
                str(meta_path),
                "--backend",
                str(args.backend),
                "--threads",
                str(args.threads),
                "--device",
                str(args.device),
            ],
            check=True,
        )
        meta = np.fromfile(meta_path, dtype=np.int64)
        if meta.shape != (1,) or int(meta[0]) != int(expected.shape[0]):
            raise AssertionError(f"prompt encoder pre meta mismatch actual={meta} expected_frames={expected.shape[0]}")
        actual = np.fromfile(output_path, dtype=np.float32).reshape(expected.shape)

    _compare("prompt_encoder_pre", actual, expected, float(args.atol), float(args.rtol))
    diff = np.abs(actual - expected)
    print(
        "dots.tts.cpp.parity.prompt_encoder_pre ok "
        f"backend={args.backend} shape={actual.shape} max_abs={float(diff.max()):.9g}"
    )


if __name__ == "__main__":
    main()

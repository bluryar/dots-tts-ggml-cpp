#!/usr/bin/env python3
# /// script
# dependencies = ["numpy", "pydantic", "safetensors"]
# ///
"""Compare the C++ short CAMDense block against the Python layer-owner loop."""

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

from dots_tts_ggml_py.paths import DEFAULT_GGUF_PATH
from dots_tts_ggml_py.runtime.core import DotsTtsRuntime
from dots_tts_ggml_py.runtime.prompt import _campplus_camdense_block_ggml


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check dots.tts.cpp CAMPPlus short CAMDense block parity",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", default=str(DEFAULT_GGUF_PATH))
    parser.add_argument("--block", default="block1")
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--in-channels", type=int, default=128)
    parser.add_argument("--dilation", type=int, default=1)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=60734)
    parser.add_argument("--atol", type=float, default=8e-5)
    parser.add_argument("--rtol", type=float, default=8e-5)
    return parser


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
    x = np.ascontiguousarray(
        rng.standard_normal((int(args.frames), int(args.in_channels)), dtype=np.float32),
        dtype=np.float32,
    )
    with ggbond.Session(str(args.backend), n_threads=int(args.threads), device=int(args.device)) as session:
        runtime = DotsTtsRuntime.from_gguf(session, str(Path(args.model)))
        expected = _campplus_camdense_block_ggml(
            runtime,
            x,
            block_name=str(args.block),
            layer_count=int(args.layers),
            in_channels=int(args.in_channels),
            dilation=int(args.dilation),
        )

    with tempfile.TemporaryDirectory(prefix="dots_tts_campplus_camdense_block_") as tmp:
        tmp_path = Path(tmp)
        input_path = tmp_path / "input.f32"
        output_path = tmp_path / "out.f32"
        x.tofile(input_path)
        subprocess.run(
            [
                str(args.binary),
                "--model",
                str(args.model),
                "--input",
                str(input_path),
                "--frames",
                str(args.frames),
                "--in-channels",
                str(args.in_channels),
                "--block",
                str(args.block),
                "--layers",
                str(args.layers),
                "--dilation",
                str(args.dilation),
                "--out",
                str(output_path),
                "--backend",
                str(args.backend),
                "--threads",
                str(args.threads),
                "--device",
                str(args.device),
            ],
            check=True,
        )
        actual = np.fromfile(output_path, dtype=np.float32).reshape(expected.shape)

    _compare("campplus_camdense_block_short", actual, expected, float(args.atol), float(args.rtol))
    diff = np.abs(actual - expected)
    print(
        "dots.tts.cpp.parity.campplus_camdense_block_short ok "
        f"backend={args.backend} block={args.block} shape={actual.shape} max_abs={float(diff.max()):.9g}"
    )


if __name__ == "__main__":
    main()

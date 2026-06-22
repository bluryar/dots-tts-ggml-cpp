#!/usr/bin/env python3
# /// script
# dependencies = ["numpy", "pydantic", "safetensors"]
# ///
"""Compare the C++ full CAMPPlus fbank->xvector path against Python."""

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
from dots_tts_ggml_py.runtime.prompt import extract_speaker_xvector_ggml, project_xvector_ggml


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", default=str(DEFAULT_GGUF_PATH))
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=60731)
    parser.add_argument("--atol", type=float, default=2e-4)
    parser.add_argument("--rtol", type=float, default=2e-4)
    return parser


def main() -> None:
    args = get_parser().parse_args()
    rng = np.random.default_rng(int(args.seed))
    fbank = rng.standard_normal((int(args.frames), 80), dtype=np.float32)
    fbank = np.ascontiguousarray(fbank - fbank.mean(axis=0, keepdims=True, dtype=np.float32))
    with ggbond.Session(str(args.backend), n_threads=int(args.threads), device=int(args.device)) as session:
        runtime = DotsTtsRuntime.from_gguf(session, str(Path(args.model)))
        expected = extract_speaker_xvector_ggml(runtime, fbank)
        global_condition = project_xvector_ggml(runtime, expected)
    if global_condition.shape != (1, 1024):
        raise AssertionError(f"unexpected global_condition shape {global_condition.shape}")

    with tempfile.TemporaryDirectory(prefix="dots_tts_campplus_xvector_") as tmp:
        tmp_path = Path(tmp)
        input_path = tmp_path / "fbank.f32"
        output_path = tmp_path / "xvector.f32"
        fbank.tofile(input_path)
        subprocess.run(
            [
                str(args.binary),
                "--model",
                str(args.model),
                "--input",
                str(input_path),
                "--frames",
                str(args.frames),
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
    if actual.shape != expected.shape:
        raise AssertionError(f"shape mismatch actual={actual.shape} expected={expected.shape}")
    if not np.isfinite(actual).all():
        raise AssertionError("CAMPPlus xvector contains non-finite values")
    if not np.allclose(actual, expected, atol=float(args.atol), rtol=float(args.rtol)):
        diff = np.abs(actual - expected)
        index = tuple(int(i) for i in np.unravel_index(int(np.argmax(diff)), diff.shape))
        raise AssertionError(
            f"CAMPPlus xvector mismatch max_abs={float(diff.max()):.9g} "
            f"index={index} actual={float(actual[index]):.9g} expected={float(expected[index]):.9g}"
        )
    diff = np.abs(actual - expected)
    print(
        "dots.tts.cpp.parity.campplus_xvector ok "
        f"backend={args.backend} fbank={fbank.shape} xvector={actual.shape} "
        f"global_condition={global_condition.shape} max_abs={float(diff.max()):.9g}"
    )


if __name__ == "__main__":
    main()

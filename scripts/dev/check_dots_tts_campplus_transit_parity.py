#!/usr/bin/env python3
# /// script
# dependencies = ["numpy", "pydantic", "safetensors"]
# ///
"""Compare the C++ CAMPPlus Transit slice against a Python oracle."""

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


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", default=str(DEFAULT_GGUF_PATH))
    parser.add_argument("--transit", default="transit1")
    parser.add_argument("--frames", type=int, default=37)
    parser.add_argument("--in-channels", type=int, default=512)
    parser.add_argument("--out-channels", type=int, default=256)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=60728)
    parser.add_argument("--atol", type=float, default=5e-5)
    parser.add_argument("--rtol", type=float, default=5e-5)
    return parser


def _tensor(session: ggbond.Session, tensor, shape: tuple[int, ...]) -> np.ndarray:
    return np.asarray(session.backend.tensor_get(tensor._ggml_tensor), dtype=np.float32).reshape(shape)


def _bn_folded(session: ggbond.Session, runtime: DotsTtsRuntime, prefix: str, channels: int) -> tuple[np.ndarray, np.ndarray]:
    weights = runtime.weights.raw
    base = f"speaker.model.xvector.{prefix}.nonlinear.batchnorm"
    gamma = _tensor(session, weights[f"{base}.weight"], (channels,))
    beta = _tensor(session, weights[f"{base}.bias"], (channels,))
    mean = _tensor(session, weights[f"{base}.running_mean"], (channels,))
    var = _tensor(session, weights[f"{base}.running_var"], (channels,))
    scale = gamma / np.sqrt(var + np.float32(1e-5), dtype=np.float32)
    bias = beta - mean * scale
    return np.ascontiguousarray(scale.astype(np.float32)), np.ascontiguousarray(bias.astype(np.float32))


def main() -> None:
    args = get_parser().parse_args()
    rng = np.random.default_rng(int(args.seed))
    x = np.ascontiguousarray(
        rng.standard_normal((int(args.frames), int(args.in_channels)), dtype=np.float32),
        dtype=np.float32,
    )
    with ggbond.Session(str(args.backend), n_threads=int(args.threads), device=int(args.device)) as session:
        runtime = DotsTtsRuntime.from_gguf(session, str(Path(args.model)))
        scale, bias = _bn_folded(session, runtime, str(args.transit), int(args.in_channels))
        weight = _tensor(
            session,
            runtime.weights.raw[f"speaker.model.xvector.{args.transit}.linear.weight"],
            (int(args.out_channels), int(args.in_channels), 1),
        )
        expected = np.maximum(x * scale.reshape(1, -1) + bias.reshape(1, -1), np.float32(0.0)) @ weight[:, :, 0].T

    with tempfile.TemporaryDirectory(prefix="dots_tts_campplus_transit_") as tmp:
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
                "--out-channels",
                str(args.out_channels),
                "--transit",
                str(args.transit),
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
    if not np.allclose(actual, expected, atol=float(args.atol), rtol=float(args.rtol)):
        diff = np.abs(actual - expected)
        index = tuple(int(i) for i in np.unravel_index(int(np.argmax(diff)), diff.shape))
        raise AssertionError(
            f"CAMPPlus Transit mismatch max_abs={float(diff.max()):.9g} "
            f"index={index} actual={float(actual[index]):.9g} expected={float(expected[index]):.9g}"
        )
    diff = np.abs(actual - expected)
    print(
        "dots.tts.cpp.parity.campplus_transit ok "
        f"backend={args.backend} transit={args.transit} shape={actual.shape} max_abs={float(diff.max()):.9g}"
    )


if __name__ == "__main__":
    main()

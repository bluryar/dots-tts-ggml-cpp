#!/usr/bin/env python3
# /// script
# dependencies = ["numpy", "pydantic", "safetensors"]
# ///
"""Compare the C++ CAMPPlus TDNN slice against the Python oracle."""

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
    parser = argparse.ArgumentParser(
        description="Check dots.tts.cpp CAMPPlus TDNN parity",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", default=str(DEFAULT_GGUF_PATH))
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument("--in-channels", type=int, default=320)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=60720)
    parser.add_argument("--atol", type=float, default=5e-5)
    parser.add_argument("--rtol", type=float, default=5e-5)
    return parser


def _tensor(session: ggbond.Session, tensor, shape: tuple[int, ...]) -> np.ndarray:
    return np.asarray(session.backend.tensor_get(tensor._ggml_tensor), dtype=np.float32).reshape(shape)


def _bn_folded(session: ggbond.Session, runtime: DotsTtsRuntime) -> tuple[np.ndarray, np.ndarray]:
    prefix = "speaker.model.xvector.tdnn.nonlinear.batchnorm"
    weights = runtime.weights.raw
    gamma = _tensor(session, weights[f"{prefix}.weight"], (128,))
    beta = _tensor(session, weights[f"{prefix}.bias"], (128,))
    mean = _tensor(session, weights[f"{prefix}.running_mean"], (128,))
    var = _tensor(session, weights[f"{prefix}.running_var"], (128,))
    scale = gamma / np.sqrt(var + np.float32(1e-5), dtype=np.float32)
    bias = beta - mean * scale
    return np.ascontiguousarray(scale.astype(np.float32)), np.ascontiguousarray(bias.astype(np.float32))


def _conv1d_tcw(x: np.ndarray, weight: np.ndarray, *, stride: int = 2, padding: int = 2, dilation: int = 1) -> np.ndarray:
    frames, _in_channels = x.shape
    out_channels, _, kernel = weight.shape
    padded = np.pad(x, ((padding, padding), (0, 0)), mode="constant")
    out_frames = (frames + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1
    out = np.empty((out_frames, out_channels), dtype=np.float32)
    for t in range(out_frames):
        t0 = t * stride
        for c in range(out_channels):
            total = np.float32(0.0)
            for k in range(kernel):
                total += np.sum(padded[t0 + k * dilation, :] * weight[c, :, k], dtype=np.float32)
            out[t, c] = total
    return out


def _oracle(session: ggbond.Session, runtime: DotsTtsRuntime, x: np.ndarray) -> np.ndarray:
    weight = _tensor(session, runtime.weights.raw["speaker.model.xvector.tdnn.linear.weight"], (128, 320, 5))
    scale, bias = _bn_folded(session, runtime)
    out = _conv1d_tcw(x, weight, stride=2, padding=2, dilation=1)
    out = out * scale.reshape(1, -1) + bias.reshape(1, -1)
    return np.maximum(out, np.float32(0.0)).astype(np.float32, copy=False)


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
        expected = _oracle(session, runtime, x)

    with tempfile.TemporaryDirectory(prefix="dots_tts_campplus_tdnn_") as tmp:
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

    _compare("campplus_tdnn", actual, expected, float(args.atol), float(args.rtol))
    diff = np.abs(actual - expected)
    print(
        "dots.tts.cpp.parity.campplus_tdnn ok "
        f"backend={args.backend} shape={actual.shape} max_abs={float(diff.max()):.9g}"
    )


if __name__ == "__main__":
    main()

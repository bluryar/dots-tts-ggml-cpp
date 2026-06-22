#!/usr/bin/env -S uv run --no-project --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np


DEFAULT_MODEL = Path("/root/code/ggbond/models/dots-tts-base-f32.gguf")


def _read_f32(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.float32)


def _compare(name: str, actual: np.ndarray, expected: np.ndarray, *, atol: float, rtol: float) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape mismatch actual={actual.shape} expected={expected.shape}")
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    denom = np.maximum(np.abs(expected.astype(np.float64)), 1.0e-12)
    max_abs = float(diff.max()) if diff.size else 0.0
    mean_abs = float(diff.mean()) if diff.size else 0.0
    max_rel = float((diff / denom).max()) if diff.size else 0.0
    print(f"dots.tts.cpp.parity.{name} shape={actual.shape} max_abs={max_abs:.9g} mean_abs={mean_abs:.9g} max_rel={max_rel:.9g}")
    if not np.allclose(actual, expected, atol=atol, rtol=rtol):
        raise AssertionError(f"{name}: mismatch max_abs={max_abs} max_rel={max_rel}")


def _time_hiddens(dim: int, steps: int) -> np.ndarray:
    if steps <= 0:
        raise ValueError("steps must be positive")
    half = dim // 2
    if half <= 0:
        raise ValueError("time hidden dim must be at least 2")
    freqs = np.exp(
        -np.log(np.float32(10000.0))
        * np.arange(0, half, dtype=np.float32)
        / np.float32(half)
    ).astype(np.float32, copy=False)
    rows = []
    for index in range(steps):
        timestep = np.float32(float(index) / float(steps))
        args = (timestep * freqs).astype(np.float32, copy=False)
        row = np.concatenate([np.cos(args), np.sin(args)]).astype(np.float32, copy=False)
        if dim % 2:
            row = np.concatenate([row, np.zeros((1,), dtype=np.float32)])
        rows.append(row)
    return np.ascontiguousarray(np.stack(rows, axis=0).astype(np.float32, copy=False))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--time-dim", type=int, default=256)
    parser.add_argument("--atol", type=float, default=1.0e-6)
    parser.add_argument("--rtol", type=float, default=1.0e-6)
    args = parser.parse_args()

    latent = np.linspace(-1.0, 1.0, num=args.latent_dim * 4, dtype=np.float32).reshape(4, args.latent_dim)
    with tempfile.TemporaryDirectory(prefix="dots_tts_latent_contract_") as tmp:
        tmp_path = Path(tmp)
        latent_path = tmp_path / "latent.f32"
        out_prefix = tmp_path / "out"
        latent.tofile(latent_path)
        subprocess.run(
            [
                str(args.binary),
                "--model",
                str(args.model),
                "--latent",
                str(latent_path),
                "--steps",
                str(args.steps),
                "--out-prefix",
                str(out_prefix),
            ],
            check=True,
        )
        mean = _read_f32(tmp_path / "out.latent_mean.f32")
        var = _read_f32(tmp_path / "out.latent_var.f32")
        actual_denorm = _read_f32(tmp_path / "out.denormalized.f32").reshape(latent.shape)
        actual_time = _read_f32(tmp_path / "out.time_hiddens.f32").reshape(args.steps, args.time_dim)

    if mean.shape != (args.latent_dim,) or var.shape != (args.latent_dim,):
        raise AssertionError(f"latent stats shape mismatch mean={mean.shape} var={var.shape}")
    expected_denorm = (latent * np.sqrt(var)[None, :] + mean[None, :]).astype(np.float32, copy=False)
    expected_time = _time_hiddens(args.time_dim, args.steps)
    _compare("latent_contract_denormalized", actual_denorm, expected_denorm, atol=args.atol, rtol=args.rtol)
    _compare("latent_contract_time_hiddens", actual_time, expected_time, atol=args.atol, rtol=args.rtol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

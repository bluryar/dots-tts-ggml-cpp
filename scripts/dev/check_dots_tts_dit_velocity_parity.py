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
DEFAULT_FIXTURE = Path("/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/dit_f32/fixture.npz")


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--atol", type=float, default=5.0e-3)
    parser.add_argument("--rtol", type=float, default=5.0e-3)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="dots_tts_dit_velocity_") as tmp:
        tmp_path = Path(tmp)
        with np.load(args.fixture) as fixture:
            sequence = np.ascontiguousarray(fixture["input_sequence"], dtype=np.float32)
            time_hidden = np.ascontiguousarray(fixture["input_time_hidden"], dtype=np.float32)
            expected = np.ascontiguousarray(fixture["torch_final_out"], dtype=np.float32)
            seq_len = int(sequence.shape[0])
            sequence_path = tmp_path / "sequence.f32"
            time_path = tmp_path / "time_hidden.f32"
            positions_path = tmp_path / "positions.i32"
            out_path = tmp_path / "velocity.f32"
            sequence.tofile(sequence_path)
            time_hidden.tofile(time_path)
            np.arange(seq_len, dtype=np.int32).tofile(positions_path)
            subprocess.run(
                [
                    str(args.binary),
                    "--model",
                    str(args.model),
                    "--sequence",
                    str(sequence_path),
                    "--time-hidden",
                    str(time_path),
                    "--positions",
                    str(positions_path),
                    "--seq-len",
                    str(seq_len),
                    "--out",
                    str(out_path),
                ],
                check=True,
            )
            actual = np.fromfile(out_path, dtype=np.float32).reshape(expected.shape)
            _compare("dit_velocity_final_out", actual, expected, atol=args.atol, rtol=args.rtol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

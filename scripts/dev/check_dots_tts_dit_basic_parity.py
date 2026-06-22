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


def _run_basic(
    binary: Path,
    model: Path,
    kind: str,
    values: np.ndarray,
    seq_len: int,
    tmp_path: Path,
    time_embed: np.ndarray | None = None,
) -> np.ndarray:
    in_path = tmp_path / f"{kind}.input.f32"
    out_path = tmp_path / f"{kind}.out.f32"
    np.ascontiguousarray(values, dtype=np.float32).tofile(in_path)
    cmd = [
        str(binary),
        "--model",
        str(model),
        "--kind",
        kind,
        "--input",
        str(in_path),
        "--seq-len",
        str(seq_len),
        "--out",
        str(out_path),
    ]
    if time_embed is not None:
        time_path = tmp_path / f"{kind}.time_embed.f32"
        np.ascontiguousarray(time_embed, dtype=np.float32).tofile(time_path)
        cmd.extend(["--time-embed", str(time_path)])
    subprocess.run(cmd, check=True)
    return np.fromfile(out_path, dtype=np.float32)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--atol", type=float, default=1.0e-5)
    parser.add_argument("--rtol", type=float, default=1.0e-5)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="dots_tts_dit_basic_") as tmp:
        tmp_path = Path(tmp)
        with np.load(args.fixture) as fixture:
            time_hidden = np.ascontiguousarray(fixture["input_time_hidden"], dtype=np.float32)
            expected_time = np.ascontiguousarray(fixture["torch_time_embed"], dtype=np.float32)
            actual_time = _run_basic(args.binary, args.model, "time", time_hidden, time_hidden.shape[0], tmp_path).reshape(expected_time.shape)
            _compare("dit_basic_time_embed", actual_time, expected_time, atol=args.atol, rtol=args.rtol)

            sequence = np.ascontiguousarray(fixture["input_sequence"], dtype=np.float32)
            expected_input = np.ascontiguousarray(fixture["torch_input_embed"], dtype=np.float32)
            actual_input = _run_basic(args.binary, args.model, "input", sequence, sequence.shape[0], tmp_path).reshape(expected_input.shape)
            _compare("dit_basic_input_embed", actual_input, expected_input, atol=args.atol, rtol=args.rtol)

            final_input = np.ascontiguousarray(fixture["torch_block_out_017"], dtype=np.float32)
            expected_final = np.ascontiguousarray(fixture["torch_final_out"], dtype=np.float32)
            actual_final = _run_basic(
                args.binary,
                args.model,
                "final",
                final_input,
                final_input.shape[0],
                tmp_path,
                time_embed=expected_time,
            ).reshape(expected_final.shape)
            _compare("dit_basic_final_out", actual_final, expected_final, atol=args.atol, rtol=args.rtol)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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


def _parse_indexes(value: str) -> list[int]:
    indexes: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        indexes.append(int(part))
    if not indexes:
        raise argparse.ArgumentTypeError("expected at least one block index")
    return indexes


def _run_block(binary: Path, model: Path, fixture: np.lib.npyio.NpzFile, block_index: int, tmp_path: Path) -> np.ndarray:
    seq_len = int(fixture[f"torch_block_input_{block_index:03d}"].shape[0])
    input_path = tmp_path / f"block_{block_index:03d}.input.f32"
    time_path = tmp_path / f"block_{block_index:03d}.time.f32"
    positions_path = tmp_path / f"block_{block_index:03d}.positions.i32"
    out_path = tmp_path / f"block_{block_index:03d}.out.f32"
    np.ascontiguousarray(fixture[f"torch_block_input_{block_index:03d}"], dtype=np.float32).tofile(input_path)
    np.ascontiguousarray(fixture["torch_time_embed"], dtype=np.float32).tofile(time_path)
    np.arange(seq_len, dtype=np.int32).tofile(positions_path)
    subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--block-index",
            str(block_index),
            "--input",
            str(input_path),
            "--time-embed",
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
    return np.fromfile(out_path, dtype=np.float32)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--block-indexes", type=_parse_indexes, default=[0, 1, 17])
    parser.add_argument("--atol", type=float, default=1.0e-3)
    parser.add_argument("--rtol", type=float, default=1.0e-3)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="dots_tts_dit_block_") as tmp:
        tmp_path = Path(tmp)
        with np.load(args.fixture) as fixture:
            for block_index in args.block_indexes:
                expected = np.ascontiguousarray(fixture[f"torch_block_out_{block_index:03d}"], dtype=np.float32)
                actual = _run_block(args.binary, args.model, fixture, block_index, tmp_path).reshape(expected.shape)
                _compare(f"dit_block_{block_index:03d}_out", actual, expected, atol=args.atol, rtol=args.rtol)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

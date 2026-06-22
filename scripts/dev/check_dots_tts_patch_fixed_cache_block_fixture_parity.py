#!/usr/bin/env python3
# /// script
# dependencies = ["numpy"]
# ///
"""Compare C++ PatchEncoder fixed-cache block against the Python bridge fixture."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np


DEFAULT_MODEL = Path("/root/code/ggbond/models/dots-tts-base-f32.gguf")
DEFAULT_FIXTURE = Path("/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/bridge_patch_qwen2_f32/fixture.npz")


def _compare(name: str, actual: np.ndarray, expected: np.ndarray, *, atol: float, rtol: float) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape mismatch actual={actual.shape} expected={expected.shape}")
    if not np.all(np.isfinite(actual)):
        raise AssertionError(f"{name}: actual contains non-finite values")
    if not np.all(np.isfinite(expected)):
        raise AssertionError(f"{name}: expected contains non-finite values")
    diff = np.abs(actual - expected)
    max_abs = float(diff.max()) if diff.size else 0.0
    mean_abs = float(diff.mean()) if diff.size else 0.0
    denom = np.maximum(np.abs(expected), np.float32(1e-12))
    max_rel = float((diff / denom).max()) if diff.size else 0.0
    if not np.allclose(actual, expected, atol=atol, rtol=rtol):
        index = tuple(int(i) for i in np.unravel_index(int(np.argmax(diff)), diff.shape)) if diff.size else ()
        actual_value = float(actual[index]) if index else float("nan")
        expected_value = float(expected[index]) if index else float("nan")
        raise AssertionError(
            f"{name}: parity failed max_abs={max_abs:.9g} mean_abs={mean_abs:.9g} "
            f"max_rel={max_rel:.9g} atol={atol:g} rtol={rtol:g} "
            f"worst_index={index} actual={actual_value:.9g} expected={expected_value:.9g}"
        )
    print(
        f"dots.tts.cpp.parity.{name}",
        f"shape={actual.shape}",
        f"max_abs={max_abs:.9g}",
        f"mean_abs={mean_abs:.9g}",
        f"max_rel={max_rel:.9g}",
    )


def _parse_indexes(value: str) -> list[int]:
    indexes = [int(part) for part in value.split(",") if part]
    if not indexes:
        raise ValueError("expected at least one block index")
    return indexes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--block-indexes", default="0")
    parser.add_argument("--max-n-past", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--atol", type=float, default=2e-5)
    parser.add_argument("--rtol", type=float, default=2e-5)
    args = parser.parse_args()

    fixture = np.load(args.fixture)
    positions = np.asarray([0, 1], dtype=np.int32)
    for block_index in _parse_indexes(args.block_indexes):
        suffix = f"{block_index:03d}"
        hidden = np.asarray(fixture[f"torch_patch_block_input_{suffix}"], dtype=np.float32)
        past_key = np.asarray(fixture[f"input_patch_past_key_{suffix}"], dtype=np.float32)
        past_value = np.asarray(fixture[f"input_patch_past_value_{suffix}"], dtype=np.float32)
        expected_block = np.asarray(fixture[f"torch_patch_block_out_{suffix}"], dtype=np.float32)
        expected_key = np.asarray(fixture[f"torch_patch_current_key_{suffix}"], dtype=np.float32)
        expected_value = np.asarray(fixture[f"torch_patch_current_value_{suffix}"], dtype=np.float32)
        active_n_past = int(past_key.shape[0])
        if args.max_n_past < active_n_past:
            raise ValueError(f"--max-n-past {args.max_n_past} is smaller than fixture active_n_past {active_n_past}")

        with tempfile.TemporaryDirectory(prefix=f"dots_tts_patch_block_{block_index}_") as tmp:
            tmp_dir = Path(tmp)
            hidden_path = tmp_dir / "hidden.f32"
            positions_path = tmp_dir / "positions.i32"
            past_key_path = tmp_dir / "past_key.f32"
            past_value_path = tmp_dir / "past_value.f32"
            out_prefix = tmp_dir / "cpp"
            np.ascontiguousarray(hidden, dtype=np.float32).tofile(hidden_path)
            np.ascontiguousarray(positions, dtype=np.int32).tofile(positions_path)
            np.ascontiguousarray(past_key, dtype=np.float32).tofile(past_key_path)
            np.ascontiguousarray(past_value, dtype=np.float32).tofile(past_value_path)
            subprocess.run(
                [
                    str(args.binary),
                    "--model",
                    str(args.model),
                    "--hidden",
                    str(hidden_path),
                    "--positions",
                    str(positions_path),
                    "--past-key",
                    str(past_key_path),
                    "--past-value",
                    str(past_value_path),
                    "--active-n-past",
                    str(active_n_past),
                    "--max-n-past",
                    str(args.max_n_past),
                    "--block-index",
                    str(block_index),
                    "--out-prefix",
                    str(out_prefix),
                    "--threads",
                    str(args.threads),
                ],
                check=True,
            )
            actual_block = np.fromfile(str(out_prefix) + ".block_out.f32", dtype=np.float32).reshape(expected_block.shape)
            actual_key = np.fromfile(str(out_prefix) + ".current_key.f32", dtype=np.float32).reshape(expected_key.shape)
            actual_value = np.fromfile(str(out_prefix) + ".current_value.f32", dtype=np.float32).reshape(expected_value.shape)

        _compare(f"patch_fixed_cache_block{block_index}_out", actual_block, expected_block, atol=args.atol, rtol=args.rtol)
        _compare(f"patch_fixed_cache_block{block_index}_current_key", actual_key, expected_key, atol=args.atol, rtol=args.rtol)
        _compare(f"patch_fixed_cache_block{block_index}_current_value", actual_value, expected_value, atol=args.atol, rtol=args.rtol)


if __name__ == "__main__":
    main()

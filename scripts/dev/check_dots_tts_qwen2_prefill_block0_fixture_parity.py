#!/usr/bin/env python3
# /// script
# dependencies = ["numpy"]
# ///
"""Compare a C++ Qwen2 prefill block slice against the Python/Torch fixture."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np


DEFAULT_MODEL = Path("/root/code/ggbond/models/dots-tts-base-f32.gguf")
DEFAULT_FIXTURE = Path("/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/qwen2_prefill_f32/fixture.npz")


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


def _parse_block_indexes(value: str, fixture: np.lib.npyio.NpzFile) -> list[int]:
    if value == "all":
        return sorted(
            int(key.rsplit("_", 1)[1])
            for key in fixture.files
            if key.startswith("torch_llm_block_input_")
        )
    indexes = [int(part) for part in value.split(",") if part]
    if not indexes:
        raise ValueError("at least one block index is required")
    return indexes


def _run_one(
    *,
    binary: Path,
    model: Path,
    fixture: np.lib.npyio.NpzFile,
    block_index: int,
    threads: int,
    atol: float,
    rtol: float,
) -> None:
    suffix = f"{block_index:03d}"
    hidden_source = np.asarray(fixture[f"torch_llm_block_input_{suffix}"], dtype=np.float32)
    positions = np.asarray(fixture["input_prefill_positions"], dtype=np.int32)
    expected_block = np.asarray(fixture[f"torch_llm_block_out_{suffix}"], dtype=np.float32)
    expected_key = np.asarray(fixture[f"torch_llm_current_key_{suffix}"], dtype=np.float32)
    expected_value = np.asarray(fixture[f"torch_llm_current_value_{suffix}"], dtype=np.float32)

    seq_len, hidden_size = hidden_source.shape
    if positions.shape != (seq_len,):
        raise AssertionError(f"positions shape mismatch positions={positions.shape} seq_len={seq_len}")

    with tempfile.TemporaryDirectory(prefix=f"dots-tts-qwen2-block{block_index}-") as tmp:
        tmp_dir = Path(tmp)
        hidden_path = tmp_dir / "hidden.f32"
        positions_path = tmp_dir / "positions.i32"
        out_prefix = tmp_dir / "out"
        np.ascontiguousarray(hidden_source, dtype=np.float32).tofile(hidden_path)
        np.ascontiguousarray(positions, dtype=np.int32).tofile(positions_path)
        subprocess.run(
            [
                str(binary),
                "--model",
                str(model),
                "--hidden",
                str(hidden_path),
                "--positions",
                str(positions_path),
                "--seq-len",
                str(seq_len),
                "--out-prefix",
                str(out_prefix),
                "--block-index",
                str(block_index),
                "--threads",
                str(int(threads)),
            ],
            check=True,
        )
        block_flat = np.fromfile(str(out_prefix) + ".block_out.f32", dtype=np.float32)
        key_flat = np.fromfile(str(out_prefix) + ".current_key.f32", dtype=np.float32)
        value_flat = np.fromfile(str(out_prefix) + ".current_value.f32", dtype=np.float32)

    actual_block = block_flat.reshape(seq_len, hidden_size).copy()
    head_count_kv = expected_key.shape[1]
    head_dim = expected_key.shape[2]
    actual_key = key_flat.reshape(seq_len, head_count_kv, head_dim).copy()
    actual_value = value_flat.reshape(seq_len, head_count_kv, head_dim).copy()
    _compare(f"qwen2_prefill_block{block_index}_out", actual_block, expected_block, atol=atol, rtol=rtol)
    _compare(f"qwen2_prefill_block{block_index}_current_key", actual_key, expected_key, atol=atol, rtol=rtol)
    _compare(f"qwen2_prefill_block{block_index}_current_value", actual_value, expected_value, atol=atol, rtol=rtol)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--fixture", default=str(DEFAULT_FIXTURE))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--block-index", type=int)
    parser.add_argument("--block-indexes", default="0", help="Comma-separated block indexes or 'all'")
    parser.add_argument("--atol", type=float, default=2e-5)
    parser.add_argument("--rtol", type=float, default=5e-5)
    args = parser.parse_args()

    binary = Path(args.binary)
    model = Path(args.model)
    fixture_path = Path(args.fixture)
    if not binary.is_file():
        raise FileNotFoundError(f"missing C++ parity binary: {binary}")
    if not model.is_file():
        raise FileNotFoundError(f"missing GGUF model: {model}")
    if not fixture_path.is_file():
        raise FileNotFoundError(f"missing Qwen2 fixture: {fixture_path}")

    with np.load(fixture_path) as fixture:
        if args.block_index is not None:
            block_indexes = [int(args.block_index)]
        else:
            block_indexes = _parse_block_indexes(str(args.block_indexes), fixture)
        for block_index in block_indexes:
            _run_one(
                binary=binary,
                model=model,
                fixture=fixture,
                block_index=block_index,
                threads=int(args.threads),
                atol=float(args.atol),
                rtol=float(args.rtol),
            )


if __name__ == "__main__":
    main()

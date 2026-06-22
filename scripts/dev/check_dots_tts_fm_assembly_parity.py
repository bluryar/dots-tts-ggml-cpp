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


def _read_i32(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.int32)


def _read_i64(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.int64)


def _read_u8(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.uint8)


def _compare(name: str, actual: np.ndarray, expected: np.ndarray, *, atol: float = 0.0, rtol: float = 0.0) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape mismatch actual={actual.shape} expected={expected.shape}")
    if actual.dtype == np.uint8 or actual.dtype == np.int32 or actual.dtype == np.int64:
        ok = np.array_equal(actual, expected)
        max_abs = int(np.max(np.abs(actual.astype(np.int64) - expected.astype(np.int64)))) if actual.size else 0
        print(f"dots.tts.cpp.parity.{name} shape={actual.shape} max_abs={max_abs}")
        if not ok:
            raise AssertionError(f"{name}: integer mismatch max_abs={max_abs}")
        return
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    denom = np.maximum(np.abs(expected.astype(np.float64)), 1.0e-12)
    max_abs = float(diff.max()) if diff.size else 0.0
    mean_abs = float(diff.mean()) if diff.size else 0.0
    max_rel = float((diff / denom).max()) if diff.size else 0.0
    print(f"dots.tts.cpp.parity.{name} shape={actual.shape} max_abs={max_abs:.9g} mean_abs={mean_abs:.9g} max_rel={max_rel:.9g}")
    if not np.allclose(actual, expected, atol=atol, rtol=rtol):
        raise AssertionError(f"{name}: mismatch max_abs={max_abs} max_rel={max_rel}")


def _history_bucket_capacity(seq_len: int, patch_size: int, optimized: bool) -> int:
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    if not optimized:
        return seq_len
    stride = 1 + patch_size
    requested_patch_count = int(np.ceil(float(seq_len) / float(stride)))
    for bucket in (32, 64, 128, 256, 512, 1024):
        if requested_patch_count <= bucket:
            return int(bucket) * stride
    raise ValueError("seq_len exceeds largest optimized bucket")


def _expected(
    *,
    hidden_projected: np.ndarray,
    null_hidden_projected: np.ndarray,
    history_projected: np.ndarray,
    patch_size: int,
    max_audio_patches: int,
    optimized: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hidden_size = hidden_projected.shape[1]
    history_frames = history_projected.shape[0]
    seq_len = 1 + history_frames
    capacity = max_audio_patches * (1 + patch_size)
    if seq_len > capacity:
        raise ValueError("capacity exceeded")
    history_bucket = _history_bucket_capacity(seq_len, patch_size, optimized)
    total_len = history_bucket + patch_size
    latent_start = total_len - patch_size
    input_sequence = np.zeros((total_len, hidden_size), dtype=np.float32)
    cfg_sequence = np.zeros_like(input_sequence)
    input_sequence[0:1] = hidden_projected
    cfg_sequence[0:1] = null_hidden_projected
    if history_frames:
        input_sequence[1:seq_len] = history_projected
        cfg_sequence[1:seq_len] = history_projected

    mask = np.zeros((total_len, total_len), dtype=np.uint8)
    block_start = seq_len - 1
    if block_start > 0:
        mask[:block_start, :block_start] = np.tril(np.ones((block_start, block_start), dtype=np.uint8))
    mask[block_start:seq_len, :seq_len] = 1
    mask[block_start:seq_len, latent_start:] = 1
    mask[latent_start:, :seq_len] = 1
    mask[latent_start:, latent_start:] = 1
    if latent_start > seq_len:
        padding = np.arange(seq_len, latent_start, dtype=np.int64)
        mask[padding, padding] = 1

    positions = np.zeros((total_len,), dtype=np.int32)
    positions[:seq_len] = np.arange(seq_len, dtype=np.int32)
    positions[latent_start:] = np.arange(seq_len, seq_len + patch_size, dtype=np.int32)
    shape = np.asarray([seq_len, total_len, history_bucket], dtype=np.int64)
    return input_sequence, cfg_sequence, mask, positions, shape


def _run_case(args: argparse.Namespace, *, optimized: bool) -> None:
    hidden_size = args.hidden_size
    rng = np.random.default_rng(args.seed)
    hidden_projected = rng.standard_normal((1, hidden_size)).astype(np.float32)
    null_hidden_projected = rng.standard_normal((1, hidden_size)).astype(np.float32)
    history_projected = rng.standard_normal((args.history_frames, hidden_size)).astype(np.float32)

    with tempfile.TemporaryDirectory(prefix="dots_tts_fm_assembly_") as tmp:
        tmp_path = Path(tmp)
        hidden_path = tmp_path / "hidden.f32"
        null_path = tmp_path / "null.f32"
        history_path = tmp_path / "history.f32"
        out_prefix = tmp_path / "out"
        hidden_projected.tofile(hidden_path)
        null_hidden_projected.tofile(null_path)
        history_projected.tofile(history_path)
        cmd = [
            str(args.binary),
            "--model",
            str(args.model),
            "--hidden-projected",
            str(hidden_path),
            "--null-hidden-projected",
            str(null_path),
            "--history-projected",
            str(history_path),
            "--history-frames",
            str(args.history_frames),
            "--max-audio-patches",
            str(args.max_audio_patches),
            "--out-prefix",
            str(out_prefix),
        ]
        if optimized:
            cmd.append("--optimized")
        subprocess.run(cmd, check=True)
        actual_input = _read_f32(tmp_path / "out.input_sequence.f32")
        actual_cfg = _read_f32(tmp_path / "out.cfg_sequence.f32")
        actual_mask = _read_u8(tmp_path / "out.attention_mask.u8")
        actual_positions = _read_i32(tmp_path / "out.positions.i32")
        actual_shape = _read_i64(tmp_path / "out.shape.i64")

    expected_input, expected_cfg, expected_mask, expected_positions, expected_shape = _expected(
        hidden_projected=hidden_projected,
        null_hidden_projected=null_hidden_projected,
        history_projected=history_projected,
        patch_size=args.patch_size,
        max_audio_patches=args.max_audio_patches,
        optimized=optimized,
    )
    actual_input = actual_input.reshape(expected_input.shape)
    actual_cfg = actual_cfg.reshape(expected_cfg.shape)
    actual_mask = actual_mask.reshape(expected_mask.shape)
    label = "optimized" if optimized else "exact"
    _compare(f"fm_assembly_{label}_input_sequence", actual_input, expected_input)
    _compare(f"fm_assembly_{label}_cfg_sequence", actual_cfg, expected_cfg)
    _compare(f"fm_assembly_{label}_attention_mask", actual_mask, expected_mask)
    _compare(f"fm_assembly_{label}_positions", actual_positions, expected_positions)
    _compare(f"fm_assembly_{label}_shape", actual_shape, expected_shape)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--history-frames", type=int, default=6)
    parser.add_argument("--max-audio-patches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    _run_case(args, optimized=False)
    _run_case(args, optimized=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

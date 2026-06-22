#!/usr/bin/env python3
# /// script
# dependencies = ["numpy"]
# ///
"""Compare C++ full PatchEncoder fixed-cache decode against the Python bridge fixture."""

from __future__ import annotations

import argparse
import re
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


def _layer_count(fixture: np.lib.npyio.NpzFile) -> int:
    pattern = re.compile(r"^input_patch_past_key_(\d{3})$")
    indexes = sorted({int(match.group(1)) for key in fixture.files if (match := pattern.match(key))})
    if not indexes:
        raise ValueError("fixture does not contain PatchEncoder past K/V")
    if indexes != list(range(indexes[-1] + 1)):
        raise ValueError(f"fixture layer indexes are not contiguous: {indexes}")
    return indexes[-1] + 1


def _parse_indexes(value: str, *, layer_count: int) -> list[int]:
    if value == "all":
        return list(range(layer_count))
    indexes = [int(part) for part in value.split(",") if part]
    if not indexes:
        raise ValueError("expected at least one layer index")
    return indexes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--layers", default="0,1,23")
    parser.add_argument("--max-n-past", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--atol", type=float, default=2e-5)
    parser.add_argument("--rtol", type=float, default=2e-5)
    args = parser.parse_args()

    fixture = np.load(args.fixture)
    layer_count = _layer_count(fixture)
    layers = _parse_indexes(args.layers, layer_count=layer_count)
    latent_patch = np.asarray(fixture["input_latent_patch"], dtype=np.float32)
    conv_tail = np.asarray(fixture["input_patch_conv_tail"], dtype=np.float32)
    positions = np.asarray([0, 1], dtype=np.int32)
    expected_embedding = np.asarray(fixture["torch_patch_embedding"], dtype=np.float32)
    expected_new_tail = np.asarray(fixture["torch_patch_new_conv_tail"], dtype=np.float32)
    active_n_past = int(np.asarray(fixture["input_patch_past_key_000"]).shape[0])
    if args.max_n_past < active_n_past:
        raise ValueError(f"--max-n-past {args.max_n_past} is smaller than fixture active_n_past {active_n_past}")

    with tempfile.TemporaryDirectory(prefix="dots_tts_patch_fixed_cache_") as tmp:
        tmp_dir = Path(tmp)
        latent_path = tmp_dir / "latent_patch.f32"
        tail_path = tmp_dir / "conv_tail.f32"
        positions_path = tmp_dir / "positions.i32"
        past_prefix = tmp_dir / "past"
        out_prefix = tmp_dir / "cpp"
        np.ascontiguousarray(latent_patch, dtype=np.float32).tofile(latent_path)
        np.ascontiguousarray(conv_tail, dtype=np.float32).tofile(tail_path)
        np.ascontiguousarray(positions, dtype=np.int32).tofile(positions_path)
        for layer in range(layer_count):
            suffix = f"{layer:03d}"
            key = np.asarray(fixture[f"input_patch_past_key_{suffix}"], dtype=np.float32)
            value = np.asarray(fixture[f"input_patch_past_value_{suffix}"], dtype=np.float32)
            np.ascontiguousarray(key, dtype=np.float32).tofile(str(past_prefix) + f".key.{layer}.f32")
            np.ascontiguousarray(value, dtype=np.float32).tofile(str(past_prefix) + f".value.{layer}.f32")
        subprocess.run(
            [
                str(args.binary),
                "--model",
                str(args.model),
                "--latent-patch",
                str(latent_path),
                "--conv-tail",
                str(tail_path),
                "--positions",
                str(positions_path),
                "--past-prefix",
                str(past_prefix),
                "--layer-count",
                str(layer_count),
                "--active-n-past",
                str(active_n_past),
                "--max-n-past",
                str(args.max_n_past),
                "--out-prefix",
                str(out_prefix),
                "--threads",
                str(args.threads),
            ],
            check=True,
        )
        actual_embedding = np.fromfile(str(out_prefix) + ".embedding.f32", dtype=np.float32).reshape(expected_embedding.shape)
        actual_new_tail = np.fromfile(str(out_prefix) + ".new_conv_tail.f32", dtype=np.float32).reshape(expected_new_tail.shape)
        _compare("patch_fixed_cache_embedding", actual_embedding, expected_embedding, atol=args.atol, rtol=args.rtol)
        _compare("patch_fixed_cache_new_conv_tail", actual_new_tail, expected_new_tail, atol=args.atol, rtol=args.rtol)
        for layer in layers:
            suffix = f"{layer:03d}"
            expected_key = np.asarray(fixture[f"torch_patch_current_key_{suffix}"], dtype=np.float32)
            expected_value = np.asarray(fixture[f"torch_patch_current_value_{suffix}"], dtype=np.float32)
            actual_key = np.fromfile(str(out_prefix) + f".current_key.{layer}.f32", dtype=np.float32).reshape(expected_key.shape)
            actual_value = np.fromfile(str(out_prefix) + f".current_value.{layer}.f32", dtype=np.float32).reshape(expected_value.shape)
            _compare(f"patch_fixed_cache_layer{layer}_current_key", actual_key, expected_key, atol=args.atol, rtol=args.rtol)
            _compare(f"patch_fixed_cache_layer{layer}_current_value", actual_value, expected_value, atol=args.atol, rtol=args.rtol)


if __name__ == "__main__":
    main()

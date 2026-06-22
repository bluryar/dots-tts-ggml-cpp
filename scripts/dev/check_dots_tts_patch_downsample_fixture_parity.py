#!/usr/bin/env python3
# /// script
# dependencies = ["numpy"]
# ///
"""Compare C++ PatchEncoder downsample graph against the Python fixture."""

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--atol", type=float, default=2e-5)
    parser.add_argument("--rtol", type=float, default=2e-5)
    args = parser.parse_args()

    fixture = np.load(args.fixture)
    latent_patch = np.asarray(fixture["input_latent_patch"], dtype=np.float32)
    conv_tail = np.asarray(fixture["input_patch_conv_tail"], dtype=np.float32)
    expected_step_inputs = np.asarray(fixture["torch_patch_downsample_step_inputs"], dtype=np.float32)
    expected_new_tail = np.asarray(fixture["torch_patch_new_conv_tail"], dtype=np.float32)

    with tempfile.TemporaryDirectory(prefix="dots_tts_patch_downsample_") as tmp:
        tmp_dir = Path(tmp)
        latent_path = tmp_dir / "latent_patch.f32"
        tail_path = tmp_dir / "conv_tail.f32"
        out_prefix = tmp_dir / "cpp"
        np.ascontiguousarray(latent_patch, dtype=np.float32).tofile(latent_path)
        np.ascontiguousarray(conv_tail, dtype=np.float32).tofile(tail_path)
        subprocess.run(
            [
                str(args.binary),
                "--model",
                str(args.model),
                "--latent-patch",
                str(latent_path),
                "--conv-tail",
                str(tail_path),
                "--out-prefix",
                str(out_prefix),
                "--threads",
                str(args.threads),
            ],
            check=True,
        )
        actual_step_inputs = np.fromfile(str(out_prefix) + ".step_inputs.f32", dtype=np.float32).reshape(expected_step_inputs.shape)
        actual_new_tail = np.fromfile(str(out_prefix) + ".new_conv_tail.f32", dtype=np.float32).reshape(expected_new_tail.shape)

    _compare("patch_downsample_step_inputs", actual_step_inputs, expected_step_inputs, atol=args.atol, rtol=args.rtol)
    _compare("patch_downsample_new_conv_tail", actual_new_tail, expected_new_tail, atol=args.atol, rtol=args.rtol)


if __name__ == "__main__":
    main()

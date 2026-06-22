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
    if not np.all(np.isfinite(actual)):
        raise AssertionError(f"{name}: actual contains non-finite values")
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    max_abs = float(diff.max()) if diff.size else 0.0
    mean_abs = float(diff.mean()) if diff.size else 0.0
    print(f"dots.tts.cpp.parity.{name} shape={actual.shape} max_abs={max_abs:.9g} mean_abs={mean_abs:.9g}")
    if not np.allclose(actual, expected, atol=atol, rtol=rtol):
        index = tuple(int(i) for i in np.unravel_index(int(np.argmax(diff)), diff.shape))
        raise AssertionError(
            f"{name}: mismatch max_abs={max_abs} index={index} "
            f"actual={float(actual[index]):.9g} expected={float(expected[index]):.9g}"
        )


def _load_latent_stats(model: Path, latent_dim: int) -> tuple[np.ndarray, np.ndarray]:
    # Reuse the existing C++ latent-contract fixture output shape indirectly when
    # this checker is run from smoke? No: keep this pure and read stats through
    # the Python GGUF loader only if available. The fallback values are rejected.
    import sys

    repo = Path("/root/code/ggbond")
    py_project = repo / "projects/dots-tts-ggml-py"
    for path in (repo, py_project):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import ggbond
    from dots_tts_ggml_py.runtime.core import DotsTtsRuntime

    with ggbond.Session("cpu", n_threads=4, device=0) as session:
        runtime = DotsTtsRuntime.from_gguf(session, str(model))
        mean, var = runtime.load_latent_stats()
    mean = np.asarray(mean, dtype=np.float32).reshape(-1)
    var = np.asarray(var, dtype=np.float32).reshape(-1)
    if mean.shape != (latent_dim,) or var.shape != (latent_dim,):
        raise AssertionError(f"latent stats shape mismatch mean={mean.shape} var={var.shape}")
    return mean, var


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=60743)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-6)
    args = parser.parse_args()

    if args.frames <= args.patch_size:
        raise ValueError("frames must be greater than patch_size")
    if (args.frames - args.patch_size) % args.patch_size != 0:
        raise ValueError("frames - patch_size must be divisible by patch_size")

    rng = np.random.default_rng(int(args.seed))
    mean_part = rng.standard_normal((args.frames, args.latent_dim), dtype=np.float32) * np.float32(0.2)
    log_std_part = rng.standard_normal((args.frames, args.latent_dim), dtype=np.float32) * np.float32(0.05)
    distribution = np.ascontiguousarray(np.concatenate([mean_part, log_std_part], axis=1).astype(np.float32, copy=False))
    noise = np.ascontiguousarray(rng.standard_normal((args.frames, args.latent_dim), dtype=np.float32))
    latent_mean, latent_var = _load_latent_stats(args.model, args.latent_dim)

    sampled = (mean_part + noise * np.exp(log_std_part, dtype=np.float32)).astype(np.float32, copy=False)
    prompt_latents = np.ascontiguousarray(sampled[: -args.patch_size])
    normalized = (prompt_latents - latent_mean.reshape(1, -1)) / np.sqrt(latent_var.reshape(1, -1), dtype=np.float32)
    patch_count = int(normalized.shape[0] // args.patch_size)
    prompt_patches = np.ascontiguousarray(normalized.reshape(patch_count, args.patch_size, args.latent_dim))

    with tempfile.TemporaryDirectory(prefix="dots_tts_prompt_latent_sampling_") as tmp:
        tmp_path = Path(tmp)
        distribution_path = tmp_path / "distribution.f32"
        noise_path = tmp_path / "noise.f32"
        out_prefix = tmp_path / "out"
        distribution.tofile(distribution_path)
        noise.tofile(noise_path)
        subprocess.run(
            [
                str(args.binary),
                "--model",
                str(args.model),
                "--distribution",
                str(distribution_path),
                "--noise",
                str(noise_path),
                "--frames",
                str(args.frames),
                "--out-prefix",
                str(out_prefix),
                "--backend",
                str(args.backend),
                "--threads",
                str(args.threads),
                "--device",
                str(args.device),
            ],
            check=True,
        )
        actual_patches = _read_f32(tmp_path / "out.prompt_patches.f32").reshape(prompt_patches.shape)
        actual_latents = _read_f32(tmp_path / "out.prompt_latents.f32").reshape(prompt_latents.shape)
        meta = np.fromfile(tmp_path / "out.meta.i64", dtype=np.int64)

    if meta.shape != (2,) or int(meta[0]) != patch_count or int(meta[1]) != int(prompt_latents.shape[0]):
        raise AssertionError(f"prompt latent meta mismatch actual={meta} expected={(patch_count, prompt_latents.shape[0])}")
    _compare("prompt_latent_sampling_latents", actual_latents, prompt_latents, atol=args.atol, rtol=args.rtol)
    _compare("prompt_latent_sampling_patches", actual_patches, prompt_patches, atol=args.atol, rtol=args.rtol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

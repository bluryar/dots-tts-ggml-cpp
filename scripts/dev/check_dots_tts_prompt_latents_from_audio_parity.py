#!/usr/bin/env python3
# /// script
# dependencies = ["numpy", "pydantic", "safetensors"]
# ///
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path("/root/code/ggbond")
PY_PROJECT = REPO_ROOT / "projects/dots-tts-ggml-py"
for path in (REPO_ROOT, PY_PROJECT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import ggbond

from dots_tts_ggml_py.paths import DEFAULT_GGUF_PATH
from dots_tts_ggml_py.runtime.core import DotsTtsRuntime
from dots_tts_ggml_py.runtime.prompt import (
    extract_prompt_latent_distribution_ggml,
    load_prompt_audio_np,
)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check dots.tts.cpp prompt audio -> AudioVAE distribution helper parity",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--binary", required=True)
    parser.add_argument("--audio", default="/root/code/ggbond/models/test.wav")
    parser.add_argument("--model", default=str(DEFAULT_GGUF_PATH))
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--atol", type=float, default=8e-5)
    parser.add_argument("--rtol", type=float, default=8e-5)
    return parser


def _pad_prompt_audio(waveform: np.ndarray, *, patch_size: int, hop_size: int) -> np.ndarray:
    multiple = int(patch_size) * int(hop_size)
    target_len = int(math.ceil(int(waveform.shape[0]) / float(multiple)) * multiple)
    if target_len <= 0:
        target_len = multiple
    if target_len > int(waveform.shape[0]):
        waveform = np.pad(waveform, (0, target_len - int(waveform.shape[0])), mode="constant")
    return np.ascontiguousarray(waveform.astype(np.float32, copy=False))


def _compare(name: str, actual: np.ndarray, expected: np.ndarray, atol: float, rtol: float) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(f"{name} shape mismatch actual={actual.shape} expected={expected.shape}")
    if not np.all(np.isfinite(actual)):
        raise AssertionError(f"{name} contains non-finite values")
    if not np.allclose(actual, expected, atol=atol, rtol=rtol):
        diff = np.abs(actual - expected)
        index = tuple(int(i) for i in np.unravel_index(int(np.argmax(diff)), diff.shape))
        raise AssertionError(
            f"{name} mismatch max_abs={float(diff.max()):.9g} "
            f"atol={atol:g} rtol={rtol:g} index={index} "
            f"actual={float(actual[index]):.9g} expected={float(expected[index]):.9g}"
        )


def main() -> None:
    args = get_parser().parse_args()
    with ggbond.Session(str(args.backend), n_threads=int(args.threads), device=int(args.device)) as session:
        runtime = DotsTtsRuntime.from_gguf(session, str(Path(args.model)))
        hop_size = 1
        for rate in runtime.spec.vocoder.upsample_rates:
            hop_size *= int(rate)
        waveform, original_samples, _sample_rate = load_prompt_audio_np(
            str(Path(args.audio)),
            target_sample_rate=int(runtime.spec.vocoder.sample_rate),
        )
        waveform = _pad_prompt_audio(
            np.asarray(waveform, dtype=np.float32).reshape(-1),
            patch_size=int(runtime.spec.patch_size),
            hop_size=int(hop_size),
        )
        expected_distribution = extract_prompt_latent_distribution_ggml(runtime, waveform)

    with tempfile.TemporaryDirectory(prefix="dots_tts_prompt_latents_from_audio_") as tmp:
        tmp_path = Path(tmp)
        patches_path = tmp_path / "patches.f32"
        latents_path = tmp_path / "latents.f32"
        distribution_path = tmp_path / "distribution.f32"
        meta_path = tmp_path / "meta.i64"
        subprocess.run(
            [
                str(args.binary),
                "--model",
                str(args.model),
                "--audio",
                str(args.audio),
                "--patches",
                str(patches_path),
                "--latents",
                str(latents_path),
                "--distribution",
                str(distribution_path),
                "--meta",
                str(meta_path),
                "--seed",
                str(args.seed),
                "--backend",
                str(args.backend),
                "--threads",
                str(args.threads),
                "--device",
                str(args.device),
            ],
            check=True,
        )
        meta = np.fromfile(meta_path, dtype=np.int64)
        if meta.shape != (6,):
            raise AssertionError(f"prompt latents meta shape mismatch: {meta.shape}")
        patch_count, latent_frames, distribution_frames, cpp_original, padded_samples, sample_rate = [int(x) for x in meta]
        expected_frames = int(expected_distribution.shape[0])
        if distribution_frames != expected_frames:
            raise AssertionError(f"distribution frame mismatch actual={distribution_frames} expected={expected_frames}")
        if sample_rate != int(runtime.spec.vocoder.sample_rate):
            raise AssertionError(f"sample_rate mismatch actual={sample_rate} expected={runtime.spec.vocoder.sample_rate}")
        if cpp_original != int(original_samples):
            raise AssertionError(f"original sample mismatch actual={cpp_original} expected={original_samples}")
        if padded_samples != int(waveform.shape[0]):
            raise AssertionError(f"padded sample mismatch actual={padded_samples} expected={waveform.shape[0]}")
        expected_latent_frames = expected_frames - int(runtime.spec.patch_size)
        expected_patch_count = expected_latent_frames // int(runtime.spec.patch_size)
        if latent_frames != expected_latent_frames or patch_count != expected_patch_count:
            raise AssertionError(
                "prompt latent shape meta mismatch "
                f"actual_patch_count={patch_count} expected={expected_patch_count} "
                f"actual_latent_frames={latent_frames} expected={expected_latent_frames}"
            )
        actual_distribution = np.fromfile(distribution_path, dtype=np.float32).reshape(expected_distribution.shape)
        patches = np.fromfile(patches_path, dtype=np.float32)
        latents = np.fromfile(latents_path, dtype=np.float32)

    _compare("prompt_latents_from_audio.distribution", actual_distribution, expected_distribution, float(args.atol), float(args.rtol))
    expected_patch_values = expected_patch_count * int(runtime.spec.patch_size) * int(runtime.spec.latent_dim)
    if patches.size != expected_patch_values or latents.size != expected_patch_values:
        raise AssertionError(
            f"sampled prompt output size mismatch patches={patches.size} latents={latents.size} expected={expected_patch_values}"
        )
    if not np.all(np.isfinite(patches)) or not np.all(np.isfinite(latents)):
        raise AssertionError("sampled prompt outputs contain non-finite values")
    diff = np.abs(actual_distribution - expected_distribution)
    print(
        "dots.tts.cpp.parity.prompt_latents_from_audio ok "
        f"backend={args.backend} distribution_shape={actual_distribution.shape} "
        f"patch_count={expected_patch_count} max_abs={float(diff.max()):.9g}"
    )


if __name__ == "__main__":
    main()

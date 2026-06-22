#!/usr/bin/env -S uv run --project /root/code/ggbond/projects/dots-tts-ggml-py --with safetensors --with torch --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "safetensors", "torch"]
# ///
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from check_dots_tts_vocoder_front_parity import (
    DEFAULT_MODEL,
    DEFAULT_VOCODER,
    _compare,
    _torch_activation_downsample_source_order,
    _torch_activation_upsample_source_order,
    _torch_conv1d_source_order,
    _torch_conv1d_source_order_padded,
    _torch_conv_transpose1d_source_order,
    _torch_decoder_inputs,
    _torch_resblock_stage_source_order,
    _torch_snake_beta_source_order,
)


def _run_cpp(
    binary: Path,
    model: Path,
    latents: np.ndarray,
    frames: int,
    tmp_path: Path,
    *,
    backend: str,
    threads: int,
    device: int,
) -> np.ndarray:
    in_path = tmp_path / "latents.f32"
    out_path = tmp_path / "waveform.f32"
    np.ascontiguousarray(latents, dtype=np.float32).tofile(in_path)
    subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--latents",
            str(in_path),
            "--frames",
            str(frames),
            "--out",
            str(out_path),
            "--backend",
            backend,
            "--threads",
            str(threads),
            "--device",
            str(device),
        ],
        check=True,
    )
    return np.fromfile(out_path, dtype=np.float32)


def _torch_full_vocoder(state: dict, latents: np.ndarray, *, lstm_layers: int) -> np.ndarray:
    current = _torch_decoder_inputs(state, latents, lstm_layers)
    current = _torch_conv1d_source_order(state, "decoder.conv_pre", current, padding=2)
    rates = [10, 6, 4, 2, 2, 2]
    for stage, rate in enumerate(rates):
        current = _torch_conv_transpose1d_source_order(
            state,
            f"decoder.ups.{stage}.0",
            current,
            stride=rate,
            trim_right=rate,
        )
        current = _torch_resblock_stage_source_order(state, stage, current)
    current = _torch_activation_upsample_source_order(state, "decoder.activation_post", current)
    current = _torch_snake_beta_source_order(state, "decoder.activation_post", current)
    current = _torch_activation_downsample_source_order(state, "decoder.activation_post", current)
    current = _torch_conv1d_source_order_padded(
        state,
        "decoder.conv_post",
        current,
        padding=0,
        left_padding=int(state["decoder.conv_post.weight"].shape[-1]) - 1,
    )
    return np.clip(current.reshape(-1), -1.0, 1.0).astype(np.float32, copy=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--vocoder", type=Path, default=DEFAULT_VOCODER)
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--lstm-layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=60624)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--atol", type=float, default=8.0e-5)
    parser.add_argument("--rtol", type=float, default=8.0e-5)
    args = parser.parse_args()

    if args.frames <= 0 or args.frames % 4 != 0:
        raise ValueError("--frames must be a positive multiple of dots.tts patch_size=4")
    if args.backend == "cuda":
        print(
            "dots.tts.cpp.parity.note CUDA strict parity may require "
            "NVIDIA_TF32_OVERRIDE=0; TF32 can raise waveform max_abs into the 1e-4 range."
        )
    rng = np.random.default_rng(args.seed)
    latents = rng.standard_normal((args.frames, args.latent_dim), dtype=np.float32)
    state = load_file(str(args.vocoder), device="cpu")
    expected = _torch_full_vocoder(state, latents, lstm_layers=args.lstm_layers)
    with tempfile.TemporaryDirectory(prefix="dots_tts_vocoder_full_") as tmp:
        actual = _run_cpp(
            args.binary,
            args.model,
            latents,
            args.frames,
            Path(tmp),
            backend=args.backend,
            threads=args.threads,
            device=args.device,
        )

    if not np.isfinite(actual).all():
        raise AssertionError("C++ full vocoder waveform contains non-finite values")
    checksum_actual = float(actual.astype(np.float64).sum())
    checksum_expected = float(expected.astype(np.float64).sum())
    print(
        "dots.tts.cpp.parity.vocoder_full_checksum "
        f"actual={checksum_actual:.9g} expected={checksum_expected:.9g} "
        f"delta={abs(checksum_actual - checksum_expected):.9g}"
    )
    _compare("vocoder_full_waveform", actual, expected, atol=args.atol, rtol=args.rtol)
    head = min(64, actual.size)
    tail = min(64, actual.size)
    _compare("vocoder_full_waveform_head64", actual[:head], expected[:head], atol=args.atol, rtol=args.rtol)
    _compare("vocoder_full_waveform_tail64", actual[-tail:], expected[-tail:], atol=args.atol, rtol=args.rtol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

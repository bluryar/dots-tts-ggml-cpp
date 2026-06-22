#!/usr/bin/env -S uv run --no-project --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np


DEFAULT_MODEL = Path("/root/code/ggbond/models/dots-tts-base-f32.gguf")
DEFAULT_FIXTURE = Path("/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/scheduler_latent_f32/fixture.npz")


def _compare(name: str, actual: np.ndarray, expected: np.ndarray, *, atol: float, rtol: float) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape mismatch actual={actual.shape} expected={expected.shape}")
    if actual.dtype == np.uint8 or actual.dtype == np.int32:
        diff = np.abs(actual.astype(np.int64) - expected.astype(np.int64))
        max_abs = int(diff.max()) if diff.size else 0
        print(f"dots.tts.cpp.parity.{name} shape={actual.shape} max_abs={max_abs}")
        if not np.array_equal(actual, expected):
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


def _read_f32(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    return np.fromfile(path, dtype=np.float32).reshape(shape)


def _read_i32(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    return np.fromfile(path, dtype=np.int32).reshape(shape)


def _read_u8(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    return np.fromfile(path, dtype=np.uint8).reshape(shape)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--atol", type=float, default=3.0e-5)
    parser.add_argument("--rtol", type=float, default=3.0e-5)
    args = parser.parse_args()

    binary = args.binary or (args.build_dir / "dots-tts-scheduler-latent-fixture")
    summary_path = args.summary or (args.fixture.parent / "summary.json")
    summary = json.loads(summary_path.read_text())
    max_audio_patches = int(summary["max_audio_tokens"])
    guidance_scale = float(summary["guidance_scale"])

    with tempfile.TemporaryDirectory(prefix="dots_tts_scheduler_latent_") as tmp:
        tmp_path = Path(tmp)
        out_prefix = tmp_path / "out"
        with np.load(args.fixture) as fixture:
            paths = {
                "token_ids": tmp_path / "prefill_tokens.i32",
                "positions": tmp_path / "prefill_positions.i32",
                "z0": tmp_path / "z0.f32",
                "time_hiddens": tmp_path / "time_hiddens.f32",
            }
            np.ascontiguousarray(fixture["input_prefill_token_ids"], dtype=np.int32).tofile(paths["token_ids"])
            np.ascontiguousarray(fixture["input_prefill_positions"], dtype=np.int32).tofile(paths["positions"])
            np.ascontiguousarray(fixture["input_noise_z0"], dtype=np.float32).tofile(paths["z0"])
            np.ascontiguousarray(fixture["input_time_hiddens"], dtype=np.float32).tofile(paths["time_hiddens"])

            cmd = [
                str(binary),
                "--model",
                str(args.model),
                "--token-ids",
                str(paths["token_ids"]),
                "--positions",
                str(paths["positions"]),
                "--z0",
                str(paths["z0"]),
                "--time-hiddens",
                str(paths["time_hiddens"]),
                "--guidance-scale",
                repr(guidance_scale),
                "--max-audio-patches",
                str(max_audio_patches),
                "--out-prefix",
                str(out_prefix),
                "--threads",
                str(args.threads),
            ]
            if "input_global_condition" in fixture:
                global_path = tmp_path / "global_condition.f32"
                np.ascontiguousarray(fixture["input_global_condition"], dtype=np.float32).tofile(global_path)
                cmd.extend(["--global-condition", str(global_path)])
            subprocess.run(cmd, check=True)

            _compare("scheduler_latent_prefill_hidden", _read_f32(out_prefix.with_suffix(".prefill_hidden.f32"), fixture["torch_prefill_hidden"].shape), fixture["torch_prefill_hidden"], atol=args.atol, rtol=args.rtol)
            _compare("scheduler_latent_prefill_logits", _read_f32(out_prefix.with_suffix(".prefill_logits.f32"), fixture["torch_prefill_logits"].shape), fixture["torch_prefill_logits"], atol=args.atol, rtol=args.rtol)
            _compare("scheduler_latent_projected_hidden", _read_f32(out_prefix.with_suffix(".projected_hidden.f32"), fixture["torch_projected_hidden"].shape), fixture["torch_projected_hidden"], atol=args.atol, rtol=args.rtol)
            _compare("scheduler_latent_null_projected_hidden", _read_f32(out_prefix.with_suffix(".null_projected_hidden.f32"), fixture["torch_null_projected_hidden"].shape), fixture["torch_null_projected_hidden"], atol=args.atol, rtol=args.rtol)
            _compare("scheduler_latent_fm_input_sequence", _read_f32(out_prefix.with_suffix(".fm_input_sequence.f32"), fixture["torch_fm_input_sequence"].shape), fixture["torch_fm_input_sequence"], atol=args.atol, rtol=args.rtol)
            _compare("scheduler_latent_fm_cfg_sequence", _read_f32(out_prefix.with_suffix(".fm_cfg_sequence.f32"), fixture["torch_fm_cfg_sequence"].shape), fixture["torch_fm_cfg_sequence"], atol=args.atol, rtol=args.rtol)
            _compare("scheduler_latent_fm_attn_mask", _read_u8(out_prefix.with_suffix(".fm_attention_mask.u8"), fixture["torch_fm_attn_mask"].shape), fixture["torch_fm_attn_mask"].astype(np.uint8), atol=0.0, rtol=0.0)
            _compare("scheduler_latent_fm_positions", _read_i32(out_prefix.with_suffix(".fm_positions.i32"), fixture["torch_fm_pos_ids"].shape), fixture["torch_fm_pos_ids"].astype(np.int32), atol=0.0, rtol=0.0)
            _compare("scheduler_latent_z_projected_000", _read_f32(out_prefix.with_suffix(".z_projected.0.f32"), fixture["torch_z_projected_000"].shape), fixture["torch_z_projected_000"], atol=args.atol, rtol=args.rtol)
            _compare("scheduler_latent_velocity_000", _read_f32(out_prefix.with_suffix(".velocity.0.f32"), fixture["torch_velocity_000"].shape), fixture["torch_velocity_000"], atol=args.atol, rtol=args.rtol)
            _compare("scheduler_latent_z_after_000", _read_f32(out_prefix.with_suffix(".z_after.0.f32"), fixture["torch_z_after_000"].shape), fixture["torch_z_after_000"], atol=args.atol, rtol=args.rtol)
            _compare("scheduler_latent_audio_patch_normalized", _read_f32(out_prefix.with_suffix(".audio_patch_normalized.f32"), fixture["torch_audio_patch_normalized"].shape), fixture["torch_audio_patch_normalized"], atol=args.atol, rtol=args.rtol)
            _compare("scheduler_latent_audio_patch_denormalized", _read_f32(out_prefix.with_suffix(".audio_patch_denormalized.f32"), fixture["torch_audio_patch_denormalized"].shape), fixture["torch_audio_patch_denormalized"], atol=args.atol, rtol=args.rtol)
            _compare("scheduler_latent_patch_embedding", _read_f32(out_prefix.with_suffix(".patch_embedding.f32"), fixture["torch_patch_embedding"].shape), fixture["torch_patch_embedding"], atol=args.atol, rtol=args.rtol)
            _compare("scheduler_latent_patch_conv_tail", _read_f32(out_prefix.with_suffix(".patch_conv_tail.f32"), fixture["torch_patch_conv_tail"].shape), fixture["torch_patch_conv_tail"], atol=args.atol, rtol=args.rtol)
            _compare("scheduler_latent_feedback_hidden", _read_f32(out_prefix.with_suffix(".feedback_hidden.f32"), fixture["torch_feedback_hidden"].shape), fixture["torch_feedback_hidden"], atol=args.atol, rtol=args.rtol)
            _compare("scheduler_latent_feedback_logits", _read_f32(out_prefix.with_suffix(".feedback_logits.f32"), fixture["torch_feedback_logits"].shape), fixture["torch_feedback_logits"], atol=args.atol, rtol=args.rtol)

            for layer in (0, 1, 23):
                suffix = f"{layer:03d}"
                _compare(f"scheduler_latent_patch_layer{layer}_current_key", _read_f32(out_prefix.with_suffix(f".patch_cache_key.{layer}.f32"), fixture[f"torch_patch_current_key_{suffix}"].shape), fixture[f"torch_patch_current_key_{suffix}"], atol=args.atol, rtol=args.rtol)
                _compare(f"scheduler_latent_patch_layer{layer}_current_value", _read_f32(out_prefix.with_suffix(f".patch_cache_value.{layer}.f32"), fixture[f"torch_patch_current_value_{suffix}"].shape), fixture[f"torch_patch_current_value_{suffix}"], atol=args.atol, rtol=args.rtol)
            for layer in (0, 1, 27):
                suffix = f"{layer:03d}"
                expected_key = fixture[f"torch_feedback_current_key_{suffix}"]
                expected_value = fixture[f"torch_feedback_current_value_{suffix}"]
                llm_key = np.fromfile(out_prefix.with_suffix(f".llm_cache_key.{layer}.f32"), dtype=np.float32).reshape((-1,) + expected_key.shape[1:])
                llm_value = np.fromfile(out_prefix.with_suffix(f".llm_cache_value.{layer}.f32"), dtype=np.float32).reshape((-1,) + expected_value.shape[1:])
                _compare(f"scheduler_latent_feedback_layer{layer}_current_key", llm_key[-expected_key.shape[0] :], expected_key, atol=args.atol, rtol=args.rtol)
                _compare(f"scheduler_latent_feedback_layer{layer}_current_value", llm_value[-expected_value.shape[0] :], expected_value, atol=args.atol, rtol=args.rtol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

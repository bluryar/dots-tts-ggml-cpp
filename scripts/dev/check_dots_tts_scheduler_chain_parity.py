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
DEFAULT_FIXTURE = Path("/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/scheduler_chain_f32/fixture.npz")


def _compare(name: str, actual: np.ndarray, expected: np.ndarray, *, atol: float, rtol: float) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape mismatch actual={actual.shape} expected={expected.shape}")
    if actual.dtype == np.uint8 or actual.dtype == np.int32:
        max_abs = int(np.abs(actual.astype(np.int64) - expected.astype(np.int64)).max()) if actual.size else 0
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


def _step_path(prefix: Path, suffix: str) -> Path:
    return Path(str(prefix) + suffix)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--atol", type=float, default=1.0e-4)
    parser.add_argument("--rtol", type=float, default=1.0e-4)
    args = parser.parse_args()

    binary = args.binary or (args.build_dir / "dots-tts-scheduler-chain-fixture")
    summary_path = args.summary or (args.fixture.parent / "summary.json")
    summary = json.loads(summary_path.read_text())
    step_count = int(summary["max_audio_tokens"])
    guidance_scale = float(summary["guidance_scale"])

    with tempfile.TemporaryDirectory(prefix="dots_tts_scheduler_chain_") as tmp:
        tmp_path = Path(tmp)
        out_prefix = tmp_path / "out"
        with np.load(args.fixture) as fixture:
            paths = {
                "token_ids": tmp_path / "prefill_tokens.i32",
                "positions": tmp_path / "prefill_positions.i32",
                "z0_patches": tmp_path / "z0_patches.f32",
                "time_hiddens": tmp_path / "time_hiddens.f32",
            }
            np.ascontiguousarray(fixture["input_prefill_token_ids"], dtype=np.int32).tofile(paths["token_ids"])
            np.ascontiguousarray(fixture["input_prefill_positions"], dtype=np.int32).tofile(paths["positions"])
            np.ascontiguousarray(fixture["input_noise_z0_patches"], dtype=np.float32).tofile(paths["z0_patches"])
            np.ascontiguousarray(fixture["input_time_hiddens"], dtype=np.float32).tofile(paths["time_hiddens"])
            cmd = [
                str(binary),
                "--model", str(args.model),
                "--token-ids", str(paths["token_ids"]),
                "--positions", str(paths["positions"]),
                "--z0-patches", str(paths["z0_patches"]),
                "--time-hiddens", str(paths["time_hiddens"]),
                "--guidance-scale", repr(guidance_scale),
                "--max-audio-patches", str(step_count),
                "--out-prefix", str(out_prefix),
                "--threads", str(args.threads),
            ]
            if "input_global_condition" in fixture:
                global_path = tmp_path / "global_condition.f32"
                np.ascontiguousarray(fixture["input_global_condition"], dtype=np.float32).tofile(global_path)
                cmd.extend(["--global-condition", str(global_path)])
            subprocess.run(cmd, check=True)

            _compare("scheduler_chain_prefill_hidden", _read_f32(out_prefix.with_suffix(".prefill_hidden.f32"), fixture["torch_prefill_hidden"].shape), fixture["torch_prefill_hidden"], atol=args.atol, rtol=args.rtol)
            _compare("scheduler_chain_prefill_logits", _read_f32(out_prefix.with_suffix(".prefill_logits.f32"), fixture["torch_prefill_logits"].shape), fixture["torch_prefill_logits"], atol=args.atol, rtol=args.rtol)
            _compare("scheduler_chain_initial_projected_hidden", _read_f32(out_prefix.with_suffix(".initial_projected_hidden.f32"), fixture["torch_initial_projected_hidden"].shape), fixture["torch_initial_projected_hidden"], atol=args.atol, rtol=args.rtol)
            _compare("scheduler_chain_initial_null_projected_hidden", _read_f32(out_prefix.with_suffix(".initial_null_projected_hidden.f32"), fixture["torch_initial_null_projected_hidden"].shape), fixture["torch_initial_null_projected_hidden"], atol=args.atol, rtol=args.rtol)

            for step in range(step_count):
                prefix = out_prefix.parent / f"{out_prefix.name}.step.{step}"
                key_prefix = f"torch_step_{step:03d}"
                _compare(f"scheduler_chain_step{step}_fm_input_sequence", _read_f32(_step_path(prefix, ".fm_input_sequence.f32"), fixture[f"{key_prefix}_fm_input_sequence"].shape), fixture[f"{key_prefix}_fm_input_sequence"], atol=args.atol, rtol=args.rtol)
                _compare(f"scheduler_chain_step{step}_fm_cfg_sequence", _read_f32(_step_path(prefix, ".fm_cfg_sequence.f32"), fixture[f"{key_prefix}_fm_cfg_sequence"].shape), fixture[f"{key_prefix}_fm_cfg_sequence"], atol=args.atol, rtol=args.rtol)
                _compare(f"scheduler_chain_step{step}_fm_attn_mask", _read_u8(_step_path(prefix, ".fm_attention_mask.u8"), fixture[f"{key_prefix}_fm_attn_mask"].shape), fixture[f"{key_prefix}_fm_attn_mask"].astype(np.uint8), atol=0.0, rtol=0.0)
                _compare(f"scheduler_chain_step{step}_fm_positions", _read_i32(_step_path(prefix, ".fm_positions.i32"), fixture[f"{key_prefix}_fm_pos_ids"].shape), fixture[f"{key_prefix}_fm_pos_ids"].astype(np.int32), atol=0.0, rtol=0.0)
                _compare(f"scheduler_chain_step{step}_z_projected_000", _read_f32(_step_path(prefix, ".z_projected.0.f32"), fixture[f"{key_prefix}_z_projected_000"].shape), fixture[f"{key_prefix}_z_projected_000"], atol=args.atol, rtol=args.rtol)
                _compare(f"scheduler_chain_step{step}_velocity_000", _read_f32(_step_path(prefix, ".velocity.0.f32"), fixture[f"{key_prefix}_velocity_000"].shape), fixture[f"{key_prefix}_velocity_000"], atol=args.atol, rtol=args.rtol)
                _compare(f"scheduler_chain_step{step}_z_after_000", _read_f32(_step_path(prefix, ".z_after.0.f32"), fixture[f"{key_prefix}_z_after_000"].shape), fixture[f"{key_prefix}_z_after_000"], atol=args.atol, rtol=args.rtol)
                _compare(f"scheduler_chain_step{step}_audio_patch_normalized", _read_f32(_step_path(prefix, ".audio_patch_normalized.f32"), fixture[f"{key_prefix}_audio_patch_normalized"].shape), fixture[f"{key_prefix}_audio_patch_normalized"], atol=args.atol, rtol=args.rtol)
                _compare(f"scheduler_chain_step{step}_audio_patch_denormalized", _read_f32(_step_path(prefix, ".audio_patch_denormalized.f32"), fixture[f"{key_prefix}_audio_patch_denormalized"].shape), fixture[f"{key_prefix}_audio_patch_denormalized"], atol=args.atol, rtol=args.rtol)
                _compare(f"scheduler_chain_step{step}_history_projected", _read_f32(_step_path(prefix, ".history_projected.f32"), fixture[f"{key_prefix}_history_projected"].shape), fixture[f"{key_prefix}_history_projected"], atol=args.atol, rtol=args.rtol)
                _compare(f"scheduler_chain_step{step}_patch_embedding", _read_f32(_step_path(prefix, ".patch_embedding.f32"), fixture[f"{key_prefix}_patch_embedding"].shape), fixture[f"{key_prefix}_patch_embedding"], atol=args.atol, rtol=args.rtol)
                _compare(f"scheduler_chain_step{step}_patch_conv_tail", _read_f32(_step_path(prefix, ".patch_conv_tail.f32"), fixture[f"{key_prefix}_patch_conv_tail"].shape), fixture[f"{key_prefix}_patch_conv_tail"], atol=args.atol, rtol=args.rtol)
                _compare(f"scheduler_chain_step{step}_feedback_hidden", _read_f32(_step_path(prefix, ".feedback_hidden.f32"), fixture[f"{key_prefix}_feedback_hidden"].shape), fixture[f"{key_prefix}_feedback_hidden"], atol=args.atol, rtol=args.rtol)
                _compare(f"scheduler_chain_step{step}_feedback_logits", _read_f32(_step_path(prefix, ".feedback_logits.f32"), fixture[f"{key_prefix}_feedback_logits"].shape), fixture[f"{key_prefix}_feedback_logits"], atol=args.atol, rtol=args.rtol)
                if f"{key_prefix}_next_projected_hidden" in fixture:
                    _compare(f"scheduler_chain_step{step}_next_projected_hidden", _read_f32(_step_path(prefix, ".appended_projected_hidden.f32"), fixture[f"{key_prefix}_next_projected_hidden"].shape), fixture[f"{key_prefix}_next_projected_hidden"], atol=args.atol, rtol=args.rtol)
                    _compare(f"scheduler_chain_step{step}_next_null_projected_hidden", _read_f32(_step_path(prefix, ".appended_null_projected_hidden.f32"), fixture[f"{key_prefix}_next_null_projected_hidden"].shape), fixture[f"{key_prefix}_next_null_projected_hidden"], atol=args.atol, rtol=args.rtol)
                for layer in (0, 1, 23):
                    suffix = f"{layer:03d}"
                    _compare(f"scheduler_chain_step{step}_patch_layer{layer}_cache_key", _read_f32(_step_path(prefix, f".patch_cache_key.{layer}.f32"), fixture[f"{key_prefix}_patch_cache_key_{suffix}"].shape), fixture[f"{key_prefix}_patch_cache_key_{suffix}"], atol=args.atol, rtol=args.rtol)
                    _compare(f"scheduler_chain_step{step}_patch_layer{layer}_cache_value", _read_f32(_step_path(prefix, f".patch_cache_value.{layer}.f32"), fixture[f"{key_prefix}_patch_cache_value_{suffix}"].shape), fixture[f"{key_prefix}_patch_cache_value_{suffix}"], atol=args.atol, rtol=args.rtol)
                for layer in (0, 1, 27):
                    suffix = f"{layer:03d}"
                    _compare(f"scheduler_chain_step{step}_llm_layer{layer}_cache_key", _read_f32(_step_path(prefix, f".llm_cache_key.{layer}.f32"), fixture[f"{key_prefix}_llm_cache_key_{suffix}"].shape), fixture[f"{key_prefix}_llm_cache_key_{suffix}"], atol=args.atol, rtol=args.rtol)
                    _compare(f"scheduler_chain_step{step}_llm_layer{layer}_cache_value", _read_f32(_step_path(prefix, f".llm_cache_value.{layer}.f32"), fixture[f"{key_prefix}_llm_cache_value_{suffix}"].shape), fixture[f"{key_prefix}_llm_cache_value_{suffix}"], atol=args.atol, rtol=args.rtol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

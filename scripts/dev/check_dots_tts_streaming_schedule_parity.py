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
DEFAULT_FIXTURE = Path("/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/scheduler_interleave_f32/fixture.npz")


def _compare(name: str, actual: np.ndarray, expected: np.ndarray, *, atol: float, rtol: float) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape mismatch actual={actual.shape} expected={expected.shape}")
    if actual.dtype == np.int32 or actual.dtype == np.uint8 or actual.dtype == np.bool_:
        if not np.array_equal(actual.astype(expected.dtype, copy=False), expected):
            raise AssertionError(f"{name}: integer/bool mismatch actual={actual} expected={expected}")
        print(f"dots.tts.cpp.parity.{name} shape={actual.shape} match=True")
        return
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    denom = np.maximum(np.abs(expected.astype(np.float64)), 1.0e-12)
    max_abs = float(diff.max()) if diff.size else 0.0
    mean_abs = float(diff.mean()) if diff.size else 0.0
    max_rel = float((diff / denom).max()) if diff.size else 0.0
    print(f"dots.tts.cpp.parity.{name} shape={actual.shape} max_abs={max_abs:.9g} mean_abs={mean_abs:.9g} max_rel={max_rel:.9g}")
    if not np.allclose(actual, expected, atol=atol, rtol=rtol):
        raise AssertionError(f"{name}: mismatch max_abs={max_abs} max_rel={max_rel}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--atol", type=float, default=1.0e-4)
    parser.add_argument("--rtol", type=float, default=1.0e-4)
    args = parser.parse_args()

    summary_path = args.summary or (args.fixture.parent / "summary.json")
    summary = json.loads(summary_path.read_text())
    if not summary.get("scheduler_interleave"):
        raise AssertionError("streaming C++ checker currently expects scheduler_interleave fixture")
    audio_ids = np.asarray(summary["audio_placeholder_ids"], dtype=np.int32)
    audio_count = int(summary["max_audio_tokens"])
    with tempfile.TemporaryDirectory(prefix="dots_tts_streaming_") as tmp:
        tmp_path = Path(tmp)
        out_prefix = tmp_path / "out"
        with np.load(args.fixture) as fixture:
            paths = {
                "schedule": tmp_path / "schedule.i32",
                "audio_ids": tmp_path / "audio_ids.i32",
                "z0": tmp_path / "z0_patches.f32",
                "time": tmp_path / "time_hiddens.f32",
            }
            np.ascontiguousarray(fixture["input_generation_schedule_ids"], dtype=np.int32).tofile(paths["schedule"])
            audio_ids.tofile(paths["audio_ids"])
            np.ascontiguousarray(fixture["input_noise_z0_patches"], dtype=np.float32).tofile(paths["z0"])
            np.ascontiguousarray(fixture["input_time_hiddens"], dtype=np.float32).tofile(paths["time"])
            subprocess.run(
                [
                    str(args.binary),
                    "--model", str(args.model),
                    "--schedule-ids", str(paths["schedule"]),
                    "--audio-placeholder-ids", str(paths["audio_ids"]),
                    "--z0-patches", str(paths["z0"]),
                    "--time-hiddens", str(paths["time"]),
                    "--guidance-scale", repr(float(summary["guidance_scale"])),
                    "--eos-threshold", "0.8",
                    "--max-audio-patches", str(audio_count),
                    "--out-prefix", str(out_prefix),
                    "--threads", str(args.threads),
                ],
                check=True,
            )
            _compare(
                "streaming_span_positions",
                np.fromfile(str(out_prefix) + ".span_positions.i32", dtype=np.int32),
                fixture["input_span_positions"].astype(np.int32),
                atol=0.0,
                rtol=0.0,
            )
            _compare(
                "streaming_prefill_hidden",
                np.fromfile(str(out_prefix) + ".prefill_hidden.f32", dtype=np.float32).reshape(fixture["torch_prefill_hidden"].shape),
                fixture["torch_prefill_hidden"],
                atol=args.atol,
                rtol=args.rtol,
            )
            for index in range(audio_count):
                prefix = f"{out_prefix}.audio.{index}"
                expected_prefix = f"torch_audio_{index:03d}"
                _compare(
                    f"streaming_audio{index}_feedback_hidden",
                    np.fromfile(prefix + ".feedback_hidden.f32", dtype=np.float32).reshape(fixture[f"{expected_prefix}_feedback_hidden"].shape),
                    fixture[f"{expected_prefix}_feedback_hidden"],
                    atol=args.atol,
                    rtol=args.rtol,
                )
                _compare(
                    f"streaming_audio{index}_audio_patch_denormalized",
                    np.fromfile(prefix + ".audio_patch_denormalized.f32", dtype=np.float32).reshape(fixture[f"{expected_prefix}_audio_patch_denormalized"].shape),
                    fixture[f"{expected_prefix}_audio_patch_denormalized"],
                    atol=args.atol,
                    rtol=args.rtol,
                )
                _compare(
                    f"streaming_audio{index}_stop",
                    np.fromfile(prefix + ".stop.u8", dtype=np.uint8),
                    np.asarray([False], dtype=np.bool_),
                    atol=0.0,
                    rtol=0.0,
                )
            text_index = 0
            while f"torch_text_{text_index:03d}_hidden" in fixture:
                prefix = f"{out_prefix}.text.{text_index}"
                _compare(
                    f"streaming_text{text_index}_hidden",
                    np.fromfile(prefix + ".hidden.f32", dtype=np.float32).reshape(fixture[f"torch_text_{text_index:03d}_hidden"].shape),
                    fixture[f"torch_text_{text_index:03d}_hidden"],
                    atol=args.atol,
                    rtol=args.rtol,
                )
                _compare(
                    f"streaming_text{text_index}_token_ids",
                    np.fromfile(prefix + ".token_ids.i32", dtype=np.int32),
                    fixture[f"torch_text_{text_index:03d}_token_ids"].astype(np.int32),
                    atol=0.0,
                    rtol=0.0,
                )
                text_index += 1
            counts = np.fromfile(str(out_prefix) + ".event_counts.i32", dtype=np.int32)
            expected_counts = np.asarray([audio_count, text_index, audio_count + text_index], dtype=np.int32)
            _compare("streaming_event_counts", counts, expected_counts, atol=0.0, rtol=0.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

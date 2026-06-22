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
DEFAULT_FIXTURE = Path("/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/dit_solver_f32/fixture.npz")


def _compare(name: str, actual: np.ndarray, expected: np.ndarray, *, atol: float, rtol: float) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape mismatch actual={actual.shape} expected={expected.shape}")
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--atol", type=float, default=8.0e-3)
    parser.add_argument("--rtol", type=float, default=8.0e-3)
    args = parser.parse_args()

    summary_path = args.summary or (args.fixture.parent / "summary.json")
    summary = json.loads(summary_path.read_text())
    solver = summary["solver"]
    step_count = int(solver["num_steps"])
    guidance_scale = float(solver["guidance_scale"])

    with tempfile.TemporaryDirectory(prefix="dots_tts_dit_solver_") as tmp:
        tmp_path = Path(tmp)
        with np.load(args.fixture) as fixture:
            input_sequence = np.ascontiguousarray(fixture["input_sequence"], dtype=np.float32)
            cfg_sequence = np.ascontiguousarray(fixture["input_cfg_sequence"], dtype=np.float32)
            z0 = np.ascontiguousarray(fixture["input_z0"], dtype=np.float32)
            time_hiddens = np.ascontiguousarray(fixture["input_time_hiddens"], dtype=np.float32)
            positions = np.ascontiguousarray(fixture["input_positions"], dtype=np.int32)
            global_condition = np.ascontiguousarray(fixture["input_global_condition"], dtype=np.float32) if "input_global_condition" in fixture else None

            seq_len = int(input_sequence.shape[0])
            paths = {
                "z0": tmp_path / "z0.f32",
                "input_sequence": tmp_path / "input_sequence.f32",
                "cfg_sequence": tmp_path / "cfg_sequence.f32",
                "time_hiddens": tmp_path / "time_hiddens.f32",
                "positions": tmp_path / "positions.i32",
            }
            z0.tofile(paths["z0"])
            input_sequence.tofile(paths["input_sequence"])
            cfg_sequence.tofile(paths["cfg_sequence"])
            time_hiddens.tofile(paths["time_hiddens"])
            positions.tofile(paths["positions"])
            cmd = [
                str(args.binary),
                "--model",
                str(args.model),
                "--z0",
                str(paths["z0"]),
                "--input-sequence",
                str(paths["input_sequence"]),
                "--cfg-sequence",
                str(paths["cfg_sequence"]),
                "--time-hiddens",
                str(paths["time_hiddens"]),
                "--positions",
                str(paths["positions"]),
                "--seq-len",
                str(seq_len),
                "--steps",
                str(step_count),
                "--guidance-scale",
                repr(guidance_scale),
                "--out-prefix",
                str(tmp_path / "out"),
            ]
            if global_condition is not None:
                global_path = tmp_path / "global_condition.f32"
                global_condition.tofile(global_path)
                cmd.extend(["--global-condition", str(global_path)])
            subprocess.run(cmd, check=True)

            final_z = _read_f32(tmp_path / "out.final_z.f32", fixture["torch_final_z"].shape)
            _compare("dit_solver_final_z", final_z, fixture["torch_final_z"], atol=args.atol, rtol=args.rtol)
            for step in range(step_count):
                suffix = str(step)
                velocity_expected = fixture[f"torch_velocity_{step:03d}"]
                z_after_expected = fixture[f"torch_z_after_{step:03d}"]
                z_projected_expected = fixture[f"torch_z_projected_{step:03d}"]
                _compare(
                    f"dit_solver_velocity_{step:03d}",
                    _read_f32(tmp_path / f"out.velocity.{suffix}.f32", velocity_expected.shape),
                    velocity_expected,
                    atol=args.atol,
                    rtol=args.rtol,
                )
                _compare(
                    f"dit_solver_z_after_{step:03d}",
                    _read_f32(tmp_path / f"out.z_after.{suffix}.f32", z_after_expected.shape),
                    z_after_expected,
                    atol=args.atol,
                    rtol=args.rtol,
                )
                _compare(
                    f"dit_solver_z_projected_{step:03d}",
                    _read_f32(tmp_path / f"out.z_projected.{suffix}.f32", z_projected_expected.shape),
                    z_projected_expected,
                    atol=args.atol,
                    rtol=args.rtol,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

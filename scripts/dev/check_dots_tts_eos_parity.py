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
DEFAULT_FIXTURE = Path("/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/eos_predictor_f32/fixture.npz")


def _compare(name: str, actual: np.ndarray, expected: np.ndarray, *, atol: float, rtol: float) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape mismatch actual={actual.shape} expected={expected.shape}")
    if actual.dtype == np.uint8 or actual.dtype == np.bool_:
        actual_bool = actual.astype(np.bool_)
        expected_bool = expected.astype(np.bool_)
        print(f"dots.tts.cpp.parity.{name} shape={actual.shape} match={bool(np.array_equal(actual_bool, expected_bool))}")
        if not np.array_equal(actual_bool, expected_bool):
            raise AssertionError(f"{name}: bool mismatch actual={actual_bool} expected={expected_bool}")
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
    parser.add_argument("--atol", type=float, default=2.0e-5)
    parser.add_argument("--rtol", type=float, default=2.0e-5)
    args = parser.parse_args()

    summary_path = args.summary or (args.fixture.parent / "summary.json")
    summary = json.loads(summary_path.read_text())
    threshold = float(summary["eos_threshold"])
    with tempfile.TemporaryDirectory(prefix="dots_tts_eos_") as tmp:
        tmp_path = Path(tmp)
        with np.load(args.fixture) as fixture:
            for case in summary["cases"]:
                index = int(case["index"])
                prefix = f"case_{index:03d}"
                hidden = np.ascontiguousarray(fixture[f"{prefix}_input_hidden"], dtype=np.float32)
                hidden_path = tmp_path / f"{prefix}.hidden.f32"
                hidden.tofile(hidden_path)
                out_prefix = tmp_path / prefix
                subprocess.run(
                    [
                        str(args.binary),
                        "--model", str(args.model),
                        "--hidden", str(hidden_path),
                        "--seq-len", str(hidden.shape[0]),
                        "--eos-threshold", repr(threshold),
                        "--out-prefix", str(out_prefix),
                        "--threads", str(args.threads),
                    ],
                    check=True,
                )
                logits = np.fromfile(str(out_prefix) + ".logits.f32", dtype=np.float32).reshape(fixture[f"{prefix}_torch_logits"].shape)
                probabilities = np.fromfile(str(out_prefix) + ".probabilities.f32", dtype=np.float32).reshape(fixture[f"{prefix}_torch_probabilities"].shape)
                stop = np.fromfile(str(out_prefix) + ".stop.u8", dtype=np.uint8)
                _compare(f"eos_{prefix}_logits", logits, fixture[f"{prefix}_torch_logits"], atol=args.atol, rtol=args.rtol)
                _compare(f"eos_{prefix}_probabilities", probabilities, fixture[f"{prefix}_torch_probabilities"], atol=args.atol, rtol=args.rtol)
                _compare(f"eos_{prefix}_stop", stop, fixture[f"{prefix}_torch_stop"], atol=0.0, rtol=0.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

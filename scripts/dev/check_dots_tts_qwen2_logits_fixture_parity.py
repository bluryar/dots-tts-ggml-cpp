#!/usr/bin/env python3
# /// script
# dependencies = ["numpy"]
# ///
"""Compare the C++ Qwen2LogitsGraph slice against the Python/Torch fixture."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np


DEFAULT_MODEL = Path("/root/code/ggbond/models/dots-tts-base-f32.gguf")
DEFAULT_FIXTURE = Path("/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/qwen2_prefill_f32/fixture.npz")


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--fixture", default=str(DEFAULT_FIXTURE))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=5e-5)
    args = parser.parse_args()

    binary = Path(args.binary)
    model = Path(args.model)
    fixture_path = Path(args.fixture)
    if not binary.is_file():
        raise FileNotFoundError(f"missing C++ parity binary: {binary}")
    if not model.is_file():
        raise FileNotFoundError(f"missing GGUF model: {model}")
    if not fixture_path.is_file():
        raise FileNotFoundError(f"missing Qwen2 fixture: {fixture_path}")

    with np.load(fixture_path) as fixture:
        hidden_source = np.asarray(fixture["torch_prefill_final_hidden"], dtype=np.float32)
        expected_logits = np.asarray(fixture["torch_prefill_logits"], dtype=np.float32)

    if hidden_source.ndim != 2:
        raise AssertionError(f"expected 2-D final hidden fixture, got {hidden_source.shape}")
    if expected_logits.ndim != 2:
        raise AssertionError(f"expected 2-D logits fixture, got {expected_logits.shape}")
    seq_len, hidden_size = hidden_source.shape
    if expected_logits.shape[0] != seq_len:
        raise AssertionError(
            f"fixture seq_len mismatch hidden={hidden_source.shape} logits={expected_logits.shape}"
        )

    # C++ GGML input is flat in ne order for tensor (hidden, seq_len).
    hidden_ggml_flat = np.ascontiguousarray(hidden_source.reshape(seq_len, hidden_size), dtype=np.float32)

    with tempfile.TemporaryDirectory(prefix="dots-tts-qwen2-logits-") as tmp:
        tmp_dir = Path(tmp)
        hidden_path = tmp_dir / "hidden.f32"
        logits_path = tmp_dir / "logits.f32"
        hidden_ggml_flat.tofile(hidden_path)
        subprocess.run(
            [
                str(binary),
                "--model",
                str(model),
                "--hidden",
                str(hidden_path),
                "--seq-len",
                str(seq_len),
                "--out",
                str(logits_path),
                "--threads",
                str(int(args.threads)),
            ],
            check=True,
        )
        logits_flat = np.fromfile(logits_path, dtype=np.float32)

    vocab_size = expected_logits.shape[1]
    expected_values = seq_len * vocab_size
    if logits_flat.size != expected_values:
        raise AssertionError(f"C++ logits size mismatch actual={logits_flat.size} expected={expected_values}")
    actual_logits = logits_flat.reshape(seq_len, vocab_size).copy()
    _compare("qwen2_prefill_logits_from_fixture_hidden", actual_logits, expected_logits, atol=args.atol, rtol=args.rtol)


if __name__ == "__main__":
    main()

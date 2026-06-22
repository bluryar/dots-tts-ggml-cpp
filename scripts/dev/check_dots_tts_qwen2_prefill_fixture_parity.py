#!/usr/bin/env python3
# /// script
# dependencies = ["numpy"]
# ///
"""Compare C++ full Qwen2 prefix prefill against the Python/Torch fixture."""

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


def _parse_indexes(value: str, fixture: np.lib.npyio.NpzFile) -> list[int]:
    if value == "all":
        return sorted(
            int(key.rsplit("_", 1)[1])
            for key in fixture.files
            if key.startswith("torch_llm_current_key_")
        )
    indexes = [int(part) for part in value.split(",") if part]
    if not indexes:
        raise ValueError("at least one layer index is required")
    return indexes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--fixture", default=str(DEFAULT_FIXTURE))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--layers", default="0,1,27", help="Comma-separated layer indexes or 'all' for K/V checks")
    parser.add_argument("--atol", type=float, default=5e-4)
    parser.add_argument("--rtol", type=float, default=5e-5)
    parser.add_argument("--kv-atol", type=float, default=5e-5)
    parser.add_argument("--kv-rtol", type=float, default=5e-5)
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
        token_ids = np.asarray(fixture["input_prefill_token_ids"], dtype=np.int32)
        positions = np.asarray(fixture["input_prefill_positions"], dtype=np.int32)
        expected_embeds = np.asarray(fixture["torch_prefill_inputs_embeds"], dtype=np.float32)
        expected_final_hidden = np.asarray(fixture["torch_prefill_final_hidden"], dtype=np.float32)
        expected_logits = np.asarray(fixture["torch_prefill_logits"], dtype=np.float32)
        layer_indexes = _parse_indexes(str(args.layers), fixture)

        with tempfile.TemporaryDirectory(prefix="dots-tts-qwen2-prefill-") as tmp:
            tmp_dir = Path(tmp)
            token_ids_path = tmp_dir / "token_ids.i32"
            positions_path = tmp_dir / "positions.i32"
            out_prefix = tmp_dir / "out"
            np.ascontiguousarray(token_ids, dtype=np.int32).tofile(token_ids_path)
            np.ascontiguousarray(positions, dtype=np.int32).tofile(positions_path)
            subprocess.run(
                [
                    str(binary),
                    "--model",
                    str(model),
                    "--token-ids",
                    str(token_ids_path),
                    "--positions",
                    str(positions_path),
                    "--out-prefix",
                    str(out_prefix),
                    "--threads",
                    str(int(args.threads)),
                ],
                check=True,
            )

            seq_len, hidden_size = expected_embeds.shape
            vocab_size = expected_logits.shape[1]
            actual_embeds = np.fromfile(str(out_prefix) + ".inputs_embeds.f32", dtype=np.float32).reshape(
                seq_len, hidden_size
            )
            actual_final_hidden = np.fromfile(str(out_prefix) + ".final_hidden.f32", dtype=np.float32).reshape(
                seq_len, hidden_size
            )
            actual_logits = np.fromfile(str(out_prefix) + ".logits.f32", dtype=np.float32).reshape(seq_len, vocab_size)

            _compare("qwen2_prefill_inputs_embeds", actual_embeds, expected_embeds, atol=float(args.atol), rtol=float(args.rtol))
            _compare(
                "qwen2_prefill_final_hidden",
                actual_final_hidden,
                expected_final_hidden,
                atol=float(args.atol),
                rtol=float(args.rtol),
            )
            _compare("qwen2_prefill_logits", actual_logits, expected_logits, atol=float(args.atol), rtol=float(args.rtol))

            for layer in layer_indexes:
                suffix = f"{layer:03d}"
                expected_key = np.asarray(fixture[f"torch_llm_current_key_{suffix}"], dtype=np.float32)
                expected_value = np.asarray(fixture[f"torch_llm_current_value_{suffix}"], dtype=np.float32)
                _, head_count_kv, head_dim = expected_key.shape
                actual_key = np.fromfile(str(out_prefix) + f".key.{layer}.f32", dtype=np.float32).reshape(
                    seq_len,
                    head_count_kv,
                    head_dim,
                )
                actual_value = np.fromfile(str(out_prefix) + f".value.{layer}.f32", dtype=np.float32).reshape(
                    seq_len,
                    head_count_kv,
                    head_dim,
                )
                _compare(
                    f"qwen2_prefill_layer{layer}_current_key",
                    actual_key,
                    expected_key,
                    atol=float(args.kv_atol),
                    rtol=float(args.kv_rtol),
                )
                _compare(
                    f"qwen2_prefill_layer{layer}_current_value",
                    actual_value,
                    expected_value,
                    atol=float(args.kv_atol),
                    rtol=float(args.kv_rtol),
                )


if __name__ == "__main__":
    main()

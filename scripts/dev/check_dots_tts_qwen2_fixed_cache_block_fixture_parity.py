#!/usr/bin/env python3
# /// script
# dependencies = ["numpy"]
# ///
"""Check C++ Qwen2 fixed-cache block0 against scheduler fixture current K/V."""

from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np


DEFAULT_MODEL = Path("/root/code/ggbond/models/dots-tts-base-f32.gguf")
DEFAULT_FIXTURE = Path("/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/scheduler_chain_f32/fixture.npz")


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
        raise AssertionError(
            f"{name}: parity failed max_abs={max_abs:.9g} mean_abs={mean_abs:.9g} "
            f"max_rel={max_rel:.9g} atol={atol:g} rtol={rtol:g} worst_index={index}"
        )
    print(
        f"dots.tts.cpp.parity.{name}",
        f"shape={actual.shape}",
        f"max_abs={max_abs:.9g}",
        f"mean_abs={mean_abs:.9g}",
        f"max_rel={max_rel:.9g}",
    )


def _parse_int_list(value: str) -> list[int]:
    items: list[int] = []
    for raw in value.split(","):
        item = raw.strip()
        if not item:
            continue
        items.append(int(item))
    if not items:
        raise ValueError("expected at least one integer")
    return items


def _available_steps(fixture: "np.lib.npyio.NpzFile") -> list[int]:
    steps: set[int] = set()
    pattern = re.compile(r"^torch_step_(\d{3})_patch_embedding$")
    for key in fixture.files:
        match = pattern.match(key)
        if match:
            steps.add(int(match.group(1)))
    if not steps:
        raise ValueError("fixture does not contain scheduler patch embeddings")
    return sorted(steps)


def _resolve_steps(value: str, fixture: "np.lib.npyio.NpzFile") -> list[int]:
    if value.strip() == "all":
        return _available_steps(fixture)
    return _parse_int_list(value)


def _run_one(
    *,
    binary: Path,
    model: Path,
    fixture: "np.lib.npyio.NpzFile",
    step: int,
    block: int,
    max_n_past: int,
    threads: int,
    atol: float,
    rtol: float,
) -> None:
    if block != 0:
        raise ValueError(
            "fixed-cache single-block diagnostics use step patch_embedding input and are only valid for block 0; "
            "port the full layerwise fixed-cache owner before checking later blocks"
        )
    prefix = f"torch_step_{step:03d}"
    suffix = f"{block:03d}"
    hidden = np.asarray(fixture[f"{prefix}_patch_embedding"], dtype=np.float32)
    if step == 0:
        past_key = np.asarray(fixture[f"torch_prefill_key_{suffix}"], dtype=np.float32)
        past_value = np.asarray(fixture[f"torch_prefill_value_{suffix}"], dtype=np.float32)
    else:
        previous = f"torch_step_{step - 1:03d}"
        past_key = np.asarray(fixture[f"{previous}_llm_cache_key_{suffix}"], dtype=np.float32)
        past_value = np.asarray(fixture[f"{previous}_llm_cache_value_{suffix}"], dtype=np.float32)
    expected_key = np.asarray(fixture[f"{prefix}_feedback_current_key_{suffix}"], dtype=np.float32)
    expected_value = np.asarray(fixture[f"{prefix}_feedback_current_value_{suffix}"], dtype=np.float32)

    active_n_past = int(past_key.shape[0])
    positions = np.asarray([active_n_past], dtype=np.int32)
    with tempfile.TemporaryDirectory(prefix="dots-tts-qwen2-fixed-cache-block-") as tmp:
        tmp_dir = Path(tmp)
        hidden_path = tmp_dir / "hidden.f32"
        positions_path = tmp_dir / "positions.i32"
        key_path = tmp_dir / "past_key.f32"
        value_path = tmp_dir / "past_value.f32"
        out_prefix = tmp_dir / "out"
        np.ascontiguousarray(hidden, dtype=np.float32).tofile(hidden_path)
        np.ascontiguousarray(positions, dtype=np.int32).tofile(positions_path)
        np.ascontiguousarray(past_key, dtype=np.float32).tofile(key_path)
        np.ascontiguousarray(past_value, dtype=np.float32).tofile(value_path)
        subprocess.run(
            [
                str(binary),
                "--model",
                str(model),
                "--hidden",
                str(hidden_path),
                "--positions",
                str(positions_path),
                "--past-key",
                str(key_path),
                "--past-value",
                str(value_path),
                "--active-n-past",
                str(active_n_past),
                "--max-n-past",
                str(max_n_past),
                "--out-prefix",
                str(out_prefix),
                "--block-index",
                str(block),
                "--threads",
                str(threads),
            ],
            check=True,
        )
        block_out = np.fromfile(str(out_prefix) + ".block_out.f32", dtype=np.float32)
        current_key = np.fromfile(str(out_prefix) + ".current_key.f32", dtype=np.float32).reshape(expected_key.shape)
        current_value = np.fromfile(str(out_prefix) + ".current_value.f32", dtype=np.float32).reshape(expected_value.shape)

    if block_out.shape != (hidden.shape[1],):
        raise AssertionError(f"block_out shape mismatch actual={block_out.shape} expected={(hidden.shape[1],)}")
    if not np.all(np.isfinite(block_out)):
        raise AssertionError("block_out contains non-finite values")
    print(
        f"dots.tts.cpp.parity.qwen2_fixed_cache_step{step}_block{block}_out_finite",
        f"shape={block_out.shape}",
        f"max_abs={float(np.abs(block_out).max()):.9g}",
    )
    _compare(
        f"qwen2_fixed_cache_step{step}_block{block}_current_key",
        current_key,
        expected_key,
        atol=atol,
        rtol=rtol,
    )
    _compare(
        f"qwen2_fixed_cache_step{step}_block{block}_current_value",
        current_value,
        expected_value,
        atol=atol,
        rtol=rtol,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--fixture", default=str(DEFAULT_FIXTURE))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--step-index", type=int)
    parser.add_argument("--step-indexes", default="0", help="Comma-separated step indexes or 'all'")
    parser.add_argument("--block-index", type=int, default=0)
    parser.add_argument("--max-n-past", type=int, default=13)
    parser.add_argument("--atol", type=float, default=2e-5)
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
        raise FileNotFoundError(f"missing scheduler fixture: {fixture_path}")

    with np.load(fixture_path) as fixture:
        steps = [int(args.step_index)] if args.step_index is not None else _resolve_steps(args.step_indexes, fixture)
        for step in steps:
            _run_one(
                binary=binary,
                model=model,
                fixture=fixture,
                step=int(step),
                block=int(args.block_index),
                max_n_past=int(args.max_n_past),
                threads=int(args.threads),
                atol=float(args.atol),
                rtol=float(args.rtol),
            )


if __name__ == "__main__":
    main()

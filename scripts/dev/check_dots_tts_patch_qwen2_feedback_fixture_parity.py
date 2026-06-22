#!/usr/bin/env python3
# /// script
# dependencies = ["numpy"]
# ///
"""Compare C++ PatchEncoder->Qwen2 feedback path against scheduler fixtures."""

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


def _layer_count(fixture: np.lib.npyio.NpzFile, pattern: str, *, fallback: int | None = None) -> int:
    regex = re.compile(pattern)
    indexes = sorted({int(match.group(1)) for key in fixture.files if (match := regex.match(key))})
    if not indexes:
        if fallback is not None:
            return fallback
        raise ValueError(f"fixture does not contain layers for pattern {pattern!r}")
    if indexes != list(range(indexes[-1] + 1)):
        raise ValueError(f"layer indexes are not contiguous: {indexes}")
    return indexes[-1] + 1


def _parse_indexes(value: str, *, layer_count: int) -> list[int]:
    if value == "all":
        return list(range(layer_count))
    indexes = [int(part) for part in value.split(",") if part]
    if not indexes:
        raise ValueError("expected at least one layer index")
    return indexes


def _write_layers(
    fixture: np.lib.npyio.NpzFile,
    *,
    prefix: str,
    out_prefix: Path,
    layer_count: int,
    empty_shape: tuple[int, int, int] | None = None,
) -> int:
    active_n_past = -1
    for layer in range(layer_count):
        suffix = f"{layer:03d}"
        key_name = f"{prefix}_key_{suffix}"
        value_name = f"{prefix}_value_{suffix}"
        if key_name in fixture and value_name in fixture:
            key = np.asarray(fixture[key_name], dtype=np.float32)
            value = np.asarray(fixture[value_name], dtype=np.float32)
        elif empty_shape is not None:
            key = np.zeros(empty_shape, dtype=np.float32)
            value = np.zeros(empty_shape, dtype=np.float32)
        else:
            raise KeyError(f"fixture is missing {key_name!r} / {value_name!r}")
        if active_n_past < 0:
            active_n_past = int(key.shape[0])
        if key.shape[0] != active_n_past or value.shape[0] != active_n_past:
            raise AssertionError(f"cache length mismatch in {prefix} layer {layer}")
        np.ascontiguousarray(key, dtype=np.float32).tofile(str(out_prefix) + f".key.{layer}.f32")
        np.ascontiguousarray(value, dtype=np.float32).tofile(str(out_prefix) + f".value.{layer}.f32")
    return max(active_n_past, 0)


def _patch_past_prefix(event_index: int) -> str:
    if event_index == 0:
        return "input_patch_past"
    return f"torch_step_{event_index - 1:03d}_patch_cache"


def _llm_past_prefix(event_index: int) -> str:
    if event_index == 0:
        return "torch_prefill"
    return f"torch_step_{event_index - 1:03d}_llm_cache"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--events", default="0,1")
    parser.add_argument("--patch-layers", default="0,1,23")
    parser.add_argument("--llm-layers", default="0,1,27")
    parser.add_argument("--patch-max-n-past", type=int, default=4)
    parser.add_argument("--llm-max-n-past", type=int, default=13)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--atol", type=float, default=2e-5)
    parser.add_argument("--rtol", type=float, default=2e-5)
    parser.add_argument("--chain-state", action="store_true")
    args = parser.parse_args()

    fixture = np.load(args.fixture)
    llm_layer_count = _layer_count(fixture, r"^torch_prefill_key_(\d{3})$")
    patch_layer_count = _layer_count(fixture, r"^input_patch_past_key_(\d{3})$", fallback=24)
    patch_layers = _parse_indexes(args.patch_layers, layer_count=patch_layer_count)
    llm_layers = _parse_indexes(args.llm_layers, layer_count=llm_layer_count)
    event_indexes = [int(part) for part in args.events.split(",") if part]
    if not event_indexes:
        raise ValueError("expected at least one event")

    if args.chain_state:
        with tempfile.TemporaryDirectory(prefix="dots_tts_patch_qwen2_chain_") as tmp:
            tmp_dir = Path(tmp)
            llm_past_prefix = tmp_dir / "llm_past"
            out_prefix = tmp_dir / "cpp"
            llm_active_n_past = _write_layers(
                fixture,
                prefix="torch_prefill",
                out_prefix=llm_past_prefix,
                layer_count=llm_layer_count,
            )
            event_names: list[str] = []
            latent_paths: list[str] = []
            token_paths: list[str] = []
            for event_index in event_indexes:
                event_prefix = f"torch_step_{event_index:03d}"
                event_name = f"step{event_index}"
                path = tmp_dir / f"{event_name}.latent_patch.f32"
                np.ascontiguousarray(fixture[f"{event_prefix}_audio_patch_denormalized"], dtype=np.float32).tofile(path)
                event_names.append(event_name)
                latent_paths.append(str(path))
                token_paths.append("-")
            subprocess.run(
                [
                    str(args.binary),
                    "--model",
                    str(args.model),
                    "--event-names",
                    ",".join(event_names),
                    "--latent-patches-list",
                    ",".join(latent_paths),
                    "--token-ids-list",
                    ",".join(token_paths),
                    "--llm-past-prefix",
                    str(llm_past_prefix),
                    "--llm-layer-count",
                    str(llm_layer_count),
                    "--llm-active-n-past",
                    str(llm_active_n_past),
                    "--llm-max-n-past",
                    str(args.llm_max_n_past),
                    "--patch-max-n-past",
                    str(args.patch_max_n_past),
                    "--out-prefix",
                    str(out_prefix),
                    "--threads",
                    str(args.threads),
                ],
                check=True,
            )
            for event_index, event_name in zip(event_indexes, event_names, strict=True):
                event_prefix = f"torch_step_{event_index:03d}"
                actual_embedding = np.fromfile(str(out_prefix) + f".{event_name}.patch_embedding.f32", dtype=np.float32).reshape(fixture[f"{event_prefix}_patch_embedding"].shape)
                actual_tail = np.fromfile(str(out_prefix) + f".{event_name}.patch_conv_tail.f32", dtype=np.float32).reshape(fixture[f"{event_prefix}_patch_conv_tail"].shape)
                actual_hidden = np.fromfile(str(out_prefix) + f".{event_name}.final_hidden.f32", dtype=np.float32).reshape(fixture[f"{event_prefix}_feedback_hidden"].shape)
                expected_logits = np.asarray(fixture[f"{event_prefix}_feedback_logits"], dtype=np.float32).reshape(1, -1)
                actual_logits = np.fromfile(str(out_prefix) + f".{event_name}.logits.f32", dtype=np.float32).reshape(expected_logits.shape)
                _compare(f"patch_qwen2_chain_step{event_index}_patch_embedding", actual_embedding, fixture[f"{event_prefix}_patch_embedding"], atol=args.atol, rtol=args.rtol)
                _compare(f"patch_qwen2_chain_step{event_index}_patch_conv_tail", actual_tail, fixture[f"{event_prefix}_patch_conv_tail"], atol=args.atol, rtol=args.rtol)
                _compare(f"patch_qwen2_chain_step{event_index}_feedback_hidden", actual_hidden, fixture[f"{event_prefix}_feedback_hidden"], atol=args.atol, rtol=args.rtol)
                _compare(f"patch_qwen2_chain_step{event_index}_feedback_logits", actual_logits, expected_logits, atol=args.atol, rtol=args.rtol)
                for layer in patch_layers:
                    suffix = f"{layer:03d}"
                    expected_key = np.asarray(fixture[f"{event_prefix}_patch_cache_key_{suffix}"], dtype=np.float32)
                    expected_value = np.asarray(fixture[f"{event_prefix}_patch_cache_value_{suffix}"], dtype=np.float32)
                    actual_key = np.fromfile(str(out_prefix) + f".{event_name}.patch_cache_key.{layer}.f32", dtype=np.float32).reshape(expected_key.shape)
                    actual_value = np.fromfile(str(out_prefix) + f".{event_name}.patch_cache_value.{layer}.f32", dtype=np.float32).reshape(expected_value.shape)
                    _compare(f"patch_qwen2_chain_step{event_index}_patch_layer{layer}_cache_key", actual_key, expected_key, atol=args.atol, rtol=args.rtol)
                    _compare(f"patch_qwen2_chain_step{event_index}_patch_layer{layer}_cache_value", actual_value, expected_value, atol=args.atol, rtol=args.rtol)
                for layer in llm_layers:
                    suffix = f"{layer:03d}"
                    expected_key = np.asarray(fixture[f"{event_prefix}_llm_cache_key_{suffix}"], dtype=np.float32)
                    expected_value = np.asarray(fixture[f"{event_prefix}_llm_cache_value_{suffix}"], dtype=np.float32)
                    actual_key = np.fromfile(str(out_prefix) + f".{event_name}.llm_cache_key.{layer}.f32", dtype=np.float32).reshape(expected_key.shape)
                    actual_value = np.fromfile(str(out_prefix) + f".{event_name}.llm_cache_value.{layer}.f32", dtype=np.float32).reshape(expected_value.shape)
                    _compare(f"patch_qwen2_chain_step{event_index}_llm_layer{layer}_cache_key", actual_key, expected_key, atol=args.atol, rtol=args.rtol)
                    _compare(f"patch_qwen2_chain_step{event_index}_llm_layer{layer}_cache_value", actual_value, expected_value, atol=args.atol, rtol=args.rtol)
        return

    for event_index in event_indexes:
        event_prefix = f"torch_step_{event_index:03d}"
        with tempfile.TemporaryDirectory(prefix=f"dots_tts_patch_qwen2_step{event_index}_") as tmp:
            tmp_dir = Path(tmp)
            latent_path = tmp_dir / "latent_patch.f32"
            patch_tail_path = tmp_dir / "patch_conv_tail.f32"
            patch_positions_path = tmp_dir / "patch_positions.i32"
            llm_positions_path = tmp_dir / "llm_positions.i32"
            patch_past_prefix = tmp_dir / "patch_past"
            llm_past_prefix = tmp_dir / "llm_past"
            out_prefix = tmp_dir / "cpp"

            np.ascontiguousarray(fixture[f"{event_prefix}_audio_patch_denormalized"], dtype=np.float32).tofile(latent_path)
            if event_index == 0:
                patch_conv_tail = np.zeros_like(np.asarray(fixture[f"{event_prefix}_patch_conv_tail"], dtype=np.float32))
            else:
                patch_conv_tail = np.asarray(fixture[f"torch_step_{event_index - 1:03d}_patch_conv_tail"], dtype=np.float32)
            np.ascontiguousarray(patch_conv_tail, dtype=np.float32).tofile(patch_tail_path)
            patch_active_n_past = _write_layers(
                fixture,
                prefix=_patch_past_prefix(event_index),
                out_prefix=patch_past_prefix,
                layer_count=patch_layer_count,
                empty_shape=(0, 16, 64),
            )
            llm_active_n_past = _write_layers(
                fixture,
                prefix=_llm_past_prefix(event_index),
                out_prefix=llm_past_prefix,
                layer_count=llm_layer_count,
            )
            np.ascontiguousarray(np.arange(patch_active_n_past, patch_active_n_past + 2, dtype=np.int32)).tofile(patch_positions_path)
            np.ascontiguousarray(np.asarray([llm_active_n_past], dtype=np.int32)).tofile(llm_positions_path)
            subprocess.run(
                [
                    str(args.binary),
                    "--model",
                    str(args.model),
                    "--latent-patch",
                    str(latent_path),
                    "--patch-conv-tail",
                    str(patch_tail_path),
                    "--patch-positions",
                    str(patch_positions_path),
                    "--patch-past-prefix",
                    str(patch_past_prefix),
                    "--patch-layer-count",
                    str(patch_layer_count),
                    "--patch-active-n-past",
                    str(patch_active_n_past),
                    "--patch-max-n-past",
                    str(args.patch_max_n_past),
                    "--llm-positions",
                    str(llm_positions_path),
                    "--llm-past-prefix",
                    str(llm_past_prefix),
                    "--llm-layer-count",
                    str(llm_layer_count),
                    "--llm-active-n-past",
                    str(llm_active_n_past),
                    "--llm-max-n-past",
                    str(args.llm_max_n_past),
                    "--out-prefix",
                    str(out_prefix),
                    "--threads",
                    str(args.threads),
                ],
                check=True,
            )

            actual_embedding = np.fromfile(str(out_prefix) + ".patch_embedding.f32", dtype=np.float32).reshape(fixture[f"{event_prefix}_patch_embedding"].shape)
            actual_tail = np.fromfile(str(out_prefix) + ".patch_new_conv_tail.f32", dtype=np.float32).reshape(fixture[f"{event_prefix}_patch_conv_tail"].shape)
            actual_hidden = np.fromfile(str(out_prefix) + ".final_hidden.f32", dtype=np.float32).reshape(fixture[f"{event_prefix}_feedback_hidden"].shape)
            expected_logits = np.asarray(fixture[f"{event_prefix}_feedback_logits"], dtype=np.float32).reshape(1, -1)
            actual_logits = np.fromfile(str(out_prefix) + ".logits.f32", dtype=np.float32).reshape(expected_logits.shape)
            _compare(f"patch_qwen2_step{event_index}_patch_embedding", actual_embedding, fixture[f"{event_prefix}_patch_embedding"], atol=args.atol, rtol=args.rtol)
            _compare(f"patch_qwen2_step{event_index}_patch_conv_tail", actual_tail, fixture[f"{event_prefix}_patch_conv_tail"], atol=args.atol, rtol=args.rtol)
            _compare(f"patch_qwen2_step{event_index}_feedback_hidden", actual_hidden, fixture[f"{event_prefix}_feedback_hidden"], atol=args.atol, rtol=args.rtol)
            _compare(f"patch_qwen2_step{event_index}_feedback_logits", actual_logits, expected_logits, atol=args.atol, rtol=args.rtol)
            for layer in patch_layers:
                suffix = f"{layer:03d}"
                expected_key = np.asarray(fixture[f"{event_prefix}_patch_current_key_{suffix}"], dtype=np.float32)
                expected_value = np.asarray(fixture[f"{event_prefix}_patch_current_value_{suffix}"], dtype=np.float32)
                actual_key = np.fromfile(str(out_prefix) + f".patch_current_key.{layer}.f32", dtype=np.float32).reshape(expected_key.shape)
                actual_value = np.fromfile(str(out_prefix) + f".patch_current_value.{layer}.f32", dtype=np.float32).reshape(expected_value.shape)
                _compare(f"patch_qwen2_step{event_index}_patch_layer{layer}_current_key", actual_key, expected_key, atol=args.atol, rtol=args.rtol)
                _compare(f"patch_qwen2_step{event_index}_patch_layer{layer}_current_value", actual_value, expected_value, atol=args.atol, rtol=args.rtol)
            for layer in llm_layers:
                suffix = f"{layer:03d}"
                previous_prefix = _llm_past_prefix(event_index)
                expected_key = np.asarray(fixture[f"{event_prefix}_llm_cache_key_{suffix}"], dtype=np.float32)
                expected_value = np.asarray(fixture[f"{event_prefix}_llm_cache_value_{suffix}"], dtype=np.float32)
                current_key_shape = (1,) + expected_key.shape[1:]
                current_value_shape = (1,) + expected_value.shape[1:]
                current_key = np.fromfile(str(out_prefix) + f".llm_current_key.{layer}.f32", dtype=np.float32).reshape(current_key_shape)
                current_value = np.fromfile(str(out_prefix) + f".llm_current_value.{layer}.f32", dtype=np.float32).reshape(current_value_shape)
                actual_key = np.concatenate([np.asarray(fixture[f"{previous_prefix}_key_{suffix}"], dtype=np.float32), current_key], axis=0)
                actual_value = np.concatenate([np.asarray(fixture[f"{previous_prefix}_value_{suffix}"], dtype=np.float32), current_value], axis=0)
                _compare(f"patch_qwen2_step{event_index}_llm_layer{layer}_cache_key", actual_key, expected_key, atol=args.atol, rtol=args.rtol)
                _compare(f"patch_qwen2_step{event_index}_llm_layer{layer}_cache_value", actual_value, expected_value, atol=args.atol, rtol=args.rtol)


if __name__ == "__main__":
    main()

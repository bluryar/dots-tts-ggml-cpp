#!/usr/bin/env python3
# /// script
# dependencies = ["numpy"]
# ///
"""Compare C++ full Qwen2 fixed-cache decode against scheduler fixtures."""

from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np


DEFAULT_MODEL = Path("/root/code/ggbond/models/dots-tts-base-f32.gguf")
DEFAULT_FIXTURE = Path("/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/scheduler_chain_f32/fixture.npz")


def _compare(name: str, actual: np.ndarray, expected: np.ndarray, *, atol: float, rtol: float) -> tuple[float, float, float]:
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
    return max_abs, mean_abs, max_rel


def _parse_indexes(value: str, *, available: list[int]) -> list[int]:
    if value == "all":
        return available
    indexes = [int(part) for part in value.split(",") if part]
    if not indexes:
        raise ValueError("expected at least one index")
    return indexes


def _available_steps(fixture: np.lib.npyio.NpzFile) -> list[int]:
    pattern = re.compile(r"^torch_step_(\d{3})_patch_embedding$")
    steps = sorted({int(match.group(1)) for key in fixture.files if (match := pattern.match(key))})
    if not steps:
        raise ValueError("fixture does not contain scheduler feedback steps")
    return steps


def _available_events(fixture: np.lib.npyio.NpzFile) -> list[str]:
    if any(key.startswith("torch_step_") and key.endswith("_patch_embedding") for key in fixture.files):
        return [f"step:{index}" for index in _available_steps(fixture)]
    pattern = re.compile(r"^torch_audio_(\d{3})_patch_embedding$")
    audio_indexes = sorted({int(match.group(1)) for key in fixture.files if (match := pattern.match(key))})
    if audio_indexes:
        events: list[str] = []
        for index in audio_indexes:
            events.append(f"audio:{index}")
            if f"torch_text_{index:03d}_token_ids" in fixture:
                events.append(f"text:{index}")
        return events
    raise ValueError("fixture does not contain scheduler feedback events")


def _parse_events(value: str, fixture: np.lib.npyio.NpzFile) -> list[str]:
    if value == "all":
        return _available_events(fixture)
    events: list[str] = []
    for raw in value.split(","):
        item = raw.strip()
        if not item:
            continue
        if ":" not in item:
            item = f"step:{int(item)}"
        kind, index = item.split(":", 1)
        events.append(f"{kind}:{int(index)}")
    if not events:
        raise ValueError("expected at least one event")
    return events


def _event_prefix(event: str) -> str:
    kind, raw_index = event.split(":", 1)
    index = int(raw_index)
    if kind == "step":
        return f"torch_step_{index:03d}"
    if kind == "audio":
        return f"torch_audio_{index:03d}"
    if kind == "text":
        return f"torch_text_{index:03d}"
    raise ValueError(f"unsupported fixed-cache event kind: {kind}")


def _event_past_prefix(event: str) -> tuple[str, str]:
    kind, raw_index = event.split(":", 1)
    index = int(raw_index)
    if kind == "step":
        if index == 0:
            return "torch_prefill_key", "torch_prefill_value"
        previous = f"torch_step_{index - 1:03d}"
        return f"{previous}_llm_cache_key", f"{previous}_llm_cache_value"
    if kind == "audio":
        if index == 0:
            return "torch_prefill_key", "torch_prefill_value"
        previous_text = f"torch_text_{index - 1:03d}"
        return f"{previous_text}_llm_cache_key", f"{previous_text}_llm_cache_value"
    if kind == "text":
        if index < 0:
            raise ValueError("text event index must be non-negative")
        previous_audio = f"torch_audio_{index:03d}"
        return f"{previous_audio}_llm_cache_key", f"{previous_audio}_llm_cache_value"
    raise ValueError(f"unsupported fixed-cache event kind: {kind}")


def _event_kind(event: str) -> str:
    return event.split(":", 1)[0]


def _layer_count(fixture: np.lib.npyio.NpzFile) -> int:
    pattern = re.compile(r"^torch_prefill_key_(\d{3})$")
    indexes = sorted({int(match.group(1)) for key in fixture.files if (match := pattern.match(key))})
    if not indexes:
        raise ValueError("fixture does not contain prefill K/V layers")
    if indexes != list(range(indexes[-1] + 1)):
        raise ValueError(f"fixture layer indexes are not contiguous: {indexes[:4]}...{indexes[-4:]}")
    return indexes[-1] + 1


def _write_past(
    *,
    fixture: np.lib.npyio.NpzFile,
    event: str,
    layer_count: int,
    tmp_dir: Path,
    state_keys: tuple[np.ndarray, ...] | None = None,
    state_values: tuple[np.ndarray, ...] | None = None,
) -> tuple[Path, int]:
    past_prefix = tmp_dir / "past"
    if (state_keys is None) != (state_values is None):
        raise ValueError("state_keys and state_values must be provided together")
    active_n_past = -1
    for layer in range(layer_count):
        suffix = f"{layer:03d}"
        if state_keys is None or state_values is None:
            key_prefix, value_prefix = _event_past_prefix(event)
            key = np.asarray(fixture[f"{key_prefix}_{suffix}"], dtype=np.float32)
            value = np.asarray(fixture[f"{value_prefix}_{suffix}"], dtype=np.float32)
        else:
            key = np.asarray(state_keys[layer], dtype=np.float32)
            value = np.asarray(state_values[layer], dtype=np.float32)
        if active_n_past < 0:
            active_n_past = int(key.shape[0])
        if int(key.shape[0]) != active_n_past or int(value.shape[0]) != active_n_past:
            raise AssertionError(f"past cache length mismatch at layer {layer}")
        np.ascontiguousarray(key, dtype=np.float32).tofile(str(past_prefix) + f".key.{layer}.f32")
        np.ascontiguousarray(value, dtype=np.float32).tofile(str(past_prefix) + f".value.{layer}.f32")
    return past_prefix, active_n_past


def _expected_appended_cache(past: np.ndarray, current: np.ndarray) -> np.ndarray:
    return np.concatenate([past, current], axis=0)

def _expected_hidden_logits(fixture: np.lib.npyio.NpzFile, event: str) -> tuple[str, np.ndarray, np.ndarray]:
    prefix = _event_prefix(event)
    if _event_kind(event) == "text":
        expected_hidden = np.asarray(fixture[f"{prefix}_hidden"], dtype=np.float32)
        expected_logits = np.asarray(fixture[f"{prefix}_logits"], dtype=np.float32)
    else:
        expected_hidden = np.asarray(fixture[f"{prefix}_feedback_hidden"], dtype=np.float32)
        expected_logits = np.asarray(fixture[f"{prefix}_feedback_logits"], dtype=np.float32)
    if expected_logits.ndim == 1:
        expected_logits = expected_logits.reshape(1, expected_logits.shape[0])
    return prefix, expected_hidden, expected_logits


def _write_event_input(fixture: np.lib.npyio.NpzFile, event: str, tmp_dir: Path) -> tuple[str, str]:
    prefix = _event_prefix(event)
    event_label = event.replace(":", "")
    if _event_kind(event) == "text":
        path = tmp_dir / f"{event_label}.token_ids.i32"
        np.ascontiguousarray(fixture[f"{prefix}_token_ids"], dtype=np.int32).tofile(path)
        return "-", str(path)
    path = tmp_dir / f"{event_label}.input.f32"
    np.ascontiguousarray(fixture[f"{prefix}_patch_embedding"], dtype=np.float32).tofile(path)
    return str(path), "-"


def _run_chain(
    *,
    binary: Path,
    model: Path,
    fixture: np.lib.npyio.NpzFile,
    events: list[str],
    layer_count: int,
    layers: list[int],
    max_n_past: int,
    threads: int,
    atol: float,
    rtol: float,
    kv_atol: float,
    kv_rtol: float,
    logits_atol: float,
    logits_rtol: float,
) -> None:
    if not events:
        raise ValueError("chain-state requires at least one event")
    with tempfile.TemporaryDirectory(prefix="dots-tts-qwen2-fixed-cache-chain-") as tmp:
        tmp_dir = Path(tmp)
        out_prefix = tmp_dir / "out"
        past_prefix, active_n_past = _write_past(
            fixture=fixture,
            event=events[0],
            layer_count=layer_count,
            tmp_dir=tmp_dir,
        )
        positions_path = tmp_dir / "positions.i32"
        np.asarray([active_n_past], dtype=np.int32).tofile(positions_path)
        event_names: list[str] = []
        input_embeds_paths: list[str] = []
        token_ids_paths: list[str] = []
        for event in events:
            event_label = event.replace(":", "")
            input_path, token_path = _write_event_input(fixture, event, tmp_dir)
            event_names.append(event_label)
            input_embeds_paths.append(input_path)
            token_ids_paths.append(token_path)
        subprocess.run(
            [
                str(binary),
                "--model",
                str(model),
                "--positions",
                str(positions_path),
                "--past-prefix",
                str(past_prefix),
                "--layer-count",
                str(layer_count),
                "--active-n-past",
                str(active_n_past),
                "--max-n-past",
                str(max_n_past),
                "--out-prefix",
                str(out_prefix),
                "--event-names",
                ",".join(event_names),
                "--input-embeds-list",
                ",".join(input_embeds_paths),
                "--token-ids-list",
                ",".join(token_ids_paths),
                "--threads",
                str(threads),
            ],
            check=True,
        )
        for event, event_label in zip(events, event_names, strict=True):
            prefix, expected_hidden, expected_logits = _expected_hidden_logits(fixture, event)
            hidden_size = expected_hidden.shape[-1]
            vocab_size = expected_logits.shape[-1]
            actual_hidden = np.fromfile(str(out_prefix) + f".{event_label}.final_hidden.f32", dtype=np.float32).reshape(
                1, hidden_size
            )
            actual_logits = np.fromfile(str(out_prefix) + f".{event_label}.logits.f32", dtype=np.float32).reshape(
                1, vocab_size
            )
            _compare(f"qwen2_fixed_cache_{event_label}_feedback_hidden", actual_hidden, expected_hidden, atol=atol, rtol=rtol)
            _compare(
                f"qwen2_fixed_cache_{event_label}_feedback_logits",
                actual_logits,
                expected_logits,
                atol=logits_atol,
                rtol=logits_rtol,
            )
            for layer in layers:
                suffix = f"{layer:03d}"
                expected_cache_key = np.asarray(fixture[f"{prefix}_llm_cache_key_{suffix}"], dtype=np.float32)
                expected_cache_value = np.asarray(fixture[f"{prefix}_llm_cache_value_{suffix}"], dtype=np.float32)
                actual_cache_key = np.fromfile(
                    str(out_prefix) + f".{event_label}.cache_key.{layer}.f32",
                    dtype=np.float32,
                ).reshape(expected_cache_key.shape)
                actual_cache_value = np.fromfile(
                    str(out_prefix) + f".{event_label}.cache_value.{layer}.f32",
                    dtype=np.float32,
                ).reshape(expected_cache_value.shape)
                _compare(
                    f"qwen2_fixed_cache_{event_label}_layer{layer}_cache_key",
                    actual_cache_key,
                    expected_cache_key,
                    atol=kv_atol,
                    rtol=kv_rtol,
                )
                _compare(
                    f"qwen2_fixed_cache_{event_label}_layer{layer}_cache_value",
                    actual_cache_value,
                    expected_cache_value,
                    atol=kv_atol,
                    rtol=kv_rtol,
                )


def _run_one(
    *,
    binary: Path,
    model: Path,
    fixture: np.lib.npyio.NpzFile,
    event: str,
    layer_count: int,
    layers: list[int],
    max_n_past: int,
    threads: int,
    atol: float,
    rtol: float,
    kv_atol: float,
    kv_rtol: float,
    logits_atol: float,
    logits_rtol: float,
    state_keys: tuple[np.ndarray, ...] | None = None,
    state_values: tuple[np.ndarray, ...] | None = None,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    prefix = _event_prefix(event)
    if _event_kind(event) == "text":
        input_values = np.asarray(fixture[f"{prefix}_token_ids"], dtype=np.int32)
        expected_hidden = np.asarray(fixture[f"{prefix}_hidden"], dtype=np.float32)
        expected_logits = np.asarray(fixture[f"{prefix}_logits"], dtype=np.float32)
    else:
        input_values = np.asarray(fixture[f"{prefix}_patch_embedding"], dtype=np.float32)
        expected_hidden = np.asarray(fixture[f"{prefix}_feedback_hidden"], dtype=np.float32)
        expected_logits = np.asarray(fixture[f"{prefix}_feedback_logits"], dtype=np.float32)
    if expected_logits.ndim == 1:
        expected_logits = expected_logits.reshape(1, expected_logits.shape[0])
    event_label = event.replace(":", "")
    with tempfile.TemporaryDirectory(prefix=f"dots-tts-qwen2-fixed-cache-{event_label}-") as tmp:
        tmp_dir = Path(tmp)
        input_path = tmp_dir / ("input.i32" if input_values.dtype == np.int32 else "input.f32")
        positions_path = tmp_dir / "positions.i32"
        out_prefix = tmp_dir / "out"
        past_prefix, active_n_past = _write_past(
            fixture=fixture,
            event=event,
            layer_count=layer_count,
            tmp_dir=tmp_dir,
            state_keys=state_keys,
            state_values=state_values,
        )
        positions = np.asarray([active_n_past], dtype=np.int32)
        if input_values.dtype == np.int32:
            np.ascontiguousarray(input_values, dtype=np.int32).tofile(input_path)
            input_flag = "--token-ids"
        else:
            np.ascontiguousarray(input_values, dtype=np.float32).tofile(input_path)
            input_flag = "--input-embeds"
        np.ascontiguousarray(positions, dtype=np.int32).tofile(positions_path)
        subprocess.run(
            [
                str(binary),
                "--model",
                str(model),
                input_flag,
                str(input_path),
                "--positions",
                str(positions_path),
                "--past-prefix",
                str(past_prefix),
                "--layer-count",
                str(layer_count),
                "--active-n-past",
                str(active_n_past),
                "--max-n-past",
                str(max_n_past),
                "--out-prefix",
                str(out_prefix),
                "--threads",
                str(threads),
            ],
            check=True,
        )
        hidden_size = expected_hidden.shape[-1]
        vocab_size = expected_logits.shape[-1]
        actual_hidden = np.fromfile(str(out_prefix) + ".final_hidden.f32", dtype=np.float32).reshape(1, hidden_size)
        actual_logits = np.fromfile(str(out_prefix) + ".logits.f32", dtype=np.float32).reshape(1, vocab_size)
        _compare(f"qwen2_fixed_cache_{event_label}_feedback_hidden", actual_hidden, expected_hidden, atol=atol, rtol=rtol)
        _compare(
            f"qwen2_fixed_cache_{event_label}_feedback_logits",
            actual_logits,
            expected_logits,
            atol=logits_atol,
            rtol=logits_rtol,
        )
        next_keys: list[np.ndarray | None] = [None] * layer_count
        next_values: list[np.ndarray | None] = [None] * layer_count
        for layer in range(layer_count):
            suffix = f"{layer:03d}"
            expected_cache_key = np.asarray(fixture[f"{prefix}_llm_cache_key_{suffix}"], dtype=np.float32)
            expected_cache_value = np.asarray(fixture[f"{prefix}_llm_cache_value_{suffix}"], dtype=np.float32)
            _, head_count_kv, head_dim = expected_cache_key.shape
            actual_key = np.fromfile(str(out_prefix) + f".current_key.{layer}.f32", dtype=np.float32).reshape(
                1,
                head_count_kv,
                head_dim,
            )
            actual_value = np.fromfile(str(out_prefix) + f".current_value.{layer}.f32", dtype=np.float32).reshape(
                1,
                head_count_kv,
                head_dim,
            )
            if state_keys is None or state_values is None:
                key_prefix, value_prefix = _event_past_prefix(event)
                past_key = np.asarray(fixture[f"{key_prefix}_{suffix}"], dtype=np.float32)
                past_value = np.asarray(fixture[f"{value_prefix}_{suffix}"], dtype=np.float32)
            else:
                past_key = np.asarray(state_keys[layer], dtype=np.float32)
                past_value = np.asarray(state_values[layer], dtype=np.float32)
            actual_cache_key = _expected_appended_cache(past_key, actual_key)
            actual_cache_value = _expected_appended_cache(past_value, actual_value)
            next_keys[layer] = actual_cache_key
            next_values[layer] = actual_cache_value
            if layer not in layers:
                continue
            if f"{prefix}_feedback_current_key_{suffix}" in fixture:
                expected_key = np.asarray(fixture[f"{prefix}_feedback_current_key_{suffix}"], dtype=np.float32)
                expected_value = np.asarray(fixture[f"{prefix}_feedback_current_value_{suffix}"], dtype=np.float32)
                _compare(
                    f"qwen2_fixed_cache_{event_label}_layer{layer}_current_key",
                    actual_key,
                    expected_key,
                    atol=kv_atol,
                    rtol=kv_rtol,
                )
                _compare(
                    f"qwen2_fixed_cache_{event_label}_layer{layer}_current_value",
                    actual_value,
                    expected_value,
                    atol=kv_atol,
                    rtol=kv_rtol,
                )
            _compare(
                f"qwen2_fixed_cache_{event_label}_layer{layer}_cache_key",
                actual_cache_key,
                expected_cache_key,
                atol=kv_atol,
                rtol=kv_rtol,
            )
            _compare(
                f"qwen2_fixed_cache_{event_label}_layer{layer}_cache_value",
                actual_cache_value,
                expected_cache_value,
                atol=kv_atol,
                rtol=kv_rtol,
            )
        return tuple(key for key in next_keys if key is not None), tuple(value for value in next_values if value is not None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--fixture", default=str(DEFAULT_FIXTURE))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--steps", default=None, help="Deprecated alias for --events using step indexes")
    parser.add_argument("--events", default="step:0,step:1", help="Comma-separated events, e.g. step:0,step:1 or audio:0,audio:1")
    parser.add_argument("--layers", default="0,1,27", help="Comma-separated layer indexes or 'all' for K/V checks")
    parser.add_argument("--max-n-past", type=int, default=13)
    parser.add_argument("--atol", type=float, default=8e-4)
    parser.add_argument("--rtol", type=float, default=8e-5)
    parser.add_argument("--kv-atol", type=float, default=8e-5)
    parser.add_argument("--kv-rtol", type=float, default=8e-5)
    parser.add_argument("--logits-atol", type=float, default=8e-4)
    parser.add_argument("--logits-rtol", type=float, default=8e-5)
    parser.add_argument(
        "--chain-state",
        action="store_true",
        help="Feed each event with the C++ cache produced by the previous event after the first event",
    )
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
        events = _parse_events(str(args.steps) if args.steps is not None else str(args.events), fixture)
        layer_count = _layer_count(fixture)
        layers = _parse_indexes(str(args.layers), available=list(range(layer_count)))
        if args.chain_state:
            _run_chain(
                binary=binary,
                model=model,
                fixture=fixture,
                events=events,
                layer_count=layer_count,
                layers=layers,
                max_n_past=int(args.max_n_past),
                threads=int(args.threads),
                atol=float(args.atol),
                rtol=float(args.rtol),
                kv_atol=float(args.kv_atol),
                kv_rtol=float(args.kv_rtol),
                logits_atol=float(args.logits_atol),
                logits_rtol=float(args.logits_rtol),
            )
            return
        state_keys: tuple[np.ndarray, ...] | None = None
        state_values: tuple[np.ndarray, ...] | None = None
        for event in events:
            next_keys, next_values = _run_one(
                binary=binary,
                model=model,
                fixture=fixture,
                event=event,
                layer_count=layer_count,
                layers=layers,
                max_n_past=int(args.max_n_past),
                threads=int(args.threads),
                atol=float(args.atol),
                rtol=float(args.rtol),
                kv_atol=float(args.kv_atol),
                kv_rtol=float(args.kv_rtol),
                logits_atol=float(args.logits_atol),
                logits_rtol=float(args.logits_rtol),
                state_keys=state_keys,
                state_values=state_values,
            )


if __name__ == "__main__":
    main()

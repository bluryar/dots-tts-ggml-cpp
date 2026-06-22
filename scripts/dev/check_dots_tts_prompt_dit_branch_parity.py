#!/usr/bin/env python3
# /// script
# dependencies = ["numpy", "pydantic", "safetensors", "tokenizers"]
# ///
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path("/root/code/ggbond")
PY_PROJECT = REPO_ROOT / "projects/dots-tts-ggml-py"
for path in (REPO_ROOT, PY_PROJECT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import ggbond

from dots_tts_ggml_py.paths import DEFAULT_GGUF_PATH
from dots_tts_ggml_py.graphs import DiTBlockGraph, DiTFinalLayerGraph, DiTInputLayerGraph, DiTTimeEmbeddingGraph
from dots_tts_ggml_py.runtime.core import DotsTtsRuntime
from dots_tts_ggml_py.runtime.dit import _attention_mask_to_ggml_additive, _ggml_flat_to_source_2d, _run_graph_and_read
from dots_tts_ggml_py.runtime.scheduler import flow_matching_time_hiddens, sample_latent_noise_patches
from dots_tts_ggml_py.schedule import audio_placeholder_token_ids, build_generation_schedule_by_name


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check prompt-conditioned DiT branch slices against Python runtime",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--basic-binary", required=True)
    parser.add_argument("--block-binary", required=True)
    parser.add_argument("--model", default=str(DEFAULT_GGUF_PATH))
    parser.add_argument("--audio", default="/root/code/ggbond/models/test.wav")
    parser.add_argument("--text", default="继续。")
    parser.add_argument("--prompt-text", default="提示。")
    parser.add_argument("--template-name", default="tts")
    parser.add_argument("--prompt-patch-count", type=int, default=1)
    parser.add_argument("--decode-patch-count", type=int, default=2)
    parser.add_argument("--debug-audio-index", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--block-indexes", default="0,1,17")
    parser.add_argument(
        "--dump-prefix",
        default=None,
        help="Optional C++ prompt-streaming debug prefix. When set, use PREFIX.conditioned_sequence0.f32, "
        "PREFIX.decode_positions.i32, PREFIX.decode_attention_mask.f32, and PREFIX.velocity_c0.f32.",
    )
    return parser


def _max_abs_report(name: str, actual: np.ndarray, expected: np.ndarray) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(f"{name} shape mismatch actual={actual.shape} expected={expected.shape}")
    diff = np.abs(actual.astype(np.float32, copy=False) - expected.astype(np.float32, copy=False))
    index = tuple(int(i) for i in np.unravel_index(int(np.argmax(diff)), diff.shape)) if diff.size else ()
    print(
        f"dots.tts.cpp.parity.prompt_dit_branch.{name} "
        f"shape={actual.shape} max_abs={float(diff.max()) if diff.size else 0.0:.9g} "
        f"index={index} actual={float(actual[index]) if diff.size else 0.0:.9g} "
        f"expected={float(expected[index]) if diff.size else 0.0:.9g}"
    )


def _audio_event_by_index(result, audio_index: int):
    for event in result.events:
        if event.kind == "audio" and int(event.audio.audio_index) == int(audio_index):
            return event.audio
    raise AssertionError(f"expected audio event index {audio_index}")


def _read_exact(path: Path, dtype: np.dtype, shape: tuple[int, ...]) -> np.ndarray:
    values = np.fromfile(path, dtype=dtype)
    expected = int(np.prod(shape))
    if values.size != expected:
        raise AssertionError(f"{path} element count mismatch actual={values.size} expected={expected}")
    return values.reshape(shape)


def _run_basic(
    binary: Path,
    model: Path,
    kind: str,
    values: np.ndarray,
    seq_len: int,
    tmp_path: Path,
    *,
    time_embed: np.ndarray | None,
    backend: str,
    threads: int,
    device: int,
) -> np.ndarray:
    in_path = tmp_path / f"{kind}.in.f32"
    out_path = tmp_path / f"{kind}.out.f32"
    np.ascontiguousarray(values, dtype=np.float32).tofile(in_path)
    cmd = [
        str(binary),
        "--model",
        str(model),
        "--kind",
        kind,
        "--input",
        str(in_path),
        "--seq-len",
        str(seq_len),
        "--out",
        str(out_path),
        "--backend",
        backend,
        "--threads",
        str(threads),
        "--device",
        str(device),
    ]
    if time_embed is not None:
        time_path = tmp_path / f"{kind}.time.f32"
        np.ascontiguousarray(time_embed, dtype=np.float32).tofile(time_path)
        cmd.extend(["--time-embed", str(time_path)])
    subprocess.run(cmd, check=True)
    return np.fromfile(out_path, dtype=np.float32)


def _run_block(
    binary: Path,
    model: Path,
    block_index: int,
    hidden: np.ndarray,
    time_embed: np.ndarray,
    positions: np.ndarray,
    attention_mask: np.ndarray,
    tmp_path: Path,
    *,
    backend: str,
    threads: int,
    device: int,
) -> np.ndarray:
    in_path = tmp_path / f"block{block_index:03d}.in.f32"
    time_path = tmp_path / f"block{block_index:03d}.time.f32"
    pos_path = tmp_path / f"block{block_index:03d}.pos.i32"
    mask_path = tmp_path / f"block{block_index:03d}.mask.f32"
    out_path = tmp_path / f"block{block_index:03d}.out.f32"
    np.ascontiguousarray(hidden, dtype=np.float32).tofile(in_path)
    np.ascontiguousarray(time_embed, dtype=np.float32).tofile(time_path)
    np.ascontiguousarray(positions, dtype=np.int32).tofile(pos_path)
    np.ascontiguousarray(attention_mask, dtype=np.float32).tofile(mask_path)
    subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--block-index",
            str(block_index),
            "--input",
            str(in_path),
            "--time-embed",
            str(time_path),
            "--positions",
            str(pos_path),
            "--attention-mask",
            str(mask_path),
            "--seq-len",
            str(hidden.shape[0]),
            "--out",
            str(out_path),
            "--backend",
            backend,
            "--threads",
            str(threads),
            "--device",
            str(device),
        ],
        check=True,
    )
    return np.fromfile(out_path, dtype=np.float32)


def _py_time_embed(session: ggbond.Session, runtime: DotsTtsRuntime, time_hidden: np.ndarray) -> np.ndarray:
    graph = DiTTimeEmbeddingGraph.build(runtime.spec, runtime.scheduled_latent().dit_weights)
    try:
        return _run_graph_and_read(
            session,
            graph.graph,
            lambda: session.backend.tensor_set(graph.time_hidden, time_hidden),
            lambda: _ggml_flat_to_source_2d(
                session.backend.tensor_get(graph.time_embed),
                ne0=runtime.spec.dit.hidden_size,
                ne1=1,
            ),
        )
    finally:
        graph.close()


def _py_input_layer(session: ggbond.Session, runtime: DotsTtsRuntime, sequence: np.ndarray) -> np.ndarray:
    graph = DiTInputLayerGraph.build(runtime.spec, runtime.scheduled_latent().dit_weights, seq_len=int(sequence.shape[0]))
    try:
        return _run_graph_and_read(
            session,
            graph.graph,
            lambda: session.backend.tensor_set(graph.sequence, sequence),
            lambda: _ggml_flat_to_source_2d(
                session.backend.tensor_get(graph.input_embed),
                ne0=runtime.spec.dit.hidden_size,
                ne1=int(sequence.shape[0]),
            ),
        )
    finally:
        graph.close()


def _py_block(
    session: ggbond.Session,
    runtime: DotsTtsRuntime,
    block_index: int,
    hidden: np.ndarray,
    time_embed: np.ndarray,
    positions: np.ndarray,
    attention_mask: np.ndarray,
) -> np.ndarray:
    graph = DiTBlockGraph.build(
        runtime.spec,
        runtime.scheduled_latent().dit_weights.blocks[block_index],
        seq_len=int(hidden.shape[0]),
        use_attention_mask=True,
    )
    additive = _attention_mask_to_ggml_additive(
        attention_mask,
        seq_len=int(hidden.shape[0]),
        head_count=int(runtime.spec.dit.head_count),
    )
    try:
        def set_inputs() -> None:
            session.backend.tensor_set(graph.x, hidden)
            session.backend.tensor_set(graph.time_embed, time_embed)
            if graph.positions is not None:
                session.backend.tensor_set(graph.positions, positions)
            if graph.attention_mask is not None:
                session.backend.tensor_set(graph.attention_mask, additive)

        return _run_graph_and_read(
            session,
            graph.graph,
            set_inputs,
            lambda: _ggml_flat_to_source_2d(
                session.backend.tensor_get(graph.block_out),
                ne0=runtime.spec.dit.hidden_size,
                ne1=int(hidden.shape[0]),
            ),
        )
    finally:
        graph.close()


def _py_final(session: ggbond.Session, runtime: DotsTtsRuntime, hidden: np.ndarray, time_embed: np.ndarray) -> np.ndarray:
    graph = DiTFinalLayerGraph.build(runtime.spec, runtime.scheduled_latent().dit_weights, seq_len=int(hidden.shape[0]))
    try:
        return _run_graph_and_read(
            session,
            graph.graph,
            lambda: (session.backend.tensor_set(graph.x, hidden), session.backend.tensor_set(graph.time_embed, time_embed)),
            lambda: _ggml_flat_to_source_2d(
                session.backend.tensor_get(graph.output),
                ne0=runtime.spec.dit.output_dim,
                ne1=int(hidden.shape[0]),
            ),
        )
    finally:
        graph.close()


def main() -> None:
    args = get_parser().parse_args()
    block_indexes = [int(part.strip()) for part in str(args.block_indexes).split(",") if part.strip()]
    if not block_indexes:
        raise ValueError("block-indexes must not be empty")

    with ggbond.Session(str(args.backend), n_threads=int(args.threads), device=int(args.device)) as session:
        runtime = DotsTtsRuntime.from_gguf(session, str(Path(args.model)))
        prompt = runtime.prepare_prompt_conditioning_ggml(str(Path(args.audio)), use_prompt_prefill=True, seed=int(args.seed))
        prompt_patches = np.ascontiguousarray(prompt.prompt_patches[: args.prompt_patch_count].astype(np.float32, copy=False))
        prompt_latents = np.ascontiguousarray(
            prompt.prompt_latents[: args.prompt_patch_count * int(runtime.spec.patch_size)].astype(np.float32, copy=False)
        )
        tokenizer = runtime.tokenizer()
        schedule = build_generation_schedule_by_name(
            text=f"{args.prompt_text}{args.text}",
            tokenizer=tokenizer,
            template_name=str(args.template_name),
            max_audio_tokens=int(args.prompt_patch_count) + int(args.decode_patch_count),
        )
        audio_ids = np.asarray(sorted(audio_placeholder_token_ids(tokenizer)), dtype=np.int32)
        z0 = sample_latent_noise_patches(runtime.spec, patch_count=int(args.decode_patch_count), seed=int(args.seed))
        time_hiddens = flow_matching_time_hiddens(runtime.spec, num_steps=1)
        latent_mean, latent_var = runtime.load_latent_stats()
        scheduled = runtime.scheduled_latent()
        result = scheduled.run_prompt_free_streaming_schedule(
            schedule_ids=np.asarray(schedule.schedule_ids, dtype=np.int32),
            audio_placeholder_ids=set(int(x) for x in audio_ids.tolist()),
            prompt_patches=prompt_patches,
            prompt_latents=prompt_latents,
            latent_mean=latent_mean,
            latent_var=latent_var,
            guidance_scale=1.0,
            num_steps=1,
            max_decode_patch_count=int(args.decode_patch_count),
            eos_threshold=0.8,
            z0_patches=z0,
            optimized_decode_inputs=False,
        )
        audio = _audio_event_by_index(result, int(args.debug_audio_index))
        step = audio.latent_step
        latent_start = int(step.decode_inputs.input_sequence.shape[0]) - int(runtime.spec.patch_size)
        conditioned = step.decode_inputs.input_sequence.copy()
        conditioned[latent_start:] = step.z_projected[0]
        positions = step.decode_inputs.positions
        bool_mask = step.decode_inputs.attention_mask.astype(bool, copy=False)
        owner_velocity_tail: np.ndarray | None = None
        using_cpp_dump = args.dump_prefix is not None
        if args.dump_prefix is not None:
            dump_prefix = Path(str(args.dump_prefix))
            conditioned = _read_exact(
                Path(str(dump_prefix) + ".conditioned_sequence0.f32"),
                np.float32,
                step.decode_inputs.input_sequence.shape,
            )
            positions = _read_exact(
                Path(str(dump_prefix) + ".decode_positions.i32"),
                np.int32,
                step.decode_inputs.positions.shape,
            )
            bool_mask = _read_exact(
                Path(str(dump_prefix) + ".decode_attention_mask.f32"),
                np.float32,
                step.decode_inputs.attention_mask.shape,
            ).astype(bool, copy=False)
            owner_velocity_tail = _read_exact(
                Path(str(dump_prefix) + ".velocity_c0.f32"),
                np.float32,
                step.velocities[0].shape,
            )
        attention_mask = runtime.scheduled_latent().dit_solver()._attention_mask_to_ggml_additive_for_test(  # type: ignore[attr-defined]
            step.decode_inputs.attention_mask
        ) if False else None
        # Public runtime paths expect the GGML additive order. Reuse the same helper
        # shape conversion as the C++ prompt fixture by constructing it explicitly.
        seq_len = int(bool_mask.shape[0])
        head_count = int(runtime.spec.dit.head_count)
        additive = np.zeros((head_count, seq_len, seq_len), dtype=np.float32)
        additive[:, :, :] = np.where(bool_mask[None, :, :], 0.0, -3.4028234663852886e38).astype(np.float32)
        attention_mask = np.ascontiguousarray(additive.reshape(-1), dtype=np.float32)

        expected_time = _py_time_embed(session, runtime, time_hiddens[0:1])
        expected_input = _py_input_layer(session, runtime, conditioned)
        expected_by_block: dict[int, np.ndarray] = {}
        cur = expected_input
        for block_index in range(max(block_indexes) + 1):
            cur = _py_block(session, runtime, block_index, cur, expected_time, positions, step.decode_inputs.attention_mask)
            if block_index in block_indexes:
                expected_by_block[block_index] = cur.copy()
        expected_final = _py_final(session, runtime, cur, expected_time)
        expected_velocity_tail = expected_final[latent_start:]
        if owner_velocity_tail is not None:
            _max_abs_report("python_final_tail_vs_cpp_owner_velocity_c0", expected_velocity_tail, owner_velocity_tail)
        if using_cpp_dump:
            print("dots.tts.cpp.parity.prompt_dit_branch.input_source=cpp_dump")
        else:
            print("dots.tts.cpp.parity.prompt_dit_branch.input_source=python_runtime")

    with tempfile.TemporaryDirectory(prefix="dots_tts_prompt_dit_branch_") as tmp:
        tmp_path = Path(tmp)
        actual_time = _run_basic(
            Path(args.basic_binary),
            Path(args.model),
            "time",
            time_hiddens[0:1],
            1,
            tmp_path,
            time_embed=None,
            backend=str(args.backend),
            threads=int(args.threads),
            device=int(args.device),
        ).reshape(expected_time.shape)
        _max_abs_report("time_embed", actual_time, expected_time)

        actual_input = _run_basic(
            Path(args.basic_binary),
            Path(args.model),
            "input",
            conditioned,
            conditioned.shape[0],
            tmp_path,
            time_embed=None,
            backend=str(args.backend),
            threads=int(args.threads),
            device=int(args.device),
        ).reshape(expected_input.shape)
        _max_abs_report("input_layer", actual_input, expected_input)

        cur_actual = actual_input
        for block_index in range(max(block_indexes) + 1):
            cur_actual = _run_block(
                Path(args.block_binary),
                Path(args.model),
                block_index,
                cur_actual,
                expected_time,
                positions,
                attention_mask,
                tmp_path,
                backend=str(args.backend),
                threads=int(args.threads),
                device=int(args.device),
            ).reshape(expected_input.shape)
            if block_index in block_indexes:
                _max_abs_report(f"block{block_index:03d}", cur_actual, expected_by_block[block_index])

        actual_final = _run_basic(
            Path(args.basic_binary),
            Path(args.model),
            "final",
            cur_actual,
            cur_actual.shape[0],
            tmp_path,
            time_embed=expected_time,
            backend=str(args.backend),
            threads=int(args.threads),
            device=int(args.device),
        ).reshape(expected_final.shape)
        _max_abs_report("final_layer", actual_final, expected_final)
        actual_velocity_tail = actual_final[latent_start:]
        _max_abs_report("final_tail", actual_velocity_tail, expected_velocity_tail)
        if owner_velocity_tail is not None:
            _max_abs_report("cpp_per_block_tail_vs_cpp_owner_velocity_c0", actual_velocity_tail, owner_velocity_tail)


if __name__ == "__main__":
    main()

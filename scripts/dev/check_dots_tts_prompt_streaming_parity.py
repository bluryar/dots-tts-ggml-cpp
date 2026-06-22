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
from dots_tts_ggml_py.runtime.core import DotsTtsRuntime
from dots_tts_ggml_py.runtime.scheduler import flow_matching_time_hiddens, sample_latent_noise_patches
from dots_tts_ggml_py.schedule import audio_placeholder_token_ids, build_generation_schedule_by_name


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check dots.tts.cpp prompt-prefilled streaming parity",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--binary", required=True)
    parser.add_argument("--audio", default="/root/code/ggbond/models/test.wav")
    parser.add_argument("--model", default=str(DEFAULT_GGUF_PATH))
    parser.add_argument("--text", default="继续。")
    parser.add_argument("--prompt-text", default="提示。")
    parser.add_argument("--template-name", default="tts")
    parser.add_argument("--prompt-patch-count", type=int, default=1)
    parser.add_argument("--decode-patch-count", type=int, default=2)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--eos-threshold", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--atol", type=float, default=2e-4)
    parser.add_argument("--rtol", type=float, default=2e-4)
    parser.add_argument("--debug-dir", default=None, help="Optional directory for first-audio-event slice comparisons")
    parser.add_argument("--debug-audio-index", type=int, default=0, help="Audio event index used for debug slice comparisons")
    return parser


def _compare(name: str, actual: np.ndarray, expected: np.ndarray, atol: float, rtol: float) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(f"{name} shape mismatch actual={actual.shape} expected={expected.shape}")
    if not np.all(np.isfinite(actual)):
        raise AssertionError(f"{name} contains non-finite values")
    if not np.allclose(actual, expected, atol=atol, rtol=rtol):
        diff = np.abs(actual - expected)
        index = tuple(int(i) for i in np.unravel_index(int(np.argmax(diff)), diff.shape))
        raise AssertionError(
            f"{name} mismatch max_abs={float(diff.max()):.9g} "
            f"atol={atol:g} rtol={rtol:g} index={index} "
            f"actual={float(actual[index]):.9g} expected={float(expected[index]):.9g}"
        )


def _max_abs_report(name: str, actual: np.ndarray, expected: np.ndarray) -> str:
    if actual.shape != expected.shape:
        return f"{name}: shape_mismatch actual={actual.shape} expected={expected.shape}"
    if actual.size == 0:
        return f"{name}: empty"
    diff = np.abs(actual.astype(np.float32, copy=False) - expected.astype(np.float32, copy=False))
    index = tuple(int(i) for i in np.unravel_index(int(np.argmax(diff)), diff.shape))
    return (
        f"{name}: shape={actual.shape} max_abs={float(diff.max()):.9g} "
        f"index={index} actual={float(actual[index]):.9g} expected={float(expected[index]):.9g}"
    )


def _audio_event_by_index(result, audio_index: int):
    for event in result.events:
        if event.kind == "audio" and int(event.audio.audio_index) == int(audio_index):
            return event.audio
    raise AssertionError(f"expected audio event index {audio_index}")


def main() -> None:
    args = get_parser().parse_args()
    prompt_patch_count = int(args.prompt_patch_count)
    decode_patch_count = int(args.decode_patch_count)
    if prompt_patch_count <= 0 or decode_patch_count <= 0:
        raise ValueError("patch counts must be positive")

    with ggbond.Session(str(args.backend), n_threads=int(args.threads), device=int(args.device)) as session:
        runtime = DotsTtsRuntime.from_gguf(session, str(Path(args.model)))
        prompt = runtime.prepare_prompt_conditioning_ggml(
            str(Path(args.audio)),
            use_prompt_prefill=True,
            seed=int(args.seed),
        )
        prompt_patches = np.ascontiguousarray(prompt.prompt_patches[:prompt_patch_count].astype(np.float32, copy=False))
        prompt_latents = np.ascontiguousarray(
            prompt.prompt_latents[: prompt_patch_count * int(runtime.spec.patch_size)].astype(np.float32, copy=False)
        )
        tokenizer = runtime.tokenizer()
        schedule = build_generation_schedule_by_name(
            text=f"{args.prompt_text}{args.text}",
            tokenizer=tokenizer,
            template_name=str(args.template_name),
            max_audio_tokens=prompt_patch_count + decode_patch_count,
        )
        audio_ids = np.asarray(sorted(audio_placeholder_token_ids(tokenizer)), dtype=np.int32)
        z0 = sample_latent_noise_patches(runtime.spec, patch_count=decode_patch_count, seed=int(args.seed))
        time_hiddens = flow_matching_time_hiddens(runtime.spec, num_steps=int(args.steps))
        latent_mean, latent_var = runtime.load_latent_stats()
        scheduled = runtime.scheduled_latent()
        expected = scheduled.run_prompt_free_streaming_schedule(
            schedule_ids=np.asarray(schedule.schedule_ids, dtype=np.int32),
            audio_placeholder_ids=set(int(x) for x in audio_ids.tolist()),
            prompt_patches=prompt_patches,
            prompt_latents=prompt_latents,
            latent_mean=latent_mean,
            latent_var=latent_var,
            guidance_scale=float(args.guidance_scale),
            num_steps=int(args.steps),
            max_decode_patch_count=decode_patch_count,
            eos_threshold=float(args.eos_threshold),
            z0_patches=z0,
            optimized_decode_inputs=False,
        )
        expected_payload = expected.payload_latent_patches().reshape(-1, int(runtime.spec.latent_dim))
        expected_branch_debug = None
        if args.debug_dir is not None:
            audio = _audio_event_by_index(expected, int(args.debug_audio_index))
            latent_step = audio.latent_step
            latent_start = int(latent_step.decode_inputs.input_sequence.shape[0]) - int(runtime.spec.patch_size)
            conditioned = latent_step.decode_inputs.input_sequence.copy()
            unconditioned = latent_step.decode_inputs.cfg_sequence.copy()
            conditioned[latent_start:] = latent_step.z_projected[0]
            unconditioned[latent_start:] = latent_step.z_projected[0]
            dit = scheduled.dit_solver()
            velocity_c_full = dit.velocity(
                sequence=conditioned,
                time_hidden=time_hiddens[0:1],
                positions=latent_step.decode_inputs.positions,
                attention_mask=latent_step.decode_inputs.attention_mask,
            )
            velocity_u_full = dit.velocity(
                sequence=unconditioned,
                time_hidden=time_hiddens[0:1],
                positions=latent_step.decode_inputs.positions,
                attention_mask=latent_step.decode_inputs.attention_mask,
            )
            expected_branch_debug = {
                "velocity_c0": velocity_c_full[latent_start:].copy(),
                "velocity_u0": velocity_u_full[latent_start:].copy(),
            }

    with tempfile.TemporaryDirectory(prefix="dots_tts_prompt_streaming_") as tmp:
        tmp_path = Path(tmp)
        schedule_path = tmp_path / "schedule.i32"
        audio_ids_path = tmp_path / "audio_ids.i32"
        patches_path = tmp_path / "prompt_patches.f32"
        latents_path = tmp_path / "prompt_latents.f32"
        z0_path = tmp_path / "z0.f32"
        time_path = tmp_path / "time.f32"
        payload_path = tmp_path / "payload.f32"
        meta_path = tmp_path / "meta.i64"
        debug_prefix = None
        if args.debug_dir is not None:
            debug_root = Path(args.debug_dir)
            debug_root.mkdir(parents=True, exist_ok=True)
            debug_prefix = debug_root / f"prompt_streaming_{args.backend}"
        np.asarray(schedule.schedule_ids, dtype=np.int32).tofile(schedule_path)
        audio_ids.tofile(audio_ids_path)
        prompt_patches.tofile(patches_path)
        prompt_latents.tofile(latents_path)
        np.asarray(z0, dtype=np.float32).tofile(z0_path)
        np.asarray(time_hiddens, dtype=np.float32).tofile(time_path)
        subprocess.run(
            [
                str(args.binary),
                "--model",
                str(args.model),
                "--schedule",
                str(schedule_path),
                "--audio-ids",
                str(audio_ids_path),
                "--prompt-patches",
                str(patches_path),
                "--prompt-latents",
                str(latents_path),
                "--prompt-patch-count",
                str(prompt_patch_count),
                "--z0-patches",
                str(z0_path),
                "--time-hiddens",
                str(time_path),
                "--guidance-scale",
                str(args.guidance_scale),
                "--eos-threshold",
                str(args.eos_threshold),
                "--max-audio-patch-count",
                str(prompt_patch_count + decode_patch_count),
                "--payload",
                str(payload_path),
                "--meta",
                str(meta_path),
                *(
                    [
                        "--debug-prefix",
                        str(debug_prefix),
                        "--debug-audio-index",
                        str(args.debug_audio_index),
                    ]
                    if debug_prefix is not None
                    else []
                ),
                "--backend",
                str(args.backend),
                "--threads",
                str(args.threads),
                "--device",
                str(args.device),
            ],
            check=True,
        )
        meta = np.fromfile(meta_path, dtype=np.int64)
        if meta.shape != (6,):
            raise AssertionError(f"prompt streaming meta shape mismatch: {meta.shape}")
        emitted, payload_count, dropped, llm_position, patch_seq_len, event_count = [int(x) for x in meta]
        if emitted != decode_patch_count:
            raise AssertionError(f"emitted mismatch actual={emitted} expected={decode_patch_count}")
        if payload_count != int(expected.payload_audio_patch_count):
            raise AssertionError(f"payload_count mismatch actual={payload_count} expected={expected.payload_audio_patch_count}")
        if dropped != int(expected.dropped_regenerated_prompt_patch_count):
            raise AssertionError(f"drop mismatch actual={dropped} expected={expected.dropped_regenerated_prompt_patch_count}")
        if llm_position != int(expected.state.position):
            raise AssertionError(f"llm position mismatch actual={llm_position} expected={expected.state.position}")
        if patch_seq_len != int(expected.state.patch_state.seq_len):
            raise AssertionError(f"patch seq mismatch actual={patch_seq_len} expected={expected.state.patch_state.seq_len}")
        if event_count != int(len(expected.events)):
            raise AssertionError(f"event count mismatch actual={event_count} expected={len(expected.events)}")
        actual_payload = np.fromfile(payload_path, dtype=np.float32).reshape(expected_payload.shape)

        debug_reports: list[str] = []
        if debug_prefix is not None:
            audio = _audio_event_by_index(expected, int(args.debug_audio_index))
            latent_step = audio.latent_step
            debug_meta = np.fromfile(Path(str(debug_prefix) + ".debug_meta.i64"), dtype=np.int64)
            if debug_meta.shape != (8,):
                raise AssertionError(f"debug meta shape mismatch: {debug_meta.shape}")
            seq_len, total_len, history_bucket, velocity_count, z_after_count, logits_head_count, schedule_position, audio_index = [
                int(x) for x in debug_meta
            ]
            if seq_len <= 0 or seq_len > int(latent_step.decode_inputs.input_sequence.shape[0]):
                raise AssertionError(
                    f"debug seq_len out of range actual={seq_len} total={latent_step.decode_inputs.input_sequence.shape[0]}"
                )
            if total_len != int(latent_step.decode_inputs.attention_mask.shape[0]):
                raise AssertionError(f"debug total_len mismatch actual={total_len} expected={latent_step.decode_inputs.attention_mask.shape[0]}")
            if history_bucket != int(latent_step.decode_inputs.history_bucket_capacity):
                raise AssertionError(
                    f"debug history bucket mismatch actual={history_bucket} expected={latent_step.decode_inputs.history_bucket_capacity}"
                )
            if velocity_count != len(latent_step.velocities) or z_after_count != len(latent_step.z_after):
                raise AssertionError("debug DiT step count mismatch")
            if schedule_position != int(audio.schedule_position) or audio_index != int(audio.audio_index):
                raise AssertionError("debug audio event position/index mismatch")

            debug_reports.extend(
                [
                    _max_abs_report(
                        "decode_input_sequence",
                        np.fromfile(Path(str(debug_prefix) + ".decode_input_sequence.f32"), dtype=np.float32).reshape(
                            latent_step.decode_inputs.input_sequence.shape
                        ),
                        latent_step.decode_inputs.input_sequence,
                    ),
                    _max_abs_report(
                        "decode_cfg_sequence",
                        np.fromfile(Path(str(debug_prefix) + ".decode_cfg_sequence.f32"), dtype=np.float32).reshape(
                            latent_step.decode_inputs.cfg_sequence.shape
                        ),
                        latent_step.decode_inputs.cfg_sequence,
                    ),
                    _max_abs_report(
                        "decode_attention_mask",
                        np.fromfile(Path(str(debug_prefix) + ".decode_attention_mask.f32"), dtype=np.float32).reshape(
                            latent_step.decode_inputs.attention_mask.shape
                        ),
                        latent_step.decode_inputs.attention_mask.astype(np.float32, copy=False),
                    ),
                    _max_abs_report(
                        "decode_positions",
                        np.fromfile(Path(str(debug_prefix) + ".decode_positions.i32"), dtype=np.int32),
                        latent_step.decode_inputs.positions,
                    ),
                    _max_abs_report(
                        "velocity0",
                        np.fromfile(Path(str(debug_prefix) + ".velocity0.f32"), dtype=np.float32).reshape(latent_step.velocities[0].shape),
                        latent_step.velocities[0],
                    ),
                    _max_abs_report(
                        "velocity_c0",
                        np.fromfile(Path(str(debug_prefix) + ".velocity_c0.f32"), dtype=np.float32).reshape(
                            expected_branch_debug["velocity_c0"].shape
                        ),
                        expected_branch_debug["velocity_c0"],
                    ),
                    _max_abs_report(
                        "velocity_u0",
                        np.fromfile(Path(str(debug_prefix) + ".velocity_u0.f32"), dtype=np.float32).reshape(
                            expected_branch_debug["velocity_u0"].shape
                        ),
                        expected_branch_debug["velocity_u0"],
                    ),
                    _max_abs_report(
                        "z_after0",
                        np.fromfile(Path(str(debug_prefix) + ".z_after0.f32"), dtype=np.float32).reshape(latent_step.z_after[0].shape),
                        latent_step.z_after[0],
                    ),
                    _max_abs_report(
                        "final_z",
                        np.fromfile(Path(str(debug_prefix) + ".final_z.f32"), dtype=np.float32).reshape(latent_step.audio_patch_normalized.shape),
                        latent_step.audio_patch_normalized,
                    ),
                    _max_abs_report(
                        "audio_patch_denormalized",
                        np.fromfile(Path(str(debug_prefix) + ".audio_patch_denormalized.f32"), dtype=np.float32).reshape(
                            latent_step.audio_patch_denormalized.shape
                        ),
                        latent_step.audio_patch_denormalized,
                    ),
                    _max_abs_report(
                        "history_projected",
                        np.fromfile(Path(str(debug_prefix) + ".history_projected.f32"), dtype=np.float32).reshape(
                            latent_step.history_projected.shape
                        ),
                        latent_step.history_projected,
                    ),
                    _max_abs_report(
                        "patch_embedding",
                        np.fromfile(Path(str(debug_prefix) + ".patch_embedding.f32"), dtype=np.float32).reshape(
                            latent_step.feedback.patch_embedding.shape
                        ),
                        latent_step.feedback.patch_embedding,
                    ),
                    _max_abs_report(
                        "feedback_hidden",
                        np.fromfile(Path(str(debug_prefix) + ".feedback_hidden.f32"), dtype=np.float32).reshape(
                            latent_step.feedback.llm_final_hidden.shape
                        ),
                        latent_step.feedback.llm_final_hidden,
                    ),
                    _max_abs_report(
                        "feedback_logits_head",
                        np.fromfile(Path(str(debug_prefix) + ".feedback_logits_head.f32"), dtype=np.float32),
                        latent_step.feedback.logits.reshape(-1)[:logits_head_count],
                    ),
                ]
            )
            if latent_step.appended_hidden is not None:
                appended_projected, appended_null_projected = latent_step.appended_hidden
                debug_reports.extend(
                    [
                        _max_abs_report(
                            "appended_projected_hidden",
                            np.fromfile(Path(str(debug_prefix) + ".appended_projected_hidden.f32"), dtype=np.float32).reshape(
                                appended_projected.shape
                            ),
                            appended_projected,
                        ),
                        _max_abs_report(
                            "appended_null_projected_hidden",
                            np.fromfile(Path(str(debug_prefix) + ".appended_null_projected_hidden.f32"), dtype=np.float32).reshape(
                                appended_null_projected.shape
                            ),
                            appended_null_projected,
                        ),
                    ]
                )
            selected_layers = sorted({0, 1, len(latent_step.llm_cache_keys) - 1})
            for layer_index in selected_layers:
                if layer_index < 0 or layer_index >= len(latent_step.llm_cache_keys):
                    continue
                key_path = Path(str(debug_prefix) + f".llm_cache_key.{layer_index}.f32")
                value_path = Path(str(debug_prefix) + f".llm_cache_value.{layer_index}.f32")
                if key_path.exists():
                    debug_reports.append(
                        _max_abs_report(
                            f"llm_cache_key.{layer_index}",
                            np.fromfile(key_path, dtype=np.float32).reshape(latent_step.llm_cache_keys[layer_index].shape),
                            latent_step.llm_cache_keys[layer_index],
                        )
                    )
                if value_path.exists():
                    debug_reports.append(
                        _max_abs_report(
                            f"llm_cache_value.{layer_index}",
                            np.fromfile(value_path, dtype=np.float32).reshape(latent_step.llm_cache_values[layer_index].shape),
                            latent_step.llm_cache_values[layer_index],
                        )
                    )

    _compare("prompt_streaming.payload", actual_payload, expected_payload, float(args.atol), float(args.rtol))
    diff = np.abs(actual_payload - expected_payload)
    print(
        "dots.tts.cpp.parity.prompt_streaming ok "
        f"backend={args.backend} emitted={emitted} payload={payload_count} dropped={dropped} "
        f"shape={actual_payload.shape} max_abs={float(diff.max()):.9g}"
    )
    for report in debug_reports:
        print("  " + report)


if __name__ == "__main__":
    main()

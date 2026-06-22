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
from dots_tts_ggml_py.schedule import audio_placeholder_token_ids, build_generation_schedule_by_name


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check dots.tts.cpp prompt scheduler prefill parity",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--binary", required=True)
    parser.add_argument("--latents-binary", required=True)
    parser.add_argument("--audio", default="/root/code/ggbond/models/test.wav")
    parser.add_argument("--model", default=str(DEFAULT_GGUF_PATH))
    parser.add_argument("--text", default="继续说一句。")
    parser.add_argument("--prompt-text", default="这是提示音频。")
    parser.add_argument("--template-name", default="tts")
    parser.add_argument("--prompt-patch-count", type=int, default=1)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--atol", type=float, default=8e-5)
    parser.add_argument("--rtol", type=float, default=8e-5)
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


def main() -> None:
    args = get_parser().parse_args()
    prompt_patch_count = int(args.prompt_patch_count)
    if prompt_patch_count <= 0:
        raise ValueError("--prompt-patch-count must be positive")

    with ggbond.Session(str(args.backend), n_threads=int(args.threads), device=int(args.device)) as session:
        runtime = DotsTtsRuntime.from_gguf(session, str(Path(args.model)))
        prompt = runtime.prepare_prompt_conditioning_ggml(
            str(Path(args.audio)),
            use_prompt_prefill=True,
            seed=int(args.seed),
        )
        if int(prompt.prompt_patch_count) < prompt_patch_count:
            raise AssertionError(
                f"prompt produced only {prompt.prompt_patch_count} patches, cannot test {prompt_patch_count}"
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
            max_audio_tokens=prompt_patch_count + 1,
        )
        audio_ids = np.asarray(sorted(audio_placeholder_token_ids(tokenizer)), dtype=np.int32)
        expected = runtime.scheduled_latent().init_prompt_chain(
            schedule_ids=np.asarray(schedule.schedule_ids, dtype=np.int32),
            audio_placeholder_ids=set(int(x) for x in audio_ids.tolist()),
            prompt_patches=prompt_patches,
            prompt_latents=prompt_latents,
            max_audio_patch_count=len(schedule.schedule_ids),
            persistent_cache=True,
        )

    with tempfile.TemporaryDirectory(prefix="dots_tts_prompt_prefill_") as tmp:
        tmp_path = Path(tmp)
        schedule_path = tmp_path / "schedule.i32"
        audio_ids_path = tmp_path / "audio_ids.i32"
        patches_path = tmp_path / "prompt_patches.f32"
        latents_path = tmp_path / "prompt_latents.f32"
        embeddings_path = tmp_path / "embeddings.f32"
        inputs_path = tmp_path / "inputs.f32"
        hidden_path = tmp_path / "hidden.f32"
        logits_path = tmp_path / "logits.f32"
        meta_path = tmp_path / "meta.i64"
        np.asarray(schedule.schedule_ids, dtype=np.int32).tofile(schedule_path)
        audio_ids.tofile(audio_ids_path)
        prompt_patches.tofile(patches_path)
        prompt_latents.tofile(latents_path)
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
                "--max-audio-patch-count",
                str(len(schedule.schedule_ids)),
                "--embeddings",
                str(embeddings_path),
                "--inputs",
                str(inputs_path),
                "--hidden",
                str(hidden_path),
                "--logits",
                str(logits_path),
                "--meta",
                str(meta_path),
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
        if meta.shape != (5,):
            raise AssertionError(f"prompt prefill meta shape mismatch: {meta.shape}")
        cpp_prompt_count, prefill_end, span_count, llm_position, patch_seq_len = [int(x) for x in meta]
        if cpp_prompt_count != prompt_patch_count:
            raise AssertionError(f"prompt count mismatch actual={cpp_prompt_count} expected={prompt_patch_count}")
        if prefill_end != int(expected.prefill_end):
            raise AssertionError(f"prefill_end mismatch actual={prefill_end} expected={expected.prefill_end}")
        if span_count != int(expected.span_positions.shape[0]):
            raise AssertionError(f"span_count mismatch actual={span_count} expected={expected.span_positions.shape[0]}")
        if llm_position != int(expected.state.position):
            raise AssertionError(f"llm_position mismatch actual={llm_position} expected={expected.state.position}")
        if patch_seq_len != int(expected.state.patch_state.seq_len):
            raise AssertionError(f"patch_seq_len mismatch actual={patch_seq_len} expected={expected.state.patch_state.seq_len}")
        embeddings = np.fromfile(embeddings_path, dtype=np.float32).reshape(expected.prompt_patch_embeddings.shape)
        inputs = np.fromfile(inputs_path, dtype=np.float32).reshape(expected.replaced_inputs_embeds.shape)
        hidden = np.fromfile(hidden_path, dtype=np.float32).reshape(expected.prefill.final_hidden.shape)
        logits = np.fromfile(logits_path, dtype=np.float32).reshape(expected.prefill.logits.shape)

    _compare("prompt_prefill.embeddings", embeddings, expected.prompt_patch_embeddings, float(args.atol), float(args.rtol))
    _compare("prompt_prefill.replaced_inputs", inputs, expected.replaced_inputs_embeds, float(args.atol), float(args.rtol))
    _compare("prompt_prefill.final_hidden", hidden, expected.prefill.final_hidden, float(args.atol), float(args.rtol))
    _compare("prompt_prefill.logits", logits, expected.prefill.logits, float(args.atol), float(args.rtol))
    print(
        "dots.tts.cpp.parity.prompt_prefill ok "
        f"backend={args.backend} prompt_patch_count={prompt_patch_count} "
        f"prefill_end={prefill_end} patch_seq_len={patch_seq_len}"
    )


if __name__ == "__main__":
    main()

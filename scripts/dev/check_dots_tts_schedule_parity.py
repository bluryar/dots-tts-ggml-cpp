#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


PROJECTS_ROOT = Path(__file__).resolve().parents[3]
PY_PROJECT = PROJECTS_ROOT / "dots-tts-ggml-py"
DEFAULT_MODEL = Path("/root/code/ggbond/models/dots-tts-base-f32.gguf")
DEFAULT_TOKENIZER = Path("/root/code/ggbond/models/rednote-hilab/dots.tts-base/tokenizer.json")


def _parse_cli_schedule(stderr: str) -> tuple[int, bool]:
    length_match = re.search(r"schedule_len:\s*(\d+)", stderr)
    interleave_match = re.search(r"interleave:\s*(true|false)", stderr)
    if not length_match or not interleave_match:
        raise RuntimeError(f"failed to parse C++ schedule output:\n{stderr}")
    return int(length_match.group(1)), interleave_match.group(1) == "true"


def _cpp_schedule(binary: Path, model: Path, tokenizer: Path, text: str, template_name: str, max_audio_tokens: int) -> tuple[int, bool]:
    cmd = [
        str(binary),
        "--model",
        str(model),
        "--tokenizer",
        str(tokenizer),
        "--text",
        text,
        "--template-name",
        template_name,
        "--max-audio-tokens",
        str(max_audio_tokens),
        "--out",
        str(binary.parent / "schedule-parity.wav"),
        "--dry-run-schedule",
    ]
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode == 0:
        raise RuntimeError("C++ CLI unexpectedly generated audio during schedule parity")
    if "built dots.tts schedule" not in proc.stderr:
        raise RuntimeError(f"C++ CLI failed before schedule construction:\n{proc.stderr}")
    if (
        "generation is not implemented yet" not in proc.stderr
        and "AudioVAE/BigVGAN waveform decode is not implemented yet" not in proc.stderr
        and "dry-run schedule complete" not in proc.stderr
    ):
        raise RuntimeError(f"C++ CLI failed after schedule construction with an unexpected error:\n{proc.stderr}")
    return _parse_cli_schedule(proc.stderr)


def _python_schedule(tokenizer_path: Path, text: str, template_name: str, max_audio_tokens: int) -> tuple[int, bool]:
    sys.path.insert(0, str(PY_PROJECT))
    from tokenizers import Tokenizer
    from dots_tts_ggml_py.schedule import RuntimeTokenizer, build_generation_schedule_by_name

    tokenizer = RuntimeTokenizer(Tokenizer.from_file(str(tokenizer_path)))
    schedule = build_generation_schedule_by_name(
        text=text,
        tokenizer=tokenizer,
        template_name=template_name,
        max_audio_tokens=max_audio_tokens,
    )
    return len(schedule.schedule_ids), bool(schedule.interleave)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=PROJECTS_ROOT / "dots-tts-ggml-cpp/build/dots-tts-cli")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    args = parser.parse_args()

    cases = [
        ("Hello.", "tts", 8),
        ("Hello.", "instruction_tts", 8),
        ("A quiet bell.", "text_to_audio", 8),
        ("Hi", "tts_interleave", 4),
    ]
    for text, template_name, max_audio_tokens in cases:
        cpp = _cpp_schedule(args.binary, args.model, args.tokenizer, text, template_name, max_audio_tokens)
        py = _python_schedule(args.tokenizer, text, template_name, max_audio_tokens)
        if cpp != py:
            raise RuntimeError(
                f"schedule parity mismatch template={template_name}: cpp={cpp} python={py}"
            )
        print(f"ok template={template_name} len={cpp[0]} interleave={cpp[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

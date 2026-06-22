#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import struct
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from dots_tts_ggml_py.runtime.speaker_features import (
    DEFAULT_SPEAKER_FBANK_CONTRACT,
    extract_speaker_fbank,
    load_audio_mono_resampled,
)


def _write_test_wav(path: Path, *, sample_rate: int = 22050) -> None:
    seconds = 1.25
    samples = int(round(seconds * sample_rate))
    frames = bytearray()
    for i in range(samples):
        t = i / float(sample_rate)
        env = 0.5 + 0.5 * math.sin(2.0 * math.pi * 1.7 * t)
        left = 0.28 * env * math.sin(2.0 * math.pi * 220.0 * t) + 0.04 * math.sin(2.0 * math.pi * 440.0 * t)
        right = 0.18 * math.sin(2.0 * math.pi * 330.0 * t + 0.2) - 0.03 * math.sin(2.0 * math.pi * 90.0 * t)
        left_i16 = max(-32768, min(32767, int(round(left * 32767.0))))
        right_i16 = max(-32768, min(32767, int(round(right * 32767.0))))
        frames.extend(struct.pack("<hh", left_i16, right_i16))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(bytes(frames))


def _compare(name: str, actual: np.ndarray, expected: np.ndarray, *, atol: float, rtol: float) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(f"{name} shape mismatch: actual={actual.shape} expected={expected.shape}")
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    max_abs = float(diff.max()) if diff.size else 0.0
    denom = np.maximum(np.abs(expected.astype(np.float64)), 1e-12)
    max_rel = float((diff / denom).max()) if diff.size else 0.0
    mean_abs = float(diff.mean()) if diff.size else 0.0
    print(
        f"dots.tts.cpp.parity.{name} shape={actual.shape} "
        f"max_abs={max_abs:.9g} mean_abs={mean_abs:.9g} max_rel={max_rel:.9g}"
    )
    if not np.allclose(actual, expected, atol=atol, rtol=rtol):
        raise AssertionError(f"{name} mismatch: max_abs={max_abs} max_rel={max_rel}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=1e-3)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        wav_path = args.wav or (tmp_path / "speaker_fbank_test.wav")
        if args.wav is None:
            _write_test_wav(wav_path)
        out_prefix = tmp_path / "cpp_speaker"
        subprocess.run(
            [str(args.binary), "--wav", str(wav_path), "--out-prefix", str(out_prefix)],
            check=True,
        )
        mono_actual = np.fromfile(out_prefix.with_suffix(".mono.f32"), dtype=np.float32)
        fbank_actual = np.fromfile(out_prefix.with_suffix(".fbank.f32"), dtype=np.float32)
        mono_expected, _, _ = load_audio_mono_resampled(
            wav_path,
            target_sample_rate=16000,
            trim_top_db_value=30.0,
        )
        fbank_expected = extract_speaker_fbank(
            mono_expected,
            sample_rate=16000,
            contract=DEFAULT_SPEAKER_FBANK_CONTRACT,
        )
        fbank_actual = fbank_actual.reshape(fbank_expected.shape)
        _compare("speaker_mono_resampled", mono_actual, mono_expected, atol=args.atol, rtol=args.rtol)
        _compare("speaker_fbank", fbank_actual, fbank_expected, atol=args.atol, rtol=args.rtol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

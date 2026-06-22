#!/usr/bin/env python3
# /// script
# dependencies = ["numpy", "pydantic", "safetensors"]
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

from dots_tts_ggml_py.graphs import AudioVAEEncoderMiPreProjStepGraph
from dots_tts_ggml_py.paths import DEFAULT_GGUF_PATH
from dots_tts_ggml_py.runtime.core import DotsTtsRuntime
from dots_tts_ggml_py.runtime.dit import _ggml_flat_to_source_2d


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check dots.tts.cpp prompt AudioVAE encoder MI/pre-proj parity",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", default=str(DEFAULT_GGUF_PATH))
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=10721)
    parser.add_argument("--atol", type=float, default=8e-5)
    parser.add_argument("--rtol", type=float, default=8e-5)
    return parser


def _expected(runtime: DotsTtsRuntime, encoded: np.ndarray) -> np.ndarray:
    spec = runtime.spec.vocoder
    latent_dim = int(spec.latent_dim)
    hidden_dim = latent_dim * 4
    layer_count = int(spec.mi_num_layers)
    hidden = np.zeros((layer_count, hidden_dim), dtype=np.float32)
    cell = np.zeros((layer_count, hidden_dim), dtype=np.float32)
    distributions: list[np.ndarray] = []
    for frame in encoded:
        with AudioVAEEncoderMiPreProjStepGraph.build(runtime.spec, runtime.weights.vocoder) as graph:
            with ggbond.GAllocr(runtime.session.backend) as allocr:
                allocr.reserve(graph.graph.raw)
                allocr.alloc(graph.graph.raw)
                runtime.session.backend.tensor_set(graph.encoded, frame.reshape(1, latent_dim))
                runtime.session.backend.tensor_set(graph.hidden_state, hidden)
                runtime.session.backend.tensor_set(graph.cell_state, cell)
                runtime.session.backend.compute(graph.graph.raw)
                dist_flat = runtime.session.backend.tensor_get(graph.distribution)
                hidden_flat = runtime.session.backend.tensor_get(graph.next_hidden_state)
                cell_flat = runtime.session.backend.tensor_get(graph.next_cell_state)
        distributions.append(_ggml_flat_to_source_2d(dist_flat, ne0=latent_dim * 2, ne1=1).copy())
        hidden = _ggml_flat_to_source_2d(hidden_flat, ne0=hidden_dim, ne1=layer_count).copy()
        cell = _ggml_flat_to_source_2d(cell_flat, ne0=hidden_dim, ne1=layer_count).copy()
    return np.concatenate(distributions, axis=0).astype(np.float32, copy=False)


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
    with ggbond.Session(str(args.backend), n_threads=int(args.threads), device=int(args.device)) as session:
        runtime = DotsTtsRuntime.from_gguf(session, str(Path(args.model)))
        latent_dim = int(runtime.spec.vocoder.latent_dim)
        rng = np.random.default_rng(int(args.seed))
        encoded = np.ascontiguousarray(
            0.1 * rng.standard_normal((int(args.frames), latent_dim), dtype=np.float32),
            dtype=np.float32,
        )
        expected = _expected(runtime, encoded)

    with tempfile.TemporaryDirectory(prefix="dots_tts_prompt_encoder_mi_pre_proj_") as tmp:
        tmp_path = Path(tmp)
        input_path = tmp_path / "input.f32"
        output_path = tmp_path / "out.f32"
        meta_path = tmp_path / "meta.i64"
        encoded.tofile(input_path)
        subprocess.run(
            [
                str(args.binary),
                "--model",
                str(args.model),
                "--input",
                str(input_path),
                "--frames",
                str(args.frames),
                "--out",
                str(output_path),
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
        if meta.shape != (1,) or int(meta[0]) != int(expected.shape[0]):
            raise AssertionError(f"prompt encoder MI/pre-proj meta mismatch actual={meta} expected_frames={expected.shape[0]}")
        actual = np.fromfile(output_path, dtype=np.float32).reshape(expected.shape)

    _compare("prompt_encoder_mi_pre_proj", actual, expected, float(args.atol), float(args.rtol))
    diff = np.abs(actual - expected)
    print(
        "dots.tts.cpp.parity.prompt_encoder_mi_pre_proj ok "
        f"backend={args.backend} shape={actual.shape} max_abs={float(diff.max()):.9g}"
    )


if __name__ == "__main__":
    main()

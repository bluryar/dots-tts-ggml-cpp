#!/usr/bin/env -S uv run --no-project --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
PY_PROJECT = REPO_ROOT / "projects" / "dots-tts-ggml-py"
for candidate in (REPO_ROOT, PY_PROJECT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

try:
    import ggbond
    from dots_tts_ggml_py.runtime.core import DotsTtsRuntime
    from dots_tts_ggml_py.runtime.prompt import project_xvector_ggml
except ImportError:
    ggbond = None
    DotsTtsRuntime = None
    project_xvector_ggml = None


DEFAULT_MODEL = Path("/root/code/ggbond/models/dots-tts-base-f32.gguf")
DEFAULT_FM_FIXTURE = Path("/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/fm_sequence_f32/fixture.npz")
DEFAULT_LATENT_FIXTURE = Path("/root/code/ggbond/models/rednote-hilab/dots.tts-base/fixtures/scheduler_latent_f32/fixture.npz")


def _compare(name: str, actual: np.ndarray, expected: np.ndarray, *, atol: float, rtol: float) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape mismatch actual={actual.shape} expected={expected.shape}")
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    denom = np.maximum(np.abs(expected.astype(np.float64)), 1.0e-12)
    max_abs = float(diff.max()) if diff.size else 0.0
    mean_abs = float(diff.mean()) if diff.size else 0.0
    max_rel = float((diff / denom).max()) if diff.size else 0.0
    print(f"dots.tts.cpp.parity.{name} shape={actual.shape} max_abs={max_abs:.9g} mean_abs={mean_abs:.9g} max_rel={max_rel:.9g}")
    if not np.allclose(actual, expected, atol=atol, rtol=rtol):
        raise AssertionError(f"{name}: mismatch max_abs={max_abs} max_rel={max_rel}")


def _run_projection(binary: Path, model: Path, kind: str, values: np.ndarray, seq_len: int, tmp_path: Path) -> np.ndarray:
    in_path = tmp_path / f"{kind}.input.f32"
    out_path = tmp_path / f"{kind}.out.f32"
    np.ascontiguousarray(values, dtype=np.float32).tofile(in_path)
    subprocess.run(
        [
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
        ],
        check=True,
    )
    return np.fromfile(out_path, dtype=np.float32)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--fm-fixture", type=Path, default=DEFAULT_FM_FIXTURE)
    parser.add_argument("--latent-fixture", type=Path, default=DEFAULT_LATENT_FIXTURE)
    parser.add_argument("--atol", type=float, default=1.0e-5)
    parser.add_argument("--rtol", type=float, default=1.0e-5)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="dots_tts_core_projection_") as tmp:
        tmp_path = Path(tmp)
        with np.load(args.fm_fixture) as fm:
            hidden_input = np.ascontiguousarray(fm["input_hidden_chunks"][0:1], dtype=np.float32)
            expected_hidden = np.ascontiguousarray(fm["torch_hidden_projected_000"], dtype=np.float32)
            actual_hidden = _run_projection(args.binary, args.model, "hidden", hidden_input, 1, tmp_path).reshape(expected_hidden.shape)
            _compare("core_projection_hidden", actual_hidden, expected_hidden, atol=args.atol, rtol=args.rtol)

            zero_hidden = np.zeros_like(hidden_input, dtype=np.float32)
            expected_null = np.ascontiguousarray(fm["torch_hidden_null_projected_000"], dtype=np.float32)
            actual_null = _run_projection(args.binary, args.model, "hidden", zero_hidden, 1, tmp_path).reshape(expected_null.shape)
            _compare("core_projection_hidden_null", actual_null, expected_null, atol=args.atol, rtol=args.rtol)

            latent_input = np.ascontiguousarray(fm["input_latent_chunks"][0], dtype=np.float32)
            expected_latent = np.ascontiguousarray(fm["torch_latent_projected_000"], dtype=np.float32)
            actual_latent = _run_projection(args.binary, args.model, "latent", latent_input, latent_input.shape[0], tmp_path).reshape(expected_latent.shape)
            _compare("core_projection_latent", actual_latent, expected_latent, atol=args.atol, rtol=args.rtol)

        with np.load(args.latent_fixture) as latent:
            coord_input = np.ascontiguousarray(latent["input_noise_z0"], dtype=np.float32)
            expected_coord = np.ascontiguousarray(latent["torch_z_projected_000"], dtype=np.float32)
            actual_coord = _run_projection(args.binary, args.model, "coord", coord_input, coord_input.shape[0], tmp_path).reshape(expected_coord.shape)
            _compare("core_projection_coord", actual_coord, expected_coord, atol=args.atol, rtol=args.rtol)

        if ggbond is not None and DotsTtsRuntime is not None and project_xvector_ggml is not None:
            rng = np.random.default_rng(12345)
            xvec_input = np.ascontiguousarray(rng.standard_normal((1, 512), dtype=np.float32) * np.float32(0.125))
            with ggbond.Session("cpu") as session:
                runtime = DotsTtsRuntime.from_gguf(session, str(args.model))
                expected_xvec = np.ascontiguousarray(project_xvector_ggml(runtime, xvec_input), dtype=np.float32)
            actual_xvec = _run_projection(args.binary, args.model, "xvec", xvec_input, 1, tmp_path).reshape(expected_xvec.shape)
            _compare("core_projection_xvec", actual_xvec, expected_xvec, atol=args.atol, rtol=args.rtol)
        else:
            print("dots.tts.cpp.parity.core_projection_xvec skipped: ggbond Python runtime unavailable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

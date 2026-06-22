#!/usr/bin/env -S uv run --project /root/code/ggbond/projects/dots-tts-ggml-py --with safetensors --with torch --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "safetensors", "torch"]
# ///
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
import torch.nn.functional as F


DEFAULT_MODEL = Path("/root/code/ggbond/models/dots-tts-base-f32.gguf")
DEFAULT_VOCODER = Path("/root/code/ggbond/models/rednote-hilab/dots.tts-base/vocoder.safetensors")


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


def _torch_conv1d_source_order(state: dict[str, torch.Tensor], prefix: str, values: np.ndarray, *, padding: int) -> np.ndarray:
    weight = state[f"{prefix}.weight"].to(dtype=torch.float32)
    bias = state[f"{prefix}.bias"].to(dtype=torch.float32)
    x = torch.from_numpy(np.asarray(values, dtype=np.float32)).T.unsqueeze(0).contiguous()
    with torch.no_grad():
        projected = F.conv1d(x, weight, bias=bias, stride=1, padding=int(padding), dilation=1)
    return projected.squeeze(0).T.contiguous().numpy().astype(np.float32, copy=False)


def _torch_conv1d_source_order_padded(
    state: dict[str, torch.Tensor],
    prefix: str,
    values: np.ndarray,
    *,
    padding: int,
    left_padding: int = 0,
    dilation: int = 1,
) -> np.ndarray:
    weight = state[f"{prefix}.weight"].to(dtype=torch.float32)
    bias_tensor = state.get(f"{prefix}.bias")
    bias = None if bias_tensor is None else bias_tensor.to(dtype=torch.float32)
    x = torch.from_numpy(np.asarray(values, dtype=np.float32)).T.unsqueeze(0).contiguous()
    with torch.no_grad():
        if left_padding:
            x = F.pad(x.unsqueeze(2), (int(left_padding), 0, 0, 0)).squeeze(2)
        projected = F.conv1d(x, weight, bias=bias, stride=1, padding=int(padding), dilation=int(dilation))
    return projected.squeeze(0).T.contiguous().numpy().astype(np.float32, copy=False)


def _torch_conv_transpose1d_source_order(
    state: dict[str, torch.Tensor],
    prefix: str,
    values: np.ndarray,
    *,
    stride: int,
    trim_right: int,
) -> np.ndarray:
    weight = state[f"{prefix}.weight"].to(dtype=torch.float32)
    bias = state[f"{prefix}.bias"].to(dtype=torch.float32)
    x = torch.from_numpy(np.asarray(values, dtype=np.float32)).T.unsqueeze(0).contiguous()
    with torch.no_grad():
        projected = F.conv_transpose1d(x, weight, bias=bias, stride=int(stride), padding=0, dilation=1)
        if int(trim_right) > 0:
            projected = projected[:, :, : -int(trim_right)]
    return projected.squeeze(0).T.contiguous().numpy().astype(np.float32, copy=False)


def _torch_snake_beta_source_order(state: dict[str, torch.Tensor], prefix: str, values: np.ndarray) -> np.ndarray:
    alpha = torch.exp(state[f"{prefix}.act.alpha"].to(dtype=torch.float32).view(1, -1, 1))
    beta = torch.exp(state[f"{prefix}.act.beta"].to(dtype=torch.float32).view(1, -1, 1))
    x = torch.from_numpy(np.asarray(values, dtype=np.float32)).T.unsqueeze(0).contiguous()
    with torch.no_grad():
        out = x + torch.pow(torch.sin(x * alpha), 2) / (beta + 1e-9)
    return out.squeeze(0).T.contiguous().numpy().astype(np.float32, copy=False)


def _torch_activation_upsample_source_order(
    state: dict[str, torch.Tensor],
    prefix: str,
    values: np.ndarray,
    *,
    stride: int = 2,
) -> np.ndarray:
    weight = state[f"{prefix}.upsample.filter"].to(dtype=torch.float32)
    channels = int(values.shape[1])
    if int(weight.shape[0]) == 1:
        weight = weight.expand(channels, -1, -1).contiguous()
    kernel_size = int(weight.shape[-1])
    x = torch.from_numpy(np.asarray(values, dtype=np.float32)).T.unsqueeze(0).contiguous()
    with torch.no_grad():
        out = int(stride) * F.conv_transpose1d(x, weight, stride=int(stride), groups=int(weight.shape[0]))
        out = out[..., : -(kernel_size - int(stride))]
    return out.squeeze(0).T.contiguous().numpy().astype(np.float32, copy=False)


def _torch_activation_downsample_source_order(
    state: dict[str, torch.Tensor],
    prefix: str,
    values: np.ndarray,
    *,
    stride: int = 2,
) -> np.ndarray:
    weight = state[f"{prefix}.downsample.lowpass.filter"].to(dtype=torch.float32)
    channels = int(values.shape[1])
    if int(weight.shape[0]) == 1:
        weight = weight.expand(channels, -1, -1).contiguous()
    kernel_size = int(weight.shape[-1])
    x = torch.from_numpy(np.asarray(values, dtype=np.float32)).T.unsqueeze(0).contiguous()
    with torch.no_grad():
        x = F.pad(x, (kernel_size - 1, 0), mode="replicate")
        out = F.conv1d(x, weight, stride=int(stride), groups=int(weight.shape[0]))
    return out.squeeze(0).T.contiguous().numpy().astype(np.float32, copy=False)


def _torch_activation_1d_source_order(state: dict[str, torch.Tensor], prefix: str, values: np.ndarray) -> np.ndarray:
    cur = _torch_activation_upsample_source_order(state, prefix, values)
    cur = _torch_snake_beta_source_order(state, prefix, cur)
    return _torch_activation_downsample_source_order(state, prefix, cur)


def _torch_amp_block1_source_order(
    state: dict[str, torch.Tensor],
    block_index: int,
    kernel_index: int,
    values: np.ndarray,
) -> np.ndarray:
    dilations_by_kernel = [(1, 3, 5), (1, 3, 5), (1, 3, 5)]
    dilations = dilations_by_kernel[int(kernel_index)]
    cur = np.asarray(values, dtype=np.float32)
    prefix = f"decoder.resblocks.{int(block_index)}"
    for layer_index in range(3):
        residual = cur
        cur = _torch_activation_1d_source_order(state, f"{prefix}.activations.{layer_index * 2}", cur)
        cur = _torch_conv1d_source_order_padded(
            state,
            f"{prefix}.convs1.{layer_index}",
            cur,
            padding=0,
            left_padding=(int(state[f"{prefix}.convs1.{layer_index}.weight"].shape[-1]) - 1) * int(dilations[layer_index]),
            dilation=int(dilations[layer_index]),
        )
        cur = _torch_activation_1d_source_order(state, f"{prefix}.activations.{layer_index * 2 + 1}", cur)
        cur = _torch_conv1d_source_order_padded(
            state,
            f"{prefix}.convs2.{layer_index}",
            cur,
            padding=0,
            left_padding=int(state[f"{prefix}.convs2.{layer_index}.weight"].shape[-1]) - 1,
            dilation=1,
        )
        cur = (cur + residual).astype(np.float32, copy=False)
    return cur.astype(np.float32, copy=False)


def _torch_resblock_stage_source_order(
    state: dict[str, torch.Tensor],
    stage_index: int,
    values: np.ndarray,
    *,
    kernel_count: int = 3,
) -> np.ndarray:
    outputs = [
        _torch_amp_block1_source_order(state, int(stage_index) * kernel_count + kernel_index, kernel_index, values)
        for kernel_index in range(kernel_count)
    ]
    return (sum(outputs) / np.float32(kernel_count)).astype(np.float32, copy=False)


def _torch_linear(state: dict[str, torch.Tensor], prefix: str, values: np.ndarray) -> np.ndarray:
    weight = state[f"{prefix}.weight"].to(dtype=torch.float32)
    bias = state[f"{prefix}.bias"].to(dtype=torch.float32)
    x = torch.from_numpy(np.asarray(values, dtype=np.float32)).unsqueeze(0).contiguous()
    with torch.no_grad():
        projected = F.linear(x, weight, bias)
    return projected.squeeze(0).contiguous().numpy().astype(np.float32, copy=False)


def _torch_lstm_cell(
    state: dict[str, torch.Tensor],
    layer_index: int,
    x: np.ndarray,
    hidden: np.ndarray,
    cell: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    prefix = "dec_mi_layer.1.lstm"
    weight_ih = state[f"{prefix}.weight_ih_l{layer_index}"].to(dtype=torch.float32)
    weight_hh = state[f"{prefix}.weight_hh_l{layer_index}"].to(dtype=torch.float32)
    bias_ih = state[f"{prefix}.bias_ih_l{layer_index}"].to(dtype=torch.float32)
    bias_hh = state[f"{prefix}.bias_hh_l{layer_index}"].to(dtype=torch.float32)
    x_t = torch.from_numpy(np.asarray(x, dtype=np.float32)).unsqueeze(0).contiguous()
    hidden_t = torch.from_numpy(np.asarray(hidden, dtype=np.float32)).unsqueeze(0).contiguous()
    cell_t = torch.from_numpy(np.asarray(cell, dtype=np.float32)).unsqueeze(0).contiguous()
    with torch.no_grad():
        gates = F.linear(x_t, weight_ih, bias_ih) + F.linear(hidden_t, weight_hh, bias_hh)
        input_gate, forget_gate, cell_gate, output_gate = gates.chunk(4, dim=-1)
        next_cell = torch.sigmoid(forget_gate) * cell_t + torch.sigmoid(input_gate) * torch.tanh(cell_gate)
        next_hidden = torch.sigmoid(output_gate) * torch.tanh(next_cell)
    return (
        next_hidden.squeeze(0).contiguous().numpy().astype(np.float32, copy=False),
        next_cell.squeeze(0).contiguous().numpy().astype(np.float32, copy=False),
    )


def _torch_decoder_inputs(state: dict[str, torch.Tensor], latents: np.ndarray, layer_count: int) -> np.ndarray:
    frames, latent_dim = latents.shape
    hidden_dim = latent_dim * 4
    hidden_state = np.zeros((layer_count, hidden_dim), dtype=np.float32)
    cell_state = np.zeros((layer_count, hidden_dim), dtype=np.float32)
    out = np.empty((frames, latent_dim), dtype=np.float32)
    for frame_index in range(frames):
        cur = _torch_conv1d_source_order(state, "post_proj", latents[frame_index : frame_index + 1], padding=0)[0]
        cur = _torch_linear(state, "dec_mi_layer.0", cur.reshape(1, -1))[0]
        residual = cur.copy()
        next_hidden = []
        next_cell = []
        for layer_index in range(layer_count):
            cur, cell = _torch_lstm_cell(state, layer_index, cur, hidden_state[layer_index], cell_state[layer_index])
            next_hidden.append(cur)
            next_cell.append(cell)
        hidden_state = np.stack(next_hidden, axis=0).astype(np.float32, copy=False)
        cell_state = np.stack(next_cell, axis=0).astype(np.float32, copy=False)
        cur = cur + residual
        out[frame_index] = _torch_linear(state, "dec_mi_layer.2", cur.reshape(1, -1))[0]
    return out


def _run_cpp(binary: Path, model: Path, latents: np.ndarray, frames: int, tmp_path: Path) -> tuple[np.ndarray, np.ndarray]:
    in_path = tmp_path / "latents.f32"
    out_prefix = tmp_path / "vocoder_front"
    np.ascontiguousarray(latents, dtype=np.float32).tofile(in_path)
    subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--latents",
            str(in_path),
            "--frames",
            str(frames),
            "--out-prefix",
            str(out_prefix),
        ],
        check=True,
    )
    return (
        np.fromfile(str(out_prefix) + ".decoder_inputs.f32", dtype=np.float32),
        np.fromfile(str(out_prefix) + ".conv_pre.f32", dtype=np.float32),
    )


def _det_values(count: int, *, mod: int, center: int, offset: int = 0) -> np.ndarray:
    values = np.empty((count,), dtype=np.float32)
    for i in range(count):
        values[i] = np.float32((int((i + offset) % mod) - center) * 0.01)
    return values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--vocoder", type=Path, default=DEFAULT_VOCODER)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--lstm-layers", type=int, default=4)
    parser.add_argument("--conv-pre-channels", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=60623)
    parser.add_argument("--atol", type=float, default=5.0e-5)
    parser.add_argument("--rtol", type=float, default=5.0e-5)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    latents = rng.standard_normal((args.frames, args.latent_dim), dtype=np.float32)
    state = load_file(str(args.vocoder), device="cpu")
    expected_decoder = _torch_decoder_inputs(state, latents, args.lstm_layers)
    expected_conv_pre = _torch_conv1d_source_order(state, "decoder.conv_pre", expected_decoder, padding=2)

    with tempfile.TemporaryDirectory(prefix="dots_tts_vocoder_front_") as tmp:
        tmp_path = Path(tmp)
        actual_decoder_flat, actual_conv_pre_flat = _run_cpp(args.binary, args.model, latents, args.frames, tmp_path)
        out_prefix = tmp_path / "vocoder_front"
        actual_upsamples = [
            np.fromfile(str(out_prefix) + f".upsample{stage}.f32", dtype=np.float32)
            for stage in range(6)
            if (Path(str(out_prefix) + f".upsample{stage}.f32")).is_file()
        ]
        actual_activation_upsample_flat = np.fromfile(str(out_prefix) + ".activation_upsample.f32", dtype=np.float32)
        actual_activation_snake_flat = np.fromfile(str(out_prefix) + ".activation_snake.f32", dtype=np.float32)
        actual_activation_downsample_flat = np.fromfile(str(out_prefix) + ".activation_downsample.f32", dtype=np.float32)
        actual_amp_first = [
            np.fromfile(str(out_prefix) + f".amp_stage{stage}_kernel0.f32", dtype=np.float32)
            for stage in range(6)
            if (Path(str(out_prefix) + f".amp_stage{stage}_kernel0.f32")).is_file()
        ]
        actual_resblock_stages = [
            np.fromfile(str(out_prefix) + f".resblock_stage{stage}.f32", dtype=np.float32)
            for stage in range(6)
            if (Path(str(out_prefix) + f".resblock_stage{stage}.f32")).is_file()
        ]
        actual_amp_stage5_kernel2_flat = np.fromfile(str(out_prefix) + ".amp_stage5_kernel2.f32", dtype=np.float32)
        actual_conv_post_flat = np.fromfile(str(out_prefix) + ".conv_post.f32", dtype=np.float32)
        actual_final_flat = np.fromfile(str(out_prefix) + ".final_activation.f32", dtype=np.float32)
    actual_decoder = actual_decoder_flat.reshape(expected_decoder.shape)
    actual_conv_pre = actual_conv_pre_flat.reshape((args.frames, args.conv_pre_channels))
    _compare("vocoder_decoder_inputs", actual_decoder, expected_decoder, atol=args.atol, rtol=args.rtol)
    _compare("vocoder_conv_pre", actual_conv_pre, expected_conv_pre, atol=args.atol, rtol=args.rtol)

    upsample_frames = args.frames
    in_channels = args.conv_pre_channels
    upsample_input = _det_values(upsample_frames * in_channels, mod=97, center=48).reshape(upsample_frames, in_channels)
    rates = [10, 6, 4, 2, 2, 2]
    for stage, actual_flat in enumerate(actual_upsamples):
        expected = _torch_conv_transpose1d_source_order(
            state,
            f"decoder.ups.{stage}.0",
            upsample_input,
            stride=rates[stage],
            trim_right=rates[stage],
        )
        actual = actual_flat.reshape(expected.shape)
        _compare(f"vocoder_upsample{stage}", actual, expected, atol=args.atol, rtol=args.rtol)
        if stage < len(actual_amp_first):
            expected_amp_first = _torch_amp_block1_source_order(state, stage * 3, 0, expected)
            actual_amp = actual_amp_first[stage].reshape(expected_amp_first.shape)
            _compare(f"vocoder_amp_stage{stage}_kernel0", actual_amp, expected_amp_first, atol=args.atol, rtol=args.rtol)
        if stage < len(actual_resblock_stages):
            expected_resblock_stage = _torch_resblock_stage_source_order(state, stage, expected)
            actual_resblock = actual_resblock_stages[stage].reshape(expected_resblock_stage.shape)
            _compare(f"vocoder_resblock_stage{stage}", actual_resblock, expected_resblock_stage, atol=args.atol, rtol=args.rtol)
        if stage == 5 and actual_amp_stage5_kernel2_flat.size:
            expected_amp_last = _torch_amp_block1_source_order(state, 17, 2, expected)
            actual_amp_last = actual_amp_stage5_kernel2_flat.reshape(expected_amp_last.shape)
            _compare("vocoder_amp_stage5_kernel2", actual_amp_last, expected_amp_last, atol=args.atol, rtol=args.rtol)
        upsample_frames = expected.shape[0]
        in_channels = expected.shape[1]
        upsample_input = _det_values(
            upsample_frames * in_channels,
            mod=89,
            center=44,
            offset=stage * 17,
        ).reshape(upsample_frames, in_channels)

    conv_post_input = _det_values(upsample_frames * in_channels, mod=83, center=41, offset=11).reshape(upsample_frames, in_channels)
    activation_input = _det_values(upsample_frames * in_channels, mod=79, center=39, offset=7).reshape(upsample_frames, in_channels)
    expected_activation_upsample = _torch_activation_upsample_source_order(state, "decoder.activation_post", activation_input)
    actual_activation_upsample = actual_activation_upsample_flat.reshape(expected_activation_upsample.shape)
    _compare("vocoder_activation_post_upsample", actual_activation_upsample, expected_activation_upsample, atol=args.atol, rtol=args.rtol)
    expected_activation_snake = _torch_snake_beta_source_order(state, "decoder.activation_post", expected_activation_upsample)
    actual_activation_snake = actual_activation_snake_flat.reshape(expected_activation_snake.shape)
    _compare("vocoder_activation_post_snake", actual_activation_snake, expected_activation_snake, atol=args.atol, rtol=args.rtol)
    expected_activation_downsample = _torch_activation_downsample_source_order(state, "decoder.activation_post", expected_activation_snake)
    actual_activation_downsample = actual_activation_downsample_flat.reshape(expected_activation_downsample.shape)
    _compare("vocoder_activation_post_downsample", actual_activation_downsample, expected_activation_downsample, atol=args.atol, rtol=args.rtol)

    expected_conv_post = _torch_conv1d_source_order_padded(
        state,
        "decoder.conv_post",
        conv_post_input,
        padding=0,
        left_padding=int(state["decoder.conv_post.weight"].shape[-1]) - 1,
    )
    actual_conv_post = actual_conv_post_flat.reshape(expected_conv_post.shape)
    _compare("vocoder_conv_post", actual_conv_post, expected_conv_post, atol=args.atol, rtol=args.rtol)
    expected_final = np.clip(expected_conv_post, -1.0, 1.0).astype(np.float32, copy=False)
    actual_final = actual_final_flat.reshape(expected_final.shape)
    _compare("vocoder_final_activation", actual_final, expected_final, atol=args.atol, rtol=args.rtol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

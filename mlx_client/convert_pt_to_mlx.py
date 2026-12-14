#!/usr/bin/env python3
"""Convert PyTorch Split-JEPA Minecraft fp16 checkpoints to compact MLX weights.

Handles all PyTorch -> MLX layout & naming conversions cleanly:
  - `nn.MultiheadAttention`: splits `in_proj_weight` `[3D, D]` and `in_proj_bias` `[3D]`
    into `q_proj`, `k_proj`, `v_proj` weights and biases.
  - `nn.Conv2d`: transposes `[O, I, kH, kW]` (OIHW) -> `[O, kH, kW, I]` (OHWI).
  - `nn.Sequential` MLPs & AdaLN heads: maps indexed keys (`mlp.0/2`, `t_mlp.0/2`,
    `z_mlp.0/2`, `adaLN.1`, `final_adaLN.1`, `gate.0`, `upd.0/2`) to explicit MLX names.
  - Drops train-only modules (`bn_proj`, `enc_txt`, `sigreg`, `sadl`) from core export
    for minimal footprint on Apple Silicon.

Usage:
    python mlx_client/convert_pt_to_mlx.py \
        --core artifacts/minecraft/minecraft_50m_core_fp16.pt \
        --shader artifacts/minecraft/minecraft_250m_shader_fp16.pt \
        --out-dir artifacts/minecraft/mlx \
        --format safetensors
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import mlx.core as mx
import numpy as np
import torch


def _to_numpy(tensor: torch.Tensor, dtype: Optional[np.dtype] = None) -> np.ndarray:
    arr = tensor.detach().cpu().numpy()
    if dtype is not None and np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(dtype, copy=False)
    return arr


def _split_in_proj(
    out: Dict[str, np.ndarray], prefix: str, arr: np.ndarray, suffix: str
) -> None:
    """Split PyTorch MultiheadAttention `in_proj_{weight,bias}` into q/k/v projections."""
    q, k, v = np.split(arr, 3, axis=0)
    out[f"{prefix}q_proj.{suffix}"] = q
    out[f"{prefix}k_proj.{suffix}"] = k
    out[f"{prefix}v_proj.{suffix}"] = v


def _conv2d_oihw_to_ohwi(arr: np.ndarray) -> np.ndarray:
    """Convert PyTorch Conv2d weight `[O, I, kH, kW]` to MLX NHWC `[O, kH, kW, I]`."""
    assert arr.ndim == 4, f"Expected 4D Conv2d weight, got shape {arr.shape}"
    return np.ascontiguousarray(np.transpose(arr, (0, 2, 3, 1)))


def convert_transformer_block_key(
    out: Dict[str, np.ndarray], key: str, arr: np.ndarray
) -> bool:
    """Convert a PyTorch `TransformerBlock` key if matched; returns True if handled."""
    if key.endswith(".attn.in_proj_weight"):
        _split_in_proj(out, key[: -len("in_proj_weight")], arr, "weight")
        return True
    if key.endswith(".attn.in_proj_bias"):
        _split_in_proj(out, key[: -len("in_proj_bias")], arr, "bias")
        return True
    if ".mlp.0." in key:
        out[key.replace(".mlp.0.", ".mlp.fc1.")] = arr
        return True
    if ".mlp.2." in key:
        out[key.replace(".mlp.2.", ".mlp.fc2.")] = arr
        return True
    return False


def convert_vis_encoder_state_dict(
    state_dict: Mapping[str, torch.Tensor], dtype: Optional[np.dtype] = None
) -> Dict[str, np.ndarray]:
    """Convert a PyTorch `VisLatentEncoder` state_dict to MLX weight dict."""
    out: Dict[str, np.ndarray] = {}
    for k, v in state_dict.items():
        arr = _to_numpy(v, dtype)
        if k == "patch_embed.weight":
            out[k] = _conv2d_oihw_to_ohwi(arr)
        elif convert_transformer_block_key(out, k, arr):
            continue
        else:
            out[k] = arr
    return out


def convert_predictor_state_dict(
    state_dict: Mapping[str, torch.Tensor], dtype: Optional[np.dtype] = None
) -> Dict[str, np.ndarray]:
    """Convert a PyTorch `IsomorphicPredictor` state_dict to MLX weight dict."""
    out: Dict[str, np.ndarray] = {}
    for k, v in state_dict.items():
        arr = _to_numpy(v, dtype)
        if convert_transformer_block_key(out, k, arr):
            continue
        out[k] = arr
    return out


def convert_state_updater_state_dict(
    state_dict: Mapping[str, torch.Tensor], dtype: Optional[np.dtype] = None
) -> Dict[str, np.ndarray]:
    """Convert a PyTorch `SurpriseGatedStateUpdater` state_dict to MLX weight dict."""
    remap = {
        "gate.0.weight": "gate_lin.weight",
        "gate.0.bias": "gate_lin.bias",
        "upd.0.weight": "upd_fc1.weight",
        "upd.0.bias": "upd_fc1.bias",
        "upd.2.weight": "upd_fc2.weight",
        "upd.2.bias": "upd_fc2.bias",
        "ln.weight": "ln.weight",
        "ln.bias": "ln.bias",
    }
    out: Dict[str, np.ndarray] = {}
    for k, v in state_dict.items():
        if k not in remap:
            raise KeyError(f"Unexpected SurpriseGatedStateUpdater key: {k}")
        out[remap[k]] = _to_numpy(v, dtype)
    return out


def convert_ring_buffer_state_dict(
    state_dict: Mapping[str, torch.Tensor], dtype: Optional[np.dtype] = None
) -> Dict[str, np.ndarray]:
    """Convert a PyTorch `EpisodicRingBuffer` state_dict to MLX weight dict."""
    out: Dict[str, np.ndarray] = {}
    for k, v in state_dict.items():
        arr = _to_numpy(v, dtype)
        if k == "attn.in_proj_weight":
            _split_in_proj(out, "attn.", arr, "weight")
        elif k == "attn.in_proj_bias":
            _split_in_proj(out, "attn.", arr, "bias")
        else:
            out[k] = arr
    return out


def convert_core_state_dict(
    state_dict: Mapping[str, torch.Tensor], dtype: Optional[np.dtype] = None
) -> Dict[str, np.ndarray]:
    """Convert a PyTorch `SplitWorldModelCore` state_dict into MLX core inference weights.

    Keeps `enc_vis`, `pred`, `state_updater`, `ring_buffer`, and `null_z_emb`; skips
    train-only modules (`bn_proj`, `enc_txt`, `sigreg`, `sadl`).
    """
    buckets: Dict[str, Dict[str, torch.Tensor]] = {
        "enc_vis": {},
        "pred": {},
        "state_updater": {},
        "ring_buffer": {},
    }
    out: Dict[str, np.ndarray] = {}
    for k, v in state_dict.items():
        if k == "null_z_emb":
            out["null_z_emb"] = _to_numpy(v, dtype)
            continue
        prefix, _, rest = k.partition(".")
        if prefix in buckets:
            buckets[prefix][rest] = v

    converters = {
        "enc_vis": convert_vis_encoder_state_dict,
        "pred": convert_predictor_state_dict,
        "state_updater": convert_state_updater_state_dict,
        "ring_buffer": convert_ring_buffer_state_dict,
    }
    for prefix, conv_fn in converters.items():
        if buckets[prefix]:
            for sub_k, arr in conv_fn(buckets[prefix], dtype=dtype).items():
                out[f"{prefix}.{sub_k}"] = arr
    return out


def convert_shader_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    null_z: Optional[torch.Tensor] = None,
    dtype: Optional[np.dtype] = None,
) -> Dict[str, np.ndarray]:
    """Convert a PyTorch `FlowShaderDiT` state_dict (+ optional `null_z`) to MLX weights."""
    out: Dict[str, np.ndarray] = {}
    for k, v in state_dict.items():
        arr = _to_numpy(v, dtype)
        if k in ("main_patch.weight", "ref_patch.weight"):
            out[k] = _conv2d_oihw_to_ohwi(arr)
        elif k.startswith("t_mlp.0."):
            out[k.replace("t_mlp.0.", "t_mlp.fc1.")] = arr
        elif k.startswith("t_mlp.2."):
            out[k.replace("t_mlp.2.", "t_mlp.fc2.")] = arr
        elif k.startswith("z_mlp.0."):
            out[k.replace("z_mlp.0.", "z_mlp.fc1.")] = arr
        elif k.startswith("z_mlp.2."):
            out[k.replace("z_mlp.2.", "z_mlp.fc2.")] = arr
        elif ".adaLN.1." in k:
            out[k.replace(".adaLN.1.", ".adaLN_linear.")] = arr
        elif k.startswith("final_adaLN.1."):
            out[k.replace("final_adaLN.1.", "final_adaLN_linear.")] = arr
        elif convert_transformer_block_key(out, k, arr):
            continue
        else:
            out[k] = arr

    if null_z is not None:
        out["null_z_emb"] = _to_numpy(null_z, dtype)
    return out


def save_mlx_weights(weights: Mapping[str, np.ndarray], path: Path, fmt: str = "safetensors") -> Path:
    """Save converted weights in `.safetensors` (preferred, zero-copy mmap) or `.npz` format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "safetensors":
        out_path = path.with_suffix(".safetensors")
        mx_dict = {k: mx.array(v) for k, v in weights.items()}
        mx.save_safetensors(str(out_path), mx_dict)
    elif fmt == "npz":
        out_path = path.with_suffix(".npz")
        np.savez(str(out_path), **weights)
    else:
        raise ValueError(f"Unsupported format: {fmt} (expected 'safetensors' or 'npz')")
    return out_path


def convert_core_checkpoint(
    pt_path: Path, out_path: Path, fmt: str = "safetensors", dtype: Optional[np.dtype] = np.float16
) -> Tuple[Path, int]:
    """Load `minecraft_50m_core_fp16.pt` and write MLX core weights."""
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    sd = ckpt["core"] if isinstance(ckpt, dict) and "core" in ckpt else ckpt
    weights = convert_core_state_dict(sd, dtype=dtype)
    saved = save_mlx_weights(weights, out_path, fmt=fmt)
    n_params = sum(int(v.size) for v in weights.values())
    return saved, n_params


def convert_shader_checkpoint(
    pt_path: Path, out_path: Path, fmt: str = "safetensors", dtype: Optional[np.dtype] = np.float16
) -> Tuple[Path, int]:
    """Load `minecraft_250m_shader_fp16.pt` and write MLX shader weights."""
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "shader" in ckpt:
        sd = ckpt["shader"]
        null_z = ckpt.get("null_z", ckpt.get("null_z_emb"))
    else:
        sd = ckpt
        null_z = None
    weights = convert_shader_state_dict(sd, null_z=null_z, dtype=dtype)
    saved = save_mlx_weights(weights, out_path, fmt=fmt)
    n_params = sum(int(v.size) for v in weights.values())
    return saved, n_params


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert PyTorch Split-JEPA Minecraft checkpoints to MLX format."
    )
    parser.add_argument("--core", type=Path, default=None, help="Path to minecraft_50m_core_fp16.pt")
    parser.add_argument("--shader", type=Path, default=None, help="Path to minecraft_250m_shader_fp16.pt")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/minecraft/mlx"),
        help="Output directory for MLX weight files",
    )
    parser.add_argument(
        "--format",
        choices=("safetensors", "npz"),
        default="safetensors",
        help="Output serialization format (default: safetensors)",
    )
    parser.add_argument(
        "--dtype",
        choices=("fp16", "fp32"),
        default="fp16",
        help="Output floating-point precision (default: fp16)",
    )
    args = parser.parse_args()

    if args.core is None and args.shader is None:
        parser.error("Provide at least one of --core or --shader")

    np_dtype = np.float16 if args.dtype == "fp16" else np.float32
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.core is not None:
        out_file, n_p = convert_core_checkpoint(
            args.core, args.out_dir / "minecraft_50m_core_mlx", fmt=args.format, dtype=np_dtype
        )
        size_mb = out_file.stat().st_size / (1024 * 1024)
        print(f"Converted Core   -> {out_file} ({n_p / 1e6:.2f}M params, {size_mb:.1f} MiB)")

    if args.shader is not None:
        out_file, n_p = convert_shader_checkpoint(
            args.shader, args.out_dir / "minecraft_250m_shader_mlx", fmt=args.format, dtype=np_dtype
        )
        size_mb = out_file.stat().st_size / (1024 * 1024)
        print(f"Converted Shader -> {out_file} ({n_p / 1e6:.2f}M params, {size_mb:.1f} MiB)")


if __name__ == "__main__":
    main()

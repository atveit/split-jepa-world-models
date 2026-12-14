"""Apple Silicon MLX port of the 303.9M Split-JEPA Minecraft World Engine.

Provides 1-to-1 mathematical parity with PyTorch `split_jepa` modules:
  - `MLXVisLatentEncoder`          (10L, 8h, d=512 in Minecraft 52.4M Core)
  - `MLXIsomorphicPredictor`       (3L, 8h, d=512, d_act=10, 4-slot Mode 0/1)
  - `MLXSurpriseGatedStateUpdater` (POMDP latent filter)
  - `MLXEpisodicRingBuffer`        (1-layer cross-attention episodic memory)
  - `MLXFlowShaderDiT`             (13L, 16h, d=1024 AdaLN-Zero DiT + 4-step Euler)
  - `MLXSplitMinecraftEngine`      (stateful engine with `mx.compile` acceleration)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def sinusoidal_embedding(t: mx.array, dim: int) -> mx.array:
    """Sinusoidal timestep embedding matching `flow_shader.sinusoidal_embedding`."""
    half = dim // 2
    freqs = mx.exp(
        -math.log(10000.0) * mx.arange(half, dtype=mx.float32) / max(half, 1)
    )
    args = t.astype(mx.float32).reshape(-1, 1) * freqs[None, :]
    emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
    if dim % 2 == 1:
        emb = mx.concatenate([emb, mx.zeros((emb.shape[0], 1), dtype=mx.float32)], axis=-1)
    return emb.astype(t.dtype)


class MLXMultiheadAttention(nn.Module):
    """Multi-head attention matching PyTorch `nn.MultiheadAttention(..., batch_first=True)`.

    Uses separate `q_proj`, `k_proj`, `v_proj`, `out_proj` (split from PyTorch's
    `in_proj_weight`/`in_proj_bias` during conversion) and Metal-fused
    `mx.fast.scaled_dot_product_attention`.
    """

    def __init__(self, d_model: int, n_head: int) -> None:
        super().__init__()
        assert d_model % n_head == 0
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def __call__(
        self,
        query: mx.array,
        key: mx.array,
        value: mx.array,
        key_padding_mask: Optional[mx.array] = None,
    ) -> mx.array:
        B, L_q, _ = query.shape
        L_k = key.shape[1]

        q = self.q_proj(query).reshape(B, L_q, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(key).reshape(B, L_k, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(value).reshape(B, L_k, self.n_head, self.head_dim).transpose(0, 2, 1, 3)

        attn_mask = None
        if key_padding_mask is not None:
            # key_padding_mask: [B, L_k] boolean where True = masked out
            neg_inf = mx.array(-1e9, dtype=q.dtype)
            zero = mx.array(0.0, dtype=q.dtype)
            attn_mask = mx.where(key_padding_mask[:, None, None, :], neg_inf, zero)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=attn_mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L_q, self.d_model)
        return self.out_proj(out)


class MLXFeedForward(nn.Module):
    """2-layer MLP supporting tanh-approx GELU, exact GELU, or SiLU."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, act: str = "gelu_tanh") -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.act = act

    def __call__(self, x: mx.array) -> mx.array:
        h = self.fc1(x)
        if self.act == "gelu_tanh":
            h = nn.gelu_approx(h)
        elif self.act == "gelu":
            h = nn.gelu(h)
        elif self.act == "silu":
            h = nn.silu(h)
        else:
            raise ValueError(f"Unsupported activation: {self.act}")
        return self.fc2(h)


class MLXTransformerBlock(nn.Module):
    """Pre-LN bidirectional Transformer block matching `encoders.TransformerBlock`."""

    def __init__(self, d_model: int, n_head: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model, eps=1e-5)
        self.attn = MLXMultiheadAttention(d_model, n_head)
        self.ln_2 = nn.LayerNorm(d_model, eps=1e-5)
        d_ff = int(d_model * mlp_ratio)
        self.mlp = MLXFeedForward(d_model, d_ff, d_model, act="gelu_tanh")

    def __call__(
        self, x: mx.array, key_padding_mask: Optional[mx.array] = None
    ) -> mx.array:
        h = self.ln_1(x)
        x = x + self.attn(h, h, h, key_padding_mask=key_padding_mask)
        x = x + self.mlp(self.ln_2(x))
        return x


class MLXVisLatentEncoder(nn.Module):
    """ViT encoder mapping NCHW frozen autoencoder latents `[B, C, H, W]` -> `[B, D]`.

    Matches `encoders.VisLatentEncoder`. Internally converts NCHW -> NHWC for
    MLX `nn.Conv2d` (with a direct GEMM fast-path when `patch_size == 1`).
    """

    def __init__(
        self,
        in_channels: int = 32,
        grid_h: int = 8,
        grid_w: int = 8,
        patch_size: int = 1,
        d_model: int = 512,
        n_layer: int = 10,
        n_head: int = 8,
    ) -> None:
        super().__init__()
        assert grid_h % patch_size == 0 and grid_w % patch_size == 0
        self.in_channels = in_channels
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.patch_size = patch_size
        self.n_patches = (grid_h // patch_size) * (grid_w // patch_size)
        self.d_model = d_model

        self.patch_embed = nn.Conv2d(
            in_channels, d_model, kernel_size=patch_size, stride=patch_size
        )
        self.cls_token = mx.random.normal((1, 1, d_model)) * 0.02
        self.pos_embed = mx.random.normal((1, 1 + self.n_patches, d_model)) * 0.02
        self.blocks = [MLXTransformerBlock(d_model, n_head) for _ in range(n_layer)]
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)

    def _embed_patches(self, x: mx.array) -> mx.array:
        # x: [B, C, H, W] -> NHWC [B, H, W, C]
        B = x.shape[0]
        x_nhwc = mx.transpose(x, (0, 2, 3, 1))
        if self.patch_size == 1:
            # 1x1 Conv2d is mathematically identical to a per-pixel linear projection
            w = self.patch_embed.weight.reshape(self.d_model, self.in_channels)
            tokens = mx.matmul(x_nhwc.reshape(B, -1, self.in_channels), w.T) + self.patch_embed.bias
        else:
            tokens = self.patch_embed(x_nhwc).reshape(B, -1, self.d_model)
        return tokens

    def __call__(self, x: mx.array) -> mx.array:
        B = x.shape[0]
        tokens = self._embed_patches(x)  # [B, N, D]
        cls = mx.broadcast_to(self.cls_token.astype(tokens.dtype), (B, 1, self.d_model))
        h = mx.concatenate([cls, tokens], axis=1) + self.pos_embed[:, : 1 + tokens.shape[1], :].astype(tokens.dtype)
        for blk in self.blocks:
            h = blk(h)
        return self.ln_f(h[:, 0])


class MLXIsomorphicPredictor(nn.Module):
    """Leak-Free 4-Slot Shared Isomorphic Predictor matching `intact_core.IsomorphicPredictor`."""

    def __init__(
        self,
        d_model: int = 512,
        d_action: int = 10,
        action_horizon: int = 1,
        n_layer: int = 3,
        n_head: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_action = d_action
        self.action_horizon = action_horizon
        self.act_flat = d_action * action_horizon

        self.w_a_curr = nn.Linear(self.act_flat, d_model)
        self.w_a_prev = nn.Linear(d_action, d_model)
        self.mask_dz = mx.random.normal((1, d_model)) * 0.02
        self.slot_pe = mx.random.normal((1, 4, d_model)) * 0.02
        self.mode_emb = mx.random.normal((2, 1, 1, d_model)) * 0.02

        self.blocks = [MLXTransformerBlock(d_model, n_head) for _ in range(n_layer)]
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)

        self.w_dyn = nn.Linear(d_model, d_model)
        self.w_act_mu = nn.Linear(d_model, self.act_flat)
        self.w_act_logstd = nn.Linear(d_model, self.act_flat)

    def _run_slots(self, slots: mx.array, mode_idx: int) -> mx.array:
        h = slots + self.slot_pe.astype(slots.dtype) + self.mode_emb[mode_idx].astype(slots.dtype)
        for blk in self.blocks:
            h = blk(h)
        return self.ln_f(h)

    def forward_dynamics(self, s_t: mx.array, a_curr: mx.array) -> mx.array:
        """Mode 0 (Zero Leakage): predict next latent state from `(s_t, a_curr)`."""
        B = s_t.shape[0]
        a_flat = a_curr.reshape(B, self.act_flat)
        a_emb = self.w_a_curr(a_flat)
        m_dz = mx.broadcast_to(self.mask_dz.astype(s_t.dtype), (B, self.d_model))
        slots = mx.stack([s_t, m_dz, s_t * a_emb, a_emb], axis=1)  # [B, 4, D]
        h = self._run_slots(slots, mode_idx=0)
        return s_t + self.w_dyn(h[:, 1])

    def intent_to_action(
        self, s_t: mx.array, dz: mx.array, a_prev: mx.array
    ) -> Tuple[mx.array, mx.array]:
        """Mode 1 (Shared Inverse / Goal-to-Action): returns `(mu_a, log_std_a)`."""
        B = s_t.shape[0]
        a_prev_emb = self.w_a_prev(a_prev.reshape(B, self.d_action))
        slots = mx.stack([s_t, dz, s_t * dz, a_prev_emb], axis=1)  # [B, 4, D]
        h = self._run_slots(slots, mode_idx=1)
        mu = self.w_act_mu(h[:, 1])
        log_std = mx.clip(self.w_act_logstd(h[:, 1]), -5.0, 2.0)
        return mu, log_std


class MLXSurpriseGatedStateUpdater(nn.Module):
    """Fast POMDP latent filter matching `intact_core.SurpriseGatedStateUpdater`."""

    def __init__(self, d_model: int = 512, init_gate_bias: float = -2.0) -> None:
        super().__init__()
        self.gate_lin = nn.Linear(3 * d_model, d_model)
        self.gate_lin.bias = mx.full((d_model,), init_gate_bias, dtype=mx.float32)
        self.upd_fc1 = nn.Linear(2 * d_model, d_model)
        self.upd_fc2 = nn.Linear(d_model, d_model)
        self.ln = nn.LayerNorm(d_model, eps=1e-5)

    def __call__(self, s_pred: mx.array, h_obs: mx.array) -> mx.array:
        surprise = h_obs - s_pred
        g = mx.sigmoid(self.gate_lin(mx.concatenate([s_pred, h_obs, surprise], axis=-1)))
        # Exact GELU (matches PyTorch `nn.GELU()` default in SurpriseGatedStateUpdater)
        cand = self.upd_fc2(nn.gelu(self.upd_fc1(mx.concatenate([s_pred, h_obs], axis=-1))))
        return self.ln((1.0 - g) * s_pred + g * cand)


class MLXEpisodicRingBuffer(nn.Module):
    """1-Layer Cross-Attention Reader matching `intact_core.EpisodicRingBuffer`."""

    def __init__(self, d_model: int = 512, n_head: int = 8, init_gate: float = 0.1) -> None:
        super().__init__()
        self.ln_q = nn.LayerNorm(d_model, eps=1e-5)
        self.ln_kv = nn.LayerNorm(d_model, eps=1e-5)
        self.attn = MLXMultiheadAttention(d_model, n_head)
        self.gate = mx.full((1, 1, d_model), init_gate, dtype=mx.float32)

    def __call__(self, s_t: mx.array, mem_bank: Optional[mx.array]) -> mx.array:
        if mem_bank is None or mem_bank.shape[1] == 0:
            return s_t
        q = self.ln_q(s_t[:, None, :])  # [B, 1, D]
        kv = self.ln_kv(mem_bank)       # [B, M, D]
        out = self.attn(q, kv, kv)      # [B, 1, D]
        return s_t + mx.tanh(self.gate.astype(s_t.dtype))[:, 0, :] * out[:, 0, :]


class MLXAdaLNZeroDiTBlock(nn.Module):
    """AdaLN-Zero DiT block matching `flow_shader.AdaLNZeroDiTBlock`."""

    def __init__(self, d_model: int = 1024, n_head: int = 16, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6, affine=False)
        self.attn = MLXMultiheadAttention(d_model, n_head)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6, affine=False)
        d_ff = int(d_model * mlp_ratio)
        self.mlp = MLXFeedForward(d_model, d_ff, d_model, act="gelu_tanh")
        self.adaLN_linear = nn.Linear(d_model, 6 * d_model)
        self.adaLN_linear.weight = mx.zeros_like(self.adaLN_linear.weight)
        self.adaLN_linear.bias = mx.zeros_like(self.adaLN_linear.bias)

    def __call__(self, x: mx.array, c: mx.array) -> mx.array:
        mod = self.adaLN_linear(nn.silu(c))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mx.split(mod, 6, axis=-1)

        h = self.norm1(x) * (1.0 + scale_msa[:, None, :]) + shift_msa[:, None, :]
        x = x + gate_msa[:, None, :] * self.attn(h, h, h)

        h2 = self.norm2(x) * (1.0 + scale_mlp[:, None, :]) + shift_mlp[:, None, :]
        x = x + gate_mlp[:, None, :] * self.mlp(h2)
        return x


class MLXFlowShaderDiT(nn.Module):
    """251.5M AdaLN-Zero DiT Rectified-Flow Neural Shader matching `flow_shader.FlowShaderDiT`."""

    def __init__(
        self,
        in_channels: int = 32,
        grid_h: int = 8,
        grid_w: int = 8,
        patch_size: int = 1,
        d_cond: int = 512,
        d_model: int = 1024,
        n_layer: int = 13,
        n_head: int = 16,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.patch_size = patch_size
        self.gh = grid_h // patch_size
        self.gw = grid_w // patch_size
        self.n_tokens = self.gh * self.gw
        self.d_model = d_model

        self.main_patch = nn.Conv2d(2 * in_channels, d_model, kernel_size=patch_size, stride=patch_size)
        self.ref_patch = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = mx.random.normal((1, self.n_tokens, d_model)) * 0.02
        self.frame_type_emb = mx.random.normal((2, 1, 1, d_model)) * 0.02

        self.t_mlp = MLXFeedForward(d_model, d_model, d_model, act="silu")
        self.z_mlp = MLXFeedForward(d_cond, d_model, d_model, act="silu")
        self.blocks = [MLXAdaLNZeroDiTBlock(d_model, n_head) for _ in range(n_layer)]

        self.final_norm = nn.LayerNorm(d_model, eps=1e-6, affine=False)
        self.final_adaLN_linear = nn.Linear(d_model, 2 * d_model)
        self.final_adaLN_linear.weight = mx.zeros_like(self.final_adaLN_linear.weight)
        self.final_adaLN_linear.bias = mx.zeros_like(self.final_adaLN_linear.bias)

        self.unpatch = nn.Linear(d_model, in_channels * patch_size * patch_size)
        self.unpatch.weight = mx.zeros_like(self.unpatch.weight)
        self.unpatch.bias = mx.zeros_like(self.unpatch.bias)

    def _patchify(self, conv: nn.Conv2d, x_nchw: mx.array, in_ch: int) -> mx.array:
        B = x_nchw.shape[0]
        x_nhwc = mx.transpose(x_nchw, (0, 2, 3, 1))
        if self.patch_size == 1:
            w = conv.weight.reshape(self.d_model, in_ch)
            return mx.matmul(x_nhwc.reshape(B, -1, in_ch), w.T) + conv.bias
        return conv(x_nhwc).reshape(B, -1, self.d_model)

    def __call__(
        self,
        x_tau: mx.array,
        tau: mx.array,
        z_cond: mx.array,
        x_prev: mx.array,
        x_anchor: Optional[mx.array] = None,
    ) -> mx.array:
        B = x_tau.shape[0]
        main_in = mx.concatenate([x_tau, x_prev], axis=1)  # [B, 2*C, H, W]
        pos = self.pos_embed.astype(x_tau.dtype)
        ftype = self.frame_type_emb.astype(x_tau.dtype)

        main_tok = self._patchify(self.main_patch, main_in, 2 * self.in_channels) + pos + ftype[0]
        if x_anchor is not None:
            ref_tok = self._patchify(self.ref_patch, x_anchor, self.in_channels) + pos + ftype[1]
            h = mx.concatenate([main_tok, ref_tok], axis=1)
        else:
            h = main_tok

        t_emb = sinusoidal_embedding(tau.reshape(-1), self.d_model).astype(x_tau.dtype)
        c = self.t_mlp(t_emb) + self.z_mlp(z_cond)
        for blk in self.blocks:
            h = blk(h, c)

        h = h[:, : self.n_tokens]
        shift, scale = mx.split(self.final_adaLN_linear(nn.silu(c)), 2, axis=-1)
        h = self.final_norm(h) * (1.0 + scale[:, None, :]) + shift[:, None, :]
        out = self.unpatch(h)  # [B, gh*gw, C*p*p]
        out = out.reshape(B, self.gh, self.gw, self.in_channels, self.patch_size, self.patch_size)
        out = mx.transpose(out, (0, 3, 1, 4, 2, 5)).reshape(B, self.in_channels, self.grid_h, self.grid_w)
        return out

    def sample_euler(
        self,
        z_cond: mx.array,
        x_prev: mx.array,
        x_anchor: Optional[mx.array] = None,
        steps: int = 4,
        cfg_scale: float = 1.8,
        null_z_emb: Optional[mx.array] = None,
        x_init: Optional[mx.array] = None,
        batched_cfg: bool = True,
    ) -> mx.array:
        """4-step Rectified-Flow Euler ODE sampler matching `FlowShaderDiT.sample_euler`."""
        x = mx.random.normal(x_prev.shape, dtype=x_prev.dtype) if x_init is None else x_init
        dt = 1.0 / float(steps)
        B = x.shape[0]
        use_cfg = (cfg_scale != 1.0) and (null_z_emb is not None)

        if use_cfg:
            z_null = mx.broadcast_to(null_z_emb.astype(z_cond.dtype), (B, z_cond.shape[-1]))
            if batched_cfg:
                z_pair = mx.concatenate([z_cond, z_null], axis=0)
                x_prev_pair = mx.concatenate([x_prev, x_prev], axis=0)
                x_anc_pair = (
                    mx.concatenate([x_anchor, x_anchor], axis=0) if x_anchor is not None else None
                )

        for i in range(steps):
            tau = mx.full((B,), i * dt, dtype=x.dtype)
            if use_cfg and batched_cfg:
                x_pair = mx.concatenate([x, x], axis=0)
                tau_pair = mx.concatenate([tau, tau], axis=0)
                v_pair = self(x_pair, tau_pair, z_cond=z_pair, x_prev=x_prev_pair, x_anchor=x_anc_pair)
                v_cond, v_uncond = mx.split(v_pair, 2, axis=0)
                v = v_uncond + cfg_scale * (v_cond - v_uncond)
            else:
                v = self(x, tau, z_cond=z_cond, x_prev=x_prev, x_anchor=x_anchor)
                if use_cfg:
                    v_uncond = self(x, tau, z_cond=z_null, x_prev=x_prev, x_anchor=x_anchor)
                    v = v_uncond + cfg_scale * (v - v_uncond)
            x = x + dt * v
        return x


def _load_weight_file(path: Union[str, Path]) -> Dict[str, mx.array]:
    """Load an MLX `.safetensors` or `.npz` weight file into a dict of `mx.array`."""
    p = Path(path)
    loaded = mx.load(str(p))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected weight mapping in {p}, got {type(loaded)}")
    return loaded


def _cast_module_dtype(module: nn.Module, dtype: mx.Dtype) -> None:
    """Cast all floating-point parameters of an MLX module in place."""
    from mlx.utils import tree_map

    def _cast(x):
        if isinstance(x, mx.array) and mx.issubdtype(x.dtype, mx.floating):
            return x.astype(dtype)
        return x

    module.update(tree_map(_cast, module.parameters()))


class MLXSplitMinecraftEngine(nn.Module):
    """Stateful 303.9M Split-JEPA Minecraft Engine for Apple Silicon MLX.

    Default dimensions match `scripts/minecraft_split_jepa_runpod.py`:
      - Core (52.4M): `D=512, D_ACT=10, enc_vis: 10L 8h, pred: 3L 8h`
        + `SurpriseGatedStateUpdater` + `EpisodicRingBuffer`
      - Shader (251.5M): `FlowShaderDiT (13L, 16h, d=1024, d_cond=512)`

    Holds persistent world state `(s_curr, mem_list, x_curr, x_anchor)` and exposes
    `step(action_10d, use_jepa_memory=True, steps=4, cfg_scale=1.8) -> np.ndarray [32, 8, 8]`.
    """

    def __init__(
        self,
        in_channels: int = 32,
        grid_h: int = 8,
        grid_w: int = 8,
        patch_size: int = 1,
        d_model: int = 512,
        d_action: int = 10,
        enc_layers: int = 10,
        enc_heads: int = 8,
        pred_layers: int = 3,
        pred_heads: int = 8,
        shader_d_model: int = 1024,
        shader_layers: int = 13,
        shader_heads: int = 16,
        mem_stride: int = 6,
        max_mem_len: int = 16,
        dtype: mx.Dtype = mx.float16,
        compile_model: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.d_model = d_model
        self.d_action = d_action
        self.mem_stride = mem_stride
        self.max_mem_len = max_mem_len
        self.dtype = dtype
        self.compile_model = compile_model

        self.enc_vis = MLXVisLatentEncoder(
            in_channels=in_channels,
            grid_h=grid_h,
            grid_w=grid_w,
            patch_size=patch_size,
            d_model=d_model,
            n_layer=enc_layers,
            n_head=enc_heads,
        )
        self.pred = MLXIsomorphicPredictor(
            d_model=d_model,
            d_action=d_action,
            action_horizon=1,
            n_layer=pred_layers,
            n_head=pred_heads,
        )
        self.state_updater = MLXSurpriseGatedStateUpdater(d_model=d_model, init_gate_bias=-2.0)
        self.ring_buffer = MLXEpisodicRingBuffer(d_model=d_model, n_head=pred_heads, init_gate=0.1)
        self.shader = MLXFlowShaderDiT(
            in_channels=in_channels,
            grid_h=grid_h,
            grid_w=grid_w,
            patch_size=patch_size,
            d_cond=d_model,
            d_model=shader_d_model,
            n_layer=shader_layers,
            n_head=shader_heads,
        )
        self.null_z_emb = mx.zeros((1, d_model), dtype=dtype)

        _cast_module_dtype(self, dtype)

        # Persistent world state (populated by `reset`)
        self.s_curr: Optional[mx.array] = None
        self.mem_list: List[mx.array] = []
        self.x_curr: Optional[mx.array] = None
        self.x_anchor: Optional[mx.array] = None
        self.step_count: int = 0

        # Compiled callables (built lazily on first use, cleared on weight reload)
        self._compiled_enc = None
        self._compiled_pred_fwd = None
        self._compiled_shader_step = None
        self._compiled_euler_cache: Dict[Tuple[int, bool], object] = {}

    def _clear_compile_cache(self) -> None:
        self._compiled_enc = None
        self._compiled_pred_fwd = None
        self._compiled_shader_step = None
        self._compiled_euler_cache.clear()

    def _get_compiled_enc(self):
        if self._compiled_enc is None:
            if self.compile_model:
                self._compiled_enc = mx.compile(
                    lambda x: self.enc_vis(x),
                    inputs=self.enc_vis.state,
                )
            else:
                self._compiled_enc = self.enc_vis
        return self._compiled_enc

    def _get_compiled_pred_fwd(self):
        if self._compiled_pred_fwd is None:
            if self.compile_model:
                self._compiled_pred_fwd = mx.compile(
                    lambda s_t, a_t: self.pred.forward_dynamics(s_t, a_t),
                    inputs=self.pred.state,
                )
            else:
                self._compiled_pred_fwd = self.pred.forward_dynamics
        return self._compiled_pred_fwd

    def _get_compiled_euler(self, steps: int, use_cfg: bool):
        key = (steps, use_cfg)
        if key not in self._compiled_euler_cache:
            dt = 1.0 / float(steps)

            if use_cfg:
                def _euler_cfg(z_cond, z_null, x_prev, x_anchor, x_init, cfg_scale_arr):
                    x = x_init
                    B = x.shape[0]
                    z_pair = mx.concatenate([z_cond, z_null], axis=0)
                    x_prev_pair = mx.concatenate([x_prev, x_prev], axis=0)
                    x_anc_pair = mx.concatenate([x_anchor, x_anchor], axis=0)
                    for i in range(steps):
                        tau_pair = mx.full((2 * B,), i * dt, dtype=x.dtype)
                        x_pair = mx.concatenate([x, x], axis=0)
                        v_pair = self.shader(
                            x_pair, tau_pair, z_cond=z_pair, x_prev=x_prev_pair, x_anchor=x_anc_pair
                        )
                        v_cond, v_uncond = mx.split(v_pair, 2, axis=0)
                        v = v_uncond + cfg_scale_arr * (v_cond - v_uncond)
                        x = x + dt * v
                    return x

                fn = (
                    mx.compile(_euler_cfg, inputs=self.shader.state)
                    if self.compile_model
                    else _euler_cfg
                )
            else:
                def _euler_nocfg(z_cond, x_prev, x_anchor, x_init):
                    x = x_init
                    B = x.shape[0]
                    for i in range(steps):
                        tau = mx.full((B,), i * dt, dtype=x.dtype)
                        v = self.shader(x, tau, z_cond=z_cond, x_prev=x_prev, x_anchor=x_anchor)
                        x = x + dt * v
                    return x

                fn = (
                    mx.compile(_euler_nocfg, inputs=self.shader.state)
                    if self.compile_model
                    else _euler_nocfg
                )

            self._compiled_euler_cache[key] = fn
        return self._compiled_euler_cache[key]

    def load_core_weights(self, path: Union[str, Path]) -> None:
        """Load converted MLX core `.safetensors` or `.npz` weights."""
        weights = _load_weight_file(path)
        sub_maps: Dict[str, List[Tuple[str, mx.array]]] = {
            "enc_vis": [],
            "pred": [],
            "state_updater": [],
            "ring_buffer": [],
        }
        for k, v in weights.items():
            v_cast = v.astype(self.dtype) if mx.issubdtype(v.dtype, mx.floating) else v
            if k == "null_z_emb":
                # Shader null_z takes precedence if loaded later; keep core fallback here.
                self.null_z_emb = v_cast
                continue
            prefix, _, rest = k.partition(".")
            if prefix in sub_maps:
                sub_maps[prefix].append((rest, v_cast))

        for name, pairs in sub_maps.items():
            if pairs:
                getattr(self, name).load_weights(pairs, strict=True)
        self._clear_compile_cache()
        mx.eval(self.parameters())

    def load_shader_weights(self, path: Union[str, Path]) -> None:
        """Load converted MLX shader `.safetensors` or `.npz` weights."""
        weights = _load_weight_file(path)
        shader_pairs: List[Tuple[str, mx.array]] = []
        for k, v in weights.items():
            v_cast = v.astype(self.dtype) if mx.issubdtype(v.dtype, mx.floating) else v
            if k in ("null_z_emb", "null_z"):
                self.null_z_emb = v_cast.reshape(1, self.d_model)
            else:
                k_clean = k[len("shader.") :] if k.startswith("shader.") else k
                shader_pairs.append((k_clean, v_cast))

        if shader_pairs:
            self.shader.load_weights(shader_pairs, strict=True)
        self._clear_compile_cache()
        mx.eval(self.parameters())

    @classmethod
    def from_weights(
        cls,
        core_path: Union[str, Path],
        shader_path: Union[str, Path],
        dtype: mx.Dtype = mx.float16,
        compile_model: bool = True,
        **kwargs,
    ) -> "MLXSplitMinecraftEngine":
        engine = cls(dtype=dtype, compile_model=compile_model, **kwargs)
        engine.load_core_weights(core_path)
        engine.load_shader_weights(shader_path)
        return engine

    def _to_latent_4d(self, x: Union[np.ndarray, mx.array]) -> mx.array:
        arr = mx.array(x) if not isinstance(x, mx.array) else x
        if arr.ndim == 3:
            arr = arr[None, ...]
        assert arr.shape == (1, self.in_channels, self.grid_h, self.grid_w), (
            f"Expected latent shape (32, 8, 8) or (1, 32, 8, 8), got {arr.shape}"
        )
        return arr.astype(self.dtype)

    def reset(self, x_0: Union[np.ndarray, mx.array]) -> np.ndarray:
        """Initialize persistent world state from an initial DC-AE latent frame `[32, 8, 8]`."""
        x0 = self._to_latent_4d(x_0)
        self.x_anchor = x0
        self.x_curr = x0
        self.s_curr = self._get_compiled_enc()(x0)
        self.mem_list = [self.s_curr]
        self.step_count = 0
        mx.eval(self.s_curr, self.x_curr, self.x_anchor)
        return np.asarray(self.x_curr[0].astype(mx.float32))

    def observe(self, x_obs: Union[np.ndarray, mx.array]) -> None:
        """Optional closed-loop POMDP state update from a newly observed latent frame."""
        if self.s_curr is None:
            self.reset(x_obs)
            return
        x_in = self._to_latent_4d(x_obs)
        h_obs = self._get_compiled_enc()(x_in)
        self.s_curr = self.state_updater(self.s_curr, h_obs)
        self.x_curr = x_in
        mx.eval(self.s_curr, self.x_curr)

    def step(
        self,
        action_10d: Union[np.ndarray, mx.array, List[float]],
        use_jepa_memory: bool = True,
        steps: int = 4,
        cfg_scale: float = 1.8,
        x_init: Optional[Union[np.ndarray, mx.array]] = None,
    ) -> np.ndarray:
        """Advance Minecraft world by 1 frame and return predicted DC-AE latent `[32, 8, 8]`.

        Args:
            action_10d: 10-D Minecraft action `[W, S, A, D, JUMP, SPRINT, SNEAK, ATK/USE, DX, DY]`.
            use_jepa_memory: If True, conditions shader on persistent-RAM JEPA state `s_next`
                with classifier-free guidance (`cfg_scale`). If False, runs memoryless shader
                conditioned on `null_z_emb` (`cfg_scale=1.0`).
            steps: Rectified-flow Euler integration steps (default 4).
            cfg_scale: Classifier-free guidance scale when `use_jepa_memory=True` (default 1.8).
            x_init: Optional deterministic starting Gaussian noise `[1, 32, 8, 8]` or `[32, 8, 8]`.

        Returns:
            Predicted next frame latent as float32 `np.ndarray` of shape `[32, 8, 8]`.
        """
        if self.s_curr is None or self.x_curr is None or self.x_anchor is None:
            raise RuntimeError("Engine state not initialized — call `engine.reset(x_0)` first.")

        act = mx.array(action_10d, dtype=self.dtype).reshape(1, self.d_action)
        noise = (
            mx.random.normal(self.x_curr.shape, dtype=self.dtype)
            if x_init is None
            else self._to_latent_4d(x_init)
        )

        if use_jepa_memory:
            mem_bank = mx.stack(self.mem_list[-self.max_mem_len :], axis=1)  # [1, M, D]
            s_q = self.ring_buffer(self.s_curr, mem_bank)
            s_next = self._get_compiled_pred_fwd()(s_q, act)
            self.s_curr = s_next
            self.step_count += 1
            if self.step_count % self.mem_stride == 0:
                self.mem_list.append(self.s_curr)
                if len(self.mem_list) > self.max_mem_len:
                    self.mem_list = self.mem_list[-self.max_mem_len :]

            use_cfg = cfg_scale != 1.0
            euler_fn = self._get_compiled_euler(steps=steps, use_cfg=use_cfg)
            if use_cfg:
                cfg_arr = mx.array(cfg_scale, dtype=self.dtype)
                x_next = euler_fn(
                    s_next, self.null_z_emb, self.x_curr, self.x_anchor, noise, cfg_arr
                )
            else:
                x_next = euler_fn(s_next, self.x_curr, self.x_anchor, noise)
        else:
            self.step_count += 1
            euler_fn = self._get_compiled_euler(steps=steps, use_cfg=False)
            x_next = euler_fn(self.null_z_emb, self.x_curr, self.x_anchor, noise)

        self.x_curr = x_next
        mx.eval(self.s_curr, self.x_curr)
        return np.asarray(self.x_curr[0].astype(mx.float32))

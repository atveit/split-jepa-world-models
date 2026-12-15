#!/usr/bin/env python3
"""Native Apple Silicon MLX inference & direct PyTorch `.pt` loader for Code-JEPA Tracks 1-3.

Provides exact mathematical parity with the PyTorch training scripts:
  - Task 1 (`--task svg`):      `MLXSplitJEPASVG` (`Split_JEPA_v2_Spatial64`)
      Spatial-64 `VisLatentEncoder` + Mode 0 sub-ms `ForwardNeuralRenderer` +
      Mode 1 16L Recurrent-Depth Emitter (`generate_greedy` + Mode 0 latent scoring).
  - Task 2 (`--task websight`): `MLXRealWebSplitJEPA` (`RealWebSplitJEPA`)
      Spatial-64 `VisLatentEncoder` + 16L Recurrent-Depth HTML/Tailwind Emitter +
      Mode 0 zero-browser latent scorer (`enc_code` + cosine similarity + syntax score).
  - Task 3 (`--task python`):   `MLXAdaptivePar4CodeJEPA` (`AdaptiveDepthPar4CodeJEPA`)
      Adaptive 20L (R=4) recurrent prefill -> 8L (R=1) raw parallel 4-tok emission
      AND exact lossless `Par4_SpecVerify` (4-tok draft + single batched 8L verify +
      O(1) KV-cache rollback in MLX) with local sandboxed `exec()` verification.

Usage:
    /Users/amund/miniconda3/bin/python3 mlx_client/code_jepa_mlx.py \\
        --task all --benchmark-mps
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import platform
import random
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch

_THIS_DIR = pathlib.Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mlx_client.convert_pt_to_mlx import (
    _conv2d_oihw_to_ohwi,
    _split_in_proj,
    _to_numpy,
    convert_transformer_block_key,
    convert_vis_encoder_state_dict,
)
from mlx_client.mlx_split_jepa import (
    MLXFeedForward,
    MLXMultiheadAttention,
    MLXTransformerBlock,
    MLXVisLatentEncoder,
    _cast_module_dtype,
)


# ============================================================================
# 1. Shared MLX Building Blocks (Exact Parity with PyTorch Track 1-3 Primitives)
# ============================================================================
def encode_vis_with_patches_mlx(
    enc_vis: MLXVisLatentEncoder, x: mx.array
) -> Tuple[mx.array, mx.array]:
    """Run `MLXVisLatentEncoder` and return BOTH `(cls [B, D], patches [B, N, D])`.

    Matches `encode_with_patches` (Track 1) and `encode_vis_with_patches` (Track 2):
    applies `ln_f` to all `1 + N` tokens before splitting CLS vs spatial patches.
    """
    B = x.shape[0]
    tokens = enc_vis._embed_patches(x)  # [B, N, D]
    cls = mx.broadcast_to(enc_vis.cls_token.astype(tokens.dtype), (B, 1, enc_vis.d_model))
    h = mx.concatenate([cls, tokens], axis=1) + enc_vis.pos_embed[
        :, : 1 + tokens.shape[1], :
    ].astype(tokens.dtype)
    for blk in enc_vis.blocks:
        h = blk(h)
    h = enc_vis.ln_f(h)
    return h[:, 0], h[:, 1:]


class MLXCompactTextEncoder(nn.Module):
    """Exact MLX port of `split_jepa.encoders.CompactTextEncoder`."""

    def __init__(
        self,
        vocab_size: int = 8192,
        max_len: int = 64,
        d_txt: int = 384,
        d_out: int = 512,
        n_layer: int = 5,
        n_head: int = 6,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.d_txt = d_txt
        self.d_out = d_out
        self.tok_emb = nn.Embedding(vocab_size, d_txt)
        self.cls_token = mx.random.normal((1, 1, d_txt)) * 0.02
        self.pos_embed = mx.random.normal((1, 1 + max_len, d_txt)) * 0.02
        self.blocks = [MLXTransformerBlock(d_txt, n_head) for _ in range(n_layer)]
        self.ln_f = nn.LayerNorm(d_txt, eps=1e-5)
        self.proj = nn.Linear(d_txt, d_out)

    def __call__(self, token_ids: mx.array, pad_id: int = 0) -> mx.array:
        B, L = token_ids.shape
        L = min(L, self.max_len)
        token_ids = token_ids[:, :L]
        tok = self.tok_emb(token_ids)
        cls = mx.broadcast_to(self.cls_token.astype(tok.dtype), (B, 1, self.d_txt))
        h = mx.concatenate([cls, tok], axis=1) + self.pos_embed[:, : 1 + L, :].astype(tok.dtype)
        pad_mask = mx.concatenate(
            [mx.zeros((B, 1), dtype=mx.bool_), token_ids == pad_id],
            axis=1,
        )
        for blk in self.blocks:
            h = blk(h, key_padding_mask=pad_mask)
        return self.proj(self.ln_f(h[:, 0]))


class MLXFastTransformerBlock(nn.Module):
    """Pre-LN Transformer block with fused QKV, Metal SDPA, and pre-allocated KV cache.

    Matches:
      - Track 1 `FastTransformerBlock`
      - Track 2 `FastCausalBlock` (eval mode)
      - Track 3 `FastTransformerBlock` (dynamic & pre-allocated KV buffers with O(1) rollback)
    """

    def __init__(
        self,
        d_model: int = 512,
        n_head: int = 8,
        d_ff: Optional[int] = None,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        assert d_model % n_head == 0
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.scale = self.head_dim ** -0.5

        self.ln1 = nn.LayerNorm(d_model, eps=1e-5)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
        hidden = d_ff if d_ff is not None else int(d_model * mlp_ratio)
        self.mlp = MLXFeedForward(d_model, hidden, d_model, act="gelu_tanh")

    def __call__(
        self,
        x: mx.array,
        attn_mask: Optional[Union[mx.array, str]] = None,
        is_causal: bool = False,
        kv_cache: Optional[Tuple[mx.array, mx.array]] = None,
        return_kv: bool = False,
        kv_buf: Optional[Tuple[mx.array, mx.array]] = None,
        start_pos: int = 0,
    ):
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_head, self.head_dim)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)  # [B, H, T, Dh]
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)

        if kv_buf is not None:
            k_buf, v_buf = kv_buf
            end_pos = start_pos + T
            k_buf[:, :, start_pos:end_pos, :] = k
            v_buf[:, :, start_pos:end_pos, :] = v
            k_all = k_buf[:, :, :end_pos, :]
            v_all = v_buf[:, :, :end_pos, :]
            if T == 1:
                mask_arg = None
            elif attn_mask is not None:
                mask_arg = attn_mask
            else:
                # Metal SDPA 'causal' is bottom-right aligned (k_pos <= start_pos + q_pos)
                mask_arg = "causal"
            out = mx.fast.scaled_dot_product_attention(
                q, k_all, v_all, scale=self.scale, mask=mask_arg
            )
        else:
            if kv_cache is not None:
                k_all = mx.concatenate([kv_cache[0], k], axis=2)
                v_all = mx.concatenate([kv_cache[1], v], axis=2)
            else:
                k_all, v_all = k, v

            if attn_mask is not None:
                mask_arg = attn_mask
            elif is_causal and kv_cache is None:
                mask_arg = "causal"
            else:
                mask_arg = None
            out = mx.fast.scaled_dot_product_attention(
                q, k_all, v_all, scale=self.scale, mask=mask_arg
            )

        out = out.transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.ln2(x))
        if return_kv:
            return x, (k_all, v_all)
        return x


def _alloc_mlx_kv_buffers(
    n_layers: int,
    batch_size: int,
    n_head: int,
    max_len: int,
    head_dim: int,
    dtype: mx.Dtype,
) -> List[Tuple[mx.array, mx.array]]:
    return [
        (
            mx.zeros((batch_size, n_head, max_len, head_dim), dtype=dtype),
            mx.zeros((batch_size, n_head, max_len, head_dim), dtype=dtype),
        )
        for _ in range(n_layers)
    ]


def build_prefix_lm_mask_mlx(n_prefix: int, n_code: int) -> mx.array:
    """Boolean mask [T, T] (True = attend): bidirectional over prefix, causal over code."""
    T = n_prefix + n_code
    idx = mx.arange(T)
    mask = idx[None, :] <= idx[:, None]
    if n_prefix > 0:
        pref_rows = idx[:, None] < n_prefix
        pref_cols = idx[None, :] < n_prefix
        mask = mx.logical_or(mask, mx.logical_and(pref_rows, pref_cols))
    return mask


# ============================================================================
# 2. Task 1: SVG Visual-Diff Split-JEPA v2 (`Split_JEPA_v2_Spatial64`)
# ============================================================================
class MLXForwardNeuralRenderer(nn.Module):
    """Mode 0: Residual 4-slot Latent Neural Renderer `pred_fwd(z_before, z_code) -> (z_after_hat, delta_hat)`."""

    def __init__(self, d_model: int = 512, n_layer: int = 1, n_head: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.slot_pe = mx.random.normal((1, 4, d_model)) * 0.02
        self.blocks = [MLXFastTransformerBlock(d_model, n_head) for _ in range(n_layer)]
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        # Matches PyTorch `nn.GELU()` (exact GELU, not tanh approx)
        self.delta_head = MLXFeedForward(d_model, d_model, d_model, act="gelu")

    def __call__(self, z_before: mx.array, z_code: mx.array) -> Tuple[mx.array, mx.array]:
        slots = mx.stack([z_before, z_code, z_before * z_code, z_before - z_code], axis=1)
        h = slots + self.slot_pe.astype(z_before.dtype)
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_f(h)
        delta_hat = self.delta_head(h[:, 1])
        z_after_hat = z_before + delta_hat
        return z_after_hat, delta_hat


class MLXRecurrentDepthSpatial64Emitter(nn.Module):
    """Mode 1: 16L Recurrent-Depth (R=3) Emitter with 3 CLS + 64 spatial patch tokens."""

    def __init__(
        self,
        vocab_size: int = 44,
        d_vis: int = 512,
        d_model: int = 384,
        n_head: int = 6,
        n_loops: int = 3,
        n_prelude: int = 2,
        n_core: int = 4,
        n_coda: int = 2,
        max_len: int = 32,
        n_patches: int = 64,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_vis = d_vis
        self.d_model = d_model
        self.n_head = n_head
        self.n_loops = n_loops
        self.n_prelude = n_prelude
        self.n_core = n_core
        self.n_coda = n_coda
        self.max_len = max_len

        self.vis_proj = nn.Linear(d_vis, d_model)
        self.vis_role = mx.random.normal((1, 3, d_model)) * 0.02
        self.patch_fuse = nn.Linear(3 * d_vis, d_model)
        self.spatial_pos = mx.random.normal((1, n_patches, d_model)) * 0.02

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.code_pos = mx.random.normal((1, max_len + 2, d_model)) * 0.02

        self.prelude = [MLXFastTransformerBlock(d_model, n_head) for _ in range(n_prelude)]
        self.core = [MLXFastTransformerBlock(d_model, n_head) for _ in range(n_core)]
        self.coda = [MLXFastTransformerBlock(d_model, n_head) for _ in range(n_coda)]
        self.inject = nn.Linear(2 * d_model, d_model)
        self.loop_emb = mx.random.normal((n_loops, 1, 1, d_model)) * 0.02

        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def build_prefix(
        self,
        z_before: mx.array,
        z_target: mx.array,
        p_before: mx.array,
        p_target: mx.array,
    ) -> mx.array:
        dt = z_before.dtype
        z_diff = z_target - z_before
        vis = self.vis_proj(mx.stack([z_before, z_target, z_diff], axis=1)) + self.vis_role.astype(dt)
        sp = self.patch_fuse(
            mx.concatenate([p_before, p_target, p_target - p_before], axis=-1)
        ) + self.spatial_pos.astype(dt)
        return mx.concatenate([vis, sp], axis=1)  # [B, 67, D]

    def forward_from_prefix(self, prefix: mx.array, code_in: mx.array) -> mx.array:
        P = prefix.shape[1]
        L = code_in.shape[1]
        tok = self.tok_emb(code_in) + self.code_pos[:, :L, :].astype(prefix.dtype)
        h = mx.concatenate([prefix, tok], axis=1)
        mask = build_prefix_lm_mask_mlx(P, L)

        for blk in self.prelude:
            h = blk(h, attn_mask=mask)
        e_in = h
        s = mx.zeros_like(e_in)
        for r in range(self.n_loops):
            s = self.inject(mx.concatenate([s, e_in], axis=-1)) + self.loop_emb[r].astype(h.dtype)
            for blk in self.core:
                s = blk(s, attn_mask=mask)
        h = s
        for blk in self.coda:
            h = blk(h, attn_mask=mask)
        return self.lm_head(self.ln_f(h[:, P:]))

    def generate_from_prefix_kv(
        self,
        prefix: mx.array,
        max_len: int = 32,
        temperature: float = 0.0,
        pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2,
    ) -> mx.array:
        """Exact KV-cached 16L recurrent-depth decoding matching `forward_from_prefix` 100%."""
        B, P, _ = prefix.shape
        dt = prefix.dtype
        n_eff = self.n_prelude + self.n_loops * self.n_core + self.n_coda
        kv_bufs = _alloc_mlx_kv_buffers(
            n_eff, B, self.n_head, P + max_len + 2, self.d_model // self.n_head, dt
        )

        # Prefill `[prefix, BOS]` with exact prefix-LM mask (bidirectional over 0..P-1, BOS sees 0..P)
        bos = mx.full((B, 1), bos_id, dtype=mx.int32)
        h = mx.concatenate([prefix, self.tok_emb(bos) + self.code_pos[:, 0:1, :].astype(dt)], axis=1)
        pref_mask = build_prefix_lm_mask_mlx(P, 1)

        ki = 0
        for blk in self.prelude:
            h = blk(h, attn_mask=pref_mask, kv_buf=kv_bufs[ki], start_pos=0)
            ki += 1
        e_in = h
        s = mx.zeros_like(e_in)
        for r in range(self.n_loops):
            s = self.inject(mx.concatenate([s, e_in], axis=-1)) + self.loop_emb[r].astype(dt)
            for blk in self.core:
                s = blk(s, attn_mask=pref_mask, kv_buf=kv_bufs[ki], start_pos=0)
                ki += 1
        h = s
        for blk in self.coda:
            h = blk(h, attn_mask=pref_mask, kv_buf=kv_bufs[ki], start_pos=0)
            ki += 1

        def _pick(logits_1d: mx.array) -> mx.array:
            lg = logits_1d.astype(mx.float32)
            # Mask PAD_ID=0 and BOS_ID=1
            mask_vals = mx.zeros((1, self.vocab_size), dtype=mx.float32)
            mask_vals[:, pad_id] = -1e9
            mask_vals[:, bos_id] = -1e9
            lg = lg + mask_vals
            if temperature <= 0.0:
                return mx.argmax(lg, axis=-1).astype(mx.int32)
            return mx.random.categorical(lg / temperature).astype(mx.int32)

        finished = mx.zeros((B,), dtype=mx.bool_)
        next_tok = _pick(self.lm_head(self.ln_f(h[:, -1, :])))
        seq_list = [bos, next_tok[:, None]]
        finished = mx.logical_or(finished, next_tok == eos_id)
        cur_pos = P + 1

        for step_idx in range(1, max_len - 1):
            mx.eval(finished, next_tok)
            if bool(mx.all(finished).item()):
                break
            h = self.tok_emb(next_tok[:, None]) + self.code_pos[:, step_idx : step_idx + 1, :].astype(dt)
            ki = 0
            for blk in self.prelude:
                h = blk(h, kv_buf=kv_bufs[ki], start_pos=cur_pos)
                ki += 1
            e_in = h
            s = mx.zeros_like(e_in)
            for r in range(self.n_loops):
                s = self.inject(mx.concatenate([s, e_in], axis=-1)) + self.loop_emb[r].astype(dt)
                for blk in self.core:
                    s = blk(s, kv_buf=kv_bufs[ki], start_pos=cur_pos)
                    ki += 1
            h = s
            for blk in self.coda:
                h = blk(h, kv_buf=kv_bufs[ki], start_pos=cur_pos)
                ki += 1
            raw_tok = _pick(self.lm_head(self.ln_f(h[:, 0, :])))
            next_tok = mx.where(finished, mx.full((B,), pad_id, dtype=mx.int32), raw_tok)
            seq_list.append(next_tok[:, None])
            finished = mx.logical_or(finished, next_tok == eos_id)
            cur_pos += 1

        seq = mx.concatenate(seq_list, axis=1)
        if seq.shape[1] < max_len:
            pad = mx.full((B, max_len - seq.shape[1]), pad_id, dtype=mx.int32)
            seq = mx.concatenate([seq, pad], axis=1)
        return seq


class MLXSplitJEPASVG(nn.Module):
    """Native MLX engine for Track 1 `Split_JEPA_v2_Spatial64`."""

    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2

    def __init__(
        self,
        vocab_size: int = 44,
        max_len: int = 32,
        in_channels: int = 32,
        grid_h: int = 8,
        grid_w: int = 8,
        patch_size: int = 1,
        d_vis: int = 512,
        n_layer_vis: int = 8,
        n_head_vis: int = 8,
        d_txt: int = 384,
        n_layer_txt: int = 2,
        n_head_txt: int = 6,
        pred_layers: int = 1,
        pred_heads: int = 8,
        d_emit: int = 384,
        n_head_emit: int = 6,
        n_loops: int = 3,
        n_prelude: int = 2,
        n_core: int = 4,
        n_coda: int = 2,
        dtype: mx.Dtype = mx.float16,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.dtype = dtype

        self.enc_vis = MLXVisLatentEncoder(
            in_channels=in_channels,
            grid_h=grid_h,
            grid_w=grid_w,
            patch_size=patch_size,
            d_model=d_vis,
            n_layer=n_layer_vis,
            n_head=n_head_vis,
        )
        self.enc_code = MLXCompactTextEncoder(
            vocab_size=vocab_size,
            max_len=max_len,
            d_txt=d_txt,
            d_out=d_vis,
            n_layer=n_layer_txt,
            n_head=n_head_txt,
        )
        self.pred_fwd = MLXForwardNeuralRenderer(
            d_model=d_vis, n_layer=pred_layers, n_head=pred_heads
        )
        self.emitter = MLXRecurrentDepthSpatial64Emitter(
            vocab_size=vocab_size,
            d_vis=d_vis,
            d_model=d_emit,
            n_head=n_head_emit,
            n_loops=n_loops,
            n_prelude=n_prelude,
            n_core=n_core,
            n_coda=n_coda,
            max_len=max_len,
            n_patches=(grid_h // patch_size) * (grid_w // patch_size),
        )
        _cast_module_dtype(self, dtype)

    def encode_visual(self, x_vis: mx.array) -> Tuple[mx.array, mx.array]:
        return encode_vis_with_patches_mlx(self.enc_vis, x_vis.astype(self.dtype))

    def encode_code(self, tok_ids: mx.array) -> mx.array:
        return self.enc_code(tok_ids.astype(mx.int32), pad_id=self.PAD_ID)

    def predict_forward_latent(
        self, z_before: mx.array, z_code: mx.array
    ) -> Tuple[mx.array, mx.array]:
        """Mode 0: Sub-millisecond latent state transition `pred_fwd(z_before, z_code)`."""
        return self.pred_fwd(z_before.astype(self.dtype), z_code.astype(self.dtype))

    def generate_from_prefix(
        self,
        prefix: mx.array,
        temperature: float = 0.0,
        use_kv_cache: bool = True,
    ) -> mx.array:
        if use_kv_cache:
            return self.emitter.generate_from_prefix_kv(
                prefix,
                max_len=self.max_len,
                temperature=temperature,
                pad_id=self.PAD_ID,
                bos_id=self.BOS_ID,
                eos_id=self.EOS_ID,
            )
        # Full recomputation path (reference)
        B = prefix.shape[0]
        seq = mx.full((B, 1), self.BOS_ID, dtype=mx.int32)
        finished = mx.zeros((B,), dtype=mx.bool_)
        mask_vals = mx.zeros((1, self.vocab_size), dtype=mx.float32)
        mask_vals[:, self.PAD_ID] = -1e9
        mask_vals[:, self.BOS_ID] = -1e9
        for _ in range(self.max_len - 1):
            lg = self.emitter.forward_from_prefix(prefix, seq)[:, -1, :].astype(mx.float32) + mask_vals
            if temperature <= 0.0:
                nxt = mx.argmax(lg, axis=-1).astype(mx.int32)
            else:
                nxt = mx.random.categorical(lg / temperature).astype(mx.int32)
            nxt = mx.where(finished, mx.full((B,), self.PAD_ID, dtype=mx.int32), nxt)
            seq = mx.concatenate([seq, nxt[:, None]], axis=1)
            finished = mx.logical_or(finished, nxt == self.EOS_ID)
            mx.eval(finished)
            if bool(mx.all(finished).item()):
                break
        if seq.shape[1] < self.max_len:
            pad = mx.full((B, self.max_len - seq.shape[1]), self.PAD_ID, dtype=mx.int32)
            seq = mx.concatenate([seq, pad], axis=1)
        return seq

    def generate_greedy(
        self, lat_before: mx.array, lat_target: mx.array, use_kv_cache: bool = True
    ) -> mx.array:
        zb, pb = self.encode_visual(lat_before)
        zt, pt = self.encode_visual(lat_target)
        prefix = self.emitter.build_prefix(zb, zt, pb, pt)
        return self.generate_from_prefix(prefix, temperature=0.0, use_kv_cache=use_kv_cache)

    def score_candidates_mode0(
        self, z_before: mx.array, z_target: mx.array, cands: mx.array
    ) -> Tuple[mx.array, mx.array, mx.array]:
        """Score `[N, K, L]` candidate DSL sequences in Mode 0 latent space.

        Returns `(dist_l2 [N, K], cos_sim [N, K], z_after_hat [N, K, D])`.
        """
        N, K, L = cands.shape
        D = z_before.shape[-1]
        zb_rep = mx.broadcast_to(z_before[:, None, :], (N, K, D)).reshape(N * K, D)
        zt_rep = mx.broadcast_to(z_target[:, None, :], (N, K, D)).reshape(N * K, D)
        z_cand = self.encode_code(cands.reshape(N * K, L))
        za_hat, _ = self.predict_forward_latent(zb_rep, z_cand)
        za_f = za_hat.astype(mx.float32)
        zt_f = zt_rep.astype(mx.float32)
        dist = mx.sqrt(mx.sum((za_f - zt_f) ** 2, axis=-1)).reshape(N, K)
        num = mx.sum(za_f * zt_f, axis=-1)
        den = mx.maximum(mx.sqrt(mx.sum(za_f * za_f, axis=-1)) * mx.sqrt(mx.sum(zt_f * zt_f, axis=-1)), 1e-8)
        cos = (num / den).reshape(N, K)
        return dist, cos, za_hat.reshape(N, K, D)

    def latent_space_search(
        self,
        lat_before: mx.array,
        lat_target: mx.array,
        k_samples: int = 8,
        temperature: float = 0.7,
        include_greedy: bool = True,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        """Mode-0 K-candidate latent reranking anchored at k=0 greedy."""
        N = lat_before.shape[0]
        zb, pb = self.encode_visual(lat_before)
        zt, pt = self.encode_visual(lat_target)
        prefix = self.emitter.build_prefix(zb, zt, pb, pt)

        if include_greedy:
            greedy = self.generate_from_prefix(prefix, temperature=0.0)[:, None, :]
            k_rem = k_samples - 1
            if k_rem > 0:
                P, D = prefix.shape[1], prefix.shape[2]
                pref_rep = mx.broadcast_to(prefix[:, None, :, :], (N, k_rem, P, D)).reshape(N * k_rem, P, D)
                sampled = self.generate_from_prefix(pref_rep, temperature=temperature).reshape(N, k_rem, -1)
                cands = mx.concatenate([greedy, sampled], axis=1)
            else:
                cands = greedy
        else:
            P, D = prefix.shape[1], prefix.shape[2]
            pref_rep = mx.broadcast_to(prefix[:, None, :, :], (N, k_samples, P, D)).reshape(N * k_samples, P, D)
            cands = self.generate_from_prefix(pref_rep, temperature=temperature).reshape(N, k_samples, -1)

        dist, _, _ = self.score_candidates_mode0(zb, zt, cands)
        best_k = mx.argmin(dist, axis=-1)
        best_ids = cands[mx.arange(N), best_k]
        return best_ids, cands, dist

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, torch.Tensor],
        dtype: mx.Dtype = mx.float16,
        cfg_overrides: Optional[Dict[str, Any]] = None,
    ) -> "MLXSplitJEPASVG":
        cfg = infer_svg_jepa_config(state_dict)
        if cfg_overrides:
            cfg.update(cfg_overrides)
        model = cls(dtype=dtype, **cfg)
        np_dtype = np.float16 if dtype == mx.float16 else np.float32
        weights = convert_svg_jepa_state_dict(state_dict, dtype=np_dtype)
        model.load_weights([(k, mx.array(v)) for k, v in weights.items()], strict=True)
        mx.eval(model.parameters())
        return model

    @classmethod
    def from_pt(
        cls,
        pt_path: Union[str, pathlib.Path],
        dtype: mx.Dtype = mx.float16,
        cfg_overrides: Optional[Dict[str, Any]] = None,
    ) -> Tuple["MLXSplitJEPASVG", Dict[str, Any]]:
        ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            sd = ckpt["state_dict"]
            meta = dict(ckpt.get("meta", {}))
        else:
            sd = ckpt
            meta = {}
        model = cls.from_state_dict(sd, dtype=dtype, cfg_overrides=cfg_overrides)
        return model, meta

    @classmethod
    def from_pytorch_model(
        cls, pt_model: torch.nn.Module, dtype: mx.Dtype = mx.float32
    ) -> "MLXSplitJEPASVG":
        cfg = infer_svg_jepa_config(pt_model.state_dict())
        cfg["n_head_vis"] = pt_model.enc_vis.blocks[0].attn.num_heads
        cfg["n_head_txt"] = pt_model.enc_code.blocks[0].attn.num_heads
        cfg["pred_heads"] = pt_model.pred_fwd.blocks[0].n_head
        cfg["n_head_emit"] = pt_model.emitter.prelude[0].n_head
        return cls.from_state_dict(pt_model.state_dict(), dtype=dtype, cfg_overrides=cfg)


# ============================================================================
# 3. Task 2: Real WebSight Visual-Code Split-JEPA (`RealWebSplitJEPA`)
# ============================================================================
def _sample_next_ascii_token_mlx(
    logits: mx.array, temperature: float = 0.0, top_p: float = 1.0
) -> mx.array:
    """Strictly sample or argmax over printable ASCII bytes `[32..126]`."""
    B, V = logits.shape
    lg = logits.astype(mx.float32)
    ids = mx.arange(V)[None, :]
    valid = mx.logical_and(ids >= 32, ids <= 126)
    masked = mx.where(valid, lg, mx.array(-mx.inf, dtype=mx.float32))
    if temperature <= 0.0:
        return mx.argmax(masked, axis=-1, keepdims=True).astype(mx.int32)

    scaled = masked / float(temperature)
    if 0.0 < top_p < 1.0:
        # Sort descending on CPU/numpy for exact nucleus cutoff (vocab=128 is tiny)
        arr = np.asarray(scaled)
        out_ids = np.empty((B, 1), dtype=np.int32)
        for b in range(B):
            row = arr[b]
            order = np.argsort(-row)
            s_lg = row[order]
            finite = np.isfinite(s_lg)
            s_max = np.max(s_lg[finite])
            ex = np.where(finite, np.exp(s_lg - s_max), 0.0)
            probs = ex / np.sum(ex)
            cdf = np.cumsum(probs)
            keep = np.ones_like(probs, dtype=bool)
            keep[1:] = cdf[:-1] <= top_p
            p_filt = np.where(keep, probs, 0.0)
            p_filt /= np.sum(p_filt)
            pick = int(np.random.choice(len(order), p=p_filt))
            out_ids[b, 0] = int(order[pick])
        return mx.array(out_ids, dtype=mx.int32)

    return mx.random.categorical(scaled)[:, None].astype(mx.int32)


class MLXRecurrentDepthCodeEmitter(nn.Module):
    """Exact MLX port of Track 2 `RecurrentDepthCodeEmitter` (16L, R=3)."""

    VOCAB_SIZE = 128
    BOS_ID = 1
    VIS_PREFIX_LEN = 65

    def __init__(
        self,
        max_len: int = 512,
        d_model: int = 512,
        n_head: int = 8,
        n_loops: int = 3,
        n_prelude: int = 2,
        n_core: int = 4,
        n_coda: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.max_len = max_len
        self.n_loops = n_loops
        self.n_prelude = n_prelude
        self.n_core = n_core
        self.n_coda = n_coda

        self.vis_proj = nn.Linear(d_model, d_model)
        self.vis_pos = mx.random.normal((1, self.VIS_PREFIX_LEN, d_model)) * 0.02
        self.z_vis_loop_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.z_vis_loop_lin = nn.Linear(d_model, d_model)
        self.tok = nn.Embedding(self.VOCAB_SIZE, d_model)
        self.code_pos = mx.random.normal((1, max_len + 8, d_model)) * 0.02

        self.prelude = [MLXFastTransformerBlock(d_model, n_head) for _ in range(n_prelude)]
        self.core = [MLXFastTransformerBlock(d_model, n_head) for _ in range(n_core)]
        self.coda = [MLXFastTransformerBlock(d_model, n_head) for _ in range(n_coda)]
        self.inject = nn.Linear(2 * d_model, d_model)
        self.loop_emb = mx.random.normal((n_loops, 1, 1, d_model)) * 0.02

        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.head = nn.Linear(d_model, self.VOCAB_SIZE, bias=False)

    def _z_vis_cond(self, z_vis: mx.array) -> mx.array:
        return self.z_vis_loop_lin(self.z_vis_loop_ln(z_vis))[:, None, :]

    def forward_logits(
        self, z_vis: mx.array, patches: mx.array, code_ids: mx.array
    ) -> Tuple[mx.array, mx.array]:
        B, L = code_ids.shape
        dt = z_vis.dtype
        vis_toks = mx.concatenate([z_vis[:, None, :], patches], axis=1)
        vis_prefix = self.vis_proj(vis_toks) + self.vis_pos.astype(dt)
        z_cond = self._z_vis_cond(z_vis)

        bos = mx.full((B, 1), self.BOS_ID, dtype=mx.int32)
        dec_in = mx.concatenate([bos, code_ids[:, :-1].astype(mx.int32)], axis=1)
        code_emb = self.tok(dec_in) + self.code_pos[:, :L, :].astype(dt)
        h = mx.concatenate([vis_prefix, code_emb], axis=1)

        for blk in self.prelude:
            h = blk(h, is_causal=True)
        e_in = h
        s = mx.zeros_like(e_in)
        for r in range(self.n_loops):
            s = self.inject(mx.concatenate([s, e_in], axis=-1)) + self.loop_emb[r].astype(dt) + z_cond
            for blk in self.core:
                s = blk(s, is_causal=True)
        h = s
        for blk in self.coda:
            h = blk(h, is_causal=True)

        h_code = self.ln_f(h[:, self.VIS_PREFIX_LEN :])
        return self.head(h_code), h_code

    def generate(
        self,
        z_vis: mx.array,
        patches: mx.array,
        max_len: Optional[int] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> mx.array:
        """Exact pre-allocated KV-cached 16L recurrent-depth HTML/Tailwind generation."""
        L = max_len or self.max_len
        B = z_vis.shape[0]
        dt = z_vis.dtype
        vis_toks = mx.concatenate([z_vis[:, None, :], patches], axis=1)
        vis_prefix = self.vis_proj(vis_toks) + self.vis_pos.astype(dt)
        z_cond = self._z_vis_cond(z_vis)

        n_eff = self.n_prelude + self.n_loops * self.n_core + self.n_coda
        P0 = self.VIS_PREFIX_LEN + 1  # 65 visual + 1 BOS
        kv_bufs = _alloc_mlx_kv_buffers(
            n_eff, B, self.n_head, self.VIS_PREFIX_LEN + L + 2, self.d_model // self.n_head, dt
        )

        bos = mx.full((B, 1), self.BOS_ID, dtype=mx.int32)
        h = mx.concatenate([vis_prefix, self.tok(bos) + self.code_pos[:, 0:1, :].astype(dt)], axis=1)

        ki = 0
        for blk in self.prelude:
            h = blk(h, kv_buf=kv_bufs[ki], start_pos=0)
            ki += 1
        e_in = h
        s = mx.zeros_like(e_in)
        for r in range(self.n_loops):
            s = self.inject(mx.concatenate([s, e_in], axis=-1)) + self.loop_emb[r].astype(dt) + z_cond
            for blk in self.core:
                s = blk(s, kv_buf=kv_bufs[ki], start_pos=0)
                ki += 1
        h = s
        for blk in self.coda:
            h = blk(h, kv_buf=kv_bufs[ki], start_pos=0)
            ki += 1

        tok = _sample_next_ascii_token_mlx(self.head(self.ln_f(h[:, -1, :])), temperature, top_p)
        out = [tok]
        cur_pos = P0

        for t in range(1, L):
            h = self.tok(tok) + self.code_pos[:, t : t + 1, :].astype(dt)
            ki = 0
            for blk in self.prelude:
                h = blk(h, kv_buf=kv_bufs[ki], start_pos=cur_pos)
                ki += 1
            e_in = h
            s = mx.zeros_like(e_in)
            for r in range(self.n_loops):
                s = self.inject(mx.concatenate([s, e_in], axis=-1)) + self.loop_emb[r].astype(dt) + z_cond
                for blk in self.core:
                    s = blk(s, kv_buf=kv_bufs[ki], start_pos=cur_pos)
                    ki += 1
            h = s
            for blk in self.coda:
                h = blk(h, kv_buf=kv_bufs[ki], start_pos=cur_pos)
                ki += 1
            tok = _sample_next_ascii_token_mlx(self.head(self.ln_f(h[:, -1, :])), temperature, top_p)
            out.append(tok)
            cur_pos += 1
            # Periodic eval keeps the Metal command graph compact during 512-byte rollouts
            if (t & 15) == 0:
                mx.eval(tok)

        res = mx.concatenate(out, axis=1)
        mx.eval(res)
        return res


class MLXRealWebSplitJEPA(nn.Module):
    """Native MLX engine for Track 2 `RealWebSplitJEPA` (Spatial-64 + 16L + Mode 0 scorer)."""

    VOCAB_SIZE = 128
    PAD_ID = 0
    BOS_ID = 1

    def __init__(
        self,
        max_len: int = 512,
        d_model: int = 512,
        n_head: int = 8,
        n_layer_vis: int = 8,
        d_txt: int = 384,
        n_layer_txt: int = 6,
        n_head_txt: int = 6,
        n_loops: int = 3,
        n_prelude: int = 2,
        n_core: int = 4,
        n_coda: int = 2,
        dtype: mx.Dtype = mx.float16,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.d_model = d_model
        self.dtype = dtype

        self.enc_vis = MLXVisLatentEncoder(
            in_channels=32,
            grid_h=8,
            grid_w=8,
            patch_size=1,
            d_model=d_model,
            n_layer=n_layer_vis,
            n_head=n_head,
        )
        self.enc_code = MLXCompactTextEncoder(
            vocab_size=self.VOCAB_SIZE,
            max_len=max_len,
            d_txt=d_txt,
            d_out=d_model,
            n_layer=n_layer_txt,
            n_head=n_head_txt,
        )
        self.emitter = MLXRecurrentDepthCodeEmitter(
            max_len=max_len,
            d_model=d_model,
            n_head=n_head,
            n_loops=n_loops,
            n_prelude=n_prelude,
            n_core=n_core,
            n_coda=n_coda,
        )
        _cast_module_dtype(self, dtype)

    def encode_visual(self, x_vis: mx.array) -> Tuple[mx.array, mx.array]:
        return encode_vis_with_patches_mlx(self.enc_vis, x_vis.astype(self.dtype))

    def encode_code(self, code_ids: mx.array) -> mx.array:
        return self.enc_code(code_ids.astype(mx.int32), pad_id=self.PAD_ID)

    def forward_logits(self, x_vis: mx.array, code_ids: mx.array) -> mx.array:
        z_vis, patches = self.encode_visual(x_vis)
        logits, _ = self.emitter.forward_logits(z_vis, patches, code_ids)
        return logits

    def generate(
        self,
        x_vis: mx.array,
        max_len: Optional[int] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> mx.array:
        z_vis, patches = self.encode_visual(x_vis)
        return self.emitter.generate(
            z_vis, patches, max_len=max_len or self.max_len, temperature=temperature, top_p=top_p
        )

    def score_candidates_mode0(
        self,
        z_vis: mx.array,
        cands_ids: mx.array,
        syntax_fn: Optional[Callable[[str], float]] = None,
        decode_fn: Optional[Callable[[np.ndarray], str]] = None,
        syntax_weight: float = 0.25,
        greedy_anchor_margin: float = 0.025,
    ) -> Dict[str, Any]:
        """Zero-browser Mode 0 latent cosine scorer (+ optional HTML/Tailwind syntax score)."""
        B, K, L = cands_ids.shape
        D = z_vis.shape[-1]
        z_cand = self.encode_code(cands_ids.reshape(B * K, L))  # [B*K, D]
        z_vis_rep = mx.broadcast_to(z_vis[:, None, :], (B, K, D)).reshape(B * K, D)

        v_f = z_vis_rep.astype(mx.float32)
        c_f = z_cand.astype(mx.float32)
        v_norm = mx.maximum(mx.sqrt(mx.sum(v_f * v_f, axis=-1)), 1e-8)
        c_norm = mx.maximum(mx.sqrt(mx.sum(c_f * c_f, axis=-1)), 1e-8)
        vis_cos = (mx.sum(v_f * c_f, axis=-1) / (v_norm * c_norm)).reshape(B, K)
        mx.eval(vis_cos)
        vis_cos_np = np.asarray(vis_cos, dtype=np.float32)

        syn_np = np.zeros((B, K), dtype=np.float32)
        cand_strs: List[List[str]] = []
        if syntax_fn is not None and decode_fn is not None:
            cands_np = np.asarray(cands_ids)
            for i in range(B):
                row_strs = []
                for j in range(K):
                    s = decode_fn(cands_np[i, j])
                    row_strs.append(s)
                    syn_np[i, j] = float(syntax_fn(s))
                cand_strs.append(row_strs)

        anchor_bonus = np.zeros((1, K), dtype=np.float32)
        anchor_bonus[0, 0] = greedy_anchor_margin
        joint_np = vis_cos_np + syntax_weight * syn_np + anchor_bonus
        best_idx = np.argmax(joint_np, axis=-1)
        return {
            "vis_cos": vis_cos_np,
            "syn_scores": syn_np,
            "joint_scores": joint_np,
            "best_idx": best_idx,
            "cand_strs": cand_strs,
        }

    def generate_anchored_best_of_k(
        self,
        x_vis: mx.array,
        greedy_ids: Optional[mx.array] = None,
        k: int = 8,
        max_len: Optional[int] = None,
        temperature: float = 0.65,
        top_p: float = 0.92,
        syntax_fn: Optional[Callable[[str], float]] = None,
        decode_fn: Optional[Callable[[np.ndarray], str]] = None,
        syntax_weight: float = 0.25,
        greedy_anchor_margin: float = 0.025,
    ) -> Dict[str, Any]:
        """Greedy-Anchored Best-of-K (`k=0` Greedy + `k=1..K-1` sampled) with Mode 0 latent reranking."""
        L = max_len or self.max_len
        B = x_vis.shape[0]
        z_vis, patches = self.encode_visual(x_vis)
        if greedy_ids is None:
            greedy_ids = self.emitter.generate(z_vis, patches, max_len=L, temperature=0.0)
        k_samp = max(k - 1, 0)
        if k_samp > 0:
            z_rep = mx.repeat(z_vis, k_samp, axis=0)
            p_rep = mx.repeat(patches, k_samp, axis=0)
            samp_flat = self.emitter.generate(z_rep, p_rep, max_len=L, temperature=temperature, top_p=top_p)
            samp = samp_flat.reshape(B, k_samp, L)
            cands = mx.concatenate([greedy_ids[:, None, :], samp], axis=1)
        else:
            cands = greedy_ids[:, None, :]

        t_score0 = time.perf_counter()
        scored = self.score_candidates_mode0(
            z_vis,
            cands,
            syntax_fn=syntax_fn,
            decode_fn=decode_fn,
            syntax_weight=syntax_weight,
            greedy_anchor_margin=greedy_anchor_margin,
        )
        scored["rerank_ms"] = (time.perf_counter() - t_score0) * 1000.0
        cands_np = np.asarray(cands)
        scored["cands_ids"] = cands_np
        scored["best_ids"] = np.stack([cands_np[i, int(scored["best_idx"][i])] for i in range(B)], axis=0)
        return scored

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, torch.Tensor],
        dtype: mx.Dtype = mx.float16,
        cfg_overrides: Optional[Dict[str, Any]] = None,
    ) -> "MLXRealWebSplitJEPA":
        cfg = infer_websight_jepa_config(state_dict)
        if cfg_overrides:
            cfg.update(cfg_overrides)
        model = cls(dtype=dtype, **cfg)
        np_dtype = np.float16 if dtype == mx.float16 else np.float32
        weights = convert_websight_jepa_state_dict(state_dict, dtype=np_dtype)
        model.load_weights([(k, mx.array(v)) for k, v in weights.items()], strict=True)
        mx.eval(model.parameters())
        return model

    @classmethod
    def from_pt(
        cls,
        pt_path: Union[str, pathlib.Path],
        dtype: mx.Dtype = mx.float16,
        cfg_overrides: Optional[Dict[str, Any]] = None,
    ) -> Tuple["MLXRealWebSplitJEPA", Dict[str, Any]]:
        ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=True)
        meta: Dict[str, Any] = {}
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            sd = ckpt["state_dict"]
            meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
            model_cfg = dict(ckpt.get("model_cfg", {}))
            allowed = {
                "d_model", "n_head", "n_layer_vis", "d_txt", "n_layer_txt",
                "n_head_txt", "n_loops", "n_prelude", "n_core", "n_coda",
            }
            ov = {k: v for k, v in model_cfg.items() if k in allowed}
            if "max_bytes" in ckpt:
                ov["max_len"] = int(ckpt["max_bytes"])
            if cfg_overrides:
                ov.update(cfg_overrides)
        else:
            sd = ckpt
            ov = dict(cfg_overrides or {})
        model = cls.from_state_dict(sd, dtype=dtype, cfg_overrides=ov)
        return model, meta

    @classmethod
    def from_pytorch_model(
        cls, pt_model: torch.nn.Module, dtype: mx.Dtype = mx.float32
    ) -> "MLXRealWebSplitJEPA":
        cfg = infer_websight_jepa_config(pt_model.state_dict())
        cfg["n_head"] = pt_model.emitter.prelude[0].n_head
        cfg["n_head_txt"] = pt_model.enc_code.blocks[0].attn.num_heads
        return cls.from_state_dict(pt_model.state_dict(), dtype=dtype, cfg_overrides=cfg)


# ============================================================================
# 4. Task 3: Executable Python Adaptive 20L->8L Par4 & Lossless SpecVerify
# ============================================================================
class MLXPar4Adapter(nn.Module):
    """Single lookahead residual adapter matching `Par4LookaheadDraftHead.adapters[i]`."""

    def __init__(self, d_model: int = 512, d_mid: int = 256) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_model, eps=1e-5)
        self.fc1 = nn.Linear(d_model, d_mid)
        self.fc2 = nn.Linear(d_mid, d_model)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu_approx(self.fc1(self.ln(x))))


class MLXPar4LookaheadDraftHead(nn.Module):
    """Exact MLX port of Track 3 `Par4LookaheadDraftHead`."""

    def __init__(
        self, d_model: int = 512, vocab_size: int = 98, d_mid: int = 256, n_extra: int = 3
    ) -> None:
        super().__init__()
        self.n_extra = n_extra
        self.in_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.adapters = [MLXPar4Adapter(d_model, d_mid) for _ in range(n_extra)]
        self.ln_out = nn.LayerNorm(d_model, eps=1e-5)
        self.out_head = nn.Linear(d_model, vocab_size, bias=False)

    def __call__(self, h_t: mx.array, e0: mx.array) -> mx.array:
        ctx = self.in_proj(mx.concatenate([h_t, e0], axis=-1))
        outs = [self.ln_out(h_t + ad(ctx)) for ad in self.adapters]
        return self.out_head(mx.stack(outs, axis=-2))  # [..., 3, V]


class MLXAdaptivePar4CodeJEPA(nn.Module):
    """Native MLX engine for Track 3 `AdaptiveDepthPar4CodeJEPA`.

    Supports:
      - `generate_adaptive_1tok_kv`:      exact 1-tok greedy reference (20L -> 8L)
      - `generate_adaptive_par4_raw_kv`:  raw parallel 4-tok block emission (20L -> 8L)
      - `generate_adaptive_par4_spec_kv`: exact lossless 4-tok speculative verification
                                          with single batched 8L verify + O(1) KV rollback!
    """

    VOCAB_SIZE = 98
    NEWLINE_ID = 95
    PAD_ID = 96
    MASK_ID = 97
    BLK = 4

    def __init__(
        self,
        d_model: int = 512,
        n_head: int = 8,
        d_ff: int = 2048,
        max_loops: int = 4,
        n_prelude: int = 2,
        n_core: int = 4,
        n_coda: int = 2,
        pos_len: int = 480,
        vocab_size: int = 98,
        par4_d_mid: int = 256,
        par4_n_extra: int = 3,
        prompt_len: int = 384,
        dtype: mx.Dtype = mx.float16,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.d_ff = d_ff
        self.max_loops = max_loops
        self.n_prelude = n_prelude
        self.n_core = n_core
        self.n_coda = n_coda
        self.vocab_size = vocab_size
        self.prompt_len = prompt_len
        self.dtype = dtype

        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = mx.random.normal((1, pos_len, d_model)) * 0.02
        self.prelude = [MLXFastTransformerBlock(d_model, n_head, d_ff=d_ff) for _ in range(n_prelude)]
        self.core = [MLXFastTransformerBlock(d_model, n_head, d_ff=d_ff) for _ in range(n_core)]
        self.coda = [MLXFastTransformerBlock(d_model, n_head, d_ff=d_ff) for _ in range(n_coda)]
        self.inject = nn.Linear(2 * d_model, d_model)
        self.loop_emb = mx.random.normal((max_loops, 1, 1, d_model)) * 0.02
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.par4_draft = MLXPar4LookaheadDraftHead(
            d_model=d_model, vocab_size=vocab_size, d_mid=par4_d_mid, n_extra=par4_n_extra
        )
        _cast_module_dtype(self, dtype)

    def forward_with_depth(self, x: mx.array, n_loops: int) -> Tuple[mx.array, mx.array]:
        L = x.shape[1]
        dt = self.dtype
        h = self.tok(x.astype(mx.int32)) + self.pos[:, :L, :].astype(dt)
        for blk in self.prelude:
            h = blk(h, is_causal=True)
        e_in = h
        s = mx.zeros_like(e_in)
        for r in range(n_loops):
            s = self.inject(mx.concatenate([s, e_in], axis=-1)) + self.loop_emb[r].astype(dt)
            for blk in self.core:
                s = blk(s, is_causal=True)
        h = s
        for blk in self.coda:
            h = blk(h, is_causal=True)
        h = self.ln_f(h)
        return self.head(h), h

    def _prefill_20l_to_8l_kv(
        self,
        prefix: mx.array,
        max_new: int,
        prefill_loops: int = 4,
        decode_loops: int = 1,
    ) -> Tuple[mx.array, List[Tuple[mx.array, mx.array]], List[int]]:
        """Run 20L (R=4) prefill ONCE and populate the 8L active pre-allocated KV buffers."""
        B, L0 = prefix.shape
        dt = self.dtype
        max_len = L0 + max_new + 16
        n_active = self.n_prelude + self.n_core * decode_loops + self.n_coda
        kv_bufs = _alloc_mlx_kv_buffers(
            n_active, B, self.n_head, max_len, self.d_model // self.n_head, dt
        )
        active_loop_ids = list(range(prefill_loops - decode_loops, prefill_loops))
        active_loop_set = {rid: idx for idx, rid in enumerate(active_loop_ids)}

        h = self.tok(prefix.astype(mx.int32)) + self.pos[:, :L0, :].astype(dt)
        for li, blk in enumerate(self.prelude):
            h = blk(h, kv_buf=kv_bufs[li], start_pos=0)
        e_in = h
        s = mx.zeros_like(e_in)
        for r in range(prefill_loops):
            s = self.inject(mx.concatenate([s, e_in], axis=-1)) + self.loop_emb[r].astype(dt)
            if r in active_loop_set:
                ri = active_loop_set[r]
                base = self.n_prelude + self.n_core * ri
                for li, blk in enumerate(self.core):
                    s = blk(s, kv_buf=kv_bufs[base + li], start_pos=0)
            else:
                for blk in self.core:
                    s = blk(s, is_causal=True)
        h = s
        coda_base = self.n_prelude + self.n_core * decode_loops
        for li, blk in enumerate(self.coda):
            h = blk(h, kv_buf=kv_bufs[coda_base + li], start_pos=0)
        h_last = self.ln_f(h[:, -1, :])  # [B, D]
        return h_last, kv_bufs, active_loop_ids

    def _decode_8l_step(
        self,
        toks: mx.array,
        kv_bufs: List[Tuple[mx.array, mx.array]],
        start_pos: int,
        active_loop_ids: List[int],
    ) -> Tuple[mx.array, mx.array]:
        """Run `T` tokens (`T=1` or `T=4`) through the exact 8L decode trunk with KV cache."""
        _, T = toks.shape
        dt = self.dtype
        h = self.tok(toks.astype(mx.int32)) + self.pos[:, start_pos : start_pos + T, :].astype(dt)
        # Metal SDPA `mask="causal"` is exact bottom-right aligned for rectangular [T, start_pos+T]
        mask_arg: Optional[str] = "causal" if T > 1 else None

        ki = 0
        for blk in self.prelude:
            h = blk(h, attn_mask=mask_arg, kv_buf=kv_bufs[ki], start_pos=start_pos)
            ki += 1
        e_in = h
        s = mx.zeros_like(e_in)
        for r_id in active_loop_ids:
            s = self.inject(mx.concatenate([s, e_in], axis=-1)) + self.loop_emb[r_id].astype(dt)
            for blk in self.core:
                s = blk(s, attn_mask=mask_arg, kv_buf=kv_bufs[ki], start_pos=start_pos)
                ki += 1
        h = s
        for blk in self.coda:
            h = blk(h, attn_mask=mask_arg, kv_buf=kv_bufs[ki], start_pos=start_pos)
            ki += 1
        h = self.ln_f(h)
        return self.head(h), h

    def generate_adaptive_1tok_kv(
        self,
        prefix: mx.array,
        n_new: int = 64,
        prefill_loops: int = 4,
        decode_loops: int = 1,
    ) -> mx.array:
        """Exact 1-token greedy reference output of the 20L->8L Adaptive trunk."""
        L0 = prefix.shape[1]
        h_last, kv_bufs, active_loop_ids = self._prefill_20l_to_8l_kv(
            prefix, n_new, prefill_loops=prefill_loops, decode_loops=decode_loops
        )
        cur_tok = mx.argmax(self.head(h_last), axis=-1).astype(mx.int32)  # [B]
        generated = [cur_tok]
        kv_len = L0
        for step_i in range(n_new - 1):
            logits, _ = self._decode_8l_step(cur_tok[:, None], kv_bufs, kv_len, active_loop_ids)
            kv_len += 1
            cur_tok = mx.argmax(logits[:, 0, :], axis=-1).astype(mx.int32)
            generated.append(cur_tok)
            if (step_i & 15) == 15:
                mx.eval(cur_tok)
        out = mx.concatenate([prefix.astype(mx.int32), mx.stack(generated, axis=1)], axis=1)
        mx.eval(out)
        return out

    def generate_adaptive_par4_raw_kv(
        self,
        prefix: mx.array,
        n_new: int = 64,
        prefill_loops: int = 4,
        decode_loops: int = 1,
    ) -> mx.array:
        """Arm 3: Raw Adaptive 20L->8L Par4 block emission (4 tokens per 8L step, zero rollback)."""
        assert n_new % self.BLK == 0
        n_blocks = n_new // self.BLK
        L0 = prefix.shape[1]
        h_last, kv_bufs, active_loop_ids = self._prefill_20l_to_8l_kv(
            prefix, n_new, prefill_loops=prefill_loops, decode_loops=decode_loops
        )
        d0 = mx.argmax(self.head(h_last), axis=-1).astype(mx.int32)
        d123 = mx.argmax(self.par4_draft(h_last, self.tok(d0)), axis=-1).astype(mx.int32)
        cur_blk = mx.concatenate([d0[:, None], d123], axis=1)  # [B, 4]
        out_blocks = [prefix.astype(mx.int32), cur_blk]
        kv_len = L0
        for _ in range(n_blocks - 1):
            _, h_blk = self._decode_8l_step(cur_blk, kv_bufs, kv_len, active_loop_ids)
            kv_len += self.BLK
            h_last = h_blk[:, -1, :]
            d0 = mx.argmax(self.head(h_last), axis=-1).astype(mx.int32)
            d123 = mx.argmax(self.par4_draft(h_last, self.tok(d0)), axis=-1).astype(mx.int32)
            cur_blk = mx.concatenate([d0[:, None], d123], axis=1)
            out_blocks.append(cur_blk)
        out = mx.concatenate(out_blocks, axis=1)
        mx.eval(out)
        return out

    def generate_adaptive_par4_spec_kv(
        self,
        prefix: mx.array,
        n_new: int = 64,
        prefill_loops: int = 4,
        decode_loops: int = 1,
    ) -> Tuple[mx.array, Dict[str, Any]]:
        """Arm 4: Mathematically 100% lossless Adaptive 20L->8L Par4 Speculative Verification (B=1).

        Drafts `[d_1, d_2, d_3]` alongside exact `cur_tok`, runs ONE batched 8L verification pass
        over `[cur_tok, d_1, d_2, d_3]`, accepts the longest exact greedy prefix + guaranteed exact
        bonus/correction token (1..4 tok/step), and performs O(1) KV-cache rollback (`kv_len += k + 1`).
        """
        assert prefix.shape[0] == 1, "Exact prefix-rollback SpecVerify operates at batch_size=1"
        L0 = prefix.shape[1]

        accepted_full: List[int] = []
        accepted_code: List[int] = []
        pos_matches_full = [0, 0, 0]
        pos_matches_code = [0, 0, 0]
        n_steps_full = 0
        n_steps_code = 0
        hit_pad = False

        h_last, kv_bufs, active_loop_ids = self._prefill_20l_to_8l_kv(
            prefix, n_new, prefill_loops=prefill_loops, decode_loops=decode_loops
        )
        cur_tok = mx.argmax(self.head(h_last), axis=-1).astype(mx.int32)  # [1]
        mx.eval(cur_tok, h_last)
        t0_int = int(cur_tok[0].item())
        generated: List[int] = [t0_int]
        if t0_int == self.PAD_ID:
            hit_pad = True
        kv_len = L0

        while len(generated) < n_new:
            draft = mx.argmax(self.par4_draft(h_last, self.tok(cur_tok)), axis=-1).astype(mx.int32)  # [1, 3]
            cand = mx.concatenate([cur_tok[:, None], draft], axis=1)  # [1, 4]

            ver_logits, ver_h = self._decode_8l_step(cand, kv_bufs, kv_len, active_loop_ids)
            ver_pred = mx.argmax(ver_logits, axis=-1).astype(mx.int32)  # [1, 4]
            mx.eval(draft, ver_pred, ver_h)

            d_list = draft[0].tolist()
            t_list = ver_pred[0].tolist()
            k = 0
            for j in range(3):
                if d_list[j] == t_list[j]:
                    k += 1
                    pos_matches_full[j] += 1
                    if not hit_pad:
                        pos_matches_code[j] += 1
                else:
                    break

            new_toks = d_list[:k] + [t_list[k]]
            generated.extend(new_toks)
            accepted_full.append(k + 1)
            n_steps_full += 1
            if not hit_pad:
                accepted_code.append(k + 1)
                n_steps_code += 1
                if self.PAD_ID in new_toks:
                    hit_pad = True

            # O(1) KV cache rollback! Next write overwrites `kv_len : kv_len + 4`
            kv_len += k + 1
            cur_tok = ver_pred[:, k]
            h_last = ver_h[:, k, :]

        gen_arr = mx.array(generated[:n_new], dtype=mx.int32)[None, :]
        out = mx.concatenate([prefix.astype(mx.int32), gen_arr], axis=1)
        mx.eval(out)
        stats = {
            "n_verify_steps": n_steps_full,
            "mean_accepted_full": float(np.mean(accepted_full)) if accepted_full else 1.0,
            "mean_accepted_code": float(np.mean(accepted_code)) if accepted_code else 1.0,
            "accepted_counts_code": accepted_code,
            "accepted_counts_full": accepted_full,
            "accept_rate_per_pos_full": [m / max(n_steps_full, 1) for m in pos_matches_full],
            "accept_rate_per_pos_code": [m / max(n_steps_code, 1) for m in pos_matches_code],
        }
        return out, stats

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, torch.Tensor],
        dtype: mx.Dtype = mx.float16,
        cfg_overrides: Optional[Dict[str, Any]] = None,
    ) -> "MLXAdaptivePar4CodeJEPA":
        cfg = infer_python_par4_config(state_dict)
        if cfg_overrides:
            cfg.update(cfg_overrides)
        model = cls(dtype=dtype, **cfg)
        np_dtype = np.float16 if dtype == mx.float16 else np.float32
        weights = convert_python_par4_jepa_state_dict(state_dict, dtype=np_dtype)
        model.load_weights([(k, mx.array(v)) for k, v in weights.items()], strict=True)
        mx.eval(model.parameters())
        return model

    @classmethod
    def from_pt(
        cls,
        pt_path: Union[str, pathlib.Path],
        dtype: mx.Dtype = mx.float16,
        cfg_overrides: Optional[Dict[str, Any]] = None,
    ) -> Tuple["MLXAdaptivePar4CodeJEPA", Dict[str, Any]]:
        ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=True)
        meta: Dict[str, Any] = {}
        ov: Dict[str, Any] = {}
        if isinstance(ckpt, dict) and ("state_dict_fp16" in ckpt or "state_dict" in ckpt):
            sd = ckpt.get("state_dict_fp16", ckpt.get("state_dict"))
            meta = dict(ckpt.get("metadata", ckpt.get("meta", {})))
            for k in ("d_model", "n_head", "d_ff", "max_loops", "prompt_len", "vocab_size"):
                if k in meta:
                    ov[k] = int(meta[k])
        else:
            sd = ckpt
        if cfg_overrides:
            ov.update(cfg_overrides)
        model = cls.from_state_dict(sd, dtype=dtype, cfg_overrides=ov)
        return model, meta

    @classmethod
    def from_pytorch_model(
        cls, pt_model: torch.nn.Module, dtype: mx.Dtype = mx.float32
    ) -> "MLXAdaptivePar4CodeJEPA":
        cfg = infer_python_par4_config(pt_model.state_dict())
        cfg["n_head"] = pt_model.n_head
        cfg["prompt_len"] = pt_model.prompt_len
        return cls.from_state_dict(pt_model.state_dict(), dtype=dtype, cfg_overrides=cfg)


# ============================================================================
# 5. Direct PyTorch -> MLX State-Dict Converters, Shape Inference & .npz Export
# ============================================================================
def _count_indexed_submodules(keys: Sequence[str], prefix: str) -> int:
    idxs = set()
    plen = len(prefix)
    for k in keys:
        if k.startswith(prefix):
            rest = k[plen:]
            head = rest.split(".", 1)[0]
            if head.isdigit():
                idxs.add(int(head))
    return (max(idxs) + 1) if idxs else 0


def _infer_n_head(d_model: int) -> int:
    if d_model % 64 == 0:
        return d_model // 64
    for nh in (8, 6, 4, 2, 1):
        if d_model % nh == 0:
            return nh
    return 1


def convert_compact_text_encoder_state_dict(
    state_dict: Mapping[str, torch.Tensor], dtype: Optional[np.dtype] = None
) -> Dict[str, np.ndarray]:
    """Convert a PyTorch `CompactTextEncoder` state_dict to MLX weights."""
    out: Dict[str, np.ndarray] = {}
    for k, v in state_dict.items():
        arr = _to_numpy(v, dtype)
        if convert_transformer_block_key(out, k, arr):
            continue
        out[k] = arr
    return out


def _convert_fast_block_key(out: Dict[str, np.ndarray], key: str, arr: np.ndarray) -> bool:
    """Convert Track 1/2/3 `FastTransformerBlock` / `FastCausalBlock` MLP keys."""
    if ".mlp.0." in key:
        out[key.replace(".mlp.0.", ".mlp.fc1.")] = arr
        return True
    if ".mlp.2." in key:
        out[key.replace(".mlp.2.", ".mlp.fc2.")] = arr
        return True
    if ".mlp.3." in key:
        # Track 2 FastCausalBlock has Dropout at mlp.2 -> second Linear is mlp.3
        out[key.replace(".mlp.3.", ".mlp.fc2.")] = arr
        return True
    return False


def infer_svg_jepa_config(sd: Mapping[str, torch.Tensor]) -> Dict[str, Any]:
    keys = list(sd.keys())
    pe_w = sd["enc_vis.patch_embed.weight"]  # [d_vis, in_ch, p, p]
    d_vis, in_channels, patch_size, _ = [int(x) for x in pe_w.shape]
    n_patches = int(sd["enc_vis.pos_embed"].shape[1]) - 1
    grid = int(round(math.sqrt(n_patches))) * patch_size
    n_layer_vis = _count_indexed_submodules(keys, "enc_vis.blocks.")

    vocab_size, d_txt = [int(x) for x in sd["enc_code.tok_emb.weight"].shape]
    max_len = int(sd["enc_code.pos_embed"].shape[1]) - 1
    n_layer_txt = _count_indexed_submodules(keys, "enc_code.blocks.")

    pred_layers = _count_indexed_submodules(keys, "pred_fwd.blocks.")
    d_emit = int(sd["emitter.tok_emb.weight"].shape[1])
    n_loops = int(sd["emitter.loop_emb"].shape[0])
    n_prelude = _count_indexed_submodules(keys, "emitter.prelude.")
    n_core = _count_indexed_submodules(keys, "emitter.core.")
    n_coda = _count_indexed_submodules(keys, "emitter.coda.")
    return {
        "vocab_size": vocab_size,
        "max_len": max_len,
        "in_channels": in_channels,
        "grid_h": grid,
        "grid_w": grid,
        "patch_size": patch_size,
        "d_vis": d_vis,
        "n_layer_vis": n_layer_vis,
        "n_head_vis": _infer_n_head(d_vis),
        "d_txt": d_txt,
        "n_layer_txt": n_layer_txt,
        "n_head_txt": _infer_n_head(d_txt),
        "pred_layers": pred_layers,
        "pred_heads": _infer_n_head(d_vis),
        "d_emit": d_emit,
        "n_head_emit": _infer_n_head(d_emit),
        "n_loops": n_loops,
        "n_prelude": n_prelude,
        "n_core": n_core,
        "n_coda": n_coda,
    }


def convert_svg_jepa_state_dict(
    state_dict: Mapping[str, torch.Tensor], dtype: Optional[np.dtype] = None
) -> Dict[str, np.ndarray]:
    """Convert PyTorch `Split_JEPA_v2_Spatial64` state_dict -> MLX weights."""
    out: Dict[str, np.ndarray] = {}
    vis_sd: Dict[str, torch.Tensor] = {}
    code_sd: Dict[str, torch.Tensor] = {}

    for k, v in state_dict.items():
        if k.startswith(("bn_proj.", "sigreg.")):
            continue
        if k.startswith("enc_vis."):
            vis_sd[k[len("enc_vis.") :]] = v
        elif k.startswith("enc_code."):
            code_sd[k[len("enc_code.") :]] = v
        elif k.startswith("pred_fwd."):
            arr = _to_numpy(v, dtype)
            if ".delta_head.0." in k:
                out[k.replace(".delta_head.0.", ".delta_head.fc1.")] = arr
            elif ".delta_head.2." in k:
                out[k.replace(".delta_head.2.", ".delta_head.fc2.")] = arr
            elif _convert_fast_block_key(out, k, arr):
                continue
            else:
                out[k] = arr
        elif k.startswith("emitter."):
            arr = _to_numpy(v, dtype)
            if _convert_fast_block_key(out, k, arr):
                continue
            out[k] = arr

    for sk, arr in convert_vis_encoder_state_dict(vis_sd, dtype=dtype).items():
        out[f"enc_vis.{sk}"] = arr
    for sk, arr in convert_compact_text_encoder_state_dict(code_sd, dtype=dtype).items():
        out[f"enc_code.{sk}"] = arr
    return out


def infer_websight_jepa_config(sd: Mapping[str, torch.Tensor]) -> Dict[str, Any]:
    keys = list(sd.keys())
    d_model = int(sd["enc_vis.patch_embed.weight"].shape[0])
    n_layer_vis = _count_indexed_submodules(keys, "enc_vis.blocks.")
    d_txt = int(sd["enc_code.tok_emb.weight"].shape[1])
    max_len = int(sd["enc_code.pos_embed"].shape[1]) - 1
    n_layer_txt = _count_indexed_submodules(keys, "enc_code.blocks.")
    n_loops = int(sd["emitter.loop_emb"].shape[0])
    n_prelude = _count_indexed_submodules(keys, "emitter.prelude.")
    n_core = _count_indexed_submodules(keys, "emitter.core.")
    n_coda = _count_indexed_submodules(keys, "emitter.coda.")
    return {
        "max_len": max_len,
        "d_model": d_model,
        "n_head": _infer_n_head(d_model),
        "n_layer_vis": n_layer_vis,
        "d_txt": d_txt,
        "n_layer_txt": n_layer_txt,
        "n_head_txt": _infer_n_head(d_txt),
        "n_loops": n_loops,
        "n_prelude": n_prelude,
        "n_core": n_core,
        "n_coda": n_coda,
    }


def convert_websight_jepa_state_dict(
    state_dict: Mapping[str, torch.Tensor], dtype: Optional[np.dtype] = None
) -> Dict[str, np.ndarray]:
    """Convert PyTorch `RealWebSplitJEPA` state_dict -> MLX weights."""
    out: Dict[str, np.ndarray] = {}
    vis_sd: Dict[str, torch.Tensor] = {}
    code_sd: Dict[str, torch.Tensor] = {}

    for k, v in state_dict.items():
        if k.startswith(("bn_proj.", "sigreg.", "emitter.jepa_blk_pred.")) or k == "logit_scale":
            continue
        if k.startswith("enc_vis."):
            vis_sd[k[len("enc_vis.") :]] = v
        elif k.startswith("enc_code."):
            code_sd[k[len("enc_code.") :]] = v
        elif k.startswith("emitter."):
            arr = _to_numpy(v, dtype)
            if k.startswith("emitter.z_vis_loop_proj.0."):
                out[k.replace("emitter.z_vis_loop_proj.0.", "emitter.z_vis_loop_ln.")] = arr
            elif k.startswith("emitter.z_vis_loop_proj.1."):
                out[k.replace("emitter.z_vis_loop_proj.1.", "emitter.z_vis_loop_lin.")] = arr
            elif _convert_fast_block_key(out, k, arr):
                continue
            else:
                out[k] = arr

    for sk, arr in convert_vis_encoder_state_dict(vis_sd, dtype=dtype).items():
        out[f"enc_vis.{sk}"] = arr
    for sk, arr in convert_compact_text_encoder_state_dict(code_sd, dtype=dtype).items():
        out[f"enc_code.{sk}"] = arr
    return out


def infer_python_par4_config(sd: Mapping[str, torch.Tensor]) -> Dict[str, Any]:
    keys = list(sd.keys())
    vocab_size, d_model = [int(x) for x in sd["tok.weight"].shape]
    pos_len = int(sd["pos"].shape[1])
    d_ff = int(sd["prelude.0.mlp.0.weight"].shape[0])
    max_loops = int(sd["loop_emb"].shape[0])
    n_prelude = _count_indexed_submodules(keys, "prelude.")
    n_core = _count_indexed_submodules(keys, "core.")
    n_coda = _count_indexed_submodules(keys, "coda.")
    par4_n_extra = _count_indexed_submodules(keys, "par4_draft.adapters.")
    par4_d_mid = int(sd["par4_draft.adapters.0.1.weight"].shape[0])
    return {
        "d_model": d_model,
        "n_head": _infer_n_head(d_model),
        "d_ff": d_ff,
        "max_loops": max_loops,
        "n_prelude": n_prelude,
        "n_core": n_core,
        "n_coda": n_coda,
        "pos_len": pos_len,
        "vocab_size": vocab_size,
        "par4_d_mid": par4_d_mid,
        "par4_n_extra": par4_n_extra,
    }


def convert_python_par4_jepa_state_dict(
    state_dict: Mapping[str, torch.Tensor], dtype: Optional[np.dtype] = None
) -> Dict[str, np.ndarray]:
    """Convert PyTorch `AdaptiveDepthPar4CodeJEPA` state_dict -> MLX weights."""
    out: Dict[str, np.ndarray] = {}
    for k, v in state_dict.items():
        if k.startswith(("jepa_pred.", "sigreg.")):
            continue
        arr = _to_numpy(v, dtype)
        if k.startswith("par4_draft.adapters."):
            # par4_draft.adapters.<i>.<0|1|3>.<weight|bias>
            parts = k.split(".")
            idx, sub_idx, param = parts[2], parts[3], parts[4]
            sub_map = {"0": "ln", "1": "fc1", "3": "fc2"}
            out[f"par4_draft.adapters.{idx}.{sub_map[sub_idx]}.{param}"] = arr
        elif _convert_fast_block_key(out, k, arr):
            continue
        else:
            out[k] = arr
    return out


def export_pt_to_mlx_npz(
    task: str,
    pt_path: Union[str, pathlib.Path],
    out_npz_path: Union[str, pathlib.Path],
    dtype: np.dtype = np.float16,
) -> Tuple[pathlib.Path, int]:
    """Export any Code-JEPA `.pt` checkpoint directly to an MLX-ready `.npz` archive."""
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and ("state_dict_fp16" in ckpt or "state_dict" in ckpt):
        sd = ckpt.get("state_dict_fp16", ckpt.get("state_dict"))
    else:
        sd = ckpt

    converters = {
        "svg": convert_svg_jepa_state_dict,
        "websight": convert_websight_jepa_state_dict,
        "python": convert_python_par4_jepa_state_dict,
    }
    if task not in converters:
        raise ValueError(f"Unknown task={task!r}; expected one of {list(converters)}")
    weights = converters[task](sd, dtype=dtype)
    out_p = pathlib.Path(out_npz_path).with_suffix(".npz")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_p), **weights)
    n_params = sum(int(v.size) for v in weights.values())
    return out_p, n_params


# ============================================================================
# 6. CLI Demo & Side-by-Side PyTorch MPS vs. Native Apple Silicon MLX Benchmark
# ============================================================================
def _get_apple_hardware_info() -> Dict[str, Any]:
    def _sysctl(name: str) -> str:
        try:
            return subprocess.check_output(["sysctl", "-n", name], text=True).strip()
        except Exception:
            return "unknown"

    mem_bytes = _sysctl("hw.memsize")
    mem_gb = round(int(mem_bytes) / (1024 ** 3), 1) if mem_bytes.isdigit() else None
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_brand": _sysctl("machdep.cpu.brand_string"),
        "memory_gb": mem_gb,
        "mlx_device": str(mx.default_device()),
        "torch_version": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
    }


def _time_mlx(fn: Callable[[], Any], warmup: int = 2, iters: int = 5) -> Tuple[float, Any]:
    last = None
    for _ in range(warmup):
        last = fn()
        if isinstance(last, mx.array):
            mx.eval(last)
        elif isinstance(last, tuple) and last and isinstance(last[0], mx.array):
            mx.eval(last[0])
    times_ms: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        last = fn()
        if isinstance(last, mx.array):
            mx.eval(last)
        elif isinstance(last, tuple) and last and isinstance(last[0], mx.array):
            mx.eval(last[0])
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times_ms)), last


def _time_mps(fn: Callable[[], Any], device: torch.device, warmup: int = 2, iters: int = 5) -> Tuple[float, Any]:
    def _sync() -> None:
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()

    last = None
    with torch.no_grad():
        for _ in range(warmup):
            last = fn()
            _sync()
        times_ms: List[float] = []
        for _ in range(iters):
            _sync()
            t0 = time.perf_counter()
            last = fn()
            _sync()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times_ms)), last


def _encode_rgb_with_dcae(rgb_list: List[np.ndarray], device: torch.device) -> np.ndarray:
    """Encode 256x256 uint8 RGB images into `[N, 32, 8, 8]` DC-AE latents (float32)."""
    from diffusers import AutoencoderDC

    dcae_dev = device if device.type in ("cuda", "mps") else torch.device("cpu")
    dcae_dtype = torch.float16 if dcae_dev.type == "cuda" else torch.float32
    dcae = AutoencoderDC.from_pretrained(
        "mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers",
        torch_dtype=dcae_dtype,
        local_files_only=True,
    ).to(dcae_dev).eval()
    imgs = np.stack(rgb_list, axis=0)  # [N, 256, 256, 3]
    with torch.no_grad():
        xb = torch.from_numpy(imgs).to(dcae_dev, dtype=dcae_dtype)
        xb = xb.permute(0, 3, 1, 2) / 127.5 - 1.0
        lat = dcae.encode(xb).latent.float().cpu().numpy()
    del dcae
    return lat


def _benchmark_task1_svg(
    ckpt_path: pathlib.Path,
    dtype_str: str,
    benchmark_mps: bool,
    n_examples: int,
    warmup: int,
    iters: int,
    allow_random_demo: bool,
    export_npz_dir: Optional[pathlib.Path],
) -> Dict[str, Any]:
    from scripts import code_track1_svg_generalization as t1

    print("\n" + "=" * 78)
    print("[Task 1 / SVG] Split_JEPA_v2_Spatial64 — Native Apple Silicon MLX Demo")
    print("=" * 78)

    mx_dtype = mx.float16 if dtype_str == "fp16" else mx.float32
    pt_dtype = torch.float16 if dtype_str == "fp16" else torch.float32
    pt_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    has_ckpt = ckpt_path.exists()
    if not has_ckpt and not allow_random_demo:
        print(f"  [SKIP] Checkpoint not found yet: {ckpt_path}")
        return {"status": "checkpoint_missing", "checkpoint": str(ckpt_path)}

    if has_ckpt:
        mlx_model, meta = MLXSplitJEPASVG.from_pt(ckpt_path, dtype=mx_dtype)
        if export_npz_dir is not None:
            npz_p, n_p = export_pt_to_mlx_npz("svg", ckpt_path, export_npz_dir / "split_jepa_v2_svg_gen_mlx")
            print(f"  Exported MLX .npz -> {npz_p} ({n_p / 1e6:.2f}M params)")
        ckpt_loaded = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        pt_sd = ckpt_loaded["state_dict"] if isinstance(ckpt_loaded, dict) and "state_dict" in ckpt_loaded else ckpt_loaded
        pt_model = t1.Split_JEPA_v2_Spatial64(vocab_size=t1.TOKENIZER.vocab_size)
        pt_model.load_state_dict(pt_sd, strict=True)
    else:
        print(f"  [DEMO] Checkpoint not found ({ckpt_path}); using random weights (--allow-random-demo).")
        meta = {"random_demo": True}
        torch.manual_seed(101)
        pt_model = t1.Split_JEPA_v2_Spatial64(vocab_size=t1.TOKENIZER.vocab_size).eval()
        mlx_model = MLXSplitJEPASVG.from_pytorch_model(pt_model, dtype=mx_dtype)

    # Sample genuine unseen ID, OOD-Count (6 shapes), and OOD-Comp transitions
    rng = random.Random(20261215)
    examples_meta: List[Dict[str, Any]] = []
    specs = [
        ("ID_Unseen", (2, 3, 4), None, False),
        ("OOD_Count_6Shapes", (6,), None, True),
        ("OOD_Comp_HeldOut", (3,), t1.HELD_OUT_COMP_PAIRS[0], False),
        ("OOD_Comp_HeldOut2", (3,), t1.HELD_OUT_COMP_PAIRS[3], False),
    ]
    for i in range(n_examples):
        split_tag, n_ch, forced_pair, ood_cnt = specs[i % len(specs)]
        cb, diff_gt, ca, nb, na = t1.sample_single_edit_transition(
            rng, n_shapes_choices=n_ch, forced_target_pair=forced_pair, ood_count_mode=ood_cnt
        )
        examples_meta.append({
            "split": split_tag,
            "code_before": cb,
            "diff_gt": diff_gt,
            "code_after": ca,
            "n_before": nb,
            "n_after": na,
            "rgb_before": t1.render_svg_code(cb),
            "rgb_after": t1.render_svg_code(ca),
        })

    # Encode rendered 256x256 SVGs via cached DC-AE f32c32
    try:
        all_rgbs = [e["rgb_before"] for e in examples_meta] + [e["rgb_after"] for e in examples_meta]
        all_lats = _encode_rgb_with_dcae(all_rgbs, pt_dev)
        lat_b_np = all_lats[:n_examples]
        lat_a_np = all_lats[n_examples:]
        latent_source = "AutoencoderDC (mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers)"
    except Exception as e:
        print(f"  Warning: DC-AE local encode unavailable ({e}); using deterministic synthetic latents.")
        np_rng = np.random.default_rng(101)
        lat_b_np = np_rng.standard_normal((n_examples, 32, 8, 8)).astype(np.float32) * 0.5
        lat_a_np = np_rng.standard_normal((n_examples, 32, 8, 8)).astype(np.float32) * 0.5
        latent_source = "synthetic_fallback"

    gt_toks_np = np.stack([t1.TOKENIZER.encode(e["diff_gt"]) for e in examples_meta], axis=0)
    lat_b_mx = mx.array(lat_b_np, dtype=mx_dtype)
    lat_a_mx = mx.array(lat_a_np, dtype=mx_dtype)
    gt_toks_mx = mx.array(gt_toks_np, dtype=mx.int32)

    # Benchmark MLX Mode 0 (sub-ms forward latent transition) & Mode 1 (16L greedy emitter)
    zb_mx, pb_mx = mlx_model.encode_visual(lat_b_mx[:1])
    za_mx, pa_mx = mlx_model.encode_visual(lat_a_mx[:1])
    zc_mx = mlx_model.encode_code(gt_toks_mx[:1])
    mx.eval(zb_mx, za_mx, zc_mx)

    mlx_m0_ms, _ = _time_mlx(
        lambda: mlx_model.predict_forward_latent(zb_mx, zc_mx), warmup=warmup, iters=max(iters * 4, 20)
    )
    mlx_m1_kv_ms, _ = _time_mlx(
        lambda: mlx_model.generate_greedy(lat_b_mx[:1], lat_a_mx[:1], use_kv_cache=True),
        warmup=warmup,
        iters=iters,
    )
    mlx_m1_recomp_ms, _ = _time_mlx(
        lambda: mlx_model.generate_greedy(lat_b_mx[:1], lat_a_mx[:1], use_kv_cache=False),
        warmup=warmup,
        iters=iters,
    )

    # Run all concrete unseen examples in MLX
    pred_seq_mx = mlx_model.generate_greedy(lat_b_mx, lat_a_mx, use_kv_cache=True)
    zb_all, _ = mlx_model.encode_visual(lat_b_mx)
    za_all, _ = mlx_model.encode_visual(lat_a_mx)
    dist_gt, cos_gt, _ = mlx_model.score_candidates_mode0(zb_all, za_all, gt_toks_mx[:, None, :])
    dist_pred, cos_pred, _ = mlx_model.score_candidates_mode0(zb_all, za_all, pred_seq_mx[:, None, :])
    mx.eval(pred_seq_mx, dist_gt, cos_gt, dist_pred, cos_pred)

    pred_seq_np = np.asarray(pred_seq_mx)
    sample_records: List[Dict[str, Any]] = []
    n_exact = 0
    n_valid = 0
    tok_counts: List[int] = []
    for i, ex in enumerate(examples_meta):
        pred_diff = t1.TOKENIZER.decode(pred_seq_np[i])
        gt_diff = ex["diff_gt"]
        exact = pred_diff.strip() == gt_diff.strip()
        applied = t1.apply_code_diff_sequence(ex["code_before"], pred_diff)
        valid = applied is not None
        psnr_db = None
        if valid and applied is not None:
            pred_rgb = t1.render_svg_code(applied)
            psnr_db, _ = t1.compute_psnr(pred_rgb, ex["rgb_after"])
            psnr_db = round(float(psnr_db), 2)
        n_exact += int(exact)
        n_valid += int(valid)
        n_gen_toks = int(np.sum((pred_seq_np[i] != t1.TOKENIZER.PAD_ID) & (pred_seq_np[i] != t1.TOKENIZER.BOS_ID)))
        tok_counts.append(max(n_gen_toks, 1))
        rec = {
            "split": ex["split"],
            "gt_diff": gt_diff,
            "mlx_pred_diff": pred_diff,
            "exact_match": exact,
            "valid_dsl": valid,
            "rendered_psnr_db": psnr_db,
            "mode0_l2_gt": round(float(dist_gt[i, 0].item()), 4),
            "mode0_cos_gt": round(float(cos_gt[i, 0].item()), 4),
            "mode0_l2_pred": round(float(dist_pred[i, 0].item()), 4),
            "mode0_cos_pred": round(float(cos_pred[i, 0].item()), 4),
        }
        sample_records.append(rec)
        print(
            f"  [{ex['split']:18s}] exact={exact!s:5s} valid={valid!s:5s} "
            f"cos_gt={rec['mode0_cos_gt']:.3f} | GT: {gt_diff} | MLX: {pred_diff}"
        )

    avg_toks = float(np.mean(tok_counts))
    mlx_tps_kv = avg_toks / (mlx_m1_kv_ms / 1000.0)
    mlx_tps_recomp = avg_toks / (mlx_m1_recomp_ms / 1000.0)

    res: Dict[str, Any] = {
        "status": "ok",
        "checkpoint": str(ckpt_path),
        "checkpoint_loaded": has_ckpt,
        "dtype": dtype_str,
        "latent_source": latent_source,
        "n_examples": n_examples,
        "exact_match_rate": round(n_exact / max(n_examples, 1), 4),
        "valid_dsl_rate": round(n_valid / max(n_examples, 1), 4),
        "avg_tokens_per_diff": round(avg_toks, 2),
        "mlx": {
            "mode0_transition_ms": round(mlx_m0_ms, 3),
            "mode1_16l_greedy_kv_ms": round(mlx_m1_kv_ms, 3),
            "mode1_16l_greedy_kv_tok_s": round(mlx_tps_kv, 1),
            "mode1_16l_greedy_recomp_ms": round(mlx_m1_recomp_ms, 3),
            "mode1_16l_greedy_recomp_tok_s": round(mlx_tps_recomp, 1),
        },
        "examples": sample_records,
    }

    if benchmark_mps:
        pt_model = pt_model.to(device=pt_dev, dtype=pt_dtype).eval()
        lat_b_pt = torch.from_numpy(lat_b_np[:1]).to(device=pt_dev, dtype=pt_dtype)
        lat_a_pt = torch.from_numpy(lat_a_np[:1]).to(device=pt_dev, dtype=pt_dtype)
        gt_toks_pt = torch.from_numpy(gt_toks_np[:1]).to(device=pt_dev, dtype=torch.long)
        with torch.no_grad():
            zb_pt, _ = t1.encode_with_patches(pt_model.enc_vis, lat_b_pt)
            zc_pt = pt_model.enc_code(gt_toks_pt, pad_id=t1.TOKENIZER.PAD_ID)
        mps_m0_ms, _ = _time_mps(
            lambda: pt_model.pred_fwd(zb_pt, zc_pt), pt_dev, warmup=warmup, iters=max(iters * 4, 20)
        )
        mps_m1_ms, pt_pred_seq = _time_mps(
            lambda: pt_model.generate_greedy(lat_b_pt, lat_a_pt), pt_dev, warmup=warmup, iters=iters
        )
        mps_tps = avg_toks / (mps_m1_ms / 1000.0)
        pt_diff_0 = t1.TOKENIZER.decode(pt_pred_seq[0])
        res["pytorch_mps"] = {
            "device": str(pt_dev),
            "mode0_transition_ms": round(mps_m0_ms, 3),
            "mode1_16l_greedy_ms": round(mps_m1_ms, 3),
            "mode1_16l_greedy_tok_s": round(mps_tps, 1),
            "example0_pred_diff": pt_diff_0,
            "example0_matches_mlx": pt_diff_0 == sample_records[0]["mlx_pred_diff"],
        }
        res["speedup_mlx_vs_mps"] = {
            "mode0_x": round(mps_m0_ms / max(mlx_m0_ms, 1e-6), 2),
            "mode1_greedy_kv_x": round(mps_m1_ms / max(mlx_m1_kv_ms, 1e-6), 2),
        }
        print(
            f"  [Timing] Mode 0: MLX {mlx_m0_ms:.3f} ms vs MPS {mps_m0_ms:.3f} ms ({res['speedup_mlx_vs_mps']['mode0_x']}x)"
        )
        print(
            f"  [Timing] Mode 1 16L Greedy: MLX(KV) {mlx_m1_kv_ms:.2f} ms ({mlx_tps_kv:.1f} tok/s) vs "
            f"MPS {mps_m1_ms:.2f} ms ({mps_tps:.1f} tok/s) -> {res['speedup_mlx_vs_mps']['mode1_greedy_kv_x']}x"
        )
    else:
        print(
            f"  [Timing] MLX Mode 0: {mlx_m0_ms:.3f} ms | Mode 1 16L Greedy(KV): {mlx_m1_kv_ms:.2f} ms ({mlx_tps_kv:.1f} tok/s)"
        )
    return res


def _make_synthetic_ui_screenshot(dark: bool, seed: int) -> Tuple[np.ndarray, str]:
    from PIL import Image, ImageDraw

    rng = random.Random(seed)
    bg_hex = "#0f172a" if dark else "#f8fafc"
    card_hex = "#1e293b" if dark else "#ffffff"
    accent = rng.choice(["#3b82f6", "#10b981", "#8b5cf6", "#f59e0b"])
    img = Image.new("RGB", (256, 256), bg_hex)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 255, 36], fill=accent)
    draw.rounded_rectangle([20, 56, 236, 140], radius=8, fill=card_hex, outline=accent, width=2)
    draw.rounded_rectangle([20, 156, 120, 232], radius=8, fill=card_hex, outline="#64748b", width=1)
    draw.rounded_rectangle([136, 156, 236, 232], radius=8, fill=card_hex, outline="#64748b", width=1)
    bg_tw = "bg-slate-900 text-white" if dark else "bg-gray-50 text-gray-900"
    html = (
        f'<body class="{bg_tw} font-sans"><header class="bg-blue-600 text-white p-4">'
        f'<h1 class="text-xl font-bold">Dashboard</h1></header><main class="p-6 grid grid-cols-2 gap-4">'
        f'<div class="rounded-lg shadow p-4">Overview</div></main></body>'
    )
    return np.asarray(img, dtype=np.uint8), html


def _benchmark_task2_websight(
    ckpt_path: pathlib.Path,
    dtype_str: str,
    benchmark_mps: bool,
    n_examples: int,
    warmup: int,
    iters: int,
    allow_random_demo: bool,
    export_npz_dir: Optional[pathlib.Path],
) -> Dict[str, Any]:
    from PIL import Image
    from scripts import code_track2_websight_generalization as t2

    print("\n" + "=" * 78)
    print("[Task 2 / WebSight] RealWebSplitJEPA (16L) — Native Apple Silicon MLX Demo")
    print("=" * 78)

    mx_dtype = mx.float16 if dtype_str == "fp16" else mx.float32
    pt_dtype = torch.float16 if dtype_str == "fp16" else torch.float32
    pt_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    has_ckpt = ckpt_path.exists()
    if not has_ckpt and not allow_random_demo:
        print(f"  [SKIP] Checkpoint not found yet: {ckpt_path}")
        return {"status": "checkpoint_missing", "checkpoint": str(ckpt_path)}

    if has_ckpt:
        mlx_model, meta = MLXRealWebSplitJEPA.from_pt(ckpt_path, dtype=mx_dtype)
        if export_npz_dir is not None:
            npz_p, n_p = export_pt_to_mlx_npz("websight", ckpt_path, export_npz_dir / "split_jepa_websight_16l_mlx")
            print(f"  Exported MLX .npz -> {npz_p} ({n_p / 1e6:.2f}M params)")
        ckpt_loaded = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        pt_sd = ckpt_loaded["state_dict"]
        mcfg = dict(ckpt_loaded.get("model_cfg", {}))
        max_bytes = int(ckpt_loaded.get("max_bytes", mlx_model.max_len))
        pt_model = t2.RealWebSplitJEPA(
            max_len=max_bytes,
            d_model=int(mcfg.get("d_model", mlx_model.d_model)),
            n_head=int(mcfg.get("n_head", mlx_model.emitter.n_head)),
            n_layer_vis=int(mcfg.get("n_layer_vis", len(mlx_model.enc_vis.blocks))),
            d_txt=int(mcfg.get("d_txt", mlx_model.enc_code.d_txt)),
            n_layer_txt=int(mcfg.get("n_layer_txt", len(mlx_model.enc_code.blocks))),
            n_head_txt=int(mcfg.get("n_head_txt", mlx_model.enc_code.blocks[0].attn.n_head)),
            n_loops=int(mcfg.get("n_loops", mlx_model.emitter.n_loops)),
            n_prelude=int(mcfg.get("n_prelude", mlx_model.emitter.n_prelude)),
            n_core=int(mcfg.get("n_core", mlx_model.emitter.n_core)),
            n_coda=int(mcfg.get("n_coda", mlx_model.emitter.n_coda)),
            sigreg_slices=int(mcfg.get("sigreg_slices", 1024)),
        )
        pt_model.load_state_dict(pt_sd, strict=True)
    else:
        print(f"  [DEMO] Checkpoint not found ({ckpt_path}); using random weights (--allow-random-demo).")
        meta = {"random_demo": True}
        max_bytes = 256
        torch.manual_seed(202)
        pt_model = t2.RealWebSplitJEPA(
            max_len=max_bytes, d_model=128, n_head=4, n_layer_vis=2, d_txt=64,
            n_layer_txt=2, n_head_txt=4, n_loops=3, n_prelude=2, n_core=2, n_coda=2, sigreg_slices=32,
        ).eval()
        mlx_model = MLXRealWebSplitJEPA.from_pytorch_model(pt_model, dtype=mx_dtype)

    # Load real exported WebSight showcase PNGs if downloaded alongside the checkpoint
    samples_json = _REPO_ROOT / "artifacts" / "code_track2_websight_samples.json"
    gt_dir = _REPO_ROOT / "artifacts" / "websight_gt_samples"
    sites: List[Dict[str, Any]] = []
    if samples_json.exists() and gt_dir.exists():
        raw_samples = json.loads(samples_json.read_text())
        entries = raw_samples.get("samples", raw_samples) if isinstance(raw_samples, dict) else raw_samples
        if isinstance(entries, list):
            # Interleave ID and OOD Dark-Theme showcase sites so both splits are tested!
            id_entries = [e for e in entries if isinstance(e, dict) and str(e.get("split", "")).lower() == "id"]
            ood_entries = [e for e in entries if isinstance(e, dict) and str(e.get("split", "")).lower() != "id"]
            ordered: List[Dict[str, Any]] = []
            for a, b in zip(id_entries, ood_entries):
                ordered.extend([a, b])
            ordered.extend(id_entries[len(ood_entries) :])
            ordered.extend(ood_entries[len(id_entries) :])
            for item in ordered:
                sid = int(item.get("sample_id", len(sites)))
                png_rel = item.get("gt_png_path") or item.get("gt_png")
                png_p = (_REPO_ROOT / png_rel) if png_rel else (gt_dir / f"site_{sid}.png")
                if png_p.exists():
                    rgb = np.asarray(Image.open(png_p).convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.uint8)
                    gt_html = item.get("gt_html_prefix") or item.get("gt_html") or item.get("html_gt") or ""
                    sites.append({
                        "sample_id": sid,
                        "split": item.get("split", f"site_{sid}"),
                        "gt_html": gt_html,
                        "rgb": rgb,
                        "source": str(png_p.name),
                    })
                if len(sites) >= n_examples:
                    break

    if not sites:
        for i in range(n_examples):
            dark = (i % 2 == 1)
            rgb, html = _make_synthetic_ui_screenshot(dark=dark, seed=300 + i)
            sites.append({
                "sample_id": i,
                "split": "OOD_Dark_Demo" if dark else "ID_Light_Demo",
                "gt_html": html,
                "rgb": rgb,
                "source": "synthetic_ui_fallback",
            })

    try:
        lat_np = _encode_rgb_with_dcae([s["rgb"] for s in sites], pt_dev)
        latent_source = "AutoencoderDC (mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers)"
    except Exception as e:
        print(f"  Warning: DC-AE local encode unavailable ({e}); using deterministic synthetic latents.")
        lat_np = np.random.default_rng(202).standard_normal((len(sites), 32, 8, 8)).astype(np.float32) * 0.5
        latent_source = "synthetic_fallback"

    gen_len = min(max_bytes, mlx_model.max_len)
    lat_mx = mx.array(lat_np, dtype=mx_dtype)

    # Benchmark MLX: (a) 16L KV-cached greedy HTML emission, (b) Mode 0 zero-browser latent scoring (K=8)
    mlx_gen_ms, _ = _time_mlx(
        lambda: mlx_model.generate(lat_mx[:1], max_len=gen_len, temperature=0.0),
        warmup=warmup,
        iters=iters,
    )
    z_vis_1, _ = mlx_model.encode_visual(lat_mx[:1])
    dummy_k8 = mx.array(
        np.stack([t2.encode_html_ascii(sites[0]["gt_html"], gen_len)] * 8, axis=0)[None, :, :],
        dtype=mx.int32,
    )
    mx.eval(z_vis_1, dummy_k8)
    mlx_score_k8_ms, _ = _time_mlx(
        lambda: mlx_model.encode_code(dummy_k8.reshape(8, gen_len)),
        warmup=warmup,
        iters=max(iters * 2, 10),
    )

    # Run concrete examples: 16L Greedy + live Anchored Best-of-8 Mode 0 latent reranking in MLX!
    pred_ids_mx = mlx_model.generate(lat_mx, max_len=gen_len, temperature=0.0)
    mx.random.seed(2026)
    np.random.seed(2026)
    t_b8 = time.perf_counter()
    best8_out = mlx_model.generate_anchored_best_of_k(
        lat_mx,
        greedy_ids=pred_ids_mx,
        k=8,
        max_len=gen_len,
        temperature=0.65,
        top_p=0.92,
        syntax_fn=t2.compute_html_syntax_validity,
        decode_fn=t2.decode_html_ascii,
    )
    best8_total_ms = (time.perf_counter() - t_b8) * 1000.0

    z_vis_all, _ = mlx_model.encode_visual(lat_mx)
    gt_ids_np = np.stack([t2.encode_html_ascii(s["gt_html"], gen_len) for s in sites], axis=0)
    rng_hn = random.Random(42)
    hneg_htmls = [t2.corrupt_html_hard_negative(s["gt_html"], rng_hn)[0] for s in sites]
    hneg_ids_np = np.stack([t2.encode_html_ascii(h, gen_len) for h in hneg_htmls], axis=0)
    cands_3 = mx.stack(
        [pred_ids_mx, mx.array(gt_ids_np, dtype=mx.int32), mx.array(hneg_ids_np, dtype=mx.int32)],
        axis=1,
    )
    score_out = mlx_model.score_candidates_mode0(
        z_vis_all,
        cands_3,
        syntax_fn=t2.compute_html_syntax_validity,
        decode_fn=t2.decode_html_ascii,
    )
    pred_ids_np = np.asarray(pred_ids_mx)
    best8_ids_np = best8_out["best_ids"]
    sample_records: List[Dict[str, Any]] = []
    for i, s in enumerate(sites):
        pred_html = t2.decode_html_ascii(pred_ids_np[i])
        best8_html = t2.decode_html_ascii(best8_ids_np[i])
        metrics_g = t2.score_html_pair(pred_html, s["gt_html"]) if s["gt_html"] else {}
        metrics_b8 = t2.score_html_pair(best8_html, s["gt_html"]) if s["gt_html"] else {}
        sel_k = int(best8_out["best_idx"][i])
        rec = {
            "sample_id": s["sample_id"],
            "split": s["split"],
            "source": s["source"],
            "gt_html_preview": s["gt_html"][:240],
            "mlx_greedy_html_preview": pred_html[:240],
            "mlx_best8_html_preview": best8_html[:240],
            "best8_selected_k": sel_k,
            "best8_cand_vis_cos": [round(float(x), 4) for x in best8_out["vis_cos"][i]],
            "best8_cand_joint_scores": [round(float(x), 4) for x in best8_out["joint_scores"][i]],
            "syntax_validity_greedy": round(float(t2.compute_html_syntax_validity(pred_html)), 4),
            "syntax_validity_best8": round(float(t2.compute_html_syntax_validity(best8_html)), 4),
            "mode0_cos_greedy": round(float(score_out["vis_cos"][i, 0]), 4),
            "mode0_cos_best8": round(float(best8_out["vis_cos"][i, sel_k]), 4),
            "mode0_cos_gt": round(float(score_out["vis_cos"][i, 1]), 4),
            "mode0_cos_hard_neg": round(float(score_out["vis_cos"][i, 2]), 4),
            "gt_beats_hard_neg": bool(score_out["vis_cos"][i, 1] > score_out["vis_cos"][i, 2]),
            "greedy_metrics": {k: round(float(v), 4) for k, v in metrics_g.items()},
            "best8_metrics": {k: round(float(v), 4) for k, v in metrics_b8.items()},
        }
        sample_records.append(rec)
        print(
            f"  [{s['split']:4s} {s['source']:11s}] greedy_f1={rec['greedy_metrics'].get('combined_struct_f1', 0.0):.3f} "
            f"best8_f1={rec['best8_metrics'].get('combined_struct_f1', 0.0):.3f} (k={sel_k}) "
            f"cos(gt/hneg)={rec['mode0_cos_gt']:.3f}/{rec['mode0_cos_hard_neg']:.3f} | {best8_html[:64]!r}"
        )

    mlx_tps = gen_len / (mlx_gen_ms / 1000.0)
    res: Dict[str, Any] = {
        "status": "ok",
        "checkpoint": str(ckpt_path),
        "checkpoint_loaded": has_ckpt,
        "dtype": dtype_str,
        "gen_bytes": gen_len,
        "latent_source": latent_source,
        "n_examples": len(sites),
        "mlx": {
            "emit_16l_greedy_ms": round(mlx_gen_ms, 2),
            "emit_16l_greedy_tok_s": round(mlx_tps, 1),
            "mode0_rerank_k8_ms": round(mlx_score_k8_ms, 3),
            "mode0_rerank_k8_per_site_ms": round(best8_out["rerank_ms"] / max(len(sites), 1), 3),
            "best8_total_batch_ms": round(best8_total_ms, 2),
        },
        "examples": sample_records,
    }

    if benchmark_mps:
        pt_model = pt_model.to(device=pt_dev, dtype=pt_dtype).eval()
        lat_pt = torch.from_numpy(lat_np[:1]).to(device=pt_dev, dtype=pt_dtype)
        dummy_k8_pt = torch.from_numpy(
            np.stack([t2.encode_html_ascii(sites[0]["gt_html"], gen_len)] * 8, axis=0)
        ).to(device=pt_dev, dtype=torch.long)
        mps_gen_ms, pt_ids_0 = _time_mps(
            lambda: pt_model.generate(lat_pt, max_len=gen_len, temperature=0.0),
            pt_dev,
            warmup=warmup,
            iters=iters,
        )
        mps_score_k8_ms, _ = _time_mps(
            lambda: pt_model.encode_code(dummy_k8_pt),
            pt_dev,
            warmup=warmup,
            iters=max(iters * 2, 10),
        )
        mps_tps = gen_len / (mps_gen_ms / 1000.0)
        pt_html_0 = t2.decode_html_ascii(pt_ids_0[0])
        res["pytorch_mps"] = {
            "device": str(pt_dev),
            "emit_16l_greedy_ms": round(mps_gen_ms, 2),
            "emit_16l_greedy_tok_s": round(mps_tps, 1),
            "mode0_rerank_k8_ms": round(mps_score_k8_ms, 3),
            "example0_matches_mlx": pt_html_0 == t2.decode_html_ascii(pred_ids_np[0]),
        }
        res["speedup_mlx_vs_mps"] = {
            "emit_16l_greedy_x": round(mps_gen_ms / max(mlx_gen_ms, 1e-6), 2),
            "mode0_rerank_k8_x": round(mps_score_k8_ms / max(mlx_score_k8_ms, 1e-6), 2),
        }
        print(
            f"  [Timing] 16L Emit ({gen_len}B): MLX {mlx_gen_ms:.2f} ms ({mlx_tps:.1f} tok/s) vs "
            f"MPS {mps_gen_ms:.2f} ms ({mps_tps:.1f} tok/s) -> {res['speedup_mlx_vs_mps']['emit_16l_greedy_x']}x"
        )
        print(
            f"  [Timing] Mode 0 Rerank K=8: MLX {mlx_score_k8_ms:.3f} ms vs "
            f"MPS {mps_score_k8_ms:.3f} ms -> {res['speedup_mlx_vs_mps']['mode0_rerank_k8_x']}x"
        )
    else:
        print(
            f"  [Timing] MLX 16L Emit ({gen_len}B): {mlx_gen_ms:.2f} ms ({mlx_tps:.1f} tok/s) | "
            f"Mode 0 K=8: {mlx_score_k8_ms:.3f} ms"
        )
    return res


def _load_unseen_python_examples(n_examples: int) -> List[Dict[str, Any]]:
    """Collect real unseen MBPP `test` split bugfix tasks + synthetic OOD-length FIX tasks."""
    from scripts import code_track3_python_generalization as t3

    examples: List[Dict[str, Any]] = []
    # 1. Try real official MBPP `test` split (never used in training!)
    try:
        from datasets import load_dataset

        ds_test = list(load_dataset("google-research-datasets/mbpp", "full", split="test"))
        rng = random.Random(2026)
        mbpp_quota = max(1, n_examples - 2) if n_examples >= 4 else max(1, n_examples - 1)
        for row in ds_test:
            if len(examples) >= mbpp_quota:
                break
            code = t3.normalize_python_code(row["code"])
            if not code or not t3.is_printable_ascii(code):
                continue
            if sum(len(l) + 5 for l in code.splitlines()) > t3.PROMPT_LEN_A - 36:
                continue
            tests = [str(t).strip() for t in row["test_list"] if str(t).strip()]
            setup = str(row.get("test_setup_code") or "").strip()
            if not tests:
                continue
            gt_ok, _, _, gt_syn, _, gt_to = t3.verify_mbpp_code(code, tests, setup_code=setup, stop_on_first_fail=True)
            if not (gt_ok and gt_syn and not gt_to):
                continue
            cands = t3.generate_ast_semantic_bugs(code, max_candidates=12)
            rng.shuffle(cands)
            for cand in cands:
                bok, _, _, bsyn, fail_idx, bto = t3.verify_mbpp_code(
                    cand["buggy_code"], tests, setup_code=setup, stop_on_first_fail=True
                )
                if not bsyn or bok or bto or fail_idx < 0:
                    continue
                fmt = t3.format_mbpp_prompt_and_target(
                    cand["buggy_code"], tests[fail_idx], cand["line_num"], cand["gt_line"]
                )
                if fmt is None:
                    continue
                prompt, target, _ = fmt
                examples.append({
                    "kind": "MBPP_TEST_UNSEEN",
                    "task_id": int(row["task_id"]),
                    "bug_kind": cand["bug_kind"],
                    "buggy_code": cand["buggy_code"],
                    "gt_target": target,
                    "test_list": tests,
                    "setup_code": setup,
                    "prompt": prompt,
                })
                break
    except Exception as e:
        print(f"  Warning: could not load local MBPP test split ({e}); using synthetic unseen Python FIX tasks.")

    # 2. Fill remaining slots with unseen OOD-Length & LOFO-OOD synthetic Python FIX tasks
    rng_s = random.Random(9999)
    synth_specs = [(4, True), (5, False), (0, False), (1, False)]
    si = 0
    while len(examples) < n_examples:
        fam, is_len_ood = synth_specs[si % len(synth_specs)]
        si += 1
        prob = t3._sample_fix_problem_a(rng_s, family=fam, ood_length=is_len_ood)
        if prob is None:
            continue
        examples.append({
            "kind": prob["task"],
            "family": prob["family"],
            "bug": prob["bug"],
            "gt_target": prob["fix"],
            "tests": prob["tests"],
            "prompt": prob["prompt"],
        })
    return examples


def _benchmark_task3_python(
    ckpt_path: pathlib.Path,
    dtype_str: str,
    benchmark_mps: bool,
    n_examples: int,
    warmup: int,
    iters: int,
    allow_random_demo: bool,
    export_npz_dir: Optional[pathlib.Path],
) -> Dict[str, Any]:
    from scripts import code_track3_python_generalization as t3

    print("\n" + "=" * 78)
    print("[Task 3 / Python] Adaptive 20L->8L Par4 & Lossless SpecVerify — Apple MLX Demo")
    print("=" * 78)

    mx_dtype = mx.float16 if dtype_str == "fp16" else mx.float32
    pt_dtype = torch.float16 if dtype_str == "fp16" else torch.float32
    pt_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    has_ckpt = ckpt_path.exists()
    if not has_ckpt and not allow_random_demo:
        print(f"  [SKIP] Checkpoint not found yet: {ckpt_path}")
        return {"status": "checkpoint_missing", "checkpoint": str(ckpt_path)}

    if has_ckpt:
        mlx_model, meta = MLXAdaptivePar4CodeJEPA.from_pt(ckpt_path, dtype=mx_dtype)
        if export_npz_dir is not None:
            npz_p, n_p = export_pt_to_mlx_npz("python", ckpt_path, export_npz_dir / "adaptive_par4_code_jepa_mlx")
            print(f"  Exported MLX .npz -> {npz_p} ({n_p / 1e6:.2f}M params)")
        ckpt_loaded = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        pt_sd = ckpt_loaded.get("state_dict_fp16", ckpt_loaded.get("state_dict"))
        md = ckpt_loaded.get("metadata", {})
        pt_model = t3.AdaptiveDepthPar4CodeJEPA(
            d_model=int(md.get("d_model", mlx_model.d_model)),
            n_head=int(md.get("n_head", mlx_model.n_head)),
            d_ff=int(md.get("d_ff", mlx_model.d_ff)),
            max_loops=int(md.get("max_loops", mlx_model.max_loops)),
            max_seq_len=int(md.get("prompt_len", t3.PROMPT_LEN_A)) + int(md.get("target_len", t3.TARGET_LEN_A)),
            prompt_len=int(md.get("prompt_len", t3.PROMPT_LEN_A)),
        )
        pt_model.load_state_dict(pt_sd, strict=False)  # train-only jepa_pred stripped in ckpt
    else:
        print(f"  [DEMO] Checkpoint not found ({ckpt_path}); using random weights (--allow-random-demo).")
        meta = {"random_demo": True}
        torch.manual_seed(303)
        pt_model = t3.AdaptiveDepthPar4CodeJEPA(
            d_model=128, n_head=4, d_ff=256, max_loops=4, max_seq_len=t3.SEQ_LEN_A, prompt_len=t3.PROMPT_LEN_A
        ).eval()
        mlx_model = MLXAdaptivePar4CodeJEPA.from_pytorch_model(pt_model, dtype=mx_dtype)

    n_new = int(meta.get("target_len", t3.TARGET_LEN_A))
    examples = _load_unseen_python_examples(n_examples)
    prefixes_np = np.stack([t3.encode_ascii(ex["prompt"], t3.PROMPT_LEN_A) for ex in examples], axis=0)
    pref0_mx = mx.array(prefixes_np[:1], dtype=mx.int32)

    # Benchmark all 3 modes in MLX on prompt 0: 1-tok ref, Raw Par4, Lossless Par4_SpecVerify
    mlx_1tok_ms, _ = _time_mlx(
        lambda: mlx_model.generate_adaptive_1tok_kv(pref0_mx, n_new=n_new, prefill_loops=4, decode_loops=1),
        warmup=warmup,
        iters=iters,
    )
    mlx_par4_ms, _ = _time_mlx(
        lambda: mlx_model.generate_adaptive_par4_raw_kv(pref0_mx, n_new=n_new, prefill_loops=4, decode_loops=1),
        warmup=warmup,
        iters=iters,
    )
    mlx_spec_ms, _ = _time_mlx(
        lambda: mlx_model.generate_adaptive_par4_spec_kv(pref0_mx, n_new=n_new, prefill_loops=4, decode_loops=1),
        warmup=warmup,
        iters=iters,
    )

    # Evaluate every unseen example with 100% lossless exactness check + real sandboxed `exec()`!
    sample_records: List[Dict[str, Any]] = []
    alpha_full_list: List[float] = []
    alpha_code_list: List[float] = []
    lossless_exact_count = 0
    exec_pass_spec = 0
    exec_pass_par4 = 0

    for i, ex in enumerate(examples):
        p_mx = mx.array(prefixes_np[i : i + 1], dtype=mx.int32)
        out_1tok = np.asarray(
            mlx_model.generate_adaptive_1tok_kv(p_mx, n_new=n_new, prefill_loops=4, decode_loops=1)
        )[0, t3.PROMPT_LEN_A :]
        out_par4 = np.asarray(
            mlx_model.generate_adaptive_par4_raw_kv(p_mx, n_new=n_new, prefill_loops=4, decode_loops=1)
        )[0, t3.PROMPT_LEN_A :]
        out_spec_mx, spec_stats = mlx_model.generate_adaptive_par4_spec_kv(
            p_mx, n_new=n_new, prefill_loops=4, decode_loops=1
        )
        out_spec = np.asarray(out_spec_mx)[0, t3.PROMPT_LEN_A :]

        lossless_ok = bool(np.array_equal(out_1tok, out_spec))
        lossless_exact_count += int(lossless_ok)
        alpha_full_list.append(spec_stats["mean_accepted_full"])
        alpha_code_list.append(spec_stats["mean_accepted_code"])

        pred_spec_str = t3.decode_ascii(out_spec)
        pred_par4_str = t3.decode_ascii(out_par4)

        if ex["kind"] == "MBPP_TEST_UNSEEN":
            pass_spec, syn_spec, patched_spec = t3.verify_mbpp_line_patch(
                ex["buggy_code"], pred_spec_str, ex["test_list"], setup_code=ex["setup_code"]
            )
            pass_par4, syn_par4, _ = t3.verify_mbpp_line_patch(
                ex["buggy_code"], pred_par4_str, ex["test_list"], setup_code=ex["setup_code"]
            )
            label = f"MBPP#{ex['task_id']}({ex['bug_kind']})"
            extra_fields = {
                "task_id": ex["task_id"],
                "bug_kind": ex["bug_kind"],
                "buggy_code": ex["buggy_code"],
                "patched_code_spec": patched_spec,
                "n_unit_tests": len(ex["test_list"]),
            }
        else:
            pass_spec, syn_spec = t3.verify_synth_patch_unit_tests(pred_spec_str, ex["tests"])
            pass_par4, syn_par4 = t3.verify_synth_patch_unit_tests(pred_par4_str, ex["tests"])
            label = f"{ex['kind']}_F{ex['family']}"
            extra_fields = {
                "bug": ex.get("bug", ""),
                "n_unit_tests": len(ex["tests"]),
            }

        exec_pass_spec += int(pass_spec)
        exec_pass_par4 += int(pass_par4)
        rec = {
            "label": label,
            "kind": ex["kind"],
            "prompt_preview": ex["prompt"].strip()[:220],
            "gt_target": ex["gt_target"],
            "mlx_spec_pred": pred_spec_str,
            "mlx_par4_pred": pred_par4_str,
            "lossless_vs_1tok": lossless_ok,
            "exec_pass_spec": bool(pass_spec),
            "syntax_ok_spec": bool(syn_spec),
            "exec_pass_par4": bool(pass_par4),
            "alpha_bar_full": round(float(spec_stats["mean_accepted_full"]), 3),
            "alpha_bar_code": round(float(spec_stats["mean_accepted_code"]), 3),
            "n_verify_steps": int(spec_stats["n_verify_steps"]),
            **extra_fields,
        }
        sample_records.append(rec)
        print(
            f"  [{label:22s}] lossless={lossless_ok!s:5s} exec_spec={pass_spec!s:5s} "
            f"alpha_bar={rec['alpha_bar_full']:.2f} (code={rec['alpha_bar_code']:.2f}) | "
            f"GT: {ex['gt_target'][:36]!r} | MLX: {pred_spec_str[:36]!r}"
        )

    mlx_1tok_tps = n_new / (mlx_1tok_ms / 1000.0)
    mlx_par4_tps = n_new / (mlx_par4_ms / 1000.0)
    mlx_spec_tps = n_new / (mlx_spec_ms / 1000.0)

    res: Dict[str, Any] = {
        "status": "ok",
        "checkpoint": str(ckpt_path),
        "checkpoint_loaded": has_ckpt,
        "dtype": dtype_str,
        "prompt_len": t3.PROMPT_LEN_A,
        "target_len": n_new,
        "n_examples": len(examples),
        "lossless_exact_match_rate": round(lossless_exact_count / max(len(examples), 1), 4),
        "exec_pass_rate_spec": round(exec_pass_spec / max(len(examples), 1), 4),
        "exec_pass_rate_par4": round(exec_pass_par4 / max(len(examples), 1), 4),
        "mean_alpha_bar_full": round(float(np.mean(alpha_full_list)), 3),
        "mean_alpha_bar_code": round(float(np.mean(alpha_code_list)), 3),
        "mlx": {
            "adaptive_1tok_ms": round(mlx_1tok_ms, 2),
            "adaptive_1tok_tok_s": round(mlx_1tok_tps, 1),
            "adaptive_par4_raw_ms": round(mlx_par4_ms, 2),
            "adaptive_par4_raw_tok_s": round(mlx_par4_tps, 1),
            "adaptive_par4_spec_ms": round(mlx_spec_ms, 2),
            "adaptive_par4_spec_tok_s": round(mlx_spec_tps, 1),
            "spec_speedup_vs_1tok_x": round(mlx_1tok_ms / max(mlx_spec_ms, 1e-6), 2),
            "par4_raw_speedup_vs_1tok_x": round(mlx_1tok_ms / max(mlx_par4_ms, 1e-6), 2),
        },
        "examples": sample_records,
    }

    if benchmark_mps:
        pt_model = pt_model.to(device=pt_dev, dtype=pt_dtype).eval()
        pref0_pt = torch.from_numpy(prefixes_np[:1]).to(device=pt_dev, dtype=torch.long)
        mps_1tok_ms, _ = _time_mps(
            lambda: pt_model.generate_adaptive_1tok_kv(
                pref0_pt, n_new=n_new, prefill_loops=4, decode_loops=1, dtype=pt_dtype
            ),
            pt_dev,
            warmup=warmup,
            iters=iters,
        )
        mps_par4_ms, _ = _time_mps(
            lambda: pt_model.generate_adaptive_par4_raw_kv(
                pref0_pt, n_new=n_new, prefill_loops=4, decode_loops=1, dtype=pt_dtype
            ),
            pt_dev,
            warmup=warmup,
            iters=iters,
        )
        mps_spec_ms, (pt_spec_out, pt_spec_stats) = _time_mps(
            lambda: pt_model.generate_adaptive_par4_spec_kv(
                pref0_pt, n_new=n_new, prefill_loops=4, decode_loops=1, dtype=pt_dtype
            ),
            pt_dev,
            warmup=warmup,
            iters=iters,
        )
        mps_1tok_tps = n_new / (mps_1tok_ms / 1000.0)
        mps_par4_tps = n_new / (mps_par4_ms / 1000.0)
        mps_spec_tps = n_new / (mps_spec_ms / 1000.0)
        pt_spec_str = t3.decode_ascii(pt_spec_out[0, t3.PROMPT_LEN_A :])
        res["pytorch_mps"] = {
            "device": str(pt_dev),
            "adaptive_1tok_ms": round(mps_1tok_ms, 2),
            "adaptive_1tok_tok_s": round(mps_1tok_tps, 1),
            "adaptive_par4_raw_ms": round(mps_par4_ms, 2),
            "adaptive_par4_raw_tok_s": round(mps_par4_tps, 1),
            "adaptive_par4_spec_ms": round(mps_spec_ms, 2),
            "adaptive_par4_spec_tok_s": round(mps_spec_tps, 1),
            "example0_alpha_bar_full": round(float(pt_spec_stats["mean_accepted_full"]), 3),
            "example0_matches_mlx": pt_spec_str == sample_records[0]["mlx_spec_pred"],
        }
        res["speedup_mlx_vs_mps"] = {
            "adaptive_1tok_x": round(mps_1tok_ms / max(mlx_1tok_ms, 1e-6), 2),
            "adaptive_par4_raw_x": round(mps_par4_ms / max(mlx_par4_ms, 1e-6), 2),
            "adaptive_par4_spec_x": round(mps_spec_ms / max(mlx_spec_ms, 1e-6), 2),
        }
        print(
            f"  [Timing] 1-tok Ref:   MLX {mlx_1tok_ms:.2f} ms ({mlx_1tok_tps:.1f} tok/s) vs "
            f"MPS {mps_1tok_ms:.2f} ms ({mps_1tok_tps:.1f} tok/s) -> {res['speedup_mlx_vs_mps']['adaptive_1tok_x']}x"
        )
        print(
            f"  [Timing] Par4 Raw:    MLX {mlx_par4_ms:.2f} ms ({mlx_par4_tps:.1f} tok/s) vs "
            f"MPS {mps_par4_ms:.2f} ms ({mps_par4_tps:.1f} tok/s) -> {res['speedup_mlx_vs_mps']['adaptive_par4_raw_x']}x"
        )
        print(
            f"  [Timing] SpecVerify:  MLX {mlx_spec_ms:.2f} ms ({mlx_spec_tps:.1f} tok/s, alpha={res['mean_alpha_bar_full']:.2f}) vs "
            f"MPS {mps_spec_ms:.2f} ms ({mps_spec_tps:.1f} tok/s) -> {res['speedup_mlx_vs_mps']['adaptive_par4_spec_x']}x"
        )
    else:
        print(
            f"  [Timing] MLX 1-tok: {mlx_1tok_ms:.2f} ms ({mlx_1tok_tps:.1f} tok/s) | "
            f"Par4 Raw: {mlx_par4_ms:.2f} ms ({mlx_par4_tps:.1f} tok/s) | "
            f"SpecVerify: {mlx_spec_ms:.2f} ms ({mlx_spec_tps:.1f} tok/s, alpha={res['mean_alpha_bar_full']:.2f})"
        )
    return res


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Native Apple Silicon MLX inference & PyTorch MPS benchmark for Code-JEPA Tracks 1-3."
    )
    parser.add_argument(
        "--task",
        choices=("svg", "websight", "python", "all"),
        default="all",
        help="Which Code-JEPA track(s) to run.",
    )
    parser.add_argument(
        "--benchmark-mps",
        action="store_true",
        help="Also benchmark PyTorch MPS side-by-side against native Apple Silicon MLX.",
    )
    parser.add_argument(
        "--dtype",
        choices=("fp16", "fp32"),
        default="fp16",
        help="Inference precision (default: fp16).",
    )
    parser.add_argument(
        "--svg-ckpt",
        type=pathlib.Path,
        default=_REPO_ROOT / "artifacts" / "code_track1_svg_gen" / "split_jepa_v2_svg_gen_fp16.pt",
    )
    parser.add_argument(
        "--websight-ckpt",
        type=pathlib.Path,
        default=_REPO_ROOT / "artifacts" / "code_track2_websight_gen" / "split_jepa_websight_16l_fp16.pt",
    )
    parser.add_argument(
        "--python-ckpt",
        type=pathlib.Path,
        default=_REPO_ROOT / "artifacts" / "code_track3_python_gen" / "adaptive_par4_code_jepa_fp16.pt",
    )
    parser.add_argument(
        "--out-json",
        type=pathlib.Path,
        default=_REPO_ROOT / "artifacts" / "local_apple_silicon_inference.json",
    )
    parser.add_argument(
        "--export-npz",
        type=pathlib.Path,
        default=None,
        help="Optional directory to export converted MLX `.npz` checkpoints.",
    )
    parser.add_argument("--n-examples", type=int, default=4, help="Unseen examples per task.")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup iterations per timed op.")
    parser.add_argument("--iters", type=int, default=5, help="Timed iterations per op.")
    parser.add_argument(
        "--allow-random-demo",
        action="store_true",
        help="If a `.pt` checkpoint is missing, run demo with random weights instead of skipping.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    hw = _get_apple_hardware_info()
    print(f"=== Apple Silicon Code-JEPA MLX Inference Suite ({hw['cpu_brand']}, {hw['memory_gb']} GB) ===")
    print(f"    MLX device: {hw['mlx_device']} | PyTorch {hw['torch_version']} (MPS={hw['mps_available']}) | dtype={args.dtype}")

    report: Dict[str, Any] = {
        "hardware": hw,
        "dtype": args.dtype,
        "benchmark_mps": bool(args.benchmark_mps),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tasks": {},
    }

    tasks_to_run = ["svg", "websight", "python"] if args.task == "all" else [args.task]
    if "svg" in tasks_to_run:
        report["tasks"]["svg"] = _benchmark_task1_svg(
            ckpt_path=args.svg_ckpt,
            dtype_str=args.dtype,
            benchmark_mps=args.benchmark_mps,
            n_examples=args.n_examples,
            warmup=args.warmup,
            iters=args.iters,
            allow_random_demo=args.allow_random_demo,
            export_npz_dir=args.export_npz,
        )
    if "websight" in tasks_to_run:
        report["tasks"]["websight"] = _benchmark_task2_websight(
            ckpt_path=args.websight_ckpt,
            dtype_str=args.dtype,
            benchmark_mps=args.benchmark_mps,
            n_examples=args.n_examples,
            warmup=args.warmup,
            iters=args.iters,
            allow_random_demo=args.allow_random_demo,
            export_npz_dir=args.export_npz,
        )
    if "python" in tasks_to_run:
        report["tasks"]["python"] = _benchmark_task3_python(
            ckpt_path=args.python_ckpt,
            dtype_str=args.dtype,
            benchmark_mps=args.benchmark_mps,
            n_examples=args.n_examples,
            warmup=args.warmup,
            iters=args.iters,
            allow_random_demo=args.allow_random_demo,
            export_npz_dir=args.export_npz,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Apple Silicon benchmark report -> {args.out_json}")


if __name__ == "__main__":
    main()

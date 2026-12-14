"""Encoders and BatchNorm projector for the 50M Split-JEPA Core."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    """Pre-LN bidirectional Transformer block (matches picojepa.py exact math)."""

    def __init__(self, d_model: int, n_head: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model, eps=1e-5)
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=True)
        self.ln_2 = nn.LayerNorm(d_model, eps=1e-5)
        d_ff = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.ln_1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x


class VisLatentEncoder(nn.Module):
    """ViT encoder mapping frozen autoencoder latents `[B, C, H, W]` -> `[B, D]`.

    Default (~25.36M params): `d_model=512, n_layer=8, n_head=8`.
    Works seamlessly with both DC-AE (`C=32, H=8, W=8, patch=1` -> 64 tokens)
    and SD-VAE / TAESD (`C=4, H=32, W=32, patch=2` -> 256 tokens, or `25x25, p=5` -> 25 tokens).
    """

    def __init__(
        self,
        in_channels: int = 32,
        grid_h: int = 8,
        grid_w: int = 8,
        patch_size: int = 1,
        d_model: int = 512,
        n_layer: int = 8,
        n_head: int = 8,
    ) -> None:
        super().__init__()
        assert grid_h % patch_size == 0 and grid_w % patch_size == 0
        self.n_patches = (grid_h // patch_size) * (grid_w // patch_size)
        self.d_model = d_model

        self.patch_embed = nn.Conv2d(
            in_channels, d_model, kernel_size=patch_size, stride=patch_size
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, 1 + self.n_patches, d_model) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        B = x.shape[0]
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)  # [B, N, D]
        cls = self.cls_token.expand(B, -1, -1)
        h = torch.cat([cls, tokens], dim=1) + self.pos_embed[:, : 1 + tokens.shape[1], :]
        for blk in self.blocks:
            h = blk(h)
        return self.ln_f(h[:, 0])


class CompactTextEncoder(nn.Module):
    """Lightweight scratch text encoder (~12.2M params) mapping token IDs -> `[B, D]`."""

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
        self.tok_emb = nn.Embedding(vocab_size, d_txt)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_txt) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, 1 + max_len, d_txt) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_txt, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_txt, eps=1e-5)
        self.proj = nn.Linear(d_txt, d_out)

    def forward(self, token_ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
        # token_ids: [B, L]
        B, L = token_ids.shape
        L = min(L, self.max_len)
        token_ids = token_ids[:, :L]
        tok = self.tok_emb(token_ids)
        cls = self.cls_token.expand(B, -1, -1)
        h = torch.cat([cls, tok], dim=1) + self.pos_embed[:, : 1 + L, :]
        pad_mask = torch.cat(
            [
                torch.zeros(B, 1, dtype=torch.bool, device=token_ids.device),
                token_ids == pad_id,
            ],
            dim=1,
        )
        for blk in self.blocks:
            h = blk(h, key_padding_mask=pad_mask)
        return self.proj(self.ln_f(h[:, 0]))


class BatchNormProjector(nn.Module):
    """Train-only BatchNorm projector (`zju3dv/SADL` / `LeWM` style, ~1.05M params)."""

    def __init__(self, d_model: int = 512, d_hidden: int = 1024) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_hidden, bias=False),
            nn.BatchNorm1d(d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_model, bias=False),
            nn.BatchNorm1d(d_model, affine=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

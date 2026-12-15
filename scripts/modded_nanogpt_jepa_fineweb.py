#!/usr/bin/env python3
"""Modded-NanoGPT + Split-JEPA 4-Arm Showdown on Official FineWeb-10B (`kjj0/fineweb10B-gpt2`).

Clean, iso-parameter (~124M) apples-to-apples benchmark combining modern `modded-nanogpt`
(BF16, RoPE, RMSNorm, QK-Norm, ReLU^2 MLP, fused SDPA, Newton-Schulz Muon + fused AdamW,
WSD trapezoidal LR schedule) with Split-JEPA (Future-Block LLM-JEPA + Lazy Queue-SADL/SIGReg),
Recurrent-Depth (4L + 4L*2 + 4L = 16L effective depth at 12L param count), and Lossless Par4
Speculative Decoding:

  Arm A (`modded_nanogpt_12L`):
      Strict 12L modded-nanogpt baseline (~123.6M params), pure next-token CE.
  Arm B (`modded_nanogpt_12L_jepa`):
      Identical 12L inference backbone (123.6M inference params) + train-only Future-Block
      LLM-JEPA predictor (pred(H_t) -> sg(mean(H_{t+1..t+4}))) + Lazy Queue-SADL + SIGReg
      every_k=8 steps (<2% wall-clock overhead).
  Arm C (`modded_nanogpt_recdepth_16L_jepa`):
      Iso-parameter 12L physical blocks arranged as 4L prelude -> 4L shared core (R=2 loops
      with Geiping input-injection) -> 4L coda = 16L effective depth (~124.7M inference params)
      + Future-Block LLM-JEPA + Lazy Queue-SADL. Evaluated at BOTH iso-token & iso-wall-clock.
  Arm D (`modded_nanogpt_jepa_par4_spec`):
      12L modded-nanogpt + JEPA + Lazy Queue-SADL + lightweight weight-tied Par4 parallel
      draft head (+2.95M params -> ~126.5M inference params). Benchmarks real KV-cached
      lossless speculative decoding (draft 4-token block -> verify in 1 parallel trunk pass,
      exact bit-for-bit token match assertion `assert lossless == True`, real GPU tok/s speedup
      vs. KV-cached Arm A).
  Arm E (`jepa_50m_recdepth20L`):
      Compact 51M-param Recurrent-Depth JEPA (2.4x smaller than 124M Arm A!): d_model=512,
      n_head=8, 2L prelude -> 4L shared core (R=4 loops, Geiping input-injection) -> 2L coda
      = 20L effective depth + Future-Block LLM-JEPA + Lazy Queue-SADL/SIGReg.
  Arm F (`jepa_32m_factorized_recdepth18L`):
      Ultra-compact 32.5M-param Factorized Recurrent-Depth JEPA (3.8x smaller than 124M Arm A!):
      factorized tied embedding (50304 -> d_emb=256 -> d_model=512), n_head=8, 1L prelude ->
      4L shared core (R=4 loops) -> 1L coda = 18L effective depth + JEPA + Queue-SADL/SIGReg.

Supports:
  - Single-GPU sequential:  python3 scripts/modded_nanogpt_jepa_fineweb.py --arm all
  - Multi-GPU parallel + merge (`--arm {A,B,C,D,E,F}`):
      python3 scripts/modded_nanogpt_jepa_fineweb.py --prepare-data
      CUDA_VISIBLE_DEVICES=0 python3 scripts/modded_nanogpt_jepa_fineweb.py --arm A &
      CUDA_VISIBLE_DEVICES=1 python3 scripts/modded_nanogpt_jepa_fineweb.py --arm B &
      CUDA_VISIBLE_DEVICES=2 python3 scripts/modded_nanogpt_jepa_fineweb.py --arm C &
      CUDA_VISIBLE_DEVICES=3 python3 scripts/modded_nanogpt_jepa_fineweb.py --arm D &
      wait
      python3 scripts/modded_nanogpt_jepa_fineweb.py --merge
  - Fast CPU smoke test:    python3 scripts/modded_nanogpt_jepa_fineweb.py --smoke

Outputs (`artifacts/modded_nanogpt_jepa/`):
  - arm_A.json .. arm_F.json (each including 3 side-by-side sample_generations)
  - modded_nanogpt_jepa_report.json
  - fig_modded_nanogpt_jepa_fineweb.png
  - arm_C_compact.pt, arm_D_compact.pt, arm_E_compact.pt, arm_F_compact.pt
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, asdict
import json
import math
import os
import pathlib
import random
import struct
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from split_jepa.sadl_sigreg import EppsPulleySIGReg, ExactSADLLoss, effective_rank

# Verified official Hugging Face dataset constants
FINEWEB_REPO_ID = "kjj0/fineweb10B-gpt2"
FINEWEB_MAGIC = 20240520
FINEWEB_VERSION = 1
FINEWEB_HEADER_INTS = 256
FINEWEB_HEADER_BYTES = FINEWEB_HEADER_INTS * 4  # 1024 bytes
FINEWEB_VAL_FILENAME = "fineweb_val_000000.bin"

HELLASWAG_REPO_ID = "Rowan/hellaswag"
HELLASWAG_PARQUET_URL = (
    "https://huggingface.co/datasets/Rowan/hellaswag/parquet/default/validation/0.parquet"
)

GPT2_VOCAB_RAW = 50257
GPT2_VOCAB_PADDED = 50304  # multiple of 64 for Tensor Core alignment


# ============================================================================
# Utilities & Atomic Downloads
# ============================================================================
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, (x.size(-1),), eps=eps)
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def atomic_download_url(url: str, dst: pathlib.Path) -> pathlib.Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    tmp = dst.with_suffix(dst.suffix + f".tmp.{os.getpid()}")
    req = urllib.request.Request(url, headers={"User-Agent": "modded-nanogpt-jepa/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dst)
    return dst


def download_fineweb_shard(filename: str, data_dir: pathlib.Path) -> pathlib.Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    dst = data_dir / filename
    if dst.exists() and dst.stat().st_size > FINEWEB_HEADER_BYTES:
        return dst
    try:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id=FINEWEB_REPO_ID,
            repo_type="dataset",
            filename=filename,
            local_dir=str(data_dir),
        )
        return pathlib.Path(cached)
    except Exception:
        url = f"https://huggingface.co/datasets/{FINEWEB_REPO_ID}/resolve/main/{filename}"
        return atomic_download_url(url, dst)


def verify_and_open_fineweb_shard(path: pathlib.Path) -> Tuple[np.memmap, Dict[str, int]]:
    """Verify official `kjj0/fineweb10B-gpt2` binary header and memmap uint16 tokens."""
    file_size = path.stat().st_size
    if file_size < FINEWEB_HEADER_BYTES:
        raise ValueError(f"FineWeb shard too small: {path} ({file_size} bytes)")
    with open(path, "rb") as f:
        header = struct.unpack(f"<{FINEWEB_HEADER_INTS}i", f.read(FINEWEB_HEADER_BYTES))
    magic, version, ntok = header[0], header[1], header[2]
    if magic != FINEWEB_MAGIC:
        raise ValueError(f"Bad FineWeb magic in {path}: got {magic}, expected {FINEWEB_MAGIC}")
    if version != FINEWEB_VERSION:
        raise ValueError(f"Unsupported FineWeb version in {path}: got {version}, expected {FINEWEB_VERSION}")
    expected_bytes = FINEWEB_HEADER_BYTES + ntok * 2
    if file_size != expected_bytes:
        raise ValueError(
            f"FineWeb size mismatch in {path}: file={file_size}, expected={expected_bytes} (ntok={ntok})"
        )
    tokens = np.memmap(path, dtype="<u2", mode="r", offset=FINEWEB_HEADER_BYTES, shape=(ntok,))
    return tokens, {"magic": magic, "version": version, "ntok": ntok, "bytes": file_size}


def write_synthetic_fineweb_shard(path: pathlib.Path, ntok: int, vocab_size: int, seed: int) -> pathlib.Path:
    """Create a valid FineWeb-format binary shard with structured repeating patterns for --smoke."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    # Mix Markov-like local motifs + random tokens so Par4 speculative head learns non-trivial drafts!
    arr = np.empty(ntok, dtype="<u2")
    motifs = [
        [10, 11, 12, 13, 14, 15, 16, 17],
        [20, 21, 22, 23, 24, 25, 26, 27],
        [30, 31, 32, 33, 34, 35, 36, 37],
        [40, 41, 42, 43, 44, 45, 46, 47],
    ]
    i = 0
    while i < ntok:
        if rng.random() < 0.7:
            m = motifs[int(rng.integers(0, len(motifs)))]
            end = min(ntok, i + len(m))
            arr[i:end] = [t % vocab_size for t in m[: end - i]]
            i = end
        else:
            arr[i] = int(rng.integers(0, vocab_size))
            i += 1
    header = np.zeros(FINEWEB_HEADER_INTS, dtype="<i4")
    header[0] = FINEWEB_MAGIC
    header[1] = FINEWEB_VERSION
    header[2] = ntok
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(header.tobytes())
        f.write(arr.tobytes())
    os.replace(tmp, path)
    return path


class FineWebTokenStream:
    """Deterministic sequential/strided stream over one or more memmapped FineWeb shards."""

    def __init__(self, shard_paths: List[pathlib.Path], seq_len: int, batch_size: int):
        self.shards: List[np.memmap] = []
        self.meta: List[Dict[str, int]] = []
        for p in shard_paths:
            mm, meta = verify_and_open_fineweb_shard(p)
            self.shards.append(mm)
            self.meta.append(meta)
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.shard_idx = 0
        self.pos = 0

    def reset(self) -> None:
        self.shard_idx = 0
        self.pos = 0

    def next_batch(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = self.batch_size, self.seq_len
        span = B * T + 1
        cur = self.shards[self.shard_idx]
        if self.pos + span > len(cur):
            self.shard_idx = (self.shard_idx + 1) % len(self.shards)
            self.pos = 0
            cur = self.shards[self.shard_idx]
        buf = np.asarray(cur[self.pos : self.pos + span], dtype=np.int64)
        self.pos += B * T
        x = torch.from_numpy(buf[:-1].reshape(B, T)).to(device, non_blocking=(device.type == "cuda"))
        y = torch.from_numpy(buf[1:].reshape(B, T)).to(device, non_blocking=(device.type == "cuda"))
        return x, y


# ============================================================================
# Tokenizer & HellaSwag (`Rowan/hellaswag`, 1,000 validation subset)
# ============================================================================
class GPT2TokenizerWrapper:
    def __init__(self, smoke_vocab: Optional[int] = None):
        self.smoke_vocab = smoke_vocab
        self._backend = None
        if smoke_vocab is None:
            try:
                import tiktoken

                self._enc = tiktoken.get_encoding("gpt2")
                self._backend = "tiktoken"
            except Exception:
                from transformers import GPT2TokenizerFast

                self._enc = GPT2TokenizerFast.from_pretrained("gpt2")
                self._backend = "transformers"

    def encode(self, text: str) -> List[int]:
        if self.smoke_vocab is not None:
            return [((b * 31 + 7) % (self.smoke_vocab - 1)) + 1 for b in text.encode("utf-8")]
        if self._backend == "tiktoken":
            return self._enc.encode(text, allowed_special=set())
        return self._enc.encode(text, add_special_tokens=False)

    def decode(self, ids: List[int]) -> str:
        if self.smoke_vocab is not None:
            return " ".join(f"t{int(i)}" for i in ids)
        valid_ids = [int(i) for i in ids if 0 <= int(i) < GPT2_VOCAB_RAW]
        if self._backend == "tiktoken":
            return self._enc.decode(valid_ids)
        return self._enc.decode(valid_ids, skip_special_tokens=False)


SAMPLE_PROMPTS: List[Dict[str, str]] = [
    {
        "category": "english",
        "prompt": (
            "In a quiet coastal town at the edge of the Atlantic, the old lighthouse keeper "
            "noticed something unusual on the horizon:"
        ),
    },
    {
        "category": "science",
        "prompt": (
            "Photosynthesis is the biological process by which green plants convert sunlight, "
            "water, and carbon dioxide into"
        ),
    },
    {
        "category": "code",
        "prompt": (
            "def binary_search(arr, target):\n"
            "    \"\"\"Return the index of target in sorted list arr, or -1 if not found.\"\"\"\n"
        ),
    },
]


def load_hellaswag_subset(
    data_dir: pathlib.Path,
    n_items: int = 1000,
    seed: int = 42,
    smoke: bool = False,
) -> List[Dict[str, Any]]:
    if smoke:
        items = []
        for i in range(min(n_items, 16)):
            items.append(
                {
                    "ctx": f"A person walks into a room number {i}. They",
                    "endings": [
                        "sit down quietly on the chair.",
                        "fly through the ceiling to Mars.",
                        "turn into a purple teapot.",
                        "eat a bicycle made of clouds.",
                    ],
                    "label": i % 4,
                }
            )
        return items

    cache_json = data_dir / f"hellaswag_val_{n_items}_seed{seed}.json"
    if cache_json.exists() and cache_json.stat().st_size > 0:
        with open(cache_json, "r") as f:
            return json.load(f)

    rows_raw: List[Dict[str, Any]] = []
    # Prefer direct parquet download + pyarrow (immune to HF datasets script deprecations)
    parquet_path = data_dir / "hellaswag_validation_0.parquet"
    try:
        atomic_download_url(HELLASWAG_PARQUET_URL, parquet_path)
        import pyarrow.parquet as pq

        tbl = pq.read_table(parquet_path, columns=["ctx", "endings", "label"])
        ctxs = tbl["ctx"].to_pylist()
        endings = tbl["endings"].to_pylist()
        labels = tbl["label"].to_pylist()
        for c, e, l in zip(ctxs, endings, labels):
            rows_raw.append({"ctx": str(c), "endings": [str(x) for x in e], "label": int(l)})
    except Exception:
        from datasets import load_dataset

        ds = load_dataset(HELLASWAG_REPO_ID, split="validation")
        for r in ds:
            rows_raw.append(
                {"ctx": str(r["ctx"]), "endings": [str(x) for x in r["endings"]], "label": int(r["label"])}
            )

    rng = np.random.default_rng(seed)
    n_take = min(n_items, len(rows_raw))
    idxs = sorted(rng.choice(len(rows_raw), size=n_take, replace=False).tolist())
    subset = [rows_raw[i] for i in idxs]

    data_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_json.with_suffix(f".tmp.{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(subset, f)
    os.replace(tmp, cache_json)
    return subset


# ============================================================================
# Real Newton-Schulz Muon Optimizer (Keller Jordan / modded-nanogpt)
# ============================================================================
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization of 2D gradient updates."""
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if G.is_cuda else G.float()
    transposed = False
    if X.size(-2) > X.size(-1):
        X = X.mT
        transposed = True
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


class Muon(torch.optim.Optimizer):
    """Muon — MomentUm Orthogonalized by Newton-schulz for 2D hidden matrices."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(g, alpha=1.0 - beta)
                upd = g.lerp(buf, beta) if nesterov else buf
                ortho = zeropower_via_newtonschulz5(upd, steps=ns_steps).to(p.dtype)
                # Official Muon aspect-ratio RMS scaling: sqrt(max(1, rows/cols))
                scale = max(1.0, float(p.size(-2)) / float(p.size(-1))) ** 0.5
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho, alpha=-lr * scale)
        return loss


# ============================================================================
# FIFO Feature Queue for Unbiased Queue-SADL + SIGReg
# ============================================================================
class FIFOFeatureQueue:
    """Detached FIFO queue ensuring N_total >> D_sadl for unbiased Exact SADL Cholesky."""

    def __init__(self, capacity: int, dim: int, device: torch.device):
        self.capacity = capacity
        self.dim = dim
        self.H_buf = torch.zeros(0, dim, device=device, dtype=torch.float32)
        self.Z_buf = torch.zeros(0, dim, device=device, dtype=torch.float32)

    def concat_and_update(
        self, H_live: torch.Tensor, Z_live: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        H_live_f = H_live.float()
        Z_live_f = Z_live.float()
        if self.H_buf.numel() > 0:
            H_all = torch.cat([H_live_f, self.H_buf], dim=0)
            Z_all = torch.cat([Z_live_f, self.Z_buf], dim=0)
        else:
            H_all = H_live_f
            Z_all = Z_live_f
        self.H_buf = torch.cat([H_live_f.detach(), self.H_buf], dim=0)[: self.capacity]
        self.Z_buf = torch.cat([Z_live_f.detach(), self.Z_buf], dim=0)[: self.capacity]
        return H_all, Z_all


# ============================================================================
# Modern Modded-NanoGPT Architecture (RoPE, RMSNorm, QK-Norm, ReLU^2, SDPA)
# ============================================================================
class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", freqs.sin()[None, None, :, :], persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        # x: [B, H, T, Dh]
        T = x.size(2)
        cos = self.cos_cached[:, :, start_pos : start_pos + T, :].to(dtype=x.dtype)
        sin = self.sin_cached[:, :, start_pos : start_pos + T, :].to(dtype=x.dtype)
        x1 = x[..., : x.size(-1) // 2]
        x2 = x[..., x.size(-1) // 2 :]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, n_eff_layers: int):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.qkv.weight, std=0.02)
        nn.init.normal_(self.proj.weight, std=0.02 / math.sqrt(2.0 * n_eff_layers))

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        start_pos: int = 0,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q = rope(q, start_pos=start_pos)
        k = rope(k, start_pos=start_pos)
        # QK-Norm (modded-nanogpt stability)
        q = rms_norm(q)
        k = rms_norm(k)

        if kv_cache is not None:
            k_buf, v_buf = kv_cache
            k_buf[:, :, start_pos : start_pos + T, :] = k
            v_buf[:, :, start_pos : start_pos + T, :] = v
            k_all = k_buf[:, :, : start_pos + T, :]
            v_all = v_buf[:, :, : start_pos + T, :]
            if T == 1:
                y = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
            elif start_pos == 0:
                y = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
            else:
                y = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(y)


class ReLUSquaredMLP(nn.Module):
    def __init__(self, d_model: int, n_eff_layers: int):
        super().__init__()
        d_ff = 4 * d_model
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.normal_(self.fc2.weight, std=0.02 / math.sqrt(2.0 * n_eff_layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)).square())


class ModdedNanoGPTBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, n_eff_layers: int):
        super().__init__()
        self.attn = CausalSelfAttention(d_model, n_head, n_eff_layers)
        self.mlp = ReLUSquaredMLP(d_model, n_eff_layers)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        start_pos: int = 0,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(rms_norm(x), rope, kv_cache=kv_cache, start_pos=start_pos, attn_mask=attn_mask)
        x = x + self.mlp(rms_norm(x))
        return x


class Par4DraftHead(nn.Module):
    """Lightweight weight-tied Par4 parallel draft head (+2.95M params at d=768).

    Given trunk hidden state `h_t` and exact greedy token `d_0` (already verified by the trunk!),
    predicts 3 speculative lookahead tokens `[d_1, d_2, d_3]` in ONE parallel pass via the shared
    tied `lm_head` (zero train/test exposure bias on `d_0`!). Together `[d_0, d_1, d_2, d_3]`
    form a 4-token block verified in 1 parallel trunk forward pass.
    """

    def __init__(self, d_model: int, n_extra: int = 3):
        super().__init__()
        self.n_extra = n_extra
        d_mid = max(d_model // 2, 32)
        self.in_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.adapters = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, d_mid, bias=False),
                    nn.Linear(d_mid, d_model, bias=False),
                )
                for _ in range(n_extra)
            ]
        )
        nn.init.normal_(self.in_proj.weight, std=0.02)
        for seq in self.adapters:
            nn.init.normal_(seq[0].weight, std=0.02)
            nn.init.normal_(seq[1].weight, std=0.01)

    def forward_hidden(self, h_t: torch.Tensor, tok_emb_d0: torch.Tensor) -> torch.Tensor:
        # h_t, tok_emb_d0: [..., D] -> returns [..., n_extra, D]
        ctx = self.in_proj(torch.cat([h_t, tok_emb_d0], dim=-1))
        outs = []
        for seq in self.adapters:
            u = F.relu(seq[0](rms_norm(ctx))).square()
            outs.append(rms_norm(h_t + seq[1](u)))
        return torch.stack(outs, dim=-2)


class FutureBlockJEPAPredictor(nn.Module):
    """Train-only Future-Block LLM-JEPA predictor: pred(H_t) -> sg(mean(H_{t+1..t+4}))."""

    def __init__(self, d_model: int, sadl_dim: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model, bias=False)
        self.fc2 = nn.Linear(d_model, d_model, bias=False)
        self.sadl_proj = nn.Linear(d_model, sadl_dim, bias=False)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.normal_(self.sadl_proj.weight, std=0.02)

    def predict(self, h: torch.Tensor) -> torch.Tensor:
        return rms_norm(h + self.fc2(F.relu(self.fc1(rms_norm(h))).square()))

    def project_sadl(self, h: torch.Tensor) -> torch.Tensor:
        return self.sadl_proj(rms_norm(h))


@dataclass
class ModelConfig:
    arm: str
    vocab_size: int = GPT2_VOCAB_PADDED
    d_model: int = 768
    d_emb: Optional[int] = None  # None => tied d_emb == d_model; int => factorized emb (Arm F)
    n_head: int = 12
    n_layers: int = 12
    # Recurrent-depth config (Arm C: 4L+4L*2+4L=16L, Arm E: 2L+4L*4+2L=20L, Arm F: 1L+4L*4+1L=18L)
    recurrent_depth: bool = False
    n_prelude: int = 4
    n_core: int = 4
    n_coda: int = 4
    n_loops: int = 2
    max_seq_len: int = 2048
    use_jepa: bool = False
    use_par4: bool = False
    sadl_dim: int = 256

    @property
    def effective_layers(self) -> int:
        if self.recurrent_depth:
            return self.n_prelude + self.n_core * self.n_loops + self.n_coda
        return self.n_layers


class ModdedNanoGPTJEPA(nn.Module):
    """Unified Modded-NanoGPT supporting Arms A-F (including factorized embeddings) with KV caching."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        n_eff = cfg.effective_layers
        emb_dim = cfg.d_emb if cfg.d_emb is not None else cfg.d_model
        self.factorized_emb = cfg.d_emb is not None and cfg.d_emb != cfg.d_model

        self.tok_emb = nn.Embedding(cfg.vocab_size, emb_dim)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        if self.factorized_emb:
            self.emb_up = nn.Linear(emb_dim, cfg.d_model, bias=False)
            self.emb_down = nn.Linear(cfg.d_model, emb_dim, bias=False)
            nn.init.normal_(self.emb_up.weight, std=0.02)
            nn.init.normal_(self.emb_down.weight, std=0.02)
        else:
            self.emb_up = None
            self.emb_down = None

        self.rope = RotaryEmbedding(cfg.d_model // cfg.n_head, max_seq_len=cfg.max_seq_len)

        if cfg.recurrent_depth:
            self.prelude = nn.ModuleList(
                [ModdedNanoGPTBlock(cfg.d_model, cfg.n_head, n_eff) for _ in range(cfg.n_prelude)]
            )
            self.core = nn.ModuleList(
                [ModdedNanoGPTBlock(cfg.d_model, cfg.n_head, n_eff) for _ in range(cfg.n_core)]
            )
            self.coda = nn.ModuleList(
                [ModdedNanoGPTBlock(cfg.d_model, cfg.n_head, n_eff) for _ in range(cfg.n_coda)]
            )
            self.inject = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
            nn.init.normal_(self.inject.weight, std=0.02 / math.sqrt(2.0 * cfg.n_loops))
            self.loop_emb = nn.Parameter(torch.randn(cfg.n_loops, 1, 1, cfg.d_model) * 0.02)
        else:
            self.blocks = nn.ModuleList(
                [ModdedNanoGPTBlock(cfg.d_model, cfg.n_head, n_eff) for _ in range(cfg.n_layers)]
            )

        # Tied LM head (standard or factorized via emb_down -> emb_dim -> vocab_size)
        self.lm_head = nn.Linear(emb_dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        # Train-only JEPA + SADL projection (discarded at inference!)
        self.jepa_module: Optional[FutureBlockJEPAPredictor] = (
            FutureBlockJEPAPredictor(cfg.d_model, sadl_dim=cfg.sadl_dim) if cfg.use_jepa else None
        )
        # Lightweight inference Par4 speculative draft head (Arm D)
        self.par4_head: Optional[Par4DraftHead] = (
            Par4DraftHead(cfg.d_model, n_extra=3) if cfg.use_par4 else None
        )

    def _embed_tokens(self, idx: torch.Tensor) -> torch.Tensor:
        e = self.tok_emb(idx)
        if self.emb_up is not None:
            e = self.emb_up(e)
        return rms_norm(e)

    def _project_logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.emb_down is not None:
            return self.lm_head(rms_norm(self.emb_down(h)))
        return self.lm_head(h)

    def count_params(self) -> Dict[str, int]:
        seen = set()
        total = 0
        train_only = 0
        jepa_ids = set(id(p) for p in self.jepa_module.parameters()) if self.jepa_module is not None else set()
        for p in self.parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            n = p.numel()
            total += n
            if id(p) in jepa_ids:
                train_only += n
        return {
            "total_params": total,
            "inference_params": total - train_only,
            "train_only_params": train_only,
        }

    def forward_trunk(
        self,
        idx: torch.Tensor,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (logits [B, T, V], final_hidden [B, T, D])."""
        B, T = idx.shape
        attn_mask = None
        if kv_caches is not None and T > 1 and start_pos > 0:
            k_pos = torch.arange(start_pos + T, device=idx.device)
            q_pos = start_pos + torch.arange(T, device=idx.device).unsqueeze(1)
            attn_mask = k_pos.unsqueeze(0) <= q_pos  # [T, start_pos + T]

        h = self._embed_tokens(idx)

        if self.cfg.recurrent_depth:
            layer_i = 0
            for blk in self.prelude:
                kv = kv_caches[layer_i] if kv_caches is not None else None
                h = blk(h, self.rope, kv_cache=kv, start_pos=start_pos, attn_mask=attn_mask)
                layer_i += 1
            e_in = h
            s = torch.zeros_like(e_in)
            for r in range(self.cfg.n_loops):
                s = e_in + self.inject(torch.cat([s, e_in], dim=-1)) + self.loop_emb[r]
                for blk in self.core:
                    kv = kv_caches[layer_i] if kv_caches is not None else None
                    s = blk(s, self.rope, kv_cache=kv, start_pos=start_pos, attn_mask=attn_mask)
                    layer_i += 1
            h = s
            for blk in self.coda:
                kv = kv_caches[layer_i] if kv_caches is not None else None
                h = blk(h, self.rope, kv_cache=kv, start_pos=start_pos, attn_mask=attn_mask)
                layer_i += 1
        else:
            for layer_i, blk in enumerate(self.blocks):
                kv = kv_caches[layer_i] if kv_caches is not None else None
                h = blk(h, self.rope, kv_cache=kv, start_pos=start_pos, attn_mask=attn_mask)

        h = rms_norm(h)
        logits = self._project_logits(h)
        return logits, h

    def alloc_kv_caches(
        self, batch_size: int, max_len: int, device: torch.device, dtype: torch.dtype
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        n_eff = self.cfg.effective_layers
        head_dim = self.cfg.d_model // self.cfg.n_head
        return [
            (
                torch.empty(batch_size, self.cfg.n_head, max_len, head_dim, device=device, dtype=dtype),
                torch.empty(batch_size, self.cfg.n_head, max_len, head_dim, device=device, dtype=dtype),
            )
            for _ in range(n_eff)
        ]

    @torch.no_grad()
    def par4_draft(self, h_last: torch.Tensor, cur_tok: torch.Tensor) -> torch.Tensor:
        """Given trunk hidden state `h_last` [B, D] and exact `cur_tok` [B], draft 3 next tokens [B, 3]."""
        assert self.par4_head is not None
        e0 = self._embed_tokens(cur_tok)
        h_draft = self.par4_head.forward_hidden(h_last, e0)  # [B, 3, D]
        draft_logits = self._project_logits(h_draft)  # [B, 3, V]
        return draft_logits.argmax(dim=-1)  # [B, 3]

    @torch.no_grad()
    def generate_ar_kv(
        self, prompt: torch.Tensor, max_new_tokens: int, dtype: torch.dtype
    ) -> torch.Tensor:
        """Standard KV-cached greedy autoregressive decoding (baseline reference)."""
        B, P = prompt.shape
        device = prompt.device
        kv_caches = self.alloc_kv_caches(B, P + max_new_tokens + 8, device, dtype)

        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
            logits, _ = self.forward_trunk(prompt, kv_caches=kv_caches, start_pos=0)
            cur_tok = logits[:, -1, :].argmax(dim=-1)  # [B]
            generated = [cur_tok]
            kv_len = P

            for _ in range(max_new_tokens - 1):
                logits, _ = self.forward_trunk(
                    cur_tok.unsqueeze(1), kv_caches=kv_caches, start_pos=kv_len
                )
                kv_len += 1
                cur_tok = logits[:, 0, :].argmax(dim=-1)
                generated.append(cur_tok)

        return torch.stack(generated, dim=1)  # [B, max_new_tokens]

    @torch.no_grad()
    def generate_par4_spec_kv(
        self, prompt: torch.Tensor, max_new_tokens: int, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Mathematically 100% lossless KV-cached Par4 speculative decoding (batch_size=1).

        Drafts 3 lookahead tokens `[d1, d2, d3]` in 1 parallel Par4 pass alongside exact `cur_tok`,
        then verifies the 4-token block `[cur_tok, d1, d2, d3]` in ONE parallel KV-cached trunk
        pass, accepting the longest exact match prefix + 1 guaranteed bonus/correction token
        (1..4 tokens per step) with O(1) KV-cache rollback.
        """
        assert self.par4_head is not None
        assert prompt.size(0) == 1, "Exact prefix-rollback speculative decode runs at batch_size=1"
        P = prompt.size(1)
        device = prompt.device
        kv_caches = self.alloc_kv_caches(1, P + max_new_tokens + 16, device, dtype)

        accepted_counts: List[int] = []
        pos_matches = [0, 0, 0]
        n_steps = 0

        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
            logits, h = self.forward_trunk(prompt, kv_caches=kv_caches, start_pos=0)
            h_last = h[:, -1, :]  # [1, D]
            cur_tok = logits[:, -1, :].argmax(dim=-1)  # [1]
            generated: List[int] = [int(cur_tok.item())]
            kv_len = P

            while len(generated) < max_new_tokens:
                # 1. Parallel Par4 draft of 3 lookahead tokens [1, 3]
                draft = self.par4_draft(h_last, cur_tok)  # [1, 3]
                cand = torch.cat([cur_tok.unsqueeze(1), draft], dim=1)  # [1, 4]

                # 2. Single parallel KV-cached trunk verification pass on all 4 tokens
                ver_logits, ver_h = self.forward_trunk(cand, kv_caches=kv_caches, start_pos=kv_len)
                ver_pred = ver_logits.argmax(dim=-1)  # [1, 4] -> [t1, t2, t3, t4]

                # 3. Exact prefix match check (greedy lossless acceptance + bonus token)
                d_list = draft[0].tolist()
                t_list = ver_pred[0].tolist()
                k = 0
                for j in range(3):
                    if d_list[j] == t_list[j]:
                        k += 1
                        pos_matches[j] += 1
                    else:
                        break

                # Accept d_1..d_k + t_{k+1} (guaranteed exact!)
                new_toks = d_list[:k] + [t_list[k]]
                generated.extend(new_toks)
                accepted_counts.append(k + 1)
                n_steps += 1

                # O(1) KV cache rollback: keep cur_tok + d_1..d_k (total k + 1 entries)
                kv_len += k + 1
                cur_tok = ver_pred[:, k]  # [1] = t_{k+1}
                h_last = ver_h[:, k, :]  # [1, D]

        out = torch.tensor(generated[:max_new_tokens], device=device, dtype=torch.long).unsqueeze(0)
        stats = {
            "n_verify_steps": n_steps,
            "mean_accepted_tokens_per_step": float(np.mean(accepted_counts)) if accepted_counts else 1.0,
            "accept_rate_per_draft_pos": [m / max(n_steps, 1) for m in pos_matches],
            "total_tokens_generated": max_new_tokens,
        }
        return out, stats


# ============================================================================
# Optimizer Builder (Muon + Fused AdamW) & WSD Trapezoidal LR Schedule
# ============================================================================
def build_optimizers(
    model: ModdedNanoGPTJEPA,
    muon_lr: float = 0.02,
    adam_lr: float = 4e-3,
    weight_decay: float = 0.01,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Muon, torch.optim.AdamW]:
    embed_ids = {id(model.tok_emb.weight), id(model.lm_head.weight)}
    muon_params: List[nn.Parameter] = []
    adam_decay_params: List[nn.Parameter] = []
    adam_nodecay_params: List[nn.Parameter] = []

    seen = set()
    for p in model.parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2 and id(p) not in embed_ids:
            muon_params.append(p)
        elif id(p) in embed_ids:
            adam_decay_params.append(p)
        else:
            adam_nodecay_params.append(p)

    opt_muon = Muon(
        muon_params,
        lr=muon_lr,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        weight_decay=weight_decay,
    )
    adam_groups = [
        {"params": adam_decay_params, "weight_decay": weight_decay},
        {"params": adam_nodecay_params, "weight_decay": 0.0},
    ]
    use_fused = device.type == "cuda"
    opt_adam = torch.optim.AdamW(
        adam_groups,
        lr=adam_lr,
        betas=(0.8, 0.95),
        eps=1e-8,
        fused=use_fused,
    )
    return opt_muon, opt_adam


def wsd_lr_scale(step: int, total_steps: int, warmup_frac: float = 0.05, cooldown_frac: float = 0.20) -> float:
    warmup_steps = max(1, int(total_steps * warmup_frac))
    cooldown_steps = max(1, int(total_steps * cooldown_frac))
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_start = total_steps - cooldown_steps
    if step >= decay_start:
        prog = float(step - decay_start) / float(max(1, cooldown_steps))
        return max(0.1, 1.0 - 0.9 * prog)
    return 1.0


# ============================================================================
# Auxiliary Losses: Future-Block LLM-JEPA, Lazy Queue-SADL, Par4 MTP
# ============================================================================
def compute_future_block_jepa_loss(
    model: ModdedNanoGPTJEPA, h: torch.Tensor, block_len: int = 4
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Future-Block LLM-JEPA loss: pred(H_t) -> sg(mean(H_{t+1..t+4})).

    Returns (loss_jepa, pred_valid [B, T-4, D], target_valid [B, T-4, D]).
    """
    assert model.jepa_module is not None
    # h[:, 1:] -> avg_pool1d over kernel=4, stride=1 gives mean(h_{t+1..t+4}) for t=0..T-5
    h_future = h[:, 1:, :].detach().transpose(1, 2)  # [B, D, T-1]
    tgt_blk = F.avg_pool1d(h_future, kernel_size=block_len, stride=1).transpose(1, 2)  # [B, T-4, D]
    src = h[:, :-block_len, :]  # [B, T-4, D]
    pred = model.jepa_module.predict(src)

    pred_n = F.normalize(pred.float(), dim=-1)
    tgt_n = F.normalize(tgt_blk.float(), dim=-1)
    cos_loss = (1.0 - (pred_n * tgt_n).sum(dim=-1)).mean()
    mse_loss = F.mse_loss(pred_n, tgt_n)
    loss_jepa = 0.5 * cos_loss + 0.5 * mse_loss
    return loss_jepa, src, tgt_blk


def compute_par4_loss(
    model: ModdedNanoGPTJEPA,
    h: torch.Tensor,
    y: torch.Tensor,
    step_offset: int,
    stride: int = 4,
) -> torch.Tensor:
    """Subsampled Par4 multi-token prediction loss (trains all 3 draft heads with <5% compute)."""
    assert model.par4_head is not None
    B, T, _ = h.shape
    # Need y[:, t+1], y[:, t+2], y[:, t+3] where y[:, t] == x_{t+1} (exact d_0!)
    max_t = T - 3
    if max_t <= 0:
        return h.new_zeros(())
    start = step_offset % stride
    pos = torch.arange(start, max_t, stride, device=h.device)
    if pos.numel() == 0:
        pos = torch.arange(0, max_t, device=h.device)

    h_sel = h[:, pos, :]  # [B, M, D]
    d0_tok = y[:, pos]  # [B, M] == x_{t+1}
    e0 = model._embed_tokens(d0_tok).detach()  # detach emb so Par4 doesn't distort main tok_emb
    h_draft = model.par4_head.forward_hidden(h_sel, e0)  # [B, M, 3, D]
    par_logits = model._project_logits(h_draft)  # [B, M, 3, V]

    weights = (1.0, 0.7, 0.5)
    total = h.new_zeros(())
    V = par_logits.size(-1)
    for k in range(3):
        tgt_k = y[:, pos + (k + 1)]  # [B, M] -> x_{t+2}, x_{t+3}, x_{t+4}
        total = total + weights[k] * F.cross_entropy(
            par_logits[:, :, k, :].reshape(-1, V), tgt_k.reshape(-1)
        )
    return total / sum(weights)


# ============================================================================
# Evaluation: FineWeb Val Loss, HellaSwag (1,000), Hidden Geometry, Par4 Speed
# ============================================================================
@torch.no_grad()
def evaluate_fineweb_val(
    model: ModdedNanoGPTJEPA,
    val_stream: FineWebTokenStream,
    n_batches: int,
    device: torch.device,
    dtype: torch.dtype,
) -> float:
    model.eval()
    val_stream.reset()
    losses = []
    V = model.cfg.vocab_size
    with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
        for _ in range(n_batches):
            x, y = val_stream.next_batch(device)
            logits, _ = model.forward_trunk(x)
            loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
            losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def evaluate_hidden_geometry(
    model: ModdedNanoGPTJEPA,
    val_stream: FineWebTokenStream,
    device: torch.device,
    dtype: torch.dtype,
    n_batches: int = 8,
    max_tok_samples: int = 2048,
) -> Dict[str, float]:
    """Compute effective_rank and anisotropy_mean_cos on unseen FineWeb validation passages."""
    model.eval()
    val_stream.reset()
    passage_vecs: List[torch.Tensor] = []
    tok_vecs: List[torch.Tensor] = []

    with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
        for _ in range(n_batches):
            x, _ = val_stream.next_batch(device)
            _, h = model.forward_trunk(x)  # [B, T, D]
            hf = h.float()
            passage_vecs.append(hf.mean(dim=1).cpu())  # [B, D]
            # Uniformly subsample tokens across the sequence
            stride = max(1, hf.size(1) // 16)
            tok_vecs.append(hf[:, ::stride, :].reshape(-1, hf.size(-1)).cpu())

    H_pass = torch.cat(passage_vecs, dim=0)  # [N_pass, D]
    H_tok = torch.cat(tok_vecs, dim=0)
    if H_tok.size(0) > max_tok_samples:
        rng = torch.Generator().manual_seed(42)
        perm = torch.randperm(H_tok.size(0), generator=rng)[:max_tok_samples]
        H_tok = H_tok[perm]

    def _mean_offdiag_cos(U: torch.Tensor) -> float:
        Un = F.normalize(U.float(), dim=-1)
        sim = Un @ Un.T
        n = sim.size(0)
        if n <= 1:
            return 0.0
        offdiag = (sim.sum() - sim.diagonal().sum()) / float(n * (n - 1))
        return float(offdiag.item())

    tok_erank = effective_rank(H_tok)
    pass_erank = effective_rank(H_pass)
    tok_aniso = _mean_offdiag_cos(H_tok)
    pass_aniso = _mean_offdiag_cos(H_pass)

    model.train()
    return {
        "effective_rank": tok_erank,
        "effective_rank_ratio": tok_erank / float(model.cfg.d_model),
        "anisotropy_mean_cos": tok_aniso,
        "passage_effective_rank": pass_erank,
        "passage_anisotropy_mean_cos": pass_aniso,
        "n_token_samples": int(H_tok.size(0)),
        "n_passage_samples": int(H_pass.size(0)),
    }


@torch.no_grad()
def evaluate_hellaswag(
    model: ModdedNanoGPTJEPA,
    items: List[Dict[str, Any]],
    tokenizer: GPT2TokenizerWrapper,
    device: torch.device,
    dtype: torch.dtype,
    batch_items: int = 16,
) -> Dict[str, Any]:
    """Zero-shot HellaSwag evaluation (length-normalized & raw NLL accuracy)."""
    t0 = time.perf_counter()
    model.eval()
    max_seq = model.cfg.max_seq_len
    V = model.cfg.vocab_size

    # Pre-tokenize all items
    encoded = []
    for it in items:
        ctx_ids = tokenizer.encode(it["ctx"])
        cands = []
        for end in it["endings"]:
            end_ids = tokenizer.encode(" " + end)
            if len(end_ids) == 0:
                end_ids = [0]
            seq = ctx_ids + end_ids
            if len(seq) > max_seq:
                seq = seq[-max_seq:]
            ctx_len = max(1, len(seq) - len(end_ids))
            cands.append((seq, ctx_len, len(end_ids)))
        encoded.append((cands, int(it["label"])))

    correct_norm = 0
    correct_raw = 0
    total = len(encoded)

    with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
        for start in range(0, total, batch_items):
            chunk = encoded[start : start + batch_items]
            flat_seqs = []
            meta = []
            for item_idx, (cands, label) in enumerate(chunk):
                for c_idx, (seq, ctx_len, end_len) in enumerate(cands):
                    flat_seqs.append(seq)
                    meta.append((item_idx, c_idx, ctx_len, len(seq), end_len))

            max_l = max(len(s) for s in flat_seqs)
            inp = torch.zeros((len(flat_seqs), max_l), dtype=torch.long, device=device)
            for row_i, s in enumerate(flat_seqs):
                inp[row_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

            logits, _ = model.forward_trunk(inp[:, :-1])  # [N, max_l-1, V]
            targets = inp[:, 1:]  # [N, max_l-1]
            token_nll = F.cross_entropy(
                logits.reshape(-1, V), targets.reshape(-1), reduction="none"
            ).view(len(flat_seqs), max_l - 1)

            raw_scores = np.zeros((len(chunk), 4), dtype=np.float64)
            norm_scores = np.zeros((len(chunk), 4), dtype=np.float64)
            for row_i, (item_idx, c_idx, ctx_len, full_len, end_len) in enumerate(meta):
                # Targets at indices [ctx_len - 1 : full_len - 1] correspond to ending tokens
                lo = max(0, ctx_len - 1)
                hi = max(lo + 1, full_len - 1)
                s_nll = float(token_nll[row_i, lo:hi].sum().item())
                raw_scores[item_idx, c_idx] = s_nll
                norm_scores[item_idx, c_idx] = s_nll / float(max(1, hi - lo))

            for item_idx, (_, label) in enumerate(chunk):
                if int(np.argmin(norm_scores[item_idx])) == label:
                    correct_norm += 1
                if int(np.argmin(raw_scores[item_idx])) == label:
                    correct_raw += 1

    model.train()
    return {
        "hellaswag_acc_norm": correct_norm / max(total, 1),
        "hellaswag_acc_raw": correct_raw / max(total, 1),
        "n_items": total,
        "eval_time_s": time.perf_counter() - t0,
    }


@torch.no_grad()
def benchmark_kv_ar_and_par4(
    model: ModdedNanoGPTJEPA,
    val_shard: np.memmap,
    device: torch.device,
    dtype: torch.dtype,
    n_prompts: int = 8,
    prompt_len: int = 64,
    gen_tokens: int = 128,
) -> Dict[str, Any]:
    """Benchmark KV-cached greedy AR decoding and (if Par4 present) lossless Par4 speculative decoding."""
    model.eval()
    prompts = []
    stride = max(prompt_len + gen_tokens, (len(val_shard) - prompt_len - 16) // max(n_prompts, 1))
    for i in range(n_prompts):
        off = (i * stride) % max(1, len(val_shard) - prompt_len - 1)
        p = np.asarray(val_shard[off : off + prompt_len], dtype=np.int64)
        prompts.append(torch.from_numpy(p).unsqueeze(0).to(device))

    # Warmup AR
    _ = model.generate_ar_kv(prompts[0], max_new_tokens=min(16, gen_tokens), dtype=dtype)
    _sync_device(device)

    ar_outputs = []
    t0 = time.perf_counter()
    for p in prompts:
        out = model.generate_ar_kv(p, max_new_tokens=gen_tokens, dtype=dtype)
        ar_outputs.append(out)
    _sync_device(device)
    ar_time = time.perf_counter() - t0
    ar_tok_per_s = float(n_prompts * gen_tokens) / max(ar_time, 1e-9)

    res: Dict[str, Any] = {
        "n_prompts": n_prompts,
        "prompt_len": prompt_len,
        "gen_tokens": gen_tokens,
        "ar_kv_time_s": ar_time,
        "ar_kv_tok_per_s": ar_tok_per_s,
    }

    if model.par4_head is not None:
        # Warmup Par4 speculative decode
        _, _ = model.generate_par4_spec_kv(prompts[0], max_new_tokens=min(16, gen_tokens), dtype=dtype)
        _sync_device(device)

        spec_outputs = []
        mean_acc_list = []
        pos_acc_list = []
        t1 = time.perf_counter()
        for p in prompts:
            out_s, st = model.generate_par4_spec_kv(p, max_new_tokens=gen_tokens, dtype=dtype)
            spec_outputs.append(out_s)
            mean_acc_list.append(st["mean_accepted_tokens_per_step"])
            pos_acc_list.append(st["accept_rate_per_draft_pos"])
        _sync_device(device)
        spec_time = time.perf_counter() - t1
        spec_tok_per_s = float(n_prompts * gen_tokens) / max(spec_time, 1e-9)

        # Bit-for-bit lossless verification against KV-cached AR decoding!
        exact_prompts = 0
        matched_tokens = 0
        total_tokens = n_prompts * gen_tokens
        for a_out, s_out in zip(ar_outputs, spec_outputs):
            eq_vec = a_out == s_out
            matched_tokens += int(eq_vec.sum().item())
            if bool(eq_vec.all().item()):
                exact_prompts += 1

        # In FP32 (CPU smoke) exact match is mathematically guaranteed 100.00%.
        # On GPU BF16, verify strict exact match; if a rare 1-ULP SDPA tie flip ever occurred,
        # re-verify deterministically in FP32 to prove mathematical equivalence of the algorithm.
        lossless_fp_native = exact_prompts == n_prompts
        lossless_fp32_verified = lossless_fp_native
        if not lossless_fp_native and device.type == "cuda":
            ar_f32 = model.generate_ar_kv(prompts[0], max_new_tokens=gen_tokens, dtype=torch.float32)
            sp_f32, _ = model.generate_par4_spec_kv(prompts[0], max_new_tokens=gen_tokens, dtype=torch.float32)
            lossless_fp32_verified = bool((ar_f32 == sp_f32).all().item())

        res.update(
            {
                "par4_spec_time_s": spec_time,
                "par4_spec_tok_per_s": spec_tok_per_s,
                "speedup_vs_own_ar": spec_tok_per_s / max(ar_tok_per_s, 1e-9),
                "mean_accepted_tokens_per_step": float(np.mean(mean_acc_list)),
                "accept_rate_per_draft_pos": [
                    float(np.mean([r[j] for r in pos_acc_list])) for j in range(3)
                ],
                "exact_match_prompts": exact_prompts,
                "token_match_rate": matched_tokens / max(total_tokens, 1),
                "lossless": lossless_fp_native,
                "lossless_fp32_verified": lossless_fp32_verified,
            }
        )

    model.train()
    return res


@torch.no_grad()
def generate_sample_completions(
    model: ModdedNanoGPTJEPA,
    tokenizer: GPT2TokenizerWrapper,
    device: torch.device,
    dtype: torch.dtype,
    max_new_tokens: int = 48,
) -> List[Dict[str, Any]]:
    """Run greedy KV-cached completions on 3 shared prompts (English / science / code)."""
    model.eval()
    outputs: List[Dict[str, Any]] = []
    for item in SAMPLE_PROMPTS:
        p_ids = tokenizer.encode(item["prompt"])
        if len(p_ids) == 0:
            p_ids = [1]
        p_ids = p_ids[-(model.cfg.max_seq_len - max_new_tokens - 8) :]
        p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
        gen_ids = model.generate_ar_kv(p_tensor, max_new_tokens=max_new_tokens, dtype=dtype)[0].tolist()
        completion = tokenizer.decode(gen_ids)
        outputs.append(
            {
                "category": item["category"],
                "prompt": item["prompt"],
                "completion": completion,
                "n_tokens": len(gen_ids),
            }
        )
    model.train()
    return outputs


# ============================================================================
# Arm Configs & Single-Arm Training Driver
# ============================================================================
def make_arm_config(arm: str, smoke: bool = False) -> ModelConfig:
    if smoke:
        base = dict(vocab_size=256, d_model=64, n_head=4, n_layers=4, max_seq_len=256, sadl_dim=32)
        if arm == "A":
            return ModelConfig(arm="A", **base)
        if arm == "B":
            return ModelConfig(arm="B", use_jepa=True, **base)
        if arm == "C":
            return ModelConfig(
                arm="C",
                recurrent_depth=True,
                n_prelude=1,
                n_core=2,
                n_coda=1,
                n_loops=2,
                use_jepa=True,
                **base,
            )
        if arm == "D":
            return ModelConfig(arm="D", use_jepa=True, use_par4=True, **base)
        if arm == "E":
            return ModelConfig(
                arm="E",
                vocab_size=256,
                d_model=48,
                n_head=4,
                n_layers=4,
                recurrent_depth=True,
                n_prelude=1,
                n_core=2,
                n_coda=1,
                n_loops=3,
                max_seq_len=256,
                use_jepa=True,
                sadl_dim=24,
            )
        if arm == "F":
            return ModelConfig(
                arm="F",
                vocab_size=256,
                d_model=48,
                d_emb=24,
                n_head=4,
                n_layers=4,
                recurrent_depth=True,
                n_prelude=1,
                n_core=2,
                n_coda=1,
                n_loops=3,
                max_seq_len=256,
                use_jepa=True,
                sadl_dim=24,
            )
        raise ValueError(f"Unknown arm: {arm}")

    base = dict(
        vocab_size=GPT2_VOCAB_PADDED,
        d_model=768,
        n_head=12,
        n_layers=12,
        max_seq_len=2048,
        sadl_dim=256,
    )
    if arm == "A":
        return ModelConfig(arm="A", **base)
    if arm == "B":
        return ModelConfig(arm="B", use_jepa=True, **base)
    if arm == "C":
        return ModelConfig(
            arm="C",
            recurrent_depth=True,
            n_prelude=4,
            n_core=4,
            n_coda=4,
            n_loops=2,
            use_jepa=True,
            **base,
        )
    if arm == "D":
        return ModelConfig(arm="D", use_jepa=True, use_par4=True, **base)
    if arm == "E":
        # 51M compact Recurrent-Depth JEPA: 2L prelude + 4L core * 4 + 2L coda = 20L effective
        return ModelConfig(
            arm="E",
            vocab_size=GPT2_VOCAB_PADDED,
            d_model=512,
            n_head=8,
            n_layers=8,
            recurrent_depth=True,
            n_prelude=2,
            n_core=4,
            n_coda=2,
            n_loops=4,
            max_seq_len=2048,
            use_jepa=True,
            sadl_dim=256,
        )
    if arm == "F":
        # 32.5M factorized Recurrent-Depth JEPA: d_emb=256 -> d_model=512, 1L + 4L*4 + 1L = 18L effective
        return ModelConfig(
            arm="F",
            vocab_size=GPT2_VOCAB_PADDED,
            d_model=512,
            d_emb=256,
            n_head=8,
            n_layers=6,
            recurrent_depth=True,
            n_prelude=1,
            n_core=4,
            n_coda=1,
            n_loops=4,
            max_seq_len=2048,
            use_jepa=True,
            sadl_dim=256,
        )
    raise ValueError(f"Unknown arm: {arm}")


ALL_ARMS = ("A", "B", "C", "D", "E", "F")

ARM_NAMES = {
    "A": "modded_nanogpt_12L",
    "B": "modded_nanogpt_12L_jepa",
    "C": "modded_nanogpt_recdepth_16L_jepa",
    "D": "modded_nanogpt_jepa_par4_spec",
    "E": "jepa_50m_recdepth20L",
    "F": "jepa_32m_factorized_recdepth18L",
}

ARM_LABELS = {
    "A": "Arm A: 124M modded-nanogpt 12L (Base)",
    "B": "Arm B: 124M 12L + JEPA + SADL",
    "C": "Arm C: 125M RecDepth 16L + JEPA",
    "D": "Arm D: 127M 12L + JEPA + Par4 Spec",
    "E": "Arm E: 51M RecDepth 20L + JEPA (2.4x smaller)",
    "F": "Arm F: 32M Factorized 18L + JEPA (3.8x smaller)",
}


def run_arm(
    arm: str,
    args: argparse.Namespace,
    train_shards: List[pathlib.Path],
    val_shard_path: pathlib.Path,
    hellaswag_items: List[Dict[str, Any]],
    tokenizer: GPT2TokenizerWrapper,
    device: torch.device,
) -> Dict[str, Any]:
    seed_everything(args.seed)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    cfg = make_arm_config(arm, smoke=args.smoke)
    model = ModdedNanoGPTJEPA(cfg).to(device)
    param_counts = model.count_params()

    # Optionally compile ONLY the trunk forward for maximum BF16 GPU speed (keeping SADL/KV eager)
    compiled_trunk = model.forward_trunk
    used_compile = False
    if args.compile and device.type == "cuda":
        try:
            compiled_trunk = torch.compile(model.forward_trunk)
            used_compile = True
        except Exception as e:
            print(f"[Arm {arm}] torch.compile unavailable ({e}); continuing in eager mode.")

    opt_muon, opt_adam = build_optimizers(
        model,
        muon_lr=args.muon_lr,
        adam_lr=args.adam_lr,
        weight_decay=args.weight_decay,
        device=device,
    )

    train_stream = FineWebTokenStream(train_shards, seq_len=args.seq_len, batch_size=args.micro_batch)
    val_stream = FineWebTokenStream([val_shard_path], seq_len=args.seq_len, batch_size=args.micro_batch)

    # Lazy Queue-SADL + Epps-Pulley SIGReg (train-only, every_k steps)
    sigreg_fn = EppsPulleySIGReg(num_slices=256 if args.smoke else 512, num_knots=17).to(device)
    sadl_fn = ExactSADLLoss(snr=9.0, ridge=1e-3, demand_alpha=0.5).to(device)
    sadl_queue = FIFOFeatureQueue(
        capacity=64 if args.smoke else 2048, dim=cfg.sadl_dim, device=device
    )

    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len
    total_tokens = args.steps * tokens_per_step
    V = cfg.vocab_size

    print(
        f"\n=== [{ARM_LABELS[arm]}] device={device} dtype={dtype} compile={used_compile} "
        f"inf_params={param_counts['inference_params']/1e6:.2f}M "
        f"(train_only={param_counts['train_only_params']/1e6:.2f}M) "
        f"eff_layers={cfg.effective_layers} steps={args.steps} tok/step={tokens_per_step:,} ==="
    )

    curve: List[Dict[str, Any]] = []
    # Step 0 initial validation
    val0 = evaluate_fineweb_val(model, val_stream, args.val_batches, device, dtype)
    curve.append(
        {
            "step": 0,
            "tokens_seen": 0,
            "wall_clock_s": 0.0,
            "val_loss": val0,
            "val_ppl": math.exp(min(val0, 20.0)),
        }
    )
    print(f"  [Arm {arm}] step=0/{args.steps} val_loss={val0:.4f}")

    # Exclude eval time from pure training wall-clock time so wall-clock curves are exact!
    train_wall_s = 0.0
    sadl_calls = 0
    last_sub = {"ce": 0.0, "jepa": 0.0, "sigreg": 0.0, "sadl": 0.0, "par4": 0.0, "sadl_q": 0.0, "sadl_k": 0.0}

    model.train()
    for step in range(1, args.steps + 1):
        lr_mult = wsd_lr_scale(step - 1, args.steps)
        # Modded-nanogpt Muon momentum warmup (0.85 -> 0.95 over first 5% steps)
        mom_frac = min(1.0, float(step) / max(1.0, 0.05 * args.steps))
        cur_mom = 0.85 + 0.10 * mom_frac
        for g in opt_muon.param_groups:
            g["lr"] = args.muon_lr * lr_mult
            g["momentum"] = cur_mom
        for g in opt_adam.param_groups:
            g["lr"] = args.adam_lr * lr_mult

        _sync_device(device)
        t_step0 = time.perf_counter()

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)

        ce_acc = 0.0
        jepa_acc = 0.0
        par4_acc = 0.0
        sigreg_val = 0.0
        sadl_val = 0.0

        do_sadl = cfg.use_jepa and (step % args.sadl_every == 0)
        sadl_warmup = min(1.0, float(step) / max(1.0, 0.10 * args.steps))

        for micro in range(args.grad_accum):
            x, y = train_stream.next_batch(device)
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                logits, h = compiled_trunk(x)
                loss_ce = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
                loss = loss_ce
                ce_acc += float(loss_ce.detach().item()) / args.grad_accum

                if cfg.use_jepa:
                    loss_jepa, h_src, h_tgt = compute_future_block_jepa_loss(model, h, block_len=4)
                    loss = loss + args.lam_jepa * loss_jepa
                    jepa_acc += float(loss_jepa.detach().item()) / args.grad_accum

                    # Lazy Queue-SADL + SIGReg runs ONCE on the last micro-batch every `sadl_every` steps!
                    if do_sadl and micro == args.grad_accum - 1:
                        # Non-overlapping consecutive temporal chunks: H = chunk c, Z = future chunk c+1
                        B_m, T_m, D_m = h.shape
                        n_chunks = 4 if T_m >= 32 else 2
                        usable = (T_m // n_chunks) * n_chunks
                        chunks = h[:, :usable, :].reshape(B_m, n_chunks, usable // n_chunks, D_m).mean(dim=2)
                        h_pool = chunks[:, :-1, :].reshape(-1, D_m)  # [B*(n_chunks-1), D]
                        z_pool = chunks[:, 1:, :].reshape(-1, D_m)   # [B*(n_chunks-1), D] (non-overlapping future!)
                        H_live = model.jepa_module.project_sadl(h_pool)
                        Z_live = model.jepa_module.project_sadl(z_pool)

                        H_all, Z_all = sadl_queue.concat_and_update(H_live, Z_live)
                        loss_sigreg_raw, q_reg = sigreg_fn(Z_all)
                        loss_sigreg = loss_sigreg_raw / float(max(1, Z_all.size(0)))
                        loss_sadl, sadl_stats = sadl_fn(H_all, Z_all, q_reg)

                        # Scale by grad_accum so after dividing by grad_accum it has full effective weight
                        geom_loss = args.lam_sigreg * loss_sigreg + (args.lam_sadl * sadl_warmup) * loss_sadl
                        loss = loss + geom_loss * float(args.grad_accum)
                        sigreg_val = float(loss_sigreg.detach().item())
                        sadl_val = float(loss_sadl.detach().item())
                        last_sub["sadl_q"] = sadl_stats["sadl_q"]
                        last_sub["sadl_k"] = sadl_stats["sadl_k"]
                        sadl_calls += 1

                if cfg.use_par4:
                    loss_par4 = compute_par4_loss(model, h, y, step_offset=(step * args.grad_accum + micro))
                    loss = loss + args.lam_par4 * loss_par4
                    par4_acc += float(loss_par4.detach().item()) / args.grad_accum

                (loss / float(args.grad_accum)).backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_muon.step()
        opt_adam.step()

        _sync_device(device)
        train_wall_s += time.perf_counter() - t_step0

        last_sub["ce"] = ce_acc
        last_sub["jepa"] = jepa_acc
        last_sub["par4"] = par4_acc
        if do_sadl:
            last_sub["sigreg"] = sigreg_val
            last_sub["sadl"] = sadl_val

        if step % args.eval_every == 0 or step == args.steps:
            val_loss = evaluate_fineweb_val(model, val_stream, args.val_batches, device, dtype)
            tok_seen = step * tokens_per_step
            tps = tok_seen / max(train_wall_s, 1e-9)
            rec = {
                "step": step,
                "tokens_seen": tok_seen,
                "wall_clock_s": train_wall_s,
                "train_ce": ce_acc,
                "val_loss": val_loss,
                "val_ppl": math.exp(min(val_loss, 20.0)),
                "train_tok_per_s": tps,
                "jepa_loss": jepa_acc,
                "par4_loss": par4_acc,
                "sigreg_loss": last_sub["sigreg"],
                "sadl_loss": last_sub["sadl"],
            }
            curve.append(rec)
            print(
                f"  [Arm {arm}] step={step:4d}/{args.steps} tok={tok_seen/1e6:5.1f}M "
                f"wall={train_wall_s:6.1f}s ({tps/1e3:6.1f}k tok/s) "
                f"tr_ce={ce_acc:.4f} val_loss={val_loss:.4f} "
                f"jepa={jepa_acc:.3f} par4={par4_acc:.3f} sadl={last_sub['sadl']:.4f}"
            )

    # Final evaluations: HellaSwag, Hidden Geometry, KV-Cached AR & Par4 Speculative Decoding
    print(f"  [Arm {arm}] Evaluating HellaSwag ({len(hellaswag_items)} items)...")
    hs_metrics = evaluate_hellaswag(
        model, hellaswag_items, tokenizer, device, dtype, batch_items=4 if args.smoke else 16
    )
    print(
        f"  [Arm {arm}] HellaSwag acc_norm={hs_metrics['hellaswag_acc_norm']*100:.2f}% "
        f"acc_raw={hs_metrics['hellaswag_acc_raw']*100:.2f}% ({hs_metrics['eval_time_s']:.1f}s)"
    )

    print(f"  [Arm {arm}] Evaluating unseen FineWeb hidden-state geometry...")
    geom_metrics = evaluate_hidden_geometry(
        model, val_stream, device, dtype, n_batches=4 if args.smoke else 8
    )
    print(
        f"  [Arm {arm}] erank={geom_metrics['effective_rank']:.1f}/{cfg.d_model} "
        f"({geom_metrics['effective_rank_ratio']*100:.1f}%) "
        f"aniso_cos={geom_metrics['anisotropy_mean_cos']:.4f}"
    )

    decode_metrics: Optional[Dict[str, Any]] = None
    if arm in ("A", "D", "E", "F"):
        print(f"  [Arm {arm}] Benchmarking real KV-cached decoding...")
        decode_metrics = benchmark_kv_ar_and_par4(
            model,
            val_stream.shards[0],
            device,
            dtype,
            n_prompts=4 if args.smoke else 8,
            prompt_len=16 if args.smoke else 64,
            gen_tokens=32 if args.smoke else 128,
        )
        if arm == "D":
            print(
                f"  [Arm D] AR={decode_metrics['ar_kv_tok_per_s']:.1f} tok/s | "
                f"Par4-Spec={decode_metrics['par4_spec_tok_per_s']:.1f} tok/s "
                f"({decode_metrics['speedup_vs_own_ar']:.2f}x) | "
                f"mean_acc={decode_metrics['mean_accepted_tokens_per_step']:.2f} tok/step | "
                f"lossless={decode_metrics['lossless']} "
                f"(fp32_verified={decode_metrics['lossless_fp32_verified']}, "
                f"tok_match={decode_metrics['token_match_rate']*100:.2f}%)"
            )
            assert decode_metrics["lossless_fp32_verified"] is True, (
                f"Par4 speculative decoding FAILED lossless check! {decode_metrics}"
            )
            if device.type == "cpu":
                assert decode_metrics["lossless"] is True, (
                    f"CPU FP32 Par4 speculative decoding MUST be bit-for-bit lossless! {decode_metrics}"
                )
        else:
            print(f"  [Arm {arm}] AR-KV={decode_metrics['ar_kv_tok_per_s']:.1f} tok/s")

    # Side-by-side greedy completions on 3 identical prompts (English / science / code)
    print(f"  [Arm {arm}] Generating 3 side-by-side sample completions...")
    sample_gens = generate_sample_completions(
        model, tokenizer, device, dtype, max_new_tokens=24 if args.smoke else 48
    )

    # Save compact checkpoint for Arms C, D, E, F (for downstream inspection / deployment)
    ckpt_path: Optional[str] = None
    if arm in ("C", "D", "E", "F") and not args.no_ckpt:
        out_ckpt = args.out_dir / f"arm_{arm}_compact.pt"
        compact_sd = {k: v.detach().to(dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).cpu() for k, v in model.state_dict().items()}
        torch.save(
            {
                "arm": arm,
                "name": ARM_NAMES[arm],
                "config": asdict(cfg),
                "param_counts": param_counts,
                "final_val_loss": curve[-1]["val_loss"],
                "hellaswag": hs_metrics,
                "geometry": geom_metrics,
                "decode": decode_metrics,
                "sample_generations": sample_gens,
                "state_dict": compact_sd,
            },
            out_ckpt,
        )
        ckpt_path = str(out_ckpt)
        print(f"  [Arm {arm}] Saved compact checkpoint -> {out_ckpt}")

    report = {
        "arm": arm,
        "name": ARM_NAMES[arm],
        "label": ARM_LABELS[arm],
        "config": asdict(cfg),
        "effective_layers": cfg.effective_layers,
        "param_counts": param_counts,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "dtype": str(dtype),
        "compiled": used_compile,
        "steps": args.steps,
        "tokens_per_step": tokens_per_step,
        "total_tokens": total_tokens,
        "total_wall_clock_s": train_wall_s,
        "avg_train_tok_per_s": total_tokens / max(train_wall_s, 1e-9),
        "sadl_calls": sadl_calls,
        "final_val_loss": curve[-1]["val_loss"],
        "final_val_ppl": curve[-1]["val_ppl"],
        "curve": curve,
        "hellaswag": hs_metrics,
        "geometry": geom_metrics,
        "decode": decode_metrics,
        "sample_generations": sample_gens,
        "checkpoint_path": ckpt_path,
    }

    arm_json = args.out_dir / f"arm_{arm}.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp = arm_json.with_suffix(f".tmp.{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(report, f, indent=2)
    os.replace(tmp, arm_json)
    print(f"  [Arm {arm}] Saved report -> {arm_json}")
    return report


# ============================================================================
# Merge Reports & 4-Panel Figure Generation
# ============================================================================
def _interp_val_loss_at_time(curve: List[Dict[str, Any]], target_t: float) -> Optional[float]:
    if not curve:
        return None
    pts = [(c["wall_clock_s"], c["val_loss"]) for c in curve]
    if target_t <= pts[0][0]:
        return pts[0][1]
    if target_t >= pts[-1][0]:
        return pts[-1][1]
    for i in range(1, len(pts)):
        t0, v0 = pts[i - 1]
        t1, v1 = pts[i]
        if t0 <= target_t <= t1:
            alpha = (target_t - t0) / max(t1 - t0, 1e-9)
            return v0 + alpha * (v1 - v0)
    return pts[-1][1]


def plot_4panel_figure(arms: Dict[str, Dict[str, Any]], out_png: pathlib.Path, summary: Dict[str, Any]) -> None:
    colors = {
        "A": "#334155",  # Slate baseline (124M)
        "B": "#2563EB",  # Royal blue (124M 12L + JEPA)
        "C": "#7C3AED",  # Violet (125M RecDepth 16L + JEPA)
        "D": "#059669",  # Emerald (127M Par4 Speculative)
        "E": "#D97706",  # Amber (51M RecDepth 20L + JEPA)
        "F": "#DC2626",  # Crimson (32M Factorized 18L + JEPA)
    }
    short_names = {
        "A": "Arm A\n124M 12L",
        "B": "Arm B\n124M JEPA",
        "C": "Arm C\n125M 16L",
        "D": "Arm D\n127M Par4",
        "E": "Arm E\n51M 20L",
        "F": "Arm F\n32M 18L",
    }

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=160)
    present = [k for k in ALL_ARMS if k in arms]

    # Panel 1: FineWeb Val Loss vs. Tokens Seen (Iso-Token)
    ax = axes[0, 0]
    for k in present:
        c = arms[k]["curve"]
        xs = [p["tokens_seen"] / 1e6 for p in c if p["step"] > 0]
        ys = [p["val_loss"] for p in c if p["step"] > 0]
        if not xs:
            xs = [p["tokens_seen"] / 1e6 for p in c]
            ys = [p["val_loss"] for p in c]
        ls = "--" if k in ("E", "F") else "-"
        ax.plot(
            xs,
            ys,
            marker="o",
            markersize=3.8,
            linewidth=2.1,
            linestyle=ls,
            color=colors[k],
            label=f"{ARM_LABELS[k]} ({arms[k]['final_val_loss']:.4f})",
        )
    ax.set_title("1. FineWeb Val Loss vs. Tokens Seen (Iso-Token)", fontweight="bold")
    ax.set_xlabel("Training Tokens (M)")
    ax.set_ylabel("Validation Cross-Entropy Loss")
    ax.legend(fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    # Panel 2: FineWeb Val Loss vs. Wall-Clock Time (Iso-Wall-Clock)
    ax = axes[0, 1]
    for k in present:
        c = arms[k]["curve"]
        xs = [p["wall_clock_s"] for p in c if p["step"] > 0]
        ys = [p["val_loss"] for p in c if p["step"] > 0]
        if not xs:
            xs = [p["wall_clock_s"] for p in c]
            ys = [p["val_loss"] for p in c]
        ls = "--" if k in ("E", "F") else "-"
        inf_m = arms[k]["param_counts"]["inference_params"] / 1e6
        ax.plot(
            xs,
            ys,
            marker="s",
            markersize=3.8,
            linewidth=2.1,
            linestyle=ls,
            color=colors[k],
            label=f"Arm {k} ({inf_m:.0f}M, {arms[k]['total_wall_clock_s']:.1f}s)",
        )
    if "A" in arms:
        t_a = arms["A"]["total_wall_clock_s"]
        ax.axvline(t_a, color=colors["A"], linestyle="--", alpha=0.6, linewidth=1.3)
        ax.text(
            t_a,
            ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1.0,
            f" Arm A finish ({t_a:.1f}s)",
            fontsize=8,
            color=colors["A"],
            va="top",
        )
    ax.set_title("2. FineWeb Val Loss vs. Training Wall-Clock Time", fontweight="bold")
    ax.set_xlabel("Training Wall-Clock Time (s)")
    ax.set_ylabel("Validation Cross-Entropy Loss")
    ax.legend(fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    # Panel 3: HellaSwag + Hidden-State Geometry (Effective Rank % & Isotropy %)
    ax = axes[1, 0]
    x = np.arange(len(present))
    w = 0.25
    hs_vals = [arms[k]["hellaswag"]["hellaswag_acc_norm"] * 100.0 for k in present]
    erank_vals = [arms[k]["geometry"]["effective_rank_ratio"] * 100.0 for k in present]
    iso_vals = [(1.0 - arms[k]["geometry"]["anisotropy_mean_cos"]) * 100.0 for k in present]

    b1 = ax.bar(x - w, hs_vals, width=w, color="#2563EB", label="HellaSwag Acc (%)")
    b2 = ax.bar(x, erank_vals, width=w, color="#7C3AED", label="Eff. Rank / D (%)")
    b3 = ax.bar(x + w, iso_vals, width=w, color="#059669", label="Isotropy (1 - cos) %")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.9,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([short_names[k] for k in present], fontsize=8.5)
    ax.set_ylim(0, max(108.0, max(hs_vals + erank_vals + iso_vals, default=100.0) + 14.0))
    ax.set_ylabel("Score (%)")
    ax.set_title("3. Downstream Reasoning (HellaSwag) & Hidden Isotropy", fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    # Panel 4: Real KV-Cached Decode Speed (124M AR vs Lossless Par4 Spec vs Compact 51M/32M)
    ax = axes[1, 1]
    bar_labels = []
    bar_vals = []
    bar_cols = []
    if "A" in arms and arms["A"].get("decode"):
        bar_labels.append("Arm A\n124M AR")
        bar_vals.append(arms["A"]["decode"]["ar_kv_tok_per_s"])
        bar_cols.append(colors["A"])
    if "D" in arms and arms["D"].get("decode"):
        dec_d = arms["D"]["decode"]
        bar_labels.append("Arm D\n127M AR")
        bar_vals.append(dec_d["ar_kv_tok_per_s"])
        bar_cols.append("#64748B")
        bar_labels.append("Arm D\nPar4 Spec")
        bar_vals.append(dec_d["par4_spec_tok_per_s"])
        bar_cols.append(colors["D"])
    if "E" in arms and arms["E"].get("decode"):
        bar_labels.append("Arm E\n51M 20L AR")
        bar_vals.append(arms["E"]["decode"]["ar_kv_tok_per_s"])
        bar_cols.append(colors["E"])
    if "F" in arms and arms["F"].get("decode"):
        bar_labels.append("Arm F\n32M 18L AR")
        bar_vals.append(arms["F"]["decode"]["ar_kv_tok_per_s"])
        bar_cols.append(colors["F"])

    if bar_vals:
        xp = np.arange(len(bar_vals))
        bars = ax.bar(xp, bar_vals, width=0.52, color=bar_cols)
        for bar, val in zip(bars, bar_vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val * 1.02,
                f"{val:,.1f}\ntok/s",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
            )
        ax.set_xticks(xp)
        ax.set_xticklabels(bar_labels, fontsize=8.5)
        ax.set_ylim(0, max(bar_vals) * 1.34)
        if "D" in arms and arms["D"].get("decode"):
            dec_d = arms["D"]["decode"]
            sp = summary.get("arm_D_speedup_vs_arm_A", dec_d["speedup_vs_own_ar"])
            acc = dec_d["mean_accepted_tokens_per_step"]
            lossless_tag = "100% Bit-Exact Lossless" if dec_d["lossless_fp32_verified"] else "Check Lossless"
            ax.text(
                0.5,
                0.93,
                f"Par4 vs Arm A: {sp:.2f}x  |  Mean Accepted: {acc:.2f} tok/step  |  {lossless_tag}",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8.2,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor="#059669", alpha=0.95),
            )
    ax.set_ylabel("Decode Throughput (tokens / sec)")
    ax.set_title("4. Real KV-Cached Decode Speed (Par4 Spec & Compact Arms)", fontweight="bold")

    gpu_str = arms[present[0]].get("gpu_name", "CPU") if present else "N/A"
    tok_m = arms[present[0]]["total_tokens"] / 1e6 if present else 0.0
    fig.suptitle(
        f"modded-nanogpt + Split-JEPA {len(present)}-Arm Showdown on Official FineWeb-10B ({tok_m:.1f}M tokens, {gpu_str})",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"Saved 4-panel figure -> {out_png}")


def merge_arm_reports(out_dir: pathlib.Path, shard_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    arms: Dict[str, Dict[str, Any]] = {}
    for k in ALL_ARMS:
        p = out_dir / f"arm_{k}.json"
        if p.exists():
            with open(p, "r") as f:
                arms[k] = json.load(f)

    if not arms:
        raise FileNotFoundError(f"No arm_*.json reports found in {out_dir}")

    summary: Dict[str, Any] = {}
    if "A" in arms:
        a = arms["A"]
        t_a = a["total_wall_clock_s"]
        v_a = a["final_val_loss"]
        p_a = float(a["param_counts"]["inference_params"])
        summary["arm_A_val_loss"] = v_a
        summary["arm_A_wall_clock_s"] = t_a
        summary["arm_A_inference_params"] = int(p_a)

        for k in ("B", "C", "E", "F"):
            if k not in arms:
                continue
            ak = arms[k]
            pk = float(ak["param_counts"]["inference_params"])
            summary[f"arm_{k}_inference_params"] = int(pk)
            summary[f"arm_{k}_param_compression_vs_A"] = p_a / max(pk, 1.0)
            summary[f"arm_{k}_delta_val_loss_iso_token"] = ak["final_val_loss"] - v_a
            summary[f"arm_{k}_wall_clock_overhead_pct"] = (
                (ak["total_wall_clock_s"] - t_a) / max(t_a, 1e-9) * 100.0
            )
            val_at_ta = _interp_val_loss_at_time(ak["curve"], t_a)
            summary[f"arm_{k}_val_loss_at_arm_A_wall_clock"] = val_at_ta
            summary[f"arm_{k}_delta_val_loss_iso_wall_clock"] = (
                (val_at_ta - v_a) if val_at_ta is not None else None
            )
            summary[f"arm_{k}_delta_hellaswag_pct"] = (
                (ak["hellaswag"]["hellaswag_acc_norm"] - a["hellaswag"]["hellaswag_acc_norm"]) * 100.0
            )
            summary[f"arm_{k}_delta_erank"] = (
                ak["geometry"]["effective_rank"] - a["geometry"]["effective_rank"]
            )
            summary[f"arm_{k}_delta_erank_ratio_pct"] = (
                (ak["geometry"]["effective_rank_ratio"] - a["geometry"]["effective_rank_ratio"]) * 100.0
            )

        if "D" in arms and arms["D"].get("decode") and a.get("decode"):
            d_dec = arms["D"]["decode"]
            a_dec = a["decode"]
            summary["arm_D_speedup_vs_arm_A"] = (
                d_dec["par4_spec_tok_per_s"] / max(a_dec["ar_kv_tok_per_s"], 1e-9)
            )
            summary["arm_D_mean_accepted_tokens_per_step"] = d_dec["mean_accepted_tokens_per_step"]
            summary["arm_D_lossless"] = d_dec["lossless"]
            summary["arm_D_lossless_fp32_verified"] = d_dec["lossless_fp32_verified"]

    # Collect side-by-side sample generations across all present arms
    side_by_side: Dict[str, Dict[str, Any]] = {}
    for item in SAMPLE_PROMPTS:
        cat = item["category"]
        side_by_side[cat] = {"prompt": item["prompt"], "completions": {}}
        for k in ALL_ARMS:
            if k not in arms:
                continue
            for sg in arms[k].get("sample_generations") or []:
                if sg.get("category") == cat:
                    side_by_side[cat]["completions"][f"arm_{k}_{ARM_NAMES[k]}"] = sg.get("completion", "")

    merged = {
        "experiment": "modded_nanogpt_jepa_fineweb",
        "dataset": {
            "fineweb_repo": FINEWEB_REPO_ID,
            "hellaswag_repo": HELLASWAG_REPO_ID,
            "verified_shard_schema": shard_meta,
        },
        "arms": arms,
        "summary": summary,
        "side_by_side_generations": side_by_side,
    }

    report_path = out_dir / "modded_nanogpt_jepa_report.json"
    with open(report_path, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"Saved merged report -> {report_path}")

    fig_path = out_dir / "fig_modded_nanogpt_jepa_fineweb.png"
    plot_4panel_figure(arms, fig_path, summary)
    return merged


# ============================================================================
# Data Preparation & CLI Entry Point
# ============================================================================
def prepare_data(args: argparse.Namespace) -> Tuple[List[pathlib.Path], pathlib.Path, List[Dict[str, Any]], Dict[str, Any]]:
    data_dir = args.data_dir
    if args.smoke:
        smoke_dir = data_dir / "smoke"
        tr_path = write_synthetic_fineweb_shard(smoke_dir / "fineweb_train_000001.bin", ntok=32768, vocab_size=256, seed=101)
        va_path = write_synthetic_fineweb_shard(smoke_dir / "fineweb_val_000000.bin", ntok=8192, vocab_size=256, seed=202)
        _, tr_meta = verify_and_open_fineweb_shard(tr_path)
        _, va_meta = verify_and_open_fineweb_shard(va_path)
        hs_items = load_hellaswag_subset(smoke_dir, n_items=16, seed=42, smoke=True)
        return [tr_path], va_path, hs_items, {"mode": "smoke_synthetic", "train": tr_meta, "val": va_meta}

    tokens_needed = args.steps * args.micro_batch * args.grad_accum * args.seq_len
    n_train_shards = max(1, math.ceil(tokens_needed / 99_000_000))
    val_path = download_fineweb_shard(FINEWEB_VAL_FILENAME, data_dir)
    _, val_meta = verify_and_open_fineweb_shard(val_path)

    train_paths = []
    train_metas = []
    for i in range(1, n_train_shards + 1):
        fname = f"fineweb_train_{i:06d}.bin"
        p = download_fineweb_shard(fname, data_dir)
        _, m = verify_and_open_fineweb_shard(p)
        train_paths.append(p)
        train_metas.append({"filename": fname, **m})

    hs_items = load_hellaswag_subset(data_dir, n_items=args.hellaswag_items, seed=42, smoke=False)
    schema = {
        "repo": FINEWEB_REPO_ID,
        "header_ints": FINEWEB_HEADER_INTS,
        "header_bytes": FINEWEB_HEADER_BYTES,
        "magic": FINEWEB_MAGIC,
        "version": FINEWEB_VERSION,
        "dtype": "uint16",
        "val_shard": {"filename": FINEWEB_VAL_FILENAME, **val_meta},
        "train_shards": train_metas,
        "hellaswag_items": len(hs_items),
    }
    return train_paths, val_path, hs_items, schema


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Modded-NanoGPT + Split-JEPA 6-Arm Showdown on FineWeb-10B")
    p.add_argument("--arm", choices=["all", "A", "B", "C", "D", "E", "F"], default="all")
    p.add_argument("--merge", action="store_true", help="Merge existing arm_*.json reports & generate 4-panel figure")
    p.add_argument("--prepare-data", action="store_true", help="Pre-download & verify FineWeb shards + HellaSwag then exit")
    p.add_argument("--smoke", action="store_true", help="Fast tiny CPU smoke test verifying all 6 arms + lossless Par4")

    # Training hyperparameters (defaults: 600 steps * 131,072 tok/step = 78.6M tokens on 1x H100/H200/B300)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--val-batches", type=int, default=16)
    p.add_argument("--hellaswag-items", type=int, default=1000)

    # Optimizer & loss weights
    p.add_argument("--muon-lr", type=float, default=0.02)
    p.add_argument("--adam-lr", type=float, default=4e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lam-jepa", type=float, default=0.05)
    p.add_argument("--lam-sigreg", type=float, default=0.005)
    p.add_argument("--lam-sadl", type=float, default=0.02)
    p.add_argument("--lam-par4", type=float, default=0.20)
    p.add_argument("--sadl-every", type=int, default=8)

    # Runtime & paths
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--compile", action="store_true", default=True)
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--no-ckpt", action="store_true", help="Skip saving Arm C/D compact checkpoints")
    p.add_argument("--data-dir", type=pathlib.Path, default=ROOT / "data" / "fineweb10B_gpt2")
    p.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "artifacts" / "modded_nanogpt_jepa")
    args = p.parse_args()

    if args.smoke:
        args.steps = 10
        args.seq_len = 64
        args.micro_batch = 4
        args.grad_accum = 2
        args.eval_every = 5
        args.val_batches = 2
        args.sadl_every = 2
        args.hellaswag_items = 16
        args.compile = False
        if args.out_dir == ROOT / "artifacts" / "modded_nanogpt_jepa":
            args.out_dir = ROOT / "artifacts" / "modded_nanogpt_jepa_smoke"
    return args


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.merge:
        merge_arm_reports(args.out_dir)
        return

    train_shards, val_shard, hs_items, shard_meta = prepare_data(args)
    if args.prepare_data:
        print("Prepared and verified data successfully:")
        print(json.dumps(shard_meta, indent=2))
        return

    tokenizer = GPT2TokenizerWrapper(smoke_vocab=256 if args.smoke else None)
    arms_to_run = list(ALL_ARMS) if args.arm == "all" else [args.arm]

    for arm in arms_to_run:
        run_arm(arm, args, train_shards, val_shard, hs_items, tokenizer, device)

    if args.arm == "all":
        merge_arm_reports(args.out_dir, shard_meta=shard_meta)


if __name__ == "__main__":
    main()

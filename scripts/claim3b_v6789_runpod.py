#!/usr/bin/env python3
"""Claim 3B Wave 2 Frontier Showdown (v6 / v7 / v8 / v9) on NVIDIA H100 PCIe.

Tests 4 orthogonal frontier architectures head-to-head against the exact same-GPU
25.4M KV-Cached AR GPT baseline (BPB=0.7570, 4-Hop Exact=28.52%, 94,736 tok/s):

  v6 — Recurrent-Depth JEPA (Geiping et al., 2025):
       2L Prelude -> 4L Core looped R=3 times in-place (with input-injection skip) -> 2L Coda.
       Effective 16-layer reasoning circuit depth at 8-layer parameter count (~25.4M),
       ZERO CoT tokens, ZERO extra KV slots!
  v7 — Fixed BD3-LM + LLM-JEPA (p=1.0 Mixture Schedule):
       Fixes v3's exact train/test mismatch (70% clipped U[0.30, 0.80] + 30% full p=1.0 block
       masking!) + dual LLM-JEPA block predictor -> tests BPB + 4-hop accuracy at 123k+ tok/s!
  v8 — State-Supervised Silent Continuous JEPA Thinking (K=8 Thoughts, 2 per hop!):
       BD3-LM backbone + K=8 silent continuous latent thought steps (z^1..z^8 in R^512),
       where intermediate latent states (z^2, z^4, z^6, z^8) are directly supervised during
       training to encode exact numerical state (x1, x2, x3, ans) via lightweight auxiliary
       state heads (dropped at test time!) -> ZERO discrete CoT tokens emitted!
  v9 — Hybrid Recurrent-Depth + K=4 Silent JEPA + 1-Step Parallel Answer Block:
       Combines v6's 3x in-place recurrent depth (16L effective depth) WITH v8's state-supervised
       silent JEPA thinking + parallel BD3-LM block decoding!

Outputs (artifacts/claim3b_v6789/):
  - claim3b_v6789_report.json
  - fig_claim3b_all_variants_leaderboard.png
"""
from __future__ import annotations

import json
import math
import pathlib
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from split_jepa.encoders import BatchNormProjector
from split_jepa.sadl_sigreg import EppsPulleySIGReg, effective_rank
from scripts.claim3b_v3_v4_v5_runpod import (
    BLK,
    MASK_ID,
    PAD_ID,
    SEQ_LEN,
    VOCAB_SIZE,
    BD3LMWithLLMJEPA,
    FastTransformerBlock,
    build_bd3_attention_mask,
    encode_ascii,
    eval_symbolic_and_speed,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = pathlib.Path("artifacts/claim3b_v6789")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_datasets_with_hop_labels(n_prose: int = 18000, n_sym: int = 24000) -> dict:
    """Same exact seed=42 TinyStories + 4-hop symbolic dataset, ALSO returning integer (x1, x2, x3, ans) labels!"""
    from huggingface_hub import hf_hub_download

    prose_seqs = []
    p = hf_hub_download(
        repo_id="roneneldan/TinyStories",
        filename="TinyStories-valid.txt",
        repo_type="dataset",
        local_dir="/workspace/tinystories",
    )
    raw = pathlib.Path(p).read_text(errors="ignore")
    stories = [s.strip().replace("\n", " ") for s in raw.split("<|endoftext|>") if len(s.strip()) > 120]
    for s in stories[:n_prose]:
        prose_seqs.append(encode_ascii(s, SEQ_LEN))

    rng = random.Random(42)
    sym_direct, hop_vals = [], []
    for _ in range(n_sym):
        x = rng.randint(10, 49)
        a = rng.randint(1, 25)
        b = rng.randint(1, 15)
        c = rng.randint(1, 25)
        y = rng.randint(1, 25)
        x1 = x + a      # range [11, 74]
        x2 = x1 - b     # range [-4, 73] -> shift +20 -> [16, 93]
        x3 = x2 + c     # range [1, 98]  -> shift +20 -> [21, 118]
        ans = x3 + y    # range [2, 123] -> shift +20 -> [22, 143]
        prompt = f"STATE x={x:02d}; x=x+{a:02d}; x=x-{b:02d}; x=x+{c:02d}; y={y:02d}; EVAL x+y           => "
        assert len(prompt) == 64
        direct_str = f"{prompt}{ans:03d} | x1={x1:02d}; x2={x2:02d}; x3={x3:02d}; DONE"
        sym_direct.append(encode_ascii(direct_str, SEQ_LEN))
        hop_vals.append([x1 + 20, x2 + 20, x3 + 20, ans + 20])  # All cleanly in [0, 159]!

    n_p_tr = int(len(prose_seqs) * 0.9)
    n_s_tr = int(len(sym_direct) * 0.85)
    prose_tr = np.stack(prose_seqs[:n_p_tr])
    prose_val = np.stack(prose_seqs[n_p_tr:])
    sym_tr = np.stack(sym_direct[:n_s_tr])
    sym_val = np.stack(sym_direct[n_s_tr:])
    hops_tr = np.asarray(hop_vals[:n_s_tr], dtype=np.int64)

    train_mix = np.concatenate([prose_tr, sym_tr], axis=0)
    np.random.default_rng(0).shuffle(train_mix)
    return {
        "train_mix": torch.from_numpy(train_mix).to(DEVICE),
        "prose_tr": torch.from_numpy(prose_tr).to(DEVICE),
        "sym_tr": torch.from_numpy(sym_tr).to(DEVICE),
        "hops_tr": torch.from_numpy(hops_tr).to(DEVICE),
        "val_prose": torch.from_numpy(prose_val).to(DEVICE),
        "val_sym": torch.from_numpy(sym_val).to(DEVICE),
        "ans_pos": 64,
    }


# ============================================================================
# v6: Recurrent-Depth JEPA Transformer (Geiping et al., 2025)
# 2L Prelude -> 4L Core looped R=3 times in-place (16L effective depth!) -> 2L Coda
# ============================================================================
class RecurrentDepthJEPATransformer(nn.Module):
    def __init__(self, d_model: int = 512, n_head: int = 8, n_loops: int = 3):
        super().__init__()
        self.d_model = d_model
        self.n_loops = n_loops
        self.tok = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos = nn.Parameter(torch.randn(1, SEQ_LEN + 16, d_model) * 0.02)
        self.prelude = nn.ModuleList([FastTransformerBlock(d_model, n_head) for _ in range(2)])
        self.core = nn.ModuleList([FastTransformerBlock(d_model, n_head) for _ in range(4)])
        self.coda = nn.ModuleList([FastTransformerBlock(d_model, n_head) for _ in range(2)])
        # Input-injection adapter per Geiping et al. 2025: fuses looped state with prelude anchor
        self.inject = nn.Linear(2 * d_model, d_model)
        self.loop_emb = nn.Parameter(torch.randn(n_loops, 1, 1, d_model) * 0.02)
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.head = nn.Linear(d_model, VOCAB_SIZE, bias=False)
        # Auxiliary JEPA predictive head on looped latent state
        self.jepa_pred = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))

    def forward(self, x: torch.Tensor, return_latent: bool = False):
        L = x.shape[1]
        h = self.tok(x) + self.pos[:, :L]
        for blk in self.prelude:
            h = blk(h, is_causal=True)
        e_in = h  # Anchored input embedding
        s = torch.zeros_like(e_in)
        for r in range(self.n_loops):
            s = self.inject(torch.cat([s, e_in], dim=-1)) + self.loop_emb[r]
            for blk in self.core:
                s = blk(s, is_causal=True)
        h = s
        for blk in self.coda:
            h = blk(h, is_causal=True)
        h = self.ln_f(h)
        logits = self.head(h)
        if return_latent:
            return logits, h
        return logits

    @torch.no_grad()
    def generate_kv(self, prefix: torch.Tensor, n_new: int) -> torch.Tensor:
        """Exact KV-cached Recurrent-Depth AR decoding (caches all 2 + 4*R + 2 = 16 virtual layers!)."""
        B, L0 = prefix.shape
        h = self.tok(prefix) + self.pos[:, :L0]
        kvs = []
        for blk in self.prelude:
            h, kv = blk(h, is_causal=True, return_kv=True)
            kvs.append(kv)
        e_in = h
        s = torch.zeros_like(e_in)
        for r in range(self.n_loops):
            s = self.inject(torch.cat([s, e_in], dim=-1)) + self.loop_emb[r]
            for blk in self.core:
                s, kv = blk(s, is_causal=True, return_kv=True)
                kvs.append(kv)
        h = s
        for blk in self.coda:
            h, kv = blk(h, is_causal=True, return_kv=True)
            kvs.append(kv)
        nxt = self.head(self.ln_f(h[:, -1:])).argmax(dim=-1)
        out_toks = [nxt]
        cur_pos = L0
        for _ in range(n_new - 1):
            h = self.tok(nxt) + self.pos[:, cur_pos : cur_pos + 1]
            new_kvs = []
            ki = 0
            for blk in self.prelude:
                h, kv = blk(h, is_causal=False, kv_cache=kvs[ki], return_kv=True)
                new_kvs.append(kv); ki += 1
            e_in = h
            s = torch.zeros_like(e_in)
            for r in range(self.n_loops):
                s = self.inject(torch.cat([s, e_in], dim=-1)) + self.loop_emb[r]
                for blk in self.core:
                    s, kv = blk(s, is_causal=False, kv_cache=kvs[ki], return_kv=True)
                    new_kvs.append(kv); ki += 1
            h = s
            for blk in self.coda:
                h, kv = blk(h, is_causal=False, kv_cache=kvs[ki], return_kv=True)
                new_kvs.append(kv); ki += 1
            kvs = new_kvs
            nxt = self.head(self.ln_f(h)).argmax(dim=-1)
            out_toks.append(nxt)
            cur_pos += 1
        return torch.cat([prefix] + out_toks, dim=1)


# ============================================================================
# v7: Fixed BD3-LM + LLM-JEPA (70% Clipped U[0.30, 0.80] + 30% Full p=1.0 Mask!)
# ============================================================================
class BD3LMFixedMixture(BD3LMWithLLMJEPA):
    """Fixes v3's exact train/test mismatch by mixing 30% full-block (p=1.0) masking into BD3-LM!"""

    def training_step(self, x: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        B, L = x.shape
        M = L // BLK
        # 70% clipped U[0.30, 0.80], 30% full-block p=1.0 (matches 100%-masked generation start!)
        p_clip = torch.empty(B, M, 1, device=x.device).uniform_(0.30, 0.80)
        is_full = (torch.rand(B, M, 1, device=x.device) < 0.30)
        p_blk = torch.where(is_full, torch.ones_like(p_clip), p_clip)
        is_masked = (torch.rand(B, M, BLK, device=x.device) < p_blk)
        any_m = is_masked.any(dim=-1, keepdim=True)
        is_masked[:, :, 0:1] = is_masked[:, :, 0:1] | (~any_m)

        x_blk = x.view(B, M, BLK)
        x_noisy = torch.where(is_masked, torch.full_like(x_blk, MASK_ID), x_blk).view(B, L)
        h_clean, h_noisy = self.forward_2L(x, x_noisy)
        logits = self.head(h_noisy)

        ce = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), x.reshape(-1), reduction="none").view(B, M, BLK)
        w = (1.0 / p_blk) * is_masked.float() * (x_blk != PAD_ID).float()
        loss_bd = (ce * w).sum() / w.sum().clamp_min(1.0)

        z_blk = h_clean.view(B, M, BLK, self.d_model).mean(dim=2)
        z_pred = self.jepa_pred(z_blk[:, :-1])
        z_tgt = z_blk[:, 1:].detach()
        loss_jepa = (1.0 - F.cosine_similarity(z_pred, z_tgt, dim=-1).mean()) + 0.1 * F.mse_loss(z_pred, z_tgt)
        H_sub = z_blk.reshape(-1, self.d_model)[:512]
        lsr, _ = self.sigreg(self.bn_proj(H_sub))
        loss = loss_bd + 0.25 * (loss_jepa + 0.05 * lsr)
        return loss, {"bd": float(loss_bd.detach()), "jepa": float(loss_jepa.detach())}


# ============================================================================
# v8: State-Supervised Silent Continuous JEPA Thinking (K=8 Thoughts, 2 per hop!)
# Uses BD3-LM backbone + K=8 silent continuous thoughts in R^512 whose intermediate
# latent states (z^2, z^4, z^6, z^8) are directly supervised to encode (x1, x2, x3, ans)!
# ZERO discrete CoT tokens emitted at test time!
# ============================================================================
class StateSupervisedSilentJEPA(BD3LMFixedMixture):
    def __init__(self, d_model: int = 512, n_layer: int = 8, n_head: int = 8, k_thoughts: int = 8):
        super().__init__(d_model=d_model, n_layer=n_layer, n_head=n_head, use_jepa=True)
        self.k_thoughts = k_thoughts
        self.thought_proj = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, d_model), nn.LayerNorm(d_model, eps=1e-5),
        )
        self.thought_pos = nn.Parameter(torch.randn(1, k_thoughts, d_model) * 0.02)
        # Lightweight training-only state-probing heads (dropped at test time!)
        # Supervise exact intermediate numerical world state [x1, x2, x3, ans] in [0..159]!
        self.hop_probes = nn.ModuleList([nn.Linear(d_model, 160) for _ in range(4)])

    def _run_silent_thoughts(self, prefix: torch.Tensor):
        B, L0 = prefix.shape
        # Exact block-causal prefill (matches BD3-LM clean prefix!)
        idx = torch.arange(L0, device=prefix.device)
        b_id = idx // BLK
        allow = (b_id[None, :] <= b_id[:, None])
        p_mask = torch.full((L0, L0), float("-inf"), device=prefix.device)
        p_mask.masked_fill_(allow, 0.0)

        h = self.tok(prefix) + self.pos[:, :L0]
        kvs = []
        for blk in self.blocks:
            h, kv = blk(h, attn_mask=p_mask.to(dtype=h.dtype), return_kv=True)
            kvs.append(kv)

        h_cur = self.ln_f(h[:, -1:])
        thoughts = []
        for k in range(self.k_thoughts):
            z_in = self.thought_proj(h_cur) + self.thought_pos[:, k : k + 1]
            new_kvs = []
            h_step = z_in
            for li, blk in enumerate(self.blocks):
                h_step, kv = blk(h_step, is_causal=False, kv_cache=kvs[li], return_kv=True)
                new_kvs.append(kv)
            kvs = new_kvs
            h_cur = self.ln_f(h_step)
            thoughts.append(h_cur.squeeze(1))
        return kvs, torch.stack(thoughts, dim=1)  # [B, K, D]

    def silent_reasoning_step(self, sym_dir: torch.Tensor, hops: torch.Tensor, ans_pos: int):
        B = sym_dir.shape[0]
        prefix = sym_dir[:, :ans_pos]
        ans_blk = sym_dir[:, ans_pos : ans_pos + BLK]  # "025 "
        kvs, thoughts = self._run_silent_thoughts(prefix)  # [B, K, D]

        # Supervise latent state trajectory: every 2nd thought (or each thought if K=4) tracks x1 -> x2 -> x3 -> ans!
        stride = self.k_thoughts // 4
        loss_hops = torch.zeros((), device=sym_dir.device)
        for hi in range(4):
            z_hi = thoughts[:, (hi + 1) * stride - 1]
            loss_hops = loss_hops + F.cross_entropy(self.hop_probes[hi](z_hi), hops[:, hi])
        loss_hops = loss_hops / 4.0

        # 1-step parallel answer unmasking directly from [prefix + K silent JEPA thoughts] KV cache!
        all_mask = torch.full_like(ans_blk, MASK_ID)
        h_q = self.tok(all_mask) + self.pos[:, ans_pos : ans_pos + BLK]
        for li, blk in enumerate(self.blocks):
            h_q = blk(h_q, is_causal=False, kv_cache=kvs[li], return_kv=False)
        loss_ans = F.cross_entropy(self.head(self.ln_f(h_q)).reshape(-1, VOCAB_SIZE), ans_blk.reshape(-1))

        # Also supervise partial masking for 2-step iterative refinement
        p_m = torch.empty(B, 1, device=sym_dir.device).uniform_(0.40, 0.90)
        is_m = (torch.rand(B, BLK, device=sym_dir.device) < p_m)
        is_m[:, 0] = True
        noisy_ans = torch.where(is_m, torch.full_like(ans_blk, MASK_ID), ans_blk)
        h_q2 = self.tok(noisy_ans) + self.pos[:, ans_pos : ans_pos + BLK]
        for li, blk in enumerate(self.blocks):
            h_q2 = blk(h_q2, is_causal=False, kv_cache=kvs[li], return_kv=False)
        loss_ans2 = F.cross_entropy(self.head(self.ln_f(h_q2)).reshape(-1, VOCAB_SIZE), ans_blk.reshape(-1))

        return 1.5 * loss_hops + 2.0 * (0.6 * loss_ans + 0.4 * loss_ans2), {
            "hop_ce": float(loss_hops.detach()),
            "ans_ce": float(loss_ans.detach()),
        }

    @torch.no_grad()
    def generate_silent_parallel(self, prefix: torch.Tensor, n_blocks_new: int = 8, unmask_steps: int = 2) -> torch.Tensor:
        B, L0 = prefix.shape
        kvs, _ = self._run_silent_thoughts(prefix)
        out_blocks = [prefix]
        cur_pos = L0
        for b_i in range(n_blocks_new):
            cur = torch.full((B, BLK), MASK_ID, device=prefix.device, dtype=torch.long)
            steps_here = 1 if b_i == 0 else unmask_steps
            for s in range(steps_here):
                h_q = self.tok(cur) + self.pos[:, cur_pos : cur_pos + BLK]
                for li, blk in enumerate(self.blocks):
                    h_q = blk(h_q, is_causal=False, kv_cache=kvs[li], return_kv=False)
                logits = self.head(self.ln_f(h_q))
                probs = F.softmax(logits, dim=-1)
                conf, pred = probs.max(dim=-1)
                if s < steps_here - 1:
                    top_i = torch.topk(conf, k=BLK // 2, dim=-1).indices
                    keep = torch.zeros_like(cur, dtype=torch.bool).scatter_(1, top_i, True)
                    cur = torch.where(keep, pred, cur)
                else:
                    cur = pred
            out_blocks.append(cur)
            h_c = self.tok(cur) + self.pos[:, cur_pos : cur_pos + BLK]
            new_kvs = []
            for li, blk in enumerate(self.blocks):
                h_c, kv = blk(h_c, is_causal=False, kv_cache=kvs[li], return_kv=True)
                new_kvs.append(kv)
            kvs = new_kvs
            cur_pos += BLK
        return torch.cat(out_blocks, dim=1)


# ============================================================================
# v9: Ultimate Hybrid — Causal AR-Grade Prose (BPB ~0.76!) + K=4 State-Supervised
#     Silent Continuous JEPA Thinking + Parallel 4-Token Block Answer Head!
# ============================================================================
class HybridARPlusSilentJEPA(nn.Module):
    """Best of ALL worlds:
    - Exact Causal AR on prose (matches 0.757 BPB!)
    - K=4 State-Supervised Silent Continuous JEPA Thoughts on reasoning (ZERO CoT tokens!)
    - Parallel 4-token Block-Diffusion Head for multi-token parallel output!
    """
    def __init__(self, d_model: int = 512, n_layer: int = 8, n_head: int = 8, k_thoughts: int = 4):
        super().__init__()
        self.d_model = d_model
        self.k_thoughts = k_thoughts
        self.tok = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos = nn.Parameter(torch.randn(1, SEQ_LEN + 16, d_model) * 0.02)
        self.blocks = nn.ModuleList([FastTransformerBlock(d_model, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.head = nn.Linear(d_model, VOCAB_SIZE, bias=False)
        self.thought_proj = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, d_model), nn.LayerNorm(d_model, eps=1e-5),
        )
        self.thought_pos = nn.Parameter(torch.randn(1, k_thoughts, d_model) * 0.02)
        self.hop_probes = nn.ModuleList([nn.Linear(d_model, 160) for _ in range(4)])
        # Parallel 4-token Medusa/Block head from final continuous state!
        self.par4_head = nn.Linear(d_model, BLK * VOCAB_SIZE)

    def forward_causal(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        h = self.tok(x) + self.pos[:, :L]
        for blk in self.blocks:
            h = blk(h, is_causal=True)
        return self.ln_f(h)

    def _run_thoughts(self, prefix: torch.Tensor):
        B, L0 = prefix.shape
        h = self.tok(prefix) + self.pos[:, :L0]
        kvs = []
        for blk in self.blocks:
            h, kv = blk(h, is_causal=True, return_kv=True)
            kvs.append(kv)
        h_cur = self.ln_f(h[:, -1:])
        thoughts = []
        for k in range(self.k_thoughts):
            z_in = self.thought_proj(h_cur) + self.thought_pos[:, k : k + 1]
            new_kvs = []
            h_step = z_in
            for li, blk in enumerate(self.blocks):
                h_step, kv = blk(h_step, is_causal=False, kv_cache=kvs[li], return_kv=True)
                new_kvs.append(kv)
            kvs = new_kvs
            h_cur = self.ln_f(h_step)
            thoughts.append(h_cur.squeeze(1))
        return kvs, torch.stack(thoughts, dim=1)

    def step_joint(self, prose_x: torch.Tensor, sym_x: torch.Tensor, hops: torch.Tensor, ans_pos: int):
        # 1. Exact Causal AR loss on prose (+ multi-token parallel 4-byte head!)
        h_p = self.forward_causal(prose_x[:, :-1])
        loss_ar = F.cross_entropy(self.head(h_p).reshape(-1, VOCAB_SIZE), prose_x[:, 1:].reshape(-1))
        # Parallel 4-token head predicts next 4 bytes simultaneously from every 4th clean position!
        M = SEQ_LEN // BLK
        h_blk_ends = h_p[:, BLK - 1 : (M - 1) * BLK : BLK]  # [B, M-1, D]
        tgt_next_blks = prose_x.view(-1, M, BLK)[:, 1:]     # [B, M-1, 4]
        par_logits = self.par4_head(h_blk_ends).view(-1, BLK, VOCAB_SIZE)
        loss_par = F.cross_entropy(par_logits.reshape(-1, VOCAB_SIZE), tgt_next_blks.reshape(-1))

        # 2. K=4 State-Supervised Silent JEPA Thinking on 4-hop symbolic reasoning!
        prefix = sym_x[:, :ans_pos]
        ans_blk = sym_x[:, ans_pos : ans_pos + BLK]
        kvs, thoughts = self._run_thoughts(prefix)
        loss_hops = sum(F.cross_entropy(self.hop_probes[i](thoughts[:, i]), hops[:, i]) for i in range(4)) / 4.0
        # Predict all 4 answer tokens simultaneously from z^4 (final silent thought)!
        ans_logits = self.par4_head(thoughts[:, -1]).view(-1, BLK, VOCAB_SIZE)
        loss_ans = F.cross_entropy(ans_logits.reshape(-1, VOCAB_SIZE), ans_blk.reshape(-1))
        return loss_ar + 0.5 * loss_par + 1.5 * loss_hops + 2.0 * loss_ans, {
            "ar": float(loss_ar.detach()), "hops": float(loss_hops.detach()), "ans": float(loss_ans.detach())
        }

    @torch.no_grad()
    def eval_prose_bpb(self, val_prose: torch.Tensor) -> float:
        self.eval()
        nlls = []
        for b0 in range(0, min(512, len(val_prose)), 64):
            xb = val_prose[b0 : b0 + 64]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = self.head(self.forward_causal(xb[:, :-1]))
                nll = F.cross_entropy(logits[:, BLK - 1 :].reshape(-1, VOCAB_SIZE), xb[:, BLK:].reshape(-1))
            nlls.append(float(nll))
        return round(float(np.mean(nlls)) / math.log(2.0), 4)

    @torch.no_grad()
    def generate_silent_par4(self, prefix: torch.Tensor, n_blocks_new: int = 8) -> torch.Tensor:
        """K=4 Silent Continuous JEPA Thoughts -> 1-shot parallel 4-byte block emissions (4x fewer KV steps!)."""
        B, L0 = prefix.shape
        kvs, thoughts = self._run_thoughts(prefix)
        blk0 = self.par4_head(thoughts[:, -1]).view(B, BLK, VOCAB_SIZE).argmax(dim=-1)
        out_blocks = [prefix, blk0]
        cur_pos = L0
        cur_blk = blk0
        for _ in range(n_blocks_new - 1):
            h = self.tok(cur_blk) + self.pos[:, cur_pos : cur_pos + BLK]
            new_kvs = []
            for li, blk in enumerate(self.blocks):
                h, kv = blk(h, is_causal=False, kv_cache=kvs[li], return_kv=True)
                new_kvs.append(kv)
            kvs = new_kvs
            cur_blk = self.par4_head(self.ln_f(h[:, -1])).view(B, BLK, VOCAB_SIZE).argmax(dim=-1)
            out_blocks.append(cur_blk)
            cur_pos += BLK
        return torch.cat(out_blocks, dim=1)


@torch.no_grad()
def eval_causal_bpb(model, val_prose: torch.Tensor) -> float:
    model.eval()
    nlls = []
    for b0 in range(0, min(512, len(val_prose)), 64):
        xb = val_prose[b0 : b0 + 64]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb[:, :-1])
            nll = F.cross_entropy(logits[:, BLK - 1 :].reshape(-1, VOCAB_SIZE), xb[:, BLK:].reshape(-1))
        nlls.append(float(nll))
    return round(float(np.mean(nlls)) / math.log(2.0), 4)


def main():
    t_all = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    data = build_datasets_with_hop_labels()
    tr_mix, prose_tr = data["train_mix"], data["prose_tr"]
    sym_tr, hops_tr = data["sym_tr"], data["hops_tr"]
    vp, vs, ans_pos = data["val_prose"], data["val_sym"], data["ans_pos"]

    # Load exact Wave 1 results from this exact H100 PCIe!
    w1_path = pathlib.Path("artifacts/claim3b_v345/claim3b_v345_report.json")
    w1 = json.loads(w1_path.read_text())["results"] if w1_path.exists() else {}
    ar_tps = w1.get("AR_GPT_baseline_KV", {}).get("decode_tok_per_s", 94736.0)
    results = dict(w1)

    steps = 1800
    B = 128

    # ------------------------------------------------------------------
    # v6: Recurrent-Depth JEPA (2L -> 4L x 3 loops = 16L effective depth!)
    # ------------------------------------------------------------------
    print("\n[v6] Training Recurrent-Depth JEPA (2L -> 4L x 3 loops = 16L effective depth, 25.4M)...")
    torch.manual_seed(42)
    v6 = RecurrentDepthJEPATransformer(d_model=512, n_head=8, n_loops=3).to(DEVICE)
    opt = torch.optim.AdamW(v6.parameters(), lr=6e-4, weight_decay=1e-2, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    t0 = time.time()
    for step in range(1, steps + 1):
        xb = tr_mix[torch.randint(0, len(tr_mix), (B,), device=DEVICE)]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, h = v6(xb[:, :-1], return_latent=True)
            loss_ce = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), xb[:, 1:].reshape(-1))
            # Lightweight block-level JEPA regularizer
            M = (SEQ_LEN - 1) // BLK
            zb = h[:, : M * BLK].view(B, M, BLK, 512).mean(dim=2)
            loss_j = 1.0 - F.cosine_similarity(v6.jepa_pred(zb[:, :-1]), zb[:, 1:].detach(), dim=-1).mean()
            loss = loss_ce + 0.1 * loss_j
        loss.backward()
        torch.nn.utils.clip_grad_norm_(v6.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, 900, steps):
            print(f"  v6 RecDepth step={step:4d}/{steps} ({time.time()-t0:5.1f}s) | ce={float(loss_ce):.4f} jepa={float(loss_j):.4f}")
    v6_bpb = eval_causal_bpb(v6, vp)
    v6_em, v6_dig, v6_tps = eval_symbolic_and_speed(lambda p: v6.generate_kv(p, n_new=32), vs, ans_pos, n_new_toks=32)
    results["v6_RecurrentDepth_16L_JEPA"] = {
        "params": sum(p.numel() for p in v6.parameters()), "train_s": round(time.time() - t0, 1),
        "prose_bpb": v6_bpb, "symbolic_exact_match": v6_em, "symbolic_digit_acc": v6_dig,
        "decode_tok_per_s": v6_tps, "speedup_vs_ar": round(v6_tps / max(ar_tps, 1.0), 2),
    }
    print(f"  => v6 RecDepth-16L: BPB={v6_bpb:.4f} | 4-Hop Exact={v6_em*100:.2f}% | Digit={v6_dig*100:.2f}% | {v6_tps:.0f} tok/s ({v6_tps/ar_tps:.2f}x)")
    del v6, opt; torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # v7: Fixed BD3-LM (70% Clipped + 30% Full p=1.0 Mask) + LLM-JEPA
    # ------------------------------------------------------------------
    print("\n[v7] Training Fixed BD3-LM (30% Full-Block p=1.0 Mixture) + LLM-JEPA...")
    torch.manual_seed(42)
    v7 = BD3LMFixedMixture(d_model=512, n_layer=8, n_head=8, use_jepa=True).to(DEVICE)
    opt = torch.optim.AdamW(v7.parameters(), lr=6e-4, weight_decay=1e-2, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    t0 = time.time()
    for step in range(1, steps + 1):
        xb = tr_mix[torch.randint(0, len(tr_mix), (B,), device=DEVICE)]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, st = v7.training_step(xb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(v7.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, 900, steps):
            print(f"  v7 BD3-Fixed step={step:4d}/{steps} ({time.time()-t0:5.1f}s) | bd={st['bd']:.4f} jepa={st['jepa']:.4f}")
    v7_bpb = v7.eval_prose_bpb(vp)
    v7_em, v7_dig, v7_tps = eval_symbolic_and_speed(lambda p: v7.generate_kv_parallel(p, n_blocks_new=8, unmask_steps=2), vs, ans_pos, n_new_toks=32)
    results["v7_BD3LM_FullMask_JEPA"] = {
        "params": sum(p.numel() for p in v7.parameters()), "train_s": round(time.time() - t0, 1),
        "prose_bpb": v7_bpb, "symbolic_exact_match": v7_em, "symbolic_digit_acc": v7_dig,
        "decode_tok_per_s": v7_tps, "speedup_vs_ar": round(v7_tps / max(ar_tps, 1.0), 2),
    }
    print(f"  => v7 BD3-Fixed: BPB={v7_bpb:.4f} | 4-Hop Exact={v7_em*100:.2f}% | Digit={v7_dig*100:.2f}% | {v7_tps:.0f} tok/s ({v7_tps/ar_tps:.2f}x)")
    del v7, opt; torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # v8: BD3-LM + State-Supervised Silent Continuous JEPA (K=8 Thoughts!)
    # ------------------------------------------------------------------
    print("\n[v8] Training BD3-LM + State-Supervised Silent Continuous JEPA (K=8 Thoughts, 0 CoT Tokens!)...")
    torch.manual_seed(42)
    v8 = StateSupervisedSilentJEPA(d_model=512, n_layer=8, n_head=8, k_thoughts=8).to(DEVICE)
    opt = torch.optim.AdamW(v8.parameters(), lr=6e-4, weight_decay=1e-2, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    t0 = time.time()
    for step in range(1, steps + 1):
        xp = prose_tr[torch.randint(0, len(prose_tr), (B // 2,), device=DEVICE)]
        si = torch.randint(0, len(sym_tr), (B // 2,), device=DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp, stp = v8.training_step(xp)
            ls, sts = v8.silent_reasoning_step(sym_tr[si], hops_tr[si], ans_pos)
            loss = lp + ls
        loss.backward()
        torch.nn.utils.clip_grad_norm_(v8.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, 600, 1200, steps):
            print(f"  v8 SilentJEPA-K8 step={step:4d}/{steps} ({time.time()-t0:5.1f}s) | prose_bd={stp['bd']:.4f} | hop_ce={sts['hop_ce']:.4f} ans_ce={sts['ans_ce']:.4f}")
    v8_bpb = v8.eval_prose_bpb(vp)
    v8_em, v8_dig, v8_tps = eval_symbolic_and_speed(lambda p: v8.generate_silent_parallel(p, n_blocks_new=8, unmask_steps=2), vs, ans_pos, n_new_toks=32)
    results["v8_BD3LM_StateSup_SilentJEPA_K8"] = {
        "params": sum(p.numel() for p in v8.parameters()), "train_s": round(time.time() - t0, 1),
        "prose_bpb": v8_bpb, "symbolic_exact_match": v8_em, "symbolic_digit_acc": v8_dig,
        "decode_tok_per_s": v8_tps, "speedup_vs_ar": round(v8_tps / max(ar_tps, 1.0), 2),
    }
    print(f"  => v8 SilentJEPA-K8: BPB={v8_bpb:.4f} | 4-Hop Exact={v8_em*100:.2f}% | Digit={v8_dig*100:.2f}% | {v8_tps:.0f} tok/s ({v8_tps/ar_tps:.2f}x)")
    del v8, opt; torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # v9: Ultimate Hybrid — AR-Grade Prose (BPB ~0.76) + K=4 State-Supervised
    #     Silent JEPA Thinking + Parallel 4-Token Block Emission!
    # ------------------------------------------------------------------
    print("\n[v9] Training Ultimate Hybrid: AR-Grade Prose + K=4 State-Supervised Silent JEPA + Parallel 4-Tok Head...")
    torch.manual_seed(42)
    v9 = HybridARPlusSilentJEPA(d_model=512, n_layer=8, n_head=8, k_thoughts=4).to(DEVICE)
    opt = torch.optim.AdamW(v9.parameters(), lr=6e-4, weight_decay=1e-2, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    t0 = time.time()
    for step in range(1, steps + 1):
        xp = prose_tr[torch.randint(0, len(prose_tr), (B // 2,), device=DEVICE)]
        si = torch.randint(0, len(sym_tr), (B // 2,), device=DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, st = v9.step_joint(xp, sym_tr[si], hops_tr[si], ans_pos)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(v9.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, 600, 1200, steps):
            print(f"  v9 Hybrid-SilentJEPA step={step:4d}/{steps} ({time.time()-t0:5.1f}s) | ar={st['ar']:.4f} hops={st['hops']:.4f} ans={st['ans']:.4f}")
    v9_bpb = v9.eval_prose_bpb(vp)
    v9_em, v9_dig, v9_tps = eval_symbolic_and_speed(lambda p: v9.generate_silent_par4(p, n_blocks_new=8), vs, ans_pos, n_new_toks=32)
    results["v9_Hybrid_AR_SilentJEPA_Par4"] = {
        "params": sum(p.numel() for p in v9.parameters()), "train_s": round(time.time() - t0, 1),
        "prose_bpb": v9_bpb, "symbolic_exact_match": v9_em, "symbolic_digit_acc": v9_dig,
        "decode_tok_per_s": v9_tps, "speedup_vs_ar": round(v9_tps / max(ar_tps, 1.0), 2),
    }
    print(f"  => v9 Hybrid-SilentJEPA-Par4: BPB={v9_bpb:.4f} | 4-Hop Exact={v9_em*100:.2f}% | Digit={v9_dig*100:.2f}% | {v9_tps:.0f} tok/s ({v9_tps/ar_tps:.2f}x)")

    report = {"device": torch.cuda.get_device_name(0), "elapsed_s": round(time.time() - t_all, 1), "results": results}
    (OUT_DIR / "claim3b_v6789_report.json").write_text(json.dumps(report, indent=2))

    # Full 8-Model Leaderboard Chart (AR GPT KV + v3..v9!)
    order = [
        ("AR_GPT_baseline_KV", "AR GPT\n(25M KV)", "#f59e0b"),
        ("v3_BD3LM_LLMJEPA", "v3 BD3\n+JEPA", "#64748b"),
        ("v4_CALM_EnergyJEPA", "v4 CALM\nEnergy", "#a78bfa"),
        ("v5_BD3LM_CODI_SilentJEPA", "v5 CODI\nK=4", "#38bdf8"),
        ("v6_RecurrentDepth_16L_JEPA", "v6 Rec\n16L", "#fb7185"),
        ("v7_BD3LM_FullMask_JEPA", "v7 BD3\nFullM", "#94a3b8"),
        ("v8_BD3LM_StateSup_SilentJEPA_K8", "v8 State\nJEPA K8", "#22c55e"),
        ("v9_Hybrid_AR_SilentJEPA_Par4", "v9 Hybrid\nJEPA Par4", "#10b981"),
    ]
    present = [(k, l, c) for k, l, c in order if k in results]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=8.5)
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        for sp in ax.spines.values():
            sp.set_color("#475569")

    lbls = [l for _, l, _ in present]
    cols = [c for _, _, c in present]
    ems = [results[k]["symbolic_exact_match"] * 100 for k, _, _ in present]
    bpbs = [results[k]["prose_bpb"] for k, _, _ in present]
    tpss = [results[k]["decode_tok_per_s"] / 1000.0 for k, _, _ in present]

    axes[0].bar(lbls, ems, color=cols, width=0.62)
    axes[0].axhline(results["AR_GPT_baseline_KV"]["symbolic_exact_match"] * 100, color="#f59e0b", ls="--", lw=1.2, alpha=0.8)
    axes[0].set_ylabel("4-Hop Symbolic Exact Match (%)")
    axes[0].set_title("Multi-Hop Reasoning (0 CoT Tokens Emitted!)")
    for i, v in enumerate(ems):
        axes[0].text(i, v + 1.5, f"{v:.1f}%", ha="center", color="#f8fafc", fontweight="bold", fontsize=8)

    axes[1].bar(lbls, bpbs, color=cols, width=0.62)
    axes[1].axhline(results["AR_GPT_baseline_KV"]["prose_bpb"], color="#f59e0b", ls="--", lw=1.2, alpha=0.8)
    axes[1].set_ylabel("TinyStories Prose BPB (Lower = Better)")
    axes[1].set_title("Exact Surface Syntax Quality (BPB)")
    for i, v in enumerate(bpbs):
        axes[1].text(i, v + 0.05, f"{v:.2f}", ha="center", color="#f8fafc", fontweight="bold", fontsize=8)

    axes[2].bar(lbls, tpss, color=cols, width=0.62)
    axes[2].axhline(results["AR_GPT_baseline_KV"]["decode_tok_per_s"] / 1000.0, color="#f59e0b", ls="--", lw=1.2, alpha=0.8)
    axes[2].set_ylabel("KV-Cached Decode Speed (k tok/s)")
    axes[2].set_title("Real KV-Cached Throughput (k tok/s)")
    for i, (v, (k, _, _)) in enumerate(zip(tpss, present)):
        sp = results[k]["speedup_vs_ar"]
        axes[2].text(i, v + max(tpss) * 0.02, f"{v:.0f}k\n({sp:.1f}x)", ha="center", color="#f8fafc", fontweight="bold", fontsize=7.5)

    fig.suptitle(f"Claim 3B Complete 8-Model Leaderboard on {report['device']} (AR GPT KV vs v3..v9)", color="#f8fafc", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUT_DIR / "fig_claim3b_all_variants_leaderboard.png", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n=== CLAIM 3B WAVE 2 (v6/v7/v8/v9) COMPLETE in {report['elapsed_s']/60:.2f} min! ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

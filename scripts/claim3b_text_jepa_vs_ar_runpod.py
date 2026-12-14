#!/usr/bin/env python3
"""GPU 3 — Claim 3B: Symbolic Text-JEPA + Damped Block-Diffusion Decoder vs.
FLOP-Matched Autoregressive GPT (Section 5 Exp 3 & Section 10 Reality Check).

Tests whether JEPA's massive continuous-video gains carry over to discrete symbolic
text & multi-step reasoning—or hit the ~1.5x-3x exact-syntax / factual-capacity cap
predicted in Section 10 of `newjepa.pdf`!
  - Dataset: Real `roneneldan/TinyStories` prose + structured multi-step symbolic
    arithmetic/state-tracking chains (clean character/BPE byte-level vocab, 0 external
    pretrained weights).
  - Models (Iso-Param ~25M-35M & Iso-Step on H100):
      1. Baseline: Standard Causal Autoregressive GPT (next-token cross-entropy)
      2. Treatment: Split Text-JEPA (4-token chunk encoder + Exact SADL + Flow/Latent
         next-chunk JEPA predictor + shallow 4-step Block-Diffusion chunk decoder)
         sweeping decoder-to-encoder gradient damping gamma in {0.0, 0.05, 0.2, 1.0}!
  - Metrics:
      - Symbolic multi-step reasoning exact-match accuracy (%)
      - Exact syntax / token accuracy & bits-per-byte (BPB)
      - Parallel chunk decoding throughput (tokens/sec vs AR token-by-token!)
"""

from __future__ import annotations

import json
import math
import pathlib
import random
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from split_jepa.encoders import BatchNormProjector
from split_jepa.intact_core import damp_grad
from split_jepa.sadl_sigreg import EppsPulleySIGReg, ExactSADLLoss, effective_rank

OUT_DIR = pathlib.Path("artifacts/claim3b_text")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Compact ASCII vocabulary (0..95 printable + pad=96 + mask=97) -> 98 tokens
VOCAB_SIZE = 98
PAD_ID = 96
MASK_ID = 97
SEQ_LEN = 128
CHUNK_N = 4   # 128 bytes -> 32 semantic chunks of 4 bytes (cuts core attention FLOPs 16x!)


def encode_ascii(s: str, length: int = SEQ_LEN) -> np.ndarray:
    arr = np.full(length, PAD_ID, dtype=np.int64)
    for i, ch in enumerate(s[:length]):
        o = ord(ch) - 32
        arr[i] = o if 0 <= o < 96 else 0
    return arr


def decode_ascii(ids: np.ndarray) -> str:
    out = []
    for x in ids:
        if x == PAD_ID:
            break
        if x == MASK_ID:
            out.append("_")
        elif 0 <= x < 96:
            out.append(chr(int(x) + 32))
    return "".join(out)


def build_text_and_symbolic_dataset(n_prose: int = 16000, n_sym: int = 16000):
    """Mix real TinyStories prose (HF) + multi-step symbolic state-tracking chains."""
    from huggingface_hub import hf_hub_download

    print("[Stage 1] Loading real TinyStories validation prose + generating symbolic reasoning chains...")
    prose_seqs = []
    try:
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
        print(f"  Loaded {len(prose_seqs)} real TinyStories prose sequences!")
    except Exception as e:
        print(f"  TinyStories download fallback ({e}); generating structured English templates...")
        rng_f = random.Random(0)
        names = ["Alice", "Bob", "Clara", "David", "Emma", "Frank"]
        objs = ["red ball", "blue box", "green key", "gold coin", "wooden boat"]
        places = ["garden", "kitchen", "library", "attic", "cellar"]
        for _ in range(n_prose):
            n1, n2 = rng_f.sample(names, 2)
            o1, p1, p2 = rng_f.choice(objs), rng_f.choice(places), rng_f.choice(places)
            s = f"{n1} found a {o1} in the {p1}. {n1} gave the {o1} to {n2}, who carried it into the {p2}."
            prose_seqs.append(encode_ascii(s, SEQ_LEN))

    # Multi-step symbolic reasoning (4-hop arithmetic + variable state tracking):
    # Format (fixed byte positions so exact-match answer evaluation is 100% deterministic!):
    # "x=12; x=x+07; x=x-03; x=x+05; y=04; ans=x+y => 025"
    rng = random.Random(42)
    sym_seqs = []
    sym_ans_starts = []
    for _ in range(n_sym):
        x = rng.randint(10, 49)
        a = rng.randint(1, 25)
        b = rng.randint(1, 15)
        c = rng.randint(1, 25)
        y = rng.randint(1, 25)
        x1 = x + a
        x2 = x1 - b
        x3 = x2 + c
        ans = x3 + y
        prompt = f"STATE x={x:02d}; x=x+{a:02d}; x=x-{b:02d}; x=x+{c:02d}; y={y:02d}; EVAL x+y => "
        full = f"{prompt}{ans:03d} | x1={x1:02d} x2={x2:02d} x3={x3:02d}"
        sym_seqs.append(encode_ascii(full, SEQ_LEN))
        sym_ans_starts.append(len(prompt))

    n_p_tr = int(len(prose_seqs) * 0.9)
    n_s_tr = int(len(sym_seqs) * 0.85)
    train_all = np.stack(prose_seqs[:n_p_tr] + sym_seqs[:n_s_tr])
    np.random.default_rng(0).shuffle(train_all)
    val_prose = np.stack(prose_seqs[n_p_tr:])
    val_sym = np.stack(sym_seqs[n_s_tr:])
    ans_pos = sym_ans_starts[0]  # Exact byte index of 3-digit answer (aligned on chunk boundary!)
    print(f"  Train={len(train_all)} | Val Prose={len(val_prose)} | Val Symbolic={len(val_sym)} | ans_pos={ans_pos}")
    return {
        "train": torch.from_numpy(train_all).to(DEVICE),
        "val_prose": torch.from_numpy(val_prose).to(DEVICE),
        "val_sym": torch.from_numpy(val_sym).to(DEVICE),
        "ans_pos": ans_pos,
    }


class CausalGPTBaseline(nn.Module):
    """Standard Autoregressive GPT (~25.4M params, d=512, 8L, 8h)."""
    def __init__(self, d_model: int = 512, n_layer: int = 8, n_head: int = 8):
        super().__init__()
        self.tok = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos = nn.Parameter(torch.randn(1, SEQ_LEN, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=d_model * 4,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(enc_layer, num_layers=n_layer)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, VOCAB_SIZE, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        h = self.tok(x) + self.pos[:, :L]
        mask = nn.Transformer.generate_square_subsequent_mask(L, device=x.device)
        h = self.blocks(h, mask=mask, is_causal=True)
        return self.head(self.ln_f(h))

    @torch.no_grad()
    def generate(self, prefix: torch.Tensor, n_new: int) -> torch.Tensor:
        cur = prefix.clone()
        for _ in range(n_new):
            logits = self.forward(cur)[:, -1, :]
            nxt = logits.argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        return cur


class SplitTextJEPABlockDiffusion(nn.Module):
    """HD-JEPA Text Architecture (~25.4M params, iso-parameter vs CausalGPT!):
    - Stage 1: Cheap 4-byte chunk encoder (128 bytes -> 32 chunks, 16x cheaper core attention!)
    - Stage 2: Deep Causal JEPA Core (6L, d=512) + Exact SADL + SIGReg predicting next chunk latent
    - Stage 3: Shallow 2L Block-Diffusion Decoder (BD3-LM) denoising 4-byte chunks in parallel (4 steps)
    """
    def __init__(self, d_model: int = 512, core_layers: int = 6, dec_layers: int = 2, n_head: int = 8):
        super().__init__()
        self.d_model = d_model
        self.n_chunks = SEQ_LEN // CHUNK_N
        self.tok = nn.Embedding(VOCAB_SIZE, d_model)
        self.chunk_in = nn.Linear(CHUNK_N * d_model, d_model)
        self.chunk_pos = nn.Parameter(torch.randn(1, self.n_chunks, d_model) * 0.02)

        core_l = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=d_model * 4,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.core = nn.TransformerEncoder(core_l, num_layers=core_layers)
        self.core_ln = nn.LayerNorm(d_model)
        self.pred_head = nn.Linear(d_model, d_model)

        self.bn_proj = BatchNormProjector(d_model=d_model, d_hidden=d_model * 2)
        self.sigreg = EppsPulleySIGReg(num_slices=512)
        self.sadl = ExactSADLLoss()

        # Stage 3: Shallow parallel Block-Diffusion Decoder over 4-token chunk + conditioning latent z_hat!
        self.sub_pos = nn.Parameter(torch.randn(1, CHUNK_N, d_model) * 0.02)
        self.dec_cond = nn.Linear(d_model, d_model)
        dec_l = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=d_model * 4,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(dec_l, num_layers=dec_layers)
        self.dec_ln = nn.LayerNorm(d_model)
        self.dec_head = nn.Linear(d_model, VOCAB_SIZE)

    def encode_chunks(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        M = L // CHUNK_N
        emb = self.tok(x[:, : M * CHUNK_N]).view(B, M, CHUNK_N * self.d_model)
        return self.chunk_in(emb)  # [B, M, D]

    def training_step(self, x: torch.Tensor, gamma: float = 0.05) -> Tuple[torch.Tensor, dict]:
        B = x.shape[0]
        M = self.n_chunks
        h_chunks = self.encode_chunks(x)  # [B, 32, D]

        # Exact SADL + SIGReg on chunk latents
        H_flat = h_chunks.reshape(B * M, self.d_model)
        # Subsample 1024 vectors for fast FP32 SADL/SIGReg
        idx = torch.randperm(H_flat.shape[0], device=x.device)[: min(1024, H_flat.shape[0])]
        H_sub = H_flat[idx]
        Z_sub = self.bn_proj(H_sub)
        lsr, q_reg = self.sigreg(Z_sub)
        lsd, sd_st = self.sadl(H_sub, Z_sub, q_reg)

        # Causal JEPA Core predicts next chunk latent z_hat_{m+1} from z_{1:m}
        mask = nn.Transformer.generate_square_subsequent_mask(M, device=x.device)
        c_out = self.core_ln(self.core(h_chunks + self.chunk_pos, mask=mask, is_causal=True))
        z_next_hat = self.pred_head(c_out[:, :-1])      # [B, M-1, D]
        loss_jepa = F.mse_loss(z_next_hat, h_chunks[:, 1:].detach())

        # Stage 3: Masked Block-Diffusion decoding of each target chunk X^{(m+1)} conditioned on damped z_next_hat!
        target_chunks = x.view(B, M, CHUNK_N)[:, 1:]  # [B, M-1, 4]
        p_mask = torch.rand(B, M - 1, 1, device=x.device) * 0.85 + 0.15
        is_masked = torch.rand(B, M - 1, CHUNK_N, device=x.device) < p_mask
        noisy_toks = torch.where(is_masked, torch.full_like(target_chunks, MASK_ID), target_chunks)

        z_cond = damp_grad(z_next_hat, gamma).reshape(B * (M - 1), 1, self.d_model)
        dec_in = self.tok(noisy_toks.reshape(B * (M - 1), CHUNK_N)) + self.sub_pos + self.dec_cond(z_cond)
        logits = self.dec_head(self.dec_ln(self.decoder(dec_in)))  # [B*(M-1), 4, V]
        loss_bd = F.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE),
            target_chunks.reshape(-1),
            ignore_index=PAD_ID,
        )

        loss = loss_jepa + loss_bd + 0.015 * lsr + 0.05 * lsd
        return loss, {
            "loss_jepa": float(loss_jepa.detach().item()),
            "loss_bd": float(loss_bd.detach().item()),
            "erank": effective_rank(H_sub),
            "k_over_q": sd_st["sadl_k_over_q"],
        }

    @torch.no_grad()
    def decode_next_chunk_parallel(self, z_hat: torch.Tensor, steps: int = 2) -> torch.Tensor:
        """Iterative parallel masked-diffusion denoising of a 4-byte chunk in `steps` passes."""
        B = z_hat.shape[0]
        toks = torch.full((B, CHUNK_N), MASK_ID, device=z_hat.device, dtype=torch.long)
        zc = self.dec_cond(z_hat).unsqueeze(1)
        for s in range(steps):
            dec_in = self.tok(toks) + self.sub_pos + zc
            logits = self.dec_head(self.dec_ln(self.decoder(dec_in)))
            probs = F.softmax(logits, dim=-1)
            conf, pred = probs.max(dim=-1)
            if s == steps - 1:
                toks = pred
            else:
                # Commit top half confident tokens first
                k_keep = CHUNK_N // 2
                top_idx = torch.topk(conf, k=k_keep, dim=-1).indices
                new_toks = torch.full_like(toks, MASK_ID)
                new_toks.scatter_(1, top_idx, pred.gather(1, top_idx))
                toks = new_toks
        return toks

    @torch.no_grad()
    def generate_chunks(self, prefix: torch.Tensor, n_new_chunks: int) -> torch.Tensor:
        cur = prefix.clone()
        for _ in range(n_new_chunks):
            M = cur.shape[1] // CHUNK_N
            h = self.encode_chunks(cur)
            mask = nn.Transformer.generate_square_subsequent_mask(M, device=cur.device)
            c_out = self.core_ln(self.core(h + self.chunk_pos[:, :M], mask=mask, is_causal=True))
            z_hat = self.pred_head(c_out[:, -1])
            nxt_chunk = self.decode_next_chunk_parallel(z_hat, steps=2)
            cur = torch.cat([cur, nxt_chunk], dim=1)
        return cur


def eval_models(gpt: CausalGPTBaseline, jepas: Dict[float, SplitTextJEPABlockDiffusion], data: dict) -> dict:
    val_p = data["val_prose"][:512]
    val_s = data["val_sym"][:512]
    ans_pos = data["ans_pos"]
    # Align prefix length to multiple of CHUNK_N (4) right before the 3-digit answer!
    pref_len = (ans_pos // CHUNK_N) * CHUNK_N
    n_gen_bytes = 12  # Generate 3 chunks (12 bytes) covering the 3-digit answer!
    gt_ans = val_s[:, ans_pos : ans_pos + 3]

    results = {}

    # 1. Evaluate Causal GPT
    gpt.eval()
    with torch.no_grad():
        logits_p = gpt(val_p[:, :-1])
        bpb_gpt = float(F.cross_entropy(logits_p.reshape(-1, VOCAB_SIZE), val_p[:, 1:].reshape(-1), ignore_index=PAD_ID).item() / math.log(2.0))
        gen_s = gpt.generate(val_s[:, :pref_len], n_new=n_gen_bytes)
        pred_ans = gen_s[:, ans_pos : ans_pos + 3]
        em_gpt = float((pred_ans == gt_ans).all(dim=1).float().mean().item())
        digit_gpt = float((pred_ans == gt_ans).float().mean().item())

        # Throughput benchmark (generate 64 bytes @ B=16)
        _ = gpt.generate(val_p[:16, :32], n_new=16)
        torch.cuda.synchronize()
        t0 = time.time()
        _ = gpt.generate(val_p[:16, :32], n_new=64)
        torch.cuda.synchronize()
        toks_s_gpt = float((16 * 64) / (time.time() - t0))

    results["AR_GPT_baseline"] = {
        "params": sum(p.numel() for p in gpt.parameters()),
        "prose_bpb": round(bpb_gpt, 3),
        "symbolic_exact_match": round(em_gpt, 4),
        "symbolic_digit_acc": round(digit_gpt, 4),
        "decode_tok_per_s": round(toks_s_gpt, 1),
    }

    # 2. Evaluate Split Text-JEPA + Block Diffusion across gamma in {0.0, 0.05, 0.2, 1.0}
    for g, mdl in jepas.items():
        mdl.eval()
        with torch.no_grad():
            # Measure prose NLL (masked-chunk 100% mask BPB upper bound)
            B = val_p.shape[0]
            M = mdl.n_chunks
            h = mdl.encode_chunks(val_p)
            mask = nn.Transformer.generate_square_subsequent_mask(M, device=DEVICE)
            c_out = mdl.core_ln(mdl.core(h + mdl.chunk_pos, mask=mask, is_causal=True))
            z_hat = mdl.pred_head(c_out[:, :-1]).reshape(B * (M - 1), 1, mdl.d_model)
            all_mask = torch.full((B * (M - 1), CHUNK_N), MASK_ID, device=DEVICE, dtype=torch.long)
            dec_in = mdl.tok(all_mask) + mdl.sub_pos + mdl.dec_cond(z_hat)
            logits = mdl.dec_head(mdl.dec_ln(mdl.decoder(dec_in)))
            tgt = val_p.view(B, M, CHUNK_N)[:, 1:]
            bpb_j = float(F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt.reshape(-1), ignore_index=PAD_ID).item() / math.log(2.0))

            gen_j = mdl.generate_chunks(val_s[:, :pref_len], n_new_chunks=n_gen_bytes // CHUNK_N)
            pred_ans_j = gen_j[:, ans_pos : ans_pos + 3]
            em_j = float((pred_ans_j == gt_ans).all(dim=1).float().mean().item())
            digit_j = float((pred_ans_j == gt_ans).float().mean().item())

            _ = mdl.generate_chunks(val_p[:16, :32], n_new_chunks=4)
            torch.cuda.synchronize()
            t0 = time.time()
            _ = mdl.generate_chunks(val_p[:16, :32], n_new_chunks=16)  # 16 chunks = 64 bytes
            torch.cuda.synchronize()
            toks_s_j = float((16 * 64) / (time.time() - t0))

        results[f"TextJEPA_BD_gamma_{g}"] = {
            "gamma": g,
            "params": sum(p.numel() for p in mdl.parameters()),
            "prose_bpb": round(bpb_j, 3),
            "symbolic_exact_match": round(em_j, 4),
            "symbolic_digit_acc": round(digit_j, 4),
            "decode_tok_per_s": round(toks_s_j, 1),
            "speedup_vs_ar": round(toks_s_j / toks_s_gpt, 2),
        }
    return results


def main():
    t0 = time.time()
    print(f"=== CLAIM 3B: TEXT-JEPA + BLOCK DIFFUSION (GAMMA SWEEP) VS ISO-PARAM AR GPT ({torch.cuda.get_device_name(0)}) ===")
    data = build_text_and_symbolic_dataset(n_prose=16000, n_sym=16000)
    tr = data["train"]
    B = 128
    steps = 1400

    # 1. Train Iso-Param AR GPT (~25.4M)
    print("\n[Baseline] Training ~25.4M Causal Autoregressive GPT...")
    torch.manual_seed(42)
    gpt = CausalGPTBaseline(d_model=512, n_layer=8, n_head=8).to(DEVICE)
    opt = torch.optim.AdamW(gpt.parameters(), lr=4e-4, weight_decay=1e-2)
    tg = time.time()
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(tr), (B,), device=DEVICE)
        xb = tr[idx]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = gpt(xb[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), xb[:, 1:].reshape(-1), ignore_index=PAD_ID)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gpt.parameters(), 1.0)
        opt.step()
        if step in (1, 700, steps):
            print(f"  AR GPT step={step:4d}/{steps} ({time.time()-tg:.1f}s) | loss={loss.item():.4f}")

    # 2. Train Iso-Param Split Text-JEPA + Block Diffusion across gamma in {0.0, 0.05, 0.2, 1.0}
    jepas = {}
    for g in (0.0, 0.05, 0.2, 1.0):
        print(f"\n[Text-JEPA + BD] Training ~27M Split Text-JEPA (gamma={g})...")
        torch.manual_seed(42)
        mdl = SplitTextJEPABlockDiffusion(d_model=512, core_layers=6, dec_layers=2, n_head=8).to(DEVICE)
        opt_j = torch.optim.AdamW(mdl.parameters(), lr=4e-4, weight_decay=1e-2)
        tj = time.time()
        for step in range(1, steps + 1):
            idx = torch.randint(0, len(tr), (B,), device=DEVICE)
            opt_j.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss, m = mdl.training_step(tr[idx], gamma=g)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt_j.step()
            if step in (1, 700, steps):
                print(f"  Text-JEPA (γ={g:4.2f}) step={step:4d}/{steps} ({time.time()-tj:.1f}s) | jepa={m['loss_jepa']:.4f} bd={m['loss_bd']:.4f} erank={m['erank']:.1f}")
        jepas[g] = mdl

    res = eval_models(gpt, jepas, data)
    print("\n=== CLAIM 3B RESULTS (TEXT-JEPA VS AR GPT) ===")
    print(json.dumps(res, indent=2))

    # Plot Claim 3B figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=160)
    keys = ["AR_GPT_baseline", "TextJEPA_BD_gamma_0.0", "TextJEPA_BD_gamma_0.05", "TextJEPA_BD_gamma_0.2", "TextJEPA_BD_gamma_1.0"]
    lbls = ["AR GPT\n(25M)", "JEPA+BD\nγ=0.0", "JEPA+BD\nγ=0.05", "JEPA+BD\nγ=0.2", "JEPA+BD\nγ=1.0"]
    cols = ["#f59e0b", "#94a3b8", "#10b981", "#3b82f6", "#8b5cf6"]

    axes[0].bar(lbls, [res[k]["symbolic_exact_match"] * 100 for k in keys], color=cols, edgecolor="#222")
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Multi-Hop Symbolic Exact Match (%)")
    axes[0].set_title("Reasoning Exact-Match Accuracy")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(lbls, [res[k]["prose_bpb"] for k in keys], color=cols, edgecolor="#222")
    axes[1].set_ylabel("TinyStories Prose Bits/Byte (Lower Better)")
    axes[1].set_title("Surface Prose Syntax Quality (BPB)")
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].bar(lbls, [res[k]["decode_tok_per_s"] for k in keys], color=cols, edgecolor="#222")
    axes[2].set_ylabel("Decoding Throughput (tokens/s)")
    axes[2].set_title("Parallel Chunk vs. AR Token Decoding Speed")
    axes[2].grid(axis="y", alpha=0.25)

    plt.suptitle("Claim 3B Reality Check: Split Text-JEPA + Block Diffusion vs. Iso-Param Autoregressive GPT", fontsize=11, y=1.02)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_claim3b_text_jepa_vs_ar.png", bbox_inches="tight")
    plt.close(fig)

    (OUT_DIR / "claim3b_report.json").write_text(json.dumps({"device": torch.cuda.get_device_name(0), "elapsed_s": round(time.time() - t0, 1), "results": res}, indent=2))
    print(f"\n=== CLAIM 3B COMPLETE in {(time.time()-t0)/60:.1f} min! ===")


if __name__ == "__main__":
    main()

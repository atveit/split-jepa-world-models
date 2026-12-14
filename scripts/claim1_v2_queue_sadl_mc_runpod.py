#!/usr/bin/env python3
"""Claim 1 v2 Hypothesis Test: EMA Queue-SADL (N=2048 > D) + SIGReg Warmup on Real Minecraft.

Tests our mechanistic explanation for why Exact SADL had erank=11-25 on real Minecraft
in Claim 1 v1 while SIGReg hit erank=56-87 & probe R²=0.41-0.43:
  - In v1, N=192 < D=512..1152 starved Exact SADL's D x D covariance matrix!
  - Here we maintain a 2,048-vector FIFO memory queue of recent (H, Z) states
    (live gradients on current batch B=128 + detached queue = N=2,048 > D ALWAYS!)
    plus a 100-step SIGReg warmup before annealing SADL in!
  - Tests 50M & 150M directly against v1 SADL and v1 SIGReg on real Minecraft clips!

Outputs (artifacts/claim1_v2/):
  - claim1_v2_report.json
  - fig_claim1_v1_vs_v2.png
"""
from __future__ import annotations

import json
import pathlib
import sys
import tarfile
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from split_jepa.encoders import BatchNormProjector, CompactTextEncoder, VisLatentEncoder
from split_jepa.intact_core import (
    EpisodicRingBuffer,
    IsomorphicPredictor,
    SplitWorldModelCore,
    SurpriseGatedStateUpdater,
)
from split_jepa.sadl_sigreg import effective_rank
from scripts.minecraft_split_jepa_runpod import (
    D_ACT,
    DATA_DIR,
    _decode_mp4_stride,
    _parse_vpt_jsonl,
    eval_mc_pose_probes,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = pathlib.Path("artifacts/claim1_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)


class FIFOFeatureQueue:
    """Detached FIFO queue ensuring N_total = 2048 > D for unbiased Exact SADL covariance!"""
    def __init__(self, capacity: int, d_model: int, device: torch.device):
        self.capacity = capacity
        self.H_buf = torch.zeros(0, d_model, device=device)
        self.Z_buf = torch.zeros(0, d_model, device=device)

    def concat_and_update(self, H_live: torch.Tensor, Z_live: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        H_all = torch.cat([H_live, self.H_buf], dim=0) if len(self.H_buf) > 0 else H_live
        Z_all = torch.cat([Z_live, self.Z_buf], dim=0) if len(self.Z_buf) > 0 else Z_live
        new_H = torch.cat([H_live.detach(), self.H_buf], dim=0)[: self.capacity]
        new_Z = torch.cat([Z_live.detach(), self.Z_buf], dim=0)[: self.capacity]
        self.H_buf, self.Z_buf = new_H, new_Z
        return H_all, Z_all


def load_fast_minecraft_latents(n_clips: int = 12, n_tr: int = 180, n_te: int = 40, ep_len: int = 64):
    """Fast 12-clip real Minecraft dataset encoded at batch=256 (~75s on 1x B300)."""
    from diffusers import AutoencoderDC
    t0 = time.time()
    tar_path = str(DATA_DIR / "shard-000000.tar")
    clips = []
    with tarfile.open(tar_path, "r") as tf:
        by_stem: Dict[str, Dict[str, tarfile.TarInfo]] = {}
        for m in tf.getmembers():
            if m.name.endswith(".mp4"):
                by_stem.setdefault(m.name[:-4], {})["mp4"] = m
            elif m.name.endswith(".jsonl"):
                by_stem.setdefault(m.name[:-6], {})["jsonl"] = m
        for stem, pair in sorted(by_stem.items()):
            if "mp4" not in pair or "jsonl" not in pair:
                continue
            acts_full = _parse_vpt_jsonl(tf.extractfile(pair["jsonl"]).read())
            if len(acts_full) < ep_len * 4:
                continue
            try:
                rgbs = _decode_mp4_stride(tf.extractfile(pair["mp4"]).read(), max_frames_strided=900, stride=2)
            except Exception:
                continue
            n_s = min(len(rgbs), len(acts_full) // 2)
            if n_s < ep_len + 4:
                continue
            rgbs = rgbs[:n_s]
            a_trim = acts_full[: n_s * 2].reshape(n_s, 2, D_ACT)
            acts_s = np.concatenate([a_trim[:, :, :8].max(axis=1), a_trim[:, :, 8:].sum(axis=1)], axis=-1)
            if float(rgbs[::8].mean()) < 52.0:
                continue
            clips.append((rgbs, acts_s))
            if len(clips) >= n_clips:
                break

    tr_clips, te_clips = clips[:-2], clips[-2:]
    def sample_eps(cl, n_e, seed):
        rng = np.random.default_rng(seed)
        cands = [(ci, s) for ci, (r, _) in enumerate(cl) for s in range(0, len(r) - ep_len, 24)]
        idxs = rng.choice(len(cands), size=n_e, replace=(len(cands) < n_e))
        rs, as_, ps = [], [], []
        for idx in idxs:
            ci, s = cands[idx]
            r, a = cl[ci]
            rw, aw = r[s:s+ep_len], a[s:s+ep_len]
            cy, cp = np.cumsum(aw[:, 8]) * 0.35, np.cumsum(aw[:, 9]) * 0.35
            cf, clat = np.cumsum(aw[:, 0] - aw[:, 1]) / 20.0, np.cumsum(aw[:, 3] - aw[:, 2]) / 20.0
            ps.append(np.stack([np.sin(cy), np.cos(cy), cp, cf, clat, aw[:, 8], aw[:, 9]], axis=-1).astype(np.float32))
            rs.append(rw); as_.append(aw)
        return np.stack(rs), np.stack(as_), np.stack(ps)

    tr_r, tr_a, tr_p = sample_eps(tr_clips, n_tr, 42)
    te_r, te_a, te_p = sample_eps(te_clips, n_te, 99)
    all_r = np.concatenate([tr_r, te_r], axis=0)
    E, T = all_r.shape[:2]
    dcae = AutoencoderDC.from_pretrained("mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers", torch_dtype=torch.float16).to(DEVICE).eval()
    flat = all_r.reshape(E * T, 256, 256, 3)
    chunks = []
    with torch.no_grad():
        for i in range(0, E * T, 256):
            xb = torch.from_numpy(flat[i:i+256]).to(DEVICE, dtype=torch.float16).permute(0, 3, 1, 2) / 127.5 - 1.0
            chunks.append(dcae.encode(xb).latent.cpu())
    lats = torch.cat(chunks, dim=0).view(E, T, 32, 8, 8)
    print(f"  Encoded {E*T} Minecraft frames in {time.time()-t0:.1f}s")
    return {
        "lat_tr": lats[:n_tr].to(DEVICE, dtype=torch.float16),
        "lat_te": lats[n_tr:].to(DEVICE, dtype=torch.float16),
        "act_tr": torch.from_numpy(tr_a).to(DEVICE, dtype=torch.float32),
        "act_te": torch.from_numpy(te_a).to(DEVICE, dtype=torch.float32),
        "pose_tr": tr_p,
        "pose_te": te_p,
    }


def run_scale_test(label: str, d: int, el: int, pl: int, nh: int, mode: str, data: dict, steps: int = 500):
    torch.manual_seed(42)
    X_tr, A_tr, P_tr = data["lat_tr"], data["act_tr"], data["pose_tr"]
    X_te, A_te, P_te = data["lat_te"], data["act_te"], data["pose_te"]
    E_tr, T = X_tr.shape[:2]

    core = SplitWorldModelCore(
        enc_vis=VisLatentEncoder(32, 8, 8, 1, d_model=d, n_layer=el, n_head=nh),
        enc_txt=CompactTextEncoder(256, 16, 256, d, 2, 4),
        bn_proj=BatchNormProjector(d, d * 2),
        pred=IsomorphicPredictor(d, D_ACT, 1, n_layer=pl, n_head=nh),
        state_updater=SurpriseGatedStateUpdater(d, init_gate_bias=-2.0),
        ring_buffer=EpisodicRingBuffer(d, nh),
        reg_mode="sadl" if "sadl" in mode else "sigreg",
    ).to(DEVICE)
    n_params = sum(p.numel() for p in core.parameters())
    opt = torch.optim.AdamW(core.parameters(), lr=3e-4, weight_decay=1e-2, fused=True)
    queue = FIFOFeatureQueue(capacity=2048, d_model=d, device=DEVICE)

    B = 128
    t0 = time.time()
    for step in range(1, steps + 1):
        ep = torch.randint(0, E_tr, (B,), device=DEVICE)
        t_st = torch.randint(1, T - 9, (B,), device=DEVICE)
        x_seq = torch.stack([X_tr[ep, t_st + k] for k in range(5)], dim=1).float()  # 4-step multi-step rollout!
        a_seq = torch.stack([A_tr[ep, t_st + k] for k in range(4)], dim=1)
        x_goal = X_tr[ep, (t_st + 8).clamp(max=T - 1)].float()

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_seq = core.enc_vis(x_seq.flatten(0, 1)).view(B, 5, d)
            hg = core.enc_vis(x_goal)
            # Closed-loop 4-step rollout loss (explicitly supervises cumulative motion/yaw!)
            s = h_seq[:, 0]
            loss_fwd = torch.zeros((), device=DEVICE)
            for k in range(4):
                s_hat = core.pred.forward_dynamics(s, a_seq[:, k])
                loss_fwd = loss_fwd + F.mse_loss(s_hat, h_seq[:, k + 1].detach())
                s = core.state_updater(s_hat, h_seq[:, k + 1])
            loss_fwd = loss_fwd / 4.0

            H_live = torch.cat([h_seq[:, 0], h_seq[:, 2], hg], dim=0)  # [384, D]
            Z_live = core.bn_proj(H_live)
            lsr, q_reg = core.sigreg(Z_live)

            if mode == "queue_sadl_hybrid":
                H_q, Z_q = queue.concat_and_update(H_live, Z_live)
                # 100-step SIGReg warmup, then Lazy Queue-SADL every 2 steps (N=2048 > D!)
                if step > 100 and step % 2 == 0:
                    lsd, sd_st = core.sadl(H_q, Z_q, q_reg)
                    sadl_w = 0.02 * min(1.0, (step - 100) / 100.0)
                else:
                    lsd = torch.zeros((), device=DEVICE)
                    sadl_w = 0.0
                loss = loss_fwd + 0.06 * lsr + sadl_w * lsd
            elif mode == "v1_sadl_no_queue":
                lsd, _ = core.sadl(H_live[:192], Z_live[:192], q_reg)
                loss = loss_fwd + 0.015 * lsr + 0.05 * lsd
            else:  # sigreg_only
                loss = loss_fwd + 0.06 * lsr

        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()

    train_s = time.time() - t0
    core.eval()
    with torch.no_grad():
        # Rollout persistent state on train & unseen test clips
        def eval_roll(X_s, A_s):
            zs = []
            for b0 in range(0, len(X_s), 32):
                xb, ab = X_s[b0:b0+32].float(), A_s[b0:b0+32]
                B_c, T_c = xb.shape[:2]
                hs = core.enc_vis(xb.flatten(0, 1)).view(B_c, T_c, d)
                s = hs[:, 0]
                seq = [s]
                for t in range(1, T_c):
                    sp = core.pred.forward_dynamics(s, ab[:, t - 1])
                    s = core.state_updater(sp, hs[:, t])
                    seq.append(s)
                zs.append(torch.stack(seq, dim=1).cpu().numpy())
            return np.concatenate(zs, axis=0)

        Z_tr = eval_roll(X_tr, A_tr)
        Z_te = eval_roll(X_te, A_te)
        # 8-step open-loop cosine on unseen clips
        h_te0 = core.enc_vis(X_te[:, 0].float())
        h_te8 = core.enc_vis(X_te[:, 8].float())
        s = h_te0
        for k in range(8):
            s = core.pred.forward_dynamics(s, A_te[:, k])
        cos8 = float(F.cosine_similarity(s, h_te8, dim=-1).mean())
        erank_v = float(effective_rank(torch.from_numpy(Z_te[:, ::4].reshape(-1, d)).to(DEVICE)))

    sl = slice(4, T, 4)
    probes = eval_mc_pose_probes(Z_tr[:, sl].reshape(-1, d), P_tr[:, sl].reshape(-1, 7),
                                 Z_te[:, sl].reshape(-1, d), P_te[:, sl].reshape(-1, 7))
    res = {
        "scale": label, "mode": mode, "params": n_params, "d_model": d,
        "train_s": round(train_s, 1), "erank_vis": round(erank_v, 2),
        "erank_frac": round(erank_v / d, 4), "rollout_cos8": round(cos8, 4),
        "probes": probes,
    }
    print(f"  [{label:4s} | {mode:17s}] {train_s:5.1f}s | erank={erank_v:6.1f} ({100*erank_v/d:4.1f}%) | "
          f"mean_R2={probes['mean_r2']:.4f} (fwd={probes['cum_fwd']:.3f}, lat={probes['cum_lat']:.3f}) | cos8={cos8:.4f}")
    return res


def main():
    t_all = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    print("[Claim 1 v2] Testing EMA Queue-SADL (N=2048 > D) + SIGReg Warmup on Real Minecraft...")
    data = load_fast_minecraft_latents()

    runs = [
        run_scale_test("50M",  512, 10, 3,  8, "v1_sadl_no_queue",  data),
        run_scale_test("50M",  512, 10, 3,  8, "queue_sadl_hybrid", data),
        run_scale_test("50M",  512, 10, 3,  8, "sigreg_only",       data),
        run_scale_test("150M", 896, 12, 4, 14, "queue_sadl_hybrid", data),
    ]
    report = {"device": torch.cuda.get_device_name(0), "elapsed_s": round(time.time() - t_all, 1), "runs": runs}
    (OUT_DIR / "claim1_v2_report.json").write_text(json.dumps(report, indent=2))

    # Plot v1 vs v2 Queue-SADL rescue
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    lbls = [f"{r['scale']}\n{r['mode']}" for r in runs]
    cols = ["#ef4444", "#10b981", "#38bdf8", "#059669"]
    ers = [r["erank_vis"] for r in runs]
    r2s = [r["probes"]["mean_r2"] for r in runs]
    axes[0].bar(lbls, ers, color=cols)
    axes[0].set_ylabel("Effective Rank (erank)")
    axes[0].set_title("Curing N < D SADL Starvation via 2048-Vector FIFO Queue")
    for i, v in enumerate(ers):
        axes[0].text(i, v + 1.5, f"{v:.1f}", ha="center", fontweight="bold")

    axes[1].bar(lbls, r2s, color=cols)
    axes[1].set_ylabel("Unseen Minecraft Odometry Probe Mean R²")
    axes[1].set_title("Downstream Physics Probe R² (Queue-SADL vs v1 SADL)")
    for i, v in enumerate(r2s):
        axes[1].text(i, v + 0.01, f"{v:.3f}", ha="center", fontweight="bold")

    fig.suptitle("Claim 1 v2 Hypothesis Test: FIFO Queue-SADL (N=2048 > D) + SIGReg Warmup on Real Minecraft", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_claim1_v1_vs_v2.png")
    plt.close(fig)
    print(f"\n=== CLAIM 1 V2 COMPLETE in {report['elapsed_s']/60:.2f} min! ===")


if __name__ == "__main__":
    main()

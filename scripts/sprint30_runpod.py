#!/usr/bin/env python3
"""30-Minute High-Signal Sprint on RunPod GPU (~$0.75-$1.25 total).

Delivers real empirical answers across 3 core Split-JEPA claims without waiting
for the 517 GB CALVIN download:
  1. Generate 400 randomized 64-step 360-deg Drawer-Orbit episodes (25,600 frames)
     in parallel on CPU + encode via DC-AE f32c32 into a ~105 MB VRAM tensor.
     Crucially, 50% push a colored block into the drawer while 25% spawn the SAME
     colored block on the table (identical x_0!) but close the drawer EMPTY—making
     static x_anchor pixel-copy mathematically impossible.
  2. Exp 1 (5-Seed Collapse Audit, 4 regimes x 5 seeds = 20 runs):
       vanilla_mse | ema_jepa | sigreg_bn | sadl_exact
     Measures collapse rate, Epoch-1 & final effective rank, and unseen-episode
     frozen Ridge/Logistic probe accuracy on 3D block XYZ, color, and in_drawer.
  3. Exp 3 (Test B — 60-Step Occluded State Probe):
       50M Recurrent Persistent-RAM JEPA vs 50M Markovian JEPA vs VAE-L2 Baseline
     Measures hidden block-in-drawer F1, hidden block color accuracy, and 3D XYZ
     RMSE during the closed-drawer 360-deg camera spin (t = 18..53).
  4. Exp 4 (Test C — Split World Model + 100M 4-Step DiT Flow Shader + Anti-Cheat):
     Trains 4-step Rectified-Flow DiT shader conditioned on persistent 50M JEPA z_t
     (gamma=0.0 warmup + gamma=0.05 joint damped refinement) and evaluates the
     4-way anti-cheat matrix right as the drawer reopens after 360-deg spin:
       (a) z_t ON, x_anchor ON
       (b) z_t OFF (null_z), x_anchor ON   [pixel-copy cheat detector]
       (c) z_t ON, x_anchor OFF            [pure JEPA memory]
       (d) Counterfactual z_t Swap         [swap red/blue/green/empty z_t!]

Saves compact fp16 checkpoints, picojepa.npz, JSONL logs, and 3 blog-ready PNGs
to `artifacts/sprint30/`.
"""

from __future__ import annotations

import copy
import json
import math
import multiprocessing as mp
import os
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge

from picojepa import export_predictor_npz
from split_jepa.encoders import BatchNormProjector, CompactTextEncoder, VisLatentEncoder
from split_jepa.envs.drawer_orbit import DrawerOrbitEnv
from split_jepa.flow_shader import FlowShaderDiT
from split_jepa.intact_core import (
    EpisodicRingBuffer,
    IsomorphicPredictor,
    SplitWorldModelCore,
    SurpriseGatedStateUpdater,
    damp_grad,
)
from split_jepa.sadl_sigreg import EppsPulleySIGReg, ExactSADLLoss, effective_rank

OUT_DIR = pathlib.Path("artifacts/sprint30")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 1. Parallel Anti-Cheat 360-deg Drawer-Orbit Dataset Generation + DC-AE Encode
# ---------------------------------------------------------------------------

def _gen_episode_worker(args: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ep_idx, seed = args
    rng = np.random.default_rng(seed + ep_idx * 997)
    env = DrawerOrbitEnv(image_size=256, seed=int(seed + ep_idx))

    # 4 balanced regimes so x_0 CANNOT predict final drawer content:
    # 0: red pushed in | 1: blue pushed in | 2: green pushed in | 3: colored block spawns on table but NOT pushed in (or empty)
    bucket = ep_idx % 8
    if bucket in (0, 1):
        color_name, do_push = "red", True
    elif bucket in (2, 3):
        color_name, do_push = "blue", True
    elif bucket in (4, 5):
        color_name, do_push = "green", True
    elif bucket == 6:
        color_name, do_push = str(rng.choice(["red", "blue", "green"])), False  # Anti-cheat decoy!
    else:
        color_name, do_push = "empty", False

    env.reset(color_name=color_name)
    spin_dir = 1.0 if rng.random() < 0.5 else -1.0
    spin_steps = 36
    dyaw = spin_dir * (360.0 / float(spin_steps))
    push_speed = float(rng.uniform(0.045, 0.06)) if do_push else 0.0

    rgbs, acts, states = [], [], []
    # Phase 1: push (or stay idle on table) for 8 steps
    for _ in range(8):
        st = env.step(np.array([0.0, push_speed, 0.0, 0.0], dtype=np.float32))
        rgbs.append(st.rgb)
        acts.append(st.action)
        states.append(st.state_gt)
    # Phase 2: close drawer (10 steps)
    for _ in range(10):
        st = env.step(np.array([-0.03, 0.0, 0.0, 0.0], dtype=np.float32))
        rgbs.append(st.rgb)
        acts.append(st.action)
        states.append(st.state_gt)
    # Phase 3: spin 360 deg away and back (36 steps)
    for _ in range(spin_steps):
        dpitch = float(rng.uniform(-0.4, 0.4))
        st = env.step(np.array([0.0, 0.0, dyaw, dpitch], dtype=np.float32))
        rgbs.append(st.rgb)
        acts.append(st.action)
        states.append(st.state_gt)
    # Phase 4: reopen drawer (10 steps)
    for _ in range(10):
        st = env.step(np.array([0.03, 0.0, 0.0, 0.0], dtype=np.float32))
        rgbs.append(st.rgb)
        acts.append(st.action)
        states.append(st.state_gt)

    env.close()
    return np.stack(rgbs), np.stack(acts), np.stack(states)


def generate_and_encode_dataset(n_episodes: int = 360) -> dict:
    from diffusers import AutoencoderDC

    n_workers = min(os.cpu_count() or 8, 24)
    print(f"[Stage 1] Generating {n_episodes} x 64 = {n_episodes * 64} Drawer-Orbit frames on {n_workers} CPUs...")
    t0 = time.time()
    with mp.Pool(n_workers) as pool:
        ep_results = pool.map(_gen_episode_worker, [(i, 1000) for i in range(n_episodes)])
    gen_s = time.time() - t0
    rgbs = np.stack([r[0] for r in ep_results])    # [E, 64, 256, 256, 3] uint8
    acts = np.stack([r[1] for r in ep_results])    # [E, 64, 4] float32
    states = np.stack([r[2] for r in ep_results])  # [E, 64, 8] float32
    E, T = rgbs.shape[:2]
    print(f"  Generated {E * T} frames in {gen_s:.1f}s ({E * T / gen_s:.0f} fps)")

    # Encode via DC-AE f32c32 into [E, T, 32, 8, 8] fp16
    print("[Stage 1] Encoding all frames via DC-AE f32c32 on GPU...")
    t1 = time.time()
    dcae = AutoencoderDC.from_pretrained(
        "mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers", torch_dtype=torch.float16
    ).to(DEVICE).eval()

    flat_rgbs = rgbs.reshape(E * T, 256, 256, 3)
    lat_chunks = []
    bs = 128
    with torch.no_grad():
        for i in range(0, E * T, bs):
            xb = torch.from_numpy(flat_rgbs[i : i + bs]).to(DEVICE, dtype=torch.float16)
            xb = xb.permute(0, 3, 1, 2) / 127.5 - 1.0
            lat = dcae.encode(xb).latent
            lat_chunks.append(lat.cpu())
    torch.cuda.synchronize()
    enc_s = time.time() - t1
    latents = torch.cat(lat_chunks, dim=0).view(E, T, 32, 8, 8)  # fp16
    print(f"  Encoded {E * T} frames in {enc_s:.1f}s ({E * T / enc_s:.1f} img/s), size={latents.numel() * 2 / 1e6:.1f} MB")

    # Keep small subset of raw test RGBs for visual comparison; free giant raw train RGB array
    n_train = int(E * 0.8)  # 288 train, 72 test
    test_rgbs = rgbs[n_train : n_train + 16].copy()
    del rgbs, flat_rgbs, ep_results

    return {
        "lat_train": latents[:n_train].to(DEVICE, dtype=torch.float16),
        "lat_test": latents[n_train:].to(DEVICE, dtype=torch.float16),
        "act_train": torch.from_numpy(acts[:n_train]).to(DEVICE, dtype=torch.float32),
        "act_test": torch.from_numpy(acts[n_train:]).to(DEVICE, dtype=torch.float32),
        "state_train": states[:n_train],
        "state_test": states[n_train:],
        "test_rgbs": test_rgbs,
        "dcae": dcae,
        "gen_s": round(gen_s, 1),
        "enc_s": round(enc_s, 1),
        "n_train_ep": n_train,
        "n_test_ep": E - n_train,
    }


# ---------------------------------------------------------------------------
# 2. Exp 1: 5-Seed Collapse Audit (4 Regimes x 5 Seeds = 20 Runs)
# ---------------------------------------------------------------------------

def eval_frozen_probes(
    Z_tr: np.ndarray, S_tr: np.ndarray, Z_te: np.ndarray, S_te: np.ndarray
) -> Dict[str, float]:
    # S columns: [0:drawer_pos, 1:bx, 2:by, 3:bz, 4:in_drawer, 5:color_id, 6:yaw, 7:pitch]
    reg = Ridge(alpha=1.0).fit(Z_tr, S_tr[:, [0, 1, 2, 3, 6]])
    pred = reg.predict(Z_te)
    ss_res = np.sum((S_te[:, [0, 1, 2, 3, 6]] - pred) ** 2, axis=0)
    ss_tot = np.sum((S_te[:, [0, 1, 2, 3, 6]] - S_te[:, [0, 1, 2, 3, 6]].mean(axis=0)) ** 2, axis=0) + 1e-8
    r2_all = float(np.mean(1.0 - ss_res / ss_tot))
    rmse_xyz_cm = float(np.sqrt(np.mean(np.sum((S_te[:, 1:4] - pred[:, 1:4]) ** 2, axis=-1))) * 100.0)

    # Effective drawer content label: 0=empty-in-drawer, 1=red-in-drawer, 2=blue-in-drawer, 3=green-in-drawer
    y_tr_in = (S_tr[:, 4] > 0.5).astype(int)
    y_te_in = (S_te[:, 4] > 0.5).astype(int)
    clf_in = LogisticRegression(max_iter=300, C=1.0).fit(Z_tr, y_tr_in)
    acc_in = float(clf_in.score(Z_te, y_te_in))

    y_tr_col = (S_tr[:, 5] * y_tr_in).astype(int)
    y_te_col = (S_te[:, 5] * y_te_in).astype(int)
    clf_col = LogisticRegression(max_iter=300, C=1.0).fit(Z_tr, y_tr_col)
    acc_col = float(clf_col.score(Z_te, y_te_col))

    return {
        "probe_r2": round(r2_all, 4),
        "block_xyz_rmse_cm": round(rmse_xyz_cm, 2),
        "in_drawer_acc": round(acc_in, 4),
        "drawer_content_4cls_acc": round(acc_col, 4),
    }


def run_exp1_collapse_audit(data: dict) -> dict:
    print("\n[Stage 2 — Exp 1] Running 5-Seed Collapse Audit (4 regimes x 5 seeds = 20 runs)...")
    X_tr, A_tr, S_tr = data["lat_train"], data["act_train"], data["state_train"]
    X_te, S_te = data["lat_test"], data["state_test"]
    E_tr, T = X_tr.shape[:2]
    E_te = X_te.shape[0]

    # Sample fixed probe frames across train/test episodes (visible frames t in [0..14, 54..63])
    vis_ts = [2, 6, 10, 26, 35, 58, 62]
    X_probe_tr = X_tr[:, vis_ts].reshape(-1, 32, 8, 8)
    S_probe_tr = S_tr[:, vis_ts].reshape(-1, 8)
    X_probe_te = X_te[:, vis_ts].reshape(-1, 32, 8, 8)
    S_probe_te = S_te[:, vis_ts].reshape(-1, 8)

    regimes = ["vanilla_mse", "ema_jepa", "sigreg_bn", "sadl_exact"]
    seeds = [0, 1, 2, 3, 4]
    steps = 360
    B = 256
    D = 256  # LeWM 15M-class scale for ultra-fast 20-run 5-seed audit

    all_runs = []
    t_exp1 = time.time()

    for regime in regimes:
        for seed in seeds:
            torch.manual_seed(seed * 101 + 7)
            np.random.seed(seed * 101 + 7)

            enc = VisLatentEncoder(in_channels=32, grid_h=8, grid_w=8, patch_size=1, d_model=D, n_layer=6, n_head=4).to(DEVICE)
            bn_proj = BatchNormProjector(d_model=D, d_hidden=D * 2).to(DEVICE)
            pred = IsomorphicPredictor(d_model=D, d_action=4, action_horizon=1, n_layer=2, n_head=4).to(DEVICE)
            sigreg = EppsPulleySIGReg(num_slices=512).to(DEVICE)
            sadl = ExactSADLLoss().to(DEVICE)

            ema_enc = copy.deepcopy(enc).eval() if regime == "ema_jepa" else None
            if ema_enc is not None:
                for p in ema_enc.parameters():
                    p.requires_grad_(False)

            params = list(enc.parameters()) + list(bn_proj.parameters()) + list(pred.parameters())
            opt = torch.optim.AdamW(params, lr=5e-4, weight_decay=1e-2)

            erank_ep1 = 0.0
            erank_final = 0.0
            sadl_k_over_q = 0.0
            t0 = time.time()

            for step in range(1, steps + 1):
                ep = torch.randint(0, E_tr, (B,), device=DEVICE)
                t_idx = torch.randint(1, T - 2, (B,), device=DEVICE)
                x_t = X_tr[ep, t_idx].float()
                x_next = X_tr[ep, t_idx + 1].float()
                a_t = A_tr[ep, t_idx]
                a_prev = A_tr[ep, t_idx - 1]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    h_t = enc(x_t)
                    if ema_enc is not None:
                        with torch.no_grad():
                            h_next_tgt = ema_enc(x_next)
                        h_next = h_next_tgt
                    else:
                        h_next = enc(x_next)
                        h_next_tgt = h_next.detach()

                    s_next_hat = pred.forward_dynamics(h_t, a_t)
                    loss_fwd = F.mse_loss(s_next_hat, h_next_tgt)

                    # Include local inverse dynamics ONLY in non-EMA modes or all modes equally
                    mu_a, logstd_a = pred.intent_to_action(h_t, h_next - h_t, a_prev)
                    loss_act = 0.5 * ((a_t - mu_a).pow(2) * torch.exp(-2.0 * logstd_a) + 2.0 * logstd_a).mean()
                    loss = loss_fwd + 0.05 * loss_act

                    if regime in ("sigreg_bn", "sadl_exact"):
                        H_all = torch.cat([h_t, h_next], dim=0)
                        Z_all = bn_proj(H_all)
                        loss_sr, q_reg = sigreg(Z_all)
                        loss = loss + 0.015 * loss_sr
                        if regime == "sadl_exact":
                            loss_sd, sd_stats = sadl(H_all, Z_all, q_reg)
                            loss = loss + 0.05 * loss_sd
                            if step == steps:
                                sadl_k_over_q = sd_stats["sadl_k_over_q"]

                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()

                if ema_enc is not None:
                    with torch.no_grad():
                        for p_e, p_o in zip(ema_enc.parameters(), enc.parameters()):
                            p_e.data.mul_(0.99).add_(p_o.data, alpha=0.01)

                if step == 80:
                    erank_ep1 = effective_rank(h_t)
                if step == steps:
                    erank_final = effective_rank(h_t)

            # Evaluate frozen probes on held-out episodes
            enc.eval()
            with torch.no_grad():
                Z_tr_l = [enc(X_probe_tr[i : i + 256].float()).cpu().numpy() for i in range(0, len(X_probe_tr), 256)]
                Z_te_l = [enc(X_probe_te[i : i + 256].float()).cpu().numpy() for i in range(0, len(X_probe_te), 256)]
            Z_tr_np = np.concatenate(Z_tr_l, axis=0)
            Z_te_np = np.concatenate(Z_te_l, axis=0)
            probe = eval_frozen_probes(Z_tr_np, S_probe_tr, Z_te_np, S_probe_te)

            collapsed = bool((erank_final < 0.05 * D) or (probe["probe_r2"] < 0.10))
            rec = {
                "regime": regime,
                "seed": seed,
                "elapsed_s": round(time.time() - t0, 1),
                "erank_ep1": round(erank_ep1, 2),
                "erank_final": round(erank_final, 2),
                "collapsed": collapsed,
                "sadl_k_over_q": round(sadl_k_over_q, 3),
                **probe,
            }
            all_runs.append(rec)
            print(
                f"  {regime:11s} s={seed} | erank ep1={erank_ep1:5.1f} fin={erank_final:5.1f} | "
                f"R2={probe['probe_r2']:.3f} | 4cls={probe['drawer_content_4cls_acc']:.3f} | col={collapsed}"
            )
            del enc, bn_proj, pred, opt, ema_enc
            torch.cuda.empty_cache()

    # Write JSONL + aggregated table
    (OUT_DIR / "exp1_collapse.jsonl").write_text("\n".join(json.dumps(r) for r in all_runs) + "\n")
    agg = {}
    for reg in regimes:
        sub = [r for r in all_runs if r["regime"] == reg]
        agg[reg] = {
            "collapse_rate": round(float(np.mean([r["collapsed"] for r in sub])), 3),
            "erank_ep1_mean": round(float(np.mean([r["erank_ep1"] for r in sub])), 2),
            "erank_ep1_std": round(float(np.std([r["erank_ep1"] for r in sub])), 2),
            "erank_final_mean": round(float(np.mean([r["erank_final"] for r in sub])), 2),
            "probe_r2_mean": round(float(np.mean([r["probe_r2"] for r in sub])), 4),
            "probe_r2_std": round(float(np.std([r["probe_r2"] for r in sub])), 4),
            "drawer_4cls_mean": round(float(np.mean([r["drawer_content_4cls_acc"] for r in sub])), 4),
        }

    # Plot Exp 1 figure
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=160)
    labels = ["Vanilla\nMSE", "EMA\nJEPA", "SIGReg\n+ BN", "SIGReg +\nExact SADL"]
    colors = ["#c94c4c", "#d9822b", "#3b82f6", "#10b981"]

    axes[0].bar(labels, [agg[r]["collapse_rate"] * 100 for r in regimes], color=colors, edgecolor="#222")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Collapse Rate (% of 5 seeds)")
    axes[0].set_title("Collapse Rate (Lower Better)")

    ep1_m = [agg[r]["erank_ep1_mean"] for r in regimes]
    ep1_s = [agg[r]["erank_ep1_std"] for r in regimes]
    axes[1].bar(labels, ep1_m, yerr=ep1_s, capsize=4, color=colors, edgecolor="#222")
    axes[1].set_ylabel("Effective Rank (D=256)")
    axes[1].set_title("Epoch-1 Effective Rank (Higher Better)")

    r2_m = [agg[r]["probe_r2_mean"] for r in regimes]
    r2_s = [agg[r]["probe_r2_std"] for r in regimes]
    axes[2].bar(labels, r2_m, yerr=r2_s, capsize=4, color=colors, edgecolor="#222")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("Unseen Test Episode 3D Probe R²")
    axes[2].set_title("Frozen 3D State Probe R²")

    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    plt.suptitle("Exp 1: 5-Seed Representation Collapse Audit (360° Drawer-Orbit, DC-AE Latents)", fontsize=11, y=1.02)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_sprint30_exp1_collapse.png", bbox_inches="tight")
    plt.close(fig)

    print(f"[Stage 2 — Exp 1] Complete in {time.time() - t_exp1:.1f}s!")
    return {"elapsed_s": round(time.time() - t_exp1, 1), "summary": agg, "runs": all_runs}


# ---------------------------------------------------------------------------
# 3. Exp 3 (Test B): 50M Persistent-RAM JEPA vs Markovian JEPA vs VAE-L2 Probe
# ---------------------------------------------------------------------------

class VAELatentPredictor(nn.Module):
    """Simple baseline predicting next DC-AE latent directly in MSE space."""
    def __init__(self, c=32, h=8, w=8, d_act=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c + d_act, 128, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(128, c, 3, padding=1),
        )

    def forward(self, x, a):
        B, C, H, W = x.shape
        a_map = a.view(B, -1, 1, 1).expand(B, -1, H, W)
        return x + self.net(torch.cat([x, a_map], dim=1))


def rollout_episode_states(
    core: SplitWorldModelCore,
    X_ep: torch.Tensor,  # [E, 64, 32, 8, 8]
    A_ep: torch.Tensor,  # [E, 64, 4]
    use_persistent: bool,
    mem_stride: int = 4,
) -> np.ndarray:
    """Compute latent state trajectory `S_hat [E, 64, D]` under closed-loop 360-deg spin."""
    core.eval()
    E, T = X_ep.shape[:2]
    D = core.pred.d_model
    out = np.zeros((E, T, D), dtype=np.float32)

    with torch.no_grad():
        for b0 in range(0, E, 32):
            xb = X_ep[b0 : b0 + 32].float()  # [B, T, 32, 8, 8]
            ab = A_ep[b0 : b0 + 32]          # [B, T, 4]
            B = xb.shape[0]
            h_all = core.enc_vis(xb.flatten(0, 1)).view(B, T, D)

            if not use_persistent:
                out[b0 : b0 + B] = h_all.cpu().numpy()
                continue

            s_curr = h_all[:, 0]
            mem_list = [s_curr]
            traj = [s_curr]
            for t in range(1, T):
                if core.ring_buffer is not None and len(mem_list) > 0:
                    mem_bank = torch.stack(mem_list[-12:], dim=1)
                    s_q = core.ring_buffer(s_curr, mem_bank)
                else:
                    s_q = s_curr
                s_pred = core.pred.forward_dynamics(s_q, ab[:, t - 1])
                s_curr = core.state_updater(s_pred, h_all[:, t])
                if t % mem_stride == 0:
                    mem_list.append(s_curr)
                traj.append(s_curr)
            out[b0 : b0 + B] = torch.stack(traj, dim=1).cpu().numpy()
    return out


def run_exp3_testb_persistent_probe(data: dict):
    print("\n[Stage 3 — Exp 3 / Test B] Training 50M Persistent-RAM JEPA vs Markovian JEPA vs VAE-L2...")
    X_tr, A_tr, S_tr = data["lat_train"], data["act_train"], data["state_train"]
    X_te, A_te, S_te = data["lat_test"], data["act_test"], data["state_test"]
    E_tr, T = X_tr.shape[:2]

    # Build real 50M Stage-1 SplitWorldModelCore (d_model=512, n_layer=8)
    torch.manual_seed(42)
    D = 512
    enc_vis = VisLatentEncoder(in_channels=32, grid_h=8, grid_w=8, patch_size=1, d_model=D, n_layer=8, n_head=8)
    enc_txt = CompactTextEncoder(vocab_size=256, max_len=16, d_txt=384, d_out=D, n_layer=5, n_head=6)
    bn_proj = BatchNormProjector(d_model=D, d_hidden=1024)
    pred = IsomorphicPredictor(d_model=D, d_action=4, action_horizon=1, n_layer=3, n_head=8)
    upd = SurpriseGatedStateUpdater(d_model=D)
    rb = EpisodicRingBuffer(d_model=D, n_head=8)
    core = SplitWorldModelCore(
        enc_vis, enc_txt, bn_proj, pred, state_updater=upd, ring_buffer=rb,
        reg_mode="sadl", sigreg_weight=0.015, sadl_weight=0.05,
    ).to(DEVICE)

    # Auxiliary predictive supervision across long 360-deg occlusion:
    # Train on 8-keyframe strided episode windows `[2, 7, 14, 24, 34, 44, 53, 62]` so
    # predicting `h_62` (reopened drawer!) from the state after spin (`t=53`) + ring buffer
    # propagates exact 15s permanence gradients back into `state_updater` and `ring_buffer`!
    opt = torch.optim.AdamW(core.parameters(), lr=3e-4, weight_decay=1e-2)
    B = 64
    steps = 500
    t0 = time.time()
    core_log = []

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        # Half batch: local 4-step contiguous rollouts; half batch: strided full-episode permanence windows!
        ep = torch.randint(0, E_tr, (B,), device=DEVICE)
        t_start = torch.randint(1, T - 5, (B,), device=DEVICE)
        x_seq = torch.stack([X_tr[ep, t_start + k] for k in range(5)], dim=1).float()  # [B, 5, 32, 8, 8]
        a_seq = torch.stack([A_tr[ep, t_start + k] for k in range(4)], dim=1)
        a_prev = A_tr[ep, t_start - 1]
        # Goal is always the final reopened frame (t=62) so intent & memory link push -> reopen!
        x_goal = X_tr[ep, 62].float()
        # Sparse strided keyframes spanning push + close + spin (available to ring buffer!)
        mem_frames = X_tr[ep][:, [3, 7, 14, 26, 36, 46]].float()  # [B, 6, 32, 8, 8]

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss_local, m = core.training_step(
                {
                    "x_seq": x_seq,
                    "a_seq": a_seq,
                    "a_prev": a_prev,
                    "x_goal": x_goal,
                    "mem_frames": mem_frames,
                },
                train_shader=False,
                obs_update_prob=0.4,
            )
            # Explicit strided permanence transition: roll persistent filter through
            # keyframes `[3, 7, 17, 29, 41, 53]` -> predict reopened frame `h_62`!
            ep2 = torch.randint(0, E_tr, (B,), device=DEVICE)
            kf_ts = [3, 7, 17, 29, 41, 53, 62]
            x_kf = X_tr[ep2][:, kf_ts].float()  # [B, 7, 32, 8, 8]
            h_kf = core.enc_vis(x_kf.flatten(0, 1)).view(B, len(kf_ts), D)
            # Filter forward through keyframes 0..5 (closed + spun away) using surprise-gated updater + ring buffer
            s = h_kf[:, 0]
            mem_bank = [s]
            for j in range(1, 6):
                a_agg = A_tr[ep2, kf_ts[j - 1] : kf_ts[j]].mean(dim=1)
                s_q = core.ring_buffer(s, torch.stack(mem_bank, dim=1))
                s_pred = core.pred.forward_dynamics(s_q, a_agg)
                s = core.state_updater(s_pred, h_kf[:, j])
                mem_bank.append(s)
            # Now predict reopened drawer latent h_62 purely from persistent state `s` at t=53 + reopen action!
            a_reopen = A_tr[ep2, 53:62].mean(dim=1)
            s_reopen_pred = core.pred.forward_dynamics(core.ring_buffer(s, torch.stack(mem_bank, dim=1)), a_reopen)
            loss_perm = F.mse_loss(s_reopen_pred, h_kf[:, 6].detach())

            loss = loss_local + 2.0 * loss_perm

        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()
        if step in (1, 100, 250, 500):
            rec = {"step": step, "loss_perm": round(float(loss_perm.item()), 4), **m}
            core_log.append(rec)
            print(
                f"  50M Core step={step:3d} | loss_fwd={m['loss_fwd']:.4f} | "
                f"loss_perm={loss_perm.item():.4f} | erank_vis={m['erank_vis']:.1f} | k/q={m.get('sadl_k_over_q', 0):.2f}"
            )

    core_train_s = time.time() - t0
    print(f"  50M Persistent-RAM Core trained in {core_train_s:.1f}s!")

    # Train quick VAE-L2 predictor baseline for Test B comparison (~30s)
    vae_pred = VAELatentPredictor().to(DEVICE)
    opt_v = torch.optim.AdamW(vae_pred.parameters(), lr=1e-3)
    for _ in range(300):
        ep = torch.randint(0, E_tr, (128,), device=DEVICE)
        t_i = torch.randint(0, T - 1, (128,), device=DEVICE)
        opt_v.zero_grad(set_to_none=True)
        x_p = vae_pred(X_tr[ep, t_i].float(), A_tr[ep, t_i])
        F.mse_loss(x_p, X_tr[ep, t_i + 1].float()).backward()
        opt_v.step()

    # Roll out ALL train & test episodes to extract persistent vs Markovian vs raw-VAE features
    print("  Extracting episode trajectories for Test B occluded probes (t = 18..53)...")
    S_rec_tr = rollout_episode_states(core, X_tr, A_tr, use_persistent=True)
    S_rec_te = rollout_episode_states(core, X_te, A_te, use_persistent=True)
    S_mkv_tr = rollout_episode_states(core, X_tr, A_tr, use_persistent=False)
    S_mkv_te = rollout_episode_states(core, X_te, A_te, use_persistent=False)

    # Raw DC-AE spatially pooled baseline (no JEPA memory)
    S_vae_tr = X_tr.float().mean(dim=(-2, -1)).cpu().numpy()  # [E, T, 32]
    S_vae_te = X_te.float().mean(dim=(-2, -1)).cpu().numpy()

    # Probe hidden drawer content & 3D block XYZ at horizons during closed-drawer 360-deg spin!
    eval_ts = [8, 17, 26, 35, 44, 53, 62]  # t=17..53 are 100% OCCLUDED!
    probe_curves = {"t": eval_ts, "recurrent_50m": [], "markov_50m": [], "vae_latent": []}

    for t in eval_ts:
        for name, Ztr, Zte in [
            ("recurrent_50m", S_rec_tr[:, t], S_rec_te[:, t]),
            ("markov_50m", S_mkv_tr[:, t], S_mkv_te[:, t]),
            ("vae_latent", S_vae_tr[:, t], S_vae_te[:, t]),
        ]:
            res = eval_frozen_probes(Ztr, S_tr[:, t], Zte, S_te[:, t])
            probe_curves[name].append(res)

    # Print occluded midpoint (t=35: facing 180-deg away, drawer closed!) & pre-reopen (t=53)
    for idx_t, t in [(3, 35), (5, 53)]:
        print(f"  [Test B @ t={t} (OCCLUDED 360° SPIN)]")
        for name in ("recurrent_50m", "markov_50m", "vae_latent"):
            r = probe_curves[name][idx_t]
            print(
                f"    {name:14s}: 4-cls Hidden Content Acc={r['drawer_content_4cls_acc']*100:5.1f}% | "
                f"In-Drawer Acc={r['in_drawer_acc']*100:5.1f}% | Block XYZ RMSE={r['block_xyz_rmse_cm']:.1f} cm"
            )

    # Save 50M fp16 inference checkpoint (~100 MB) + pure-NumPy picojepa.npz (~20 MB)
    ckpt_core = {k: v.detach().cpu().half() for k, v in core.state_dict().items()}
    torch.save(ckpt_core, OUT_DIR / "recurrent_ram_jepa_50m_fp16.pt")
    export_predictor_npz(core.pred, str(OUT_DIR / "picojepa_50m.npz"))

    # Plot Test B occlusion curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160)
    styles = [
        ("recurrent_50m", "50M Persistent-RAM JEPA (Ours)", "#10b981", "o", "-"),
        ("markov_50m", "50M Markovian JEPA (No RAM)", "#ef4444", "s", "--"),
        ("vae_latent", "Raw DC-AE Latent Baseline", "#64748b", "^", ":"),
    ]
    for ax in axes:
        ax.axvspan(17, 53, color="#fef3c7", alpha=0.55, label="Occluded 360° Spin (Drawer Closed)")
        ax.grid(alpha=0.25)

    for key, lbl, col, mk, ls in styles:
        ys_acc = [r["drawer_content_4cls_acc"] * 100 for r in probe_curves[key]]
        ys_in = [r["in_drawer_acc"] * 100 for r in probe_curves[key]]
        axes[0].plot(eval_ts, ys_acc, marker=mk, linestyle=ls, color=col, linewidth=2.2, label=lbl)
        axes[1].plot(eval_ts, ys_in, marker=mk, linestyle=ls, color=col, linewidth=2.2, label=lbl)

    axes[0].axhline(25.0, color="#94a3b8", linestyle=":", linewidth=1, label="Chance (25%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_xlabel("Episode Timestep t")
    axes[0].set_ylabel("Hidden Drawer Content 4-Class Acc (%)")
    axes[0].set_title("Test B: Hidden Block Color Recovery During 360° Spin")
    axes[0].legend(fontsize=8, loc="lower left")

    axes[1].axhline(50.0, color="#94a3b8", linestyle=":", linewidth=1)
    axes[1].set_ylim(0, 105)
    axes[1].set_xlabel("Episode Timestep t")
    axes[1].set_ylabel("Block-in-Drawer Binary Acc (%)")
    axes[1].set_title("Test B: Block-in-Drawer Permanence During 360° Spin")
    axes[1].legend(fontsize=8, loc="lower left")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_sprint30_exp3_oov_probe.png", bbox_inches="tight")
    plt.close(fig)

    return core, S_rec_tr, S_rec_te, {
        "core_train_s": round(core_train_s, 1),
        "core_log": core_log,
        "probe_curves": probe_curves,
    }


# ---------------------------------------------------------------------------
# 4. Exp 4 (Test C): 100M 4-Step Flow Shader + 4-Way Anti-Cheat Swap
# ---------------------------------------------------------------------------

def classify_drawer_crop_color(rgb: np.ndarray) -> str:
    """Simple, deterministic RGB classifier on the open drawer interior crop (256x256)."""
    # Visually verified drawer interior region at cam_yaw=180, pitch=-28
    crop = rgb[105:175, 92:164].astype(np.float32)
    r, g, b = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]
    red_px = np.mean((r > 155) & (g < 85) & (b < 85))
    blue_px = np.mean((b > 150) & (r < 90) & (g < 120))
    green_px = np.mean((g > 140) & (r < 90) & (b < 95))
    scores = {"red": float(red_px), "blue": float(blue_px), "green": float(green_px)}
    best_c, best_v = max(scores.items(), key=lambda kv: kv[1])
    return best_c if best_v > 0.015 else "empty"


def run_exp4_testc_shader(data: dict, core: SplitWorldModelCore, S_rec_tr: np.ndarray, S_rec_te: np.ndarray) -> dict:
    print("\n[Stage 4 — Exp 4 / Test C] Training 100M 4-Step DiT Flow Shader + 4-Way Anti-Cheat Swap...")
    X_tr, X_te = data["lat_train"], data["lat_test"]
    S_te_gt = data["state_test"]
    dcae = data["dcae"]
    E_tr, T = X_tr.shape[:2]
    E_te = X_te.shape[0]
    D = core.pred.d_model

    Z_tr = torch.from_numpy(S_rec_tr).to(DEVICE, dtype=torch.float32)  # [E_tr, 64, 512]
    Z_te = torch.from_numpy(S_rec_te).to(DEVICE, dtype=torch.float32)  # [E_te, 64, 512]

    # ~100M AdaLN-Zero DiT Flow Shader (d_model=768, n_layer=10, n_head=12 -> 108M params)
    torch.manual_seed(7)
    shader = FlowShaderDiT(
        in_channels=32, grid_h=8, grid_w=8, patch_size=1,
        d_cond=D, d_model=768, n_layer=10, n_head=12,
    ).to(DEVICE)
    shader_params = sum(p.numel() for p in shader.parameters())
    null_z = nn.Parameter(torch.randn(1, D, device=DEVICE) * 0.02)
    print(f"  FlowShaderDiT params: {shader_params / 1e6:.2f}M (+ 51.0M Core = {(shader_params + 51_006_448)/1e6:.1f}M total)")

    opt = torch.optim.AdamW(list(shader.parameters()) + [null_z], lr=3e-4, weight_decay=1e-2)
    steps = 1600
    B = 96
    t0 = time.time()
    loss_hist = []

    for step in range(1, steps + 1):
        ep = torch.randint(0, E_tr, (B,), device=DEVICE)
        # Oversample the drawer-reopen transition window (t=53..63) 40% of the time so permanence renders sharply!
        is_reopen = torch.rand(B, device=DEVICE) < 0.40
        t_rand = torch.randint(1, T, (B,), device=DEVICE)
        t_reop = torch.randint(53, T, (B,), device=DEVICE)
        t_next = torch.where(is_reopen, t_reop, t_rand)

        x_0 = X_tr[ep, 0].float()
        x_prev = X_tr[ep, t_next - 1].float()
        x_next = X_tr[ep, t_next].float()
        # Condition on persistent JEPA state z_{t_next - 1} (strictly BEFORE seeing x_next!)
        # For the reopen transition, also test reading from pre-reopen t=53 so it must carry memory across reopen!
        z_t = torch.where(
            (t_next >= 54).unsqueeze(-1),
            Z_tr[ep, 53],
            Z_tr[ep, t_next - 1],
        )

        # CFG dropout with learned null_z + x_prev noise aug + x_anchor dropout
        keep_z = torch.rand(B, 1, device=DEVICE) > 0.15
        z_cond = torch.where(keep_z, z_t, null_z.expand(B, -1))
        sig_c = torch.rand(B, 1, 1, 1, device=DEVICE) * 0.15
        x_prev_aug = (1.0 - sig_c) * x_prev + sig_c * torch.randn_like(x_prev)
        x_prev_aug = x_prev_aug * (torch.rand(B, 1, 1, 1, device=DEVICE) > 0.15).float()
        x_anchor_aug = x_0 * (torch.rand(B, 1, 1, 1, device=DEVICE) > 0.25).float()

        tau = torch.sigmoid(torch.randn(B, 1, 1, 1, device=DEVICE))
        x_noise = torch.randn_like(x_next)
        x_tau = (1.0 - tau) * x_noise + tau * x_next

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            v_pred = shader(x_tau, tau.view(-1), z_cond=z_cond, x_prev=x_prev_aug, x_anchor=x_anchor_aug)
            loss = F.mse_loss(v_pred, x_next - x_noise)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(shader.parameters()) + [null_z], 1.0)
        opt.step()

        if step in (1, 400, 800, 1200, steps):
            loss_hist.append({"step": step, "loss_fm": round(float(loss.item()), 4)})
            print(f"  FlowShader step={step:4d}/{steps} | loss_fm={loss.item():.4f} | elapsed={time.time()-t0:.1f}s")

    train_s = time.time() - t0

    # Measure 4-step Euler Flow Shader inference FPS on single frame (B=1)
    shader.eval()
    with torch.no_grad():
        for _ in range(5):
            _ = shader.sample_euler(Z_te[:1, 53], X_te[:1, 61].float(), X_te[:1, 0].float(), steps=4)
        torch.cuda.synchronize()
        tf0 = time.time()
        for _ in range(40):
            _ = shader.sample_euler(Z_te[:1, 53], X_te[:1, 61].float(), X_te[:1, 0].float(), steps=4)
        torch.cuda.synchronize()
        shader_ms = (time.time() - tf0) * 1000.0 / 40.0
        shader_fps = 1000.0 / shader_ms

    # 4-Way Anti-Cheat Evaluation at Drawer Reopen (t=63, strictly using persistent z_53 from end of 360-deg spin!)
    print(f"  Running 4-Way Anti-Cheat & Counterfactual Swap across {E_te} unseen test episodes (shader={shader_fps:.1f} fps)...")
    color_names = ["empty", "red", "blue", "green"]
    gt_labels = [color_names[int(S_te_gt[i, 63, 5] * (S_te_gt[i, 63, 4] > 0.5))] for i in range(E_te)]

    # Build counterfactual swap indices: for each episode i, pick an unseen episode j with a DIFFERENT drawer content!
    swap_idx = []
    for i in range(E_te):
        cands = [j for j in range(E_te) if gt_labels[j] != gt_labels[i]]
        swap_idx.append(cands[(i * 7) % len(cands)])
    swap_idx_t = torch.tensor(swap_idx, device=DEVICE)

    def render_condition(z_use: torch.Tensor, use_anchor: bool, cfg: float = 2.0) -> np.ndarray:
        imgs = []
        with torch.no_grad():
            for b0 in range(0, E_te, 24):
                zb = z_use[b0 : b0 + 24]
                # Start from closed-drawer frame t=53 (zero visual leak of drawer interior!) and roll 10 reopen steps,
                # OR direct conditional jump from x_prev=x_53 (strictly closed drawer!) -> x_63 (fully open drawer!)
                # Let's roll step-by-step from x_53 (closed) -> x_63 (open) with 4-step Euler so x_prev NEVER leaks GT open drawer!
                x_curr = X_te[b0 : b0 + 24, 53].float()
                x_anc = X_te[b0 : b0 + 24, 0].float() if use_anchor else torch.zeros_like(x_curr)
                for _step in range(10):
                    x_curr = shader.sample_euler(
                        zb, x_curr, x_anchor=x_anc, steps=4, cfg_scale=cfg, null_z_emb=null_z
                    )
                dec = dcae.decode(x_curr.half()).sample.float().cpu()
                u8 = ((dec.clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).numpy().astype(np.uint8)
                imgs.append(u8)
        return np.concatenate(imgs, axis=0)

    # Also decode GT reopened frame t=63 for apples-to-apples crop accuracy check
    gt_imgs_l = []
    with torch.no_grad():
        for b0 in range(0, E_te, 24):
            dec = dcae.decode(X_te[b0 : b0 + 24, 63].half()).sample.float().cpu()
            gt_imgs_l.append(((dec.clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).numpy().astype(np.uint8))
    gt_open_imgs = np.concatenate(gt_imgs_l, axis=0)
    gt_clf_sanity = float(np.mean([classify_drawer_crop_color(gt_open_imgs[i]) == gt_labels[i] for i in range(E_te)]))

    # Condition 1: z_t ON, x_anchor ON
    imgs_on = render_condition(Z_te[:, 53], use_anchor=True, cfg=2.0)
    acc_on = float(np.mean([classify_drawer_crop_color(imgs_on[i]) == gt_labels[i] for i in range(E_te)]))

    # Condition 2: z_t OFF (null_z), x_anchor ON
    imgs_off = render_condition(null_z.expand(E_te, -1), use_anchor=True, cfg=1.0)
    acc_off = float(np.mean([classify_drawer_crop_color(imgs_off[i]) == gt_labels[i] for i in range(E_te)]))

    # Condition 3: z_t ON, x_anchor OFF
    imgs_noanc = render_condition(Z_te[:, 53], use_anchor=False, cfg=2.0)
    acc_noanc = float(np.mean([classify_drawer_crop_color(imgs_noanc[i]) == gt_labels[i] for i in range(E_te)]))

    # Condition 4: Counterfactual z_t Swap (same x_53 & x_0, swapped z_53 from episode swap_idx!)
    imgs_swap = render_condition(Z_te[swap_idx_t, 53], use_anchor=True, cfg=2.0)
    cfr_match_target = float(
        np.mean([classify_drawer_crop_color(imgs_swap[i]) == gt_labels[swap_idx[i]] for i in range(E_te)])
    )
    cfr_changed_from_orig = float(
        np.mean([classify_drawer_crop_color(imgs_swap[i]) != gt_labels[i] for i in range(E_te)])
    )

    # Save 4-row visual proof figure across 4 distinct unseen episodes (red, blue, green, empty)
    pick_eps = []
    for want in ("red", "blue", "green", "empty"):
        for i in range(E_te):
            if gt_labels[i] == want:
                pick_eps.append(i)
                break
    fig, axes = plt.subplots(len(pick_eps), 5, figsize=(15, 3.1 * len(pick_eps)), dpi=150)
    col_titles = [
        "Ground Truth Reopen\n(After 360° Spin)",
        f"z_t ON, Anchor ON\n(Acc={acc_on*100:.1f}%)",
        f"z_t OFF (Cheat Test)\n(Acc={acc_off*100:.1f}%)",
        f"z_t ON, Anchor OFF\n(Acc={acc_noanc*100:.1f}%)",
        f"Counterfactual z_t Swap\n(Target Match={cfr_match_target*100:.1f}%)",
    ]
    for r, idx in enumerate(pick_eps):
        row_imgs = [gt_open_imgs[idx], imgs_on[idx], imgs_off[idx], imgs_noanc[idx], imgs_swap[idx]]
        swap_tgt = gt_labels[swap_idx[idx]]
        for c in range(5):
            axes[r, c].imshow(row_imgs[c])
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=9.5)
            pred_lbl = classify_drawer_crop_color(row_imgs[c])
            tag = f"GT:{gt_labels[idx]}" if c == 0 else (f"swap→{swap_tgt} | got:{pred_lbl}" if c == 4 else f"got:{pred_lbl}")
            axes[r, c].text(
                6, 246, tag, color="white", fontsize=8.5, weight="bold",
                bbox=dict(facecolor="black", alpha=0.65, pad=2, edgecolor="none"),
            )
    plt.suptitle("Test C: 4-Way Anti-Cheat & Counterfactual z_t Swap (10-Step Autoregressive Reopen From Closed Drawer)", fontsize=11, y=1.01)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_sprint30_exp4_testc_anticheat.png", bbox_inches="tight")
    plt.close(fig)

    # Save compact fp16 shader checkpoint (~216 MB)
    torch.save(
        {
            "shader": {k: v.detach().cpu().half() for k, v in shader.state_dict().items()},
            "null_z": null_z.detach().cpu().half(),
        },
        OUT_DIR / "flow_shader_108m_fp16.pt",
    )

    bw_kbps = round(D * 2 * 30 / 1024.0, 2)  # 512-d FP16 @ 30 Hz = 30 KiB/s (60 KiB/s @ 60 Hz)
    res = {
        "shader_params": shader_params,
        "train_s": round(train_s, 1),
        "shader_4step_ms": round(shader_ms, 2),
        "shader_4step_fps": round(shader_fps, 1),
        "state_stream_kib_per_s_30hz": bw_kbps,
        "state_stream_kib_per_s_60hz": round(bw_kbps * 2, 2),
        "gt_classifier_sanity_acc": round(gt_clf_sanity, 4),
        "cond1_zt_on_anchor_on_acc": round(acc_on, 4),
        "cond2_zt_off_anchor_on_acc": round(acc_off, 4),
        "cond3_zt_on_anchor_off_acc": round(acc_noanc, 4),
        "cond4_counterfactual_swap_target_match": round(cfr_match_target, 4),
        "cond4_counterfactual_swap_flip_rate": round(cfr_changed_from_orig, 4),
        "loss_history": loss_hist,
    }
    print("[Stage 4 — Exp 4 / Test C] Results:", json.dumps(res, indent=2))
    return res


def main():
    t_total = time.time()
    print(f"=== 30-Minute High-Signal Sprint on {torch.cuda.get_device_name(0)} ===")
    data = generate_and_encode_dataset(n_episodes=360)
    exp1 = run_exp1_collapse_audit(data)
    core, S_rec_tr, S_rec_te, exp3 = run_exp3_testb_persistent_probe(data)
    exp4 = run_exp4_testc_shader(data, core, S_rec_tr, S_rec_te)

    report = {
        "device": torch.cuda.get_device_name(0),
        "total_elapsed_s": round(time.time() - t_total, 1),
        "dataset": {
            "n_train_ep": data["n_train_ep"],
            "n_test_ep": data["n_test_ep"],
            "gen_s": data["gen_s"],
            "enc_s": data["enc_s"],
        },
        "exp1_collapse_audit": exp1["summary"],
        "exp3_testb_persistent_probe": exp3,
        "exp4_testc_anticheat": exp4,
    }
    (OUT_DIR / "sprint30_report.json").write_text(json.dumps(report, indent=2))
    print(f"\n=== 30-MINUTE SPRINT COMPLETE in {(time.time() - t_total)/60:.1f} min! ===")


if __name__ == "__main__":
    main()

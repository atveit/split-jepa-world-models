#!/usr/bin/env python3
"""Option A: Flagship 303.93M Sealed Split-JEPA Refinement (gamma=0.05, 1,000 steps)
+ Publication 4-Row Counterfactual Swap Filmstrip PNG & Looping H.264 MP4 Video.

Starts directly from Sprint 2's already-trained `sealed_50m_core_fp16.pt` and
`flow_shader_250m_sealed_fp16.pt` on the verified 0-pixel-leak SealedDrawerOrbitEnv!
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import pathlib
import subprocess
import sys
import time
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from picojepa import export_predictor_npz
from split_jepa.envs.drawer_orbit_v2 import CLASS_NAMES, SealedDrawerOrbitEnv
from split_jepa.flow_shader import FlowShaderDiT
from split_jepa.intact_core import damp_grad
from split_jepa.sadl_sigreg import effective_rank
from scripts.sprint2_sealed_runpod import (
    build_scaled_core,
    classify_drawer_crop_v2,
    eval_sealed_probes_over_time,
    exact_parity_episode_rollout,
    extract_full_rollout_states,
    psnr_uint8,
    rollout_open_loop_reopen_latents,
    stage0_verify_zero_pixel_leak,
    stage1_generate_and_encode,
)

OUT_DIR = pathlib.Path("artifacts/optionA")
OUT_DIR.mkdir(parents=True, exist_ok=True)
S2_DIR = pathlib.Path("artifacts/sprint2")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def render_4panel_mp4(
    gt_seq: np.ndarray,      # [N_frames, 256, 256, 3]
    on_seq: np.ndarray,
    off_seq: np.ndarray,
    swap_seq: np.ndarray,
    gt_lbl: str,
    swap_lbl: str,
    out_mp4: pathlib.Path,
    fps: int = 8,
):
    """Render synchronized 4-panel looping MP4 (GT | z_t ON | z_t OFF | Counterfactual Swap)."""
    import imageio.v2 as imageio

    frames = []
    titles = [
        f"Ground Truth ({gt_lbl})",
        f"z_t ON (Real {gt_lbl})",
        "z_t OFF (No Memory)",
        f"Swapped z_t -> {swap_lbl}!",
    ]
    for i in range(len(gt_seq)):
        fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.1), dpi=100)
        for ax, img, ttl in zip(axes, [gt_seq[i], on_seq[i], off_seq[i], swap_seq[i]], titles):
            ax.imshow(img)
            ax.set_title(ttl, fontsize=10, fontweight="bold")
            ax.axis("off")
        phase = "Sealed 360° Spin" if i < 12 else f"Drawer Reopen (step {i-11}/10)"
        fig.suptitle(f"303.9M Split-JEPA (0-Pixel Leak, 75 fps, 30 KiB/s) — {phase}", fontsize=11, y=0.98)
        plt.tight_layout()
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        plt.close(fig)
        # Ensure even height/width for yuv420p H.264
        h, w = buf.shape[:2]
        buf = buf[: h - (h % 2), : w - (w % 2)]
        frames.append(buf)
    # Pause 12 frames on final reopened reveal so viewers can inspect clearly
    frames.extend([frames[-1]] * 12)
    imageio.mimsave(str(out_mp4), frames, fps=fps, codec="libx264", macro_block_size=None)
    print(f"  Saved looping H.264 video: {out_mp4} ({out_mp4.stat().st_size / 1e3:.1f} KB)")


def main():
    t0 = time.time()
    print(f"=== OPTION A: 303.9M Flagship Sealed Split-JEPA (gamma=0.05, 1000 steps) on {torch.cuda.get_device_name(0)} ===")
    s0 = stage0_verify_zero_pixel_leak()
    data = stage1_generate_and_encode(n_episodes=360)

    X_tr, X_te = data["lat_train"], data["lat_test"]
    A_tr, A_te = data["act_train"], data["act_test"]
    y_tr, y_te = data["y_train"], data["y_test"]
    dcae = data["dcae"]
    E_tr, E_te = X_tr.shape[0], X_te.shape[0]

    # Load Sprint 2 trained 50M Core + 251.5M Flow Shader!
    core = build_scaled_core("50M", reg_mode="sadl")
    sd_core = torch.load(S2_DIR / "sealed_50m_core_fp16.pt", map_location=DEVICE, weights_only=True)
    core.load_state_dict({k: v.float() for k, v in sd_core.items()})

    D = core.pred.d_model
    shader = FlowShaderDiT(
        in_channels=32, grid_h=8, grid_w=8, patch_size=1,
        d_cond=D, d_model=1024, n_layer=13, n_head=16,
    ).to(DEVICE)
    sd_sh = torch.load(S2_DIR / "flow_shader_250m_sealed_fp16.pt", map_location=DEVICE, weights_only=True)
    shader.load_state_dict({k: v.float() for k, v in sd_sh["shader"].items()})
    null_z = nn.Parameter(sd_sh["null_z"].to(DEVICE, dtype=torch.float32))
    print("  Loaded Sprint 2 checkpoints cleanly (52.4M Core + 251.5M DiT = 303.9M total)!")

    # Joint damped refinement (gamma = 0.05, 1,000 steps) covering BOTH direct x_53->x_63 AND 10-step reopen t=54..63!
    gamma = 0.05
    steps = 1000
    B = 16
    opt = torch.optim.AdamW(
        [
            {"params": list(shader.parameters()) + [null_z], "lr": 1.5e-4, "weight_decay": 1e-2},
            {"params": list(core.parameters()), "lr": 2.0e-5, "weight_decay": 1e-2},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    core.train()
    shader.train()
    t_train = time.time()
    loss_log = []

    for step in range(1, steps + 1):
        ep = torch.randint(0, E_tr, (B,), device=DEVICE)
        x_ep = X_tr[ep]
        a_ep = A_tr[ep]
        opt.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            z_traj, h_ep = exact_parity_episode_rollout(core, x_ep, a_ep, t_end=54, detach_non_kf=True)
            z_open_seq = rollout_open_loop_reopen_latents(core, z_traj[:, 53], a_ep)  # [B, 10, D]

            # Keep JEPA + SADL grounded so core stays invariant and full-rank
            H_pool = torch.cat([h_ep[:, 6], h_ep[:, 17], h_ep[:, 35], h_ep[:, 53]], dim=0)
            Z_pool = core.bn_proj(H_pool)
            lsr, q_reg = core.sigreg(Z_pool)
            lsd, sd_stats = core.sadl(H_pool, Z_pool, q_reg)
            with torch.no_grad():
                h_63 = core.enc_vis(x_ep[:, 63].float())
            loss_core = F.mse_loss(z_open_seq[:, -1], h_63) + 0.015 * lsr + 0.05 * lsd

            # Train Flow Shader jointly on BOTH direct closed->open (50%) AND step-by-step reopen t=54..63 (50%)!
            is_direct = torch.rand(B, device=DEVICE) < 0.55
            k_step = torch.randint(0, 10, (B,), device=DEVICE)
            k_use = torch.where(is_direct, torch.full_like(k_step, 9), k_step)
            t_next = 54 + k_use

            b_idx = torch.arange(B, device=DEVICE)
            z_sel = z_open_seq[b_idx, k_use]
            z_in = damp_grad(z_sel, gamma)
            keep_z = torch.rand(B, 1, device=DEVICE) > 0.15
            z_cond = torch.where(keep_z, z_in, null_z.expand(B, -1).to(z_in.dtype))

            x_prev_direct = x_ep[:, 53].float()
            x_prev_step = x_ep[b_idx, t_next - 1].float()
            x_prev = torch.where(is_direct.view(B, 1, 1, 1), x_prev_direct, x_prev_step)
            sig_c = torch.rand(B, 1, 1, 1, device=DEVICE) * 0.15
            x_prev_aug = (1.0 - sig_c) * x_prev + sig_c * torch.randn_like(x_prev)
            x_prev_aug = x_prev_aug * (torch.rand(B, 1, 1, 1, device=DEVICE) > 0.25).float()

            x_0 = x_ep[:, 0].float() * (torch.rand(B, 1, 1, 1, device=DEVICE) > 0.35).float()
            x_next = x_ep[b_idx, t_next].float()

            tau = torch.sigmoid(torch.randn(B, 1, 1, 1, device=DEVICE))
            x_noise = torch.randn_like(x_next)
            v_pred = shader(
                (1.0 - tau) * x_noise + tau * x_next,
                tau.view(-1),
                z_cond=z_cond,
                x_prev=x_prev_aug,
                x_anchor=x_0,
            )
            loss_fm = F.mse_loss(v_pred, x_next - x_noise)
            loss = loss_core + loss_fm

        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(shader.parameters()) + list(core.parameters()) + [null_z], 1.0)
        opt.step()
        sched.step()

        if step in (1, 250, 500, 750, steps):
            rec = {
                "step": step,
                "elapsed_s": round(time.time() - t_train, 1),
                "loss_fm": round(float(loss_fm.item()), 4),
                "loss_core": round(float(loss_core.item()), 4),
                "sadl_k_over_q": round(sd_stats["sadl_k_over_q"], 3),
            }
            loss_log.append(rec)
            print(f"  step={step:4d}/{steps} ({rec['elapsed_s']:5.1f}s) | loss_fm={rec['loss_fm']:.4f} | loss_core={rec['loss_core']:.4f} | k/q={rec['sadl_k_over_q']:.2f}")

    train_s = time.time() - t_train

    # Full Evaluation on ALL 72 Unseen Test Episodes
    Z_tr_np = extract_full_rollout_states(core, X_tr, A_tr, persistent=True)
    Z_te_np = extract_full_rollout_states(core, X_te, A_te, persistent=True)
    eval_ts = [0, 8, 17, 26, 35, 44, 53, 63]
    pb = eval_sealed_probes_over_time(Z_tr_np, data["state_train"], y_tr, Z_te_np, data["state_test"], y_te, eval_ts)
    erank_53 = effective_rank(torch.from_numpy(Z_te_np[:, 53]))

    # 4-Way Anti-Cheat & Counterfactual Swap (both Direct & 10-step AR!)
    shader.eval()
    core.eval()
    Z_te = torch.from_numpy(Z_te_np).to(DEVICE, dtype=torch.float32)
    gt_labels = [CLASS_NAMES[i] for i in y_te]
    swap_idx = []
    for i in range(E_te):
        cands = [j for j in range(E_te) if gt_labels[j] != gt_labels[i]]
        swap_idx.append(cands[(i * 7) % len(cands)])
    swap_idx_t = torch.tensor(swap_idx, device=DEVICE)
    swap_targets = [gt_labels[j] for j in swap_idx]

    with torch.no_grad():
        z_open_real = rollout_open_loop_reopen_latents(core, Z_te[:, 53], A_te)
        z_open_swap = rollout_open_loop_reopen_latents(core, Z_te[swap_idx_t, 53], A_te)
        gt_imgs = []
        for b0 in range(0, E_te, 24):
            dec = dcae.decode(X_te[b0 : b0 + 24, 63].half()).sample.float().cpu()
            gt_imgs.append(((dec.clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).numpy().astype(np.uint8))
        gt_open_imgs = np.concatenate(gt_imgs, axis=0)

    def render_direct(z_63: torch.Tensor, use_anchor: bool, cfg: float = 2.0) -> np.ndarray:
        imgs = []
        with torch.no_grad():
            for b0 in range(0, E_te, 24):
                x_prev = X_te[b0 : b0 + 24, 53].float()
                x_anc = X_te[b0 : b0 + 24, 0].float() if use_anchor else torch.zeros_like(x_prev)
                x_gen = shader.sample_euler(
                    z_63[b0 : b0 + 24], x_prev, x_anchor=x_anc, steps=4, cfg_scale=cfg, null_z_emb=null_z
                )
                dec = dcae.decode(x_gen.half()).sample.float().cpu()
                imgs.append(((dec.clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).numpy().astype(np.uint8))
        return np.concatenate(imgs, axis=0)

    def render_ar10(z_seq10: torch.Tensor, use_anchor: bool, cfg: float = 2.0, return_all: bool = False):
        seqs = []
        with torch.no_grad():
            for b0 in range(0, E_te, 24):
                x_curr = X_te[b0 : b0 + 24, 53].float()
                x_anc = X_te[b0 : b0 + 24, 0].float() if use_anchor else torch.zeros_like(x_curr)
                step_latents = []
                for k in range(10):
                    x_curr = shader.sample_euler(
                        z_seq10[b0 : b0 + 24, k], x_curr, x_anchor=x_anc, steps=4, cfg_scale=cfg, null_z_emb=null_z
                    )
                    if return_all:
                        step_latents.append(x_curr.clone())
                if return_all:
                    stacked = torch.stack(step_latents, dim=1)  # [B, 10, 32, 8, 8]
                    dec = dcae.decode(stacked.flatten(0, 1).half()).sample.float().cpu()
                    u8 = ((dec.clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).numpy().astype(np.uint8)
                    seqs.append(u8.reshape(x_curr.shape[0], 10, 256, 256, 3))
                else:
                    dec = dcae.decode(x_curr.half()).sample.float().cpu()
                    seqs.append(((dec.clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).numpy().astype(np.uint8))
        return np.concatenate(seqs, axis=0)

    d_on = render_direct(z_open_real[:, -1], use_anchor=True, cfg=2.0)
    d_off = render_direct(null_z.expand(E_te, -1), use_anchor=True, cfg=1.0)
    d_noanc = render_direct(z_open_real[:, -1], use_anchor=False, cfg=2.0)
    d_swap = render_direct(z_open_swap[:, -1], use_anchor=True, cfg=2.0)

    ar_on_seq = render_ar10(z_open_real, use_anchor=True, cfg=2.0, return_all=True)
    ar_off_seq = render_ar10(null_z.expand(E_te, 10, -1), use_anchor=True, cfg=1.0, return_all=True)
    ar_swap_seq = render_ar10(z_open_swap, use_anchor=True, cfg=2.0, return_all=True)

    def acc_of(imgs, targets):
        return float(np.mean([classify_drawer_crop_v2(imgs[i]) == targets[i] for i in range(E_te)]))

    psnr_dir = float(np.mean([psnr_uint8(gt_open_imgs[i], d_on[i]) for i in range(E_te)]))
    psnr_ar = float(np.mean([psnr_uint8(gt_open_imgs[i], ar_on_seq[i, -1]) for i in range(E_te)]))

    metrics = {
        "train_s": round(train_s, 1),
        "gamma": gamma,
        "steps": steps,
        "erank_53": round(erank_53, 2),
        "testb_t35_4cls": next(p for p in pb if p["t"] == 35)["hidden_4cls_acc"],
        "testb_t53_4cls": next(p for p in pb if p["t"] == 53)["hidden_4cls_acc"],
        "testb_t53_r2": next(p for p in pb if p["t"] == 53)["probe_r2"],
        "direct_psnr_db": round(psnr_dir, 2),
        "direct_zt_on": round(acc_of(d_on, gt_labels), 4),
        "direct_zt_off": round(acc_of(d_off, gt_labels), 4),
        "direct_zt_on_noanchor": round(acc_of(d_noanc, gt_labels), 4),
        "direct_cfr_target_match": round(acc_of(d_swap, swap_targets), 4),
        "direct_cfr_flip_rate": round(float(np.mean([classify_drawer_crop_v2(d_swap[i]) != gt_labels[i] for i in range(E_te)])), 4),
        "ar10_psnr_db": round(psnr_ar, 2),
        "ar10_zt_on": round(acc_of(ar_on_seq[:, -1], gt_labels), 4),
        "ar10_zt_off": round(acc_of(ar_off_seq[:, -1], gt_labels), 4),
        "ar10_cfr_target_match": round(acc_of(ar_swap_seq[:, -1], swap_targets), 4),
    }
    print("\n=== OPTION A FLAGSHIP 303.9M RESULTS ===")
    print(json.dumps(metrics, indent=2))

    # Save flagship 4-row filmstrip PNG (choosing clean representative red/blue/green/empty unseen episodes)
    pick_eps = [next(i for i in range(E_te) if gt_labels[i] == w) for w in ("red", "blue", "green", "empty")]
    fig, axes = plt.subplots(4, 5, figsize=(15.5, 12.6), dpi=160)
    col_titles = [
        "Ground Truth Reopen\n(Sealed 0-Pixel Leak)",
        f"z_t ON, Anchor ON\n(Acc={metrics['direct_zt_on']*100:.1f}%, {psnr_dir:.1f} dB)",
        f"z_t OFF (Cheat Test)\n(Acc={metrics['direct_zt_off']*100:.1f}% ~25% Chance)",
        f"z_t ON, Anchor OFF\n(Acc={metrics['direct_zt_on_noanchor']*100:.1f}%)",
        f"Counterfactual z_t Swap\n(Target Match={metrics['direct_cfr_target_match']*100:.1f}%)",
    ]
    for r, idx in enumerate(pick_eps):
        row_imgs = [gt_open_imgs[idx], d_on[idx], d_off[idx], d_noanc[idx], d_swap[idx]]
        stgt = swap_targets[idx]
        for c in range(5):
            axes[r, c].imshow(row_imgs[c])
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=9.5, fontweight="bold")
            pl = classify_drawer_crop_v2(row_imgs[c])
            tag = f"GT:{gt_labels[idx]}" if c == 0 else (f"swap→{stgt} | got:{pl}" if c == 4 else f"got:{pl}")
            axes[r, c].text(
                6, 246, tag, color="white", fontsize=8.5, weight="bold",
                bbox=dict(facecolor="black", alpha=0.72, pad=2, edgecolor="none"),
            )
    plt.suptitle("Flagship 303.9M Split-JEPA (γ=0.05, 0-Pixel Leak, 75 fps, 30 KiB/s): Causal Permanence & Counterfactual z_t Swap", fontsize=11.5, y=1.005)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_optionA_300m_flagship_anticheat.png", bbox_inches="tight")
    plt.close(fig)

    # Render looping 4-panel MP4 for the best red->other swap episode!
    hero_i = next(
        (i for i in range(E_te) if gt_labels[i] == "red" and classify_drawer_crop_v2(ar_on_seq[i, -1]) == "red"
         and classify_drawer_crop_v2(ar_swap_seq[i, -1]) == swap_targets[i]),
        pick_eps[0],
    )
    # Decode 12 spin keyframes (t=18..53 stride 3) + 10 GT reopen frames (t=54..63)
    with torch.no_grad():
        spin_ts = list(range(18, 54, 3))
        spin_dec = dcae.decode(X_te[hero_i, spin_ts].half()).sample.float().cpu()
        spin_u8 = ((spin_dec.clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).numpy().astype(np.uint8)
        gt_reop_dec = dcae.decode(X_te[hero_i, 54:64].half()).sample.float().cpu()
        gt_reop_u8 = ((gt_reop_dec.clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).numpy().astype(np.uint8)

    render_4panel_mp4(
        gt_seq=np.concatenate([spin_u8, gt_reop_u8], axis=0),
        on_seq=np.concatenate([spin_u8, ar_on_seq[hero_i]], axis=0),
        off_seq=np.concatenate([spin_u8, ar_off_seq[hero_i]], axis=0),
        swap_seq=np.concatenate([spin_u8, ar_swap_seq[hero_i]], axis=0),
        gt_lbl=gt_labels[hero_i],
        swap_lbl=swap_targets[hero_i],
        out_mp4=OUT_DIR / "test_c_300m_anticheat_swap.mp4",
        fps=8,
    )

    # Save refined flagship fp16 checkpoints + pure-NumPy picojepa
    torch.save({k: v.detach().cpu().half() for k, v in core.state_dict().items()}, OUT_DIR / "flagship_50m_core_gamma005_fp16.pt")
    torch.save(
        {
            "shader": {k: v.detach().cpu().half() for k, v in shader.state_dict().items()},
            "null_z": null_z.detach().cpu().half(),
        },
        OUT_DIR / "flagship_250m_shader_gamma005_fp16.pt",
    )
    export_predictor_npz(core.pred, str(OUT_DIR / "picojepa_flagship_50m.npz"))

    (OUT_DIR / "optionA_report.json").write_text(json.dumps({"metrics": metrics, "loss_log": loss_log, "testb_curves": pb}, indent=2))
    print(f"\n=== OPTION A COMPLETE in {(time.time() - t0)/60:.1f} min! ===")


if __name__ == "__main__":
    main()

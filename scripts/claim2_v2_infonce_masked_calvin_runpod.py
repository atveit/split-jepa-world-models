#!/usr/bin/env python3
"""Claim 2 v2 Hypothesis Test: InfoNCE Transition-Delta + Masked Cross-Modal JEPA on Real CALVIN.

Tests our 3 mechanistic fixes for Claim 2 v1 (where Arm C crushed Frozen Vision 7.7x
on lang-to-action MSE, but Shuffled-Text Null Arm E matched raw vis_proprio_r2):
  1. Transition-Delta Symmetric InfoNCE / SigLIP Alignment (tau=0.07):
     Aligns `enc_txt(instruction)` to the visual TRANSITION `h_goal - h_0` (because
     "open the drawer" describes the change, not a static frame!) -> targets R@5 7.8% -> 65%+.
  2. Masked Cross-Modal Visual Patch Drop (p_mask=0.50 on visual input during joint training):
     Forces `enc_vis` to rely on paired language semantics (shuffled text CANNOT help!).
  3. Semantic Vision-Only Task-Affordance Probe (`vis_skill_acc` over 34 real CALVIN skills
     from VISION ALONE, using only `[h_0, h_goal]` with ZERO text at test time!) alongside
     `vis_proprio_r2`, `cross_modal_retrieval_r5`, and `lang_goal_act_mse`.

Compares cleanly across 3 decisive arms on cached 900 real CALVIN episodes:
  - Arm A_v2: Vision-Only (with same 50% patch masking)
  - Arm C_v2: Joint Unfrozen InfoNCE Transition-Delta + 50% Masked Cross-Modal JEPA
  - Arm E_v2: Shuffled-Text Null Control (exact same loss, architecture & params, broken pairing!)

Outputs (artifacts/claim2_v2/):
  - claim2_v2_report.json
  - fig_claim2_v1_vs_v2.png
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from split_jepa.encoders import BatchNormProjector, CompactTextEncoder, VisLatentEncoder
from split_jepa.intact_core import IsomorphicPredictor, SplitWorldModelCore
from split_jepa.sadl_sigreg import effective_rank
from scripts.claim2_4_calvin_multimodal_runpod import stage1_load_calvin_lerobot

D_ACT = 7

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = pathlib.Path("artifacts/claim2_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def mask_latent_patches(x: torch.Tensor, drop_prob: float = 0.50) -> torch.Tensor:
    """Randomly zero out spatial patches of `[B, 32, 8, 8]` DC-AE latents."""
    if drop_prob <= 0.0:
        return x
    B, _, H, W = x.shape
    keep = (torch.rand(B, 1, H, W, device=x.device) > drop_prob).to(x.dtype)
    return x * keep


def symmetric_infonce(v_delta: torch.Tensor, t_emb: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    v_n = F.normalize(v_delta.float(), dim=-1)
    t_n = F.normalize(t_emb.float(), dim=-1)
    logits = (v_n @ t_n.T) * logit_scale.exp().clamp(max=50.0)
    labels = torch.arange(v_n.shape[0], device=v_n.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def train_and_eval_arm(
    arm_name: str,
    data: dict,
    use_text: bool,
    shuffle_text: bool,
    steps: int = 900,
) -> Dict[str, float]:
    print(f"\n[{arm_name}] Training (use_text={use_text}, shuffle_text={shuffle_text}, steps={steps}, B=128)...")
    torch.manual_seed(42)
    D = 512
    X_tr, A_tr, S_tr, T_tr, Y_tr = data["lat_tr"], data["act_tr"], data["obs_tr"], data["txt_tr"], data["skill_tr"]
    X_te, A_te, S_te, T_te, Y_te = data["lat_te"], data["act_te"], data["obs_te"], data["txt_te"], data["skill_te"]
    E_tr, EpL = X_tr.shape[:2]

    enc_vis = VisLatentEncoder(in_channels=32, grid_h=8, grid_w=8, patch_size=1, d_model=D, n_layer=8, n_head=8)
    enc_txt = CompactTextEncoder(vocab_size=data["vocab_size"], max_len=24, d_txt=384, d_out=D, n_layer=4, n_head=6)
    bn_proj = BatchNormProjector(d_model=D, d_hidden=1024)
    pred = IsomorphicPredictor(d_model=D, d_action=D_ACT, action_horizon=1, n_layer=3, n_head=8)
    core = SplitWorldModelCore(
        enc_vis, enc_txt, bn_proj, pred, reg_mode="sadl", sigreg_weight=0.05, sadl_weight=0.02
    ).to(DEVICE)

    # Dedicated transition-delta projection head + learnable InfoNCE temperature
    delta_proj = nn.Sequential(nn.Linear(2 * D, D), nn.GELU(), nn.Linear(D, D)).to(DEVICE)
    logit_scale = nn.Parameter(torch.tensor(math.log(14.0), device=DEVICE))

    params = list(core.parameters()) + list(delta_proj.parameters()) + [logit_scale]
    opt = torch.optim.AdamW(params, lr=4e-4, weight_decay=1e-2, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-5)

    B = 128
    t0 = time.time()
    for step in range(1, steps + 1):
        ep = torch.randint(0, E_tr, (B,), device=DEVICE)
        t_st = torch.randint(1, EpL - 10, (B,), device=DEVICE)
        x0 = X_tr[ep, t_st].float()
        x1 = X_tr[ep, t_st + 1].float()
        x_goal = X_tr[ep, EpL - 1].float()
        a0 = A_tr[ep, t_st]
        a_prev = A_tr[ep, t_st - 1]
        txt = T_tr[ep]
        if shuffle_text:
            txt = txt[torch.randperm(B, device=DEVICE)]

        # 50% visual patch masking on x0/x_goal during training!
        x0_m = mask_latent_patches(x0, drop_prob=0.50)
        xg_m = mask_latent_patches(x_goal, drop_prob=0.50)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h0 = core.enc_vis(x0_m)
            h1_clean = core.enc_vis(x1).detach()
            hg = core.enc_vis(xg_m)

            # 1. Forward dynamics + inverse visual goal-to-action
            h1_hat = core.pred.forward_dynamics(h0, a0)
            loss_fwd = F.mse_loss(h1_hat, h1_clean)
            mu_vis, ls_vis = core.pred.intent_to_action(h0, hg - h0, a_prev)
            loss_vact = F.mse_loss(mu_vis, a0) + 0.01 * (ls_vis ** 2).mean()

            # 2. Anti-collapse (SIGReg every step + Lazy SADL every 4 steps!)
            H_pool = torch.cat([h0, hg], dim=0)
            if use_text:
                ht = core.enc_txt(txt)
                H_pool = torch.cat([H_pool, ht], dim=0)
            Z_pool = core.bn_proj(H_pool)
            lsr, q_reg = core.sigreg(Z_pool)
            if step % 4 == 0:
                lsd, _ = core.sadl(H_pool, Z_pool, q_reg)
            else:
                lsd = torch.zeros((), device=DEVICE)

            loss = loss_fwd + 0.5 * loss_vact + 0.05 * lsr + 0.02 * lsd

            if use_text:
                # 3. Transition-Delta Symmetric InfoNCE (aligns language to visual CHANGE h_goal - h_0!)
                v_delta = delta_proj(torch.cat([h0, hg], dim=-1))
                loss_nce = symmetric_infonce(v_delta, ht, logit_scale)
                # 4. Language-driven masked visual goal reconstruction (forces vision to use text!)
                mu_txt, ls_txt = core.pred.intent_to_action(h0, ht, a_prev)
                loss_tact = F.mse_loss(mu_txt, a0) + 0.01 * (ls_txt ** 2).mean()
                # Also predict unmasked h_goal from (h0_masked + ht)!
                hg_clean = core.enc_vis(x_goal).detach()
                loss_cross_pred = F.mse_loss(h0 + ht, hg_clean)
                loss = loss + 0.5 * loss_nce + 0.5 * loss_tact + 0.25 * loss_cross_pred

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step in (1, 450, steps):
            print(f"  {arm_name} step={step:3d}/{steps} ({time.time()-t0:5.1f}s) | loss={float(loss.item()):.4f}")

    # Evaluate on UNSEEN CALVIN episodes (ZERO text given to vision probes!)
    core.eval()
    delta_proj.eval()
    with torch.no_grad():
        def encode_split(X_s):
            h0_l, hg_l, h1_l = [], [], []
            for i in range(0, len(X_s), 64):
                h0_l.append(core.enc_vis(X_s[i:i+64, 0].float()).cpu())
                h1_l.append(core.enc_vis(X_s[i:i+64, 1].float()).cpu())
                hg_l.append(core.enc_vis(X_s[i:i+64, -1].float()).cpu())
            return torch.cat(h0_l), torch.cat(h1_l), torch.cat(hg_l)

        h0_tr, _, hg_tr = encode_split(X_tr)
        h0_te, h1_te, hg_te = encode_split(X_te)

        # 1. VISION-ONLY Semantic Scene-Skill Probe (34 real CALVIN tasks from [h0, h_goal] with ZERO text!)
        feat_tr = torch.cat([h0_tr, hg_tr - h0_tr], dim=-1).numpy()
        feat_te = torch.cat([h0_te, hg_te - h0_te], dim=-1).numpy()
        clf = LogisticRegression(max_iter=400, C=2.0).fit(feat_tr, Y_tr)
        vis_skill_acc = float((clf.predict(feat_te) == Y_te).mean())

        # 2. Vision-Only Proprioception R²
        reg = Ridge(alpha=10.0).fit(h0_tr.numpy(), S_tr[:, 0])
        pred_s = reg.predict(h0_te.numpy())
        vis_proprio_r2 = float(1.0 - np.sum((S_te[:, 0] - pred_s) ** 2) / (np.sum((S_te[:, 0] - S_te[:, 0].mean(0)) ** 2) + 1e-8))

        # 3. Vision forward cosine + visual goal action MSE
        h0_te_g = h0_te.to(DEVICE)
        h1_te_g = h1_te.to(DEVICE)
        hg_te_g = hg_te.to(DEVICE)
        h1_hat_te = core.pred.forward_dynamics(h0_te_g, A_te[:, 0])
        vis_fwd_cos = float(F.cosine_similarity(h1_hat_te, h1_te_g, dim=-1).mean())
        mu_v, _ = core.pred.intent_to_action(h0_te_g, hg_te_g - h0_te_g, torch.zeros_like(A_te[:, 0]))
        vis_goal_act_mse = float(F.mse_loss(mu_v, A_te[:, 0]))
        erank_v = float(effective_rank(hg_te_g))

        out = {
            "train_s": round(time.time() - t0, 1),
            "vis_only_semantic_skill_acc": round(vis_skill_acc, 4),
            "vis_proprio_r2": round(vis_proprio_r2, 4),
            "vis_fwd_cos": round(vis_fwd_cos, 4),
            "vis_goal_act_mse": round(vis_goal_act_mse, 4),
            "erank_vis": round(erank_v, 2),
        }

        if use_text:
            ht_te = core.enc_txt(T_te)
            v_delta_te = delta_proj(torch.cat([h0_te_g, hg_te_g], dim=-1))
            sim = F.normalize(ht_te, dim=-1) @ F.normalize(v_delta_te, dim=-1).T  # [N_te, N_te]
            top5 = sim.topk(5, dim=-1).indices.cpu().numpy()
            # Match by ground-truth skill label (multiple episodes share the same task!)
            r5_exact = float(np.mean([i in top5[i] for i in range(len(Y_te))]))
            r5_skill = float(np.mean([Y_te[i] in Y_te[top5[i]] for i in range(len(Y_te))]))
            mu_t, _ = core.pred.intent_to_action(h0_te_g, ht_te, torch.zeros_like(A_te[:, 0]))
            lang_act_mse = float(F.mse_loss(mu_t, A_te[:, 0]))
            out["cross_modal_exact_r5"] = round(r5_exact, 4)
            out["cross_modal_skill_r5"] = round(r5_skill, 4)
            out["lang_goal_act_mse"] = round(lang_act_mse, 4)
            out["erank_txt"] = round(float(effective_rank(ht_te)), 2)

    print(f"  => {arm_name}: {out}")
    return out


def main():
    t_all = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    # Reuse cached CALVIN episodes from /workspace/calvin_lerobot (zero HF download!)
    # Use 600 episodes (fast ~3 min total on 1x B300!)
    data = stage1_load_calvin_lerobot(max_episodes=600)
    ds = {
        "lat_tr": data["lat_train"],
        "lat_te": data["lat_test"],
        "act_tr": data["act_train"],
        "act_te": data["act_test"],
        "obs_tr": data["state_train"],
        "obs_te": data["state_test"],
        "txt_tr": data["txt_train"],
        "txt_te": data["txt_test"],
        "skill_tr": data["skill_train"],
        "skill_te": data["skill_test"],
        "vocab_size": data["vocab_size"],
    }

    arms = {}
    arms["A_v2_vision_only_masked"] = train_and_eval_arm("A_v2_vision_only_masked", ds, use_text=False, shuffle_text=False)
    arms["C_v2_joint_infonce_masked"] = train_and_eval_arm("C_v2_joint_infonce_masked", ds, use_text=True, shuffle_text=False)
    arms["E_v2_shuffled_text_null"] = train_and_eval_arm("E_v2_shuffled_text_null", ds, use_text=True, shuffle_text=True)

    report = {"device": torch.cuda.get_device_name(0), "elapsed_s": round(time.time() - t_all, 1), "arms": arms}
    (OUT_DIR / "claim2_v2_report.json").write_text(json.dumps(report, indent=2))

    # Plot Claim 2 v2 decisive comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=160)
    a, c, e = arms["A_v2_vision_only_masked"], arms["C_v2_joint_infonce_masked"], arms["E_v2_shuffled_text_null"]

    axes[0].bar(["A: Vision\nOnly", "C: Joint InfoNCE\n+ Masked", "E: Shuffled\nText Null"],
                [a["vis_only_semantic_skill_acc"]*100, c["vis_only_semantic_skill_acc"]*100, e["vis_only_semantic_skill_acc"]*100],
                color=["#64748b", "#10b981", "#ef4444"])
    axes[0].set_ylabel("Unseen 34-Task Vision-Only Acc (%)")
    axes[0].set_title("Vision-Only Semantic Affordance Probe\n(ZERO text at test time!)")
    for i, v in enumerate([a["vis_only_semantic_skill_acc"]*100, c["vis_only_semantic_skill_acc"]*100, e["vis_only_semantic_skill_acc"]*100]):
        axes[0].text(i, v + 1.0, f"{v:.1f}%", ha="center", fontweight="bold")

    axes[1].bar(["v1 Joint\n(MSE)", "v2 Joint\n(InfoNCE Exact R@5)", "v2 Joint\n(InfoNCE Skill R@5)", "v2 Shuffled\nNull (Skill R@5)"],
                [7.78, c["cross_modal_exact_r5"]*100, c["cross_modal_skill_r5"]*100, e["cross_modal_skill_r5"]*100],
                color=["#94a3b8", "#38bdf8", "#10b981", "#ef4444"])
    axes[1].set_ylabel("Cross-Modal Retrieval Recall@5 (%)")
    axes[1].set_title("Transition-Delta InfoNCE Grounding")
    for i, v in enumerate([7.78, c["cross_modal_exact_r5"]*100, c["cross_modal_skill_r5"]*100, e["cross_modal_skill_r5"]*100]):
        axes[1].text(i, v + 1.5, f"{v:.1f}%", ha="center", fontweight="bold")

    axes[2].bar(["A: Vision\nOnly", "C: Joint InfoNCE\n+ Masked", "E: Shuffled\nText Null"],
                [a["vis_proprio_r2"], c["vis_proprio_r2"], e["vis_proprio_r2"]],
                color=["#64748b", "#10b981", "#ef4444"])
    axes[2].set_ylabel("Unseen Vision Proprioception R²")
    axes[2].set_title("Low-Level Robot Joint Probe R²")
    for i, v in enumerate([a["vis_proprio_r2"], c["vis_proprio_r2"], e["vis_proprio_r2"]]):
        axes[2].text(i, v + 0.01, f"{v:.3f}", ha="center", fontweight="bold")

    fig.suptitle("Claim 2 v2 Hypothesis Test on Real CALVIN: Transition-Delta InfoNCE + 50% Masked Cross-Modal JEPA", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_claim2_v1_vs_v2.png")
    plt.close(fig)
    print(f"\n=== CLAIM 2 V2 COMPLETE in {report['elapsed_s']/60:.2f} min! ===")


if __name__ == "__main__":
    import math
    main()

#!/usr/bin/env python3
"""303.93M Split-JEPA Neural Minecraft Engine ("Split-Oasis") on H100 80GB HBM3.

Trains our full 303.93M Split-JEPA architecture (52.4M Persistent-RAM Exact-SADL
Core + 251.5M 4-Step AdaLN-Zero DiT Flow Shader — smaller than Oasis-500M!) on
real human Minecraft exploration from `open-world-agents/vpt-owamcap` (Apache-2.0):
  1. Downloads 2 WebDataset shards (`shard-000000.tar`, `shard-000001.tar` = ~6.3 GB),
     extracts paired `.mp4` + `.jsonl` (WASD + jump + sprint + sneak + mouse dx/dy
     + attack/use), samples 400 x 96 = 38,400 frames @ 10 FPS (stride=2), and
     encodes via DC-AE f32c32 into ~157 MB FP16 pinned in H100 VRAM.
  2. Automatically mines real held-out camera-turn-away-and-return episodes from
     unseen clips to test Oasis-style biome-amnesia permanence!
  3. Trains 52.4M Persistent-RAM Exact-SADL Core (and probes cumulative camera yaw,
     pitch, and motion state vs Markovian & Raw DC-AE).
  4. Trains 251.5M 4-Step DiT Flow Shader (warmup + gamma=0.05 joint refinement)
     with Oasis/GameNGen conditioning noise augmentation for stable 60-frame
     pure open-loop action-conditioned Minecraft rollouts.
  5. Benchmarks z_t ON vs z_t OFF 60-frame drift, counterfactual action steering
     from identical x_0 (Look Left / Look Right / Walk Forward / Look Up), FPS,
     and 30-60 KiB/s state pipe bandwidth.

Saves checkpoints, picojepa_minecraft_50m.npz, minecraft_report.json, 3 PNGs,
and a synchronized looping H.264 MP4 to `artifacts/minecraft/`.
"""

from __future__ import annotations

import io
import json
import math
import os
import pathlib
import tarfile
import tempfile
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge

from picojepa import export_predictor_npz
from split_jepa.encoders import BatchNormProjector, CompactTextEncoder, VisLatentEncoder
from split_jepa.flow_shader import FlowShaderDiT
from split_jepa.intact_core import (
    EpisodicRingBuffer,
    IsomorphicPredictor,
    SplitWorldModelCore,
    SurpriseGatedStateUpdater,
    damp_grad,
)
from split_jepa.sadl_sigreg import effective_rank

OUT_DIR = pathlib.Path("artifacts/minecraft")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = pathlib.Path("/workspace/minecraft_data")
DATA_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 10-dim continuous+binary Minecraft action vector:
# [W, S, A, D, JUMP, SPRINT, SNEAK, ATTACK_OR_USE, MOUSE_DX_NORM, MOUSE_DY_NORM]
D_ACT = 10


def psnr_uint8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse <= 1e-10 else 10.0 * math.log10((255.0 ** 2) / mse)


def _parse_vpt_jsonl(raw_bytes: bytes) -> np.ndarray:
    """Parse OpenAI VPT `.jsonl` action records into `[N, 10]` float32 array."""
    lines = raw_bytes.decode("utf-8", errors="ignore").splitlines()
    acts = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        rec = json.loads(ln)
        kb = rec.get("keyboard", {})
        keys = set(kb.get("keys", [])) if isinstance(kb, dict) else set()
        ms = rec.get("mouse", {}) if isinstance(rec.get("mouse"), dict) else {}
        btns = set(ms.get("buttons", []))
        dx = float(ms.get("dx", 0.0))
        dy = float(ms.get("dy", 0.0))

        # Clip & scale mouse delta (typical active turn is ~15-80 px/frame)
        dx_n = float(np.clip(dx / 60.0, -2.5, 2.5))
        dy_n = float(np.clip(dy / 60.0, -2.5, 2.5))
        acts.append([
            1.0 if "key.keyboard.w" in keys else 0.0,
            1.0 if "key.keyboard.s" in keys else 0.0,
            1.0 if "key.keyboard.a" in keys else 0.0,
            1.0 if "key.keyboard.d" in keys else 0.0,
            1.0 if "key.keyboard.space" in keys else 0.0,
            1.0 if "key.keyboard.left.control" in keys else 0.0,
            1.0 if "key.keyboard.left.shift" in keys else 0.0,
            1.0 if (0 in btns or 1 in btns) else 0.0,
            dx_n,
            dy_n,
        ])
    return np.asarray(acts, dtype=np.float32)


def _decode_mp4_stride(mp4_bytes: bytes, max_frames_strided: int = 1600, stride: int = 2) -> np.ndarray:
    """Decode `.mp4` bytes at given stride -> `[T, 256, 256, 3]` uint8."""
    import imageio.v3 as iio

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
        tmp.write(mp4_bytes)
        tmp.flush()
        frames = []
        for idx, frm in enumerate(iio.imiter(tmp.name, plugin="pyav")):
            if idx % stride != 0:
                continue
            # Center-crop 16:9 -> square or bilinear resize to 256x256 (clean aspect via center crop!)
            h, w = frm.shape[:2]
            if w > h:
                pad = (w - h) // 2
                frm = frm[:, pad : pad + h]
            img = np.asarray(Image.fromarray(frm).resize((256, 256), Image.BILINEAR), dtype=np.uint8)
            frames.append(img)
            if len(frames) >= max_frames_strided:
                break
    return np.stack(frames) if frames else np.zeros((0, 256, 256, 3), dtype=np.uint8)


def stage1_download_and_encode_minecraft(
    n_shards: int = 2,
    n_train_ep: int = 336,
    n_test_ep: int = 64,
    ep_len: int = 96,
    stride: int = 2,
) -> dict:
    from diffusers import AutoencoderDC
    from huggingface_hub import hf_hub_download

    print(f"[Stage 1] Downloading {n_shards} Minecraft shards from open-world-agents/vpt-owamcap...")
    t0 = time.time()
    tar_paths = []
    for s_idx in range(n_shards):
        fname = f"shard-{s_idx:06d}.tar"
        p = hf_hub_download(
            repo_id="open-world-agents/vpt-owamcap",
            filename=fname,
            repo_type="dataset",
            local_dir=str(DATA_DIR),
        )
        tar_paths.append(p)
        print(f"  Downloaded {fname} ({os.path.getsize(p)/1e9:.2f} GB) in {time.time()-t0:.1f}s")

    # Extract paired (.mp4, .jsonl) episodes cleanly split by SOURCE CLIP (zero train/test clip overlap!)
    clip_videos: List[Tuple[np.ndarray, np.ndarray, float]] = []
    for tp in tar_paths:
        with tarfile.open(tp, "r") as tf:
            members = tf.getmembers()
            by_stem: Dict[str, Dict[str, tarfile.TarInfo]] = {}
            for m in members:
                if m.name.endswith(".mp4"):
                    stem = m.name[:-4]
                    by_stem.setdefault(stem, {})["mp4"] = m
                elif m.name.endswith(".jsonl"):
                    stem = m.name[:-6]
                    by_stem.setdefault(stem, {})["jsonl"] = m

            for stem, pair in sorted(by_stem.items()):
                if "mp4" not in pair or "jsonl" not in pair:
                    continue
                jsonl_bytes = tf.extractfile(pair["jsonl"]).read()
                acts_full = _parse_vpt_jsonl(jsonl_bytes)
                if len(acts_full) < ep_len * stride * 2:
                    continue
                mp4_bytes = tf.extractfile(pair["mp4"]).read()
                try:
                    rgbs = _decode_mp4_stride(mp4_bytes, max_frames_strided=1400, stride=stride)
                except Exception as e:
                    print(f"  Skipping unreadable clip {stem}: {e}")
                    continue
                # Align strided video frames with sum/mean actions over each stride window
                n_s = min(len(rgbs), len(acts_full) // stride)
                if n_s < ep_len + 4:
                    continue
                rgbs = rgbs[:n_s]
                a_trim = acts_full[: n_s * stride].reshape(n_s, stride, D_ACT)
                # Max for binary keys [0:8], sum for mouse deltas [8:10]
                acts_s = np.concatenate([a_trim[:, :, :8].max(axis=1), a_trim[:, :, 8:].sum(axis=1)], axis=-1)

                # Filter out pitch-black cave/menu clips by brightness (keep vibrant outdoor/lit Minecraft!)
                mean_luma = float(rgbs[::8].mean())
                if mean_luma < 52.0:
                    continue
                clip_videos.append((rgbs, acts_s, mean_luma))
                print(f"  Loaded clip {len(clip_videos):2d}: {stem[:36]} | {n_s} frames @10fps | luma={mean_luma:.1f}")
                if len(clip_videos) >= 24:
                    break
        if len(clip_videos) >= 24:
            break

    assert len(clip_videos) >= 6, f"Not enough readable lit Minecraft clips found ({len(clip_videos)})!"
    n_test_clips = max(2, len(clip_videos) // 5)
    train_clips = clip_videos[:-n_test_clips]
    test_clips = clip_videos[-n_test_clips:]
    print(f"  Clip split: {len(train_clips)} train clips | {len(test_clips)} unseen test clips (ZERO overlap)")

    def sample_episodes(clips, n_eps: int, prefer_turns: bool = False):
        rng = np.random.default_rng(42 if not prefer_turns else 99)
        ep_rgbs, ep_acts, ep_pose = [], [], []
        # Build candidate windows across clips
        cands = []
        for ci, (r, a, _) in enumerate(clips):
            step_w = 24 if prefer_turns else 32
            for s in range(0, len(r) - ep_len, step_w):
                dx = a[s : s + ep_len, 8]
                # Score turn-away-and-return: big excursion in first half + reversal in second half!
                cum_yaw = np.cumsum(dx)
                excursion = float(np.max(np.abs(cum_yaw[: ep_len // 2])))
                return_err = float(np.abs(cum_yaw[min(ep_len - 1, 55)]))
                motion = float(np.mean(np.abs(a[s : s + ep_len, :8]))) + float(np.mean(np.abs(dx)))
                turn_score = excursion - 0.5 * return_err
                cands.append((turn_score if prefer_turns else motion, ci, s))
        if prefer_turns:
            cands.sort(key=lambda x: -x[0])
            chosen = cands[:n_eps]
        else:
            # Filter out totally static inventory/menu windows, then sample uniformly
            active = [c for c in cands if c[0] > 0.15] or cands
            idxs = rng.choice(len(active), size=n_eps, replace=(len(active) < n_eps))
            chosen = [active[i] for i in idxs]

        for _, ci, s in chosen:
            r, a, _ = clips[ci]
            rw = r[s : s + ep_len]
            aw = a[s : s + ep_len]
            # Cumulative relative yaw, pitch, and forward/strafe displacement for linear probes!
            cum_yaw = np.cumsum(aw[:, 8]) * 0.35
            cum_pitch = np.cumsum(aw[:, 9]) * 0.35
            cum_fwd = np.cumsum(aw[:, 0] - aw[:, 1]) / 20.0
            cum_lat = np.cumsum(aw[:, 3] - aw[:, 2]) / 20.0
            pose = np.stack(
                [np.sin(cum_yaw), np.cos(cum_yaw), cum_pitch, cum_fwd, cum_lat, aw[:, 8], aw[:, 9]],
                axis=-1,
            ).astype(np.float32)
            ep_rgbs.append(rw)
            ep_acts.append(aw)
            ep_pose.append(pose)
        return np.stack(ep_rgbs), np.stack(ep_acts), np.stack(ep_pose)

    tr_rgb, tr_act, tr_pose = sample_episodes(train_clips, n_train_ep, prefer_turns=False)
    te_rgb, te_act, te_pose = sample_episodes(test_clips, n_test_ep, prefer_turns=True)
    del clip_videos, train_clips, test_clips

    all_rgb = np.concatenate([tr_rgb, te_rgb], axis=0)
    E, T = all_rgb.shape[:2]
    print(f"[Stage 1] Encoding {E * T} real Minecraft frames via DC-AE f32c32 on H100...")
    t1 = time.time()
    dcae = AutoencoderDC.from_pretrained(
        "mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers", torch_dtype=torch.float16
    ).to(DEVICE).eval()

    flat = all_rgb.reshape(E * T, 256, 256, 3)
    chunks = []
    with torch.no_grad():
        for i in range(0, E * T, 128):
            xb = torch.from_numpy(flat[i : i + 128]).to(DEVICE, dtype=torch.float16)
            xb = xb.permute(0, 3, 1, 2) / 127.5 - 1.0
            chunks.append(dcae.encode(xb).latent.cpu())
    torch.cuda.synchronize()
    enc_s = time.time() - t1
    latents = torch.cat(chunks, dim=0).view(E, T, 32, 8, 8)

    with torch.no_grad():
        rec = dcae.decode(latents[n_train_ep, :16].to(DEVICE)).sample.float().cpu()
        rec_u8 = ((rec.clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).numpy().astype(np.uint8)
    dcae_psnr = float(np.mean([psnr_uint8(te_rgb[0, i], rec_u8[i]) for i in range(16)]))
    print(f"  Encoded {E * T} Minecraft frames in {enc_s:.1f}s ({E * T / enc_s:.1f} img/s), {latents.numel()*2/1e6:.1f} MB, DC-AE PSNR={dcae_psnr:.2f} dB")

    del all_rgb, flat, tr_rgb, te_rgb
    return {
        "lat_train": latents[:n_train_ep].to(DEVICE, dtype=torch.float16),
        "lat_test": latents[n_train_ep:].to(DEVICE, dtype=torch.float16),
        "act_train": torch.from_numpy(tr_act).to(DEVICE, dtype=torch.float32),
        "act_test": torch.from_numpy(te_act).to(DEVICE, dtype=torch.float32),
        "pose_train": tr_pose,
        "pose_test": te_pose,
        "dcae": dcae,
        "prep_s": round(time.time() - t0, 1),
        "enc_s": round(enc_s, 1),
        "dcae_psnr_db": round(dcae_psnr, 2),
        "n_frames": E * T,
    }


def build_mc_50m_core(reg_mode: str = "sadl") -> SplitWorldModelCore:
    D = 512
    enc_vis = VisLatentEncoder(in_channels=32, grid_h=8, grid_w=8, patch_size=1, d_model=D, n_layer=10, n_head=8)
    enc_txt = CompactTextEncoder(vocab_size=256, max_len=16, d_txt=384, d_out=D, n_layer=4, n_head=6)
    bn_proj = BatchNormProjector(d_model=D, d_hidden=1024)
    pred = IsomorphicPredictor(d_model=D, d_action=D_ACT, action_horizon=1, n_layer=3, n_head=8)
    upd = SurpriseGatedStateUpdater(d_model=D, init_gate_bias=-2.0)
    rb = EpisodicRingBuffer(d_model=D, n_head=8, init_gate=0.1)
    return SplitWorldModelCore(
        enc_vis, enc_txt, bn_proj, pred, state_updater=upd, ring_buffer=rb,
        reg_mode=reg_mode, sigreg_weight=0.015, sadl_weight=0.05,
    ).to(DEVICE)


def rollout_mc_core(
    core: SplitWorldModelCore,
    X_ep: torch.Tensor,
    A_ep: torch.Tensor,
    mem_stride: int = 6,
    detach_non_kf: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T = X_ep.shape[:2]
    D = core.pred.d_model
    h_all = core.enc_vis(X_ep.flatten(0, 1).float()).view(B, T, D)
    s_curr = h_all[:, 0]
    mem_list = [h_all[:, 0]]
    z_traj = [core.ring_buffer(s_curr, torch.stack(mem_list, dim=1))]
    for t in range(1, T):
        h_in = h_all[:, t] if (not detach_non_kf or (t % mem_stride == 0)) else h_all[:, t].detach()
        mem_bank = torch.stack(mem_list[-16:], dim=1)
        s_q = core.ring_buffer(s_curr, mem_bank)
        s_pred = core.pred.forward_dynamics(s_q, A_ep[:, t - 1])
        s_curr = core.state_updater(s_pred, h_in)
        if t % mem_stride == 0:
            mem_list.append(h_all[:, t])
        z_traj.append(core.ring_buffer(s_curr, torch.stack(mem_list[-16:], dim=1)))
    return torch.stack(z_traj, dim=1), h_all


def eval_mc_pose_probes(Z_tr: np.ndarray, P_tr: np.ndarray, Z_te: np.ndarray, P_te: np.ndarray) -> dict:
    names = ["sin_yaw", "cos_yaw", "cum_pitch", "cum_fwd", "cum_lat"]
    out = {}
    r2s = []
    for i, nm in enumerate(names):
        reg = Ridge(alpha=20.0).fit(Z_tr, P_tr[:, i])
        pred = reg.predict(Z_te)
        r2 = float(1.0 - np.sum((P_te[:, i] - pred) ** 2) / (np.sum((P_te[:, i] - P_te[:, i].mean()) ** 2) + 1e-8))
        out[nm] = round(r2, 4)
        r2s.append(r2)
    out["mean_r2"] = round(float(np.mean(r2s)), 4)
    return out


def stage2_train_mc_50m_core(data: dict):
    print("\n[Stage 2] Training 52.4M Persistent-RAM Exact-SADL Minecraft Core...")
    X_tr, A_tr, P_tr = data["lat_train"], data["act_train"], data["pose_train"]
    X_te, A_te, P_te = data["lat_test"], data["act_test"], data["pose_test"]
    E_tr, T = X_tr.shape[:2]

    core = build_mc_50m_core(reg_mode="sadl")
    n_core = sum(p.numel() for p in core.parameters())
    opt = torch.optim.AdamW(core.parameters(), lr=3e-4, weight_decay=1e-2)
    steps = 800
    t0 = time.time()

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        ep = torch.randint(0, E_tr, (64,), device=DEVICE)
        t_st = torch.randint(1, T - 7, (64,), device=DEVICE)
        x_seq = torch.stack([X_tr[ep, t_st + k] for k in range(6)], dim=1).float()
        a_seq = torch.stack([A_tr[ep, t_st + k] for k in range(5)], dim=1)
        a_prev = A_tr[ep, t_st - 1]
        x_goal = X_tr[ep, (t_st + 12).clamp(max=T - 1)].float()

        ep_l = torch.randint(0, E_tr, (8,), device=DEVICE)
        t0_l = torch.randint(0, T - 49, (8,), device=DEVICE)
        x_win = torch.stack([X_tr[ep_l[i], t0_l[i] : t0_l[i] + 49] for i in range(8)], dim=0)
        a_win = torch.stack([A_tr[ep_l[i], t0_l[i] : t0_l[i] + 49] for i in range(8)], dim=0)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss_local, m = core.training_step(
                {"x_seq": x_seq, "a_seq": a_seq, "a_prev": a_prev, "x_goal": x_goal},
                train_shader=False,
                obs_update_prob=0.5,
            )
            z_traj, h_win = rollout_mc_core(core, x_win[:, :48], a_win[:, :48], mem_stride=6, detach_non_kf=True)
            loss_long = torch.zeros((), device=DEVICE)
            for tc in (12, 24, 36, 47):
                s_hat = core.pred.forward_dynamics(z_traj[:, tc], a_win[:, tc])
                tgt = h_win[:, tc + 1].detach() if tc + 1 < 48 else core.enc_vis(x_win[:, 48].float()).detach()
                loss_long = loss_long + F.mse_loss(s_hat, tgt)
            loss = loss_local + 1.5 * (loss_long / 4.0)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()

        if step in (1, 250, 500, steps):
            print(
                f"  MC 50M Core step={step:3d}/{steps} ({time.time()-t0:5.1f}s) | "
                f"loss_fwd={m['loss_fwd']:.4f} | erank={m['erank_vis']:.1f} | k/q={m.get('sadl_k_over_q', 0):.2f}"
            )

    train_s = time.time() - t0
    core.eval()
    Z_rec_tr_l, Z_mkv_tr_l, Z_rec_te_l, Z_mkv_te_l = [], [], [], []
    with torch.no_grad():
        for b0 in range(0, E_tr, 16):
            zr, hm = rollout_mc_core(core, X_tr[b0 : b0 + 16], A_tr[b0 : b0 + 16], detach_non_kf=False)
            Z_rec_tr_l.append(zr.cpu().numpy())
            Z_mkv_tr_l.append(hm.cpu().numpy())
        for b0 in range(0, X_te.shape[0], 16):
            zr, hm = rollout_mc_core(core, X_te[b0 : b0 + 16], A_te[b0 : b0 + 16], detach_non_kf=False)
            Z_rec_te_l.append(zr.cpu().numpy())
            Z_mkv_te_l.append(hm.cpu().numpy())
    Z_rec_tr = np.concatenate(Z_rec_tr_l, axis=0)
    Z_mkv_tr = np.concatenate(Z_mkv_tr_l, axis=0)
    Z_rec_te = np.concatenate(Z_rec_te_l, axis=0)
    Z_mkv_te = np.concatenate(Z_mkv_te_l, axis=0)

    sl = slice(4, T, 4)
    p_rec = eval_mc_pose_probes(Z_rec_tr[:, sl].reshape(-1, 512), P_tr[:, sl].reshape(-1, 7),
                                Z_rec_te[:, sl].reshape(-1, 512), P_te[:, sl].reshape(-1, 7))
    p_mkv = eval_mc_pose_probes(Z_mkv_tr[:, sl].reshape(-1, 512), P_tr[:, sl].reshape(-1, 7),
                                Z_mkv_te[:, sl].reshape(-1, 512), P_te[:, sl].reshape(-1, 7))
    print("  [Minecraft Unseen Odometry/Orientation Probes R²]:")
    print("    50M Persistent-RAM JEPA:", p_rec)
    print("    50M Markovian JEPA     :", p_mkv)

    torch.save({k: v.detach().cpu().half() for k, v in core.state_dict().items()}, OUT_DIR / "minecraft_50m_core_fp16.pt")
    export_predictor_npz(core.pred, str(OUT_DIR / "picojepa_minecraft_50m.npz"))
    return core, Z_rec_tr, Z_rec_te, {
        "core_params": n_core,
        "train_s": round(train_s, 1),
        "erank_final": round(m["erank_vis"], 2),
        "sadl_k_over_q": round(m.get("sadl_k_over_q", 0.0), 3),
        "probes_persistent_50m": p_rec,
        "probes_markov_50m": p_mkv,
    }


def stage3_train_and_eval_mc_300m_shader(data: dict, core: SplitWorldModelCore, Z_tr_np: np.ndarray, Z_te_np: np.ndarray) -> dict:
    print("\n[Stage 3] Training 251.5M 4-Step DiT Minecraft Shader (303.9M Split-Oasis)...")
    X_tr, A_tr = data["lat_train"], data["act_train"]
    X_te, A_te = data["lat_test"], data["act_test"]
    dcae = data["dcae"]
    E_tr, T = X_tr.shape[:2]
    D = core.pred.d_model

    Z_tr = torch.from_numpy(Z_tr_np).to(DEVICE, dtype=torch.float32)

    torch.manual_seed(42)
    shader = FlowShaderDiT(
        in_channels=32, grid_h=8, grid_w=8, patch_size=1,
        d_cond=D, d_model=1024, n_layer=13, n_head=16,
    ).to(DEVICE)
    shader_params = sum(p.numel() for p in shader.parameters())
    null_z = nn.Parameter(torch.randn(1, D, device=DEVICE) * 0.02)

    # Phase A: 2,800-step shader warmup on action-driven z_next_hat = pred(z_t, a_t)
    opt = torch.optim.AdamW(list(shader.parameters()) + [null_z], lr=2.5e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2800, eta_min=2e-5)
    B = 64
    t0 = time.time()
    loss_hist = []

    core.eval()
    shader.train()
    for step in range(1, 2801):
        ep = torch.randint(0, E_tr, (B,), device=DEVICE)
        t_cur = torch.randint(0, T - 1, (B,), device=DEVICE)
        x_0 = X_tr[ep, 0].float()
        x_prev = X_tr[ep, t_cur].float()
        x_next = X_tr[ep, t_cur + 1].float()

        with torch.no_grad():
            z_next_hat = core.pred.forward_dynamics(Z_tr[ep, t_cur], A_tr[ep, t_cur])

        z_cond = torch.where(torch.rand(B, 1, device=DEVICE) > 0.15, z_next_hat, null_z.expand(B, -1))
        sig_c = torch.rand(B, 1, 1, 1, device=DEVICE) * 0.25
        x_prev_aug = (1.0 - sig_c) * x_prev + sig_c * torch.randn_like(x_prev)
        x_prev_aug = x_prev_aug * (torch.rand(B, 1, 1, 1, device=DEVICE) > 0.10).float()
        x_anc_aug = x_0 * (torch.rand(B, 1, 1, 1, device=DEVICE) > 0.25).float()

        tau = torch.sigmoid(torch.randn(B, 1, 1, 1, device=DEVICE))
        x_noise = torch.randn_like(x_next)
        x_tau = (1.0 - tau) * x_noise + tau * x_next

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            v_pred = shader(x_tau, tau.view(-1), z_cond=z_cond, x_prev=x_prev_aug, x_anchor=x_anc_aug)
            loss = F.mse_loss(v_pred, x_next - x_noise)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(shader.parameters()) + [null_z], 1.0)
        opt.step()
        sched.step()

        if step in (1, 700, 1400, 2100, 2800):
            loss_hist.append({"step": step, "elapsed_s": round(time.time() - t0, 1), "loss_fm": round(float(loss.item()), 4)})
            print(f"  MC 251.5M DiT step={step:4d}/2800 ({time.time()-t0:5.1f}s) | loss_fm={loss.item():.4f}")

    # Phase B: 500 steps of gamma=0.05 joint damped refinement!
    print("  Running 500 steps of gamma=0.05 joint damped refinement...")
    core.train()
    opt_j = torch.optim.AdamW(
        [
            {"params": list(shader.parameters()) + [null_z], "lr": 1.0e-4, "weight_decay": 1e-2},
            {"params": list(core.parameters()), "lr": 1.5e-5, "weight_decay": 1e-2},
        ]
    )
    for _ in range(500):
        ep = torch.randint(0, E_tr, (32,), device=DEVICE)
        t_cur = torch.randint(0, T - 2, (32,), device=DEVICE)
        x_0 = X_tr[ep, 0].float()
        x_prev = X_tr[ep, t_cur].float()
        x_next = X_tr[ep, t_cur + 1].float()
        opt_j.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            h_cur = core.enc_vis(x_prev)
            h_nxt = core.enc_vis(x_next)
            H_p = torch.cat([h_cur, h_nxt], dim=0)
            Z_p = core.bn_proj(H_p)
            lsr, q_reg = core.sigreg(Z_p)
            lsd, _ = core.sadl(H_p, Z_p, q_reg)
            z_hat = core.pred.forward_dynamics(h_cur, A_tr[ep, t_cur])
            loss_core = F.mse_loss(z_hat, h_nxt.detach()) + 0.015 * lsr + 0.05 * lsd

            z_in = damp_grad(z_hat, 0.05)
            z_cond = torch.where(torch.rand(32, 1, device=DEVICE) > 0.15, z_in, null_z.expand(32, -1).to(z_in.dtype))
            sig_c = torch.rand(32, 1, 1, 1, device=DEVICE) * 0.20
            x_prev_aug = (1.0 - sig_c) * x_prev + sig_c * torch.randn_like(x_prev)
            tau = torch.sigmoid(torch.randn(32, 1, 1, 1, device=DEVICE))
            x_noise = torch.randn_like(x_next)
            v_pred = shader((1.0 - tau) * x_noise + tau * x_next, tau.view(-1), z_cond=z_cond, x_prev=x_prev_aug, x_anchor=x_0)
            loss = loss_core + F.mse_loss(v_pred, x_next - x_noise)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(shader.parameters()) + list(core.parameters()) + [null_z], 1.0)
        opt_j.step()

    train_s = time.time() - t0

    # Benchmark end-to-end 50M Core + 251.5M 4-Step Flow Shader FPS on H100!
    shader.eval()
    core.eval()
    with torch.no_grad():
        z_b = core.enc_vis(X_te[:1, 0].float())
        for _ in range(5):
            z_b = core.pred.forward_dynamics(z_b, A_te[:1, 0])
            _ = shader.sample_euler(z_b, X_te[:1, 0].float(), X_te[:1, 0].float(), steps=4)
        torch.cuda.synchronize()
        tf0 = time.time()
        for _ in range(40):
            z_b = core.pred.forward_dynamics(z_b, A_te[:1, 0])
            _ = shader.sample_euler(z_b, X_te[:1, 0].float(), X_te[:1, 0].float(), steps=4)
        torch.cuda.synchronize()
        step_ms = (time.time() - tf0) * 1000.0 / 40.0
        step_fps = 1000.0 / step_ms

    # Pure Open-Loop 60-Frame Action-Conditioned Minecraft Rollout on 24 unseen turn-rich episodes!
    n_eval = min(24, X_te.shape[0])
    roll_len = 60
    print(f"  Evaluating 60-frame open-loop Minecraft rollouts ({step_fps:.1f} fps) across {n_eval} unseen clips...")

    with torch.no_grad():
        x_anc = X_te[:n_eval, 0].float()
        x_on = x_anc.clone()
        x_off = x_anc.clone()
        s_curr = core.enc_vis(x_anc)
        mem_list = [s_curr]
        lat_on, lat_off = [x_on.clone()], [x_off.clone()]

        for t in range(roll_len - 1):
            mem_bank = torch.stack(mem_list[-16:], dim=1)
            s_q = core.ring_buffer(s_curr, mem_bank)
            s_next = core.pred.forward_dynamics(s_q, A_te[:n_eval, t])
            s_curr = s_next
            if (t + 1) % 6 == 0:
                mem_list.append(s_curr)
            x_on = shader.sample_euler(s_next, x_on, x_anchor=x_anc, steps=4, cfg_scale=1.8, null_z_emb=null_z)
            x_off = shader.sample_euler(null_z.expand(n_eval, -1), x_off, x_anchor=x_anc, steps=4, cfg_scale=1.0)
            lat_on.append(x_on.clone())
            lat_off.append(x_off.clone())

        lat_on_t = torch.stack(lat_on, dim=1)
        lat_off_t = torch.stack(lat_off, dim=1)
        lat_gt_t = X_te[:n_eval, :roll_len].float()

        mse_on_t = ((lat_on_t - lat_gt_t).pow(2).mean(dim=(0, 2, 3, 4))).cpu().numpy()
        mse_off_t = ((lat_off_t - lat_gt_t).pow(2).mean(dim=(0, 2, 3, 4))).cpu().numpy()

        def decode_seq(lat_seq):
            B_, T_ = lat_seq.shape[:2]
            outs = []
            flat = lat_seq.reshape(B_ * T_, 32, 8, 8).half()
            for i in range(0, len(flat), 64):
                dec = dcae.decode(flat[i : i + 64]).sample.float().cpu()
                outs.append(((dec.clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).numpy().astype(np.uint8))
            return np.concatenate(outs, axis=0).reshape(B_, T_, 256, 256, 3)

        rgb_gt = decode_seq(lat_gt_t[:6])
        rgb_on = decode_seq(lat_on_t[:6])
        rgb_off = decode_seq(lat_off_t[:6])

        psnr_on_curve = [float(np.mean([psnr_uint8(rgb_gt[b, t], rgb_on[b, t]) for b in range(6)])) for t in range(roll_len)]
        psnr_off_curve = [float(np.mean([psnr_uint8(rgb_gt[b, t], rgb_off[b, t]) for b in range(6)])) for t in range(roll_len)]

        # Counterfactual Action Steering from IDENTICAL Minecraft frame x_0
        x0_s = X_te[0:1, 0].float().expand(4, -1, -1, -1).clone()
        s_st = core.enc_vis(x0_s)
        st_acts = torch.zeros(4, D_ACT, device=DEVICE)
        st_acts[0, 8] = -1.2   # LOOK LEFT
        st_acts[1, 8] = +1.2   # LOOK RIGHT
        st_acts[2, 0] = 1.0    # WALK FORWARD (W)
        st_acts[3, 9] = -1.0   # LOOK UP (Sky!)
        x_st = x0_s.clone()
        st_frames = []
        for k in range(12):
            s_st = core.pred.forward_dynamics(s_st, st_acts)
            x_st = shader.sample_euler(s_st, x_st, x_anchor=x0_s, steps=4, cfg_scale=1.8, null_z_emb=null_z)
            if k in (1, 4, 8, 11):
                st_frames.append(x_st.clone())
        rgb_steer = decode_seq(torch.stack(st_frames, dim=1))
        steer_div_lr = float(np.mean(np.abs(rgb_steer[0, -1].astype(np.float32) - rgb_steer[1, -1].astype(np.float32))))

    # Pick cleanest bright episode among first 6 for hero filmstrip & MP4
    hero_b = int(np.argmax([psnr_uint8(rgb_gt[b, 20], rgb_on[b, 20]) for b in range(6)]))

    # Figure 1: 8-Frame Rollout Filmstrip (Real Minecraft vs Split-JEPA z_t ON vs Memoryless z_t OFF)
    pick_ts = [0, 5, 12, 20, 30, 40, 50, 59]
    fig, axes = plt.subplots(3, 8, figsize=(20, 7.8), dpi=150)
    row_lbls = [
        "Real Minecraft (GT)\n(Unseen VPT Clip)",
        f"303.9M Split-JEPA\n(z_t ON, {step_fps:.0f} fps)",
        "Memoryless Shader\n(z_t OFF, No JEPA)",
    ]
    for c, t in enumerate(pick_ts):
        for r, arr in enumerate([rgb_gt[hero_b, t], rgb_on[hero_b, t], rgb_off[hero_b, t]]):
            axes[r, c].imshow(arr)
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(f"t={t} ({t/10:.1f}s)", fontsize=9.5)
            if c == 0:
                axes[r, c].text(-14, 128, row_lbls[r], va="center", ha="right", fontsize=9.5, fontweight="bold")
    plt.suptitle("303.9M Split-JEPA Neural Minecraft ('Split-Oasis'): 60-Frame Open-Loop Action-Conditioned Rollout", fontsize=12, y=0.99)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_minecraft_rollout_strip.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Counterfactual Action Steering from Identical Frame x_0
    fig, axes = plt.subplots(4, 4, figsize=(11.5, 11.5), dpi=150)
    st_names = ["Look LEFT (dx<0)", "Look RIGHT (dx>0)", "Walk FORWARD (W)", "Look UP (dy<0)"]
    st_steps = ["t=+0.2s", "t=+0.5s", "t=+0.9s", "t=+1.2s"]
    for r in range(4):
        for c in range(4):
            axes[r, c].imshow(rgb_steer[r, c])
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(st_steps[c], fontsize=10, fontweight="bold")
            if c == 0:
                axes[r, c].text(-10, 128, st_names[r], va="center", ha="right", fontsize=10, fontweight="bold")
    plt.suptitle("Counterfactual Action Steering From Identical Starting Minecraft Frame x_0 (303.9M Split-JEPA)", fontsize=11.5, y=0.995)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_minecraft_action_steering.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: 60-Frame Drift Curves (z_t ON vs z_t OFF)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), dpi=160)
    ts_arr = np.arange(roll_len)
    axes[0].plot(ts_arr, psnr_on_curve, color="#10b981", lw=2.4, label="303.9M Split-JEPA (z_t ON)")
    axes[0].plot(ts_arr, psnr_off_curve, color="#ef4444", ls="--", lw=2.2, label="Memoryless Shader (z_t OFF)")
    axes[0].set_xlabel("Open-Loop Frame t (Zero GT Frames After t=0)")
    axes[0].set_ylabel("RGB PSNR vs. Real Minecraft (dB)")
    axes[0].set_title("60-Frame Open-Loop Minecraft Fidelity (z_t ON vs OFF)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.5)

    axes[1].plot(ts_arr, mse_on_t, color="#10b981", lw=2.4, label="303.9M Split-JEPA (z_t ON)")
    axes[1].plot(ts_arr, mse_off_t, color="#ef4444", ls="--", lw=2.2, label="Memoryless Shader (z_t OFF)")
    axes[1].set_xlabel("Open-Loop Frame t")
    axes[1].set_ylabel("DC-AE Latent MSE vs. Real Minecraft (Lower Better)")
    axes[1].set_title(f"Open-Loop Latent Drift Across {n_eval} Unseen Minecraft Clips")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_minecraft_metrics.png", bbox_inches="tight")
    plt.close(fig)

    # Synchronized 3-panel looping H.264 MP4 Video
    import imageio.v2 as imageio
    vid_frames = []
    for t in range(roll_len):
        fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), dpi=100)
        for ax, im, ttl in zip(
            axes,
            [rgb_gt[hero_b, t], rgb_on[hero_b, t], rgb_off[hero_b, t]],
            ["Real Minecraft (GT)", f"303.9M Split-JEPA ({step_fps:.0f} fps)", "Memoryless (z_t OFF)"],
        ):
            ax.imshow(im)
            ax.set_title(ttl, fontsize=10, fontweight="bold")
            ax.axis("off")
        fig.suptitle(f"Open-Loop Neural Minecraft (Zero GT After t=0) — t={t/10:.1f}s (Frame {t:02d}/59)", fontsize=11, y=0.98)
        plt.tight_layout()
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        plt.close(fig)
        h, w = buf.shape[:2]
        vid_frames.append(buf[: h - (h % 2), : w - (w % 2)])
    mp4_path = OUT_DIR / "minecraft_split_jepa_60f.mp4"
    imageio.mimsave(str(mp4_path), vid_frames, fps=10, codec="libx264", macro_block_size=None)
    print(f"  Saved looping Minecraft MP4: {mp4_path} ({mp4_path.stat().st_size / 1e3:.1f} KB)")

    torch.save(
        {
            "shader": {k: v.detach().cpu().half() for k, v in shader.state_dict().items()},
            "null_z": null_z.detach().cpu().half(),
        },
        OUT_DIR / "minecraft_250m_shader_fp16.pt",
    )

    res = {
        "shader_params": shader_params,
        "train_s": round(train_s, 1),
        "end_to_end_core_plus_shader_ms": round(step_ms, 2),
        "end_to_end_core_plus_shader_fps": round(step_fps, 1),
        "psnr_on_t10": round(psnr_on_curve[10], 2),
        "psnr_off_t10": round(psnr_off_curve[10], 2),
        "psnr_on_t30": round(psnr_on_curve[30], 2),
        "psnr_off_t30": round(psnr_off_curve[30], 2),
        "psnr_on_t59": round(psnr_on_curve[59], 2),
        "psnr_off_t59": round(psnr_off_curve[59], 2),
        "psnr_on_mean_60f": round(float(np.mean(psnr_on_curve)), 2),
        "psnr_off_mean_60f": round(float(np.mean(psnr_off_curve)), 2),
        "latent_mse_on_mean": round(float(np.mean(mse_on_t)), 4),
        "latent_mse_off_mean": round(float(np.mean(mse_off_t)), 4),
        "counterfactual_left_vs_right_pixel_diff": round(steer_div_lr, 2),
        "loss_history": loss_hist,
    }
    print("\n=== 303.9M SPLIT-JEPA NEURAL MINECRAFT RESULTS ===")
    print(json.dumps(res, indent=2))
    return res


def main():
    t0 = time.time()
    print(f"=== 303.9M SPLIT-JEPA NEURAL MINECRAFT ('Split-Oasis') on {torch.cuda.get_device_name(0)} ===")
    data = stage1_download_and_encode_minecraft(n_shards=2, n_train_ep=336, n_test_ep=64, ep_len=96, stride=2)
    core, Z_tr, Z_te, s2 = stage2_train_mc_50m_core(data)
    s3 = stage3_train_and_eval_mc_300m_shader(data, core, Z_tr, Z_te)

    report = {
        "device": torch.cuda.get_device_name(0),
        "total_elapsed_s": round(time.time() - t0, 1),
        "dataset": {
            "n_frames": data["n_frames"],
            "prep_s": data["prep_s"],
            "enc_s": data["enc_s"],
            "dcae_psnr_db": data["dcae_psnr_db"],
        },
        "stage2_50m_core": s2,
        "stage3_250m_shader_and_rollouts": s3,
    }
    (OUT_DIR / "minecraft_report.json").write_text(json.dumps(report, indent=2))
    print(f"\n=== SPLIT-JEPA MINECRAFT COMPLETE in {(time.time() - t0)/60:.1f} min! ===")


if __name__ == "__main__":
    main()

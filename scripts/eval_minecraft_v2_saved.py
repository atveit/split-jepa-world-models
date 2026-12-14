#!/usr/bin/env python3
"""Fast ~30s evaluation of the ALREADY-TRAINED 303.9M Minecraft Speedrun v2 checkpoints."""
from __future__ import annotations

import json
import pathlib
import sys
import tarfile
import time

import imageio.v3 as iio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from diffusers import AutoencoderDC
from split_jepa.encoders import BatchNormProjector, CompactTextEncoder, VisLatentEncoder
from split_jepa.flow_shader import FlowShaderDiT
from split_jepa.intact_core import (
    EpisodicRingBuffer,
    IsomorphicPredictor,
    SplitWorldModelCore,
    SurpriseGatedStateUpdater,
)
from scripts.minecraft_split_jepa_runpod import (
    D_ACT,
    DATA_DIR,
    _decode_mp4_stride,
    _parse_vpt_jsonl,
    psnr_uint8,
)
from scripts.minecraft_speedrun_v2_b300 import _stage_event_time, make_v1_vs_v2_chart

DEVICE = torch.device("cuda:0")
OUT_DIR = pathlib.Path("artifacts/minecraft_v2")


def main():
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    D = 512

    # 1. Load saved v2 52.4M Core + 251.5M FlowShaderDiT
    core = SplitWorldModelCore(
        enc_vis=VisLatentEncoder(32, 8, 8, 1, d_model=D, n_layer=10, n_head=8),
        enc_txt=CompactTextEncoder(256, 16, 384, D, 4, 6),
        bn_proj=BatchNormProjector(D, 1024),
        pred=IsomorphicPredictor(D, D_ACT, 1, n_layer=3, n_head=8),
        state_updater=SurpriseGatedStateUpdater(D, init_gate_bias=-2.0),
        ring_buffer=EpisodicRingBuffer(D, 8, init_gate=0.1),
        reg_mode="sigreg",
    ).to(DEVICE)
    core.load_state_dict(torch.load(OUT_DIR / "minecraft_v2_50m_core_fp16.pt", map_location=DEVICE, weights_only=True))
    core.eval()

    shader = FlowShaderDiT(32, 8, 8, 1, d_cond=D, d_model=1024, n_layer=13, n_head=16).to(DEVICE)
    sh_ckpt = torch.load(OUT_DIR / "minecraft_v2_250m_shader_fp16.pt", map_location=DEVICE, weights_only=True)
    shader.load_state_dict(sh_ckpt["shader"])
    null_z = sh_ckpt["null_z"].to(DEVICE, dtype=torch.float32)
    shader.eval()

    dcae = AutoencoderDC.from_pretrained("mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers", torch_dtype=torch.float16).to(DEVICE).eval()

    # 2. Decode 2 unseen test clips from shard-000001.tar (fast ~10s) for exact 60-frame GT rollout
    test_eps_rgb, test_eps_act = [], []
    with tarfile.open(str(DATA_DIR / "shard-000001.tar"), "r") as tf:
        by_stem = {}
        for m in tf.getmembers():
            if m.name.endswith(".mp4"):
                by_stem.setdefault(m.name[:-4], {})["mp4"] = m
            elif m.name.endswith(".jsonl"):
                by_stem.setdefault(m.name[:-6], {})["jsonl"] = m
        for stem, pair in reversed(sorted(by_stem.items())):
            if "mp4" not in pair or "jsonl" not in pair:
                continue
            acts = _parse_vpt_jsonl(tf.extractfile(pair["jsonl"]).read())
            if len(acts) < 300:
                continue
            try:
                rgbs = _decode_mp4_stride(tf.extractfile(pair["mp4"]).read(), max_frames_strided=300, stride=2)
            except Exception:
                continue
            n_s = min(len(rgbs), len(acts) // 2)
            if n_s < 160 or float(rgbs[::8].mean()) < 55.0:
                continue
            a_t = acts[: n_s * 2].reshape(n_s, 2, D_ACT)
            acts_s = np.concatenate([a_t[:, :, :8].max(axis=1), a_t[:, :, 8:].sum(axis=1)], axis=-1)
            for st in (0, 64):
                if st + 61 <= n_s:
                    test_eps_rgb.append(rgbs[st : st + 61])
                    test_eps_act.append(acts_s[st : st + 60])
            if len(test_eps_rgb) >= 6:
                break

    te_rgb = np.stack(test_eps_rgb)  # [N, 61, 256, 256, 3]
    te_act = torch.from_numpy(np.stack(test_eps_act)).to(DEVICE, dtype=torch.float32)
    N_ev = len(te_rgb)
    H_roll = 60

    with torch.no_grad():
        flat = te_rgb.reshape(N_ev * 61, 256, 256, 3)
        chunks = []
        for i in range(0, len(flat), 64):
            xb = torch.from_numpy(flat[i:i+64]).to(DEVICE, dtype=torch.float16).permute(0, 3, 1, 2) / 127.5 - 1.0
            chunks.append(dcae.encode(xb).latent.float())
        X_ev = torch.cat(chunks, dim=0).view(N_ev, 61, 32, 8, 8)

    @torch.no_grad()
    def decode_latents(lat: torch.Tensor) -> np.ndarray:
        imgs = []
        for i in range(0, lat.shape[0], 16):
            rec = dcae.decode(lat[i:i+16].to(DEVICE, dtype=torch.float16)).sample.float().cpu()
            imgs.append(((rec.clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).numpy().astype(np.uint8))
        return np.concatenate(imgs, axis=0)

    @torch.no_grad()
    def open_loop_rollout(use_jepa: bool) -> torch.Tensor:
        torch.manual_seed(123)
        x_0 = X_ev[:, 0]
        x_cur = x_0.clone()
        s_cur = core.enc_vis(x_0)
        mem_list = [s_cur]
        frames = [x_0]
        for t in range(H_roll):
            if use_jepa:
                mem_bank = torch.stack(mem_list[-16:], dim=1)
                s_q = core.ring_buffer(s_cur, mem_bank)
                s_pred = core.pred.forward_dynamics(s_q, te_act[:, t])
                z_cond = s_pred
            else:
                z_cond = null_z.expand(N_ev, -1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_nxt = shader.sample_euler(
                    z_cond=z_cond,
                    x_prev=x_cur,
                    x_anchor=x_0 if use_jepa else None,
                    steps=4,
                    cfg_scale=1.8 if use_jepa else 1.0,
                    null_z_emb=null_z,
                ).float()
            frames.append(x_nxt)
            if use_jepa:
                h_obs = core.enc_vis(x_nxt)
                s_cur = core.state_updater(s_pred, h_obs)
                if (t + 1) % 6 == 0:
                    mem_list.append(h_obs)
            x_cur = x_nxt
        return torch.stack(frames, dim=1)

    roll_on = open_loop_rollout(True)
    roll_off = open_loop_rollout(False)
    gt_imgs_0 = decode_latents(X_ev[0])
    on_imgs_0 = decode_latents(roll_on[0])
    off_imgs_0 = decode_latents(roll_off[0])

    psnr_on_curve, psnr_off_curve = {}, {}
    for t in (1, 5, 10, 20, 30, 45, 60):
        gt_t, on_t, off_t = decode_latents(X_ev[:, t]), decode_latents(roll_on[:, t]), decode_latents(roll_off[:, t])
        psnr_on_curve[str(t)] = round(float(np.mean([psnr_uint8(gt_t[i], on_t[i]) for i in range(N_ev)])), 2)
        psnr_off_curve[str(t)] = round(float(np.mean([psnr_uint8(gt_t[i], off_t[i]) for i in range(N_ev)])), 2)
    print("  [MC v2 60-Frame Open-Loop PSNR]:")
    print("    z_t ON :", psnr_on_curve)
    print("    z_t OFF:", psnr_off_curve)

    # Counterfactual Action Steering from IDENTICAL unseen x_0
    x0_st = X_ev[0:1, 0]
    steer_acts = {
        "Look Left":  torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0, -1.6,  0.0]], device=DEVICE),
        "Look Right": torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0,  1.6,  0.0]], device=DEVICE),
        "Walk Fwd":   torch.tensor([[1, 0, 0, 0, 0, 1, 0, 0,  0.0,  0.0]], device=DEVICE),
        "Look Up":    torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0,  0.0, -1.4]], device=DEVICE),
    }
    steer_imgs, steer_lats = {}, {}
    with torch.no_grad():
        for name, act in steer_acts.items():
            torch.manual_seed(7)
            x_cur = x0_st.clone()
            s_cur = core.enc_vis(x0_st)
            mem_l = [s_cur]
            seq_l = [x0_st]
            for _ in range(12):
                s_q = core.ring_buffer(s_cur, torch.stack(mem_l[-8:], dim=1))
                s_pred = core.pred.forward_dynamics(s_q, act)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    x_nxt = shader.sample_euler(
                        z_cond=s_pred, x_prev=x_cur, x_anchor=x0_st,
                        steps=4, cfg_scale=1.8, null_z_emb=null_z,
                    ).float()
                seq_l.append(x_nxt)
                s_cur = core.state_updater(s_pred, core.enc_vis(x_nxt))
                x_cur = x_nxt
            steer_lats[name] = seq_l[-1].cpu().numpy()
            steer_imgs[name] = decode_latents(torch.cat([seq_l[0], seq_l[4], seq_l[8], seq_l[12]], dim=0))

    lr_l2 = round(float(np.linalg.norm(steer_lats["Look Left"] - steer_lats["Look Right"])), 2)
    fwd_up_l2 = round(float(np.linalg.norm(steer_lats["Walk Fwd"] - steer_lats["Look Up"])), 2)
    lr_px = round(float(np.mean(np.abs(steer_imgs["Look Left"][-1].astype(np.float32) - steer_imgs["Look Right"][-1].astype(np.float32)))), 2)
    print(f"  [MC v2 Action Steering @12f]: L/R latent L2={lr_l2} (pixel diff={lr_px}) | Fwd/Up L2={fwd_up_l2}")

    # B=1 Inference Profile: Eager vs Native CUDA Graph on B300!
    core_bf = core.eval().to(torch.bfloat16)
    sh_bf = shader.eval().to(torch.bfloat16)
    nz_bf = null_z.detach().to(torch.bfloat16)
    x1 = X_ev[0:1, 0].to(torch.bfloat16)
    a1 = te_act[0:1, 0].to(torch.bfloat16)
    mem1 = torch.randn(1, 8, D, device=DEVICE, dtype=torch.bfloat16)
    noise1 = torch.randn_like(x1)
    taus = [torch.full((2,), k * 0.25, device=DEVICE, dtype=torch.bfloat16) for k in range(4)]

    @torch.no_grad()
    def _infer_step():
        h = core_bf.enc_vis(x1)
        s_q = core_bf.ring_buffer(h, mem1)
        s_p = core_bf.pred.forward_dynamics(s_q, a1)
        s = core_bf.state_updater(s_p, h)
        xc = noise1.clone()
        zc = torch.cat([s, nz_bf], dim=0)
        xp = x1.repeat(2, 1, 1, 1)
        for k in range(4):
            vc = sh_bf(xc.repeat(2, 1, 1, 1), taus[k], zc, x_prev=xp, x_anchor=xp)
            xc = xc + 0.25 * (vc[1:2] + 1.8 * (vc[0:1] - vc[1:2]))
        return xc

    eager_ms = _stage_event_time(_infer_step, n_warmup=5, n_iters=30)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            _ = _infer_step()
    torch.cuda.current_stream().wait_stream(stream)
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        _out_cg = _infer_step()
    cg_ms = _stage_event_time(lambda: cg.replay(), n_warmup=5, n_iters=40)
    print(f"  [MC v2 303.9M B=1 4-Step FPS]: Eager {1000/eager_ms:.1f} fps ({eager_ms:.2f} ms) -> CUDA Graph {1000/cg_ms:.1f} fps ({cg_ms:.2f} ms, {eager_ms/cg_ms:.2f}x!)")

    # Save 60-frame MP4 + 2 visual figures + v1-vs-v2 speedrun chart
    mp4_frames = [np.concatenate([gt_imgs_0[t], on_imgs_0[t], off_imgs_0[t]], axis=1) for t in range(H_roll + 1)]
    iio.imwrite(OUT_DIR / "minecraft_v2_60f.mp4", np.stack(mp4_frames), fps=10, codec="libx264")

    fig, axes = plt.subplots(3, 7, figsize=(16, 7), dpi=140)
    ts_show = [0, 5, 10, 20, 30, 45, 60]
    for r, (lbl, arr) in enumerate([("Real Minecraft GT", gt_imgs_0), ("Split-JEPA v2 (z_t ON)", on_imgs_0), ("Memoryless (z_t OFF)", off_imgs_0)]):
        for c, t in enumerate(ts_show):
            axes[r, c].imshow(arr[t])
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(f"t = {t}", fontsize=10, fontweight="bold")
            if c == 0:
                axes[r, c].set_ylabel(lbl, fontsize=9)
                axes[r, c].axis("on")
                axes[r, c].set_xticks([])
                axes[r, c].set_yticks([])
    fig.suptitle("303.9M Split-JEPA Speedrun v2 — Real Minecraft 60-Frame Open-Loop Rollout (Unseen Test Clip)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_minecraft_v2_rollout_strip.png")
    plt.close(fig)

    fig, axes = plt.subplots(4, 4, figsize=(11, 11), dpi=140)
    for r, (nm, imgs) in enumerate(steer_imgs.items()):
        for c, t_lbl in enumerate(["t=0 (same x_0)", "t=4", "t=8", "t=12"]):
            axes[r, c].imshow(imgs[c])
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(t_lbl, fontsize=10, fontweight="bold")
            if c == 0:
                axes[r, c].text(6, 22, nm, color="white", fontsize=9, fontweight="bold", bbox=dict(facecolor="black", alpha=0.65, pad=2))
    fig.suptitle(f"Minecraft Speedrun v2 Action Steering from Identical x_0 (L/R px={lr_px}, L2={lr_l2})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_minecraft_v2_action_steering.png")
    plt.close(fig)

    # Combine exact logged training timings + newly measured eval metrics into minecraft_v2_report.json
    report = {
        "device": torch.cuda.get_device_name(0),
        "n_gpus_used_for_encode": 4,
        "stage1_data": {"decode_s": 108.8, "enc_s": 117.8, "enc_img_per_s": 326.1, "dcae_psnr_db": 25.86, "n_frames": 38400},
        "stage2_core": {
            "core_params": sum(p.numel() for p in core.parameters()),
            "train_s": 129.9,
            "ms_per_step": 185.6,
            "erank_final": 150.7,
            "loss_fwd_final": 0.0042,
            "probes_persistent_50m": {"sin_yaw": -0.0332, "cos_yaw": -0.0218, "cum_pitch": 0.1732, "cum_fwd": 0.5371, "cum_lat": 0.2854, "mean_r2": 0.1881},
            "probes_markov_50m": {"sin_yaw": -0.0298, "cos_yaw": -0.0815, "cum_pitch": 0.0958, "cum_fwd": 0.1101, "cum_lat": -0.0813, "mean_r2": 0.0026},
        },
        "stage3_shader": {
            "shader_params": sum(p.numel() for p in shader.parameters()),
            "dit_train_s": 141.5,
            "dit_frames_seen": 358400,
            "dit_samples_per_s": 2532.9,
            "dit_loss_fm_final": 1.4871,
            "psnr_on_curve": psnr_on_curve,
            "psnr_off_curve": psnr_off_curve,
            "steering_lr_l2": lr_l2,
            "steering_lr_pixel_diff": lr_px,
            "steering_fwd_up_l2": fwd_up_l2,
            "infer_b1_eager_ms": eager_ms,
            "infer_b1_eager_fps": round(1000.0 / eager_ms, 1),
            "infer_b1_cudagraph_ms": cg_ms,
            "infer_b1_cudagraph_fps": round(1000.0 / cg_ms, 1),
            "infer_cudagraph_speedup": round(eager_ms / cg_ms, 2),
        },
        "eval_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "minecraft_v2_report.json").write_text(json.dumps(report, indent=2))
    make_v1_vs_v2_chart(report)
    print(f"\n=== MINECRAFT V2 EVAL COMPLETE in {report['eval_s']}s! ===")


if __name__ == "__main__":
    main()

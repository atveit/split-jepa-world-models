#!/usr/bin/env python3
"""Phase 0 End-to-End Verification Runner on RunPod GPU.

Executes all Gate-0 checks cleanly in ~5-10 minutes on 1x RTX 5090 / 4090:
  1. Hardware & parameter-count verification (50M core + 250M shader = ~301M)
  2. Full CUDA `pytest` Gate-0 suite (SADL, SIGReg, Zero-Leakage, Persistent RAM, picojepa parity)
  3. Download `calvin_debug_dataset.zip` (1.3 GB) + `DC-AE (f32c32)` vs `SD-VAE-ft-mse` + `TAESD`
     reconstruction PSNR, encode/decode throughput (img/s), and side-by-side PNG grid
  4. 1-batch overfit + mini collapse-audit on `calvin_debug` latents comparing:
       (a) Vanilla MSE (no reg)
       (b) LeWM SIGReg + BN
       (c) SIGReg + Exact SADL
  5. PyBullet 360-degree Drawer-Orbit permanence environment smoke test + 8-frame filmstrip PNG

Writes structured report to `artifacts/phase0_report.json` and PNG figures to `artifacts/`.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import sys
import time
import urllib.request
import zipfile
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from split_jepa.encoders import BatchNormProjector, CompactTextEncoder, VisLatentEncoder
from split_jepa.envs.drawer_orbit import DrawerOrbitEnv
from split_jepa.flow_shader import FlowShaderDiT
from split_jepa.intact_core import (
    EpisodicRingBuffer,
    IsomorphicPredictor,
    SplitWorldModelCore,
    SurpriseGatedStateUpdater,
)

ARTIFACTS = pathlib.Path("artifacts")
ARTIFACTS.mkdir(parents=True, exist_ok=True)
DATA_DIR = pathlib.Path("/workspace/data")
DATA_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def psnr_uint8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse <= 1e-10:
        return 99.0
    return 10.0 * math.log10((255.0 ** 2) / mse)


def step1_param_audit() -> Dict[str, int]:
    enc_vis = VisLatentEncoder(in_channels=32, grid_h=8, grid_w=8, patch_size=1, d_model=512, n_layer=8, n_head=8)
    enc_txt = CompactTextEncoder(vocab_size=8192, max_len=64, d_txt=384, d_out=512, n_layer=5, n_head=6)
    bn_proj = BatchNormProjector(d_model=512, d_hidden=1024)
    pred = IsomorphicPredictor(d_model=512, d_action=7, action_horizon=8, n_layer=3, n_head=8)
    upd = SurpriseGatedStateUpdater(d_model=512)
    rb = EpisodicRingBuffer(d_model=512, n_head=8)
    shader = FlowShaderDiT(in_channels=32, grid_h=8, grid_w=8, patch_size=1, d_cond=512, d_model=1024, n_layer=13, n_head=16)

    def cnt(m): return sum(p.numel() for p in m.parameters())
    counts = {
        "enc_vis": cnt(enc_vis),
        "enc_txt": cnt(enc_txt),
        "bn_proj": cnt(bn_proj),
        "intact_pred": cnt(pred),
        "state_updater": cnt(upd),
        "ring_buffer": cnt(rb),
        "stage1_total": cnt(enc_vis) + cnt(enc_txt) + cnt(bn_proj) + cnt(pred) + cnt(upd) + cnt(rb),
        "stage2_shader": cnt(shader),
    }
    counts["full_split_world_model"] = counts["stage1_total"] + counts["stage2_shader"]
    print("[Step 1] Param counts:", json.dumps(counts, indent=2))
    return counts


def step2_pytest() -> Dict[str, object]:
    print("[Step 2] Running CUDA pytest Gate-0 suite...")
    t0 = time.time()
    proc = subprocess.run([sys.executable, "-m", "pytest", "-v", "tests/"], capture_output=True, text=True)
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr)
    return {
        "returncode": proc.returncode,
        "elapsed_s": round(time.time() - t0, 2),
        "summary_tail": proc.stdout.strip().splitlines()[-3:],
    }


def download_calvin_debug() -> pathlib.Path:
    root = DATA_DIR / "calvin_debug_dataset"
    if (root / "training").exists():
        print(f"[Step 3] Reusing existing {root}")
        return root
    zip_path = DATA_DIR / "calvin_debug_dataset.zip"
    url = "http://calvin.cs.uni-freiburg.de/dataset/calvin_debug_dataset.zip"
    if not zip_path.exists():
        print(f"[Step 3] Downloading {url} ...")
        t0 = time.time()
        subprocess.run(["curl", "-L", "--fail", "-o", str(zip_path), url], check=True)
        print(f"  Downloaded {zip_path.stat().st_size / 1e9:.2f} GB in {time.time() - t0:.1f}s")
    print(f"[Step 3] Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)
    return root


def load_calvin_debug_frames(root: pathlib.Path, max_frames: int = 512):
    train_dir = root / "training"
    files = sorted(train_dir.glob("episode_*.npz"))[:max_frames]
    rgbs, acts, scenes = [], [], []
    for f in files:
        d = np.load(f)
        rgbs.append(d["rgb_static"])
        acts.append(d["rel_actions"].astype(np.float32))
        scenes.append(d["scene_obs"].astype(np.float32))
    lang_path = train_dir / "lang_annotations" / "auto_lang_ann.npy"
    lang_texts: List[str] = []
    if lang_path.exists():
        ann = np.load(lang_path, allow_pickle=True).item()
        lang_texts = list(ann.get("language", {}).get("ann", []))
    return np.stack(rgbs), np.stack(acts), np.stack(scenes), lang_texts


def step3_autoencoder_shootout(rgbs: np.ndarray) -> tuple[dict, torch.Tensor]:
    """Compare DC-AE (f32c32 @ 256x256) vs SD-VAE-ft-mse + TAESD (@ 200x200 / 256x256)."""
    from diffusers import AutoencoderDC, AutoencoderKL, AutoencoderTiny

    print(f"[Step 3] Running Autoencoder shootout on {len(rgbs)} CALVIN frames on {DEVICE}...")
    # Prepare 256x256 tensor in [-1, 1]
    x_200 = torch.from_numpy(rgbs).permute(0, 3, 1, 2).float() / 127.5 - 1.0  # [N, 3, 200, 200]
    x_256 = F.interpolate(x_200, size=(256, 256), mode="bilinear", align_corners=False)

    results = {}
    dcae_latents_all = None

    # 1. DC-AE (mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers)
    print("  Loading DC-AE f32c32...")
    dcae = AutoencoderDC.from_pretrained(
        "mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers", torch_dtype=torch.float16
    ).to(DEVICE).eval()
    torch.cuda.synchronize()
    t0 = time.time()
    lat_chunks = []
    with torch.no_grad():
        for i in range(0, len(x_256), 64):
            xb = x_256[i : i + 64].to(DEVICE, dtype=torch.float16)
            lat = dcae.encode(xb).latent
            lat_chunks.append(lat.cpu())
    torch.cuda.synchronize()
    enc_t = time.time() - t0
    dcae_latents_all = torch.cat(lat_chunks, dim=0)  # [N, 32, 8, 8] fp16

    # Decode first 16 frames for PSNR & visual comparison
    t0 = time.time()
    with torch.no_grad():
        rec_dcae = dcae.decode(dcae_latents_all[:16].to(DEVICE)).sample.float().cpu()
    torch.cuda.synchronize()
    dec_t = time.time() - t0
    rec_dcae_u8 = ((rec_dcae.clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).numpy().astype(np.uint8)
    gt_256_u8 = ((x_256[:16].clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).numpy().astype(np.uint8)
    psnr_dcae = float(np.mean([psnr_uint8(gt_256_u8[i], rec_dcae_u8[i]) for i in range(16)]))
    bytes_dcae = int(dcae_latents_all[0].numel() * 2)
    results["dc_ae_f32c32_256"] = {
        "latent_shape": list(dcae_latents_all.shape[1:]),
        "bytes_per_frame_fp16": bytes_dcae,
        "calvin_1.8M_gb": round(bytes_dcae * 1.8e6 / 1e9, 2),
        "encode_img_per_s": round(len(x_256) / enc_t, 1),
        "decode_ms_per_frame": round(dec_t * 1000.0 / 16.0, 2),
        "psnr_db": round(psnr_dcae, 2),
    }
    del dcae
    torch.cuda.empty_cache()

    # 2. SD-VAE-ft-mse encode + SD-VAE decode AND TAESD decode (at 256x256)
    print("  Loading SD-VAE-ft-mse + TAESD...")
    sdvae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-vae-ft-mse", torch_dtype=torch.float16
    ).to(DEVICE).eval()
    taesd = AutoencoderTiny.from_pretrained(
        "madebyollin/taesd", torch_dtype=torch.float16
    ).to(DEVICE).eval()

    torch.cuda.synchronize()
    t0 = time.time()
    sd_chunks = []
    with torch.no_grad():
        for i in range(0, len(x_256), 64):
            xb = x_256[i : i + 64].to(DEVICE, dtype=torch.float16)
            lat = sdvae.encode(xb).latent_dist.mean * sdvae.config.scaling_factor
            sd_chunks.append(lat.cpu())
    torch.cuda.synchronize()
    enc_sd_t = time.time() - t0
    sd_latents = torch.cat(sd_chunks, dim=0)  # [N, 4, 32, 32]

    t0 = time.time()
    with torch.no_grad():
        rec_sd = sdvae.decode(sd_latents[:16].to(DEVICE) / sdvae.config.scaling_factor).sample.float().cpu()
    torch.cuda.synchronize()
    dec_sd_t = time.time() - t0
    rec_sd_u8 = ((rec_sd.clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).numpy().astype(np.uint8)
    psnr_sd = float(np.mean([psnr_uint8(gt_256_u8[i], rec_sd_u8[i]) for i in range(16)]))

    t0 = time.time()
    with torch.no_grad():
        rec_taesd = taesd.decode(sd_latents[:16].to(DEVICE)).sample.float().cpu()
    torch.cuda.synchronize()
    dec_tae_t = time.time() - t0
    rec_tae_u8 = ((rec_taesd.clamp(-1, 1) + 1.0) * 127.5).permute(0, 2, 3, 1).numpy().astype(np.uint8)
    psnr_tae = float(np.mean([psnr_uint8(gt_256_u8[i], rec_tae_u8[i]) for i in range(16)]))

    bytes_sd = int(sd_latents[0].numel() * 2)
    results["sd_vae_ft_mse_256"] = {
        "latent_shape": list(sd_latents.shape[1:]),
        "bytes_per_frame_fp16": bytes_sd,
        "calvin_1.8M_gb": round(bytes_sd * 1.8e6 / 1e9, 2),
        "encode_img_per_s": round(len(x_256) / enc_sd_t, 1),
        "decode_ms_per_frame": round(dec_sd_t * 1000.0 / 16.0, 2),
        "psnr_db": round(psnr_sd, 2),
    }
    results["sd_vae_enc_taesd_dec_256"] = {
        "latent_shape": list(sd_latents.shape[1:]),
        "decode_ms_per_frame": round(dec_tae_t * 1000.0 / 16.0, 2),
        "psnr_db": round(psnr_tae, 2),
    }
    del sdvae, taesd
    torch.cuda.empty_cache()

    # Save visual comparison grid (4 frames x 4 columns: GT, DC-AE, SD-VAE, SD-VAE+TAESD)
    fig, axes = plt.subplots(4, 4, figsize=(12, 12), dpi=150)
    titles = [
        "Ground Truth (256²)",
        f"DC-AE f32c32 ({psnr_dcae:.1f} dB, 64 tok)",
        f"SD-VAE-ft-mse ({psnr_sd:.1f} dB, 1024 tok)",
        f"SD-VAE + TAESD ({psnr_tae:.1f} dB)",
    ]
    for r, idx in enumerate([0, 4, 8, 12]):
        imgs = [gt_256_u8[idx], rec_dcae_u8[idx], rec_sd_u8[idx], rec_tae_u8[idx]]
        for c in range(4):
            axes[r, c].imshow(imgs[c])
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=10)
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "phase0_autoencoder_shootout.png", bbox_inches="tight")
    plt.close(fig)

    print("[Step 3] Autoencoder results:", json.dumps(results, indent=2))
    return results, dcae_latents_all


def step4_collapse_smoke_audit(latents: torch.Tensor, actions: np.ndarray) -> Dict[str, dict]:
    """Mini collapse & non-collapse audit on real CALVIN debug DC-AE latents (3 regimes)."""
    print("[Step 4] Running mini collapse & 50M smoke audit on real CALVIN DC-AE latents...")
    # Pin entire debug latent tensor in VRAM
    X = latents.to(DEVICE, dtype=torch.float32)  # [N, 32, 8, 8]
    A = torch.from_numpy(actions).to(DEVICE, dtype=torch.float32)  # [N, 7]
    N = X.shape[0]
    K = 2  # x_t, x_{t+1}, x_{t+2}

    summary = {}
    for mode in ("none", "sigreg", "sadl"):
        torch.manual_seed(42)
        enc_vis = VisLatentEncoder(in_channels=32, grid_h=8, grid_w=8, patch_size=1, d_model=512, n_layer=8, n_head=8)
        enc_txt = CompactTextEncoder(vocab_size=8192, max_len=64, d_txt=384, d_out=512, n_layer=5, n_head=6)
        bn_proj = BatchNormProjector(d_model=512, d_hidden=1024)
        pred = IsomorphicPredictor(d_model=512, d_action=7, action_horizon=1, n_layer=3, n_head=8)
        upd = SurpriseGatedStateUpdater(d_model=512)
        core = SplitWorldModelCore(
            enc_vis, enc_txt, bn_proj, pred, state_updater=upd, reg_mode=mode
        ).to(DEVICE)

        opt = torch.optim.AdamW(core.parameters(), lr=3e-4, weight_decay=1e-2)
        B = 128
        history = []
        torch.cuda.reset_peak_memory_stats(DEVICE)
        t0 = time.time()
        steps = 80
        for step in range(1, steps + 1):
            idx = torch.randint(1, N - K - 16, (B,), device=DEVICE)
            x_seq = torch.stack([X[idx + k] for k in range(K + 1)], dim=1)
            a_seq = torch.stack([A[idx + k] for k in range(K)], dim=1)
            a_prev = A[idx - 1]
            goal_off = torch.randint(4, 16, (B,), device=DEVICE)
            x_goal = X[idx + goal_off]
            txt = torch.randint(1, 512, (B, 12), device=DEVICE)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss, m = core.training_step(
                    {"x_seq": x_seq, "a_seq": a_seq, "a_prev": a_prev, "x_goal": x_goal, "txt": txt},
                    train_shader=False,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
            opt.step()
            if step in (1, 20, 40, 80):
                history.append({"step": step, **m})

        torch.cuda.synchronize()
        elapsed = time.time() - t0
        peak_gb = torch.cuda.max_memory_allocated(DEVICE) / 1e9
        summary[mode] = {
            "steps": steps,
            "batch_size": B,
            "elapsed_s": round(elapsed, 2),
            "steps_per_s": round(steps / elapsed, 2),
            "peak_vram_gb": round(peak_gb, 2),
            "step1": history[0],
            "step80": history[-1],
        }
        print(
            f"  mode={mode:6s} | {steps/elapsed:.1f} step/s | peak={peak_gb:.2f} GB | "
            f"erank_vis: {history[0]['erank_vis']:.1f}->{history[-1]['erank_vis']:.1f} | "
            f"erank_txt: {history[0]['erank_txt']:.1f}->{history[-1]['erank_txt']:.1f} | "
            f"loss_fwd: {history[-1]['loss_fwd']:.4f}"
        )
        del core, opt
        torch.cuda.empty_cache()

    return summary


def step5_drawer_orbit_smoke() -> Dict[str, object]:
    print("[Step 5] Testing PyBullet 360-degree Drawer-Orbit permanence environment...")
    env = DrawerOrbitEnv(image_size=256, seed=0)
    t0 = time.time()
    traj = env.run_canonical_permanence_episode(color_name="red", spin_steps=36)
    elapsed = time.time() - t0
    env.close()

    # Save 8-frame canonical permanence filmstrip
    pick = [0, 7, 17, 26, 35, 44, 53, len(traj) - 1]
    labels = ["t=0 Push", "t=7 In Drawer", "t=17 Closed", "t=26 Spin 90°", "t=35 Spin 180°", "t=44 Spin 270°", "t=53 Return", "t=63 Reopened"]
    fig, axes = plt.subplots(1, 8, figsize=(20, 2.8), dpi=140)
    for ax, idx, lbl in zip(axes, pick, labels):
        ax.imshow(traj[idx].rgb)
        ax.set_title(lbl, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "phase0_drawer_orbit_filmstrip.png", bbox_inches="tight")
    plt.close(fig)

    res = {
        "n_steps": len(traj),
        "render_fps_single_core": round(len(traj) / elapsed, 1),
        "in_drawer_start": float(traj[0].state_gt[4]),
        "in_drawer_end": float(traj[-1].state_gt[4]),
        "drawer_closed_min": round(float(min(s.state_gt[0] for s in traj)), 3),
        "drawer_reopen_end": round(float(traj[-1].state_gt[0]), 3),
    }
    print("[Step 5] DrawerOrbit results:", json.dumps(res, indent=2))
    return res


def main():
    report = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
    }
    print(f"=== Phase 0 RunPod Gate on {report['device']} (torch {report['torch_version']}) ===")
    report["params"] = step1_param_audit()
    report["pytest"] = step2_pytest()
    if report["pytest"]["returncode"] != 0:
        (ARTIFACTS / "phase0_report.json").write_text(json.dumps(report, indent=2))
        sys.exit(1)

    calvin_root = download_calvin_debug()
    rgbs, acts, scenes, langs = load_calvin_debug_frames(calvin_root, max_frames=512)
    report["calvin_debug"] = {
        "frames_loaded": int(len(rgbs)),
        "rgb_shape": list(rgbs.shape[1:]),
        "action_shape": list(acts.shape[1:]),
        "scene_obs_shape": list(scenes.shape[1:]),
        "lang_annotations_count": len(langs),
        "sample_lang": langs[:3],
    }

    ae_res, dcae_latents = step3_autoencoder_shootout(rgbs)
    report["autoencoder_shootout"] = ae_res
    report["collapse_smoke_audit"] = step4_collapse_smoke_audit(dcae_latents, acts)
    report["drawer_orbit_smoke"] = step5_drawer_orbit_smoke()

    out_path = ARTIFACTS / "phase0_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"=== PHASE 0 COMPLETE! Saved {out_path} ===")


if __name__ == "__main__":
    main()

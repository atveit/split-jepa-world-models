"""Hardware GPU Profiler across all 4 Split-JEPA Claims on B300 (sm_103a).

Uses hardware `torch.cuda.Event(enable_timing=True)` stream timers (immune to
PyTorch 2.9.1+cu128 CUPTI_ERROR_INVALID_DEVICE on bleeding-edge Blackwell Ultra sm_103a)
paired with CPU-side `torch.profiler` dispatch accounting and CUDA Graph capture tests.

Profiles 1 short deterministic run per Claim (~45-60s total on 1x B300):
  1. Claim 1 (Minecraft Core Scaling 15M -> 50M -> 150M -> 300M):
     - Exact hardware GPU ms/step across scales + batch-size roofline (B=16 vs B=64 vs B=128)
     - Fine-grained stage anatomy: enc_vis, ring_buffer+pred+updater (T=15 loop),
       bn_proj, sigreg_epps_pulley, sadl_fp32_logdet_cca, backward, optimizer
     - Exact CPU-dispatch overhead vs GPU active compute + top CPU/ATen ops
  2. Claim 3A (303.9M Neural Minecraft: 52.4M Core + 251.5M FlowShaderDiT):
     - DiT training stage anatomy (patch_embed, 13x AdaLN-Zero blocks, unpatch+loss, bwd, opt)
     - Real-time B=1 inference anatomy (Core 1-step vs 4-step Euler Batched-CFG DiT)
     - Eager vs CUDA Graph capture speedup on B=1 4-step Euler DiT!
  3. Claims 2 & 4 (CALVIN Multimodal Joint Core + 4-Slot Zero-Search vs CEM 30x128):
     - Stage anatomy (enc_vis, enc_txt, fwd_dynamics, intent_to_action, sadl+sigreg, bwd, opt)
     - Planning latency: 4-slot Zero-Search vs LeWM-style CEM (30 iters x 128 samples)
  4. Claim 3B (27M Split Text-JEPA + Block-Diffusion vs 27M AR GPT):
     - Stage anatomy (chunk_enc, sadl+sigreg, jepa_causal_core, bd_decoder, bwd, opt) vs AR GPT
     - B=1 32-token generation throughput (tok/s): AR GPT vs Block-Diffusion parallel unmasking

Outputs (artifacts/profiling/):
  - b300_4claims_profile.json
  - fig_b300_cupti_4claims.png
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.split_jepa.encoders import BatchNormProjector, CompactTextEncoder, VisLatentEncoder
from src.split_jepa.flow_shader import FlowShaderDiT
from src.split_jepa.intact_core import (
    EpisodicRingBuffer,
    IsomorphicPredictor,
    SplitWorldModelCore,
    SurpriseGatedStateUpdater,
    damp_grad,
)
from scripts.claim3b_text_jepa_vs_ar_runpod import (
    CausalGPTBaseline,
    CHUNK_N,
    MASK_ID,
    SEQ_LEN,
    SplitTextJEPABlockDiffusion,
    VOCAB_SIZE,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = pathlib.Path("artifacts/profiling")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _gpu_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class StageTimer:
    """Hardware CUDA Event + CPU wall timer for zero-CUPTI stage anatomy."""

    def __init__(self):
        self.events: Dict[str, List[Tuple[torch.cuda.Event, torch.cuda.Event, float]]] = {}

    def record(self, name: str):
        return _StageCtx(self, name)

    def summarize(self, n_steps: int) -> Dict[str, Dict[str, float]]:
        _gpu_sync()
        out: Dict[str, Dict[str, float]] = {}
        total_gpu = 0.0
        for name, pairs in self.events.items():
            gpu_ms = sum(s.elapsed_time(e) for s, e, _ in pairs) / n_steps
            cpu_ms = sum(c for _, _, c in pairs) / n_steps
            total_gpu += gpu_ms
            out[name] = {
                "gpu_ms_per_step": round(gpu_ms, 4),
                "cpu_dispatch_ms_per_step": round(cpu_ms, 4),
                "calls_per_step": round(len(pairs) / n_steps, 2),
            }
        for name in out:
            out[name]["pct_gpu"] = round(
                100.0 * out[name]["gpu_ms_per_step"] / max(total_gpu, 1e-9), 2
            )
        return out


class _StageCtx:
    def __init__(self, timer: StageTimer, name: str):
        self.timer = timer
        self.name = name

    def __enter__(self):
        self.s = torch.cuda.Event(enable_timing=True)
        self.e = torch.cuda.Event(enable_timing=True)
        self.t0 = time.perf_counter()
        self.s.record()
        return self

    def __exit__(self, *args):
        self.e.record()
        dt_cpu = (time.perf_counter() - self.t0) * 1000.0
        self.timer.events.setdefault(self.name, []).append((self.s, self.e, dt_cpu))


def _time_fn_cuda(fn: Callable, n_warmup: int = 3, n_iters: int = 10) -> Dict[str, float]:
    torch.cuda.reset_peak_memory_stats()
    for _ in range(n_warmup):
        fn()
    _gpu_sync()
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    ev_s.record()
    for _ in range(n_iters):
        fn()
    ev_e.record()
    _gpu_sync()
    wall_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    gpu_ms = ev_s.elapsed_time(ev_e) / n_iters
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return {
        "wall_ms_per_step": round(wall_ms, 4),
        "gpu_stream_ms_per_step": round(gpu_ms, 4),
        "peak_vram_mb": round(peak_mb, 1),
    }


def _top_aten_ops(fn: Callable, n_steps: int = 3, top_k: int = 12) -> List[Dict[str, Any]]:
    """CPU-side ATen dispatch & self-time table (identifies Python/kernel-launch bottlenecks)."""
    for _ in range(2):
        fn()
    _gpu_sync()
    with profile(activities=[ProfilerActivity.CPU], record_shapes=False) as prof:
        for _ in range(n_steps):
            fn()
            _gpu_sync()
    rows = []
    for evt in prof.key_averages():
        if evt.key.startswith("ProfilerStep") or evt.key.startswith("cudaDeviceSynchronize"):
            continue
        rows.append({
            "op": evt.key[:72],
            "self_cpu_ms_per_step": round(evt.self_cpu_time_total / 1000.0 / n_steps, 4),
            "calls_per_step": round(evt.count / n_steps, 1),
        })
    rows.sort(key=lambda r: r["self_cpu_ms_per_step"], reverse=True)
    return rows[:top_k]


def _build_mc_core(d_model: int, enc_l: int, pred_l: int, n_head: int, d_action: int = 10) -> SplitWorldModelCore:
    enc_vis = VisLatentEncoder(
        in_channels=32, grid_h=8, grid_w=8, patch_size=1,
        d_model=d_model, n_layer=enc_l, n_head=n_head,
    )
    enc_txt = CompactTextEncoder(
        vocab_size=256, max_len=32, d_txt=256, d_out=d_model, n_layer=2, n_head=4,
    )
    bn_proj = BatchNormProjector(d_model=d_model, d_hidden=d_model * 2)
    pred = IsomorphicPredictor(d_model=d_model, d_action=d_action, n_layer=pred_l, n_head=n_head)
    updater = SurpriseGatedStateUpdater(d_model=d_model)
    ring_buf = EpisodicRingBuffer(d_model=d_model, n_head=n_head)
    return SplitWorldModelCore(
        enc_vis=enc_vis, enc_txt=enc_txt, bn_proj=bn_proj, pred=pred,
        state_updater=updater, ring_buffer=ring_buf, reg_mode="sadl",
    ).to(DEVICE)


# ============================================================================
# CLAIM 1: Minecraft Core Scaling (15M -> 300M) + Batch Roofline + Stage Anatomy
# ============================================================================
def profile_claim1() -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("[PROFILE 1/4] Claim 1 — Split-JEPA Core Scaling (15M->300M) & Roofline")
    print("=" * 72)
    T = 16

    def make_step(core: SplitWorldModelCore, opt, x_seq, a_seq, timer: StageTimer | None = None):
        B = x_seq.shape[0]
        def step():
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if timer is not None:
                    with timer.record("1_enc_vis"):
                        h_all = core.enc_vis(x_seq.reshape(B * T, 32, 8, 8)).reshape(B, T, -1)
                    s = h_all[:, 0]
                    mem_bank = h_all[:, :4].detach()
                    s_preds, s_tgts = [], []
                    with timer.record("2_recurrent_pred_ram_T15"):
                        for t in range(T - 1):
                            s_ctx = core.ring_buffer(s, mem_bank)
                            h_hat = core.pred.forward_dynamics(s_ctx, a_seq[:, t])
                            s_preds.append(h_hat)
                            s_tgts.append(h_all[:, t + 1].detach())
                            s = core.state_updater(h_hat, h_all[:, t + 1])
                    loss_fwd = F.mse_loss(torch.stack(s_preds, dim=1), torch.stack(s_tgts, dim=1))
                    H_flat = h_all.reshape(B * T, -1)
                    with timer.record("3_bn_proj_sigreg"):
                        Z_flat = core.bn_proj(H_flat)
                        loss_sr, q_reg = core.sigreg(Z_flat)
                    with timer.record("4_sadl_fp32_logdet_cca"):
                        loss_sd, _ = core.sadl(H_flat, Z_flat, q_reg)
                    loss = loss_fwd + 0.015 * loss_sr + 0.01 * loss_sd
                else:
                    h_all = core.enc_vis(x_seq.reshape(B * T, 32, 8, 8)).reshape(B, T, -1)
                    s = h_all[:, 0]
                    mem_bank = h_all[:, :4].detach()
                    s_preds, s_tgts = [], []
                    for t in range(T - 1):
                        s_ctx = core.ring_buffer(s, mem_bank)
                        h_hat = core.pred.forward_dynamics(s_ctx, a_seq[:, t])
                        s_preds.append(h_hat)
                        s_tgts.append(h_all[:, t + 1].detach())
                        s = core.state_updater(h_hat, h_all[:, t + 1])
                    loss_fwd = F.mse_loss(torch.stack(s_preds, dim=1), torch.stack(s_tgts, dim=1))
                    H_flat = h_all.reshape(B * T, -1)
                    Z_flat = core.bn_proj(H_flat)
                    loss_sr, q_reg = core.sigreg(Z_flat)
                    loss_sd, _ = core.sadl(H_flat, Z_flat, q_reg)
                    loss = loss_fwd + 0.015 * loss_sr + 0.01 * loss_sd

            if timer is not None:
                with timer.record("5_backward"):
                    loss.backward()
                with timer.record("6_optimizer_adamw"):
                    opt.step()
            else:
                loss.backward()
                opt.step()
        return step

    # 1a. Scale sweep at B=16, T=16
    x16 = torch.randn(16, T, 32, 8, 8, device=DEVICE)
    a16 = torch.randn(16, T, 10, device=DEVICE)
    scales_cfg = [
        ("15M", 320, 6, 2, 8),
        ("50M", 512, 10, 3, 8),
        ("150M", 768, 12, 4, 12),
        ("300M", 1024, 16, 4, 16),
    ]
    scaling_bench = {}
    for label, d, el, pl, nh in scales_cfg:
        core = _build_mc_core(d, el, pl, nh)
        n_params = sum(p.numel() for p in core.parameters())
        opt = torch.optim.AdamW(core.parameters(), lr=3e-4, fused=True)
        res = _time_fn_cuda(make_step(core, opt, x16, a16), n_warmup=3, n_iters=10)
        res["params_m"] = round(n_params / 1e6, 2)
        res["frames_per_sec"] = round(16 * T * 1000.0 / res["wall_ms_per_step"], 1)
        scaling_bench[label] = res
        print(f"  Scale {label:4s} ({res['params_m']:6.2f}M): {res['wall_ms_per_step']:6.2f} ms/step | "
              f"{res['frames_per_sec']:7.0f} frames/s | VRAM {res['peak_vram_mb']:6.1f} MB")
        del core, opt
        torch.cuda.empty_cache()

    # 1b. Detailed Stage Anatomy + Batch-Size Roofline on 50M Core (B=16 vs 64 vs 128)
    core50 = _build_mc_core(512, 10, 3, 8)
    opt50 = torch.optim.AdamW(core50.parameters(), lr=3e-4, fused=True)
    timer = StageTimer()
    step_t = make_step(core50, opt50, x16, a16, timer=None)
    for _ in range(3):
        step_t()
    _gpu_sync()

    step_prof = make_step(core50, opt50, x16, a16, timer=timer)
    n_active = 8
    for _ in range(n_active):
        step_prof()
    stages = timer.summarize(n_active)
    top_ops = _top_aten_ops(step_t, n_steps=3, top_k=10)

    print("  50M Core Stage Anatomy (B=16, T=16):")
    for k, v in stages.items():
        print(f"    {k:26s}: GPU {v['gpu_ms_per_step']:6.2f} ms ({v['pct_gpu']:5.1f}%) | CPU dispatch {v['cpu_dispatch_ms_per_step']:5.2f} ms")

    # Batch-size roofline on B300 (showing massive HBM3e & TensorCore headroom!)
    batch_roofline = {}
    for B_test in (16, 64, 128):
        xb = torch.randn(B_test, T, 32, 8, 8, device=DEVICE)
        ab = torch.randn(B_test, T, 10, device=DEVICE)
        res_b = _time_fn_cuda(make_step(core50, opt50, xb, ab), n_warmup=2, n_iters=6)
        res_b["frames_per_sec"] = round(B_test * T * 1000.0 / res_b["wall_ms_per_step"], 1)
        batch_roofline[f"B={B_test}"] = res_b
        print(f"  50M Batch Roofline B={B_test:3d}: {res_b['wall_ms_per_step']:6.2f} ms/step | "
              f"{res_b['frames_per_sec']:8.0f} frames/s | VRAM {res_b['peak_vram_mb']:7.1f} MB")
        del xb, ab
        torch.cuda.empty_cache()

    del core50, opt50
    torch.cuda.empty_cache()
    return {
        "scaling_bench": scaling_bench,
        "core50m_stages_b16": stages,
        "core50m_top_aten_ops": top_ops,
        "core50m_batch_roofline": batch_roofline,
    }


# ============================================================================
# CLAIM 3A: 303.9M Neural Minecraft (251.5M FlowShaderDiT Train + B=1 CUDA Graph)
# ============================================================================
def profile_claim3a() -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("[PROFILE 2/4] Claim 3A — 251.5M FlowShaderDiT (Train & B=1 CUDA Graph)")
    print("=" * 72)
    shader = FlowShaderDiT(
        in_channels=32, grid_h=8, grid_w=8, patch_size=1, d_cond=512, d_model=1024, n_layer=13, n_head=16
    ).to(DEVICE)
    n_params = sum(p.numel() for p in shader.parameters())
    opt = torch.optim.AdamW(shader.parameters(), lr=3e-4, fused=True)

    # 2a. Training step anatomy at B=32 + B=128 roofline
    B = 32
    x_tgt = torch.randn(B, 32, 8, 8, device=DEVICE)
    x_prev = torch.randn(B, 32, 8, 8, device=DEVICE)
    x_anc = torch.randn(B, 32, 8, 8, device=DEVICE)
    z_cond = torch.randn(B, 512, device=DEVICE)

    def dit_step(xb, xp, xa, zc, timer: StageTimer | None = None):
        B_cur = xb.shape[0]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tau = torch.rand(B_cur, device=DEVICE)
            eps = torch.randn_like(xb)
            x_tau = (1.0 - tau.view(B_cur, 1, 1, 1)) * eps + tau.view(B_cur, 1, 1, 1) * xb
            v_tgt = xb - eps
            if timer is not None:
                with timer.record("1_dit_forward_13L"):
                    v_pred = shader(x_tau, tau, zc, x_prev=xp, x_anchor=xa)
                with timer.record("2_flow_mse_loss"):
                    loss = F.mse_loss(v_pred, v_tgt)
            else:
                v_pred = shader(x_tau, tau, zc, x_prev=xp, x_anchor=xa)
                loss = F.mse_loss(v_pred, v_tgt)
        if timer is not None:
            with timer.record("3_dit_backward"):
                loss.backward()
            with timer.record("4_dit_optimizer_adamw"):
                opt.step()
        else:
            loss.backward()
            opt.step()

    train_b32 = _time_fn_cuda(lambda: dit_step(x_tgt, x_prev, x_anc, z_cond), n_warmup=3, n_iters=12)
    train_b32["samples_per_sec"] = round(32 * 1000.0 / train_b32["wall_ms_per_step"], 1)

    timer = StageTimer()
    for _ in range(8):
        dit_step(x_tgt, x_prev, x_anc, z_cond, timer=timer)
    stages = timer.summarize(8)
    print("  251.5M DiT Train Stage Anatomy (B=32):")
    for k, v in stages.items():
        print(f"    {k:26s}: GPU {v['gpu_ms_per_step']:6.2f} ms ({v['pct_gpu']:5.1f}%)")

    # Roofline B=128 & B=256 on B300 HBM3e
    dit_roofline = {"B=32": train_b32}
    for B_test in (128, 256):
        xb = torch.randn(B_test, 32, 8, 8, device=DEVICE)
        xp = torch.randn(B_test, 32, 8, 8, device=DEVICE)
        xa = torch.randn(B_test, 32, 8, 8, device=DEVICE)
        zc = torch.randn(B_test, 512, device=DEVICE)
        rb = _time_fn_cuda(lambda: dit_step(xb, xp, xa, zc), n_warmup=2, n_iters=8)
        rb["samples_per_sec"] = round(B_test * 1000.0 / rb["wall_ms_per_step"], 1)
        dit_roofline[f"B={B_test}"] = rb
        print(f"  251.5M DiT Roofline B={B_test:3d}: {rb['wall_ms_per_step']:6.2f} ms/step | "
              f"{rb['samples_per_sec']:7.0f} samples/s | VRAM {rb['peak_vram_mb']:7.1f} MB")
        del xb, xp, xa, zc
        torch.cuda.empty_cache()

    # 2b. Real-Time B=1 Inference: Eager vs Native CUDA Graph Capture (works on sm_103a!)
    core50 = _build_mc_core(512, 10, 3, 8).eval().to(torch.bfloat16)
    shader_eval = shader.eval().to(torch.bfloat16)
    x1 = torch.randn(1, 32, 8, 8, device=DEVICE, dtype=torch.bfloat16)
    a1 = torch.randn(1, 10, device=DEVICE, dtype=torch.bfloat16)
    null_z = torch.zeros(1, 512, device=DEVICE, dtype=torch.bfloat16)
    mem1 = torch.randn(1, 8, 512, device=DEVICE, dtype=torch.bfloat16)
    noise1 = torch.randn(1, 32, 8, 8, device=DEVICE, dtype=torch.bfloat16)
    taus = [torch.full((2,), k * 0.25, device=DEVICE, dtype=torch.bfloat16) for k in range(4)]

    @torch.no_grad()
    def infer_eager(timer_i: StageTimer | None = None):
        if timer_i is not None:
            with timer_i.record("1_core50m_1step"):
                h = core50.enc_vis(x1)
                s_ctx = core50.ring_buffer(h, mem1)
                h_hat = core50.pred.forward_dynamics(s_ctx, a1)
                s = core50.state_updater(h_hat, h)
            with timer_i.record("2_dit250m_4step_cfg"):
                x_cur = noise1.clone()
                z_cat = torch.cat([s, null_z], dim=0)
                xp_cat = x1.repeat(2, 1, 1, 1)
                for k in range(4):
                    v_cat = shader_eval(x_cur.repeat(2, 1, 1, 1), taus[k], z_cat, x_prev=xp_cat, x_anchor=xp_cat)
                    x_cur = x_cur + 0.25 * (v_cat[1:2] + 1.8 * (v_cat[0:1] - v_cat[1:2]))
        else:
            h = core50.enc_vis(x1)
            s_ctx = core50.ring_buffer(h, mem1)
            h_hat = core50.pred.forward_dynamics(s_ctx, a1)
            s = core50.state_updater(h_hat, h)
            x_cur = noise1.clone()
            z_cat = torch.cat([s, null_z], dim=0)
            xp_cat = x1.repeat(2, 1, 1, 1)
            for k in range(4):
                v_cat = shader_eval(x_cur.repeat(2, 1, 1, 1), taus[k], z_cat, x_prev=xp_cat, x_anchor=xp_cat)
                x_cur = x_cur + 0.25 * (v_cat[1:2] + 1.8 * (v_cat[0:1] - v_cat[1:2]))
        return x_cur

    infer_eager_t = _time_fn_cuda(lambda: infer_eager(None), n_warmup=5, n_iters=30)
    ti = StageTimer()
    for _ in range(15):
        infer_eager(ti)
    infer_stages = ti.summarize(15)

    # Capture entire 303.9M B=1 frame step in a single NVIDIA CUDA Graph!
    s_stream = torch.cuda.Stream()
    s_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_stream):
        for _ in range(3):
            _ = infer_eager(None)
    torch.cuda.current_stream().wait_stream(s_stream)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_out = infer_eager(None)
    infer_graph_t = _time_fn_cuda(lambda: g.replay(), n_warmup=5, n_iters=40)

    fps_eager = round(1000.0 / infer_eager_t["wall_ms_per_step"], 1)
    fps_graph = round(1000.0 / infer_graph_t["wall_ms_per_step"], 1)
    print(f"  303.9M B=1 4-Step Infer: Eager {infer_eager_t['wall_ms_per_step']:.2f} ms ({fps_eager} fps) -> "
          f"CUDA Graph {infer_graph_t['wall_ms_per_step']:.2f} ms ({fps_graph} fps, "
          f"{infer_eager_t['wall_ms_per_step']/max(infer_graph_t['wall_ms_per_step'],1e-6):.2f}x faster!)")

    del shader, shader_eval, core50, opt, g
    torch.cuda.empty_cache()
    return {
        "dit_params_m": round(n_params / 1e6, 2),
        "dit_train_stages_b32": stages,
        "dit_train_roofline": dit_roofline,
        "infer_b1_stages": infer_stages,
        "infer_b1_eager": {**infer_eager_t, "fps": fps_eager},
        "infer_b1_cudagraph": {**infer_graph_t, "fps": fps_graph},
        "infer_cudagraph_speedup": round(
            infer_eager_t["wall_ms_per_step"] / max(infer_graph_t["wall_ms_per_step"], 1e-6), 2
        ),
    }


# ============================================================================
# CLAIMS 2 & 4: CALVIN Multimodal Joint Core + 4-Slot Zero-Search vs CEM 30x128
# ============================================================================
def profile_claim2_4() -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("[PROFILE 3/4] Claims 2 & 4 — CALVIN Multimodal Core + 4-Slot vs CEM 30x128")
    print("=" * 72)
    core = SplitWorldModelCore(
        enc_vis=VisLatentEncoder(in_channels=32, grid_h=8, grid_w=8, patch_size=1, d_model=512, n_layer=8, n_head=8),
        enc_txt=CompactTextEncoder(vocab_size=256, max_len=32, d_txt=384, d_out=512, n_layer=4, n_head=6),
        bn_proj=BatchNormProjector(d_model=512, d_hidden=1024),
        pred=IsomorphicPredictor(d_model=512, d_action=7, n_layer=3, n_head=8),
        state_updater=SurpriseGatedStateUpdater(d_model=512),
        ring_buffer=EpisodicRingBuffer(d_model=512, n_head=8),
        reg_mode="sadl",
    ).to(DEVICE)
    opt = torch.optim.AdamW(core.parameters(), lr=3e-4, fused=True)
    B, T = 32, 8
    x_seq = torch.randn(B, T, 32, 8, 8, device=DEVICE)
    a_seq = torch.randn(B, T, 7, device=DEVICE)
    a_prev = torch.randn(B, 7, device=DEVICE)
    txt_ids = torch.randint(1, 256, (B, 32), device=DEVICE)

    def calvin_step(timer: StageTimer | None = None):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if timer is not None:
                with timer.record("1_enc_vis"):
                    h_all = core.enc_vis(x_seq.reshape(B * T, 32, 8, 8)).reshape(B, T, -1)
                with timer.record("2_enc_txt"):
                    h_goal = core.enc_txt(txt_ids)
                with timer.record("3_fwd_dynamics"):
                    h_hat = core.pred.forward_dynamics(
                        h_all[:, :-1].reshape(B * (T - 1), -1),
                        a_seq[:, :-1].reshape(B * (T - 1), 7),
                    )
                    loss_fwd = F.mse_loss(h_hat, h_all[:, 1:].reshape(B * (T - 1), -1).detach())
                with timer.record("4_intent_to_action"):
                    mu, log_std = core.pred.intent_to_action(h_all[:, 0], h_goal - h_all[:, 0], a_prev)
                    loss_act = F.mse_loss(mu, a_seq[:, 0]) + 0.01 * (log_std ** 2).mean()
                with timer.record("5_sigreg_epps_pulley"):
                    H_joint = torch.cat([h_all.reshape(B * T, -1), h_goal], dim=0)
                    Z_joint = core.bn_proj(H_joint)
                    loss_sr, q_reg = core.sigreg(Z_joint)
                with timer.record("6_sadl_fp32_logdet_cca"):
                    loss_sd, _ = core.sadl(H_joint, Z_joint, q_reg)
            else:
                h_all = core.enc_vis(x_seq.reshape(B * T, 32, 8, 8)).reshape(B, T, -1)
                h_goal = core.enc_txt(txt_ids)
                h_hat = core.pred.forward_dynamics(
                    h_all[:, :-1].reshape(B * (T - 1), -1),
                    a_seq[:, :-1].reshape(B * (T - 1), 7),
                )
                loss_fwd = F.mse_loss(h_hat, h_all[:, 1:].reshape(B * (T - 1), -1).detach())
                mu, log_std = core.pred.intent_to_action(h_all[:, 0], h_goal - h_all[:, 0], a_prev)
                loss_act = F.mse_loss(mu, a_seq[:, 0]) + 0.01 * (log_std ** 2).mean()
                H_joint = torch.cat([h_all.reshape(B * T, -1), h_goal], dim=0)
                Z_joint = core.bn_proj(H_joint)
                loss_sr, q_reg = core.sigreg(Z_joint)
                loss_sd, _ = core.sadl(H_joint, Z_joint, q_reg)
            loss = loss_fwd + loss_act + 0.015 * loss_sr + 0.01 * loss_sd

        if timer is not None:
            with timer.record("7_backward"):
                loss.backward()
            with timer.record("8_optimizer_adamw"):
                opt.step()
        else:
            loss.backward()
            opt.step()

    train_t = _time_fn_cuda(lambda: calvin_step(None), n_warmup=3, n_iters=12)
    timer = StageTimer()
    for _ in range(10):
        calvin_step(timer)
    stages = timer.summarize(10)
    print(f"  CALVIN Multimodal Train (B=32, T=8): {train_t['wall_ms_per_step']:.2f} ms/step")
    for k, v in stages.items():
        print(f"    {k:26s}: GPU {v['gpu_ms_per_step']:6.2f} ms ({v['pct_gpu']:5.1f}%)")

    # Claim 4 Planning Latency: 4-Slot Zero-Search vs LeWM CEM (30 iters x 128 samples)
    core.eval()
    h0 = torch.randn(1, 512, device=DEVICE, dtype=torch.bfloat16)
    hg = torch.randn(1, 512, device=DEVICE, dtype=torch.bfloat16)
    ap1 = torch.zeros(1, 7, device=DEVICE, dtype=torch.bfloat16)

    @torch.no_grad()
    def plan_zero_search():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mu, _ = core.pred.intent_to_action(h0, hg - h0, ap1)
        return mu

    @torch.no_grad()
    def plan_cem_30x128():
        N = 128
        mu = torch.zeros(7, device=DEVICE, dtype=torch.bfloat16)
        std = torch.ones(7, device=DEVICE, dtype=torch.bfloat16)
        h0_rep = h0.expand(N, -1)
        hg_rep = hg.expand(N, -1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(30):
                acts = mu + std * torch.randn(N, 7, device=DEVICE, dtype=torch.bfloat16)
                h_pred = core.pred.forward_dynamics(h0_rep, acts)
                dist = ((h_pred - hg_rep) ** 2).mean(dim=-1)
                elites = acts[torch.topk(dist, k=16, largest=False).indices]
                mu = elites.mean(dim=0)
                std = elites.std(dim=0).clamp_min(1e-3)
        return mu

    zs_t = _time_fn_cuda(plan_zero_search, n_warmup=10, n_iters=60)
    cem_t = _time_fn_cuda(plan_cem_30x128, n_warmup=3, n_iters=12)
    speedup = cem_t["wall_ms_per_step"] / max(zs_t["wall_ms_per_step"], 1e-6)
    print(f"  Claim 4 Planning: 4-Slot Zero-Search = {zs_t['wall_ms_per_step']:.3f} ms ({1000/zs_t['wall_ms_per_step']:.0f} Hz) "
          f"vs CEM 30x128 = {cem_t['wall_ms_per_step']:.2f} ms ({1000/cem_t['wall_ms_per_step']:.1f} Hz) -> {speedup:.1f}x faster!")

    del core, opt
    torch.cuda.empty_cache()
    return {
        "train_b32_t8": train_t,
        "calvin_stages": stages,
        "planning_zero_search_ms": zs_t["wall_ms_per_step"],
        "planning_cem_30x128_ms": cem_t["wall_ms_per_step"],
        "planning_speedup": round(speedup, 1),
    }


# ============================================================================
# CLAIM 3B: 27M Split Text-JEPA + Block-Diffusion vs 27M AR GPT
# ============================================================================
def profile_claim3b() -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("[PROFILE 4/4] Claim 3B — 27M Text-JEPA + Block-Diffusion vs 27M AR GPT")
    print("=" * 72)
    B = 64
    x = torch.randint(0, 96, (B, SEQ_LEN), device=DEVICE)

    ar = CausalGPTBaseline(d_model=512, n_layer=8, n_head=8).to(DEVICE)
    opt_ar = torch.optim.AdamW(ar.parameters(), lr=3e-4, fused=True)
    def ar_step():
        opt_ar.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = ar(x[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), x[:, 1:].reshape(-1))
        loss.backward()
        opt_ar.step()
    ar_train_t = _time_fn_cuda(ar_step, n_warmup=3, n_iters=15)

    tj = SplitTextJEPABlockDiffusion(d_model=512, core_layers=6, dec_layers=2, n_head=8).to(DEVICE)
    opt_tj = torch.optim.AdamW(tj.parameters(), lr=3e-4, fused=True)

    def tj_step(timer: StageTimer | None = None):
        opt_tj.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            M = tj.n_chunks
            if timer is not None:
                with timer.record("1_chunk_encode"):
                    h_chunks = tj.encode_chunks(x)
                with timer.record("2_sigreg_epps_pulley"):
                    H_flat = h_chunks.reshape(B * M, tj.d_model)
                    idx = torch.randperm(H_flat.shape[0], device=DEVICE)[: min(1024, H_flat.shape[0])]
                    H_sub = H_flat[idx]
                    Z_sub = tj.bn_proj(H_sub)
                    lsr, q_reg = tj.sigreg(Z_sub)
                with timer.record("3_sadl_fp32_logdet_cca"):
                    lsd, _ = tj.sadl(H_sub, Z_sub, q_reg)
                with timer.record("4_jepa_causal_core"):
                    mask = nn.Transformer.generate_square_subsequent_mask(M, device=DEVICE)
                    c_out = tj.core_ln(tj.core(h_chunks + tj.chunk_pos, mask=mask, is_causal=True))
                    z_next_hat = tj.pred_head(c_out[:, :-1])
                    loss_jepa = F.mse_loss(z_next_hat, h_chunks[:, 1:].detach())
                with timer.record("5_block_diffusion_dec"):
                    target_chunks = x.view(B, M, CHUNK_N)[:, 1:]
                    p_mask = torch.rand(B, M - 1, 1, device=DEVICE) * 0.85 + 0.15
                    is_masked = torch.rand(B, M - 1, CHUNK_N, device=DEVICE) < p_mask
                    noisy_toks = torch.where(is_masked, torch.full_like(target_chunks, MASK_ID), target_chunks)
                    z_cond = damp_grad(z_next_hat, 0.05).reshape(B * (M - 1), 1, tj.d_model)
                    dec_in = tj.tok(noisy_toks.reshape(B * (M - 1), CHUNK_N)) + tj.sub_pos + tj.dec_cond(z_cond)
                    logits = tj.dec_head(tj.dec_ln(tj.decoder(dec_in)))
                    loss_bd = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), target_chunks.reshape(-1))
                loss = loss_jepa + 0.05 * lsr + 0.05 * lsd + loss_bd
            else:
                loss, _ = tj.training_step(x, gamma=0.05)
        if timer is not None:
            with timer.record("6_backward"):
                loss.backward()
            with timer.record("7_optimizer_adamw"):
                opt_tj.step()
        else:
            loss.backward()
            opt_tj.step()

    tj_train_t = _time_fn_cuda(lambda: tj_step(None), n_warmup=3, n_iters=15)
    timer = StageTimer()
    for _ in range(10):
        tj_step(timer)
    stages = timer.summarize(10)
    print(f"  Train (B=64, L=128): AR GPT = {ar_train_t['wall_ms_per_step']:.2f} ms | "
          f"Text-JEPA+BD = {tj_train_t['wall_ms_per_step']:.2f} ms")
    for k, v in stages.items():
        print(f"    {k:26s}: GPU {v['gpu_ms_per_step']:6.2f} ms ({v['pct_gpu']:5.1f}%)")

    # B=1 Generation throughput (32 new tokens)
    ar.eval()
    tj.eval()
    prefix = torch.randint(0, 96, (1, 64), device=DEVICE)

    @torch.no_grad()
    def gen_ar_32():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return ar.generate(prefix, n_new=32)

    @torch.no_grad()
    def gen_tj_32():
        cur = prefix.clone()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(8):
                hc = tj.encode_chunks(cur)
                M_c = hc.shape[1]
                mask = nn.Transformer.generate_square_subsequent_mask(M_c, device=DEVICE)
                c_out = tj.core_ln(tj.core(hc + tj.chunk_pos[:, :M_c], mask=mask, is_causal=True))
                z_hat = tj.pred_head(c_out[:, -1:])
                toks = torch.full((1, CHUNK_N), MASK_ID, device=DEVICE, dtype=torch.long)
                for _step in range(2):
                    dec_in = tj.tok(toks) + tj.sub_pos + tj.dec_cond(z_hat)
                    logits = tj.dec_head(tj.dec_ln(tj.decoder(dec_in)))
                    toks = logits.argmax(dim=-1)
                cur = torch.cat([cur, toks], dim=1)
        return cur

    ar_gen_t = _time_fn_cuda(gen_ar_32, n_warmup=3, n_iters=12)
    tj_gen_t = _time_fn_cuda(gen_tj_32, n_warmup=3, n_iters=12)
    ar_tps = round(32000.0 / ar_gen_t["wall_ms_per_step"], 1)
    tj_tps = round(32000.0 / tj_gen_t["wall_ms_per_step"], 1)
    print(f"  B=1 Gen 32 tok: AR GPT = {ar_gen_t['wall_ms_per_step']:.2f} ms ({ar_tps} tok/s) | "
          f"Text-JEPA+BD = {tj_gen_t['wall_ms_per_step']:.2f} ms ({tj_tps} tok/s, {tj_tps/max(ar_tps,1e-6):.2f}x)")

    del ar, tj, opt_ar, opt_tj
    torch.cuda.empty_cache()
    return {
        "ar_train_b64": ar_train_t,
        "text_jepa_train_b64": tj_train_t,
        "text_jepa_stages": stages,
        "gen32_ar_b1": {**ar_gen_t, "tok_per_sec": ar_tps},
        "gen32_text_jepa_b1": {**tj_gen_t, "tok_per_sec": tj_tps},
        "gen32_speedup": round(tj_tps / max(ar_tps, 1e-6), 2),
    }


def make_profiler_chart(report: Dict[str, Any], out_png: pathlib.Path):
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=9)
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        for sp in ax.spines.values():
            sp.set_color("#475569")

    # Panel 1: Claim 1 Core Stage Anatomy (GPU ms vs CPU dispatch ms)
    ax = axes[0, 0]
    st1 = report["claim1"]["core50m_stages_b16"]
    keys1 = sorted(st1.keys())
    names1 = [k.split("_", 1)[1] for k in keys1]
    gpu1 = [st1[k]["gpu_ms_per_step"] for k in keys1]
    cpu1 = [st1[k]["cpu_dispatch_ms_per_step"] for k in keys1]
    y1 = np.arange(len(names1))
    ax.barh(y1 - 0.18, gpu1, height=0.35, color="#38bdf8", label="CUDA Event GPU ms")
    ax.barh(y1 + 0.18, cpu1, height=0.35, color="#f59e0b", alpha=0.85, label="CPU Dispatch ms")
    ax.set_yticks(y1)
    ax.set_yticklabels(names1)
    ax.invert_yaxis()
    ax.set_xlabel("ms / step (B=16, T=16)")
    ax.set_title("Claim 1: 50M Split-JEPA Core Stage Anatomy (B300)")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8, loc="lower right")
    for i, (g, c) in enumerate(zip(gpu1, cpu1)):
        ax.text(max(g, c) + 0.35, i, f"{g:.1f}ms ({st1[keys1[i]]['pct_gpu']:.0f}%)", color="#e2e8f0", va="center", fontsize=8)
    br = report["claim1"]["core50m_batch_roofline"]
    ax.text(
        0.98, 0.50,
        f"Batch Roofline (50M):\nB=16:  {br['B=16']['frames_per_sec']:.0f} fr/s ({br['B=16']['peak_vram_mb']/1024:.1f}GB)\n"
        f"B=64:  {br['B=64']['frames_per_sec']:.0f} fr/s ({br['B=64']['peak_vram_mb']/1024:.1f}GB)\n"
        f"B=128: {br['B=128']['frames_per_sec']:.0f} fr/s ({br['B=128']['peak_vram_mb']/1024:.1f}GB)",
        transform=ax.transAxes, ha="right", va="center", fontsize=8, color="#bae6fd",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#38bdf8"),
    )

    # Panel 2: Claim 3A 303.9M Minecraft DiT Roofline + B=1 CUDA Graph Speedup
    ax = axes[0, 1]
    c3a = report["claim3a"]
    labels2 = ["DiT Train\nB=32", "DiT Train\nB=128", "DiT Train\nB=256", "304M Infer\nB=1 Eager", "304M Infer\nB=1 CUDAGraph"]
    vals2 = [
        c3a["dit_train_roofline"]["B=32"]["wall_ms_per_step"],
        c3a["dit_train_roofline"]["B=128"]["wall_ms_per_step"],
        c3a["dit_train_roofline"]["B=256"]["wall_ms_per_step"],
        c3a["infer_b1_eager"]["wall_ms_per_step"],
        c3a["infer_b1_cudagraph"]["wall_ms_per_step"],
    ]
    colors2 = ["#60a5fa", "#3b82f6", "#1d4ed8", "#f472b6", "#10b981"]
    bars = ax.bar(labels2, vals2, color=colors2, width=0.58)
    ax.set_ylabel("Wall ms / step")
    ax.set_title("Claim 3A: 251.5M DiT Roofline & B=1 CUDA Graph Speedup")
    for b, v in zip(bars, vals2):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals2) * 0.02, f"{v:.1f}ms",
                ha="center", va="bottom", color="#f8fafc", fontsize=8.5, fontweight="bold")
    ax.text(
        0.98, 0.90,
        f"B=1 4-Step Infer:\nEager: {c3a['infer_b1_eager']['fps']:.0f} fps\n"
        f"CUDA Graph: {c3a['infer_b1_cudagraph']['fps']:.0f} fps ({c3a['infer_cudagraph_speedup']:.2f}x)",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color="#a7f3d0",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#10b981"),
    )

    # Panel 3: Claims 2 & 4 CALVIN Multimodal Stage Anatomy + Planning Speedup
    ax = axes[1, 0]
    st24 = report["claim2_4"]["calvin_stages"]
    keys3 = sorted(st24.keys())
    names3 = [k.split("_", 1)[1] for k in keys3]
    gpu3 = [st24[k]["gpu_ms_per_step"] for k in keys3]
    y3 = np.arange(len(names3))
    ax.barh(y3, gpu3, color="#a78bfa", height=0.55)
    ax.set_yticks(y3)
    ax.set_yticklabels(names3)
    ax.invert_yaxis()
    ax.set_xlabel("CUDA Event GPU ms / step (B=32, T=8)")
    ax.set_title("Claims 2 & 4: CALVIN Multimodal Core Stage Anatomy")
    for i, g in enumerate(gpu3):
        ax.text(g + max(gpu3) * 0.02, i, f"{g:.2f}ms ({st24[keys3[i]]['pct_gpu']:.0f}%)",
                color="#e2e8f0", va="center", fontsize=8)
    c24 = report["claim2_4"]
    ax.text(
        0.97, 0.12,
        f"Claim 4 Planning:\n4-Slot Zero-Search: {c24['planning_zero_search_ms']:.2f} ms\n"
        f"CEM (30x128): {c24['planning_cem_30x128_ms']:.1f} ms\n"
        f"Speedup: {c24['planning_speedup']:.1f}x",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color="#fef08a",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f172a", edgecolor="#eab308"),
    )

    # Panel 4: Claim 3B Text-JEPA + BD Stage Anatomy vs AR GPT
    ax = axes[1, 1]
    st3b = report["claim3b"]["text_jepa_stages"]
    keys4 = sorted(st3b.keys())
    names4 = [k.split("_", 1)[1] for k in keys4]
    gpu4 = [st3b[k]["gpu_ms_per_step"] for k in keys4]
    y4 = np.arange(len(names4))
    ax.barh(y4, gpu4, color="#34d399", height=0.55)
    ax.set_yticks(y4)
    ax.set_yticklabels(names4)
    ax.invert_yaxis()
    ax.set_xlabel("CUDA Event GPU ms / step (B=64, L=128)")
    ax.set_title("Claim 3B: 27M Text-JEPA + Block-Diffusion Anatomy")
    for i, g in enumerate(gpu4):
        ax.text(g + max(gpu4) * 0.02, i, f"{g:.2f}ms ({st3b[keys4[i]]['pct_gpu']:.0f}%)",
                color="#e2e8f0", va="center", fontsize=8)
    c3b = report["claim3b"]
    ax.text(
        0.97, 0.12,
        f"Train (B=64): AR {c3b['ar_train_b64']['wall_ms_per_step']:.1f}ms vs "
        f"Text-JEPA {c3b['text_jepa_train_b64']['wall_ms_per_step']:.1f}ms\n"
        f"B=1 Gen (32 tok):\nAR GPT: {c3b['gen32_ar_b1']['tok_per_sec']:.0f} tok/s\n"
        f"Text-JEPA+BD: {c3b['gen32_text_jepa_b1']['tok_per_sec']:.0f} tok/s ({c3b['gen32_speedup']:.2f}x)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color="#bae6fd",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f172a", edgecolor="#38bdf8"),
    )

    gpu_name = report["hardware"]["gpu_name"]
    cc = report["hardware"]["compute_capability"]
    fig.suptitle(
        f"Hardware GPU Event Profile Across All 4 Split-JEPA Claims ({gpu_name}, sm_{cc})",
        color="#f8fafc", fontsize=14, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    cc = f"{major}{minor}"
    total_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
    print(f"Running 4-Claim Hardware Profile on {gpu_name} (sm_{cc}, {total_vram_gb} GB HBM, PyTorch {torch.__version__})")

    report: Dict[str, Any] = {
        "hardware": {
            "gpu_name": gpu_name,
            "compute_capability": cc,
            "total_vram_gb": total_vram_gb,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "notes": [
                "PyTorch 2.9.1+cu128 bundled CUPTI returns CUPTI_ERROR_INVALID_DEVICE (2) on Blackwell Ultra sm_103a.",
                "PyTorch 2.9.1+cu128 bundled Triton ptxas does not yet define sm_103a (blocks torch.compile Inductor until CUDA 13 ptxas).",
                "Hardware torch.cuda.Event(enable_timing=True) and native CUDA Graphs work at full speed on sm_103a.",
            ],
        }
    }
    report["claim1"] = profile_claim1()
    report["claim3a"] = profile_claim3a()
    report["claim2_4"] = profile_claim2_4()
    report["claim3b"] = profile_claim3b()
    report["total_profile_wall_sec"] = round(time.perf_counter() - t0, 2)

    out_json = OUT_DIR / "b300_4claims_profile.json"
    out_json.write_text(json.dumps(report, indent=2))
    make_profiler_chart(report, OUT_DIR / "fig_b300_cupti_4claims.png")
    print(f"\n[DONE] 4-Claim Hardware Profile saved to {out_json} in {report['total_profile_wall_sec']}s!")


if __name__ == "__main__":
    main()

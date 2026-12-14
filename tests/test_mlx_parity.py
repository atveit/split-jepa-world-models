"""PyTorch <-> Apple Silicon MLX exact numerical parity tests (<3s runtime on tiny weights).

Verifies that every MLX Split-JEPA module and the full compiled `MLXSplitMinecraftEngine`
pipeline (including `.pt` -> `.safetensors` / `.npz` conversion) match PyTorch outputs
within `max_abs_diff < 1e-3`.
"""

from __future__ import annotations

import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mlx.core as mx
import numpy as np
import pytest
import torch

from mlx_client.convert_pt_to_mlx import (
    convert_core_checkpoint,
    convert_predictor_state_dict,
    convert_ring_buffer_state_dict,
    convert_shader_checkpoint,
    convert_shader_state_dict,
    convert_state_updater_state_dict,
    convert_vis_encoder_state_dict,
)
from mlx_client.mlx_split_jepa import (
    MLXEpisodicRingBuffer,
    MLXFlowShaderDiT,
    MLXIsomorphicPredictor,
    MLXSplitMinecraftEngine,
    MLXSurpriseGatedStateUpdater,
    MLXVisLatentEncoder,
)
from split_jepa.encoders import BatchNormProjector, CompactTextEncoder, VisLatentEncoder
from split_jepa.flow_shader import FlowShaderDiT
from split_jepa.intact_core import (
    EpisodicRingBuffer,
    IsomorphicPredictor,
    SplitWorldModelCore,
    SurpriseGatedStateUpdater,
)


def _load_np_dict(module, weights_np: dict) -> None:
    module.load_weights([(k, mx.array(v)) for k, v in weights_np.items()], strict=True)
    mx.eval(module.parameters())


def _randomize_zero_inits(shader: FlowShaderDiT) -> None:
    """Populate zero-initialized AdaLN-Zero & unpatch layers with random weights for thorough testing."""
    with torch.no_grad():
        for blk in shader.blocks:
            blk.adaLN[1].weight.normal_(0.0, 0.05)
            blk.adaLN[1].bias.normal_(0.0, 0.05)
        shader.final_adaLN[1].weight.normal_(0.0, 0.05)
        shader.final_adaLN[1].bias.normal_(0.0, 0.05)
        shader.unpatch.weight.normal_(0.0, 0.05)
        shader.unpatch.bias.normal_(0.0, 0.05)


@pytest.mark.parametrize("patch_size", [1, 2])
def test_vis_latent_encoder_parity(patch_size: int):
    torch.manual_seed(11 + patch_size)
    C, H, W, D, L, NH = 8, 4, 4, 64, 2, 4

    pt_enc = VisLatentEncoder(
        in_channels=C, grid_h=H, grid_w=W, patch_size=patch_size, d_model=D, n_layer=L, n_head=NH
    ).eval()
    mlx_enc = MLXVisLatentEncoder(
        in_channels=C, grid_h=H, grid_w=W, patch_size=patch_size, d_model=D, n_layer=L, n_head=NH
    )
    _load_np_dict(mlx_enc, convert_vis_encoder_state_dict(pt_enc.state_dict()))

    x_pt = torch.randn(2, C, H, W)
    with torch.no_grad():
        y_pt = pt_enc(x_pt).numpy()

    y_mlx = np.asarray(mlx_enc(mx.array(x_pt.numpy())))
    max_diff = float(np.max(np.abs(y_pt - y_mlx)))
    assert max_diff < 1e-3, f"VisLatentEncoder (p={patch_size}) parity diff={max_diff}"


def test_isomorphic_predictor_parity():
    torch.manual_seed(22)
    D, D_ACT, L, NH = 64, 10, 2, 4

    pt_pred = IsomorphicPredictor(
        d_model=D, d_action=D_ACT, action_horizon=1, n_layer=L, n_head=NH
    ).eval()
    mlx_pred = MLXIsomorphicPredictor(
        d_model=D, d_action=D_ACT, action_horizon=1, n_layer=L, n_head=NH
    )
    _load_np_dict(mlx_pred, convert_predictor_state_dict(pt_pred.state_dict()))

    s_t = torch.randn(2, D)
    dz = torch.randn(2, D)
    a_curr = torch.randn(2, D_ACT)
    a_prev = torch.randn(2, D_ACT)

    with torch.no_grad():
        s_next_pt = pt_pred.forward_dynamics(s_t, a_curr).numpy()
        mu_pt, logstd_pt = pt_pred.intent_to_action(s_t, dz, a_prev)
        mu_pt, logstd_pt = mu_pt.numpy(), logstd_pt.numpy()

    s_next_mlx = np.asarray(mlx_pred.forward_dynamics(mx.array(s_t.numpy()), mx.array(a_curr.numpy())))
    mu_mlx, logstd_mlx = mlx_pred.intent_to_action(
        mx.array(s_t.numpy()), mx.array(dz.numpy()), mx.array(a_prev.numpy())
    )
    mu_mlx, logstd_mlx = np.asarray(mu_mlx), np.asarray(logstd_mlx)

    diff_dyn = float(np.max(np.abs(s_next_pt - s_next_mlx)))
    diff_mu = float(np.max(np.abs(mu_pt - mu_mlx)))
    diff_ls = float(np.max(np.abs(logstd_pt - logstd_mlx)))

    assert diff_dyn < 1e-3, f"IsomorphicPredictor.forward_dynamics diff={diff_dyn}"
    assert diff_mu < 1e-3, f"IsomorphicPredictor.intent_to_action mu diff={diff_mu}"
    assert diff_ls < 1e-3, f"IsomorphicPredictor.intent_to_action logstd diff={diff_ls}"


def test_surprise_gated_state_updater_parity():
    torch.manual_seed(33)
    D = 64

    pt_upd = SurpriseGatedStateUpdater(d_model=D, init_gate_bias=-1.2).eval()
    mlx_upd = MLXSurpriseGatedStateUpdater(d_model=D, init_gate_bias=-1.2)
    _load_np_dict(mlx_upd, convert_state_updater_state_dict(pt_upd.state_dict()))

    s_pred = torch.randn(3, D)
    h_obs = torch.randn(3, D)
    with torch.no_grad():
        y_pt = pt_upd(s_pred, h_obs).numpy()

    y_mlx = np.asarray(mlx_upd(mx.array(s_pred.numpy()), mx.array(h_obs.numpy())))
    max_diff = float(np.max(np.abs(y_pt - y_mlx)))
    assert max_diff < 1e-3, f"SurpriseGatedStateUpdater parity diff={max_diff}"


def test_episodic_ring_buffer_parity():
    torch.manual_seed(44)
    D, NH = 64, 4

    pt_rb = EpisodicRingBuffer(d_model=D, n_head=NH, init_gate=0.35).eval()
    mlx_rb = MLXEpisodicRingBuffer(d_model=D, n_head=NH, init_gate=0.35)
    _load_np_dict(mlx_rb, convert_ring_buffer_state_dict(pt_rb.state_dict()))

    s_t = torch.randn(2, D)
    mem_bank = torch.randn(2, 5, D)
    with torch.no_grad():
        y_pt = pt_rb(s_t, mem_bank).numpy()
        y_none_pt = pt_rb(s_t, None).numpy()

    y_mlx = np.asarray(mlx_rb(mx.array(s_t.numpy()), mx.array(mem_bank.numpy())))
    y_none_mlx = np.asarray(mlx_rb(mx.array(s_t.numpy()), None))

    diff = float(np.max(np.abs(y_pt - y_mlx)))
    diff_none = float(np.max(np.abs(y_none_pt - y_none_mlx)))
    assert diff < 1e-3, f"EpisodicRingBuffer parity diff={diff}"
    assert diff_none == 0.0, f"EpisodicRingBuffer(None) diff={diff_none}"


@pytest.mark.parametrize("use_anchor", [True, False])
def test_flow_shader_dit_forward_and_euler_parity(use_anchor: bool):
    torch.manual_seed(55 + int(use_anchor))
    C, H, W, D_COND, D_MOD, L, NH = 8, 4, 4, 32, 64, 2, 4

    pt_shader = FlowShaderDiT(
        in_channels=C, grid_h=H, grid_w=W, patch_size=1, d_cond=D_COND, d_model=D_MOD, n_layer=L, n_head=NH
    ).eval()
    _randomize_zero_inits(pt_shader)

    mlx_shader = MLXFlowShaderDiT(
        in_channels=C, grid_h=H, grid_w=W, patch_size=1, d_cond=D_COND, d_model=D_MOD, n_layer=L, n_head=NH
    )
    _load_np_dict(mlx_shader, convert_shader_state_dict(pt_shader.state_dict()))

    x_tau = torch.randn(2, C, H, W)
    tau = torch.tensor([0.25, 0.75], dtype=torch.float32)
    z_cond = torch.randn(2, D_COND)
    x_prev = torch.randn(2, C, H, W)
    x_anchor = torch.randn(2, C, H, W) if use_anchor else None

    with torch.no_grad():
        v_pt = pt_shader(x_tau, tau, z_cond=z_cond, x_prev=x_prev, x_anchor=x_anchor).numpy()

    v_mlx = np.asarray(
        mlx_shader(
            mx.array(x_tau.numpy()),
            mx.array(tau.numpy()),
            z_cond=mx.array(z_cond.numpy()),
            x_prev=mx.array(x_prev.numpy()),
            x_anchor=mx.array(x_anchor.numpy()) if x_anchor is not None else None,
        )
    )
    diff_fwd = float(np.max(np.abs(v_pt - v_mlx)))
    assert diff_fwd < 1e-3, f"FlowShaderDiT forward (anchor={use_anchor}) diff={diff_fwd}"

    # Verify 4-step Euler ODE integration with CFG=1.8 using identical initial noise
    null_z = torch.randn(1, D_COND)
    x_init = torch.randn(1, C, H, W)
    z1 = z_cond[:1]
    xp1 = x_prev[:1]
    xa1 = x_anchor[:1] if x_anchor is not None else None

    with torch.no_grad():
        x_pt = x_init.clone()
        dt = 1.0 / 4.0
        for i in range(4):
            t_i = torch.full((1,), i * dt)
            vc = pt_shader(x_pt, t_i, z_cond=z1, x_prev=xp1, x_anchor=xa1)
            vu = pt_shader(x_pt, t_i, z_cond=null_z, x_prev=xp1, x_anchor=xa1)
            x_pt = x_pt + dt * (vu + 1.8 * (vc - vu))
        euler_pt = x_pt.numpy()

    euler_mlx = np.asarray(
        mlx_shader.sample_euler(
            z_cond=mx.array(z1.numpy()),
            x_prev=mx.array(xp1.numpy()),
            x_anchor=mx.array(xa1.numpy()) if xa1 is not None else None,
            steps=4,
            cfg_scale=1.8,
            null_z_emb=mx.array(null_z.numpy()),
            x_init=mx.array(x_init.numpy()),
            batched_cfg=True,
        )
    )
    diff_euler = float(np.max(np.abs(euler_pt - euler_mlx)))
    assert diff_euler < 1e-3, f"FlowShaderDiT 4-step Euler CFG (anchor={use_anchor}) diff={diff_euler}"


@pytest.mark.parametrize("fmt", ["safetensors", "npz"])
def test_checkpoint_conversion_and_compiled_engine_parity(tmp_path, fmt: str):
    """End-to-end test: PyTorch `.pt` -> MLX checkpoint -> compiled `MLXSplitMinecraftEngine`."""
    torch.manual_seed(77)
    C, H, W, D, D_ACT, D_SH = 32, 8, 8, 64, 10, 64

    pt_core = SplitWorldModelCore(
        enc_vis=VisLatentEncoder(C, H, W, patch_size=1, d_model=D, n_layer=2, n_head=4),
        enc_txt=CompactTextEncoder(vocab_size=32, max_len=8, d_txt=32, d_out=D, n_layer=1, n_head=4),
        bn_proj=BatchNormProjector(d_model=D, d_hidden=128),
        pred=IsomorphicPredictor(d_model=D, d_action=D_ACT, action_horizon=1, n_layer=2, n_head=4),
        state_updater=SurpriseGatedStateUpdater(d_model=D, init_gate_bias=-2.0),
        ring_buffer=EpisodicRingBuffer(d_model=D, n_head=4, init_gate=0.1),
    ).eval()
    pt_shader = FlowShaderDiT(
        in_channels=C, grid_h=H, grid_w=W, patch_size=1, d_cond=D, d_model=D_SH, n_layer=2, n_head=4
    ).eval()
    _randomize_zero_inits(pt_shader)
    null_z = torch.randn(1, D) * 0.05

    core_pt_path = tmp_path / "tiny_core.pt"
    shader_pt_path = tmp_path / "tiny_shader.pt"
    torch.save(pt_core.state_dict(), core_pt_path)
    torch.save({"shader": pt_shader.state_dict(), "null_z": null_z}, shader_pt_path)

    core_mlx_path, _ = convert_core_checkpoint(
        core_pt_path, tmp_path / "core_mlx", fmt=fmt, dtype=np.float32
    )
    shader_mlx_path, _ = convert_shader_checkpoint(
        shader_pt_path, tmp_path / "shader_mlx", fmt=fmt, dtype=np.float32
    )

    engine = MLXSplitMinecraftEngine.from_weights(
        core_mlx_path,
        shader_mlx_path,
        dtype=mx.float32,
        compile_model=True,
        in_channels=C,
        grid_h=H,
        grid_w=W,
        patch_size=1,
        d_model=D,
        d_action=D_ACT,
        enc_layers=2,
        enc_heads=4,
        pred_layers=2,
        pred_heads=4,
        shader_d_model=D_SH,
        shader_layers=2,
        shader_heads=4,
        mem_stride=2,
    )

    x0 = torch.randn(1, C, H, W)
    acts = [torch.randn(1, D_ACT) for _ in range(3)]
    noises = [torch.randn(1, C, H, W) for _ in range(3)]

    # Reference PyTorch rollout (3 steps with JEPA memory ON + 1 step OFF)
    with torch.no_grad():
        s_pt = pt_core.enc_vis(x0)
        mem_pt = [s_pt]
        x_pt = x0.clone()
        pt_frames = []
        for idx, (a, eps) in enumerate(zip(acts, noises)):
            mem_bank = torch.stack(mem_pt[-16:], dim=1)
            s_q = pt_core.ring_buffer(s_pt, mem_bank)
            s_pt = pt_core.pred.forward_dynamics(s_q, a)
            if (idx + 1) % 2 == 0:
                mem_pt.append(s_pt)
            x_cur = eps.clone()
            dt = 0.25
            for i in range(4):
                tau = torch.full((1,), i * dt)
                vc = pt_shader(x_cur, tau, z_cond=s_pt, x_prev=x_pt, x_anchor=x0)
                vu = pt_shader(x_cur, tau, z_cond=null_z, x_prev=x_pt, x_anchor=x0)
                x_cur = x_cur + dt * (vu + 1.8 * (vc - vu))
            x_pt = x_cur
            pt_frames.append(x_pt[0].numpy())

        # Memoryless step (use_jepa_memory=False)
        eps_off = torch.randn(1, C, H, W)
        x_off = eps_off.clone()
        for i in range(4):
            tau = torch.full((1,), i * 0.25)
            v = pt_shader(x_off, tau, z_cond=null_z, x_prev=x_pt, x_anchor=x0)
            x_off = x_off + 0.25 * v
        pt_off_frame = x_off[0].numpy()

    # Compiled MLX engine rollout
    engine.reset(x0[0].numpy())
    for idx, (a, eps) in enumerate(zip(acts, noises)):
        out_mlx = engine.step(
            a[0].numpy(), use_jepa_memory=True, steps=4, cfg_scale=1.8, x_init=eps[0].numpy()
        )
        assert out_mlx.shape == (32, 8, 8)
        diff = float(np.max(np.abs(pt_frames[idx] - out_mlx)))
        assert diff < 1e-3, f"Engine step {idx} ({fmt}) parity diff={diff}"

    out_off_mlx = engine.step(
        np.zeros(D_ACT, dtype=np.float32),
        use_jepa_memory=False,
        steps=4,
        cfg_scale=1.8,
        x_init=eps_off[0].numpy(),
    )
    assert out_off_mlx.shape == (32, 8, 8)
    diff_off = float(np.max(np.abs(pt_off_frame - out_off_mlx)))
    assert diff_off < 1e-3, f"Engine memoryless step ({fmt}) parity diff={diff_off}"

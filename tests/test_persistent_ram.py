"""Gate-0 Tests for 2-Tier Persistent World RAM (Surprise-Gated Filter + Ring Buffer) & Flow Shader."""

import torch

from split_jepa.encoders import BatchNormProjector, CompactTextEncoder, VisLatentEncoder
from split_jepa.flow_shader import FlowShaderDiT
from split_jepa.intact_core import (
    EpisodicRingBuffer,
    IsomorphicPredictor,
    SplitWorldModelCore,
    SurpriseGatedStateUpdater,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_persistent_ram_and_shader_end_to_end_including_b1():
    torch.manual_seed(3)
    enc_vis = VisLatentEncoder(in_channels=32, grid_h=8, grid_w=8, patch_size=1, d_model=128, n_layer=2, n_head=4)
    enc_txt = CompactTextEncoder(vocab_size=256, max_len=16, d_txt=64, d_out=128, n_layer=2, n_head=4)
    bn_proj = BatchNormProjector(d_model=128, d_hidden=256)
    pred = IsomorphicPredictor(d_model=128, d_action=7, action_horizon=1, n_layer=2, n_head=4)
    upd = SurpriseGatedStateUpdater(d_model=128)
    rb = EpisodicRingBuffer(d_model=128, n_head=4)
    shader = FlowShaderDiT(
        in_channels=32, grid_h=8, grid_w=8, patch_size=1, d_cond=128, d_model=128, n_layer=2, n_head=4
    )
    core = SplitWorldModelCore(
        enc_vis, enc_txt, bn_proj, pred, state_updater=upd, ring_buffer=rb, shader=shader
    ).to(DEVICE)

    B = 16
    batch = {
        "x_0": torch.randn(B, 32, 8, 8, device=DEVICE),
        "x_seq": torch.randn(B, 4, 32, 8, 8, device=DEVICE),
        "a_seq": torch.randn(B, 3, 7, device=DEVICE),
        "a_prev": torch.randn(B, 7, device=DEVICE),
        "x_goal": torch.randn(B, 32, 8, 8, device=DEVICE),
        "txt": torch.randint(1, 200, (B, 12), device=DEVICE),
        "mem_frames": torch.randn(B, 6, 32, 8, 8, device=DEVICE),
    }
    loss, metrics = core.training_step(batch, train_shader=True, gamma=0.05)
    loss.backward()

    assert torch.isfinite(loss)
    assert "loss_shader" in metrics
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in rb.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in upd.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in shader.parameters())

    # Critical B == 1 regression check (`tau.view(-1)` instead of broken `tau.squeeze()`)
    core.eval()
    with torch.no_grad():
        x_prev_1 = torch.randn(1, 32, 8, 8, device=DEVICE)
        x_anc_1 = torch.randn(1, 32, 8, 8, device=DEVICE)
        z_1 = torch.randn(1, 128, device=DEVICE)
        out_1 = shader.sample_euler(
            z_1, x_prev_1, x_anchor=x_anc_1, steps=4, cfg_scale=1.5, null_z_emb=core.null_z_emb
        )
    assert out_1.shape == (1, 32, 8, 8)
    assert torch.isfinite(out_1).all()

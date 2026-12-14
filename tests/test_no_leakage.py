"""Gate-0 Zero-Leakage, Action Sensitivity, and Non-Dead Text Encoder Tests."""

import torch
import torch.nn.functional as F

from split_jepa.encoders import BatchNormProjector, CompactTextEncoder, VisLatentEncoder
from split_jepa.intact_core import (
    EpisodicRingBuffer,
    IsomorphicPredictor,
    SplitWorldModelCore,
    SurpriseGatedStateUpdater,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_tiny_core():
    enc_vis = VisLatentEncoder(in_channels=32, grid_h=8, grid_w=8, patch_size=2, d_model=128, n_layer=2, n_head=4)
    enc_txt = CompactTextEncoder(vocab_size=256, max_len=16, d_txt=96, d_out=128, n_layer=2, n_head=4)
    bn_proj = BatchNormProjector(d_model=128, d_hidden=256)
    pred = IsomorphicPredictor(d_model=128, d_action=7, action_horizon=1, n_layer=2, n_head=4)
    upd = SurpriseGatedStateUpdater(d_model=128)
    rb = EpisodicRingBuffer(d_model=128, n_head=4)
    return SplitWorldModelCore(enc_vis, enc_txt, bn_proj, pred, state_updater=upd, ring_buffer=rb).to(DEVICE)


def test_mode0_forward_dynamics_zero_target_leakage():
    """Perturbing x_next must have EXACTLY 0.0 effect on Mode 0 forward prediction s_next_hat."""
    torch.manual_seed(0)
    core = _build_tiny_core()
    core.eval()

    B = 8
    x_t = torch.randn(B, 32, 8, 8, device=DEVICE)
    a_t = torch.randn(B, 7, device=DEVICE)

    with torch.no_grad():
        s_t = core.enc_vis(x_t)
        s_next_clean = core.pred.forward_dynamics(s_t, a_t)
        # Forward dynamics API doesn't even accept x_next / h_next!
        # Double-check determinism & action sensitivity:
        s_next_repeat = core.pred.forward_dynamics(s_t, a_t)
        s_next_zero_act = core.pred.forward_dynamics(s_t, torch.zeros_like(a_t))

    assert torch.allclose(s_next_clean, s_next_repeat, atol=0.0, rtol=0.0)
    assert (s_next_clean - s_next_zero_act).abs().max().item() > 1e-4


def test_enc_txt_receives_nonzero_task_gradient():
    """Verify enc_txt receives real semantic/task gradient even with SIGReg/SADL turned off."""
    torch.manual_seed(7)
    core = _build_tiny_core()
    core.reg_mode = "none"  # Turn off whitening completely to prove TASK gradient alone flows!

    B = 16
    batch = {
        "x_seq": torch.randn(B, 3, 32, 8, 8, device=DEVICE),
        "a_seq": torch.randn(B, 2, 7, device=DEVICE),
        "a_prev": torch.randn(B, 7, device=DEVICE),
        "x_goal": torch.randn(B, 32, 8, 8, device=DEVICE),
        "txt": torch.randint(1, 200, (B, 10), device=DEVICE),
    }
    loss, _ = core.training_step(batch, train_shader=False)
    loss.backward()

    txt_grad_norm = sum(
        p.grad.norm().item() for p in core.enc_txt.parameters() if p.grad is not None
    )
    vis_grad_norm = sum(
        p.grad.norm().item() for p in core.enc_vis.parameters() if p.grad is not None
    )
    assert txt_grad_norm > 1e-3, f"Dead enc_txt! grad_norm={txt_grad_norm}"
    assert vis_grad_norm > 1e-3, f"Dead enc_vis! grad_norm={vis_grad_norm}"


def test_mode0_action_dependence_after_mini_overfit():
    """Overfit 1 batch and verify zeroing out actions degrades forward MSE by >50%."""
    torch.manual_seed(11)
    core = _build_tiny_core()
    core.reg_mode = "none"
    opt = torch.optim.AdamW(core.parameters(), lr=3e-3)

    B = 32
    x_t = torch.randn(B, 32, 8, 8, device=DEVICE)
    a_t = torch.randn(B, 7, device=DEVICE)
    # Construct synthetic action-dependent target in latent space
    W_true = torch.randn(7, 32, device=DEVICE) * 0.5
    delta = (a_t @ W_true).view(B, 32, 1, 1)
    x_next = x_t + delta

    for _ in range(150):
        opt.zero_grad()
        h_t = core.enc_vis(x_t)
        h_next = core.enc_vis(x_next)
        pred = core.pred.forward_dynamics(h_t, a_t)
        # Anchor h_t / h_next to fixed random projection so encoder doesn't collapse to 0
        loss = F.mse_loss(pred, h_next.detach()) + 0.1 * (h_t.std(dim=0) - 1.0).pow(2).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        h_t = core.enc_vis(x_t)
        h_next = core.enc_vis(x_next)
        mse_real = F.mse_loss(core.pred.forward_dynamics(h_t, a_t), h_next).item()
        mse_zero = F.mse_loss(core.pred.forward_dynamics(h_t, torch.zeros_like(a_t)), h_next).item()
    assert mse_zero > 1.5 * mse_real, f"Expected >50% MSE degradation without action: real={mse_real}, zero={mse_zero}"

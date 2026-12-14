"""Gate-0 Unit Tests for Exact Epps-Pulley SIGReg and Exact SADL (arXiv:2611.21596)."""

import torch
import pytest

from split_jepa.sadl_sigreg import EppsPulleySIGReg, ExactSADLLoss, effective_rank


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_sigreg_isotropic_vs_collapsed():
    torch.manual_seed(0)
    sigreg = EppsPulleySIGReg(num_slices=512).to(DEVICE)

    z_iso = torch.randn(512, 128, device=DEVICE)
    z_col = torch.ones(512, 128, device=DEVICE) * 3.0 + 1e-3 * torch.randn(512, 128, device=DEVICE)

    loss_iso, q_iso = sigreg(z_iso)
    loss_col, q_col = sigreg(z_col)

    assert torch.isfinite(loss_iso) and torch.isfinite(loss_col)
    assert loss_col.item() > 5.0 * loss_iso.item()
    assert q_iso.item() > 0.90
    assert q_col.item() < 0.30


def test_sadl_fires_on_mean_offset_bn_nullspace_and_shuts_off_when_full_rank():
    torch.manual_seed(42)
    sigreg = EppsPulleySIGReg(num_slices=512).to(DEVICE)
    sadl = ExactSADLLoss().to(DEVICE)

    # Case 1: Mean-offset collapse hidden by BatchNorm!
    # H = shared offset (10.0) + tiny variation (0.01) -> BN(H) looks ~N(0, I)!
    H_col = (10.0 + 0.01 * torch.randn(512, 128, device=DEVICE)).requires_grad_(True)
    Z_bn = (H_col - H_col.mean(0, keepdim=True)) / (H_col.std(0, keepdim=True) + 1e-5)
    _, q_reg = sigreg(Z_bn)
    loss_col, stats_col = sadl(H_col, Z_bn, q_reg)
    loss_col.backward()

    assert torch.isfinite(loss_col)
    assert loss_col.item() > 0.1, f"SADL must fire on mean-offset collapse, got {stats_col}"
    assert stats_col["sadl_k"] < stats_col["sadl_q"]
    assert H_col.grad is not None and torch.isfinite(H_col.grad).all()
    assert H_col.grad.norm().item() > 0.0

    # Case 2: Full-rank isotropic H with Z = H -> near-zero loss, and EXACT 0.0 when k >= q!
    H_full = torch.randn(1024, 128, device=DEVICE, requires_grad=True)
    _, q_reg_full = sigreg(H_full)
    loss_iso, stats_iso = sadl(H_full, H_full, q_reg_full)
    assert torch.isfinite(loss_iso)
    assert loss_iso.item() < 1e-3 and stats_iso["sadl_k_over_q"] > 0.98, f"Unexpected isotropic stats: {stats_iso}"

    # Exact zero shutoff whenever encoder supply k >= demand q:
    loss_shutoff, stats_shutoff = sadl(H_full, H_full, torch.tensor(0.90, device=DEVICE))
    assert loss_shutoff.item() == 0.0, f"Expected exact zero shutoff when k>=q, got {stats_shutoff}"


@pytest.mark.parametrize("B,D", [(64, 128), (256, 128), (512, 256)])
def test_sadl_fp32_stability_under_bf16_autocast(B, D):
    torch.manual_seed(1)
    sigreg = EppsPulleySIGReg(num_slices=256).to(DEVICE)
    sadl = ExactSADLLoss().to(DEVICE)
    H = (torch.randn(B, D, device=DEVICE) * 0.1 + 1.0).requires_grad_(True)
    Z = torch.randn(B, D, device=DEVICE)
    dtype = torch.bfloat16 if DEVICE.type == "cuda" else torch.float32
    with torch.amp.autocast(device_type=DEVICE.type, dtype=dtype, enabled=(DEVICE.type == "cuda")):
        ls, q_reg = sigreg(Z)
        loss, stats = sadl(H, Z, q_reg)
    loss.backward()
    assert torch.isfinite(ls) and torch.isfinite(loss)
    assert torch.isfinite(H.grad).all()
    assert 1.0 <= effective_rank(H) <= D + 1.0

"""Gate-0 Parity Test: Pure-NumPy `picojepa.py` must match PyTorch within 1e-5."""

import numpy as np
import torch

from picojepa import export_predictor_npz, forward_dynamics_np, intent_to_action_np
from split_jepa.intact_core import IsomorphicPredictor


def test_picojepa_numpy_matches_pytorch_exact(tmp_path):
    torch.manual_seed(123)
    d_model, d_action, n_layer, n_head = 128, 7, 3, 4
    pred = IsomorphicPredictor(
        d_model=d_model, d_action=d_action, action_horizon=1, n_layer=n_layer, n_head=n_head
    ).eval()

    npz_path = str(tmp_path / "picojepa_test.npz")
    params = export_predictor_npz(pred, npz_path)
    loaded = dict(np.load(npz_path))

    s_t_pt = torch.randn(1, d_model)
    dz_pt = torch.randn(1, d_model)
    a_curr_pt = torch.randn(1, d_action)
    a_prev_pt = torch.randn(1, d_action)

    with torch.no_grad():
        s_next_pt = pred.forward_dynamics(s_t_pt, a_curr_pt)[0].numpy()
        mu_act_pt, _ = pred.intent_to_action(s_t_pt, dz_pt, a_prev_pt)
        mu_act_pt = mu_act_pt[0].numpy()

    s_next_np = forward_dynamics_np(
        s_t_pt[0].numpy(), a_curr_pt[0].numpy(), loaded, n_layer=n_layer, n_head=n_head
    )
    mu_act_np = intent_to_action_np(
        s_t_pt[0].numpy(), dz_pt[0].numpy(), a_prev_pt[0].numpy(), loaded, n_layer=n_layer, n_head=n_head
    )

    err_dyn = float(np.max(np.abs(s_next_pt - s_next_np)))
    err_act = float(np.max(np.abs(mu_act_pt - mu_act_np)))
    assert err_dyn < 1e-5, f"Forward dynamics NumPy/PyTorch mismatch: {err_dyn}"
    assert err_act < 1e-5, f"Intent-to-action NumPy/PyTorch mismatch: {err_act}"

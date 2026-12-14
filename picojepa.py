"""picojepa.py — Standalone Pure-NumPy Leak-Free Split-JEPA Inference Demo (~130 LOC).

Zero PyTorch required at inference. Exports weights from `SplitWorldModelCore`
to a compact `.npz` file and runs exact parity-verified forward dynamics and
zero-search 1-pass intent-to-action control.
"""

from __future__ import annotations

import numpy as np


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def layer_norm(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    m = np.mean(x, axis=-1, keepdims=True)
    v = np.var(x, axis=-1, keepdims=True)
    return g * (x - m) / np.sqrt(v + eps) + b


def linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    return x @ w.T + b


def mha(
    x: np.ndarray,
    in_w: np.ndarray,
    in_b: np.ndarray,
    out_w: np.ndarray,
    out_b: np.ndarray,
    n_head: int,
) -> np.ndarray:
    qkv = linear(x, in_w, in_b)
    q, k, v = np.split(qkv, 3, axis=-1)
    qs = np.split(q, n_head, axis=-1)
    ks = np.split(k, n_head, axis=-1)
    vs = np.split(v, n_head, axis=-1)
    scale = 1.0 / np.sqrt(qs[0].shape[-1])
    heads = [softmax(qi @ ki.T * scale) @ vi for qi, ki, vi in zip(qs, ks, vs)]
    return linear(np.concatenate(heads, axis=-1), out_w, out_b)


def transformer_block(x: np.ndarray, p: dict, prefix: str, n_head: int) -> np.ndarray:
    h = layer_norm(x, p[f"{prefix}.ln_1.weight"], p[f"{prefix}.ln_1.bias"])
    x = x + mha(
        h,
        p[f"{prefix}.attn.in_proj_weight"],
        p[f"{prefix}.attn.in_proj_bias"],
        p[f"{prefix}.attn.out_proj.weight"],
        p[f"{prefix}.attn.out_proj.bias"],
        n_head=n_head,
    )
    h2 = layer_norm(x, p[f"{prefix}.ln_2.weight"], p[f"{prefix}.ln_2.bias"])
    fc = gelu(linear(h2, p[f"{prefix}.mlp.0.weight"], p[f"{prefix}.mlp.0.bias"]))
    return x + linear(fc, p[f"{prefix}.mlp.2.weight"], p[f"{prefix}.mlp.2.bias"])


def _run_predictor_slots(
    slots: np.ndarray, mode_idx: int, p: dict, n_layer: int, n_head: int
) -> np.ndarray:
    h = slots + p["pred.slot_pe"][0] + p["pred.mode_emb"][mode_idx, 0, 0]
    for i in range(n_layer):
        h = transformer_block(h, p, f"pred.blocks.{i}", n_head=n_head)
    return layer_norm(h, p["pred.ln_f.weight"], p["pred.ln_f.bias"])


def forward_dynamics_np(
    s_t: np.ndarray, a_curr: np.ndarray, p: dict, n_layer: int, n_head: int
) -> np.ndarray:
    """Mode 0 (Leak-Free): predict next world state `s_next` from `(s_t, a_curr)` only."""
    a_emb = linear(a_curr.reshape(-1), p["pred.w_a_curr.weight"], p["pred.w_a_curr.bias"])
    m_dz = p["pred.mask_dz"][0]
    slots = np.stack([s_t, m_dz, s_t * a_emb, a_emb], axis=0)  # [4, D]
    h = _run_predictor_slots(slots, mode_idx=0, p=p, n_layer=n_layer, n_head=n_head)
    return s_t + linear(h[1], p["pred.w_dyn.weight"], p["pred.w_dyn.bias"])


def intent_to_action_np(
    s_t: np.ndarray, dz: np.ndarray, a_prev: np.ndarray, p: dict, n_layer: int, n_head: int
) -> np.ndarray:
    """Mode 1 (Zero-Search 1-Pass Policy): map `(s_t, z_goal - s_t, a_prev)` -> mean action."""
    a_prev_emb = linear(a_prev.reshape(-1), p["pred.w_a_prev.weight"], p["pred.w_a_prev.bias"])
    slots = np.stack([s_t, dz, s_t * dz, a_prev_emb], axis=0)  # [4, D]
    h = _run_predictor_slots(slots, mode_idx=1, p=p, n_layer=n_layer, n_head=n_head)
    return linear(h[1], p["pred.w_act_mu.weight"], p["pred.w_act_mu.bias"])


def export_predictor_npz(pred_module, out_path: str) -> dict:
    """Export PyTorch `IsomorphicPredictor` weights to compact float32 `.npz`."""
    params = {f"pred.{k}": v.detach().cpu().float().numpy() for k, v in pred_module.state_dict().items()}
    np.savez(out_path, **params)
    return params

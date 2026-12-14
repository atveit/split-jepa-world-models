"""Leak-Free 3-Mode Isomorphic INTACT Predictor + 2-Tier Persistent World RAM."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import BatchNormProjector, CompactTextEncoder, TransformerBlock, VisLatentEncoder
from .sadl_sigreg import EppsPulleySIGReg, ExactSADLLoss, effective_rank


def damp_grad(z: torch.Tensor, gamma: float = 0.05) -> torch.Tensor:
    return z.detach() + gamma * (z - z.detach())


def gaussian_nll(mu: torch.Tensor, log_std: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    log_std = log_std.clamp(-5.0, 2.0)
    var = torch.exp(2.0 * log_std)
    return (0.5 * ((target - mu).pow(2) / var + 2.0 * log_std + math.log(2.0 * math.pi))).mean()


class IsomorphicPredictor(nn.Module):
    """Leak-Free 4-Slot Shared Isomorphic Predictor.

    Strictly enforces two modes over the same 4-slot Transformer backbone:
    - Mode 0 (`forward_dynamics`): `[s_t, mask_dz, s_t * W_a(a_t), W_a(a_t)] + slot_pe + mode_emb[0]`
      -> predicts `s_next_hat = s_t + W_dyn(h[:, 1])`. NEVER sees `h_next`!
    - Mode 1 (`intent_to_action`): `[s_t, dz, s_t * dz, W_a_prev(a_prev)] + slot_pe + mode_emb[1]`
      -> predicts diagonal Gaussian `(mu_a, log_std_a)` for action chunk.
      Both local physical intent (`dz = h_next - s_t`) and goal intent (`dz = h_goal - s_t`)
      MUST share `mode_emb[1]` to preserve INTACT isomorphism.
    """

    def __init__(
        self,
        d_model: int = 512,
        d_action: int = 7,
        action_horizon: int = 1,
        n_layer: int = 3,
        n_head: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_action = d_action
        self.action_horizon = action_horizon
        self.act_flat = d_action * action_horizon

        self.w_a_curr = nn.Linear(self.act_flat, d_model)
        self.w_a_prev = nn.Linear(d_action, d_model)
        self.mask_dz = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.slot_pe = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)
        self.mode_emb = nn.Parameter(torch.randn(2, 1, 1, d_model) * 0.02)

        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)

        self.w_dyn = nn.Linear(d_model, d_model)
        self.w_act_mu = nn.Linear(d_model, self.act_flat)
        self.w_act_logstd = nn.Linear(d_model, self.act_flat)

    def _run_slots(self, slots: torch.Tensor, mode_idx: int) -> torch.Tensor:
        h = slots + self.slot_pe + self.mode_emb[mode_idx]
        for blk in self.blocks:
            h = blk(h)
        return self.ln_f(h)

    def forward_dynamics(self, s_t: torch.Tensor, a_curr: torch.Tensor) -> torch.Tensor:
        """Mode 0 (Zero Leakage): predict next latent state from `(s_t, a_curr)` only."""
        B = s_t.shape[0]
        a_flat = a_curr.reshape(B, self.act_flat)
        a_emb = self.w_a_curr(a_flat)
        m_dz = self.mask_dz.expand(B, -1)
        slots = torch.stack([s_t, m_dz, s_t * a_emb, a_emb], dim=1)  # [B, 4, D]
        h = self._run_slots(slots, mode_idx=0)
        return s_t + self.w_dyn(h[:, 1])

    def intent_to_action(
        self, s_t: torch.Tensor, dz: torch.Tensor, a_prev: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mode 1 (Shared Inverse / Goal-to-Action): returns `(mu_a, log_std_a)`."""
        B = s_t.shape[0]
        a_prev_emb = self.w_a_prev(a_prev.reshape(B, self.d_action))
        slots = torch.stack([s_t, dz, s_t * dz, a_prev_emb], dim=1)  # [B, 4, D]
        h = self._run_slots(slots, mode_idx=1)
        mu = self.w_act_mu(h[:, 1])
        log_std = self.w_act_logstd(h[:, 1]).clamp(-5.0, 2.0)
        return mu, log_std


class SurpriseGatedStateUpdater(nn.Module):
    """Fast POMDP latent filter (~1.31M params): keeps occluded subspaces intact when visual surprise is low."""

    def __init__(self, d_model: int = 512, init_gate_bias: float = -2.5) -> None:
        super().__init__()
        gate_lin = nn.Linear(3 * d_model, d_model)
        nn.init.constant_(gate_lin.bias, init_gate_bias)
        self.gate = nn.Sequential(gate_lin, nn.Sigmoid())
        self.upd = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.ln = nn.LayerNorm(d_model, eps=1e-5)

    def forward(self, s_pred: torch.Tensor, h_obs: torch.Tensor) -> torch.Tensor:
        surprise = h_obs - s_pred
        g = self.gate(torch.cat([s_pred, h_obs, surprise], dim=-1))
        cand = self.upd(torch.cat([s_pred, h_obs], dim=-1))
        return self.ln((1.0 - g) * s_pred + g * cand)


class EpisodicRingBuffer(nn.Module):
    """1-Layer Cross-Attention Reader over strided episodic keyframes (~1.05M params, <10 MB RAM)."""

    def __init__(self, d_model: int = 512, n_head: int = 8, init_gate: float = 0.1) -> None:
        super().__init__()
        self.ln_q = nn.LayerNorm(d_model, eps=1e-5)
        self.ln_kv = nn.LayerNorm(d_model, eps=1e-5)
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=True)
        self.gate = nn.Parameter(torch.full((1, 1, d_model), init_gate))

    def forward(self, s_t: torch.Tensor, mem_bank: Optional[torch.Tensor]) -> torch.Tensor:
        if mem_bank is None or mem_bank.shape[1] == 0:
            return s_t
        q = self.ln_q(s_t.unsqueeze(1))  # [B, 1, D]
        kv = self.ln_kv(mem_bank)        # [B, M, D]
        out, _ = self.attn(q, kv, kv, need_weights=False)
        return s_t + torch.tanh(self.gate).squeeze(1) * out.squeeze(1)


class SplitWorldModelCore(nn.Module):
    """50M Headless Split-JEPA World Engine (Stage 1) with optional Stage-2 Flow Shader hook."""

    def __init__(
        self,
        enc_vis: VisLatentEncoder,
        enc_txt: CompactTextEncoder,
        bn_proj: BatchNormProjector,
        pred: IsomorphicPredictor,
        state_updater: Optional[SurpriseGatedStateUpdater] = None,
        ring_buffer: Optional[EpisodicRingBuffer] = None,
        shader: Optional[nn.Module] = None,
        reg_mode: str = "sadl",  # "none" | "sigreg" | "sadl"
        sigreg_weight: float = 0.015,
        sadl_weight: float = 0.01,
        local_act_weight: float = 0.10,
        goal_act_weight: float = 0.05,
        align_weight: float = 0.20,
    ) -> None:
        super().__init__()
        self.enc_vis = enc_vis
        self.enc_txt = enc_txt
        self.bn_proj = bn_proj
        self.pred = pred
        self.state_updater = state_updater
        self.ring_buffer = ring_buffer
        self.shader = shader

        self.reg_mode = reg_mode
        self.sigreg_weight = sigreg_weight
        self.sadl_weight = sadl_weight
        self.local_act_weight = local_act_weight
        self.goal_act_weight = goal_act_weight
        self.align_weight = align_weight

        self.sigreg = EppsPulleySIGReg()
        self.sadl = ExactSADLLoss()
        self.null_z_emb = nn.Parameter(torch.randn(1, pred.d_model) * 0.02)

    def training_step(
        self,
        batch: Dict[str, torch.Tensor],
        train_shader: bool = False,
        gamma: float = 0.05,
        obs_update_prob: float = 0.3,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Leak-free joint training step over multi-step trajectories.

        Required keys in `batch`:
        - `x_seq`: `[B, K+1, C, H, W]` latent frames
        - `a_seq`: `[B, K, d_act]` ground-truth actions
        - `a_prev`: `[B, d_act]` previous action
        - `x_goal`: `[B, C, H, W]` visual goal frame
        Optional keys:
        - `txt`: `[B, L]` language token IDs
        - `x_0`: `[B, C, H, W]` episode anchor frame (for Stage-2 shader)
        - `mem_frames`: `[B, M, C, H, W]` strided episodic keyframes (for ring buffer)
        """
        x_seq = batch["x_seq"]
        a_seq = batch["a_seq"]
        a_prev = batch["a_prev"]
        B, T = x_seq.shape[:2]
        K = T - 1

        # 1. Encode visual trajectory + visual goal (+ optional text goal)
        h_seq = self.enc_vis(x_seq.flatten(0, 1)).view(B, T, -1)  # [B, K+1, D]
        h_goal_vis = self.enc_vis(batch["x_goal"])                # [B, D]
        has_txt = "txt" in batch and batch["txt"] is not None
        h_goal_txt = self.enc_txt(batch["txt"]) if has_txt else None

        # Optional episodic ring-buffer bank (sparse strided BPTT)
        mem_bank = None
        if self.ring_buffer is not None and "mem_frames" in batch and batch["mem_frames"] is not None:
            mf = batch["mem_frames"]
            M = mf.shape[1]
            mem_bank = self.enc_vis(mf.flatten(0, 1)).view(B, M, -1)

        # 2. Regularizer pool: ONLY real encoder states, NEVER rolled-out s_hat
        h_vis_pool = [h_seq[:, 0], h_seq[:, 1], h_goal_vis]
        H_all = torch.cat(h_vis_pool + ([h_goal_txt] if has_txt else []), dim=0)
        Z_all = self.bn_proj(H_all)

        loss_sigreg = torch.zeros((), device=x_seq.device)
        loss_sadl = torch.zeros((), device=x_seq.device)
        metrics: Dict[str, float] = {}

        if self.reg_mode in ("sigreg", "sadl"):
            loss_sigreg, q_reg = self.sigreg(Z_all)
            metrics["loss_sigreg"] = float(loss_sigreg.detach().item())
            metrics["q_reg"] = float(q_reg.item())
            if self.reg_mode == "sadl":
                loss_sadl_joint, sadl_stats = self.sadl(H_all, Z_all, q_reg)
                loss_sadl = loss_sadl_joint
                metrics.update(sadl_stats)
                if has_txt and h_goal_txt is not None and B >= 8:
                    # Per-modality guard so 3B vision vectors cannot hide text collapse
                    loss_sadl_txt, txt_stats = self.sadl(h_goal_txt, Z_all[-B:], q_reg)
                    loss_sadl = loss_sadl + 0.5 * loss_sadl_txt
                    metrics["sadl_txt_k"] = txt_stats["sadl_k"]

        # 3. Mode 0: Leak-Free Forward Dynamics + Multi-Step Unrolled Rollout
        s_curr = h_seq[:, 0]
        if self.ring_buffer is not None and mem_bank is not None:
            s_curr = self.ring_buffer(s_curr, mem_bank)

        loss_fwd = torch.zeros((), device=x_seq.device)
        s_hat_1 = None
        for k in range(K):
            s_pred = self.pred.forward_dynamics(s_curr, a_seq[:, k])
            if k == 0:
                s_hat_1 = s_pred
            # Official LeWM/SADL/INTACT keeps target attached or detached; detach prevents encoder shortcutting
            loss_fwd = loss_fwd + (0.9 ** k) * F.mse_loss(s_pred, h_seq[:, k + 1].detach())
            if self.state_updater is not None and k + 1 < K:
                use_obs = (torch.rand(B, 1, device=x_seq.device) < obs_update_prob).to(s_pred.dtype)
                s_filt = self.state_updater(s_pred, h_seq[:, k + 1].detach())
                s_curr = use_obs * s_filt + (1.0 - use_obs) * s_pred
            else:
                s_curr = s_pred
        loss_fwd = loss_fwd / float(K)

        # 4. Mode 1 & 2: Shared 4-Slot Isomorphic Intent Actor (Gaussian NLL)
        h_t, h_next = h_seq[:, 0], h_seq[:, 1]
        a_gt = a_seq[:, 0]

        # Path A (Local physical intent): h_next ATTACHED for physics grounding
        mu_phys, logstd_phys = self.pred.intent_to_action(h_t, h_next - h_t, a_prev)
        loss_act_local = gaussian_nll(mu_phys, logstd_phys, a_gt)

        # Path B1 (Visual goal intent): h_goal_vis DETACHED to block shortcut collapse
        mu_gvis, logstd_gvis = self.pred.intent_to_action(h_t, h_goal_vis.detach() - h_t, a_prev)
        loss_act_gvis = gaussian_nll(mu_gvis, logstd_gvis, a_gt)

        loss_act_gtxt = torch.zeros((), device=x_seq.device)
        loss_align = torch.zeros((), device=x_seq.device)
        if has_txt and h_goal_txt is not None:
            # Path B2 (Text goal intent): h_goal_txt ATTACHED + Platonic anchor
            mu_gtxt, logstd_gtxt = self.pred.intent_to_action(h_t, h_goal_txt - h_t, a_prev)
            loss_act_gtxt = gaussian_nll(mu_gtxt, logstd_gtxt, a_gt)
            loss_align = F.mse_loss(h_goal_txt, h_goal_vis.detach()) + 0.1 * F.mse_loss(
                h_goal_vis, h_goal_txt.detach()
            )

        loss_core = (
            loss_fwd
            + self.local_act_weight * loss_act_local
            + self.goal_act_weight * (loss_act_gvis + loss_act_gtxt)
            + self.align_weight * loss_align
            + self.sigreg_weight * loss_sigreg
            + self.sadl_weight * loss_sadl
        )

        metrics.update(
            {
                "loss_core": float(loss_core.detach().item()),
                "loss_fwd": float(loss_fwd.detach().item()),
                "loss_act_local": float(loss_act_local.detach().item()),
                "loss_act_gvis": float(loss_act_gvis.detach().item()),
                "loss_act_gtxt": float(loss_act_gtxt.detach().item()),
                "loss_align": float(loss_align.detach().item()),
                "erank_vis": effective_rank(torch.cat(h_vis_pool, dim=0)),
            }
        )
        if has_txt and h_goal_txt is not None:
            metrics["erank_txt"] = effective_rank(h_goal_txt)

        if not train_shader or self.shader is None:
            return loss_core, metrics

        # 5. Stage-2 Damped Rectified-Flow Neural Shader
        assert s_hat_1 is not None
        x_0 = batch.get("x_0", x_seq[:, 0])
        x_t = x_seq[:, 0]
        x_next = x_seq[:, 1]

        z_in = damp_grad(s_hat_1, gamma)
        keep_z = torch.rand(B, 1, device=x_t.device) > 0.15
        z_cond = torch.where(keep_z, z_in, self.null_z_emb.expand(B, -1).to(z_in.dtype))

        sig_c = torch.rand(B, 1, 1, 1, device=x_t.device, dtype=x_t.dtype) * 0.15
        x_prev_aug = (1.0 - sig_c) * x_t + sig_c * torch.randn_like(x_t)
        x_prev_aug = x_prev_aug * (torch.rand(B, 1, 1, 1, device=x_t.device) > 0.15).to(x_t.dtype)
        x_anchor_aug = x_0 * (torch.rand(B, 1, 1, 1, device=x_t.device) > 0.20).to(x_t.dtype)

        tau = torch.sigmoid(torch.randn(B, 1, 1, 1, device=x_t.device, dtype=x_t.dtype))
        x_noise = torch.randn_like(x_next)
        x_tau = (1.0 - tau) * x_noise + tau * x_next
        v_pred = self.shader(
            x_tau,
            tau.view(-1),
            z_cond=z_cond,
            x_prev=x_prev_aug,
            x_anchor=x_anchor_aug,
        )
        loss_shader = F.mse_loss(v_pred, x_next - x_noise)
        metrics["loss_shader"] = float(loss_shader.detach().item())
        return loss_core + loss_shader, metrics

"""Exact Epps-Pulley SIGReg (arXiv:2511.08544) & Exact SADL (arXiv:2611.21596).

All covariance, Cholesky, and log-determinant operations run strictly in FP32
with autocast disabled to guarantee numerical stability and zero collapse drift.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


def _gather_with_grad(x: torch.Tensor) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        import torch.distributed.nn.functional as dist_fn

        return torch.cat(dist_fn.all_gather(x), dim=0)
    return x


@torch.no_grad()
def effective_rank(U: torch.Tensor, eps: float = 1e-12) -> float:
    """Roy-Vetterli Shannon effective rank exp(-sum p_i log p_i) of centered U."""
    Uf = U.detach().float()
    Uc = Uf - Uf.mean(dim=0, keepdim=True)
    # Use singular values of Uc (equivalent to sqrt eigenvalues of covariance)
    s = torch.linalg.svdvals(Uc)
    lam = s.pow(2)
    total = lam.sum().clamp_min(eps)
    p = (lam / total).clamp_min(eps)
    entropy = -(p * torch.log(p)).sum()
    return float(torch.exp(entropy).item())


class EppsPulleySIGReg(nn.Module):
    """LeJEPA SIGReg: 1D Cramér-Wold sketched Epps-Pulley isotropic Gaussian test.

    Matches `galilai-group/lejepa` & `lucas-maes/le-wm` (`num_slices=1024`,
    `num_knots=17`, `t_max=3.0`, symmetry-doubled trapezoidal integration) and
    computes SADL's normalized demand readout `q_reg = clip(1 - D(Z)/D(0), 0, 1)`.
    """

    def __init__(
        self,
        num_slices: int = 1024,
        num_knots: int = 17,
        t_max: float = 3.0,
    ) -> None:
        super().__init__()
        self.num_slices = num_slices
        self.num_knots = num_knots
        self.t_max = t_max

        t = torch.linspace(0.0, t_max, num_knots, dtype=torch.float32)
        dt = t_max / (num_knots - 1)
        phi = torch.exp(-0.5 * t.pow(2))
        weights = torch.full((num_knots,), 2.0 * dt, dtype=torch.float32)
        weights[0] = dt
        weights[-1] = dt
        combined_weights = weights * phi

        # Analytical D(0) per sample-scaled statistic:
        # At Z=0, cos(0)=1, sin(0)=0 -> err = (1 - phi(t))^2.
        zero_integral = float(((1.0 - phi).pow(2) * combined_weights).sum().item())

        self.register_buffer("t_grid", t)
        self.register_buffer("phi", phi)
        self.register_buffer("combined_weights", combined_weights)
        self.zero_integral = zero_integral

    def forward(
        self,
        Z: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=Z.device.type, enabled=False):
            Zf = _gather_with_grad(Z).float()  # [N, D]
            N, D = Zf.shape
            device = Zf.device

            W = torch.randn(D, self.num_slices, device=device, dtype=torch.float32, generator=generator)
            W = F.normalize(W, dim=0)
            proj = Zf @ W  # [N, K]

            angles = proj.unsqueeze(-1) * self.t_grid.view(1, 1, -1)  # [N, K, M]
            ecf_real = torch.cos(angles).mean(dim=0)  # [K, M]
            ecf_imag = torch.sin(angles).mean(dim=0)  # [K, M]

            err = (ecf_real - self.phi.unsqueeze(0)).pow(2) + ecf_imag.pow(2)
            ep_int = (err * self.combined_weights.unsqueeze(0)).sum(dim=-1).mean()

            loss_sigreg = float(N) * ep_int
            # D(Z) / D(0) = (N * ep_int) / (N * zero_integral) = ep_int / zero_integral
            q_reg = (1.0 - ep_int.detach() / max(self.zero_integral, 1e-12)).clamp(0.0, 1.0)
            return loss_sigreg, q_reg


class ExactSADLLoss(nn.Module):
    """Exact SADL loss from `arXiv:2611.21596` (Eqs. 2-10, `zju3dv/SADL`).

    Uses:
    - Finite-SNR log-determinant excitation capacity F_exc(U) with population cov (1/N)
    - Regularized-CCA log-determinant transmission capacity F_tr(H, sg(Z)) with
      scale-adaptive ridge tau_U = max(tr(Sigma_U)/d_U, eps) (autograd kept through tau_H)
    - Demand q = q_reg^(1-alpha) * F_exc(sg(Z))^alpha
    - Supply k = min(F_exc(H), F_tr(H, sg(Z)))
    - Hinge S = [log(q + eps) - log(k + eps)]_+^2
    """

    def __init__(
        self,
        snr: float = 9.0,
        ridge: float = 1e-3,
        demand_alpha: float = 0.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.snr = snr
        self.ridge = ridge
        self.demand_alpha = demand_alpha
        self.eps = eps

    def _f_exc(self, U: torch.Tensor, Uc: torch.Tensor) -> torch.Tensor:
        N, D = U.shape
        m = min(D, max(N - 1, 1))
        e_u = (U.pow(2).sum() / max(N * D, 1)).clamp_min(self.eps)
        # Use smaller Gram matrix for exact same non-zero spectrum & logdet(I + snr * Sigma / e_u)
        if N >= D:
            mat = (Uc.T @ Uc) / float(N)
            dim = D
        else:
            mat = (Uc @ Uc.T) / float(N)
            dim = N
        eye = torch.eye(dim, device=U.device, dtype=torch.float32)
        scaled = eye + (self.snr / e_u) * mat
        # Symmetrize for numerical safety before Cholesky
        scaled = 0.5 * (scaled + scaled.T)
        L = torch.linalg.cholesky(scaled)
        logdet = 2.0 * torch.log(torch.diagonal(L).clamp_min(self.eps)).sum()
        denom = float(m) * math.log(1.0 + self.snr * float(D) / float(m))
        return (logdet / max(denom, self.eps)).clamp(0.0, 1.0)

    def _f_tr_cca(self, Hc: torch.Tensor, Zc: torch.Tensor) -> torch.Tensor:
        N, d_h = Hc.shape
        d_z = Zc.shape[1]
        m = min(d_h, d_z, max(N - 1, 1))

        sigma_h = (Hc.T @ Hc) / float(N)
        sigma_z = (Zc.T @ Zc) / float(N)
        sigma_hz = (Hc.T @ Zc) / float(N)

        # Keep autograd through tau_h for scale-invariant backward pass!
        tau_h = (torch.diagonal(sigma_h).sum() / float(d_h)).clamp_min(self.eps)
        tau_z = (torch.diagonal(sigma_z).sum() / float(d_z)).clamp_min(self.eps)

        eye_h = torch.eye(d_h, device=Hc.device, dtype=torch.float32)
        eye_z = torch.eye(d_z, device=Hc.device, dtype=torch.float32)

        a_h = sigma_h + (self.ridge * tau_h) * eye_h
        a_z = sigma_z + (self.ridge * tau_z) * eye_z
        a_h = 0.5 * (a_h + a_h.T)
        a_z = 0.5 * (a_z + a_z.T)

        L_h = torch.linalg.cholesky(a_h)
        L_z = torch.linalg.cholesky(a_z)

        # K = L_h^{-1} sigma_hz L_z^{-T}
        tmp = torch.linalg.solve_triangular(L_h, sigma_hz, upper=False)
        K = torch.linalg.solve_triangular(L_z, tmp.T, upper=False).T

        if d_h <= d_z:
            G = K @ K.T
            r = d_h
        else:
            G = K.T @ K
            r = d_z
        eye_r = torch.eye(r, device=Hc.device, dtype=torch.float32)
        M = eye_r + self.snr * G
        M = 0.5 * (M + M.T)
        L_m = torch.linalg.cholesky(M)
        logdet = 2.0 * torch.log(torch.diagonal(L_m).clamp_min(self.eps)).sum()
        denom = float(m) * math.log(1.0 + self.snr)
        return (logdet / max(denom, self.eps)).clamp(0.0, 1.0)

    def forward(
        self,
        H: torch.Tensor,
        Z: torch.Tensor,
        q_reg: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=H.device.type, enabled=False):
            Hf = _gather_with_grad(H).float()
            Zf = _gather_with_grad(Z.detach()).float()

            Hc = Hf - Hf.mean(dim=0, keepdim=True)
            Zc = Zf - Zf.mean(dim=0, keepdim=True)

            f_exc_h = self._f_exc(Hf, Hc)
            with torch.no_grad():
                f_exc_z = self._f_exc(Zf, Zc)
            f_tr = self._f_tr_cca(Hc, Zc)

            q_r = q_reg.detach().float().clamp(0.0, 1.0)
            q = (q_r.pow(1.0 - self.demand_alpha) * f_exc_z.pow(self.demand_alpha)).clamp(0.0, 1.0)
            k = torch.minimum(f_exc_h, f_tr)

            loss = F.relu(torch.log(q + self.eps) - torch.log(k + self.eps)).pow(2)
            stats = {
                "sadl_loss": float(loss.detach().item()),
                "sadl_q": float(q.detach().item()),
                "sadl_k": float(k.detach().item()),
                "sadl_q_reg": float(q_r.item()),
                "sadl_f_exc_h": float(f_exc_h.detach().item()),
                "sadl_f_exc_z": float(f_exc_z.detach().item()),
                "sadl_f_tr": float(f_tr.detach().item()),
                "sadl_k_over_q": float((k.detach() / (q.detach() + self.eps)).item()),
            }
            return loss, stats


def pdf_proxy_sadl_loss(
    H: torch.Tensor,
    Z: torch.Tensor,
    q_reg: torch.Tensor,
    ridge: float = 1e-3,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Diagnostic copy of the approximate proxy from `newjepa.pdf` p. 13 (for Exp 1 comparison)."""
    with torch.amp.autocast(device_type=H.device.type, enabled=False):
        Hf, Zf = H.float(), Z.detach().float()
        Hc, Zc = Hf - Hf.mean(0, keepdim=True), Zf - Zf.mean(0, keepdim=True)

        def f_exc(U: torch.Tensor, Uc: torch.Tensor) -> torch.Tensor:
            cov = (Uc.T @ Uc) / max(U.shape[0] - 1, 1)
            return (Uc.pow(2).sum() / (U.pow(2).sum() + eps)) * (
                cov.trace().pow(2) / (cov.pow(2).sum() * U.shape[1] + eps)
            )

        eye = ridge * torch.eye(Hc.shape[1], device=H.device, dtype=torch.float32)
        f_tr = (Hc @ torch.linalg.solve(Hc.T @ Hc + eye, Hc.T @ Zc)).pow(2).sum() / (
            Zc.pow(2).sum() + eps
        )
        q = (f_exc(Zf, Zc) * q_reg.detach().float()).clamp_min(0.0).sqrt()
        k = torch.minimum(f_exc(Hf, Hc), f_tr)
        return F.relu(torch.log(q + eps) - torch.log(k + eps)).pow(2)

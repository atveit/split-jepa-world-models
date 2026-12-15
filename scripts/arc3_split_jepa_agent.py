#!/usr/bin/env python3
"""100% Black-Box, Zero-Leakage, Zero-LLM Split-JEPA World-Model Agent & 4-Arm ARC-AGI-3 Benchmark.

Sacred Integrity & Anti-Cheat Guarantee:
  - NEVER reads, opens, greps, or inspects any downloaded ARC-AGI-3 game source file.
  - Downloaded ARC-AGI-3 environments are isolated strictly inside `/tmp/arc3_envs`
    (recordings in `/tmp/arc3_recordings`).
  - The agent receives ONLY `(64x64)` 16-color frames, `available_actions`,
    `levels_completed`, `win_levels`, and `state` from `env.observation_space` / `env.step()` / `env.reset()`.
  - Pretraining uses 100% synthetic, disjoint procedural 2D grid worlds (Maze+Key+Door,
    Sokoban Crates, Click-to-Toggle / Lights-Out Switches, Moving Hazard + Teleport + Counter Bar).
  - Official RHAE %, levels completed, environments completed, and per-tag scores are
    computed strictly by the official `arc_agi` `Arcade` / `ScorecardManager`.

4 Controlled Benchmark Arms (identical per-level and per-game action budgets):
  - Arm 0 (`random`):                  Uniform random over `available_actions` (+ random (x, y) for ACTION6).
  - Arm 1 (`tabular_bfs`):             Visual connected-component click extractor + episodic graph +
                                       no-op/fatal pruning + shortest-path BFS (NO neural JEPA).
  - Arm 2 (`split_jepa_online`):       Fresh ~15M `ARC3SplitJEPA` per game + online Mode 0 learning +
                                       Spatial-64 non-local milestones + cross-level transfer.
  - Arm 3 (`split_jepa_prior_online`): Disjoint procedural-2D pretrained `ARC3SplitJEPA` (FP16 ckpt) +
                                       online Mode 0 adaptation + Spatial-64 milestones + cross-level transfer.

Outputs (under `artifacts/`):
  - `artifacts/arc3_split_jepa_report.json`
  - `artifacts/arc3_split_jepa/profile_arc3.json`
  - `artifacts/arc3_split_jepa/arc3_split_jepa_15m_fp16.pt`
  - `artifacts/fig_arc3_split_jepa_rhae.png`
  - `artifacts/fig_arc3_solved_rollouts.png`
"""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import logging
import math
import os
import pathlib
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

try:
    from scipy import ndimage as _scipy_ndimage
    HAS_SCIPY = True
except ImportError:
    _scipy_ndimage = None
    HAS_SCIPY = False

import arc_agi
from arc_agi import Arcade, EnvironmentInfo, EnvironmentScorecard, OperationMode
from arc_agi.rendering import COLOR_MAP as ARC_COLOR_MAP, hex_to_rgb
from arcengine import FrameDataRaw, GameAction, GameState

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
for _p in (str(ROOT_DIR / "src"), str(ROOT_DIR), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from split_jepa.sadl_sigreg import EppsPulleySIGReg, ExactSADLLoss, effective_rank
    HAS_REPO_SIGREG = True
except Exception:
    HAS_REPO_SIGREG = False


# =============================================================================
# Paths, Constants & Deterministic Seeding
# =============================================================================
ARC_ENV_DIR = "/tmp/arc3_envs"
ARC_REC_DIR = "/tmp/arc3_recordings"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
SUB_ART_DIR = ARTIFACTS_DIR / "arc3_split_jepa"
CKPT_PATH_DEFAULT = SUB_ART_DIR / "arc3_split_jepa_15m_fp16.pt"
PROFILE_PATH_DEFAULT = SUB_ART_DIR / "profile_arc3.json"
REPORT_PATH_DEFAULT = ARTIFACTS_DIR / "arc3_split_jepa_report.json"
FIG_RHAE_PATH_DEFAULT = ARTIFACTS_DIR / "fig_arc3_split_jepa_rhae.png"
FIG_ROLLOUTS_PATH_DEFAULT = ARTIFACTS_DIR / "fig_arc3_solved_rollouts.png"

NUM_COLORS = 16
GRID_SIZE = 64
NUM_PATCHES = 64  # 8 x 8 spatial patches of 8x8 pixels each
NUM_ACTIONS = 8   # GameAction 0..7

# Canonical palette LUT [16, 3] uint8 from official arc_agi.rendering.COLOR_MAP
PALETTE_RGB = np.zeros((NUM_COLORS, 3), dtype=np.uint8)
for _c in range(NUM_COLORS):
    PALETTE_RGB[_c] = hex_to_rgb(ARC_COLOR_MAP.get(_c, "#000000FF"))

ARM_ORDER = [
    "random",
    "tabular_bfs",
    "split_jepa_online",
    "split_jepa_prior_online",
]
ARM_LABELS = {
    "random": "Arm 0: Random",
    "tabular_bfs": "Arm 1: Tabular Graph-BFS\n(No Neural JEPA)",
    "split_jepa_online": "Arm 2: Split-JEPA\n(Online Scratch)",
    "split_jepa_prior_online": "Arm 3: Split-JEPA\n(2D Prior + Online)",
}
ARM_SHORT_LABELS = {
    "random": "Random",
    "tabular_bfs": "Tabular BFS",
    "split_jepa_online": "Split-JEPA (Scratch)",
    "split_jepa_prior_online": "Split-JEPA (Prior+Online)",
}
ARM_COLORS = {
    "random": "#94A3B8",
    "tabular_bfs": "#F59E0B",
    "split_jepa_online": "#3B82F6",
    "split_jepa_prior_online": "#10B981",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_str: str = "auto") -> torch.device:
    if device_str != "auto":
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def get_amp_dtype(device: torch.device) -> Tuple[bool, torch.dtype]:
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16
        return True, torch.float16
    return False, torch.float32


# =============================================================================
# Fallback SIGReg / Queue-SADL (if split_jepa package not importable)
# =============================================================================
if not HAS_REPO_SIGREG:
    @torch.no_grad()
    def effective_rank(U: torch.Tensor, eps: float = 1e-12) -> float:
        Uf = U.detach().float()
        Uc = Uf - Uf.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(Uc)
        lam = s.pow(2)
        p = (lam / lam.sum().clamp_min(eps)).clamp_min(eps)
        return float(torch.exp(-(p * torch.log(p)).sum()).item())

    class EppsPulleySIGReg(nn.Module):
        def __init__(self, num_slices: int = 512, num_knots: int = 17, t_max: float = 3.0) -> None:
            super().__init__()
            self.num_slices = num_slices
            t = torch.linspace(0.0, t_max, num_knots, dtype=torch.float32)
            dt = t_max / (num_knots - 1)
            phi = torch.exp(-0.5 * t.pow(2))
            w = torch.full((num_knots,), 2.0 * dt, dtype=torch.float32)
            w[0] = dt
            w[-1] = dt
            self.register_buffer("t_grid", t)
            self.register_buffer("phi", phi)
            self.register_buffer("combined_weights", w * phi)
            self.zero_integral = float(((1.0 - phi).pow(2) * w * phi).sum().item())

        def forward(self, Z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            with torch.amp.autocast(device_type=Z.device.type, enabled=False):
                Zf = Z.float()
                N, D = Zf.shape
                W = F.normalize(torch.randn(D, self.num_slices, device=Zf.device), dim=0)
                angles = (Zf @ W).unsqueeze(-1) * self.t_grid.view(1, 1, -1)
                c = torch.cos(angles).mean(dim=0)
                s = torch.sin(angles).mean(dim=0)
                err = (c - self.phi.view(1, -1)).pow(2) + s.pow(2)
                stat = (err * self.combined_weights.view(1, -1)).sum(dim=-1)
                loss = stat.mean() * float(N)
                q_reg = (1.0 - stat.mean().detach() / max(self.zero_integral, 1e-8)).clamp(0.0, 1.0)
                return loss, q_reg


class QueueSADLSIGReg(nn.Module):
    """Queue-backed Epps-Pulley SIGReg + Spectral Diversity (Queue-SADL) regularizer.

    Maintains a FIFO queue of detached latents so even small online batches (B=16..32)
    enforce isotropic full-rank geometry without dimensional collapse.
    """

    def __init__(self, d_model: int, queue_size: int = 1024, num_slices: int = 512) -> None:
        super().__init__()
        self.d_model = d_model
        self.queue_size = queue_size
        self.sigreg = EppsPulleySIGReg(num_slices=num_slices, num_knots=17, t_max=3.0)
        self.register_buffer("queue", F.normalize(torch.randn(queue_size, d_model), dim=-1) * math.sqrt(d_model))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("queue_filled", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def enqueue(self, z: torch.Tensor) -> None:
        zf = z.detach().float()
        B = zf.shape[0]
        if B == 0:
            return
        if B >= self.queue_size:
            self.queue.copy_(zf[-self.queue_size:])
            self.queue_ptr.zero_()
            self.queue_filled.fill_(self.queue_size)
            return
        ptr = int(self.queue_ptr.item())
        end = ptr + B
        if end <= self.queue_size:
            self.queue[ptr:end].copy_(zf)
        else:
            first = self.queue_size - ptr
            self.queue[ptr:].copy_(zf[:first])
            self.queue[: B - first].copy_(zf[first:])
        self.queue_ptr.fill_(end % self.queue_size)
        self.queue_filled.fill_(min(self.queue_size, int(self.queue_filled.item()) + B))

    def forward(self, z_live: torch.Tensor, h_pred: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=z_live.device.type, enabled=False):
            zf = z_live.float()
            n_q = int(self.queue_filled.item())
            if n_q >= 32:
                q_ctx = self.queue[: min(n_q, 512)].detach()
                z_all = torch.cat([zf, q_ctx], dim=0)
            else:
                z_all = zf

            # Preserve Epps-Pulley O(N) scaling on z_live (scaled cleanly by 1/sqrt(N) so gradient stays strong!)
            sig_loss, q_reg = self.sigreg(z_all)
            sig_loss_scaled = sig_loss / math.sqrt(max(float(z_all.shape[0]), 1.0))

            # Anti-collapse VICReg / Queue-SADL variance floor & off-diagonal decorrelation on live+queue
            zc = z_all - z_all.mean(dim=0, keepdim=True)
            std_z = torch.sqrt((zc.pow(2).sum(dim=0) / max(zc.shape[0] - 1, 1)) + 1e-4)
            var_loss = F.relu(1.0 - std_z).pow(2).mean()
            cov_z = (zc.T @ zc) / max(zc.shape[0] - 1, 1)
            off_diag = cov_z - torch.diag(torch.diag(cov_z))
            cov_loss = off_diag.pow(2).sum() / float(self.d_model)

            # SADL supply >= demand on predicted latent h_pred
            sadl_loss = torch.zeros((), device=zf.device, dtype=torch.float32)
            if h_pred is not None and h_pred.shape[0] >= 4:
                hf = h_pred.float()
                hc = hf - hf.mean(dim=0, keepdim=True)
                std_h = torch.sqrt((hc.pow(2).sum(dim=0) / max(hc.shape[0] - 1, 1)) + 1e-4)
                sadl_loss = F.relu(std_z.detach() - std_h).pow(2).mean() + 0.5 * F.relu(1.0 - std_h).pow(2).mean()

            total = 0.25 * sig_loss_scaled + 2.0 * var_loss + 0.05 * cov_loss + 1.0 * sadl_loss
            stats = {
                "sigreg": float(sig_loss_scaled.detach().item()),
                "q_reg": float(q_reg.detach().item()),
                "sadl": float(sadl_loss.detach().item()),
                "var_loss": float(var_loss.detach().item()),
            }
            return total, stats


# =============================================================================
# 1. Disjoint Procedural 2D Grid-World Generator (100% Synthetic, Zero Leakage)
# =============================================================================
class ProceduralGridWorldGenerator:
    """Fast pure-NumPy generator of 4 synthetic 64x64 16-color interactive 2D grid worlds.

    Covers Core Knowledge priors with ZERO overlap with any ARC-AGI-3 game code:
      (a) Maze + Key + Locked Door + Moving Avatar (ACTION1..4)
      (b) Pushable Crate / Sokoban Targets (ACTION1..4)
      (c) Click-to-Toggle Tiles / Lights-Out / Linked Color Switches (ACTION6 (x,y))
      (d) Moving Hazard + Teleport Pad + Bridge Switch + Counter Bar (ACTION1..6)
    """

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)

    def _sample_palette(self, k: int) -> np.ndarray:
        return self.rng.choice(NUM_COLORS, size=k, replace=False).astype(np.uint8)

    @staticmethod
    def _render_grid(logical: np.ndarray, hud_val: int, hud_max: int, hud_colors: Tuple[int, int, int]) -> np.ndarray:
        """Render a logical HxW tile grid into a crisp 64x64 uint8 canvas with optional HUD bar."""
        H, W = logical.shape
        canvas = np.full((GRID_SIZE, GRID_SIZE), hud_colors[0], dtype=np.uint8)
        cell = min(56 // H, 60 // W)
        cell = max(cell, 3)
        ox = (GRID_SIZE - W * cell) // 2
        oy = 4 + (56 - H * cell) // 2
        # Vectorized Kronecker upsample
        up = np.repeat(np.repeat(logical, cell, axis=0), cell, axis=1)
        canvas[oy : oy + H * cell, ox : ox + W * cell] = up
        # Top HUD progress/counter bar (rows 1..3)
        bar_w = 48
        bar_x0 = 8
        canvas[1:3, bar_x0 : bar_x0 + bar_w] = hud_colors[1]
        if hud_max > 0 and hud_val > 0:
            fill_w = min(bar_w, int(round(bar_w * (hud_val / float(hud_max)))))
            if fill_w > 0:
                canvas[1:3, bar_x0 : bar_x0 + fill_w] = hud_colors[2]
        return canvas

    @staticmethod
    def _tile_to_pixel_center(r: int, c: int, H: int, W: int) -> Tuple[int, int]:
        cell = max(min(56 // H, 60 // W), 3)
        ox = (GRID_SIZE - W * cell) // 2
        oy = 4 + (56 - H * cell) // 2
        x = min(63, max(0, ox + c * cell + cell // 2))
        y = min(63, max(0, oy + r * cell + cell // 2))
        return int(x), int(y)

    def _rollout_maze_key_door(self, steps: int) -> List[Tuple[np.ndarray, int, int, int, np.ndarray]]:
        H = int(self.rng.choice([8, 9, 10]))
        W = H
        pal = self._sample_palette(8)
        c_bg, c_wall, c_floor, c_player, c_key, c_door_lock, c_door_open, c_goal = [int(x) for x in pal]
        grid = np.full((H, W), c_floor, dtype=np.uint8)
        grid[0, :] = c_wall
        grid[-1, :] = c_wall
        grid[:, 0] = c_wall
        grid[:, -1] = c_wall
        # Random interior obstacles
        for _ in range(int(H * W * 0.14)):
            grid[int(self.rng.integers(1, H - 1)), int(self.rng.integers(1, W - 1))] = c_wall

        free = list(zip(*np.where(grid == c_floor)))
        if len(free) < 6:
            return []
        idx = self.rng.choice(len(free), size=4, replace=False)
        pr, pc = free[idx[0]]
        kr, kc = free[idx[1]]
        dr, dc = free[idx[2]]
        gr, gc = free[idx[3]]
        has_key = False
        door_open = False
        hud_c = (c_bg, c_wall, c_key)

        def render() -> np.ndarray:
            g = grid.copy()
            g[gr, gc] = c_goal
            g[dr, dc] = c_door_open if door_open else c_door_lock
            if not has_key:
                g[kr, kc] = c_key
            g[pr, pc] = c_player
            return self._render_grid(g, 1 if has_key else 0, 1, hud_c)

        dirs = {1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}
        out = []
        f_cur = render()
        for _ in range(steps):
            # Bias 40% toward key/door/goal so non-local events happen frequently
            if self.rng.random() < 0.45:
                tr, tc = (kr, kc) if not has_key else ((dr, dc) if not door_open else (gr, gc))
                cand = []
                if tr < pr:
                    cand.append(1)
                elif tr > pr:
                    cand.append(2)
                if tc < pc:
                    cand.append(3)
                elif tc > pc:
                    cand.append(4)
                act = int(self.rng.choice(cand)) if cand else int(self.rng.integers(1, 5))
            else:
                act = int(self.rng.integers(1, 5))
            dy, dx = dirs[act]
            nr, nc = pr + dy, pc + dx
            if 0 <= nr < H and 0 <= nc < W and grid[nr, nc] != c_wall:
                if (nr, nc) == (dr, dc) and not door_open:
                    if has_key:
                        door_open = True
                        pr, pc = nr, nc
                else:
                    pr, pc = nr, nc
                    if not has_key and (pr, pc) == (kr, kc):
                        has_key = True
                        door_open = True  # Remote door unlocks when key is collected!
            f_next = render()
            out.append((f_cur, act, 0, 0, f_next))
            f_cur = f_next
        return out

    def _rollout_sokoban(self, steps: int) -> List[Tuple[np.ndarray, int, int, int, np.ndarray]]:
        H = int(self.rng.choice([7, 8, 9]))
        W = H
        pal = self._sample_palette(8)
        c_bg, c_wall, c_floor, c_player, c_crate, c_target, c_crate_on, c_hud = [int(x) for x in pal]
        grid = np.full((H, W), c_floor, dtype=np.uint8)
        grid[0, :] = c_wall
        grid[-1, :] = c_wall
        grid[:, 0] = c_wall
        grid[:, -1] = c_wall
        for _ in range(int(H * W * 0.08)):
            grid[int(self.rng.integers(2, H - 2)), int(self.rng.integers(2, W - 2))] = c_wall

        interior = [(r, c) for r in range(2, H - 2) for c in range(2, W - 2) if grid[r, c] == c_floor]
        if len(interior) < 5:
            return []
        n_boxes = 2
        picks = self.rng.choice(len(interior), size=1 + 2 * n_boxes, replace=False)
        pr, pc = interior[picks[0]]
        boxes = [list(interior[picks[1 + i]]) for i in range(n_boxes)]
        targets = {tuple(interior[picks[1 + n_boxes + i]]) for i in range(n_boxes)}
        hud_c = (c_bg, c_wall, c_hud)

        def render() -> np.ndarray:
            g = grid.copy()
            for tr, tc in targets:
                g[tr, tc] = c_target
            on_count = 0
            for br, bc in boxes:
                if (br, bc) in targets:
                    g[br, bc] = c_crate_on
                    on_count += 1
                else:
                    g[br, bc] = c_crate
            g[pr, pc] = c_player
            return self._render_grid(g, on_count, n_boxes, hud_c)

        dirs = {1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}
        out = []
        f_cur = render()
        for _ in range(steps):
            act = int(self.rng.integers(1, 5))
            dy, dx = dirs[act]
            nr, nc = pr + dy, pc + dx
            if 0 <= nr < H and 0 <= nc < W and grid[nr, nc] != c_wall:
                box_idx = next((i for i, b in enumerate(boxes) if b[0] == nr and b[1] == nc), -1)
                if box_idx == -1:
                    pr, pc = nr, nc
                else:
                    bnr, bnc = nr + dy, nc + dx
                    occ = any(b[0] == bnr and b[1] == bnc for b in boxes)
                    if 0 <= bnr < H and 0 <= bnc < W and grid[bnr, bnc] != c_wall and not occ:
                        boxes[box_idx] = [bnr, bnc]
                        pr, pc = nr, nc
            f_next = render()
            out.append((f_cur, act, 0, 0, f_next))
            f_cur = f_next
        return out

    def _rollout_click_switches(self, steps: int) -> List[Tuple[np.ndarray, int, int, int, np.ndarray]]:
        # Lights-out / linked remote color-switch tiles with ACTION6 (x, y)
        H = int(self.rng.choice([4, 5, 6]))
        W = H
        pal = self._sample_palette(6)
        c_bg, c_border, c_off, c_on, c_alt, c_hud = [int(x) for x in pal]
        mode = int(self.rng.integers(0, 3))  # 0=single+linked, 1=lights-out cross, 2=3-color cycle
        states = self.rng.integers(0, 2 if mode < 2 else 3, size=(H, W), dtype=np.int32)
        # Random remote pairing for mode 0 (teaches non-local click causality!)
        perm = self.rng.permutation(H * W)
        colors_lookup = np.array([c_off, c_on, c_alt], dtype=np.uint8)
        cell = min(52 // H, 56 // W)
        gap = 1
        total_h = H * cell + (H - 1) * gap
        total_w = W * cell + (W - 1) * gap
        oy = 6 + (54 - total_h) // 2
        ox = (GRID_SIZE - total_w) // 2

        def render() -> np.ndarray:
            canvas = np.full((GRID_SIZE, GRID_SIZE), c_bg, dtype=np.uint8)
            canvas[oy - 1 : oy + total_h + 1, ox - 1 : ox + total_w + 1] = c_border
            for r in range(H):
                for c in range(W):
                    y0 = oy + r * (cell + gap)
                    x0 = ox + c * (cell + gap)
                    canvas[y0 : y0 + cell, x0 : x0 + cell] = colors_lookup[states[r, c]]
            # HUD bar showing count of active tiles
            n_on = int((states == 1).sum())
            canvas[1:3, 8:56] = c_border
            fill = int(round(48 * n_on / float(H * W)))
            if fill > 0:
                canvas[1:3, 8 : 8 + fill] = c_hud
            return canvas

        out = []
        f_cur = render()
        for _ in range(steps):
            if self.rng.random() < 0.78:
                # Click inside a tile
                r = int(self.rng.integers(0, H))
                c = int(self.rng.integers(0, W))
                y0 = oy + r * (cell + gap)
                x0 = ox + c * (cell + gap)
                cy = int(y0 + self.rng.integers(0, cell))
                cx = int(x0 + self.rng.integers(0, cell))
                if mode == 0:
                    states[r, c] ^= 1
                    linked = int(perm[r * W + c])
                    lr, lc = divmod(linked, W)
                    states[lr, lc] ^= 1
                elif mode == 1:
                    for dr, dc in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < H and 0 <= nc < W:
                            states[nr, nc] ^= 1
                else:
                    states[r, c] = (states[r, c] + 1) % 3
            else:
                # Click background/border -> guaranteed no-op (teaches P_effect=0!)
                if self.rng.random() < 0.5:
                    cx = int(self.rng.integers(0, max(1, ox)))
                    cy = int(self.rng.integers(0, GRID_SIZE))
                else:
                    cx = int(self.rng.integers(0, GRID_SIZE))
                    cy = int(self.rng.integers(0, max(1, oy - 1)))
            f_next = render()
            out.append((f_cur, 6, cx, cy, f_next))
            f_cur = f_next
        return out

    def _rollout_hybrid_teleport_hazard(self, steps: int) -> List[Tuple[np.ndarray, int, int, int, np.ndarray]]:
        H = 8
        W = 8
        pal = self._sample_palette(9)
        c_bg, c_wall, c_floor, c_player, c_tp, c_haz, c_sw_off, c_sw_on, c_bridge = [int(x) for x in pal]
        grid = np.full((H, W), c_floor, dtype=np.uint8)
        grid[0, :] = c_wall
        grid[-1, :] = c_wall
        grid[:, 0] = c_wall
        grid[:, -1] = c_wall
        # Central chasm with toggleable bridge
        grid[1 : H - 1, W // 2] = c_wall
        bridge_r = int(self.rng.integers(2, H - 2))
        bridge_on = False

        pr, pc = int(self.rng.integers(1, H - 1)), 1
        tp1 = (1, 2)
        tp2 = (H - 2, W - 2)
        sw = (H - 2, 1)
        hz_r, hz_c, hz_dir = 2, W - 2, 1
        energy = steps
        hud_c = (c_bg, c_wall, c_sw_on)

        def render() -> np.ndarray:
            g = grid.copy()
            g[bridge_r, W // 2] = c_bridge if bridge_on else c_wall
            g[tp1[0], tp1[1]] = c_tp
            g[tp2[0], tp2[1]] = c_tp
            g[sw[0], sw[1]] = c_sw_on if bridge_on else c_sw_off
            g[hz_r, hz_c] = c_haz
            g[pr, pc] = c_player
            return self._render_grid(g, energy, steps, hud_c)

        dirs = {1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}
        out = []
        f_cur = render()
        for _ in range(steps):
            u = self.rng.random()
            cx, cy = 0, 0
            if u < 0.25:
                # ACTION6 click: either on switch (remote bridge toggles!) or elsewhere
                act = 6
                if self.rng.random() < 0.6:
                    cx, cy = self._tile_to_pixel_center(sw[0], sw[1], H, W)
                    bridge_on = not bridge_on
                else:
                    cx = int(self.rng.integers(0, GRID_SIZE))
                    cy = int(self.rng.integers(0, GRID_SIZE))
            elif u < 0.35:
                act = 5  # Wait/interact action (hazard patrols + energy ticks)
                if (pr, pc) == sw:
                    bridge_on = not bridge_on
            else:
                act = int(self.rng.integers(1, 5))
                dy, dx = dirs[act]
                nr, nc = pr + dy, pc + dx
                passable = (grid[nr, nc] != c_wall) or (bridge_on and nr == bridge_r and nc == W // 2)
                if 0 <= nr < H and 0 <= nc < W and passable:
                    pr, pc = nr, nc
                    if (pr, pc) == tp1:
                        pr, pc = tp2
                    elif (pr, pc) == tp2:
                        pr, pc = tp1
                    elif (pr, pc) == sw:
                        bridge_on = not bridge_on

            # Patrol hazard moves vertically
            nhz = hz_r + hz_dir
            if nhz <= 1 or nhz >= H - 2:
                hz_dir = -hz_dir
                nhz = hz_r + hz_dir
            hz_r = nhz
            if (pr, pc) == (hz_r, hz_c):
                pr, pc = 1, 1  # Respawn on hazard collision
            energy = max(0, energy - 1)
            f_next = render()
            out.append((f_cur, act, cx, cy, f_next))
            f_cur = f_next
        return out

    def generate_dataset(self, n_transitions: int) -> Dict[str, np.ndarray]:
        """Generate `n_transitions` balanced across all 4 procedural world families."""
        frames_t = np.empty((n_transitions, GRID_SIZE, GRID_SIZE), dtype=np.uint8)
        frames_next = np.empty((n_transitions, GRID_SIZE, GRID_SIZE), dtype=np.uint8)
        actions = np.empty((n_transitions,), dtype=np.int64)
        clicks = np.empty((n_transitions, 2), dtype=np.int64)
        families = np.empty((n_transitions,), dtype=np.int64)

        gens = [
            self._rollout_maze_key_door,
            self._rollout_sokoban,
            self._rollout_click_switches,
            self._rollout_hybrid_teleport_hazard,
        ]
        idx = 0
        ep_len = 20
        fam_i = 0
        while idx < n_transitions:
            fam = fam_i % len(gens)
            fam_i += 1
            rollout = gens[fam](ep_len)
            for f0, act, cx, cy, f1 in rollout:
                if idx >= n_transitions:
                    break
                frames_t[idx] = f0
                frames_next[idx] = f1
                actions[idx] = act
                clicks[idx, 0] = cx
                clicks[idx, 1] = cy
                families[idx] = fam
                idx += 1

        # Precompute exact 8x8 spatial change masks and effect labels
        diff = frames_t != frames_next
        delta_mask = diff.reshape(n_transitions, 8, 8, 8, 8).any(axis=(2, 4)).reshape(n_transitions, 64).astype(np.float32)
        effect = (delta_mask.sum(axis=1) > 0).astype(np.float32)
        return {
            "frames_t": frames_t,
            "frames_next": frames_next,
            "actions": actions,
            "clicks": clicks,
            "delta_mask": delta_mask,
            "effect": effect,
            "families": families,
        }


# =============================================================================
# 2. Exact D_4 Spatial + Color-Bijection Symmetry Augmentation (Vectorized GPU)
# =============================================================================
# D_4 directional action permutation table for actions 0..7 (1=U, 2=D, 3=L, 4=R)
# Applied ONLY during synthetic pretraining where 1..4 are U/D/L/R.
# rot90 k times CCW on (H, W): (y, x) -> (W-1-x, y)
# Up(-1,0)->Left(0,-1), Left(0,-1)->Down(1,0), Down(1,0)->Right(0,1), Right(0,1)->Up(-1,0)
_ROT90_ACT = [0, 3, 4, 2, 1, 5, 6, 7]
_HFLIP_ACT = [0, 1, 2, 4, 3, 5, 6, 7]


def apply_d4_color_augmentation(
    f0: torch.Tensor,
    f1: torch.Tensor,
    act: torch.Tensor,
    click: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply consistent D_4 spatial symmetry + random S_16 color permutation on GPU."""
    B = f0.shape[0]
    device = f0.device

    # Random color bijection per batch (shared across f0 and f1 for exact equivariance)
    perm = torch.randperm(NUM_COLORS, device=device, dtype=torch.long)
    f0 = perm[f0.long()]
    f1 = perm[f1.long()]

    # Random D_4 transform (shared per batch for maximum GPU throughput)
    k = random.randint(0, 3)
    do_hflip = random.random() < 0.5
    act_map = list(range(NUM_ACTIONS))
    cx = click[:, 0].clone()
    cy = click[:, 1].clone()

    for _ in range(k):
        f0 = torch.rot90(f0, k=1, dims=(1, 2))
        f1 = torch.rot90(f1, k=1, dims=(1, 2))
        # rot90 CCW: new_y = 63 - old_x, new_x = old_y
        new_cy = 63 - cx
        new_cx = cy
        cx, cy = new_cx, new_cy
        act_map = [_ROT90_ACT[a] for a in act_map]

    if do_hflip:
        f0 = torch.flip(f0, dims=(2,))
        f1 = torch.flip(f1, dims=(2,))
        cx = 63 - cx
        act_map = [_HFLIP_ACT[a] for a in act_map]

    act_lut = torch.tensor(act_map, device=device, dtype=torch.long)
    act_out = act_lut[act.long()]
    click_out = torch.stack([cx, cy], dim=-1)

    diff = (f0 != f1)
    delta_mask = diff.view(B, 8, 8, 8, 8).any(dim=2).any(dim=3).view(B, 64).float()
    return f0, f1, act_out, click_out, delta_mask


# =============================================================================
# 3. ARC3SplitJEPA (~15M Params, BF16): Spatial-64 + Recurrent-Depth 12L Core
# =============================================================================
class ResBlock2D(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.net(x))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, mlp_dim: int) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.ln1 = nn.LayerNorm(d_model, eps=1e-5)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
        self.fc1 = nn.Linear(d_model, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, d_model)

    def forward(self, x: torch.Tensor, cond_shift_scale: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        if cond_shift_scale is not None:
            shift, scale = cond_shift_scale
            h = h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        qkv = self.qkv(h).view(B, T, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(attn)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class Spatial64Encoder(nn.Module):
    """Exact 16-color one-hot 64x64 -> 8x8 spatial patch tokens p_t [B, 64, D] + global latent z_t [B, D]."""

    def __init__(self, d_model: int = 384, n_head: int = 6, mlp_dim: int = 1408, n_layers: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        # Exact direct patch skip preserves pixel-level color identity
        self.patch_skip = nn.Conv2d(NUM_COLORS, d_model, kernel_size=8, stride=8)
        # Lightweight 2D ResNet stem captures 1-2px sprites, borders & cross-patch adjacency
        self.stem = nn.Sequential(
            nn.Conv2d(NUM_COLORS, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            ResBlock2D(64),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            ResBlock2D(128),
            nn.Conv2d(128, d_model, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(8, d_model),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, 1 + NUM_PATCHES, d_model) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_head, mlp_dim) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.z_proj = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, grid_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """grid_idx: [B, 64, 64] integer tensor in 0..15."""
        B = grid_idx.shape[0]
        # Exact 16-color one-hot [B, 16, 64, 64]
        oh = F.one_hot(grid_idx.long().clamp(0, NUM_COLORS - 1), num_classes=NUM_COLORS)
        x = oh.permute(0, 3, 1, 2).to(dtype=self.patch_skip.weight.dtype)
        feat = self.patch_skip(x) + self.stem(x)  # [B, D, 8, 8]
        tokens = feat.flatten(2).transpose(1, 2)  # [B, 64, D]
        cls = self.cls_token.expand(B, -1, -1)
        h = torch.cat([cls, tokens], dim=1) + self.pos_embed
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_f(h)
        p_t = h[:, 1:]
        z_cat = torch.cat([h[:, 0], p_t.mean(dim=1), p_t.max(dim=1).values], dim=-1)
        z_t = self.z_proj(z_cat)
        return z_t, p_t


class ARC3SplitJEPA(nn.Module):
    """~15M-param Split-JEPA World Model for 64x64 16-color Interactive Grid Worlds.

    Architecture:
      - Spatial-64 Encoder: 2D ResNet + exact Conv(16, D, k=8, s=8) skip + 4L ViT -> (z_t, p_t)
      - Mode 0 Recurrent-Depth 12L Core: 4 Transformer layers unrolled x 3 recurrent iterations
        conditioned via AdaLN on (action_emb, sub-patch click_xy_emb, iter_emb) + spatial click
        marker injected directly onto the clicked 8x8 patch token!
      - Mode 0 Outputs: z_hat_next [B, D], p_hat_next [B, 64, D], delta_mask_logits [B, 64], effect_logit [B]
      - Mode 1 Inverse Dynamics Head: (p_t, p_{t+1}) -> action_logits [B, 8], click_patch_logits [B, 64]
    """

    def __init__(
        self,
        d_model: int = 384,
        n_head: int = 6,
        mlp_dim: int = 1280,
        enc_layers: int = 4,
        core_layers: int = 4,
        recurrent_iters: int = 3,
    ) -> None:
        super().__init__()
        self.config = {
            "d_model": d_model,
            "n_head": n_head,
            "mlp_dim": mlp_dim,
            "enc_layers": enc_layers,
            "core_layers": core_layers,
            "recurrent_iters": recurrent_iters,
            "effective_core_depth": core_layers * recurrent_iters,
        }
        self.d_model = d_model
        self.recurrent_iters = recurrent_iters

        self.encoder = Spatial64Encoder(d_model=d_model, n_head=n_head, mlp_dim=mlp_dim, n_layers=enc_layers)

        # Action + Spatial Click Conditioning
        self.action_emb = nn.Embedding(NUM_ACTIONS, d_model)
        self.click_patch_marker = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.click_xy_mlp = nn.Sequential(
            nn.Linear(4, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.iter_emb = nn.Embedding(recurrent_iters, d_model)
        self.cond_adaln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 2 * d_model),
        )
        self.core_pos = nn.Parameter(torch.randn(1, 1 + NUM_PATCHES, d_model) * 0.02)
        self.core_blocks = nn.ModuleList([TransformerBlock(d_model, n_head, mlp_dim) for _ in range(core_layers)])
        self.core_ln = nn.LayerNorm(d_model, eps=1e-5)

        # Mode 0 Prediction Heads
        self.next_z_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.next_p_head = nn.Linear(d_model, d_model)
        self.delta_mask_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.effect_head = nn.Sequential(
            nn.Linear(2 * d_model + 1, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        # Mode 1 Inverse Dynamics / Policy Prior Head
        self.inv_patch_proj = nn.Sequential(
            nn.Linear(3 * d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model // 2),
        )
        self.inv_action_head = nn.Linear(d_model // 2, NUM_ACTIONS)
        self.inv_click_patch_head = nn.Linear(d_model // 2, 1)

        # Queue-SADL + SIGReg anti-collapse regularizer
        self.regularizer = QueueSADLSIGReg(d_model=d_model, queue_size=1024, num_slices=512)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode(self, grid_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(grid_idx)

    def predict_mode0(
        self,
        z_t: torch.Tensor,
        p_t: torch.Tensor,
        action_id: torch.Tensor,
        click_xy: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Mode 0 Forward World-Model prediction from cached `(z_t, p_t)` + `(action, click_xy)`."""
        B = z_t.shape[0]
        device = z_t.device
        dtype = z_t.dtype

        act_e = self.action_emb(action_id.long().clamp(0, NUM_ACTIONS - 1))  # [B, D]
        is_click = (action_id == 6).to(dtype).unsqueeze(-1)                  # [B, 1]

        cx = click_xy[:, 0].float().clamp(0, 63)
        cy = click_xy[:, 1].float().clamp(0, 63)
        # Global coords + exact sub-patch offset (0..7)
        xy_feat = torch.stack([
            cx / 63.0 - 0.5,
            cy / 63.0 - 0.5,
            (cx % 8.0) / 7.0 - 0.5,
            (cy % 8.0) / 7.0 - 0.5,
        ], dim=-1).to(dtype)
        click_e = self.click_xy_mlp(xy_feat) * is_click  # [B, D]
        base_cond = act_e + click_e

        # Inject spatial click marker directly onto the clicked 8x8 patch token!
        p_in = p_t.clone()
        if (action_id == 6).any():
            patch_idx = ((cy.long() // 8) * 8 + (cx.long() // 8)).clamp(0, NUM_PATCHES - 1)
            batch_idx = torch.arange(B, device=device)
            marker = (self.click_patch_marker.to(dtype) + click_e) * is_click
            p_in[batch_idx, patch_idx] = p_in[batch_idx, patch_idx] + marker

        # Recurrent-Depth 12L Core (4 blocks x 3 iterations with input injection)
        inp_seq = torch.cat([z_t.unsqueeze(1), p_in], dim=1) + self.core_pos
        h = inp_seq
        for it in range(self.recurrent_iters):
            it_e = self.iter_emb(torch.full((B,), it, device=device, dtype=torch.long))
            shift, scale = self.cond_adaln(base_cond + it_e).chunk(2, dim=-1)
            if it > 0:
                h = h + 0.25 * inp_seq  # Residual input anchoring across recurrent depth
            for blk in self.core_blocks:
                h = blk(h, cond_shift_scale=(shift, scale))
        h = self.core_ln(h)

        z_hat_next = z_t + self.next_z_head(h[:, 0])
        p_hat_next = p_t + self.next_p_head(h[:, 1:])

        # Per-patch spatial change logits [B, 64]
        delta_in = torch.cat([p_hat_next - p_t, h[:, 1:]], dim=-1)
        delta_mask_logits = self.delta_mask_head(delta_in).squeeze(-1)

        # Global effect probability logit [B]
        max_delta = delta_mask_logits.max(dim=-1, keepdim=True).values
        eff_in = torch.cat([z_hat_next - z_t, base_cond, max_delta], dim=-1)
        effect_logit = self.effect_head(eff_in).squeeze(-1)

        return {
            "z_hat_next": z_hat_next,
            "p_hat_next": p_hat_next,
            "delta_mask_logits": delta_mask_logits,
            "effect_logit": effect_logit,
        }

    def predict_mode1_inverse(
        self,
        p_t: torch.Tensor,
        p_next: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mode 1 Inverse Dynamics: infer (action_id, click_patch) from `(p_t, p_{t+1})`."""
        feat = self.inv_patch_proj(torch.cat([p_t, p_next, p_next - p_t], dim=-1))  # [B, 64, D/2]
        inv_action_logits = self.inv_action_head(feat.mean(dim=1))                  # [B, 8]
        inv_patch_logits = self.inv_click_patch_head(feat).squeeze(-1)              # [B, 64]
        return inv_action_logits, inv_patch_logits

    def compute_loss(
        self,
        frames_t: torch.Tensor,
        actions: torch.Tensor,
        clicks: torch.Tensor,
        frames_next: torch.Tensor,
        delta_mask: torch.Tensor,
        effect: torch.Tensor,
        update_queue: bool = True,
        sigreg_weight: float = 0.10,
        inv_weight: float = 0.30,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        z_t, p_t = self.encode(frames_t)
        with torch.no_grad():
            z_next_tgt, p_next_tgt = self.encode(frames_next)

        out = self.predict_mode0(z_t, p_t, actions, clicks)

        # 1. Mode 0 Global Latent Prediction (Cosine + Smooth-L1 + In-Batch InfoNCE anti-collapse!)
        zh = out["z_hat_next"].float()
        zt = z_next_tgt.detach().float()
        cos_sim = F.cosine_similarity(zh, zt, dim=-1)
        loss_z = (1.0 - cos_sim).mean() + 0.25 * F.smooth_l1_loss(zh, zt)
        if zh.shape[0] >= 8:
            zh_n = F.normalize(zh, dim=-1)
            zt_n = F.normalize(zt, dim=-1)
            logits_nce = (zh_n @ zt_n.T) / 0.10
            labels_nce = torch.arange(zh.shape[0], device=frames_t.device)
            loss_nce = F.cross_entropy(logits_nce, labels_nce)
            loss_z = loss_z + 0.35 * loss_nce

        # 2. Mode 0 Dense Spatial-64 Patch Prediction
        loss_p = F.smooth_l1_loss(out["p_hat_next"].float(), p_next_tgt.detach().float())

        # 3. Spatial-64 Change Mask BCE (pos_weight=10) + Soft Dice Loss for sharp sparse delta masks
        pos_w = torch.tensor(10.0, device=frames_t.device)
        d_logits = out["delta_mask_logits"].float()
        dm_f = delta_mask.float()
        loss_delta_bce = F.binary_cross_entropy_with_logits(d_logits, dm_f, pos_weight=pos_w)
        d_prob = torch.sigmoid(d_logits)
        inter = (d_prob * dm_f).sum(dim=-1)
        denom = d_prob.sum(dim=-1) + dm_f.sum(dim=-1) + 1e-4
        loss_delta_dice = (1.0 - (2.0 * inter + 1e-4) / denom).mean()
        loss_delta = loss_delta_bce + 0.5 * loss_delta_dice

        # 4. Global Effect / No-Op Prediction BCE
        loss_effect = F.binary_cross_entropy_with_logits(out["effect_logit"].float(), effect.float())

        # 5. Mode 1 Inverse Dynamics (only on transitions with actual effect!)
        eff_mask = (effect > 0.5)
        loss_inv = torch.zeros((), device=frames_t.device, dtype=torch.float32)
        if eff_mask.any():
            inv_act_logits, inv_patch_logits = self.predict_mode1_inverse(p_t[eff_mask], p_next_tgt.detach()[eff_mask])
            loss_inv_act = F.cross_entropy(inv_act_logits.float(), actions[eff_mask].long())
            loss_inv = loss_inv_act
            click_eff = eff_mask & (actions == 6)
            if click_eff.any():
                # Compute target patch index for click transitions
                c_eff = clicks[click_eff]
                tgt_patch = ((c_eff[:, 1].long() // 8) * 8 + (c_eff[:, 0].long() // 8)).clamp(0, NUM_PATCHES - 1)
                _, inv_p_click = self.predict_mode1_inverse(p_t[click_eff], p_next_tgt.detach()[click_eff])
                loss_inv = loss_inv + 0.5 * F.cross_entropy(inv_p_click.float(), tgt_patch)

        # 6. Queue-SADL + Epps-Pulley SIGReg Anti-Collapse
        loss_reg, reg_stats = self.regularizer(z_t, h_pred=out["z_hat_next"])
        if update_queue:
            self.regularizer.enqueue(z_t)

        total = loss_z + 0.5 * loss_p + 1.0 * loss_delta + 1.0 * loss_effect + inv_weight * loss_inv + max(sigreg_weight, 0.25) * loss_reg

        with torch.no_grad():
            eff_pred = (torch.sigmoid(out["effect_logit"].float()) >= 0.5).float()
            eff_acc = float((eff_pred == effect.float()).float().mean().item())
            d_pred = (torch.sigmoid(out["delta_mask_logits"].float()) >= 0.5).float()
            tp = float((d_pred * delta_mask.float()).sum().item())
            fp = float((d_pred * (1.0 - delta_mask.float())).sum().item())
            fn = float(((1.0 - d_pred) * delta_mask.float()).sum().item())
            d_f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-6)

        metrics = {
            "loss": float(total.detach().item()),
            "loss_z": float(loss_z.detach().item()),
            "loss_p": float(loss_p.detach().item()),
            "loss_delta": float(loss_delta.detach().item()),
            "loss_effect": float(loss_effect.detach().item()),
            "loss_inv": float(loss_inv.detach().item()),
            "cos_sim": float(cos_sim.detach().mean().item()),
            "effect_acc": eff_acc,
            "delta_f1": d_f1,
            **reg_stats,
        }
        return total, metrics


def save_fp16_checkpoint(model: ARC3SplitJEPA, path: pathlib.Path, pretrain_summary: Dict[str, Any]) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    fp16_sd = {}
    for k, v in model.state_dict().items():
        if torch.is_floating_point(v):
            fp16_sd[k] = v.detach().cpu().half()
        else:
            fp16_sd[k] = v.detach().cpu()
    payload = {
        "config": model.config,
        "param_count": model.param_count(),
        "state_dict_fp16": fp16_sd,
        "pretrain_summary": pretrain_summary,
    }
    torch.save(payload, path)
    return path.stat().st_size / (1024.0 * 1024.0)


def load_fp16_checkpoint(path: pathlib.Path, device: torch.device) -> Tuple[ARC3SplitJEPA, Dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = ARC3SplitJEPA(
        d_model=cfg["d_model"],
        n_head=cfg["n_head"],
        mlp_dim=cfg["mlp_dim"],
        enc_layers=cfg["enc_layers"],
        core_layers=cfg["core_layers"],
        recurrent_iters=cfg["recurrent_iters"],
    )
    sd = {}
    for k, v in payload["state_dict_fp16"].items():
        sd[k] = v.float() if torch.is_floating_point(v) else v
    model.load_state_dict(sd, strict=True)
    model.to(device)
    return model, payload.get("pretrain_summary", {})


# =============================================================================
# 4. Pretraining Routine on Disjoint Synthetic 2D Grid Worlds
# =============================================================================
def pretrain_procedural_prior(
    device: torch.device,
    n_transitions: int,
    epochs: int,
    batch_size: int,
    seed: int,
    ckpt_path: pathlib.Path,
) -> Tuple[ARC3SplitJEPA, Dict[str, Any]]:
    t0 = time.perf_counter()
    print(f"[Pretrain] Generating {n_transitions:,} synthetic 2D grid-world transitions (4 families, zero ARC-AGI-3 leakage)...")
    gen = ProceduralGridWorldGenerator(seed=seed)
    data = gen.generate_dataset(n_transitions)
    gen_time = time.perf_counter() - t0
    print(f"[Pretrain] Generated {n_transitions:,} transitions in {gen_time:.2f}s (effect rate={data['effect'].mean():.3f})")

    n_val = max(256, min(2048, n_transitions // 10))
    n_train = n_transitions - n_val
    perm = np.random.default_rng(seed + 1).permutation(n_transitions)
    tr_idx, va_idx = perm[:n_train], perm[n_train:]

    tr_f0 = torch.from_numpy(data["frames_t"][tr_idx])
    tr_f1 = torch.from_numpy(data["frames_next"][tr_idx])
    tr_act = torch.from_numpy(data["actions"][tr_idx])
    tr_clk = torch.from_numpy(data["clicks"][tr_idx])
    tr_eff = torch.from_numpy(data["effect"][tr_idx])

    va_f0 = torch.from_numpy(data["frames_t"][va_idx])
    va_f1 = torch.from_numpy(data["frames_next"][va_idx])
    va_act = torch.from_numpy(data["actions"][va_idx])
    va_clk = torch.from_numpy(data["clicks"][va_idx])
    va_dm = torch.from_numpy(data["delta_mask"][va_idx])
    va_eff = torch.from_numpy(data["effect"][va_idx])

    model = ARC3SplitJEPA().to(device)
    n_params = model.param_count()
    use_amp, amp_dtype = get_amp_dtype(device)
    print(f"[Pretrain] ARC3SplitJEPA initialized: {n_params:,} params ({n_params/1e6:.2f}M) on {device} (amp={use_amp}, dtype={amp_dtype})")

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.02, betas=(0.9, 0.95))
    steps_per_epoch = max(1, (n_train + batch_size - 1) // batch_size)
    total_steps = max(1, epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=5e-5)

    t_train = time.perf_counter()
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n_train)
        ep_loss, ep_eff, ep_f1, ep_cos, n_b = 0.0, 0.0, 0.0, 0.0, 0
        for s in range(0, n_train, batch_size):
            b_idx = order[s : s + batch_size]
            if len(b_idx) < 8:
                continue
            f0 = tr_f0[b_idx].to(device, non_blocking=True)
            f1 = tr_f1[b_idx].to(device, non_blocking=True)
            act = tr_act[b_idx].to(device, non_blocking=True)
            clk = tr_clk[b_idx].to(device, non_blocking=True)
            eff = tr_eff[b_idx].to(device, non_blocking=True)

            # Exact D_4 + S_16 color permutation invariance augmentation
            f0, f1, act, clk, dm = apply_d4_color_augmentation(f0, f1, act, clk)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                loss, m = model.compute_loss(f0, act, clk, f1, dm, eff, update_queue=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            ep_loss += m["loss"]
            ep_eff += m["effect_acc"]
            ep_f1 += m["delta_f1"]
            ep_cos += m["cos_sim"]
            n_b += 1

        n_b = max(n_b, 1)
        history.append({
            "epoch": ep,
            "loss": round(ep_loss / n_b, 4),
            "effect_acc": round(ep_eff / n_b, 4),
            "delta_f1": round(ep_f1 / n_b, 4),
            "cos_sim": round(ep_cos / n_b, 4),
        })
        if ep == 1 or ep == epochs or ep % max(1, epochs // 4) == 0:
            print(
                f"  Epoch {ep:2d}/{epochs} | loss={ep_loss/n_b:.4f} | "
                f"cos={ep_cos/n_b:.4f} | eff_acc={ep_eff/n_b:.4f} | delta_f1={ep_f1/n_b:.4f}"
            )

    train_time = time.perf_counter() - t_train

    # Validation evaluation: Next-state R@1, Effect Acc, Delta-Mask F1, Inverse Action Acc, Effective Rank
    model.eval()
    val_z_pred, val_z_true = [], []
    val_eff_ok, val_eff_n = 0, 0
    val_tp, val_fp, val_fn = 0.0, 0.0, 0.0
    val_inv_ok, val_inv_n = 0, 0
    with torch.no_grad():
        for s in range(0, n_val, batch_size):
            f0 = va_f0[s : s + batch_size].to(device)
            f1 = va_f1[s : s + batch_size].to(device)
            act = va_act[s : s + batch_size].to(device)
            clk = va_clk[s : s + batch_size].to(device)
            dm = va_dm[s : s + batch_size].to(device)
            eff = va_eff[s : s + batch_size].to(device)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                z0, p0 = model.encode(f0)
                z1, p1 = model.encode(f1)
                out = model.predict_mode0(z0, p0, act, clk)
                inv_act_logits, _ = model.predict_mode1_inverse(p0, p1)

            val_z_pred.append(F.normalize(out["z_hat_next"].float(), dim=-1).cpu())
            val_z_true.append(F.normalize(z1.float(), dim=-1).cpu())

            epred = (torch.sigmoid(out["effect_logit"].float()) >= 0.5).float()
            val_eff_ok += int((epred == eff.float()).sum().item())
            val_eff_n += len(eff)

            dpred = (torch.sigmoid(out["delta_mask_logits"].float()) >= 0.5).float()
            val_tp += float((dpred * dm.float()).sum().item())
            val_fp += float((dpred * (1.0 - dm.float())).sum().item())
            val_fn += float(((1.0 - dpred) * dm.float()).sum().item())

            emask = eff > 0.5
            if emask.any():
                val_inv_ok += int((inv_act_logits[emask].argmax(dim=-1) == act[emask]).sum().item())
                val_inv_n += int(emask.sum().item())

    Zp = torch.cat(val_z_pred, dim=0)
    Zt = torch.cat(val_z_true, dim=0)
    # R@1 retrieval over 256-sample validation bank
    k_eval = min(256, Zp.shape[0])
    sim = Zp[:k_eval] @ Zt[:k_eval].T
    val_r1 = float((sim.argmax(dim=-1) == torch.arange(k_eval)).float().mean().item())
    val_r5 = float((sim.topk(min(5, k_eval), dim=-1).indices == torch.arange(k_eval).unsqueeze(1)).any(dim=-1).float().mean().item())
    val_cos = float((Zp * Zt).sum(dim=-1).mean().item())
    val_eff_acc = val_eff_ok / max(val_eff_n, 1)
    val_delta_f1 = (2.0 * val_tp) / max(2.0 * val_tp + val_fp + val_fn, 1e-6)
    val_inv_acc = val_inv_ok / max(val_inv_n, 1)
    val_erank = effective_rank(Zt[: min(1024, Zt.shape[0])])

    summary = {
        "n_transitions": n_transitions,
        "n_train": n_train,
        "n_val": n_val,
        "epochs": epochs,
        "batch_size": batch_size,
        "param_count": n_params,
        "gen_time_s": round(gen_time, 2),
        "train_time_s": round(train_time, 2),
        "val_next_z_r1_at_256": round(val_r1, 4),
        "val_next_z_r5_at_256": round(val_r5, 4),
        "val_next_z_cos": round(val_cos, 4),
        "val_effect_acc": round(val_eff_acc, 4),
        "val_delta_mask_f1": round(val_delta_f1, 4),
        "val_inv_action_acc": round(val_inv_acc, 4),
        "val_effective_rank": round(val_erank, 2),
        "history": history,
    }
    ckpt_mb = save_fp16_checkpoint(model, ckpt_path, summary)
    summary["fp16_ckpt_path"] = str(ckpt_path)
    summary["fp16_ckpt_mb"] = round(ckpt_mb, 2)
    print(
        f"[Pretrain] Done in {train_time:.1f}s | Val R@1={val_r1*100:.1f}% | "
        f"EffAcc={val_eff_acc*100:.1f}% | DeltaF1={val_delta_f1*100:.1f}% | "
        f"InvAcc={val_inv_acc*100:.1f}% | EffRank={val_erank:.1f} | FP16 Ckpt={ckpt_mb:.1f} MB"
    )
    return model, summary


# =============================================================================
# 5. Pure Visual Perception (100% Black-Box, Game-Agnostic)
# =============================================================================
def _connected_components_binary(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """Fast 4-connected component labeling using scipy if available, else pure NumPy/Python BFS."""
    if HAS_SCIPY:
        struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
        labels, n = _scipy_ndimage.label(mask, structure=struct)
        return labels, int(n)

    H, W = mask.shape
    labels = np.zeros((H, W), dtype=np.int32)
    cur = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if labels[y0, x0] != 0:
            continue
        cur += 1
        q = collections.deque([(y0, x0)])
        labels[y0, x0] = cur
        while q:
            y, x = q.popleft()
            if y > 0 and mask[y - 1, x] and labels[y - 1, x] == 0:
                labels[y - 1, x] = cur
                q.append((y - 1, x))
            if y + 1 < H and mask[y + 1, x] and labels[y + 1, x] == 0:
                labels[y + 1, x] = cur
                q.append((y + 1, x))
            if x > 0 and mask[y, x - 1] and labels[y, x - 1] == 0:
                labels[y, x - 1] = cur
                q.append((y, x - 1))
            if x + 1 < W and mask[y, x + 1] and labels[y, x + 1] == 0:
                labels[y, x + 1] = cur
                q.append((y, x + 1))
    return labels, cur


def frame_hash(frame: np.ndarray) -> bytes:
    return hashlib.blake2b(frame.tobytes(), digest_size=8).digest()


def frame_color_signature(frame: np.ndarray) -> Tuple[int, ...]:
    """Quantized global color histogram signature for detecting game-agnostic resource/state shifts."""
    counts = np.bincount(frame.ravel(), minlength=NUM_COLORS)
    # Track presence + coarse magnitude bucket per color
    sig = []
    for c in counts:
        if c == 0:
            sig.append(0)
        elif c <= 4:
            sig.append(1)
        else:
            sig.append(2 + int(c // 16))
    return tuple(sig)


class TimerBarDetector:
    """100% general visual physics detector for auto-ticking HUD step/energy timer bars.

    Detects any thin (<= 4px) 1D horizontal or vertical bar that drains/fills strictly
    unidirectionally (only `c_from -> c_to`, never `c_to -> c_from`) on adjacent pixels
    across consecutive steps. Zero hardcoded coordinates, colors, or game rules.
    Once detected, masks out the contiguous bar strip so wall-bumps / no-op clicks do not
    create fake novel states in the episodic graph or corrupt Mode 0 effect labels.
    """

    def __init__(self) -> None:
        self.mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
        self.fill_color = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
        # Recent unidirectional change strips: (y0, y1, x0, x1, c_from, c_to)
        self._recent_strips: Deque[Tuple[int, int, int, int, int, int]] = collections.deque(maxlen=6)

    def reset(self) -> None:
        self.mask.fill(False)
        self.fill_color.fill(0)
        self._recent_strips.clear()

    def apply(self, raw_frame: np.ndarray) -> np.ndarray:
        if not self.mask.any():
            return raw_frame
        out = raw_frame.copy()
        out[self.mask] = self.fill_color[self.mask]
        return out

    def observe(self, raw_f0: np.ndarray, raw_f1: np.ndarray) -> bool:
        """Inspect raw transition `(raw_f0 -> raw_f1)`. Returns True if timer_mask expanded."""
        diff = (raw_f0 != raw_f1) & (~self.mask)
        if not diff.any():
            return False

        labels, n_comp = _connected_components_binary(diff)
        expanded = False
        new_strips: List[Tuple[int, int, int, int, int, int]] = []

        for cid in range(1, n_comp + 1):
            ys, xs = np.nonzero(labels == cid)
            area = len(ys)
            if area == 0 or area > 24:
                continue
            y0, y1 = int(ys.min()), int(ys.max())
            x0, x1 = int(xs.min()), int(xs.max())
            bh = y1 - y0 + 1
            bw = x1 - x0 + 1
            if bh > 4 and bw > 4:
                continue
            c_from_vals = np.unique(raw_f0[ys, xs])
            c_to_vals = np.unique(raw_f1[ys, xs])
            if len(c_from_vals) != 1 or len(c_to_vals) != 1:
                continue
            c_from = int(c_from_vals[0])
            c_to = int(c_to_vals[0])
            if c_from == c_to:
                continue
            # Strictly unidirectional across entire diff: no pixel flipped c_to -> c_from
            if np.any((raw_f0 == c_to) & (raw_f1 == c_from) & diff):
                continue

            cur_strip = (y0, y1, x0, x1, c_from, c_to)
            new_strips.append(cur_strip)

            for py0, py1, px0, px1, pcf, pct in self._recent_strips:
                if pcf != c_from or pct != c_to:
                    continue
                # Horizontal bar: identical row span, thin height <= 4, adjacent in x
                if y0 == py0 and y1 == py1 and bh <= 4:
                    if (0 <= x0 - px1 <= 3) or (0 <= px0 - x1 <= 3):
                        # Flood-fill horizontally along rows y0..y1 through contiguous c_from/c_to pixels
                        xl = min(x0, px0)
                        xr = max(x1, px1)
                        while xl > 0 and np.all(np.isin(raw_f0[y0 : y1 + 1, xl - 1], [c_from, c_to]) | np.isin(raw_f1[y0 : y1 + 1, xl - 1], [c_from, c_to])):
                            xl -= 1
                        while xr + 1 < GRID_SIZE and np.all(np.isin(raw_f0[y0 : y1 + 1, xr + 1], [c_from, c_to]) | np.isin(raw_f1[y0 : y1 + 1, xr + 1], [c_from, c_to])):
                            xr += 1
                        if (xr - xl + 1) >= max(6, 2 * bh):
                            self.mask[y0 : y1 + 1, xl : xr + 1] = True
                            self.fill_color[y0 : y1 + 1, xl : xr + 1] = c_to
                            expanded = True
                            break
                # Vertical bar: identical col span, thin width <= 4, adjacent in y
                if x0 == px0 and x1 == px1 and bw <= 4:
                    if (0 <= y0 - py1 <= 3) or (0 <= py0 - y1 <= 3):
                        yt = min(y0, py0)
                        yb = max(y1, py1)
                        while yt > 0 and np.all(np.isin(raw_f0[yt - 1, x0 : x1 + 1], [c_from, c_to]) | np.isin(raw_f1[yt - 1, x0 : x1 + 1], [c_from, c_to])):
                            yt -= 1
                        while yb + 1 < GRID_SIZE and np.all(np.isin(raw_f0[yb + 1, x0 : x1 + 1], [c_from, c_to]) | np.isin(raw_f1[yb + 1, x0 : x1 + 1], [c_from, c_to])):
                            yb += 1
                        if (yb - yt + 1) >= max(6, 2 * bw):
                            self.mask[yt : yb + 1, x0 : x1 + 1] = True
                            self.fill_color[yt : yb + 1, x0 : x1 + 1] = c_to
                            expanded = True
                            break

        for s in new_strips:
            self._recent_strips.append(s)
        return expanded


def extract_click_candidates(
    frame: np.ndarray,
    max_candidates: int = 24,
    ignore_mask: Optional[np.ndarray] = None,
) -> List[Tuple[int, int]]:
    """100% game-agnostic visual salience / connected-component click extractor for ACTION6.

    Segments all 16 colors into 4-connected components, excludes huge border-touching
    canvas backgrounds and any detected timer-bar mask, prioritizes compact interactive
    sprites/buttons/switches with color diversity, and supplements with coarse spatial
    centers if few objects exist.
    """
    H, W = frame.shape
    present_colors = np.unique(frame)
    # (salience, cx, cy, color, area, is_huge_bg)
    raw_objects: List[Tuple[float, int, int, int, int, bool]] = []

    for col in present_colors.tolist():
        mask = (frame == col)
        if ignore_mask is not None:
            mask = mask & (~ignore_mask)
        labels, n_comp = _connected_components_binary(mask)
        if n_comp == 0:
            continue
        for cid in range(1, n_comp + 1):
            ys, xs = np.nonzero(labels == cid)
            area = len(ys)
            if area == 0:
                continue
            y_min, y_max = int(ys.min()), int(ys.max())
            x_min, x_max = int(xs.min()), int(xs.max())
            touches_border = (y_min == 0 or y_max == H - 1 or x_min == 0 or x_max == W - 1)
            is_huge_bg = bool(touches_border and area > int(0.16 * H * W))

            # Pick pixel INSIDE the component closest to its geometric centroid
            my = float(ys.mean())
            mx = float(xs.mean())
            d2 = (ys - my) ** 2 + (xs - mx) ** 2
            best_i = int(np.argmin(d2))
            cy, cx = int(ys[best_i]), int(xs[best_i])

            # Pure visual salience heuristic: compact interactive objects first!
            bh = y_max - y_min + 1
            bw = x_max - x_min + 1
            aspect = max(bh, bw) / max(1.0, float(min(bh, bw)))
            if 4 <= area <= 180:
                size_score = 1.0
            elif 2 <= area < 4:
                size_score = 0.78
            elif 180 < area <= 450:
                size_score = 0.55
            elif area == 1:
                size_score = 0.45
            else:
                size_score = 0.10

            border_pen = 0.70 if touches_border else 1.0
            line_pen = 0.45 if (aspect > 6.5 and area > 24) else 1.0
            sal = size_score * border_pen * line_pen
            if is_huge_bg:
                sal *= 0.05
            raw_objects.append((sal, cx, cy, int(col), area, is_huge_bg))

    # Sort highest-salience compact objects strictly first
    raw_objects.sort(key=lambda t: (-t[0], t[4], t[2], t[1]))
    chosen: List[Tuple[int, int]] = []
    seen_colors: Set[int] = set()

    def _too_close(x: int, y: int, radius: int = 2) -> bool:
        for px, py in chosen:
            if abs(px - x) <= radius and abs(py - y) <= radius:
                return True
        return False

    # Pass 1: Color diversity among compact non-background objects (area <= 400)
    for sal, cx, cy, col, area, is_huge_bg in raw_objects:
        if is_huge_bg or area > 400:
            continue
        if col not in seen_colors and not _too_close(cx, cy, radius=2):
            chosen.append((cx, cy))
            seen_colors.add(col)
            if len(chosen) >= max_candidates:
                return chosen

    # Pass 2: Remaining non-background objects by salience
    for sal, cx, cy, col, area, is_huge_bg in raw_objects:
        if is_huge_bg:
            continue
        if not _too_close(cx, cy, radius=2):
            chosen.append((cx, cy))
            if len(chosen) >= max_candidates:
                return chosen

    # Pass 3: Supplement with coarse 8x8 patch centers if few objects exist (for empty clickable grids)
    if len(chosen) < min(12, max_candidates):
        for gy in range(4, GRID_SIZE, 8):
            for gx in range(4, GRID_SIZE, 8):
                if ignore_mask is not None and ignore_mask[gy, gx]:
                    continue
                if not _too_close(gx, gy, radius=4):
                    chosen.append((gx, gy))
                    if len(chosen) >= max_candidates:
                        return chosen
    return chosen


def compute_visual_delta(
    frame_t: np.ndarray,
    frame_next: np.ndarray,
    action_id: int,
    click_x: int,
    click_y: int,
) -> Dict[str, Any]:
    """Pure visual physics measurement of state transition (zero game-specific rules)."""
    diff = (frame_t != frame_next)
    n_changed = int(diff.sum())
    delta_mask_64 = diff.reshape(8, 8, 8, 8).any(axis=(1, 3)).reshape(64).astype(np.float32)
    n_patches = int(delta_mask_64.sum())
    if n_changed == 0:
        return {
            "effect": False,
            "n_changed": 0,
            "n_patches": 0,
            "delta_mask_64": delta_mask_64,
            "nonlocal_score": 0.0,
            "is_milestone": False,
        }

    ys, xs = np.nonzero(diff)
    span = math.hypot(float(ys.max() - ys.min()), float(xs.max() - xs.min())) / 90.51

    # Dilate diff by 1px before counting disconnected changed regions (separates local move vs remote change)
    dil = diff.copy()
    dil[1:, :] |= diff[:-1, :]
    dil[:-1, :] |= diff[1:, :]
    dil[:, 1:] |= diff[:, :-1]
    dil[:, :-1] |= diff[:, 1:]
    _, n_regions = _connected_components_binary(dil)

    # Check if color presence set changed (a color appeared or vanished!)
    c0 = np.bincount(frame_t.ravel(), minlength=NUM_COLORS) > 0
    c1 = np.bincount(frame_next.ravel(), minlength=NUM_COLORS) > 0
    color_set_changed = bool(np.any(c0 != c1))

    remote_click = 0.0
    if action_id == 6:
        dists = np.hypot(xs.astype(np.float32) - float(click_x), ys.astype(np.float32) - float(click_y))
        max_d = float(dists.max())
        if max_d > 10.0:
            remote_click = min(1.0, (max_d - 10.0) / 36.0)

    nonlocal_score = 0.0
    if n_regions >= 2:
        nonlocal_score += 0.45
    if color_set_changed:
        nonlocal_score += 0.35
    if remote_click > 0.0:
        nonlocal_score += 0.40 * remote_click
    if span > 0.35 and n_patches >= 4:
        nonlocal_score += 0.25
    nonlocal_score = min(1.0, nonlocal_score)

    return {
        "effect": True,
        "n_changed": n_changed,
        "n_patches": n_patches,
        "delta_mask_64": delta_mask_64,
        "nonlocal_score": nonlocal_score,
        "is_milestone": nonlocal_score >= 0.35,
    }


def extract_frame_np(obs: FrameDataRaw) -> np.ndarray:
    """Safely extract the settled (64, 64) uint8 frame from FrameDataRaw."""
    if not obs.frame:
        return np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    arr = np.asarray(obs.frame[-1], dtype=np.uint8)
    if arr.shape != (GRID_SIZE, GRID_SIZE):
        out = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
        h = min(GRID_SIZE, arr.shape[0])
        w = min(GRID_SIZE, arr.shape[1])
        out[:h, :w] = arr[:h, :w]
        arr = out
    return np.clip(arr, 0, NUM_COLORS - 1)


def build_candidate_actions(
    frame: np.ndarray,
    available_actions: Sequence[int],
    ignore_mask: Optional[np.ndarray] = None,
) -> List[Tuple[int, int, int]]:
    """Build canonical `(action_id, x, y)` list from `available_actions` + visual object centroids."""
    avail = [int(a) for a in available_actions if int(a) != 0]
    if not avail:
        avail = [1, 2, 3, 4]
    cands: List[Tuple[int, int, int]] = []
    # Discrete actions 1..5 first (exclude 7=UNDO from blind frontier unless it's the only action)
    for a in avail:
        if a in (1, 2, 3, 4, 5):
            cands.append((a, 0, 0))
    if 6 in avail:
        max_clicks = 24 if not cands else 18
        for cx, cy in extract_click_candidates(frame, max_candidates=max_clicks, ignore_mask=ignore_mask):
            cands.append((6, cx, cy))
    if not cands:
        for a in avail:
            cands.append((a, 0, 0))
    return cands


# =============================================================================
# 6. Persistent-RAM Episodic Latent Graph & Online World-Model Agent
# =============================================================================
ActionKey = Tuple[int, int, int]  # (action_id, x, y)


@dataclass
class GraphNode:
    h: bytes
    frame: np.ndarray
    candidates: List[ActionKey]
    tried: Dict[ActionKey, Tuple[Optional[bytes], str]] = field(default_factory=dict)
    edges: Dict[ActionKey, bytes] = field(default_factory=dict)
    z: Optional[torch.Tensor] = None       # [D] float32 on device (unit normalized)
    z_raw: Optional[torch.Tensor] = None   # [D] float16 on device (unnormalized for Mode 0)
    p_raw: Optional[torch.Tensor] = None   # [64, D] float16 on device (for Mode 0)
    milestone_bonus: float = 0.0
    visit_count: int = 1
    first_step: int = 0

    def untried_actions(self) -> List[ActionKey]:
        return [a for a in self.candidates if a not in self.tried]


@dataclass
class Transition:
    frame_t: np.ndarray
    action_id: int
    click_x: int
    click_y: int
    frame_next: np.ndarray
    delta_mask_64: np.ndarray
    effect: float
    level_idx: int


class OnlineMetricsTracker:
    """Tracks honest prequential (pre-update) Mode 0 online learning metrics."""

    def __init__(self) -> None:
        # Bins by game step: [0-20), [20-50), [50-100), [100-200), [200+)
        self.bin_edges = [(0, 20), (20, 50), (50, 100), (100, 200), (200, 100000)]
        self.bin_labels = ["0-20", "20-50", "50-100", "100-200", "200+"]
        self.bins: Dict[str, Dict[str, float]] = {
            lbl: {"n": 0.0, "eff_ok": 0.0, "cos_sum": 0.0, "r1_ok": 0.0, "r1_n": 0.0, "d_tp": 0.0, "d_fp": 0.0, "d_fn": 0.0}
            for lbl in self.bin_labels
        }
        self.lvl1_first10: List[float] = []
        self.lvl2plus_first10: List[float] = []

    def _bin_label(self, step_idx: int) -> str:
        for (lo, hi), lbl in zip(self.bin_edges, self.bin_labels):
            if lo <= step_idx < hi:
                return lbl
        return self.bin_labels[-1]

    def record(
        self,
        step_in_game: int,
        step_in_level: int,
        level_idx: int,
        pred_eff_prob: float,
        true_eff: bool,
        pred_cos: float,
        r1_hit: Optional[bool],
        pred_delta_bin: np.ndarray,
        true_delta: np.ndarray,
    ) -> None:
        lbl = self._bin_label(step_in_game)
        b = self.bins[lbl]
        b["n"] += 1.0
        ok = float((pred_eff_prob >= 0.5) == true_eff)
        b["eff_ok"] += ok
        b["cos_sum"] += pred_cos
        if r1_hit is not None:
            b["r1_n"] += 1.0
            b["r1_ok"] += float(r1_hit)
        b["d_tp"] += float((pred_delta_bin * true_delta).sum())
        b["d_fp"] += float((pred_delta_bin * (1.0 - true_delta)).sum())
        b["d_fn"] += float(((1.0 - pred_delta_bin) * true_delta).sum())
        if step_in_level < 10:
            if level_idx == 0:
                self.lvl1_first10.append(ok)
            else:
                self.lvl2plus_first10.append(ok)

    def merge_from(self, other: "OnlineMetricsTracker") -> None:
        for lbl in self.bin_labels:
            for k in self.bins[lbl]:
                self.bins[lbl][k] += other.bins[lbl][k]
        self.lvl1_first10.extend(other.lvl1_first10)
        self.lvl2plus_first10.extend(other.lvl2plus_first10)

    def summarize(self) -> Dict[str, Any]:
        curve = []
        tot_n, tot_eff, tot_cos, tot_r1_ok, tot_r1_n = 0.0, 0.0, 0.0, 0.0, 0.0
        tot_tp, tot_fp, tot_fn = 0.0, 0.0, 0.0
        for lbl in self.bin_labels:
            b = self.bins[lbl]
            n = b["n"]
            tot_n += n
            tot_eff += b["eff_ok"]
            tot_cos += b["cos_sum"]
            tot_r1_ok += b["r1_ok"]
            tot_r1_n += b["r1_n"]
            tot_tp += b["d_tp"]
            tot_fp += b["d_fp"]
            tot_fn += b["d_fn"]
            f1 = (2.0 * b["d_tp"]) / max(2.0 * b["d_tp"] + b["d_fp"] + b["d_fn"], 1e-6) if n > 0 else 0.0
            curve.append({
                "step_bin": lbl,
                "n": int(n),
                "effect_acc": round(b["eff_ok"] / max(n, 1.0), 4),
                "next_z_cos": round(b["cos_sum"] / max(n, 1.0), 4),
                "next_z_r1": round(b["r1_ok"] / max(b["r1_n"], 1.0), 4) if b["r1_n"] > 0 else 0.0,
                "delta_f1": round(f1, 4),
            })
        tot_f1 = (2.0 * tot_tp) / max(2.0 * tot_tp + tot_fp + tot_fn, 1e-6) if tot_n > 0 else 0.0
        return {
            "total_evaluated_steps": int(tot_n),
            "overall_effect_acc": round(tot_eff / max(tot_n, 1.0), 4),
            "overall_next_z_cos": round(tot_cos / max(tot_n, 1.0), 4),
            "overall_next_z_r1": round(tot_r1_ok / max(tot_r1_n, 1.0), 4) if tot_r1_n > 0 else 0.0,
            "overall_delta_f1": round(tot_f1, 4),
            "lvl1_first10_effect_acc": round(float(np.mean(self.lvl1_first10)), 4) if self.lvl1_first10 else None,
            "lvl2plus_first10_effect_acc": round(float(np.mean(self.lvl2plus_first10)), 4) if self.lvl2plus_first10 else None,
            "learning_curve": curve,
        }


class ARC3AgentRunner:
    """Unified fair runner for all 4 arms on a single ARC-AGI-3 environment."""

    def __init__(
        self,
        arm: str,
        device: torch.device,
        prior_state_dict: Optional[Dict[str, torch.Tensor]] = None,
        seed: int = 42,
        online_update_every: int = 8,
        online_grad_steps: int = 6,
        online_batch_size: int = 32,
        online_lr: float = 3e-4,
    ) -> None:
        self.arm = arm
        self.device = device
        self.prior_state_dict = prior_state_dict
        self.seed = seed
        self.online_update_every = online_update_every
        self.online_grad_steps = online_grad_steps
        self.online_batch_size = online_batch_size
        self.online_lr = online_lr
        self.use_neural = arm in ("split_jepa_online", "split_jepa_prior_online")
        self.use_amp, self.amp_dtype = get_amp_dtype(device)

    def _init_model(self) -> Tuple[Optional[ARC3SplitJEPA], Optional[torch.optim.Optimizer]]:
        if not self.use_neural:
            return None, None
        model = ARC3SplitJEPA()
        if self.arm == "split_jepa_prior_online" and self.prior_state_dict is not None:
            model.load_state_dict(self.prior_state_dict, strict=True)
        model.to(self.device)
        # Gentle LR on encoder preserves 2D prior; faster LR on Mode 0 Core + Heads adapts rapidly
        enc_params = list(model.encoder.parameters())
        enc_ids = {id(p) for p in enc_params}
        core_params = [p for p in model.parameters() if id(p) not in enc_ids]
        enc_mult = 0.25 if self.arm == "split_jepa_prior_online" else 0.75
        opt = torch.optim.AdamW(
            [
                {"params": enc_params, "lr": self.online_lr * enc_mult},
                {"params": core_params, "lr": self.online_lr},
            ],
            weight_decay=0.01,
        )
        return model, opt

    @torch.no_grad()
    def _encode_node(self, model: ARC3SplitJEPA, node: GraphNode) -> None:
        model.eval()
        f_t = torch.from_numpy(node.frame).unsqueeze(0).to(self.device)
        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp, dtype=self.amp_dtype):
            z, p = model.encode(f_t)
        node.z_raw = z[0].detach().to(dtype=torch.float16 if self.device.type == "cuda" else torch.float32)
        node.p_raw = p[0].detach().to(dtype=torch.float16 if self.device.type == "cuda" else torch.float32)
        node.z = F.normalize(z[0].detach().float(), dim=-1)

    @torch.no_grad()
    def _refresh_graph_embeddings(self, model: ARC3SplitJEPA, graph: Dict[bytes, GraphNode], max_nodes: int = 160) -> None:
        if not graph:
            return
        model.eval()
        nodes = list(graph.values())
        if len(nodes) > max_nodes:
            # Refresh frontier nodes + most recent nodes
            nodes.sort(key=lambda nd: (len(nd.untried_actions()) == 0, -nd.first_step))
            nodes = nodes[:max_nodes]
        for s in range(0, len(nodes), 64):
            chunk = nodes[s : s + 64]
            frames = torch.from_numpy(np.stack([nd.frame for nd in chunk], axis=0)).to(self.device)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp, dtype=self.amp_dtype):
                z, p = model.encode(frames)
            z_norm = F.normalize(z.float(), dim=-1)
            store_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            for i, nd in enumerate(chunk):
                nd.z_raw = z[i].detach().to(dtype=store_dtype)
                nd.p_raw = p[i].detach().to(dtype=store_dtype)
                nd.z = z_norm[i].detach()

    def _online_adapt(
        self,
        model: ARC3SplitJEPA,
        opt: torch.optim.Optimizer,
        replay: List[Transition],
        cur_level: int,
        rng: random.Random,
    ) -> None:
        if len(replay) < 6:
            return
        model.train()
        cur_lvl_tr = [t for t in replay if t.level_idx == cur_level]
        old_lvl_tr = [t for t in replay if t.level_idx < cur_level]

        for _ in range(self.online_grad_steps):
            # Mix 75% current level + 25% previous levels (cross-level transfer without forgetting!)
            B = min(self.online_batch_size, len(replay))
            batch: List[Transition] = []
            if old_lvl_tr and cur_lvl_tr:
                n_cur = max(1, int(round(B * 0.75)))
                n_old = B - n_cur
                batch.extend(rng.choices(cur_lvl_tr, k=n_cur))
                batch.extend(rng.choices(old_lvl_tr, k=n_old))
            else:
                batch = rng.choices(replay, k=B)

            f0 = torch.from_numpy(np.stack([t.frame_t for t in batch])).to(self.device)
            f1 = torch.from_numpy(np.stack([t.frame_next for t in batch])).to(self.device)
            act = torch.tensor([t.action_id for t in batch], dtype=torch.long, device=self.device)
            clk = torch.tensor([[t.click_x, t.click_y] for t in batch], dtype=torch.long, device=self.device)
            dm = torch.from_numpy(np.stack([t.delta_mask_64 for t in batch])).to(self.device)
            eff = torch.tensor([t.effect for t in batch], dtype=torch.float32, device=self.device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp, dtype=self.amp_dtype):
                loss, _ = model.compute_loss(
                    f0, act, clk, f1, dm, eff,
                    update_queue=True,
                    sigreg_weight=0.05,
                    inv_weight=0.25,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    @staticmethod
    def _bfs_shortest_paths(
        graph: Dict[bytes, GraphNode],
        start_h: bytes,
    ) -> Tuple[Dict[bytes, int], Dict[bytes, Tuple[bytes, ActionKey]]]:
        dist: Dict[bytes, int] = {start_h: 0}
        parent: Dict[bytes, Tuple[bytes, ActionKey]] = {}
        q = collections.deque([start_h])
        while q:
            u = q.popleft()
            du = dist[u]
            node = graph.get(u)
            if node is None:
                continue
            for act, v in node.edges.items():
                if v in graph and v not in dist:
                    dist[v] = du + 1
                    parent[v] = (u, act)
                    q.append(v)
        return dist, parent

    @staticmethod
    def _reconstruct_path(parent: Dict[bytes, Tuple[bytes, ActionKey]], start_h: bytes, target_h: bytes) -> List[ActionKey]:
        path: List[ActionKey] = []
        cur = target_h
        while cur != start_h:
            prev, act = parent[cur]
            path.append(act)
            cur = prev
        path.reverse()
        return path

    @torch.no_grad()
    def _select_frontier_neural(
        self,
        model: ARC3SplitJEPA,
        graph: Dict[bytes, GraphNode],
        cur_h: bytes,
        dist: Dict[bytes, int],
        rng: random.Random,
    ) -> Optional[Tuple[bytes, ActionKey]]:
        """Score reachable untried `(u, a)` frontier pairs in ONE batched Mode 0 GPU pass."""
        frontier: List[Tuple[bytes, ActionKey, int, float]] = []
        for u_h, d in dist.items():
            nd = graph[u_h]
            untried = nd.untried_actions()
            if not untried:
                continue
            for act in untried:
                frontier.append((u_h, act, d, nd.milestone_bonus))
        if not frontier:
            return None

        # Cap frontier batch to 192 closest / highest-milestone pairs for <2ms GPU latency
        if len(frontier) > 192:
            frontier.sort(key=lambda t: (t[2] - 2.0 * t[3], rng.random()))
            frontier = frontier[:192]

        model.eval()
        # Ensure all referenced nodes have cached embeddings
        for u_h, _, _, _ in frontier:
            nd = graph[u_h]
            if nd.z_raw is None or nd.p_raw is None:
                self._encode_node(model, nd)

        z_in = torch.stack([graph[u].z_raw for u, _, _, _ in frontier], dim=0).to(self.device)
        p_in = torch.stack([graph[u].p_raw for u, _, _, _ in frontier], dim=0).to(self.device)
        act_t = torch.tensor([a[0] for _, a, _, _ in frontier], dtype=torch.long, device=self.device)
        clk_t = torch.tensor([[a[1], a[2]] for _, a, _, _ in frontier], dtype=torch.long, device=self.device)

        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp, dtype=self.amp_dtype):
            out = model.predict_mode0(z_in.to(dtype=self.amp_dtype if self.use_amp else torch.float32),
                                      p_in.to(dtype=self.amp_dtype if self.use_amp else torch.float32),
                                      act_t, clk_t)

        p_eff = torch.sigmoid(out["effect_logit"].float())                        # [F]
        z_pred = F.normalize(out["z_hat_next"].float(), dim=-1)                   # [F, D]
        delta_prob = torch.sigmoid(out["delta_mask_logits"].float())              # [F, 64]
        pred_spread = (delta_prob.sum(dim=-1) / 8.0).clamp(0.0, 1.0)              # [F]

        # Latent novelty: min cosine distance from z_pred to ALL visited states V
        visited_zs = [nd.z for nd in graph.values() if nd.z is not None]
        if visited_zs:
            V_mat = torch.stack(visited_zs, dim=0).to(self.device)                # [|V|, D]
            max_sim = (z_pred @ V_mat.T).max(dim=-1).values.clamp(-1.0, 1.0)      # [F]
            nov_z = (1.0 - max_sim).clamp(0.0, 2.0)
        else:
            nov_z = torch.ones_like(p_eff)

        d_t = torch.tensor([float(d) for _, _, d, _ in frontier], device=self.device)
        mile_t = torch.tensor([float(m) for _, _, _, m in frontier], device=self.device)

        # Action-efficiency frontier score (maximizes RHAE!)
        scores = (
            (0.15 + 0.85 * p_eff)
            * (0.40 + 1.25 * nov_z + 0.30 * pred_spread + 0.70 * mile_t)
            / (1.0 + 0.35 * d_t)
        )
        # Tiny deterministic tie-breaker
        jitter = torch.tensor([1e-4 * rng.random() for _ in frontier], device=self.device)
        best_idx = int((scores + jitter).argmax().item())
        best_u, best_act, _, _ = frontier[best_idx]
        return best_u, best_act

    def _select_frontier_tabular(
        self,
        graph: Dict[bytes, GraphNode],
        dist: Dict[bytes, int],
        rng: random.Random,
    ) -> Optional[Tuple[bytes, ActionKey]]:
        """Strict Tabular Graph-BFS frontier (NO neural Mode 0, NO novelty/milestone/transfer)."""
        best_pair: Optional[Tuple[bytes, ActionKey]] = None
        best_key = (10**9, 10**9, 10**9)
        for u_h, d in dist.items():
            nd = graph[u_h]
            untried = nd.untried_actions()
            if not untried:
                continue
            key = (d, nd.first_step, nd.visit_count)
            if key < best_key:
                best_key = key
                best_pair = (u_h, untried[0])
        return best_pair

    def run_game(
        self,
        arc: Arcade,
        env_info: EnvironmentInfo,
        scorecard_id: str,
        max_actions_per_game: int,
        level_budget_cap: int = 200,
        level_budget_floor: int = 60,
        level_budget_mult: int = 3,
        capture_rollout: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        rng = random.Random(self.seed + (zlib_crc32(env_info.game_id) % 100000))
        env = arc.make(env_info.game_id, seed=self.seed, scorecard_id=scorecard_id, save_recording=False)
        if env is None:
            return {"game_id": env_info.game_id, "error": "Failed to make environment"}

        obs = env.observation_space
        if obs is None:
            obs = env.reset()
        if obs is None:
            return {"game_id": env_info.game_id, "error": "Failed initial observation"}

        baselines = env_info.baseline_actions or []
        model, opt = self._init_model()
        metrics_tracker = OnlineMetricsTracker()
        replay: List[Transition] = []

        # Keyframes for visual rollout filmstrip
        rollout_frames: List[Dict[str, Any]] = []

        raw_cur_frame = extract_frame_np(obs)
        timer_det = TimerBarDetector()
        cur_frame = timer_det.apply(raw_cur_frame)
        cur_level = int(obs.levels_completed)
        win_levels = int(obs.win_levels) if obs.win_levels else len(baselines)
        actions_in_game = 0
        actions_in_level = 0
        level_deadend_resets = 0
        dead_end_reset_cap = 4

        def _level_budget(lvl: int) -> int:
            if lvl < len(baselines) and baselines[lvl] > 0:
                b = min(level_budget_cap, max(level_budget_floor, level_budget_mult * int(baselines[lvl])))
            else:
                b = level_budget_floor
            return min(b, max_actions_per_game)

        # Graph state for Arms 1, 2, 3
        graph: Dict[bytes, GraphNode] = {}
        seen_color_sigs: Dict[Tuple[int, ...], int] = {}
        planned_queue: Deque[ActionKey] = collections.deque()

        def _register_node(fr: np.ndarray, avail: Sequence[int], step_idx: int, mile: float = 0.0) -> GraphNode:
            h = frame_hash(fr)
            if h not in graph:
                ign = timer_det.mask if timer_det.mask.any() else None
                cands = build_candidate_actions(fr, avail, ignore_mask=ign)
                sig = frame_color_signature(fr)
                sig_cnt = seen_color_sigs.get(sig, 0)
                seen_color_sigs[sig] = sig_cnt + 1
                if sig_cnt == 0 and len(graph) > 0:
                    mile = min(1.0, mile + 0.45)
                nd = GraphNode(h=h, frame=fr.copy(), candidates=cands, milestone_bonus=mile, first_step=step_idx)
                if model is not None:
                    self._encode_node(model, nd)
                graph[h] = nd
            else:
                nd = graph[h]
                nd.visit_count += 1
                if mile > nd.milestone_bonus:
                    nd.milestone_bonus = mile
            return nd

        def _collapse_graph_with_timer_mask(cur_h_old: bytes) -> GraphNode:
            """Retroactively re-hash & merge graph nodes and replay after discovering a timer bar."""
            nonlocal graph
            old_to_new: Dict[bytes, bytes] = {}
            new_graph: Dict[bytes, GraphNode] = {}
            ign = timer_det.mask if timer_det.mask.any() else None
            for old_h, nd in graph.items():
                m_fr = timer_det.apply(nd.frame)
                nh = frame_hash(m_fr)
                old_to_new[old_h] = nh
                if nh not in new_graph:
                    # Drop any click candidate that falls inside the detected timer bar
                    cands = [a for a in nd.candidates if not (a[0] == 6 and ign is not None and ign[a[2], a[1]])]
                    new_nd = GraphNode(
                        h=nh,
                        frame=m_fr,
                        candidates=cands if cands else nd.candidates,
                        milestone_bonus=nd.milestone_bonus,
                        visit_count=nd.visit_count,
                        first_step=nd.first_step,
                    )
                    new_graph[nh] = new_nd
                else:
                    new_graph[nh].visit_count += nd.visit_count
                    new_graph[nh].first_step = min(new_graph[nh].first_step, nd.first_step)
            # Remap tried actions & edges; any self-loop becomes an instant permanent no-op!
            for old_h, nd in graph.items():
                nh = old_to_new[old_h]
                target_nd = new_graph[nh]
                for act_k, (dst_old, outcome) in nd.tried.items():
                    if dst_old is None:
                        target_nd.tried[act_k] = (None, outcome)
                    else:
                        dst_new = old_to_new.get(dst_old, dst_old)
                        if dst_new == nh:
                            target_nd.tried[act_k] = (nh, "noop")
                        else:
                            target_nd.tried[act_k] = (dst_new, outcome)
                            if outcome == "ok":
                                target_nd.edges[act_k] = dst_new
            graph = new_graph
            # Also re-mask existing transitions in replay for current level
            for tr in replay:
                if tr.level_idx == cur_level:
                    tr.frame_t = timer_det.apply(tr.frame_t)
                    tr.frame_next = timer_det.apply(tr.frame_next)
                    d_inf = compute_visual_delta(tr.frame_t, tr.frame_next, tr.action_id, tr.click_x, tr.click_y)
                    tr.delta_mask_64 = d_inf["delta_mask_64"]
                    tr.effect = 1.0 if d_inf["effect"] else 0.0
            if model is not None:
                self._refresh_graph_embeddings(model, graph)
            return graph[old_to_new[cur_h_old]]

        if self.arm != "random":
            cur_node = _register_node(cur_frame, obs.available_actions, 0, mile=0.0)
        else:
            cur_node = None

        if capture_rollout:
            rollout_frames.append({
                "step": 0,
                "level": cur_level,
                "event": "start",
                "action": None,
                "frame": raw_cur_frame.copy(),
            })

        steps_since_adapt = 0

        while actions_in_game < max_actions_per_game:
            if obs.state == GameState.WIN:
                break
            if actions_in_level >= _level_budget(cur_level):
                break

            # Handle GAME_OVER via level_reset()
            if obs.state == GameState.GAME_OVER:
                obs = env.reset()
                if obs is None:
                    break
                raw_cur_frame = extract_frame_np(obs)
                cur_frame = timer_det.apply(raw_cur_frame)
                planned_queue.clear()
                if self.arm != "random":
                    cur_node = _register_node(cur_frame, obs.available_actions, actions_in_game, mile=0.0)
                continue

            # Select next action
            chosen_act: Optional[ActionKey] = None
            if self.arm == "random":
                avail = [int(a) for a in obs.available_actions if int(a) != 0]
                if not avail:
                    avail = [1, 2, 3, 4]
                a_id = rng.choice(avail)
                if a_id == 6:
                    chosen_act = (6, rng.randint(0, 63), rng.randint(0, 63))
                else:
                    chosen_act = (a_id, 0, 0)
            else:
                assert cur_node is not None
                if planned_queue:
                    chosen_act = planned_queue.popleft()
                else:
                    dist, parent = self._bfs_shortest_paths(graph, cur_node.h)
                    if self.arm == "tabular_bfs":
                        target = self._select_frontier_tabular(graph, dist, rng)
                    else:
                        assert model is not None
                        target = self._select_frontier_neural(model, graph, cur_node.h, dist, rng)

                    if target is not None:
                        u_h, a_frontier = target
                        path = self._reconstruct_path(parent, cur_node.h, u_h)
                        path.append(a_frontier)
                        for step_a in path:
                            planned_queue.append(step_a)
                        chosen_act = planned_queue.popleft()
                    else:
                        # No reachable untried actions from current state (dead-end / one-way trap)
                        if 7 in obs.available_actions and actions_in_level > 0:
                            chosen_act = (7, 0, 0)
                        elif level_deadend_resets < dead_end_reset_cap and actions_in_level > 0:
                            level_deadend_resets += 1
                            obs = env.reset()
                            if obs is None:
                                break
                            raw_cur_frame = extract_frame_np(obs)
                            cur_frame = timer_det.apply(raw_cur_frame)
                            cur_node = _register_node(cur_frame, obs.available_actions, actions_in_game, mile=0.0)
                            continue
                        else:
                            # Exhausted frontier; try least-tried candidate or break
                            if cur_node.candidates:
                                chosen_act = rng.choice(cur_node.candidates)
                            else:
                                break

            assert chosen_act is not None
            act_id, cx, cy = chosen_act

            # Pre-step Mode 0 prediction for honest prequential online learning curve!
            pre_pred_eff_prob: Optional[float] = None
            pre_pred_z: Optional[torch.Tensor] = None
            pre_pred_delta_bin: Optional[np.ndarray] = None
            if self.use_neural and model is not None and cur_node is not None and cur_node.z_raw is not None:
                model.eval()
                with torch.no_grad():
                    with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp, dtype=self.amp_dtype):
                        dt = self.amp_dtype if self.use_amp else torch.float32
                        p_out = model.predict_mode0(
                            cur_node.z_raw.unsqueeze(0).to(self.device, dtype=dt),
                            cur_node.p_raw.unsqueeze(0).to(self.device, dtype=dt),
                            torch.tensor([act_id], dtype=torch.long, device=self.device),
                            torch.tensor([[cx, cy]], dtype=torch.long, device=self.device),
                        )
                    pre_pred_eff_prob = float(torch.sigmoid(p_out["effect_logit"].float())[0].item())
                    pre_pred_z = F.normalize(p_out["z_hat_next"].float()[0], dim=-1)
                    pre_pred_delta_bin = (torch.sigmoid(p_out["delta_mask_logits"].float())[0].cpu().numpy() >= 0.5).astype(np.float32)

            # Execute real black-box step in official ARC-AGI-3 environment
            ga = GameAction.from_id(act_id)
            data_arg = {"x": int(cx), "y": int(cy)} if act_id == 6 else None
            next_obs = env.step(ga, data=data_arg)
            if next_obs is None:
                break

            actions_in_game += 1
            actions_in_level += 1
            raw_next_frame = extract_frame_np(next_obs)
            next_level = int(next_obs.levels_completed)
            leveled_up = next_level > cur_level
            is_fatal = (next_obs.state == GameState.GAME_OVER)
            is_win = (next_obs.state == GameState.WIN)

            # Online general visual detection of auto-ticking step/energy timer bars
            if self.arm != "random" and not leveled_up and not is_win and not is_fatal:
                if timer_det.observe(raw_cur_frame, raw_next_frame):
                    assert cur_node is not None
                    cur_node = _collapse_graph_with_timer_mask(cur_node.h)
                    planned_queue.clear()

            cur_frame_m = timer_det.apply(raw_cur_frame)
            next_frame = timer_det.apply(raw_next_frame)

            delta_info = compute_visual_delta(cur_frame_m, next_frame, act_id, cx, cy)
            true_eff = bool(delta_info["effect"] or leveled_up or is_win or is_fatal)

            # Record prequential online Mode 0 accuracy BEFORE adapting on this transition!
            if self.use_neural and model is not None and pre_pred_z is not None and not is_fatal:
                with torch.no_grad():
                    f_nt = torch.from_numpy(next_frame).unsqueeze(0).to(self.device)
                    with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp, dtype=self.amp_dtype):
                        z_true, _ = model.encode(f_nt)
                    z_true_n = F.normalize(z_true[0].float(), dim=-1)
                    pred_cos = float((pre_pred_z * z_true_n).sum().item())
                    # Online R@1 against all visited states + true next state
                    r1_hit: Optional[bool] = None
                    if len(graph) >= 4:
                        cand_zs = [nd.z for nd in graph.values() if nd.z is not None]
                        if len(cand_zs) >= 4:
                            bank = torch.stack(cand_zs[:63] + [z_true_n], dim=0).to(self.device)
                            sims = bank @ pre_pred_z
                            r1_hit = bool(int(sims.argmax().item()) == bank.shape[0] - 1 or float(sims[-1].item()) >= float(sims.max().item()) - 1e-5)
                metrics_tracker.record(
                    step_in_game=actions_in_game - 1,
                    step_in_level=actions_in_level - 1,
                    level_idx=cur_level,
                    pred_eff_prob=pre_pred_eff_prob if pre_pred_eff_prob is not None else 0.5,
                    true_eff=true_eff,
                    pred_cos=pred_cos,
                    r1_hit=r1_hit,
                    pred_delta_bin=pre_pred_delta_bin if pre_pred_delta_bin is not None else np.zeros(64, dtype=np.float32),
                    true_delta=delta_info["delta_mask_64"],
                )

            # Store transition in online replay buffer (for non-level-jump frames)
            if self.use_neural and not leveled_up and not is_fatal:
                replay.append(Transition(
                    frame_t=cur_frame_m.copy(),
                    action_id=act_id,
                    click_x=cx,
                    click_y=cy,
                    frame_next=next_frame.copy(),
                    delta_mask_64=delta_info["delta_mask_64"],
                    effect=1.0 if delta_info["effect"] else 0.0,
                    level_idx=cur_level,
                ))
                if len(replay) > 512:
                    replay.pop(0)
                steps_since_adapt += 1

            # Capture milestone / level-completion frames for filmstrip (authentic raw ARC-AGI-3 pixels)
            if capture_rollout and (leveled_up or is_win or delta_info["is_milestone"] or actions_in_game in (1, 5, 15, 30)):
                if len(rollout_frames) < 40:
                    rollout_frames.append({
                        "step": actions_in_game,
                        "level": next_level,
                        "event": "win" if is_win else ("level_up" if leveled_up else ("milestone" if delta_info["is_milestone"] else "step")),
                        "action": chosen_act,
                        "frame": raw_next_frame.copy(),
                    })

            # Update episodic graph & handle level transitions
            if leveled_up or is_win:
                # Cross-level transfer: clear graph G for new map, KEEP adapted Mode 0 weights & replay!
                cur_level = next_level
                actions_in_level = 0
                level_deadend_resets = 0
                graph.clear()
                seen_color_sigs.clear()
                planned_queue.clear()
                timer_det.reset()
                if self.use_neural and model is not None and opt is not None and len(replay) >= 8:
                    self._online_adapt(model, opt, replay, cur_level=max(0, cur_level - 1), rng=rng)
                    steps_since_adapt = 0
                raw_cur_frame = raw_next_frame
                cur_frame = raw_next_frame
                obs = next_obs
                if not is_win and self.arm != "random":
                    cur_node = _register_node(cur_frame, obs.available_actions, actions_in_game, mile=0.0)
                if is_win:
                    break
                continue

            if self.arm != "random":
                assert cur_node is not None
                if is_fatal:
                    cur_node.tried[chosen_act] = (None, "fatal")
                    planned_queue.clear()
                else:
                    next_h = frame_hash(next_frame)
                    if next_h == cur_node.h:
                        cur_node.tried[chosen_act] = (cur_node.h, "noop")
                        planned_queue.clear()
                    else:
                        cur_node.tried[chosen_act] = (next_h, "ok")
                        cur_node.edges[chosen_act] = next_h
                        # Decay parent milestone bonus slightly as we expand from it
                        cur_node.milestone_bonus *= 0.88
                        next_nd = _register_node(
                            next_frame,
                            next_obs.available_actions,
                            actions_in_game,
                            mile=float(delta_info["nonlocal_score"]),
                        )
                        cur_node = next_nd

            # Periodic online Mode 0 adaptation (0 env actions spent!)
            if (
                self.use_neural
                and model is not None
                and opt is not None
                and not is_fatal
                and (steps_since_adapt >= self.online_update_every or (delta_info["is_milestone"] and len(replay) >= 8 and steps_since_adapt >= 4))
            ):
                self._online_adapt(model, opt, replay, cur_level=cur_level, rng=rng)
                self._refresh_graph_embeddings(model, graph)
                steps_since_adapt = 0

            raw_cur_frame = raw_next_frame
            cur_frame = next_frame
            obs = next_obs

        wall_s = time.perf_counter() - t0
        return {
            "game_id": env_info.game_id,
            "title": env_info.title or env_info.game_id,
            "tags": list(env_info.tags or []),
            "levels_completed": int(obs.levels_completed),
            "win_levels": win_levels,
            "state": obs.state.name if hasattr(obs.state, "name") else str(obs.state),
            "actions_taken": actions_in_game,
            "graph_nodes_final": len(graph),
            "wall_time_s": round(wall_s, 2),
            "online_tracker": metrics_tracker if self.use_neural else None,
            "rollout_frames": rollout_frames if capture_rollout else [],
        }


def zlib_crc32(s: str) -> int:
    import zlib
    return zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF


# =============================================================================
# 7. Arm Execution & Official Scorecard Extraction
# =============================================================================
def extract_scorecard_dict(sc: EnvironmentScorecard, env_infos: List[EnvironmentInfo]) -> Dict[str, Any]:
    info_map = {e.game_id: e for e in env_infos}
    per_game: Dict[str, Any] = {}
    tot_levels_done = 0
    tot_levels_all = sum(len(e.baseline_actions or []) for e in env_infos)
    tot_envs_done = 0
    tot_actions = 0
    tot_resets = 0

    for env_score_list in sc.environments:
        gid = env_score_list.id
        run = max(env_score_list.runs, key=lambda r: (r.levels_completed, r.score)) if env_score_list.runs else None
        if run is None:
            continue
        ei = info_map.get(gid)
        win_lvls = len(ei.baseline_actions) if ei and ei.baseline_actions else (len(run.level_scores) if run.level_scores else 0)
        tot_levels_done += int(run.levels_completed)
        if run.completed:
            tot_envs_done += 1
        tot_actions += int(run.actions)
        tot_resets += int(run.resets or 0)
        per_game[gid] = {
            "game_id": gid,
            "title": ei.title if ei else gid,
            "tags": list(ei.tags or []) if ei else [],
            "official_rhae": round(float(run.score), 4),
            "levels_completed": int(run.levels_completed),
            "win_levels": int(win_lvls),
            "completed": bool(run.completed),
            "actions": int(run.actions),
            "resets": int(run.resets or 0),
            "state": run.state.name if run.state and hasattr(run.state, "name") else str(run.state),
            "level_scores": [round(float(x), 3) for x in (run.level_scores or [])],
            "level_actions": [int(x) for x in (run.level_actions or [])],
            "level_baseline_actions": [int(x) for x in (run.level_baseline_actions or [])],
        }

    tags_out: Dict[str, Any] = {}
    for ts in sc.tags_scores:
        tag_id = str(ts.id or "untagged")
        tags_out[tag_id] = {
            "official_rhae": round(float(ts.score), 4),
            "levels_completed": int(ts.levels_completed),
            "number_of_levels": int(ts.number_of_levels or 0),
            "number_of_environments": int(ts.number_of_environments or 0),
            "actions": int(ts.actions),
        }

    return {
        "official_rhae_score": round(float(sc.score), 4),
        "total_levels_completed": tot_levels_done,
        "total_levels": tot_levels_all,
        "total_environments_completed": tot_envs_done,
        "total_environments": len(env_infos),
        "total_actions": tot_actions,
        "total_resets": tot_resets,
        "tags_scores": tags_out,
        "per_game": per_game,
    }


def run_arm_evaluation(
    arm: str,
    env_infos: List[EnvironmentInfo],
    device: torch.device,
    prior_state_dict: Optional[Dict[str, torch.Tensor]],
    max_actions_per_game: int,
    seed: int,
    online_update_every: int,
    online_grad_steps: int,
    offline_mode: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]]]:
    t0 = time.perf_counter()
    quiet_logger = logging.getLogger(f"arc3_{arm}")
    quiet_logger.setLevel(logging.WARNING)
    quiet_logger.handlers.clear()
    quiet_logger.addHandler(logging.NullHandler())

    arc = Arcade(
        environments_dir=ARC_ENV_DIR,
        recordings_dir=ARC_REC_DIR,
        operation_mode=OperationMode.OFFLINE if offline_mode else OperationMode.NORMAL,
        logger=quiet_logger,
    )
    # Ensure arc.available_environments includes all selected env_infos for official scoring
    known_ids = {e.game_id for e in arc.available_environments}
    for ei in env_infos:
        if ei.game_id not in known_ids:
            arc.available_environments.append(ei)

    scorecard_id = arc.create_scorecard(tags=[f"split_jepa_arm:{arm}"])
    runner = ARC3AgentRunner(
        arm=arm,
        device=device,
        prior_state_dict=prior_state_dict,
        seed=seed,
        online_update_every=online_update_every,
        online_grad_steps=online_grad_steps,
    )

    agg_online = OnlineMetricsTracker()
    rollouts_by_game: Dict[str, List[Dict[str, Any]]] = {}
    capture_rollouts = (arm == "split_jepa_prior_online")

    print(f"\n[{arm}] Running across {len(env_infos)} ARC-AGI-3 environments on {device} (budget<={max_actions_per_game}/game)...")
    for idx, ei in enumerate(env_infos, 1):
        res = runner.run_game(
            arc=arc,
            env_info=ei,
            scorecard_id=scorecard_id,
            max_actions_per_game=max_actions_per_game,
            capture_rollout=capture_rollouts,
        )
        if res.get("online_tracker") is not None:
            agg_online.merge_from(res["online_tracker"])
        if capture_rollouts and res.get("rollout_frames"):
            rollouts_by_game[ei.game_id] = res["rollout_frames"]
        tag_str = ",".join(ei.tags or ["none"])
        print(
            f"  [{arm}] ({idx:2d}/{len(env_infos)}) {ei.game_id:16s} [{tag_str:14s}] | "
            f"lvls={res.get('levels_completed', 0)}/{res.get('win_levels', 0)} | "
            f"acts={res.get('actions_taken', 0):3d} | {res.get('wall_time_s', 0):.1f}s"
        )

    sc = arc.close_scorecard(scorecard_id)
    wall_s = time.perf_counter() - t0
    if sc is None:
        raise RuntimeError(f"Failed to retrieve official scorecard for arm={arm}")

    summary = extract_scorecard_dict(sc, env_infos)
    summary["arm"] = arm
    summary["device"] = str(device)
    summary["wall_time_s"] = round(wall_s, 2)
    if arm in ("split_jepa_online", "split_jepa_prior_online"):
        summary["online_world_model_metrics"] = agg_online.summarize()
    print(
        f"[{arm}] OFFICIAL SCORECARD: RHAE={summary['official_rhae_score']:.2f}% | "
        f"Levels={summary['total_levels_completed']}/{summary['total_levels']} | "
        f"EnvsWon={summary['total_environments_completed']}/{summary['total_environments']} | "
        f"Actions={summary['total_actions']} | Wall={wall_s:.1f}s"
    )
    return summary, rollouts_by_game


# =============================================================================
# 8. GPU / CPU Latency & Kernel Profiling (`profile_arc3.json`)
# =============================================================================
def profile_arc3_model(model: ARC3SplitJEPA, device: torch.device, out_path: pathlib.Path) -> Dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    use_amp, amp_dtype = get_amp_dtype(device)
    model_prof = copy.deepcopy(model).to(device)
    model_prof.eval()

    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    def _bench(fn, n_warm: int = 5, n_rep: int = 20) -> float:
        for _ in range(n_warm):
            fn()
        if is_cuda:
            torch.cuda.synchronize(device)
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            for _ in range(n_rep):
                fn()
            ev_e.record()
            torch.cuda.synchronize(device)
            return float(ev_s.elapsed_time(ev_e)) / float(n_rep)
        t0 = time.perf_counter()
        for _ in range(n_rep):
            fn()
        return (time.perf_counter() - t0) * 1000.0 / float(n_rep)

    dummy_f1 = torch.randint(0, NUM_COLORS, (1, 64, 64), device=device)
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
            z1, p1 = model_prof.encode(dummy_f1)

    z32 = z1.expand(32, -1).contiguous()
    p32 = p1.expand(32, -1, -1).contiguous()
    a32 = torch.randint(1, 7, (32,), device=device)
    c32 = torch.randint(0, 64, (32, 2), device=device)

    z128 = z1.expand(128, -1).contiguous()
    p128 = p1.expand(128, -1, -1).contiguous()
    a128 = torch.randint(1, 7, (128,), device=device)
    c128 = torch.randint(0, 64, (128, 2), device=device)

    with torch.no_grad():
        def _run_enc():
            with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                model_prof.encode(dummy_f1)

        def _run_f32():
            with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                model_prof.predict_mode0(z32, p32, a32, c32)

        def _run_f128():
            with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                model_prof.predict_mode0(z128, p128, a128, c128)

        encode_ms = _bench(_run_enc, n_warm=5, n_rep=20)
        frontier32_ms = _bench(_run_f32, n_warm=5, n_rep=20)
        frontier128_ms = _bench(_run_f128, n_warm=3, n_rep=10)

    # Benchmark 6-step online update burst (batch=32)
    opt = torch.optim.AdamW(model_prof.parameters(), lr=3e-4)
    bf0 = torch.randint(0, NUM_COLORS, (32, 64, 64), device=device)
    bf1 = torch.randint(0, NUM_COLORS, (32, 64, 64), device=device)
    bact = torch.randint(1, 7, (32,), device=device)
    bclk = torch.randint(0, 64, (32, 2), device=device)
    bdm = (torch.rand(32, 64, device=device) > 0.85).float()
    beff = (torch.rand(32, device=device) > 0.25).float()

    def _run_online_burst():
        model_prof.train()
        for _ in range(6):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                loss, _ = model_prof.compute_loss(bf0, bact, bclk, bf1, bdm, beff, update_queue=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_prof.parameters(), 1.0)
            opt.step()

    online_6steps_ms = _bench(_run_online_burst, n_warm=1, n_rep=3)

    # Top-10 kernels via torch.profiler
    activities = [torch.profiler.ProfilerActivity.CPU]
    if is_cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    top_kernels: List[Dict[str, Any]] = []
    try:
        with torch.profiler.profile(activities=activities, record_shapes=False) as prof:
            with torch.no_grad():
                _run_enc()
                _run_f32()
        sort_key = "cuda_time_total" if is_cuda else "cpu_time_total"
        for evt in prof.key_averages().table(sort_by=sort_key, row_limit=10).splitlines():
            pass  # ensure aggregation
        avgs = sorted(
            prof.key_averages(),
            key=lambda e: getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0)) if is_cuda else e.cpu_time_total,
            reverse=True,
        )[:10]
        for e in avgs:
            dev_us = float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0)))
            top_kernels.append({
                "name": e.key[:80],
                "calls": int(e.count),
                "cuda_time_ms": round(dev_us / 1000.0, 3),
                "cpu_time_ms": round(float(e.cpu_time_total) / 1000.0, 3),
            })
    except Exception as exc:
        top_kernels = [{"error": str(exc)}]

    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if is_cuda else 0.0
    prof_report = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if is_cuda else "CPU",
        "amp_dtype": str(amp_dtype),
        "param_count": model_prof.param_count(),
        "encode_single_ms": round(encode_ms, 3),
        "frontier_batch32_ms": round(frontier32_ms, 3),
        "frontier_batch128_ms": round(frontier128_ms, 3),
        "online_update_6steps_b32_ms": round(online_6steps_ms, 3),
        "amortized_ms_per_env_step": round(encode_ms + frontier32_ms + online_6steps_ms / 8.0, 3),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "top10_kernels": top_kernels,
    }
    out_path.write_text(json.dumps(prof_report, indent=2), encoding="utf-8")
    print(
        f"[Profile] encode={encode_ms:.2f}ms | frontier(32)={frontier32_ms:.2f}ms | "
        f"online_6steps={online_6steps_ms:.1f}ms | peak_vram={peak_vram_mb:.1f} MB -> {out_path}"
    )
    return prof_report


# =============================================================================
# 9. Publication Figures (`fig_arc3_split_jepa_rhae.png` & `fig_arc3_solved_rollouts.png`)
# =============================================================================
def generate_rhae_figure(report: Dict[str, Any], out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arms_data = report["arms"]
    present_arms = [a for a in ARM_ORDER if a in arms_data]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    fig = plt.figure(figsize=(15.5, 10.5), dpi=240)
    gs = gridspec.GridSpec(2, 2, hspace=0.34, wspace=0.25)

    # --- Panel A: Official RHAE % & Total Levels Completed across Arms 0-3 ---
    ax_a = fig.add_subplot(gs[0, 0])
    xs = np.arange(len(present_arms))
    rhaes = [arms_data[a]["official_rhae_score"] for a in present_arms]
    lvls = [arms_data[a]["total_levels_completed"] for a in present_arms]
    tot_lvls = max(1, arms_data[present_arms[0]]["total_levels"])
    colors = [ARM_COLORS[a] for a in present_arms]

    bars = ax_a.bar(xs, rhaes, width=0.58, color=colors, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    ax_a.axhspan(0.0, 0.5, color="#EF4444", alpha=0.10, zorder=1)
    ax_a.axhline(0.5, color="#DC2626", linestyle=":", linewidth=1.3, zorder=2, label="Published Frontier LLM Launch (<0.5% RHAE)")

    ymax_a = max(max(rhaes) * 1.32, 2.5)
    ax_a.set_ylim(0, ymax_a)
    for bar, r, lv in zip(bars, rhaes, lvls):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + ymax_a * 0.025,
            f"{r:.2f}%\n({lv}/{tot_lvls} lvls)",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0F172A",
        )
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([ARM_LABELS[a] for a in present_arms], fontsize=8.5)
    ax_a.set_ylabel("Official ARC-AGI-3 RHAE Score (%)", fontsize=10, fontweight="bold")
    ax_a.set_title("A. Official ARC-AGI-3 RHAE & Levels Solved (Zero-LLM)", fontsize=11.5, fontweight="bold", pad=10)
    ax_a.legend(loc="upper left", fontsize=8.2, frameon=True)

    # --- Panel B: Per-Tag Breakdown (keyboard / click / keyboard_click) ---
    ax_b = fig.add_subplot(gs[0, 1])
    tag_order = ["keyboard", "click", "keyboard_click"]
    present_tags = [t for t in tag_order if any(t in arms_data[a].get("tags_scores", {}) for a in present_arms)]
    if not present_tags:
        present_tags = sorted({t for a in present_arms for t in arms_data[a].get("tags_scores", {}).keys()})
    if present_tags:
        tx = np.arange(len(present_tags))
        w = 0.76 / max(len(present_arms), 1)
        ymax_b = 1.0
        for i, a in enumerate(present_arms):
            vals = [arms_data[a].get("tags_scores", {}).get(t, {}).get("official_rhae", 0.0) for t in present_tags]
            ymax_b = max(ymax_b, max(vals) * 1.48)
            offset = (i - (len(present_arms) - 1) / 2.0) * w
            bs = ax_b.bar(tx + offset, vals, width=w * 0.92, color=ARM_COLORS[a], label=ARM_SHORT_LABELS[a], edgecolor="#1E293B", linewidth=0.6, zorder=3)
            for b, v in zip(bs, vals):
                if v > 0.01:
                    ax_b.text(b.get_x() + b.get_width() / 2.0, v + ymax_b * 0.02, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax_b.set_ylim(0, max(ymax_b, 2.0))
        ax_b.set_xticks(tx)
        ax_b.set_xticklabels([t.replace("_", "\n+ ") for t in present_tags], fontsize=9.5, fontweight="bold")
        ax_b.legend(loc="upper left", fontsize=8.0, frameon=True, ncol=2)
    else:
        ax_b.text(0.5, 0.5, "No tagged games in selection", ha="center", va="center", transform=ax_b.transAxes)
    ax_b.set_ylabel("Official Tag RHAE (%)", fontsize=10, fontweight="bold")
    ax_b.set_title("B. Official RHAE Breakdown by Interaction Modality Tag", fontsize=11.5, fontweight="bold", pad=10)

    # --- Panel C: Top Per-Game RHAE Comparison ---
    ax_c = fig.add_subplot(gs[1, 0])
    all_gids = sorted({g for a in present_arms for g in arms_data[a].get("per_game", {}).keys()})
    # Rank games by best score across arms (prioritizing solved games)
    ranked_gids = sorted(
        all_gids,
        key=lambda g: (
            max(arms_data[a]["per_game"].get(g, {}).get("official_rhae", 0.0) for a in present_arms),
            max(arms_data[a]["per_game"].get(g, {}).get("levels_completed", 0) for a in present_arms),
            g,
        ),
        reverse=True,
    )[:12]
    if ranked_gids:
        ranked_gids = list(reversed(ranked_gids))
        gy = np.arange(len(ranked_gids))
        comp_arms = [a for a in ("tabular_bfs", "split_jepa_online", "split_jepa_prior_online") if a in present_arms]
        if not comp_arms:
            comp_arms = present_arms
        h = 0.78 / max(len(comp_arms), 1)
        xmax_c = 1.0
        for i, a in enumerate(comp_arms):
            vals = [arms_data[a]["per_game"].get(g, {}).get("official_rhae", 0.0) for g in ranked_gids]
            xmax_c = max(xmax_c, max(vals) * 1.25)
            off = (i - (len(comp_arms) - 1) / 2.0) * h
            ax_c.barh(gy + off, vals, height=h * 0.9, color=ARM_COLORS[a], label=ARM_SHORT_LABELS[a], edgecolor="#1E293B", linewidth=0.5, zorder=3)
        labels_c = []
        for g in ranked_gids:
            best_lv = max(arms_data[a]["per_game"].get(g, {}).get("levels_completed", 0) for a in present_arms)
            wl = arms_data[present_arms[0]]["per_game"].get(g, {}).get("win_levels", 0)
            title = arms_data[present_arms[0]]["per_game"].get(g, {}).get("title", g[:4].upper())
            labels_c.append(f"{title} ({best_lv}/{wl})")
        ax_c.set_xlim(0, max(xmax_c, 2.0))
        ax_c.set_yticks(gy)
        ax_c.set_yticklabels(labels_c, fontsize=8.5)
        ax_c.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax_c.set_xlabel("Official Per-Game RHAE (%)", fontsize=10, fontweight="bold")
    ax_c.set_title("C. Per-Game RHAE & Levels Completed (Top Games)", fontsize=11.5, fontweight="bold", pad=10)

    # --- Panel D: Online Mode 0 World-Model Learning Curve + Profiling Badge ---
    ax_d = fig.add_subplot(gs[1, 1])
    plotted = False
    for arm_key, ls, mk in [("split_jepa_online", "--", "s"), ("split_jepa_prior_online", "-", "o")]:
        if arm_key not in arms_data:
            continue
        om = arms_data[arm_key].get("online_world_model_metrics", {})
        curve = [pt for pt in om.get("learning_curve", []) if pt["n"] > 0]
        if not curve:
            continue
        plotted = True
        cx = np.arange(len(curve))
        eff_y = [pt["effect_acc"] * 100.0 for pt in curve]
        cos_y = [pt["next_z_cos"] * 100.0 for pt in curve]
        ax_d.plot(cx, eff_y, linestyle=ls, marker=mk, linewidth=2.2, markersize=6, color=ARM_COLORS[arm_key], label=f"{ARM_SHORT_LABELS[arm_key]} Effect Acc (%)")
        ax_d.plot(cx, cos_y, linestyle=":", marker=mk, linewidth=1.6, markersize=5, alpha=0.8, color=ARM_COLORS[arm_key], label=f"{ARM_SHORT_LABELS[arm_key]} Next-z Cos (×100)")
        ax_d.set_xticks(cx)
        ax_d.set_xticklabels([pt["step_bin"] for pt in curve], fontsize=9)
    if not plotted:
        ax_d.text(0.5, 0.5, "Online Mode 0 metrics pending", ha="center", va="center", transform=ax_d.transAxes)
    ax_d.set_ylim(0, 114)
    ax_d.set_xlabel("Environment Steps in Unseen Game", fontsize=10, fontweight="bold")
    ax_d.set_ylabel("Online Prequential Metric (%)", fontsize=10, fontweight="bold")
    ax_d.set_title("D. Online Mode 0 World-Model Learning Curve (Zero Leakage)", fontsize=11.5, fontweight="bold", pad=10)
    ax_d.legend(loc="lower right", fontsize=7.3, frameon=True, ncol=1)

    prof = report.get("profiling", {})
    if prof:
        badge = (
            f"15M BF16 Split-JEPA ({prof.get('gpu_name', 'CPU')[:18]})\n"
            f"Enc: {prof.get('encode_single_ms', 0):.2f}ms | M0(32): {prof.get('frontier_batch32_ms', 0):.2f}ms\n"
            f"Adapt(6): {prof.get('online_update_6steps_b32_ms', 0):.1f}ms | {prof.get('peak_vram_mb', 0):.0f}MB"
        )
        ax_d.text(
            0.02, 0.04, badge, transform=ax_d.transAxes, fontsize=7.1,
            va="bottom", ha="left", family="monospace",
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#64748B", alpha=0.92),
        )

    meta = report.get("meta", {})
    fig.suptitle(
        f"Black-Box Zero-LLM Split-JEPA World Model on Official ARC-AGI-3 "
        f"({meta.get('total_environments', 25)} Envs, {meta.get('total_levels', 183)} Levels, Zero Leakage)",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Plot] Saved 4-panel RHAE figure -> {out_path}")


def generate_rollouts_figure(
    rollouts_by_game: Dict[str, List[Dict[str, Any]]],
    arm3_summary: Optional[Dict[str, Any]],
    out_path: pathlib.Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rollouts_by_game:
        return

    per_game = (arm3_summary or {}).get("per_game", {})
    # Prioritize games where levels were completed, then games with rich milestones
    ranked = sorted(
        rollouts_by_game.keys(),
        key=lambda g: (
            per_game.get(g, {}).get("levels_completed", 0),
            per_game.get(g, {}).get("official_rhae", 0.0),
            sum(1 for f in rollouts_by_game[g] if f["event"] in ("level_up", "win", "milestone")),
            len(rollouts_by_game[g]),
        ),
        reverse=True,
    )[:4]

    n_rows = len(ranked)
    n_cols = 6
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15.0, 2.75 * n_rows + 0.8), dpi=220)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_i, gid in enumerate(ranked):
        frames = rollouts_by_game[gid]
        # Pick up to 6 key frames (always keep start + level_ups/wins + evenly spaced milestones)
        if len(frames) <= n_cols:
            picked = frames
        else:
            must = [0]
            for i, f in enumerate(frames):
                if f["event"] in ("level_up", "win") and i not in must:
                    must.append(i)
            must = must[: n_cols - 1]
            if (len(frames) - 1) not in must:
                must.append(len(frames) - 1)
            for idx_lin in np.linspace(0, len(frames) - 1, n_cols, dtype=int).tolist():
                if len(must) >= n_cols:
                    break
                if idx_lin not in must:
                    must.append(idx_lin)
            must = sorted(set(must))[:n_cols]
            picked = [frames[i] for i in must]

        g_info = per_game.get(gid, {})
        title = g_info.get("title", gid[:4].upper())
        lv_done = g_info.get("levels_completed", 0)
        wl = g_info.get("win_levels", "?")
        rhae = g_info.get("official_rhae", 0.0)

        for c_i in range(n_cols):
            ax = axes[r_i, c_i]
            ax.set_xticks([])
            ax.set_yticks([])
            if c_i >= len(picked):
                ax.axis("off")
                continue
            item = picked[c_i]
            rgb = PALETTE_RGB[item["frame"]]
            ax.imshow(rgb, interpolation="nearest")
            act = item.get("action")
            if act is not None and act[0] == 6:
                ax.scatter([act[1]], [act[2]], s=55, facecolors="none", edgecolors="#FF0055", linewidths=1.8)
                ax.scatter([act[1]], [act[2]], s=8, color="#FFFFFF")
                act_txt = f"CLICK({act[1]},{act[2]})"
            elif act is not None:
                act_txt = f"ACT{act[0]}"
            else:
                act_txt = "INIT"

            ev = item["event"]
            border_col = "#10B981" if ev in ("level_up", "win") else ("#3B82F6" if ev == "milestone" else "#334155")
            for sp in ax.spines.values():
                sp.set_edgecolor(border_col)
                sp.set_linewidth(2.4 if ev in ("level_up", "win") else 1.1)

            tag = " ★LVL UP!" if ev == "level_up" else (" ★WIN!" if ev == "win" else (" •mile" if ev == "milestone" else ""))
            ax.set_title(f"t={item['step']} | {act_txt}{tag}", fontsize=8.4, fontweight="bold" if tag else "normal", color="#0F172A", pad=3)
            if c_i == 0:
                ax.set_ylabel(f"{title}\nLvls {lv_done}/{wl}\nRHAE {rhae:.1f}%", fontsize=9.0, fontweight="bold", rotation=0, labelpad=38, va="center")

    fig.suptitle(
        "Split-JEPA (2D Prior + Online) Real 64×64 ARC-AGI-3 Rollouts (Official 16-Color Palette)",
        fontsize=13.0, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0.04, 0.0, 1.0, 0.96])
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Plot] Saved visual rollouts filmstrip -> {out_path}")


# =============================================================================
# 10. Parallel Multi-GPU Worker Helper (Optional `--parallel-gpus` for 2x H200)
# =============================================================================
def _gpu_arm_worker(
    arm_list: List[str],
    gpu_idx: int,
    env_info_dicts: List[Dict[str, Any]],
    ckpt_path_str: str,
    max_actions_per_game: int,
    seed: int,
    online_update_every: int,
    online_grad_steps: int,
    result_queue: Any,
) -> None:
    set_seed(seed)
    device = torch.device(f"cuda:{gpu_idx}") if torch.cuda.is_available() else torch.device("cpu")
    env_infos = [EnvironmentInfo.model_validate(d) for d in env_info_dicts]
    # Restore local_dir for OFFLINE loading
    for ei, d in zip(env_infos, env_info_dicts):
        ei.local_dir = d.get("_local_dir")
    prior_sd = None
    if "split_jepa_prior_online" in arm_list:
        mdl, _ = load_fp16_checkpoint(pathlib.Path(ckpt_path_str), torch.device("cpu"))
        prior_sd = mdl.state_dict()

    for arm in arm_list:
        arm_dev = device if arm in ("split_jepa_online", "split_jepa_prior_online") else torch.device("cpu")
        summary, rollouts = run_arm_evaluation(
            arm=arm,
            env_infos=env_infos,
            device=arm_dev,
            prior_state_dict=prior_sd,
            max_actions_per_game=max_actions_per_game,
            seed=seed,
            online_update_every=online_update_every,
            online_grad_steps=online_grad_steps,
            offline_mode=True,
        )
        result_queue.put((arm, summary, rollouts))


# =============================================================================
# 11. CLI Entry Point
# =============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Black-Box Zero-LLM Split-JEPA 4-Arm ARC-AGI-3 Benchmark")
    p.add_argument("--smoke-test", action="store_true", help="Fast local Mac verification (ls20 & vc33, 40 steps, tiny pretrain)")
    p.add_argument("--games", type=str, default="all", help="Comma-separated game prefixes (e.g. 'ls20,vc33') or 'all' for all 25 official games")
    p.add_argument("--arms", type=str, default="all", help="Comma-separated arms from random,tabular_bfs,split_jepa_online,split_jepa_prior_online or 'all'")
    p.add_argument("--max-actions-per-game", type=int, default=600, help="Hard per-game action cap (identical across all 4 arms)")
    p.add_argument("--pretrain-transitions", type=int, default=40000, help="Synthetic 2D grid-world transitions for procedural pretraining")
    p.add_argument("--pretrain-epochs", type=int, default=12, help="Pretraining epochs on synthetic 2D grid worlds")
    p.add_argument("--pretrain-batch-size", type=int, default=256, help="Pretraining batch size")
    p.add_argument("--load-checkpoint", type=str, default="", help="Optional existing FP16 checkpoint path to skip pretraining")
    p.add_argument("--online-update-every", type=int, default=8, help="Online Mode 0 adaptation interval (in env steps)")
    p.add_argument("--online-grad-steps", type=int, default=6, help="Gradient steps per online Mode 0 adaptation burst")
    p.add_argument("--device", type=str, default="auto", help="Device: auto, cuda:0, cpu")
    p.add_argument("--parallel-gpus", action="store_true", help="Split arms across 2 GPUs if >=2 CUDA devices are available")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--out-report", type=str, default=str(REPORT_PATH_DEFAULT))
    p.add_argument("--out-profile", type=str, default=str(PROFILE_PATH_DEFAULT))
    p.add_argument("--out-ckpt", type=str, default=str(CKPT_PATH_DEFAULT))
    p.add_argument("--out-fig-rhae", type=str, default=str(FIG_RHAE_PATH_DEFAULT))
    p.add_argument("--out-fig-rollouts", type=str, default=str(FIG_ROLLOUTS_PATH_DEFAULT))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.smoke_test:
        if args.games == "all":
            args.games = "ls20,vc33"
        args.max_actions_per_game = min(args.max_actions_per_game, 40)
        args.pretrain_transitions = min(args.pretrain_transitions, 800)
        args.pretrain_epochs = min(args.pretrain_epochs, 2)
        args.pretrain_batch_size = min(args.pretrain_batch_size, 64)
        args.online_update_every = 8
        args.online_grad_steps = 2
        print("=== SMOKE TEST MODE: ls20 & vc33 | max_actions=40 | tiny synthetic pretrain ===")

    device = resolve_device(args.device)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    SUB_ART_DIR.mkdir(parents=True, exist_ok=True)
    pathlib.Path(ARC_ENV_DIR).mkdir(parents=True, exist_ok=True)
    pathlib.Path(ARC_REC_DIR).mkdir(parents=True, exist_ok=True)

    selected_arms = ARM_ORDER if args.arms == "all" else [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in selected_arms:
        if a not in ARM_ORDER:
            raise ValueError(f"Unknown arm '{a}'. Valid: {ARM_ORDER}")

    # 1. Discover official ARC-AGI-3 environments cleanly in /tmp/arc3_envs
    print(f"[ARC-AGI-3] Initializing Arcade(environments_dir='{ARC_ENV_DIR}')...")
    init_logger = logging.getLogger("arc3_init")
    init_logger.setLevel(logging.WARNING)
    init_logger.handlers.clear()
    init_logger.addHandler(logging.NullHandler())
    arc_init = Arcade(
        environments_dir=ARC_ENV_DIR,
        recordings_dir=ARC_REC_DIR,
        operation_mode=OperationMode.NORMAL,
        logger=init_logger,
    )
    all_envs = arc_init.get_environments()
    if args.games == "all":
        env_infos = list(all_envs)
    else:
        prefixes = [g.strip().lower() for g in args.games.split(",") if g.strip()]
        env_infos = [e for e in all_envs if any(e.game_id.lower().startswith(p) for p in prefixes)]
    if not env_infos:
        raise RuntimeError(f"No ARC-AGI-3 environments matched --games='{args.games}'!")

    total_levels = sum(len(e.baseline_actions or []) for e in env_infos)
    print(f"[ARC-AGI-3] Selected {len(env_infos)} environments ({total_levels} total levels): {[e.game_id for e in env_infos]}")

    # 2. Pretrain (or load) the 100% synthetic, zero-leakage procedural 2D Split-JEPA prior
    ckpt_path = pathlib.Path(args.out_ckpt)
    if args.load_checkpoint:
        load_p = pathlib.Path(args.load_checkpoint)
        print(f"[Pretrain] Loading existing FP16 checkpoint from {load_p}...")
        prior_model, pretrain_summary = load_fp16_checkpoint(load_p, device)
    else:
        prior_model, pretrain_summary = pretrain_procedural_prior(
            device=device,
            n_transitions=args.pretrain_transitions,
            epochs=args.pretrain_epochs,
            batch_size=args.pretrain_batch_size,
            seed=args.seed,
            ckpt_path=ckpt_path,
        )

    prior_sd_cpu = {k: v.detach().cpu().float() if torch.is_floating_point(v) else v.detach().cpu() for k, v in prior_model.state_dict().items()}

    # 3. GPU / CPU Latency & Kernel Profiling
    profile_summary = profile_arc3_model(prior_model, device, pathlib.Path(args.out_profile))

    # 4. Run 4 Controlled Arms
    t_eval_start = time.perf_counter()
    arms_results: Dict[str, Any] = {}
    rollouts_by_game: Dict[str, List[Dict[str, Any]]] = {}

    can_parallel = args.parallel_gpus and torch.cuda.is_available() and torch.cuda.device_count() >= 2 and len(selected_arms) >= 2
    if can_parallel:
        # Pre-download all selected environments once so parallel workers can run 100% OFFLINE
        print("[ARC-AGI-3] Pre-caching selected environments into /tmp/arc3_envs for 2-GPU parallel execution...")
        warm_sc = arc_init.create_scorecard(tags=["precache"])
        for ei in env_infos:
            w = arc_init.make(ei.game_id, seed=args.seed, scorecard_id=warm_sc, save_recording=False)
            if w is not None and w.info.local_dir:
                ei.local_dir = w.info.local_dir
        arc_init.close_scorecard(warm_sc)

        env_dicts = []
        for ei in env_infos:
            d = ei.model_dump()
            d["_local_dir"] = ei.local_dir
            env_dicts.append(d)

        # Split arms cleanly across GPU 0 and GPU 1
        g0_arms = [a for a in selected_arms if a in ("random", "tabular_bfs", "split_jepa_online")]
        g1_arms = [a for a in selected_arms if a in ("split_jepa_prior_online",)]
        if not g0_arms:
            g0_arms, g1_arms = selected_arms[: len(selected_arms) // 2], selected_arms[len(selected_arms) // 2 :]
        print(f"[Multi-GPU] Launching 2 CUDA workers: cuda:0={g0_arms} | cuda:1={g1_arms}")
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        p0 = ctx.Process(
            target=_gpu_arm_worker,
            args=(g0_arms, 0, env_dicts, str(ckpt_path), args.max_actions_per_game, args.seed, args.online_update_every, args.online_grad_steps, q),
        )
        p1 = ctx.Process(
            target=_gpu_arm_worker,
            args=(g1_arms, 1, env_dicts, str(ckpt_path), args.max_actions_per_game, args.seed, args.online_update_every, args.online_grad_steps, q),
        )
        p0.start()
        p1.start()
        for _ in range(len(selected_arms)):
            arm_name, summary, r_map = q.get()
            arms_results[arm_name] = summary
            if r_map:
                rollouts_by_game = r_map
        p0.join()
        p1.join()
    else:
        for arm in selected_arms:
            arm_dev = device if arm in ("split_jepa_online", "split_jepa_prior_online") else torch.device("cpu")
            summary, r_map = run_arm_evaluation(
                arm=arm,
                env_infos=env_infos,
                device=arm_dev,
                prior_state_dict=prior_sd_cpu if arm == "split_jepa_prior_online" else None,
                max_actions_per_game=args.max_actions_per_game,
                seed=args.seed,
                online_update_every=args.online_update_every,
                online_grad_steps=args.online_grad_steps,
                offline_mode=False,
            )
            arms_results[arm] = summary
            if r_map:
                rollouts_by_game = r_map

    total_eval_s = time.perf_counter() - t_eval_start

    # 5. Save complete JSON report
    solved_rollout_summary = {
        gid: {
            "n_captured_keyframes": len(frames),
            "events": [f["event"] for f in frames],
            "max_level_reached": max((f["level"] for f in frames), default=0),
        }
        for gid, frames in rollouts_by_game.items()
    }
    report = {
        "meta": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "smoke_test": bool(args.smoke_test),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "seed": args.seed,
            "param_count": prior_model.param_count(),
            "max_actions_per_game": args.max_actions_per_game,
            "level_budget_formula": "min(200, max(60, 3 * baseline_actions[lvl]))",
            "total_environments": len(env_infos),
            "total_levels": total_levels,
            "total_eval_wall_time_s": round(total_eval_s, 2),
            "zero_leakage_attestation": (
                "100% black-box evaluation; zero ARC-AGI-3 source files read or inspected; "
                "pretraining uses strictly disjoint synthetic 2D procedural grid worlds; "
                "environments cached in /tmp/arc3_envs."
            ),
        },
        "pretraining": pretrain_summary,
        "arms": {a: arms_results[a] for a in ARM_ORDER if a in arms_results},
        "profiling": profile_summary,
        "solved_rollout_summary": solved_rollout_summary,
    }
    report_path = pathlib.Path(args.out_report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Report] Saved full benchmark report -> {report_path}")

    # 6. Generate both publication PNG figures
    generate_rhae_figure(report, pathlib.Path(args.out_fig_rhae))
    generate_rollouts_figure(rollouts_by_game, arms_results.get("split_jepa_prior_online"), pathlib.Path(args.out_fig_rollouts))

    # Print crisp final scoreboard table
    print("\n" + "=" * 86)
    print(f"{'ARM':28s} | {'OFFICIAL RHAE':>13s} | {'LEVELS':>10s} | {'ENVS WON':>9s} | {'ACTIONS':>8s} | {'WALL':>7s}")
    print("-" * 86)
    for a in ARM_ORDER:
        if a not in arms_results:
            continue
        s = arms_results[a]
        print(
            f"{a:28s} | {s['official_rhae_score']:12.2f}% | "
            f"{s['total_levels_completed']:4d}/{s['total_levels']:<5d} | "
            f"{s['total_environments_completed']:3d}/{s['total_environments']:<5d} | "
            f"{s['total_actions']:8d} | {s['wall_time_s']:6.1f}s"
        )
    print("=" * 86)


if __name__ == "__main__":
    main()

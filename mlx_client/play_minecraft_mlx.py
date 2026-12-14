#!/usr/bin/env python3
"""Interactive Neural Minecraft Web Client for 303.9M Split-JEPA on Apple Silicon (MLX).

Single-command stdlib Python HTTP server (`http://127.0.0.1:8765`, zero Flask/FastAPI needed)
serving a dark-mode, high-contrast interactive HTML5 Canvas game client + JSON inference API.

Action space (10-dim, matching `scripts/minecraft_split_jepa_runpod.py` & VPT):
    [W, S, A, D, JUMP, SPRINT, SNEAK, ATTACK_OR_USE, MOUSE_DX_NORM, MOUSE_DY_NORM]
Latent space:
    [1, 32, 8, 8] FP16 (DC-AE f32c32, 32x spatial compression -> 256x256 RGB)

Usage:
    # Auto-detects artifacts/minecraft/*.pt checkpoints (auto-converting to MLX on first launch)
    # or cleanly falls back to interactive --demo mode if checkpoints are not present yet:
    python3 mlx_client/play_minecraft_mlx.py

    # Explicit instant demo mode (zero weights required):
    python3 mlx_client/play_minecraft_mlx.py --demo

    # Custom port / decoder options:
    python3 mlx_client/play_minecraft_mlx.py --port 8765 --mock-decoder
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import pathlib
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure sibling imports work whether invoked from repo root or inside mlx_client/
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dcae_decoder import DCAEDecoder, rgb_to_jpeg  # noqa: E402


# 10-dim Minecraft action space matching `minecraft_split_jepa_runpod.py`
ACTION_NAMES = [
    "W",
    "S",
    "A",
    "D",
    "JUMP",
    "SPRINT",
    "SNEAK",
    "ATTACK_OR_USE",
    "MOUSE_DX_NORM",
    "MOUSE_DY_NORM",
]
D_ACT = 10
LATENT_SHAPE = (1, 32, 8, 8)
Z_DIM = 512
STATE_PIPE_BYTES_PER_FRAME = Z_DIM * 2  # 512-d FP16 = 1,024 bytes = 1 KiB/frame -> 30 KiB/s @ 30 Hz

BIOME_SEEDS: List[Dict[str, Any]] = [
    {
        "id": 0,
        "name": "Sunlit Oak Plains",
        "tag": "Plains · Landmarks",
        "sky_top": (38, 112, 224),
        "sky_bot": (146, 206, 250),
        "ground_a": (72, 148, 56),
        "ground_b": (58, 128, 46),
        "accent": (118, 92, 62),
        "foliage": (44, 118, 42),
        "fog": (152, 204, 240),
        "sun_az": 0.45,
        "sun_el": 0.34,
    },
    {
        "id": 1,
        "name": "Birch River Valley",
        "tag": "River · Forest",
        "sky_top": (50, 128, 228),
        "sky_bot": (170, 222, 252),
        "ground_a": (86, 162, 68),
        "ground_b": (42, 122, 178),
        "accent": (212, 208, 198),
        "foliage": (74, 152, 58),
        "fog": (166, 214, 244),
        "sun_az": -0.55,
        "sun_el": 0.40,
    },
    {
        "id": 2,
        "name": "Desert Sandstone Mesa",
        "tag": "Desert · Pyramid",
        "sky_top": (34, 96, 210),
        "sky_bot": (222, 212, 178),
        "ground_a": (214, 192, 134),
        "ground_b": (196, 172, 114),
        "accent": (184, 112, 74),
        "foliage": (76, 136, 54),
        "fog": (224, 206, 164),
        "sun_az": 0.15,
        "sun_el": 0.48,
    },
    {
        "id": 3,
        "name": "Alpine Taiga Peaks",
        "tag": "Snow · Spruce",
        "sky_top": (48, 86, 158),
        "sky_bot": (186, 210, 236),
        "ground_a": (218, 228, 238),
        "ground_b": (176, 192, 208),
        "accent": (108, 118, 132),
        "foliage": (36, 86, 64),
        "fog": (188, 208, 228),
        "sun_az": -0.85,
        "sun_el": 0.28,
    },
    {
        "id": 4,
        "name": "Sunset Coastal Village",
        "tag": "Dusk · Harbor",
        "sky_top": (54, 42, 118),
        "sky_bot": (244, 134, 78),
        "ground_a": (92, 116, 62),
        "ground_b": (56, 84, 132),
        "accent": (152, 96, 56),
        "foliage": (58, 92, 46),
        "fog": (228, 136, 94),
        "sun_az": 0.0,
        "sun_el": 0.14,
    },
]


def _sanitize_action(raw: Any) -> np.ndarray:
    """Validate and clamp a 10-dim Minecraft action vector."""
    arr = np.zeros((D_ACT,), dtype=np.float32)
    if isinstance(raw, (list, tuple, np.ndarray)):
        n = min(D_ACT, len(raw))
        for i in range(n):
            try:
                val = float(raw[i])
                if not math.isfinite(val):
                    val = 0.0
            except (TypeError, ValueError):
                val = 0.0
            arr[i] = val
    # Binary keys [0:8] clamped to [0, 1]; mouse deltas [8:10] clipped to [-2.5, 2.5]
    arr[:8] = np.clip(arr[:8], 0.0, 1.0)
    arr[8:10] = np.clip(arr[8:10], -2.5, 2.5)
    return arr


def _load_seed_latents(seeds_path: Optional[pathlib.Path]) -> Optional[np.ndarray]:
    """Optionally load real encoded Minecraft seed latents `[K, 32, 8, 8]` FP16 if present."""
    candidates: List[pathlib.Path] = []
    if seeds_path is not None:
        candidates.append(seeds_path)
    art_v2 = REPO_ROOT / "artifacts" / "minecraft_v2"
    art_dir = REPO_ROOT / "artifacts" / "minecraft"
    candidates.extend(
        [
            art_v2 / "minecraft_seeds_fp16.npz",
            art_dir / "minecraft_seeds_fp16.npz",
            art_dir / "minecraft_seeds.npz",
            art_dir / "seed_latents.npy",
            art_dir / "minecraft_seed_latents.pt",
        ]
    )

    for path in candidates:
        if not path.exists():
            continue
        try:
            if path.suffix == ".npy":
                arr = np.load(path)
            elif path.suffix == ".npz":
                npz = np.load(path)
                key = "latents" if "latents" in npz.files else npz.files[0]
                arr = npz[key]
            elif path.suffix == ".pt":
                import torch

                obj = torch.load(path, map_location="cpu", weights_only=False)
                if isinstance(obj, dict):
                    for k in ("latents", "seeds", "x0", "lat_test"):
                        if k in obj:
                            obj = obj[k]
                            break
                arr = obj.detach().cpu().numpy() if hasattr(obj, "detach") else np.asarray(obj)
            else:
                continue

            arr = np.asarray(arr, dtype=np.float16)
            if arr.ndim == 5:  # (E, T, 32, 8, 8) -> take frame 0 of each episode
                arr = arr[:, 0]
            if arr.ndim == 3 and arr.shape == (32, 8, 8):
                arr = arr[None, ...]
            if arr.ndim == 4 and arr.shape[1:] == (32, 8, 8):
                print(f"[Seeds] Loaded {arr.shape[0]} real Minecraft seed latents from {path}")
                return arr
        except Exception as exc:
            print(f"[Seeds] Skipping {path} ({exc})")
    return None


class DemoMinecraftEngine:
    """Interactive procedural Neural Minecraft demo engine (zero checkpoints required).

    Faithfully models the exact 10-dim action space, `[1, 32, 8, 8]` FP16 latent shape,
    episodic ring buffer (`mem_stride=6`, max 16 slots), and live `z_t` Persistent JEPA
    Memory ON vs OFF (Oasis-style amnesia & biome drift) toggle!
    """

    def __init__(self, jpeg_quality: int = 85) -> None:
        self.mode = "demo"
        self.jpeg_quality = int(jpeg_quality)
        self.seed_idx = 0
        self.frame_idx = 0
        self.mem_slots = 1
        self.mem_stride = 6

        # Precompute 256x256 normalized ray grid for instant vectorized rendering
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
        self._xx = (xx / 255.0) * 2.0 - 1.0
        self._yy = (yy / 255.0) * 2.0 - 1.0

        # Persistent world state (s_curr, mem_list, x_curr, x_anchor)
        self.s_curr = np.zeros((1, Z_DIM), dtype=np.float32)
        self.mem_list: List[np.ndarray] = []
        self.x_anchor = np.zeros(LATENT_SHAPE, dtype=np.float16)
        self.x_curr = np.zeros(LATENT_SHAPE, dtype=np.float16)

        # Simulated 3D camera + amnesia drift variables
        self.px = 0.0
        self.py = 0.0
        self.pz = 0.0
        self.vy = 0.0
        self.yaw = 0.0
        self.pitch = 0.0
        self.bob_phase = 0.0
        self.attack_anim = 0.0
        self.amnesia_drift = 0.0
        self.hallucination_seed = 0.0
        self.rng = np.random.default_rng(42)
        self._landmarks: List[Tuple[float, float, float, float, int]] = []

        self.reset(0)

    def _build_landmarks(self, seed_idx: int) -> List[Tuple[float, float, float, float, int]]:
        """Deterministic world landmarks (x, z, height, radius, kind) anchored in world space."""
        r = np.random.default_rng(1000 + seed_idx * 97)
        items: List[Tuple[float, float, float, float, int]] = []
        # Hero landmark straight ahead so turning away & back clearly shows memory permanence
        items.append((0.0, 9.5, 2.8, 1.35, 2))  # Tall stone tower / pyramid / lighthouse
        items.append((-3.8, 7.2, 2.0, 0.95, 1))  # Tree / pillar left
        items.append((4.2, 8.0, 2.2, 1.05, 1))   # Tree / pillar right
        for _ in range(18):
            ang = float(r.uniform(0.0, 2.0 * math.pi))
            dist = float(r.uniform(6.0, 24.0))
            lx = math.sin(ang) * dist
            lz = math.cos(ang) * dist
            lh = float(r.uniform(1.3, 3.0))
            lr = float(r.uniform(0.65, 1.35))
            kind = int(r.integers(0, 3))
            items.append((lx, lz, lh, lr, kind))
        return items

    def _pack_latent(self) -> np.ndarray:
        """Pack current simulated state into a deterministic `[1, 32, 8, 8]` FP16 latent."""
        lat = np.zeros(LATENT_SHAPE, dtype=np.float32)
        lat[0, 0] = self.yaw * 0.7
        lat[0, 1] = self.pitch * 1.4
        lat[0, 2] = self.pz * 0.25
        lat[0, 3] = self.px * 0.25
        lat[0, 4] = self.py * 1.5
        lat[0, 5] = float(self.seed_idx) * 0.35
        lat[0, 6] = self.amnesia_drift
        return lat.astype(np.float16)

    def reset(self, seed_idx: int = 0) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.seed_idx = int(seed_idx) % len(BIOME_SEEDS)
        self.frame_idx = 0
        self.px = 0.0
        self.py = 0.0
        self.pz = 0.0
        self.vy = 0.0
        self.yaw = 0.0
        self.pitch = 0.0
        self.bob_phase = 0.0
        self.attack_anim = 0.0
        self.amnesia_drift = 0.0
        self.hallucination_seed = 0.0
        self.rng = np.random.default_rng(42 + self.seed_idx * 13)
        self._landmarks = self._build_landmarks(self.seed_idx)

        self.x_anchor = self._pack_latent()
        self.x_curr = self.x_anchor.copy()
        self.s_curr = np.zeros((1, Z_DIM), dtype=np.float32)
        self.mem_list = [self.s_curr.copy()]
        self.mem_slots = 1

        t_render = time.perf_counter()
        rgb = self._render_voxel_rgb(use_jepa=True, steps=4, cfg=1.8)
        jpg = rgb_to_jpeg(rgb, quality=self.jpeg_quality)
        decode_ms = (time.perf_counter() - t_render) * 1000.0
        core_ms = (t_render - t0) * 1000.0
        return {
            "jpeg": jpg,
            "core_ms": round(core_ms, 2),
            "shader_ms": 0.0,
            "decode_ms": round(decode_ms, 2),
            "frame_idx": self.frame_idx,
            "mem_slots": self.mem_slots,
            "seed_idx": self.seed_idx,
            "seed_name": BIOME_SEEDS[self.seed_idx]["name"],
        }

    def step(
        self,
        action: np.ndarray,
        use_jepa: bool = True,
        steps: int = 4,
        cfg: float = 1.8,
    ) -> Dict[str, Any]:
        t_core0 = time.perf_counter()
        w, s, a, d, jump, sprint, sneak, attack, dx, dy = [float(v) for v in action]

        # Smooth first-person Minecraft camera + kinematics
        self.yaw += dx * 0.14
        self.pitch = float(np.clip(self.pitch + dy * 0.11, -0.58, 0.58))

        speed = 0.34
        if sprint > 0.5 and w > 0.5:
            speed *= 1.55
        if sneak > 0.5:
            speed *= 0.45

        fwd_in = w - s
        lat_in = d - a
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        self.px += (sy * fwd_in + cy * lat_in) * speed
        self.pz += (cy * fwd_in - sy * lat_in) * speed

        if abs(fwd_in) > 0.1 or abs(lat_in) > 0.1:
            self.bob_phase += 0.42 * (1.3 if sprint > 0.5 else 1.0)

        # Jump / gravity
        if jump > 0.5 and self.py <= 0.001:
            self.vy = 0.24
        self.py += self.vy
        self.vy -= 0.048
        if self.py <= 0.0:
            self.py = 0.0
            self.vy = 0.0

        self.attack_anim = 1.0 if attack > 0.5 else max(0.0, self.attack_anim - 0.35)
        self.frame_idx += 1

        # Persistent JEPA memory vs Memoryless Oasis-style drift
        if use_jepa:
            # Gently snap any prior amnesia drift back toward persistent z_t anchor
            self.amnesia_drift *= 0.72
            self.s_curr[0, :6] = np.array(
                [math.sin(self.yaw), math.cos(self.yaw), self.pitch, self.px, self.pz, self.py],
                dtype=np.float32,
            )
            if self.frame_idx % self.mem_stride == 0:
                self.mem_list.append(self.s_curr.copy())
                if len(self.mem_list) > 16:
                    self.mem_list = self.mem_list[-16:]
            self.mem_slots = len(self.mem_list)
        else:
            # Without z_t, turning/moving causes rapid Oasis-style biome amnesia & drift
            motion_mag = abs(dx) + abs(dy) + 0.35 * (abs(fwd_in) + abs(lat_in)) + 0.08
            self.amnesia_drift = min(1.0, self.amnesia_drift + 0.045 * motion_mag)
            self.hallucination_seed += 0.11 * motion_mag

        self.x_curr = self._pack_latent()
        t_core1 = time.perf_counter()

        # Render shader + decode
        t_sh0 = time.perf_counter()
        rgb = self._render_voxel_rgb(use_jepa=use_jepa, steps=steps, cfg=cfg, sneak=sneak > 0.5)
        t_sh1 = time.perf_counter()

        jpg = rgb_to_jpeg(rgb, quality=self.jpeg_quality)
        t_dec1 = time.perf_counter()

        return {
            "jpeg": jpg,
            "core_ms": round((t_core1 - t_core0) * 1000.0, 2) if use_jepa else 0.0,
            "shader_ms": round((t_sh1 - t_sh0) * 1000.0, 2),
            "decode_ms": round((t_dec1 - t_sh1) * 1000.0, 2),
            "frame_idx": self.frame_idx,
            "mem_slots": self.mem_slots,
        }

    def _render_voxel_rgb(
        self,
        use_jepa: bool,
        steps: int,
        cfg: float,
        sneak: bool = False,
    ) -> np.ndarray:
        """Render a crisp 256x256 Minecraft-style voxel perspective scene."""
        base_biome = BIOME_SEEDS[self.seed_idx]

        # When z_t is OFF, blend toward a hallucinated shifting biome palette!
        if not use_jepa and self.amnesia_drift > 0.01:
            alt_idx = (self.seed_idx + 1 + int(self.hallucination_seed) % (len(BIOME_SEEDS) - 1)) % len(BIOME_SEEDS)
            alt_biome = BIOME_SEEDS[alt_idx]
            blend = float(np.clip(self.amnesia_drift * 0.88, 0.0, 0.92))

            def mix_col(k: str) -> Tuple[float, float, float]:
                c0 = base_biome[k]
                c1 = alt_biome[k]
                return (
                    c0[0] * (1.0 - blend) + c1[0] * blend,
                    c0[1] * (1.0 - blend) + c1[1] * blend,
                    c0[2] * (1.0 - blend) + c1[2] * blend,
                )

            sky_top = mix_col("sky_top")
            sky_bot = mix_col("sky_bot")
            g_a = mix_col("ground_a")
            g_b = mix_col("ground_b")
            accent = mix_col("accent")
            foliage = mix_col("foliage")
            fog_col = mix_col("fog")
        else:
            sky_top = base_biome["sky_top"]
            sky_bot = base_biome["sky_bot"]
            g_a = base_biome["ground_a"]
            g_b = base_biome["ground_b"]
            accent = base_biome["accent"]
            foliage = base_biome["foliage"]
            fog_col = base_biome["fog"]

        eye_h = 0.85 + self.py * 0.95 - (0.22 if sneak else 0.0) + 0.025 * math.sin(self.bob_phase)
        horizon = -self.pitch * 0.92

        # Sky gradient
        sky_t = np.clip((horizon - self._yy) / 1.25, 0.0, 1.0)
        rgb = np.empty((256, 256, 3), dtype=np.float32)
        for ch in range(3):
            rgb[:, :, ch] = sky_bot[ch] * (1.0 - sky_t) + sky_top[ch] * sky_t

        # Square Minecraft sun + blocky clouds in sky
        sun_dx = math.atan2(math.sin(base_biome["sun_az"] - self.yaw), math.cos(base_biome["sun_az"] - self.yaw))
        sun_sx = sun_dx * 1.15
        sun_sy = horizon - base_biome["sun_el"]
        sun_mask = (np.abs(self._xx - sun_sx) < 0.085) & (np.abs(self._yy - sun_sy) < 0.085) & (self._yy < horizon)
        rgb[sun_mask] = (255.0, 246.0, 198.0)

        # Distant voxel mountain ridge along horizon (periodic in azimuth)
        az = self.yaw + self._xx * 0.78 + (self.hallucination_seed * 0.6 if not use_jepa else 0.0)
        ridge = (
            0.09
            + 0.065 * np.sin(az * 2.0 + self.seed_idx * 1.3)
            + 0.04 * np.cos(az * 5.0 - self.seed_idx * 0.7)
            + 0.025 * np.sign(np.sin(az * 11.0))
        )
        # Pixelate ridge into blocky steps
        ridge_y = horizon - np.maximum(0.02, np.round(ridge * 16.0) / 16.0)
        mtn_mask = (self._yy >= ridge_y) & (self._yy < horizon)
        for ch in range(3):
            rgb[:, :, ch] = np.where(mtn_mask, fog_col[ch] * 0.72 + accent[ch] * 0.28, rgb[:, :, ch])

        # Perspective ground plane (voxel 1m grid with Minecraft grass/sand/water shading)
        ground_mask = self._yy >= horizon
        dy = np.maximum(self._yy - horizon, 0.018)
        depth = eye_h / dy
        wx_cam = self._xx * depth * 1.05
        wz_cam = depth

        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        wx = wx_cam * cy + wz_cam * sy + self.px
        wz = -wx_cam * sy + wz_cam * cy + self.pz

        gx = np.floor(wx).astype(np.int32)
        gz = np.floor(wz).astype(np.int32)
        checker = ((gx + gz) & 1).astype(np.float32)

        # Sub-block micro-texture (4x4 pixel blocks per voxel tile)
        fx = np.floor((wx - gx) * 4.0).astype(np.int32)
        fz = np.floor((wz - gz) * 4.0).astype(np.int32)
        grain = (((gx * 73 + gz * 37 + fx * 13 + fz * 29) & 7).astype(np.float32) - 3.5) * 3.8

        # Optional river strip in biome 1 or coastline in biome 4
        if self.seed_idx == 1:
            is_water = np.abs(wx - 2.5 * np.sin(wz * 0.18)) < 2.2
        elif self.seed_idx == 4:
            is_water = wx > 4.5
        else:
            is_water = np.zeros_like(ground_mask, dtype=bool)

        fog = np.clip(np.exp(-depth * 0.068), 0.10, 1.0)
        for ch in range(3):
            tile_c = g_a[ch] * (1.0 - checker) + g_b[ch] * checker + grain
            if self.seed_idx in (1, 4):
                water_c = (44.0, 126.0, 198.0)[ch] + grain * 0.5
                tile_c = np.where(is_water, water_c, tile_c)
            shaded = tile_c * fog + fog_col[ch] * (1.0 - fog)
            rgb[:, :, ch] = np.where(ground_mask, shaded, rgb[:, :, ch])

        # Project persistent 3D voxel landmarks (trees, stone tower, monoliths) sorted back-to-front
        proj_items: List[Tuple[float, float, float, float, int]] = []
        for idx_l, (lx, lz, lh, lr, kind) in enumerate(self._landmarks):
            if not use_jepa and self.amnesia_drift > 0.15:
                # Amnesia: landmarks drift, vanish, or teleport when out of immediate view!
                shift = self.amnesia_drift * 5.0
                lx = lx + math.sin(self.hallucination_seed + idx_l * 1.7) * shift
                lz = lz + math.cos(self.hallucination_seed + idx_l * 1.3) * shift
            dx_w = lx - self.px
            dz_w = lz - self.pz
            cam_z = dx_w * sy + dz_w * cy
            cam_x = dx_w * cy - dz_w * sy
            if 0.85 < cam_z < 28.0:
                proj_items.append((cam_z, cam_x, lh, lr, kind))

        proj_items.sort(key=lambda item: -item[0])  # Painter's algorithm (far -> near)
        for cam_z, cam_x, lh, lr, kind in proj_items:
            sx = cam_x / (cam_z * 1.05)
            if abs(sx) > 1.35:
                continue
            y_base = horizon + eye_h / cam_z
            y_top = horizon + (eye_h - lh) / cam_z
            half_w = lr / (cam_z * 1.05)

            x0 = max(0, int((sx - half_w + 1.0) * 127.5))
            x1 = min(256, int((sx + half_w + 1.0) * 127.5))
            y0 = max(0, int((y_top + 1.0) * 127.5))
            y1 = min(256, int((y_base + 1.0) * 127.5))
            if x1 <= x0 or y1 <= y0:
                continue

            l_fog = float(np.clip(math.exp(-cam_z * 0.068), 0.14, 1.0))

            if kind == 1:
                # Voxel Tree (trunk + leafy canopy block)
                trunk_w = max(2, (x1 - x0) // 3)
                tx0 = (x0 + x1 - trunk_w) // 2
                tx1 = min(256, tx0 + trunk_w)
                canopy_y1 = y0 + max(4, int((y1 - y0) * 0.56))
                trunk_col = tuple(accent[c] * l_fog + fog_col[c] * (1.0 - l_fog) for c in range(3))
                leaf_col = tuple(foliage[c] * l_fog + fog_col[c] * (1.0 - l_fog) for c in range(3))
                leaf_hi = tuple(min(255.0, leaf_col[c] * 1.15) for c in range(3))
                rgb[canopy_y1:y1, tx0:tx1] = trunk_col
                rgb[y0:canopy_y1, x0:x1] = leaf_col
                # Sunlit top band on canopy
                top_band = max(y0 + 1, y0 + (canopy_y1 - y0) // 4)
                rgb[y0:top_band, x0:x1] = leaf_hi
            elif kind == 2:
                # Hero Stone / Sandstone Landmark Tower with glowing torch beacon
                stone_a = (158.0, 156.0, 150.0) if self.seed_idx != 2 else (210.0, 178.0, 122.0)
                stone_b = (122.0, 120.0, 116.0) if self.seed_idx != 2 else (178.0, 142.0, 92.0)
                col_a = tuple(stone_a[c] * l_fog + fog_col[c] * (1.0 - l_fog) for c in range(3))
                col_b = tuple(stone_b[c] * l_fog + fog_col[c] * (1.0 - l_fog) for c in range(3))
                mid_x = (x0 + x1) // 2
                rgb[y0:y1, x0:mid_x] = col_a
                rgb[y0:y1, mid_x:x1] = col_b
                # Warm lantern window near top
                wy0 = y0 + max(2, (y1 - y0) // 6)
                wy1 = min(y1, wy0 + max(3, (y1 - y0) // 6))
                wx0 = x0 + max(1, (x1 - x0) // 3)
                wx1 = max(wx0 + 2, x1 - max(1, (x1 - x0) // 3))
                if wy1 > wy0 and wx1 > wx0:
                    rgb[wy0:wy1, wx0:wx1] = (255.0, 212.0, 112.0)
            else:
                # Voxel boulder / crate block
                bx_col = tuple(accent[c] * 0.9 * l_fog + fog_col[c] * (1.0 - l_fog) for c in range(3))
                rgb[y0:y1, x0:x1] = bx_col

        # First-person blocky right hand / pickaxe swing when Attack/Use (`F`) is active
        hand_lift = int(self.attack_anim * 22)
        hx0, hx1 = 196 - hand_lift // 2, 236 - hand_lift // 3
        hy0, hy1 = 192 - hand_lift, 256
        rgb[max(0, hy0) : hy1, max(0, hx0) : min(256, hx1)] = (196.0, 150.0, 116.0)
        rgb[max(0, hy0) : min(256, hy0 + 10), max(0, hx0) : min(256, hx1)] = (218.0, 174.0, 138.0)

        # Reflect ODE steps & CFG subtly in crispness / memoryless noise so sliders feel alive
        if not use_jepa and self.amnesia_drift > 0.08:
            noise_scale = self.amnesia_drift * 16.0
            rgb += self.rng.normal(0.0, noise_scale, size=rgb.shape).astype(np.float32)
        if steps <= 2:
            # 2-step ODE has slightly softer high-frequency texture than 4/8 steps
            rgb = 0.85 * rgb + 0.15 * np.roll(rgb, 1, axis=1)
        if cfg > 1.8:
            # Higher CFG boosts contrast/saturation slightly
            boost = 1.0 + (cfg - 1.8) * 0.14
            mean_v = rgb.mean(axis=2, keepdims=True)
            rgb = mean_v + (rgb - mean_v) * boost

        return np.clip(rgb, 0, 255).astype(np.uint8)


class MLXEngineWrapper:
    """Adapter around `mlx_client.mlx_split_jepa.MLXSplitMinecraftEngine` + `DCAEDecoder`.

    Handles automatic `.pt` -> MLX `.safetensors` conversion via `convert_pt_to_mlx.py`
    on first launch and normalizes `reset()` / `step()` outputs into consistent HUD telemetry.
    """

    def __init__(
        self,
        core_ckpt: pathlib.Path,
        shader_ckpt: pathlib.Path,
        mlx_weights_dir: pathlib.Path,
        decoder: DCAEDecoder,
        seed_latents: Optional[np.ndarray] = None,
    ) -> None:
        self.mode = "mlx"
        self.decoder = decoder
        self.seed_latents = seed_latents
        self.seed_idx = 0
        self.frame_idx = 0
        self.mem_slots = 1
        self.mem_stride = 6
        self._calibrated_core_ms: Optional[float] = None

        import mlx.core as mx  # type: ignore
        from mlx_split_jepa import MLXSplitMinecraftEngine  # type: ignore

        mlx_weights_dir.mkdir(parents=True, exist_ok=True)
        core_mlx = mlx_weights_dir / "minecraft_50m_core_mlx.safetensors"
        shader_mlx = mlx_weights_dir / "minecraft_250m_shader_mlx.safetensors"

        # Auto-convert PyTorch FP16 checkpoints -> MLX safetensors on first launch if needed
        if not core_mlx.exists() or not shader_mlx.exists():
            self._auto_convert(core_ckpt, shader_ckpt, mlx_weights_dir, core_mlx, shader_mlx)

        print(f"[MLX] Loading 303.9M Split-JEPA weights from {mlx_weights_dir} (FP16, mx.compile=True)...")
        t0 = time.perf_counter()
        self.engine = MLXSplitMinecraftEngine.from_weights(
            core_path=core_mlx,
            shader_path=shader_mlx,
            dtype=mx.float16,
            compile_model=True,
        )
        print(f"[MLX] 303.9M Split-JEPA Engine loaded in {time.perf_counter() - t0:.2f}s")
        self.reset(0)

    def _auto_convert(
        self,
        core_ckpt: pathlib.Path,
        shader_ckpt: pathlib.Path,
        mlx_dir: pathlib.Path,
        core_mlx: pathlib.Path,
        shader_mlx: pathlib.Path,
    ) -> None:
        """Auto-convert PyTorch FP16 checkpoints into MLX `.safetensors` via `convert_pt_to_mlx.py`."""
        from convert_pt_to_mlx import convert_core_checkpoint, convert_shader_checkpoint  # type: ignore

        if not core_mlx.exists():
            print(f"[MLX] First launch: converting {core_ckpt.name} -> {core_mlx.name}...")
            saved, n_p = convert_core_checkpoint(
                core_ckpt, mlx_dir / "minecraft_50m_core_mlx", fmt="safetensors", dtype=np.float16
            )
            print(f"[MLX]   Core ready: {saved} ({n_p / 1e6:.2f}M params)")
        if not shader_mlx.exists():
            print(f"[MLX] First launch: converting {shader_ckpt.name} -> {shader_mlx.name}...")
            saved, n_p = convert_shader_checkpoint(
                shader_ckpt, mlx_dir / "minecraft_250m_shader_mlx", fmt="safetensors", dtype=np.float16
            )
            print(f"[MLX]   Shader ready: {saved} ({n_p / 1e6:.2f}M params)")

    def _get_seed_latent(self, seed_idx: int) -> np.ndarray:
        if self.seed_latents is not None and len(self.seed_latents) > 0:
            idx = seed_idx % len(self.seed_latents)
            return self.seed_latents[idx : idx + 1].copy()
        rng = np.random.default_rng(100 + seed_idx * 31)
        return (rng.standard_normal(LATENT_SHAPE) * 0.65).astype(np.float16)

    def _calibrate_core_ms_once(self) -> float:
        """Measure single-step 52.4M Core forward latency once (non-destructive) so per-frame
        inference stays fused in a single Metal graph without extra mx.eval barriers."""
        if self._calibrated_core_ms is not None:
            return self._calibrated_core_ms
        try:
            import mlx.core as mx  # type: ignore

            if self.engine.s_curr is not None and self.engine.mem_list:
                dummy_act = mx.zeros((1, D_ACT), dtype=self.engine.dtype)
                mem_bank = mx.stack(self.engine.mem_list[-self.engine.max_mem_len :], axis=1)
                # Warmup compile + measure
                s_q = self.engine.ring_buffer(self.engine.s_curr, mem_bank)
                _ = self.engine._get_compiled_pred_fwd()(s_q, dummy_act)
                mx.eval(_)
                t0 = time.perf_counter()
                s_q = self.engine.ring_buffer(self.engine.s_curr, mem_bank)
                out = self.engine._get_compiled_pred_fwd()(s_q, dummy_act)
                mx.eval(out)
                self._calibrated_core_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return self._calibrated_core_ms
        except Exception:
            pass
        self._calibrated_core_ms = 1.5
        return self._calibrated_core_ms

    def reset(self, seed_idx: int = 0) -> Dict[str, Any]:
        n_seeds = max(len(BIOME_SEEDS), len(self.seed_latents) if self.seed_latents is not None else 1)
        self.seed_idx = int(seed_idx) % n_seeds
        self.frame_idx = 0
        self.mem_slots = 1
        x0 = self._get_seed_latent(self.seed_idx)

        t0 = time.perf_counter()
        x0_out = self.engine.reset(x0)
        core_ms = (time.perf_counter() - t0) * 1000.0
        jpg, decode_ms = self.decoder.decode_jpeg(x0_out)
        seed_name = (
            BIOME_SEEDS[self.seed_idx]["name"]
            if self.seed_idx < len(BIOME_SEEDS)
            else f"Minecraft Seed #{self.seed_idx}"
        )
        return {
            "jpeg": jpg,
            "core_ms": round(core_ms, 2),
            "shader_ms": 0.0,
            "decode_ms": round(decode_ms, 2),
            "frame_idx": self.frame_idx,
            "mem_slots": len(self.engine.mem_list) if hasattr(self.engine, "mem_list") else 1,
            "seed_idx": self.seed_idx,
            "seed_name": seed_name,
        }

    def step(
        self,
        action: np.ndarray,
        use_jepa: bool = True,
        steps: int = 4,
        cfg: float = 1.8,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        x_next = self.engine.step(
            action,
            use_jepa_memory=bool(use_jepa),
            steps=int(steps),
            cfg_scale=float(cfg),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if use_jepa:
            est_core = min(elapsed_ms * 0.4, self._calibrate_core_ms_once())
            core_ms = est_core
            shader_ms = max(0.0, elapsed_ms - core_ms)
        else:
            core_ms = 0.0
            shader_ms = elapsed_ms

        jpg, decode_ms = self.decoder.decode_jpeg(x_next)

        self.frame_idx = int(getattr(self.engine, "step_count", self.frame_idx + 1))
        if hasattr(self.engine, "mem_list"):
            self.mem_slots = len(self.engine.mem_list)
        elif use_jepa and self.frame_idx % self.mem_stride == 0:
            self.mem_slots = min(16, self.mem_slots + 1)

        return {
            "jpeg": jpg,
            "core_ms": round(core_ms, 2),
            "shader_ms": round(shader_ms, 2),
            "decode_ms": round(decode_ms, 2),
            "frame_idx": self.frame_idx,
            "mem_slots": self.mem_slots,
        }


class MinecraftSession:
    """Thread-safe controller owning the active engine (MLX or Demo) and telemetry."""

    def __init__(
        self,
        core_ckpt: pathlib.Path,
        shader_ckpt: pathlib.Path,
        mlx_weights_dir: pathlib.Path,
        seeds_path: Optional[pathlib.Path],
        force_demo: bool = False,
        mock_decoder: bool = False,
        decoder_device: str = "auto",
        jpeg_quality: int = 85,
    ) -> None:
        self._lock = threading.Lock()
        self.core_ckpt = core_ckpt
        self.shader_ckpt = shader_ckpt
        self.mlx_weights_dir = mlx_weights_dir
        self.decoder_backend = "procedural-voxel"
        self.status_note = ""
        self._ema_fps = 0.0

        seed_latents = _load_seed_latents(seeds_path)
        checkpoints_ready = (core_ckpt.exists() and shader_ckpt.exists()) or (
            (mlx_weights_dir / "minecraft_50m_core_mlx.safetensors").exists()
            and (mlx_weights_dir / "minecraft_250m_shader_mlx.safetensors").exists()
        )
        mlx_module_ready = (SCRIPT_DIR / "mlx_split_jepa.py").exists()

        if not force_demo and checkpoints_ready and mlx_module_ready:
            try:
                decoder = DCAEDecoder(
                    device=decoder_device,
                    mock=mock_decoder,
                    jpeg_quality=jpeg_quality,
                    allow_mock_fallback=True,
                )
                self.engine: Any = MLXEngineWrapper(
                    core_ckpt=core_ckpt,
                    shader_ckpt=shader_ckpt,
                    mlx_weights_dir=mlx_weights_dir,
                    decoder=decoder,
                    seed_latents=seed_latents,
                )
                self.decoder_backend = decoder.backend_name
                self.status_note = "Live 303.9M Split-JEPA MLX Inference Active"
                return
            except Exception as exc:
                print(f"[Server] MLX engine initialization failed ({exc}); launching in --demo mode.")
                self.status_note = f"Demo fallback (MLX init error: {exc})"
        elif force_demo:
            self.status_note = "Interactive Demo Mode (--demo)"
        elif not checkpoints_ready:
            self.status_note = (
                "Interactive Demo Mode (awaiting artifacts/minecraft/minecraft_50m_core_fp16.pt "
                "& minecraft_250m_shader_fp16.pt)"
            )
        else:
            self.status_note = "Interactive Demo Mode (awaiting mlx_client/mlx_split_jepa.py)"

        self.engine = DemoMinecraftEngine(jpeg_quality=jpeg_quality)
        self.decoder_backend = "mock-voxel-rgb" if mock_decoder else "demo-voxel-rgb"

    def status(self) -> Dict[str, Any]:
        return {
            "mode": self.engine.mode,
            "decoder": self.decoder_backend,
            "note": self.status_note,
            "architecture": "52.4M Persistent-RAM SADL Core + 251.5M 4-Step DiT = 303.9M Split-JEPA",
            "action_names": ACTION_NAMES,
            "latent_shape": list(LATENT_SHAPE),
            "pipe_bytes_per_frame": STATE_PIPE_BYTES_PER_FRAME,
            "pipe_kib_s_30hz": round(STATE_PIPE_BYTES_PER_FRAME * 30.0 / 1024.0, 1),
            "seeds": [{"id": b["id"], "name": b["name"], "tag": b["tag"]} for b in BIOME_SEEDS],
            "checkpoints_found": self.core_ckpt.exists() and self.shader_ckpt.exists(),
        }

    def reset(self, seed_idx: int = 0) -> Dict[str, Any]:
        with self._lock:
            out = self.engine.reset(seed_idx=seed_idx)
            self._ema_fps = 0.0
            return {
                "image": base64.b64encode(out["jpeg"]).decode("ascii"),
                "core_ms": out["core_ms"],
                "shader_ms": out["shader_ms"],
                "decode_ms": out["decode_ms"],
                "total_ms": round(out["core_ms"] + out["shader_ms"] + out["decode_ms"], 2),
                "fps": 0.0,
                "frame_idx": out["frame_idx"],
                "mem_slots": out["mem_slots"],
                "seed_idx": out["seed_idx"],
                "seed_name": out["seed_name"],
                "pipe_kib_s": 30.0,
                "mode": self.engine.mode,
                "decoder": self.decoder_backend,
            }

    def step(self, action_raw: Any, use_jepa: bool = True, steps: int = 4, cfg: float = 1.8) -> Dict[str, Any]:
        action = _sanitize_action(action_raw)
        steps_clamped = int(steps) if int(steps) in (2, 4, 8) else max(1, min(16, int(steps)))
        cfg_clamped = float(np.clip(float(cfg), 1.0, 2.5))

        with self._lock:
            t0 = time.perf_counter()
            out = self.engine.step(action, use_jepa=bool(use_jepa), steps=steps_clamped, cfg=cfg_clamped)
            wall_ms = max(0.1, (time.perf_counter() - t0) * 1000.0)
            inst_fps = 1000.0 / wall_ms
            self._ema_fps = inst_fps if self._ema_fps <= 0.0 else (0.75 * self._ema_fps + 0.25 * inst_fps)
            total_ms = round(out["core_ms"] + out["shader_ms"] + out["decode_ms"], 2)
            # 512-d FP16 z_t state vector = 1 KiB/frame -> 30 KiB/s nominal @ 30 Hz (0 when z_t OFF)
            pipe_kib_s = 30.0 if use_jepa else 0.0
            return {
                "image": base64.b64encode(out["jpeg"]).decode("ascii"),
                "core_ms": out["core_ms"],
                "shader_ms": out["shader_ms"],
                "decode_ms": out["decode_ms"],
                "total_ms": total_ms,
                "fps": round(self._ema_fps, 1),
                "frame_idx": out["frame_idx"],
                "mem_slots": out["mem_slots"],
                "use_jepa": bool(use_jepa),
                "steps": steps_clamped,
                "cfg": round(cfg_clamped, 2),
                "pipe_kib_s": pipe_kib_s,
                "mode": self.engine.mode,
                "decoder": self.decoder_backend,
            }


HTML_CLIENT = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Split-JEPA Neural Minecraft (303.9M · Apple Silicon MLX)</title>
<style>
  :root {
    --bg: #070a0f;
    --panel: #0f141e;
    --panel-2: #151c29;
    --border: #232e42;
    --text: #e6edf7;
    --muted: #8a99b2;
    --emerald: #10b981;
    --emerald-glow: rgba(16, 185, 129, 0.22);
    --crimson: #ef4444;
    --crimson-glow: rgba(239, 68, 68, 0.24);
    --amber: #f59e0b;
    --indigo: #6366f1;
    --cyan: #06b6d4;
    --mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: radial-gradient(circle at 18% 0%, #111b2e 0%, var(--bg) 52%);
    color: var(--text);
    font-family: var(--sans);
    min-height: 100vh;
    -webkit-font-smoothing: antialiased;
  }

  .app {
    max-width: 1180px;
    margin: 0 auto;
    padding: 16px 20px 26px;
  }

  /* Header Bar */
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 16px;
    background: rgba(15, 20, 30, 0.88);
    border: 1px solid var(--border);
    border-radius: 14px;
    backdrop-filter: blur(10px);
    margin-bottom: 16px;
    flex-wrap: wrap;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }

  .brand-mark {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    background: linear-gradient(135deg, #10b981 0%, #059669 55%, #06b6d4 100%);
    display: grid;
    place-items: center;
    font-family: var(--mono);
    font-weight: 800;
    font-size: 14px;
    color: #03150e;
    box-shadow: 0 0 20px var(--emerald-glow);
  }

  .brand h1 {
    margin: 0;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.01em;
  }

  .brand .sub {
    font-size: 12px;
    color: var(--muted);
    font-family: var(--mono);
  }

  .badges {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }

  .pill {
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 600;
    padding: 5px 10px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--text);
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }

  .pill.mlx { border-color: rgba(16, 185, 129, 0.55); color: #6ee7b7; background: rgba(16, 185, 129, 0.12); }
  .pill.demo { border-color: rgba(245, 158, 11, 0.55); color: #fcd34d; background: rgba(245, 158, 11, 0.12); }
  .pill.pipe { border-color: rgba(6, 182, 212, 0.45); color: #67e8f9; background: rgba(6, 182, 212, 0.10); }

  .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: currentColor;
  }

  /* Main 2-column layout */
  .grid {
    display: grid;
    grid-template-columns: minmax(320px, 556px) minmax(300px, 1fr);
    gap: 18px;
    align-items: start;
  }

  @media (max-width: 960px) {
    .grid { grid-template-columns: 1fr; }
  }

  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px;
  }

  /* Canvas Stage */
  .stage-card {
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }

  .viewport-wrap {
    position: relative;
    width: 100%;
    max-width: 528px;
    margin: 0 auto;
    aspect-ratio: 1 / 1;
    border-radius: 12px;
    overflow: hidden;
    border: 2px solid rgba(16, 185, 129, 0.5);
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.55), 0 0 28px var(--emerald-glow);
    background: #04060a;
    cursor: crosshair;
    user-select: none;
    touch-action: none;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
  }

  .viewport-wrap.amnesia {
    border-color: rgba(239, 68, 68, 0.8);
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.55), 0 0 32px var(--crimson-glow);
  }

  #gameCanvas {
    width: 100%;
    height: 100%;
    display: block;
    image-rendering: pixelated;
  }

  /* Center crosshair */
  .crosshair {
    position: absolute;
    left: 50%;
    top: 50%;
    transform: translate(-50%, -50%);
    pointer-events: none;
    width: 18px;
    height: 18px;
    opacity: 0.78;
  }
  .crosshair::before, .crosshair::after {
    content: "";
    position: absolute;
    background: rgba(255, 255, 255, 0.92);
    box-shadow: 0 0 3px rgba(0, 0, 0, 0.9);
  }
  .crosshair::before { left: 8px; top: 0; width: 2px; height: 18px; }
  .crosshair::after { left: 0; top: 8px; width: 18px; height: 2px; }

  .hud-overlay-top {
    position: absolute;
    top: 10px;
    left: 10px;
    right: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    pointer-events: none;
    gap: 8px;
  }

  .hud-chip {
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
    padding: 4px 9px;
    border-radius: 7px;
    background: rgba(7, 10, 15, 0.76);
    border: 1px solid rgba(255, 255, 255, 0.14);
    backdrop-filter: blur(6px);
    letter-spacing: 0.03em;
  }

  .hud-chip.on { color: #34d399; border-color: rgba(16, 185, 129, 0.6); }
  .hud-chip.off {
    color: #fca5a5;
    border-color: rgba(239, 68, 68, 0.8);
    background: rgba(127, 29, 29, 0.78);
    animation: pulseWarn 1.2s ease-in-out infinite;
  }

  @keyframes pulseWarn {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.65; }
  }

  .hud-overlay-bot {
    position: absolute;
    bottom: 10px;
    left: 10px;
    right: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    pointer-events: none;
    font-family: var(--mono);
    font-size: 11px;
    color: rgba(230, 237, 247, 0.85);
  }

  .paused-banner {
    position: absolute;
    inset: 0;
    display: none;
    align-items: center;
    justify-content: center;
    background: rgba(7, 10, 15, 0.45);
    pointer-events: none;
  }
  .paused-banner.show { display: flex; }
  .paused-banner span {
    font-family: var(--mono);
    font-weight: 800;
    font-size: 15px;
    letter-spacing: 0.14em;
    padding: 8px 18px;
    border-radius: 9px;
    background: rgba(15, 20, 30, 0.92);
    border: 1px solid var(--amber);
    color: #fde68a;
  }

  /* Active Key & Look Visualizer */
  .input-viz {
    display: grid;
    grid-template-columns: auto 1fr auto;
    gap: 12px;
    align-items: center;
    padding: 10px 12px;
    border-radius: 10px;
    background: var(--panel-2);
    border: 1px solid var(--border);
  }

  .wasd-grid {
    display: grid;
    grid-template-columns: repeat(3, 34px);
    grid-template-rows: repeat(2, 32px);
    gap: 5px;
  }

  .keycap {
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
    border-radius: 7px;
    border: 1px solid #2d3a52;
    background: #0c111a;
    color: var(--muted);
    display: grid;
    place-items: center;
    cursor: pointer;
    user-select: none;
    transition: all 0.08s ease;
    padding: 0 7px;
    min-height: 32px;
  }

  .keycap:hover { border-color: #495d82; color: var(--text); }
  .keycap.active {
    background: rgba(16, 185, 129, 0.22);
    border-color: var(--emerald);
    color: #ecfdf5;
    box-shadow: 0 0 12px var(--emerald-glow);
    transform: translateY(1px);
  }

  .mod-keys {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    justify-content: center;
  }

  .look-pad {
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .radar {
    width: 68px;
    height: 68px;
    border-radius: 50%;
    border: 1px solid #2d3a52;
    background: radial-gradient(circle, #141d2e 0%, #090d14 100%);
    position: relative;
  }
  .radar::before, .radar::after {
    content: "";
    position: absolute;
    background: rgba(138, 153, 178, 0.22);
  }
  .radar::before { left: 50%; top: 6px; bottom: 6px; width: 1px; }
  .radar::after { top: 50%; left: 6px; right: 6px; height: 1px; }

  .radar-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--cyan);
    box-shadow: 0 0 10px rgba(6, 182, 212, 0.8);
    position: absolute;
    left: 50%;
    top: 50%;
    transform: translate(-50%, -50%);
    transition: left 0.05s linear, top 0.05s linear;
  }

  /* Sidebar */
  .sidebar {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }

  .section-title {
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--muted);
    margin: 0 0 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }

  /* Big Persistent JEPA Toggle */
  .jepa-toggle {
    width: 100%;
    border-radius: 12px;
    padding: 13px 14px;
    border: 1.5px solid var(--emerald);
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(6, 182, 212, 0.08));
    color: var(--text);
    cursor: pointer;
    text-align: left;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    transition: all 0.18s ease;
    box-shadow: 0 0 22px rgba(16, 185, 129, 0.15);
  }

  .jepa-toggle.off {
    border-color: var(--crimson);
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.22), rgba(245, 158, 11, 0.08));
    box-shadow: 0 0 22px rgba(239, 68, 68, 0.2);
  }

  .jepa-toggle .jt-title {
    font-size: 14px;
    font-weight: 700;
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .jepa-toggle .jt-sub {
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 3px;
    line-height: 1.35;
  }

  .switch-pill {
    flex-shrink: 0;
    width: 48px;
    height: 26px;
    border-radius: 999px;
    background: var(--emerald);
    position: relative;
    transition: background 0.18s ease;
  }
  .switch-pill::after {
    content: "";
    position: absolute;
    width: 20px;
    height: 20px;
    border-radius: 50%;
    background: #fff;
    top: 3px;
    left: 25px;
    transition: left 0.18s ease;
  }
  .jepa-toggle.off .switch-pill { background: var(--crimson); }
  .jepa-toggle.off .switch-pill::after { left: 3px; }

  /* Telemetry Grid */
  .telemetry-hero {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    margin-bottom: 10px;
  }

  .fps-big {
    font-family: var(--mono);
    font-size: 30px;
    font-weight: 800;
    color: #34d399;
    line-height: 1;
  }
  .fps-big span {
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    margin-left: 4px;
  }

  .metrics-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 8px;
    margin-bottom: 10px;
  }

  .metric {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 8px 10px;
  }

  .metric .m-label {
    font-size: 10.5px;
    color: var(--muted);
    font-family: var(--mono);
    text-transform: uppercase;
  }

  .metric .m-val {
    font-family: var(--mono);
    font-size: 15px;
    font-weight: 700;
    margin-top: 2px;
  }

  .latency-bar {
    height: 8px;
    border-radius: 999px;
    background: #0a0e16;
    overflow: hidden;
    display: flex;
    border: 1px solid var(--border);
  }
  .lb-core { background: var(--emerald); transition: width 0.12s linear; }
  .lb-shader { background: var(--indigo); transition: width 0.12s linear; }
  .lb-decode { background: var(--amber); transition: width 0.12s linear; }

  .bar-legend {
    display: flex;
    justify-content: space-between;
    margin-top: 6px;
    font-family: var(--mono);
    font-size: 10.5px;
    color: var(--muted);
  }
  .bar-legend i {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 2px;
    margin-right: 4px;
    vertical-align: middle;
  }

  /* Sliders & Controls */
  .ctrl-row {
    margin-bottom: 12px;
  }
  .ctrl-row:last-child { margin-bottom: 0; }

  .ctrl-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12.5px;
    margin-bottom: 6px;
  }

  .ctrl-val {
    font-family: var(--mono);
    font-weight: 700;
    color: #93c5fd;
  }

  .seg-group {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
    margin-bottom: 6px;
  }

  .seg-btn {
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 700;
    padding: 7px 0;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--muted);
    cursor: pointer;
    transition: all 0.12s ease;
  }
  .seg-btn.active {
    background: rgba(99, 102, 241, 0.22);
    border-color: var(--indigo);
    color: #e0e7ff;
  }

  input[type="range"] {
    width: 100%;
    accent-color: var(--indigo);
    cursor: pointer;
  }

  select {
    width: 100%;
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 13px;
    font-family: var(--sans);
    outline: none;
  }
  select:focus { border-color: var(--indigo); }

  .btn-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 8px;
    margin-top: 10px;
  }

  .btn {
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 700;
    padding: 9px 10px;
    border-radius: 9px;
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--text);
    cursor: pointer;
    transition: all 0.12s ease;
  }
  .btn:hover { background: #1d2638; border-color: #3a4c6b; }
  .btn.primary { border-color: rgba(16, 185, 129, 0.55); color: #6ee7b7; }
  .btn.warn { border-color: rgba(245, 158, 11, 0.55); color: #fde68a; }

  .help-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 6px 10px;
    font-size: 11.5px;
    color: var(--muted);
  }
  .help-grid kbd {
    font-family: var(--mono);
    font-size: 10.5px;
    padding: 2px 5px;
    border-radius: 4px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--text);
    margin-right: 4px;
  }

  .status-footer {
    margin-top: 8px;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    text-align: center;
  }
</style>
</head>
<body>
<div class="app">
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark">SJ</div>
      <div>
        <h1>Split-JEPA Neural Minecraft</h1>
        <div class="sub">52.4M Persistent-RAM Core + 251.5M 4-Step DiT = 303.9M · DC-AE f32c32</div>
      </div>
    </div>
    <div class="badges">
      <span id="modePill" class="pill demo"><span class="dot"></span>CONNECTING...</span>
      <span id="decoderPill" class="pill">DECODER: ...</span>
      <span id="pipePill" class="pill pipe">STATE PIPE: 30 KiB/s</span>
      <span id="framePill" class="pill">FRAME #0000</span>
    </div>
  </header>

  <main class="grid">
    <!-- Left Column: Live 512x512 Neural Canvas + Active Key Visualizer -->
    <section class="card stage-card">
      <div id="viewportWrap" class="viewport-wrap">
        <canvas id="gameCanvas" width="512" height="512"></canvas>
        <div class="crosshair"></div>
        <div class="hud-overlay-top">
          <div id="hudMemoryBadge" class="hud-chip on">z_t MEMORY: ON · RING 1/16</div>
          <div id="hudSeedBadge" class="hud-chip">Sunlit Oak Plains</div>
        </div>
        <div class="hud-overlay-bot">
          <span id="hudLookHint">Drag canvas or Arrows/IJKL to look · WASD move</span>
          <span id="hudActionEcho">IDLE</span>
        </div>
        <div id="pausedBanner" class="paused-banner"><span>PAUSED · PRESS P OR STEP</span></div>
      </div>

      <div class="input-viz">
        <div class="wasd-grid">
          <div></div>
          <button class="keycap" data-key="w" title="Move Forward (W)">W</button>
          <div></div>
          <button class="keycap" data-key="a" title="Strafe Left (A)">A</button>
          <button class="keycap" data-key="s" title="Move Back (S)">S</button>
          <button class="keycap" data-key="d" title="Strafe Right (D)">D</button>
        </div>

        <div class="mod-keys">
          <button class="keycap" data-key="space" title="Jump (Space)">SPACE</button>
          <button class="keycap" data-key="shift" title="Sneak (Shift)">SHIFT</button>
          <button class="keycap" data-key="ctrl" title="Sprint (Ctrl)">CTRL</button>
          <button class="keycap" data-key="f" title="Attack / Use (F)">F·USE</button>
          <button class="keycap" data-look="left" title="Look Left (← / J)">←</button>
          <button class="keycap" data-look="up" title="Look Up (↑ / I)">↑</button>
          <button class="keycap" data-look="down" title="Look Down (↓ / K)">↓</button>
          <button class="keycap" data-look="right" title="Look Right (→ / L)">→</button>
        </div>

        <div class="look-pad" title="Mouse / Camera Look Vector (dx, dy)">
          <div class="radar">
            <div id="radarDot" class="radar-dot"></div>
          </div>
        </div>
      </div>
    </section>

    <!-- Right Column: Controls & Telemetry HUD -->
    <aside class="sidebar">
      <!-- Live z_t Persistent JEPA Memory Toggle -->
      <div class="card">
        <div class="section-title">
          <span>Persistent World Memory</span>
          <span>Hotkey: Z</span>
        </div>
        <button id="jepaToggle" class="jepa-toggle" type="button">
          <div>
            <div class="jt-title" id="jepaTitle">z_t Persistent JEPA Memory: ON</div>
            <div class="jt-sub" id="jepaSub">
              52.4M SADL Core + 16-slot Episodic Ring Buffer anchoring 3D geometry.
            </div>
          </div>
          <div class="switch-pill"></div>
        </button>
      </div>

      <!-- Live Telemetry HUD -->
      <div class="card">
        <div class="section-title">
          <span>Live Telemetry HUD</span>
          <span id="totalMsLabel">0.0 ms/frame</span>
        </div>
        <div class="telemetry-hero">
          <div class="fps-big"><span id="fpsVal" style="font-size:30px;color:#34d399;margin:0">0.0</span><span>FPS</span></div>
          <div style="font-family:var(--mono);font-size:12px;color:var(--muted)">
            Frame <strong id="frameVal" style="color:var(--text)">0</strong>
          </div>
        </div>
        <div class="metrics-grid">
          <div class="metric">
            <div class="m-label">Core (52.4M)</div>
            <div class="m-val" id="coreMsVal" style="color:#34d399">0.0 ms</div>
          </div>
          <div class="metric">
            <div class="m-label">Shader (251.5M)</div>
            <div class="m-val" id="shaderMsVal" style="color:#a5b4fc">0.0 ms</div>
          </div>
          <div class="metric">
            <div class="m-label">DC-AE Decode</div>
            <div class="m-val" id="decodeMsVal" style="color:#fcd34d">0.0 ms</div>
          </div>
          <div class="metric">
            <div class="m-label">State Pipe</div>
            <div class="m-val" id="pipeVal" style="color:#67e8f9">30.0 KiB/s</div>
          </div>
        </div>
        <div class="latency-bar">
          <div id="lbCore" class="lb-core" style="width:15%"></div>
          <div id="lbShader" class="lb-shader" style="width:65%"></div>
          <div id="lbDecode" class="lb-decode" style="width:20%"></div>
        </div>
        <div class="bar-legend">
          <span><i style="background:var(--emerald)"></i>Core</span>
          <span><i style="background:var(--indigo)"></i>DiT Shader</span>
          <span><i style="background:var(--amber)"></i>DC-AE + JPEG</span>
        </div>
      </div>

      <!-- Shader & Seed Controls -->
      <div class="card">
        <div class="section-title">
          <span>Neural Shader &amp; World Controls</span>
          <span>Euler ODE</span>
        </div>

        <div class="ctrl-row">
          <div class="ctrl-head">
            <span>ODE Integration Steps</span>
            <span class="ctrl-val" id="stepsLabel">4 steps</span>
          </div>
          <div class="seg-group">
            <button class="seg-btn" data-steps="2" type="button">2 Steps (Fast)</button>
            <button class="seg-btn active" data-steps="4" type="button">4 Steps</button>
            <button class="seg-btn" data-steps="8" type="button">8 Steps (HQ)</button>
          </div>
          <input id="stepsSlider" type="range" min="0" max="2" step="1" value="1" />
        </div>

        <div class="ctrl-row">
          <div class="ctrl-head">
            <span>CFG Guidance Scale</span>
            <span class="ctrl-val" id="cfgLabel">1.8</span>
          </div>
          <input id="cfgSlider" type="range" min="1.0" max="2.5" step="0.1" value="1.8" />
        </div>

        <div class="ctrl-row">
          <div class="ctrl-head">
            <span>Starting Biome Seed</span>
            <span class="ctrl-val" id="seedTag">Plains</span>
          </div>
          <select id="seedSelect"></select>
        </div>

        <div class="btn-grid">
          <button id="pauseBtn" class="btn warn" type="button">Pause (P)</button>
          <button id="stepBtn" class="btn" type="button">Step +1 (.)</button>
          <button id="resetBtn" class="btn primary" type="button">Reset World (R)</button>
          <button id="shotBtn" class="btn" type="button">Save PNG</button>
        </div>
      </div>

      <!-- Controls Reference -->
      <div class="card">
        <div class="section-title"><span>Controls</span><span>10-Dim VPT Action Space</span></div>
        <div class="help-grid">
          <div><kbd>W A S D</kbd> Move</div>
          <div><kbd>Drag / ←↑↓→</kbd> Look</div>
          <div><kbd>J I K L</kbd> Look Alt</div>
          <div><kbd>Space</kbd> Jump</div>
          <div><kbd>Shift</kbd> Sneak</div>
          <div><kbd>Ctrl</kbd> Sprint</div>
          <div><kbd>F</kbd> Attack / Use</div>
          <div><kbd>Z</kbd> Toggle z_t Memory</div>
          <div><kbd>R</kbd> Reset World</div>
          <div><kbd>P / .</kbd> Pause / Step</div>
        </div>
      </div>
    </aside>
  </main>

  <div id="statusFooter" class="status-footer">Initializing Split-JEPA client...</div>
</div>

<script>
(() => {
  const canvas = document.getElementById("gameCanvas");
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = false;

  const STEP_VALUES = [2, 4, 8];

  const state = {
    useJepa: true,
    steps: 4,
    cfg: 1.8,
    seedIdx: 0,
    paused: false,
    inFlight: false,
    frameIdx: 0,
    seeds: [],
    keys: {
      w: false, s: false, a: false, d: false,
      space: false, ctrl: false, shift: false, f: false,
      lookLeft: false, lookRight: false, lookUp: false, lookDown: false,
    },
    dragActive: false,
    lastPointerX: 0,
    lastPointerY: 0,
    mouseDxAccum: 0,
    mouseDyAccum: 0,
  };

  // DOM refs
  const viewportWrap = document.getElementById("viewportWrap");
  const modePill = document.getElementById("modePill");
  const decoderPill = document.getElementById("decoderPill");
  const pipePill = document.getElementById("pipePill");
  const framePill = document.getElementById("framePill");
  const hudMemoryBadge = document.getElementById("hudMemoryBadge");
  const hudSeedBadge = document.getElementById("hudSeedBadge");
  const hudActionEcho = document.getElementById("hudActionEcho");
  const pausedBanner = document.getElementById("pausedBanner");
  const radarDot = document.getElementById("radarDot");

  const jepaToggle = document.getElementById("jepaToggle");
  const jepaTitle = document.getElementById("jepaTitle");
  const jepaSub = document.getElementById("jepaSub");

  const fpsVal = document.getElementById("fpsVal");
  const frameVal = document.getElementById("frameVal");
  const coreMsVal = document.getElementById("coreMsVal");
  const shaderMsVal = document.getElementById("shaderMsVal");
  const decodeMsVal = document.getElementById("decodeMsVal");
  const pipeVal = document.getElementById("pipeVal");
  const totalMsLabel = document.getElementById("totalMsLabel");
  const lbCore = document.getElementById("lbCore");
  const lbShader = document.getElementById("lbShader");
  const lbDecode = document.getElementById("lbDecode");

  const stepsSlider = document.getElementById("stepsSlider");
  const stepsLabel = document.getElementById("stepsLabel");
  const segBtns = Array.from(document.querySelectorAll(".seg-btn"));
  const cfgSlider = document.getElementById("cfgSlider");
  const cfgLabel = document.getElementById("cfgLabel");
  const seedSelect = document.getElementById("seedSelect");
  const seedTag = document.getElementById("seedTag");
  const pauseBtn = document.getElementById("pauseBtn");
  const stepBtn = document.getElementById("stepBtn");
  const resetBtn = document.getElementById("resetBtn");
  const shotBtn = document.getElementById("shotBtn");
  const statusFooter = document.getElementById("statusFooter");

  const imgObj = new Image();
  imgObj.onload = () => {
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(imgObj, 0, 0, canvas.width, canvas.height);
  };

  function drawBase64Jpeg(b64) {
    if (!b64) return;
    imgObj.src = "data:image/jpeg;base64," + b64;
  }

  function updateJepaUI(memSlots = 1) {
    if (state.useJepa) {
      viewportWrap.classList.remove("amnesia");
      jepaToggle.classList.remove("off");
      jepaTitle.textContent = "z_t Persistent JEPA Memory: ON";
      jepaSub.textContent = "52.4M SADL Core + 16-slot Episodic Ring Buffer anchoring 3D world geometry.";
      hudMemoryBadge.className = "hud-chip on";
      hudMemoryBadge.textContent = `z_t MEMORY: ON · RING ${memSlots}/16`;
      pipePill.textContent = "STATE PIPE: 30 KiB/s";
    } else {
      viewportWrap.classList.add("amnesia");
      jepaToggle.classList.add("off");
      jepaTitle.textContent = "z_t Persistent JEPA Memory: OFF";
      jepaSub.textContent = "Memoryless 251.5M Shader (null_z) — witness Oasis-style amnesia & drift!";
      hudMemoryBadge.className = "hud-chip off";
      hudMemoryBadge.textContent = "z_t OFF · MEMORYLESS AMNESIA";
      pipePill.textContent = "STATE PIPE: 0 KiB/s";
    }
  }

  function setSteps(val) {
    state.steps = val;
    const idx = STEP_VALUES.indexOf(val);
    stepsSlider.value = idx >= 0 ? String(idx) : "1";
    stepsLabel.textContent = `${val} steps`;
    segBtns.forEach((b) => b.classList.toggle("active", Number(b.dataset.steps) === val));
  }

  function setPaused(p) {
    state.paused = p;
    pausedBanner.classList.toggle("show", p);
    pauseBtn.textContent = p ? "Resume (P)" : "Pause (P)";
  }

  function buildActionVector() {
    let dx = state.mouseDxAccum;
    let dy = state.mouseDyAccum;
    state.mouseDxAccum *= 0.25;
    state.mouseDyAccum *= 0.25;
    if (Math.abs(state.mouseDxAccum) < 0.01) state.mouseDxAccum = 0;
    if (Math.abs(state.mouseDyAccum) < 0.01) state.mouseDyAccum = 0;

    if (state.keys.lookLeft) dx -= 1.05;
    if (state.keys.lookRight) dx += 1.05;
    if (state.keys.lookUp) dy -= 0.9;
    if (state.keys.lookDown) dy += 0.9;

    dx = Math.max(-2.5, Math.min(2.5, dx));
    dy = Math.max(-2.5, Math.min(2.5, dy));

    // Exact 10-dim Minecraft action space:
    // [W, S, A, D, JUMP, SPRINT, SNEAK, ATTACK_OR_USE, MOUSE_DX_NORM, MOUSE_DY_NORM]
    return [
      state.keys.w ? 1.0 : 0.0,
      state.keys.s ? 1.0 : 0.0,
      state.keys.a ? 1.0 : 0.0,
      state.keys.d ? 1.0 : 0.0,
      state.keys.space ? 1.0 : 0.0,
      state.keys.ctrl ? 1.0 : 0.0,
      state.keys.shift ? 1.0 : 0.0,
      state.keys.f ? 1.0 : 0.0,
      Number(dx.toFixed(3)),
      Number(dy.toFixed(3)),
    ];
  }

  function updateInputVisualizer(action) {
    document.querySelectorAll(".keycap[data-key]").forEach((el) => {
      const k = el.dataset.key;
      el.classList.toggle("active", Boolean(state.keys[k]));
    });
    document.querySelectorAll(".keycap[data-look]").forEach((el) => {
      const dir = el.dataset.look;
      const on =
        (dir === "left" && state.keys.lookLeft) ||
        (dir === "right" && state.keys.lookRight) ||
        (dir === "up" && state.keys.lookUp) ||
        (dir === "down" && state.keys.lookDown);
      el.classList.toggle("active", on);
    });

    const dx = action ? action[8] : 0;
    const dy = action ? action[9] : 0;
    const rx = 50 + (dx / 2.5) * 38;
    const ry = 50 + (dy / 2.5) * 38;
    radarDot.style.left = `${rx}%`;
    radarDot.style.top = `${ry}%`;

    const activeLabels = [];
    const names = ["W", "S", "A", "D", "JUMP", "SPRINT", "SNEAK", "USE"];
    if (action) {
      for (let i = 0; i < 8; i++) {
        if (action[i] > 0.5) activeLabels.push(names[i]);
      }
      if (Math.abs(dx) > 0.05 || Math.abs(dy) > 0.05) {
        activeLabels.push(`LOOK(${dx.toFixed(1)},${dy.toFixed(1)})`);
      }
    }
    hudActionEcho.textContent = activeLabels.length ? activeLabels.join(" + ") : "IDLE";
  }

  function updateTelemetry(data) {
    state.frameIdx = data.frame_idx ?? state.frameIdx;
    const fStr = String(state.frameIdx).padStart(4, "0");
    framePill.textContent = `FRAME #${fStr}`;
    frameVal.textContent = String(state.frameIdx);

    const fps = Number(data.fps || 0);
    fpsVal.textContent = fps.toFixed(1);

    const cMs = Number(data.core_ms || 0);
    const sMs = Number(data.shader_ms || 0);
    const dMs = Number(data.decode_ms || 0);
    const tot = Math.max(0.01, cMs + sMs + dMs);

    coreMsVal.textContent = `${cMs.toFixed(1)} ms`;
    shaderMsVal.textContent = `${sMs.toFixed(1)} ms`;
    decodeMsVal.textContent = `${dMs.toFixed(1)} ms`;
    pipeVal.textContent = `${Number(data.pipe_kib_s ?? 30).toFixed(1)} KiB/s`;
    totalMsLabel.textContent = `${tot.toFixed(1)} ms/frame`;

    lbCore.style.width = `${Math.max(2, (cMs / tot) * 100)}%`;
    lbShader.style.width = `${Math.max(2, (sMs / tot) * 100)}%`;
    lbDecode.style.width = `${Math.max(2, (dMs / tot) * 100)}%`;

    updateJepaUI(data.mem_slots ?? 1);
  }

  async function apiPost(url, payload) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return await resp.json();
  }

  async function resetWorld(seedIdx = state.seedIdx) {
    state.seedIdx = Number(seedIdx);
    seedSelect.value = String(state.seedIdx);
    const seedMeta = state.seeds.find((s) => s.id === state.seedIdx);
    if (seedMeta) {
      seedTag.textContent = seedMeta.tag;
      hudSeedBadge.textContent = seedMeta.name;
    }
    try {
      state.inFlight = true;
      const data = await apiPost("/api/reset", { seed_idx: state.seedIdx });
      drawBase64Jpeg(data.image);
      updateTelemetry(data);
    } catch (err) {
      statusFooter.textContent = `Reset error: ${err.message}`;
    } finally {
      state.inFlight = false;
    }
  }

  async function runOneStep() {
    if (state.inFlight) return;
    state.inFlight = true;
    const action = buildActionVector();
    updateInputVisualizer(action);
    try {
      const data = await apiPost("/api/step", {
        action,
        use_jepa: state.useJepa,
        steps: state.steps,
        cfg: state.cfg,
      });
      drawBase64Jpeg(data.image);
      updateTelemetry(data);
    } catch (err) {
      statusFooter.textContent = `Step error: ${err.message}`;
    } finally {
      state.inFlight = false;
    }
  }

  // Smooth main loop: paces cleanly to server inference speed without request pileup
  async function mainLoop() {
    if (!state.paused && !state.inFlight) {
      await runOneStep();
    } else {
      updateInputVisualizer(null);
    }
    setTimeout(mainLoop, state.paused ? 80 : 12);
  }

  // Keyboard handling
  function setKeyState(e, isDown) {
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
    if (tag === "select" || tag === "input" || tag === "textarea") return;

    const code = e.code;
    const key = e.key.toLowerCase();

    if (["Space", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(code)) {
      e.preventDefault();
    }

    if (isDown && !e.repeat) {
      if (key === "z") {
        state.useJepa = !state.useJepa;
        updateJepaUI();
        return;
      }
      if (key === "r") {
        resetWorld(state.seedIdx);
        return;
      }
      if (key === "p") {
        setPaused(!state.paused);
        return;
      }
      if (key === ".") {
        if (!state.paused) setPaused(true);
        runOneStep();
        return;
      }
    }

    if (key === "w") state.keys.w = isDown;
    else if (key === "s") state.keys.s = isDown;
    else if (key === "a") state.keys.a = isDown;
    else if (key === "d") state.keys.d = isDown;
    else if (code === "Space") state.keys.space = isDown;
    else if (code === "ShiftLeft" || code === "ShiftRight") state.keys.shift = isDown;
    else if (code === "ControlLeft" || code === "ControlRight") state.keys.ctrl = isDown;
    else if (key === "f") state.keys.f = isDown;
    else if (code === "ArrowLeft" || key === "j") state.keys.lookLeft = isDown;
    else if (code === "ArrowRight" || key === "l") state.keys.lookRight = isDown;
    else if (code === "ArrowUp" || key === "i") state.keys.lookUp = isDown;
    else if (code === "ArrowDown" || key === "k") state.keys.lookDown = isDown;
  }

  window.addEventListener("keydown", (e) => setKeyState(e, true));
  window.addEventListener("keyup", (e) => setKeyState(e, false));
  window.addEventListener("blur", () => {
    Object.keys(state.keys).forEach((k) => { state.keys[k] = false; });
    state.dragActive = false;
  });

  // Canvas pointer-drag look control
  viewportWrap.addEventListener("pointerdown", (e) => {
    state.dragActive = true;
    state.lastPointerX = e.clientX;
    state.lastPointerY = e.clientY;
    viewportWrap.setPointerCapture(e.pointerId);
  });
  viewportWrap.addEventListener("pointermove", (e) => {
    if (!state.dragActive) return;
    const dx = e.clientX - state.lastPointerX;
    const dy = e.clientY - state.lastPointerY;
    state.lastPointerX = e.clientX;
    state.lastPointerY = e.clientY;
    state.mouseDxAccum = Math.max(-2.5, Math.min(2.5, state.mouseDxAccum + dx * 0.032));
    state.mouseDyAccum = Math.max(-2.5, Math.min(2.5, state.mouseDyAccum + dy * 0.032));
  });
  const endDrag = () => { state.dragActive = false; };
  viewportWrap.addEventListener("pointerup", endDrag);
  viewportWrap.addEventListener("pointercancel", endDrag);

  // On-screen interactive visualizer buttons (press & hold)
  document.querySelectorAll(".keycap[data-key]").forEach((btn) => {
    const k = btn.dataset.key;
    btn.addEventListener("pointerdown", () => { state.keys[k] = true; });
    const off = () => { state.keys[k] = false; };
    btn.addEventListener("pointerup", off);
    btn.addEventListener("pointerleave", off);
  });
  document.querySelectorAll(".keycap[data-look]").forEach((btn) => {
    const map = { left: "lookLeft", right: "lookRight", up: "lookUp", down: "lookDown" };
    const k = map[btn.dataset.look];
    btn.addEventListener("pointerdown", () => { state.keys[k] = true; });
    const off = () => { state.keys[k] = false; };
    btn.addEventListener("pointerup", off);
    btn.addEventListener("pointerleave", off);
  });

  // Sidebar controls
  jepaToggle.addEventListener("click", () => {
    state.useJepa = !state.useJepa;
    updateJepaUI();
  });

  segBtns.forEach((b) => {
    b.addEventListener("click", () => setSteps(Number(b.dataset.steps)));
  });
  stepsSlider.addEventListener("input", () => {
    setSteps(STEP_VALUES[Number(stepsSlider.value)] || 4);
  });

  cfgSlider.addEventListener("input", () => {
    state.cfg = Number(cfgSlider.value);
    cfgLabel.textContent = state.cfg.toFixed(1);
  });

  seedSelect.addEventListener("change", () => resetWorld(Number(seedSelect.value)));
  pauseBtn.addEventListener("click", () => setPaused(!state.paused));
  stepBtn.addEventListener("click", () => {
    if (!state.paused) setPaused(true);
    runOneStep();
  });
  resetBtn.addEventListener("click", () => resetWorld(state.seedIdx));

  shotBtn.addEventListener("click", () => {
    const link = document.createElement("a");
    const tag = state.useJepa ? "jepa-on" : "jepa-off";
    link.download = `split-jepa-minecraft-${tag}-f${String(state.frameIdx).padStart(4, "0")}.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
  });

  // Bootstrap status + seed 0
  async function init() {
    try {
      const resp = await fetch("/api/status");
      const info = await resp.json();
      state.seeds = info.seeds || [];
      seedSelect.innerHTML = "";
      state.seeds.forEach((s) => {
        const opt = document.createElement("option");
        opt.value = String(s.id);
        opt.textContent = `${s.id}: ${s.name}`;
        seedSelect.appendChild(opt);
      });

      const isMlx = info.mode === "mlx";
      modePill.className = `pill ${isMlx ? "mlx" : "demo"}`;
      modePill.innerHTML = `<span class="dot"></span>${isMlx ? "MLX APPLE SILICON" : "DEMO ENGINE"}`;
      decoderPill.textContent = `DECODER: ${String(info.decoder || "mock").toUpperCase()}`;
      statusFooter.textContent = info.note || info.architecture;

      await resetWorld(0);
      mainLoop();
    } catch (err) {
      statusFooter.textContent = `Failed to connect to local server: ${err.message}`;
    }
  }

  init();
})();
</script>
</body>
</html>
"""


def _make_handler(session: MinecraftSession):
    class SplitJepaHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep terminal clean; only log errors or non-step requests if desired
            pass

        def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                body = HTML_CLIENT.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/status":
                self._send_json(session.status())
            else:
                self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                data = self._read_json()
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                if path == "/api/step":
                    res = session.step(
                        action_raw=data.get("action", [0.0] * D_ACT),
                        use_jepa=bool(data.get("use_jepa", True)),
                        steps=int(data.get("steps", 4)),
                        cfg=float(data.get("cfg", 1.8)),
                    )
                    self._send_json(res)
                elif path == "/api/reset":
                    res = session.reset(seed_idx=int(data.get("seed_idx", 0)))
                    self._send_json(res)
                else:
                    self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    return SplitJepaHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local Interactive Web Client for 303.9M Split-JEPA Neural Minecraft (Apple Silicon MLX)."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run interactive procedural demo engine immediately without model checkpoints.",
    )
    parser.add_argument(
        "--mock-decoder",
        action="store_true",
        help="Use instant mock procedural DC-AE decoder instead of loading diffusers AutoencoderDC.",
    )
    parser.add_argument(
        "--decoder-device",
        default="auto",
        choices=["auto", "mps", "cuda", "cpu"],
        help="Device for DC-AE decoder (default: auto -> Apple Silicon mps fp16).",
    )
    parser.add_argument("--jpeg-quality", type=int, default=85, help="Canvas JPEG quality (default: 85).")
    default_mc_dir = REPO_ROOT / "artifacts" / "minecraft_v2"
    if not (default_mc_dir / "mlx" / "minecraft_50m_core_mlx.safetensors").exists() and not (default_mc_dir / "minecraft_v2_50m_core_fp16.pt").exists():
        default_mc_dir = REPO_ROOT / "artifacts" / "minecraft"
    default_core_pt = default_mc_dir / ("minecraft_v2_50m_core_fp16.pt" if default_mc_dir.name == "minecraft_v2" else "minecraft_50m_core_fp16.pt")
    default_shader_pt = default_mc_dir / ("minecraft_v2_250m_shader_fp16.pt" if default_mc_dir.name == "minecraft_v2" else "minecraft_250m_shader_fp16.pt")
    parser.add_argument(
        "--core-ckpt",
        type=pathlib.Path,
        default=default_core_pt,
        help="Path to 52.4M Split-JEPA Core FP16 checkpoint.",
    )
    parser.add_argument(
        "--shader-ckpt",
        type=pathlib.Path,
        default=default_shader_pt,
        help="Path to 251.5M Flow Shader DiT FP16 checkpoint.",
    )
    parser.add_argument(
        "--mlx-weights-dir",
        type=pathlib.Path,
        default=default_mc_dir / "mlx",
        help="Directory for auto-converted MLX `.safetensors` weights.",
    )
    parser.add_argument(
        "--seeds-path",
        type=pathlib.Path,
        default=None,
        help="Optional `.npz` / `.npy` / `.pt` file containing real Minecraft `[K, 32, 8, 8]` seed latents.",
    )
    parser.add_argument("--open", action="store_true", help="Automatically open the client in your default browser.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    session = MinecraftSession(
        core_ckpt=args.core_ckpt,
        shader_ckpt=args.shader_ckpt,
        mlx_weights_dir=args.mlx_weights_dir,
        seeds_path=args.seeds_path,
        force_demo=args.demo,
        mock_decoder=args.mock_decoder,
        decoder_device=args.decoder_device,
        jpeg_quality=args.jpeg_quality,
    )

    server = ThreadingHTTPServer((args.host, args.port), _make_handler(session))
    url = f"http://{args.host}:{args.port}"
    print("=" * 70)
    print("  Split-JEPA Neural Minecraft (303.9M) — Local Interactive Web Client")
    print("=" * 70)
    print(f"  URL      : {url}")
    print(f"  Engine   : {session.engine.mode.upper()} ({session.status_note})")
    print(f"  Decoder  : {session.decoder_backend}")
    print("  Controls : WASD move | Space jump | Shift sneak | Ctrl sprint | F use")
    print("             Drag/Arrows/IJKL look | Z toggle z_t memory | R reset | P pause")
    print("=" * 70)

    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Split-JEPA Neural Minecraft server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

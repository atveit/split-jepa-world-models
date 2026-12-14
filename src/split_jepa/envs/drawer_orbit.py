"""Self-contained PyBullet 360-degree Drawer-Orbit Permanence Environment (~200 LOC).

Designed specifically for Test B (60-step out-of-view 3D coordinate recovery) and
Test C (push colored block into drawer -> close -> spin camera 360 deg away for
15 s -> return -> reopen), randomizing block placement *after* `x_0` so static
`x_anchor` pixel-copy shortcuts cannot cheat.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


COLORS = {
    "red": (0.85, 0.15, 0.15, 1.0),
    "blue": (0.15, 0.35, 0.90, 1.0),
    "green": (0.15, 0.78, 0.25, 1.0),
    "empty": (0.0, 0.0, 0.0, 0.0),
}


@dataclass
class DrawerOrbitStep:
    rgb: np.ndarray           # [H, W, 3] uint8
    action: np.ndarray        # [4] float32: [d_drawer, d_push, d_yaw, d_pitch]
    state_gt: np.ndarray      # [8] float32: [drawer_pos, block_x, block_y, block_z, in_drawer, color_id, cam_yaw, cam_pitch]


class DrawerOrbitEnv:
    """Fast headless PyBullet environment with closable drawer, colored blocks, and 360-deg camera."""

    def __init__(self, image_size: int = 256, seed: int = 0) -> None:
        import pybullet as p

        self.p = p
        self.image_size = image_size
        self.rng = np.random.default_rng(seed)
        self.cid = p.connect(p.DIRECT)
        self.drawer_pos = 0.28  # 0.0 = closed, 0.28 = open
        self.cam_yaw = 180.0  # Face the open drawer (+y front) at t=0
        self.cam_pitch = -28.0
        self.cam_dist = 1.15
        self.block_id = None
        self.block_color_id = 0
        self.drawer_parts: List[int] = []
        self._build_scene()

    def _box(self, half_extents, pos, rgba, mass=0.0):
        p = self.p
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents, physicsClientId=self.cid)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=rgba, physicsClientId=self.cid)
        return p.createMultiBody(
            baseMass=mass,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=pos,
            physicsClientId=self.cid,
        )

    def _build_scene(self) -> None:
        p = self.p
        p.resetSimulation(physicsClientId=self.cid)
        p.setGravity(0, 0, -9.81, physicsClientId=self.cid)

        # Room floor + landmarked colored walls so 360-deg camera yaw is unambiguous
        self._box([3.0, 3.0, 0.05], [0, 0, -0.05], [0.78, 0.76, 0.72, 1.0])
        self._box([3.0, 0.05, 1.5], [0, 2.2, 0.75], [0.88, 0.82, 0.72, 1.0])   # North warm wall
        self._box([3.0, 0.05, 1.5], [0, -2.2, 0.75], [0.68, 0.78, 0.88, 1.0])  # South cool wall
        self._box([0.05, 3.0, 1.5], [2.2, 0, 0.75], [0.76, 0.85, 0.76, 1.0])   # East green wall
        self._box([0.05, 3.0, 1.5], [-2.2, 0, 0.75], [0.85, 0.75, 0.82, 1.0])  # West lilac wall

        # Cabinet housing (top, back, left, right) around y in [-0.25, 0.15]
        cab_rgba = [0.42, 0.28, 0.18, 1.0]
        self._box([0.28, 0.22, 0.02], [0, -0.05, 0.34], cab_rgba)  # top lid
        self._box([0.28, 0.02, 0.17], [0, -0.26, 0.17], cab_rgba)  # back wall
        self._box([0.02, 0.22, 0.17], [-0.26, -0.05, 0.17], cab_rgba)
        self._box([0.02, 0.22, 0.17], [0.26, -0.05, 0.17], cab_rgba)
        self._box([0.28, 0.22, 0.02], [0, -0.05, 0.02], cab_rgba)  # base

        # Sliding drawer box (kinematically updated along +y)
        drw_rgba = [0.65, 0.48, 0.30, 1.0]
        self.drawer_offsets = [
            ([0.22, 0.18, 0.015], [0.0, 0.0, 0.06], drw_rgba),       # bottom
            ([0.22, 0.015, 0.08], [0.0, 0.18, 0.13], [0.55, 0.38, 0.22, 1.0]),  # front face
            ([0.22, 0.015, 0.08], [0.0, -0.18, 0.13], drw_rgba),     # back face
            ([0.015, 0.18, 0.08], [-0.21, 0.0, 0.13], drw_rgba),     # left wall
            ([0.015, 0.18, 0.08], [0.21, 0.0, 0.13], drw_rgba),      # right wall
            ([0.06, 0.02, 0.015], [0.0, 0.21, 0.15], [0.90, 0.85, 0.20, 1.0]),  # yellow handle
        ]
        self.drawer_parts = [
            self._box(he, [pos[0], pos[1] + self.drawer_pos, pos[2]], col)
            for he, pos, col in self.drawer_offsets
        ]

    def _set_drawer(self, pos_y: float) -> None:
        self.drawer_pos = float(np.clip(pos_y, -0.02, 0.30))
        for body_id, (_, rel, _) in zip(self.drawer_parts, self.drawer_offsets):
            self.p.resetBasePositionAndOrientation(
                body_id,
                [rel[0], rel[1] + self.drawer_pos, rel[2]],
                [0, 0, 0, 1],
                physicsClientId=self.cid,
            )

    def reset(self, color_name: str | None = None) -> np.ndarray:
        if self.block_id is not None:
            self.p.removeBody(self.block_id, physicsClientId=self.cid)
            self.block_id = None

        self.cam_yaw = 180.0  # Face the open drawer (+y front) at t=0
        self.cam_pitch = -28.0
        self._set_drawer(0.28)

        if color_name is None:
            color_name = str(self.rng.choice(["red", "blue", "green", "empty"]))
        self.color_name = color_name
        self.block_color_id = ["empty", "red", "blue", "green"].index(color_name)

        # Spawn block initially OUTSIDE drawer on top of table in front (so x_0 doesn't leak final drawer content!)
        self.in_drawer = False
        if color_name != "empty":
            self.block_pos = np.array([float(self.rng.uniform(-0.10, 0.10)), 0.56, 0.055], dtype=np.float32)
            self.block_id = self._box([0.055, 0.055, 0.055], self.block_pos.tolist(), COLORS[color_name], mass=0.0)
        else:
            self.block_pos = np.array([0.0, 0.56, -1.0], dtype=np.float32)
        return self.render()

    def step(self, action: np.ndarray) -> DrawerOrbitStep:
        """Apply continuous action `[d_drawer, d_push, d_yaw_deg, d_pitch_deg]`."""
        d_drawer, d_push, d_yaw, d_pitch = [float(x) for x in action]
        prev_drawer = self.drawer_pos
        self._set_drawer(self.drawer_pos + d_drawer)
        self.cam_yaw = (self.cam_yaw + d_yaw) % 360.0
        self.cam_pitch = float(np.clip(self.cam_pitch + d_pitch, -55.0, -10.0))

        if self.block_id is not None:
            if self.in_drawer:
                # Block rides inside the drawer!
                self.block_pos[1] += self.drawer_pos - prev_drawer
            else:
                # Push block toward open drawer along -y
                self.block_pos[1] = float(np.clip(self.block_pos[1] - max(d_push, 0.0), 0.12, 0.65))
                if self.drawer_pos > 0.18 and self.block_pos[1] <= self.drawer_pos + 0.10:
                    self.in_drawer = True
                    self.block_pos[2] = 0.13
            self.p.resetBasePositionAndOrientation(
                self.block_id, self.block_pos.tolist(), [0, 0, 0, 1], physicsClientId=self.cid
            )

        rgb = self.render()
        state_gt = np.array(
            [
                self.drawer_pos,
                self.block_pos[0],
                self.block_pos[1],
                self.block_pos[2],
                float(self.in_drawer),
                float(self.block_color_id),
                self.cam_yaw / 360.0,
                self.cam_pitch / 90.0,
            ],
            dtype=np.float32,
        )
        return DrawerOrbitStep(rgb=rgb, action=np.asarray(action, dtype=np.float32), state_gt=state_gt)

    def render(self) -> np.ndarray:
        p = self.p
        view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[0.0, 0.12, 0.18],
            distance=self.cam_dist,
            yaw=self.cam_yaw,
            pitch=self.cam_pitch,
            roll=0.0,
            upAxisIndex=2,
            physicsClientId=self.cid,
        )
        proj = p.computeProjectionMatrixFOV(
            fov=55.0, aspect=1.0, nearVal=0.05, farVal=10.0, physicsClientId=self.cid
        )
        _, _, rgba, _, _ = p.getCameraImage(
            self.image_size,
            self.image_size,
            viewMatrix=view,
            projectionMatrix=proj,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.cid,
        )
        arr = np.asarray(rgba, dtype=np.uint8).reshape(self.image_size, self.image_size, 4)
        return arr[:, :, :3]

    def run_canonical_permanence_episode(
        self, color_name: str = "red", spin_steps: int = 36
    ) -> List[DrawerOrbitStep]:
        """Push block into drawer -> close -> spin 360 deg away -> return -> reopen."""
        self.reset(color_name=color_name)
        steps: List[DrawerOrbitStep] = []
        # 1. Push block into drawer (8 steps)
        for _ in range(8):
            steps.append(self.step(np.array([0.0, 0.05, 0.0, 0.0], dtype=np.float32)))
        # 2. Close drawer (10 steps)
        for _ in range(10):
            steps.append(self.step(np.array([-0.03, 0.0, 0.0, 0.0], dtype=np.float32)))
        # 3. Spin 360 degrees away and back (spin_steps)
        dyaw = 360.0 / float(spin_steps)
        for _ in range(spin_steps):
            steps.append(self.step(np.array([0.0, 0.0, dyaw, 0.0], dtype=np.float32)))
        # 4. Reopen drawer (10 steps)
        for _ in range(10):
            steps.append(self.step(np.array([0.03, 0.0, 0.0, 0.0], dtype=np.float32)))
        return steps

    def close(self) -> None:
        if self.p.isConnected(self.cid):
            self.p.disconnect(self.cid)

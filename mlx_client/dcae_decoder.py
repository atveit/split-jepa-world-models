#!/usr/bin/env python3
"""Fast DC-AE f32c32 Latent-to-RGB/JPEG Decoder for Apple Silicon (M2 Max).

Turns `[1, 32, 8, 8]` FP16 DC-AE latents into `256x256x3` uint8 RGB arrays
and browser-ready JPEG bytes.

Backends:
  - `mps`  : `diffusers.AutoencoderDC` (`mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers`)
             in FP16 on Apple Silicon Metal Performance Shaders (default when available).
  - `cpu`  : Automatic fallback to CPU FP32 if MPS is unavailable or fails.
  - `mock` : Instant zero-download procedural checkerboard/voxel preview mode
             for UI & latency testing before weights finish downloading.
"""

from __future__ import annotations

import argparse
import io
import time
from typing import Any, Optional, Tuple

import numpy as np
from PIL import Image


DEFAULT_DCAE_MODEL_ID = "mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers"


def _to_numpy_latent(latent: Any) -> np.ndarray:
    """Convert MLX array, PyTorch tensor, or NumPy array to `(1, 32, 8, 8)` float32."""
    if isinstance(latent, np.ndarray):
        arr = latent
    elif hasattr(latent, "detach") and hasattr(latent, "cpu"):
        arr = latent.detach().cpu().numpy()
    else:
        # Handles mlx.core.array and array-like objects cleanly
        arr = np.asarray(latent)

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.shape != (1, 32, 8, 8):
        raise ValueError(f"Expected latent shape (1, 32, 8, 8) or (32, 8, 8), got {arr.shape}")
    return arr


def rgb_to_jpeg(rgb: np.ndarray, quality: int = 85) -> bytes:
    """Encode `(H, W, 3)` uint8 RGB array to JPEG bytes."""
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=int(quality), optimize=False)
    return buf.getvalue()


class DCAEDecoder:
    """Decode `[1, 32, 8, 8]` DC-AE latents into `256x256x3` RGB / JPEG."""

    def __init__(
        self,
        model_id: str = DEFAULT_DCAE_MODEL_ID,
        device: str = "auto",
        mock: bool = False,
        jpeg_quality: int = 85,
        allow_mock_fallback: bool = True,
    ) -> None:
        self.model_id = model_id
        self.jpeg_quality = int(jpeg_quality)
        self.mock = bool(mock)
        self.backend_name = "mock"
        self.device_str = "mock"
        self._torch = None
        self._model = None
        self._dtype = None

        # Precompute normalized 256x256 coordinate grids for instant mock rendering
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
        self._xx = (xx / 255.0) * 2.0 - 1.0  # [-1, 1]
        self._yy = (yy / 255.0) * 2.0 - 1.0  # [-1, 1]

        if not self.mock:
            self._init_dcae(device=device, allow_mock_fallback=allow_mock_fallback)

    def _init_dcae(self, device: str, allow_mock_fallback: bool) -> None:
        try:
            import torch
            from diffusers import AutoencoderDC
        except Exception as exc:
            if allow_mock_fallback:
                print(
                    f"[DCAEDecoder] diffusers/torch unavailable ({exc}); "
                    "falling back to --mock procedural decoder."
                )
                self.mock = True
                self.backend_name = "mock-fallback"
                self.device_str = "cpu"
                return
            raise RuntimeError(
                "Real DC-AE decoding requires `torch` and `diffusers` "
                "(install via `pip install diffusers accelerate transformers`)."
            ) from exc

        self._torch = torch

        if device == "auto":
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                target_device = "mps"
            elif torch.cuda.is_available():
                target_device = "cuda"
            else:
                target_device = "cpu"
        else:
            target_device = device

        # Try target device (MPS FP16 on Apple Silicon), automatically falling back to CPU FP32
        try:
            dtype = torch.float16 if target_device in ("mps", "cuda") else torch.float32
            print(f"[DCAEDecoder] Loading {self.model_id} on {target_device} ({dtype})...")
            t0 = time.perf_counter()
            model = AutoencoderDC.from_pretrained(self.model_id, torch_dtype=dtype)
            model = model.to(target_device).eval()

            # Lightweight single-frame warmup on MPS to compile Metal kernels
            with torch.no_grad():
                dummy = torch.zeros((1, 32, 8, 8), device=target_device, dtype=dtype)
                _ = model.decode(dummy).sample
                if target_device == "mps":
                    torch.mps.synchronize()
                elif target_device == "cuda":
                    torch.cuda.synchronize()

            self._model = model
            self._dtype = dtype
            self.device_str = target_device
            self.backend_name = f"dcae-{target_device}-{'fp16' if dtype == torch.float16 else 'fp32'}"
            print(f"[DCAEDecoder] Ready ({self.backend_name}) in {time.perf_counter() - t0:.2f}s")
        except Exception as exc:
            if target_device != "cpu":
                print(f"[DCAEDecoder] {target_device} init failed ({exc}); falling back to CPU FP32...")
                try:
                    model = AutoencoderDC.from_pretrained(self.model_id, torch_dtype=torch.float32)
                    model = model.to("cpu").eval()
                    self._model = model
                    self._dtype = torch.float32
                    self.device_str = "cpu"
                    self.backend_name = "dcae-cpu-fp32"
                    print("[DCAEDecoder] Ready (dcae-cpu-fp32)")
                    return
                except Exception as cpu_exc:
                    exc = cpu_exc
            if allow_mock_fallback:
                print(f"[DCAEDecoder] AutoencoderDC load failed ({exc}); using --mock decoder.")
                self.mock = True
                self.backend_name = "mock-fallback"
                self.device_str = "cpu"
            else:
                raise

    def _decode_mock_rgb(self, lat: np.ndarray) -> np.ndarray:
        """Fast deterministic procedural checkerboard/voxel preview driven by `[1, 32, 8, 8]` latent."""
        # Extract low-dimensional camera/color signatures from the 32x8x8 latent
        l0 = lat[0]  # (32, 8, 8)
        yaw = float(np.mean(l0[0])) * 1.4
        pitch = float(np.clip(np.mean(l0[1]) * 0.45, -0.55, 0.55))
        fwd = float(np.mean(l0[2])) * 2.5
        lat_shift = float(np.mean(l0[3])) * 2.5
        jump = float(np.clip(np.mean(l0[4]) * 0.25, -0.25, 0.45))

        # Upsample 8x8 latent energy patch (channels 5..7) as subtle world tint
        patch_rgb = np.stack([l0[5], l0[6], l0[7]], axis=-1)  # (8, 8, 3)
        patch_rgb = 0.5 + 0.5 * np.tanh(patch_rgb * 0.6)
        patch_256 = np.repeat(np.repeat(patch_rgb, 32, axis=0), 32, axis=1)  # (256, 256, 3)

        horizon = pitch - 0.05 + jump * 0.15
        sky_mask = self._yy < horizon

        # Sky gradient
        sky_t = np.clip((horizon - self._yy) / 1.2, 0.0, 1.0)
        sky_r = (0.36 * (1.0 - sky_t) + 0.14 * sky_t) * 255.0
        sky_g = (0.66 * (1.0 - sky_t) + 0.42 * sky_t) * 255.0
        sky_b = (0.95 * (1.0 - sky_t) + 0.85 * sky_t) * 255.0

        # Ground perspective checkerboard (Minecraft-style 1m voxel grid)
        dy = np.maximum(self._yy - horizon, 0.025)
        depth = (0.55 + jump * 0.4) / dy
        wx = self._xx * depth * 1.15
        wz = depth

        cos_y, sin_y = np.cos(yaw), np.sin(yaw)
        rx = wx * cos_y - wz * sin_y + lat_shift
        rz = wx * sin_y + wz * cos_y + fwd

        checker = ((np.floor(rx).astype(np.int32) + np.floor(rz).astype(np.int32)) & 1).astype(np.float32)
        fog = np.clip(np.exp(-depth * 0.11), 0.12, 1.0)

        g_r = (58.0 + checker * 28.0) * fog + 92.0 * (1.0 - fog)
        g_g = (128.0 + checker * 44.0) * fog + 158.0 * (1.0 - fog)
        g_b = (52.0 + checker * 18.0) * fog + 205.0 * (1.0 - fog)

        rgb = np.empty((256, 256, 3), dtype=np.float32)
        rgb[:, :, 0] = np.where(sky_mask, sky_r, g_r)
        rgb[:, :, 1] = np.where(sky_mask, sky_g, g_g)
        rgb[:, :, 2] = np.where(sky_mask, sky_b, g_b)

        # Blend subtle latent feature modulation so latent changes are always visible
        rgb = 0.84 * rgb + 0.16 * (patch_256 * 255.0)
        return np.clip(rgb, 0, 255).astype(np.uint8)

    def decode_rgb(self, latent: Any) -> np.ndarray:
        """Decode `[1, 32, 8, 8]` latent -> `(256, 256, 3)` uint8 RGB image."""
        lat_np = _to_numpy_latent(latent)
        if self.mock or self._model is None:
            return self._decode_mock_rgb(lat_np)

        torch = self._torch
        with torch.no_grad():
            x = torch.from_numpy(lat_np).to(device=self.device_str, dtype=self._dtype)
            rec = self._model.decode(x).sample
            if self.device_str == "mps":
                torch.mps.synchronize()
            elif self.device_str == "cuda":
                torch.cuda.synchronize()
            rec_u8 = (
                ((rec.float().clamp(-1.0, 1.0) + 1.0) * 127.5)
                .squeeze(0)
                .permute(1, 2, 0)
                .cpu()
                .numpy()
                .astype(np.uint8)
            )
        return rec_u8

    def decode_jpeg(self, latent: Any, quality: Optional[int] = None) -> Tuple[bytes, float]:
        """Decode latent to JPEG bytes and return `(jpeg_bytes, decode_ms)`."""
        t0 = time.perf_counter()
        rgb = self.decode_rgb(latent)
        jpg = rgb_to_jpeg(rgb, quality=self.jpeg_quality if quality is None else quality)
        decode_ms = (time.perf_counter() - t0) * 1000.0
        return jpg, decode_ms

    def encode_rgb(self, rgb: np.ndarray) -> np.ndarray:
        """Encode `(256, 256, 3)` uint8 RGB image into `[1, 32, 8, 8]` float16 latent."""
        if rgb.shape[:2] != (256, 256):
            rgb = np.asarray(Image.fromarray(rgb).resize((256, 256), Image.BILINEAR), dtype=np.uint8)
        if self.mock or self._model is None:
            # Deterministic lightweight projection into [1, 32, 8, 8] FP16
            small = np.asarray(Image.fromarray(rgb).resize((8, 8), Image.BILINEAR), dtype=np.float32) / 127.5 - 1.0
            lat = np.zeros((1, 32, 8, 8), dtype=np.float16)
            lat[0, 5:8] = np.transpose(small, (2, 0, 1)).astype(np.float16)
            return lat

        torch = self._torch
        with torch.no_grad():
            x = torch.from_numpy(rgb).to(device=self.device_str, dtype=self._dtype)
            x = x.permute(2, 0, 1).unsqueeze(0) / 127.5 - 1.0
            lat = self._model.encode(x).latent.detach().cpu().numpy().astype(np.float16)
        return lat


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Test DC-AE f32c32 latent decoder.")
    parser.add_argument("--mock", action="store_true", help="Use instant procedural mock decoder.")
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--quality", type=int, default=85, help="JPEG quality (1-95).")
    parser.add_argument("--save", type=str, default="", help="Optional path to save decoded JPEG.")
    args = parser.parse_args()

    dec = DCAEDecoder(device=args.device, mock=args.mock, jpeg_quality=args.quality)
    rng = np.random.default_rng(0)
    dummy_lat = rng.standard_normal((1, 32, 8, 8)).astype(np.float16) * 0.5
    jpg, ms = dec.decode_jpeg(dummy_lat)
    print(f"Backend: {dec.backend_name} | Decode+JPEG: {ms:.2f} ms | Size: {len(jpg) / 1024:.1f} KiB")
    if args.save:
        with open(args.save, "wb") as f:
            f.write(jpg)
        print(f"Saved preview JPEG to {args.save}")


if __name__ == "__main__":
    _cli()

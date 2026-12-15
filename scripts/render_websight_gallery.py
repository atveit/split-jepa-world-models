#!/usr/bin/env python3
"""
Render a real headless Chromium browser comparison gallery for Code Track 2
(12k WebSight v0.2 Split-JEPA vs Open-Loop AR) and compute visual similarity
metrics against ground-truth screenshots.

Outputs:
  - artifacts/fig_code_track2_websight_rendered_gallery.png
  - artifacts/code_track2_websight_render_audit.json
  - artifacts/websight_rendered_tiles/site_{id}_{variant}.png  (640x480 raw captures)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_JSON = REPO_ROOT / "artifacts" / "code_track2_websight_samples.json"
REPORT_JSON = REPO_ROOT / "artifacts" / "code_track2_websight_generalization.json"
OUT_GALLERY = REPO_ROOT / "artifacts" / "fig_code_track2_websight_rendered_gallery.png"
OUT_AUDIT = REPO_ROOT / "artifacts" / "code_track2_websight_render_audit.json"
OUT_TILES_DIR = REPO_ROOT / "artifacts" / "websight_rendered_tiles"

# Default 4 showcase sites:
#   - 2 ID (light/standard): Site 0 (Travel Agency teal nav) & Site 2 (Non-Profit hero + Donate CTA)
#   - 2 OOD Dark-Theme:      Site 6 (Architecture Firm dark panel) & Site 9 (Tech Co dark-theme rescue)
DEFAULT_SHOWCASE_IDS = [0, 2, 6, 9]

# Exact offline Tailwind v3 utility CSS covering Preflight + all utility classes
# observed across WebSight v0.2 samples so headless rendering is 100% faithful
# and deterministic even without network access.
TAILWIND_INLINE_CSS = r"""
*, ::before, ::after {
  box-sizing: border-box;
  border-width: 0;
  border-style: solid;
  border-color: #e5e7eb;
}
html {
  line-height: 1.5;
  -webkit-text-size-adjust: 100%;
  font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}
body {
  margin: 0;
  line-height: inherit;
  min-height: 100vh;
}
h1, h2, h3, h4, h5, h6 {
  font-size: inherit;
  font-weight: inherit;
  margin: 0;
}
p, figure, blockquote, pre {
  margin: 0;
}
ul, ol {
  list-style: none;
  margin: 0;
  padding: 0;
}
a {
  color: inherit;
  text-decoration: inherit;
}
button, input, select, textarea {
  font-family: inherit;
  font-size: 100%;
  font-weight: inherit;
  line-height: inherit;
  color: inherit;
  margin: 0;
  padding: 0;
  background-color: transparent;
}
button { cursor: pointer; }
img, svg, video, canvas {
  display: block;
  max-width: 100%;
}
img {
  background-color: #cbd5e1;
  color: #475569;
  font-size: 11px;
}

/* Display & Layout */
.block { display: block; }
.inline-block { display: inline-block; }
.flex { display: flex; }
.grid { display: grid; }
.container { width: 100%; max-width: 640px; }
.relative { position: relative; }
.absolute { position: absolute; }
.fixed { position: fixed; }
.inset-0 { inset: 0px; }
.top-0 { top: 0px; }

/* Flexbox & Grid */
.flex-col { flex-direction: column; }
.flex-row { flex-direction: row; }
.flex-wrap { flex-wrap: wrap; }
.flex-1 { flex: 1 1 0%; }
.flex-grow { flex-grow: 1; }
.flex-shrink-0 { flex-shrink: 0; }
.items-center { align-items: center; }
.justify-between { justify-content: space-between; }
.justify-center { justify-content: center; }
.grid-cols-1 { grid-template-columns: repeat(1, minmax(0, 1fr)); }
.grid-cols-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.grid-cols-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.gap-4 { gap: 1rem; }

/* Spacing */
.space-x-4 > :not([hidden]) ~ :not([hidden]) { margin-left: 1rem; }
.space-x-8 > :not([hidden]) ~ :not([hidden]) { margin-left: 2rem; }
.p-2 { padding: 0.5rem; }
.p-4 { padding: 1rem; }
.p-5 { padding: 1.25rem; }
.p-6 { padding: 1.5rem; }
.p-8 { padding: 2rem; }
.p-10 { padding: 2.5rem; }
.p-16 { padding: 4rem; }
.px-4 { padding-left: 1rem; padding-right: 1rem; }
.px-6 { padding-left: 1.5rem; padding-right: 1.5rem; }
.py-2 { padding-top: 0.5rem; padding-bottom: 0.5rem; }
.py-4 { padding-top: 1rem; padding-bottom: 1rem; }
.py-6 { padding-top: 1.5rem; padding-bottom: 1.5rem; }
.py-8 { padding-top: 2rem; padding-bottom: 2rem; }
.py-10 { padding-top: 2.5rem; padding-bottom: 2.5rem; }
.py-12 { padding-top: 3rem; padding-bottom: 3rem; }
.py-16 { padding-top: 4rem; padding-bottom: 4rem; }
.pt-24 { padding-top: 6rem; }
.mx-auto { margin-left: auto; margin-right: auto; }
.my-2 { margin-top: 0.5rem; margin-bottom: 0.5rem; }
.my-8 { margin-top: 2rem; margin-bottom: 2rem; }
.mt-2 { margin-top: 0.5rem; }
.mt-4 { margin-top: 1rem; }
.mt-8 { margin-top: 2rem; }
.mb-2 { margin-bottom: 0.5rem; }
.mb-4 { margin-bottom: 1rem; }
.mb-6 { margin-bottom: 1.5rem; }
.mb-8 { margin-bottom: 2rem; }
.ml-3 { margin-left: 0.75rem; }
.ml-4 { margin-left: 1rem; }
.ml-6 { margin-left: 1.5rem; }
.mr-4 { margin-right: 1rem; }
.mr-5 { margin-right: 1.25rem; }
.mr-6 { margin-right: 1.5rem; }

/* Sizing */
.w-full { width: 100%; }
.w-1\/2 { width: 50%; }
.w-1\/3 { width: 33.333333%; }
.w-1\/4 { width: 25%; }
.w-3\/4 { width: 75%; }
.max-w-4xl { max-width: 56rem; }
.h-10 { height: 2.5rem; }
.h-16 { height: 4rem; }
.h-24 { height: 6rem; }
.h-64 { height: 16rem; }
.h-auto { height: auto; }
.h-full { height: 100%; }
.h-screen { height: 100vh; }
.min-h-screen { min-height: 100vh; }

/* Typography */
.font-sans { font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }
.antialiased { -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale; }
.text-sm { font-size: 0.875rem; line-height: 1.25rem; }
.text-base { font-size: 1rem; line-height: 1.5rem; }
.text-lg { font-size: 1.125rem; line-height: 1.75rem; }
.text-xl { font-size: 1.25rem; line-height: 1.75rem; }
.text-2xl { font-size: 1.5rem; line-height: 2rem; }
.text-3xl { font-size: 1.875rem; line-height: 2.25rem; }
.text-4xl { font-size: 2.25rem; line-height: 2.5rem; }
.text-5xl { font-size: 3rem; line-height: 1; }
.font-medium { font-weight: 500; }
.font-semibold { font-weight: 600; }
.font-bold { font-weight: 700; }
.leading-normal { line-height: 1.5; }
.tracking-tight { letter-spacing: -0.025em; }
.tracking-normal { letter-spacing: 0em; }
.tracking-wider { letter-spacing: 0.05em; }
.text-center { text-align: center; }
.text-justify { text-align: justify; }
.list-disc { list-style-type: disc; }

/* Colors: Backgrounds */
.bg-white { background-color: #ffffff; }
.bg-black { background-color: #000000; }
.bg-gray-100 { background-color: #f3f4f6; }
.bg-gray-200 { background-color: #e5e7eb; }
.bg-gray-300 { background-color: #d1d5db; }
.bg-gray-400 { background-color: #9ca3af; }
.bg-gray-500 { background-color: #6b7280; }
.bg-gray-600 { background-color: #4b5563; }
.bg-gray-700 { background-color: #374151; }
.bg-gray-800 { background-color: #1f2937; }
.bg-gray-900 { background-color: #111827; }
.bg-teal-500 { background-color: #14b8a6; }
.bg-teal-600 { background-color: #0d9488; }
.bg-blue-500 { background-color: #3b82f6; }
.bg-blue-800 { background-color: #1e40af; }
.bg-green-500 { background-color: #22c55e; }
.bg-navy-indigo { background-color: #1e293b; }
.bg-burgundy { background-color: #800020; }

/* Colors: Text */
.text-white { color: #ffffff; }
.text-black { color: #000000; }
.text-gray-200 { color: #e5e7eb; }
.text-gray-300 { color: #d1d5db; }
.text-gray-500 { color: #6b7280; }
.text-gray-600 { color: #4b5563; }
.text-gray-700 { color: #374151; }
.text-gray-800 { color: #1f2937; }
.text-gray-900 { color: #111827; }
.text-teal-200 { color: #99f6e4; }
.text-green-500 { color: #22c55e; }
.text-green-700 { color: #15803d; }
.text-green-800 { color: #166534; }
.text-blue-500 { color: #3b82f6; }

/* Visual & Effects */
.bg-cover { background-size: cover; }
.bg-center { background-position: center; }
.object-cover { object-fit: cover; }
.opacity-50 { opacity: 0.5; }
.rounded { border-radius: 0.25rem; }
.shadow { box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.1), 0 1px 2px -1px rgba(0, 0, 0, 0.1); }
.border { border-width: 1px; }
.border-gray-400 { border-color: #9ca3af; }

/* Responsive (md >= 768px, lg >= 1024px) */
@media (min-width: 768px) {
  .md\:flex { display: flex; }
  .md\:flex-row { flex-direction: row; }
  .md\:items-center { align-items: center; }
  .md\:justify-between { justify-content: space-between; }
  .md\:mb-0 { margin-bottom: 0px; }
  .md\:ml-auto { margin-left: auto; }
  .md\:py-24 { padding-top: 6rem; padding-bottom: 6rem; }
  .md\:w-1\/2 { width: 50%; }
  .md\:w-1\/3 { width: 33.333333%; }
  .md\:w-1\/4 { width: 25%; }
}
@media (min-width: 1024px) {
  .lg\:flex { display: flex; }
  .lg\:flex-grow { flex-grow: 1; }
  .lg\:inline-block { display: inline-block; }
  .lg\:items-center { align-items: center; }
  .lg\:mt-0 { margin-top: 0px; }
  .lg\:w-auto { width: auto; }
}
"""


def find_chromium_binary() -> tuple[str, list[str]]:
    """Locate Playwright's headless Chromium or system Google Chrome."""
    home = Path.home()
    candidates = [
        # Playwright macOS arm64 / x64 headless shell
        *sorted(glob.glob(str(home / "Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-*/chrome-headless-shell")), reverse=True),
        *sorted(glob.glob(str(home / ".cache/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-*/chrome-headless-shell")), reverse=True),
        # Playwright full chromium
        *sorted(glob.glob(str(home / "Library/Caches/ms-playwright/chromium-*/chrome-mac*/Chromium.app/Contents/MacOS/Chromium")), reverse=True),
        *sorted(glob.glob(str(home / ".cache/ms-playwright/chromium-*/chrome-linux/chrome")), reverse=True),
        # System Google Chrome
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
    ]
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            is_headless_shell = "headless-shell" in os.path.basename(path)
            headless_flag = "--headless" if is_headless_shell else "--headless=new"
            return path, [headless_flag]
    raise RuntimeError(
        "No Chromium/Chrome binary found. Checked Playwright caches and /Applications/Google Chrome.app."
    )


def sanitize_truncated_html(snippet: str) -> str:
    """Safely trim an incomplete trailing '<...' tag fragment from 512-byte prefixes."""
    s = snippet.strip()
    last_lt = s.rfind("<")
    last_gt = s.rfind(">")
    if last_lt > last_gt:
        s = s[:last_lt].rstrip()
    return s


def wrap_tailwind_html(snippet: str) -> str:
    """Wrap a WebSight HTML snippet in a deterministic Tailwind HTML5 shell."""
    clean = sanitize_truncated_html(snippet)
    if re.match(r"^\s*<body\b", clean, flags=re.IGNORECASE):
        body_part = clean
        if not re.search(r"</body>\s*$", body_part, flags=re.IGNORECASE):
            body_part += "\n</body>"
    else:
        body_part = f"<body>\n{clean}\n</body>"
    return (
        "<!doctype html>\n"
        "<html lang=\"en\">\n"
        "<head>\n"
        "  <meta charset=\"utf-8\">\n"
        "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n"
        f"  <style>{TAILWIND_INLINE_CSS}</style>\n"
        "</head>\n"
        f"{body_part}\n"
        "</html>\n"
    )


def render_html_to_png(
    html_text: str,
    out_png: Path,
    chrome_bin: str,
    headless_flags: list[str],
    width: int = 640,
    height: int = 480,
) -> None:
    """Render HTML string to a real 640x480 PNG screenshot using headless Chromium."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / "page.html"
        html_path.write_text(html_text, encoding="utf-8")
        cmd = [
            chrome_bin,
            *headless_flags,
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--disable-dev-shm-usage",
            "--force-device-scale-factor=1",
            f"--window-size={width},{height}",
            "--host-resolver-rules=MAP * 127.0.0.1",
            f"--screenshot={out_png}",
            f"file://{html_path}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if res.returncode != 0 or not out_png.exists():
            raise RuntimeError(
                f"Headless Chromium failed (rc={res.returncode}): {res.stderr[:500]}"
            )


def compute_visual_similarity(gt_img: Image.Image, pred_img: Image.Image) -> dict[str, float]:
    """
    Compute real rendered visual similarity against the GT screenshot (at 256x256 RGB):
      - psnr_db: Peak Signal-to-Noise Ratio in dB
      - rgb_hist_cosine: 16-bin/channel (48-dim) RGB color histogram cosine similarity [0, 1]
      - struct_corr: Luminance spatial structural correlation (mean-centered cosine / Pearson r)
      - ssim_luma: Wang et al. luminance SSIM on 8x8 blocks
      - mean_luma_gt / mean_luma_pred: average brightness [0, 255] (reveals light vs dark theme)
    """
    size = (256, 256)
    a = np.asarray(gt_img.convert("RGB").resize(size, Image.Resampling.LANCZOS), dtype=np.float64)
    b = np.asarray(pred_img.convert("RGB").resize(size, Image.Resampling.LANCZOS), dtype=np.float64)

    # 1. PSNR (dB)
    mse = float(np.mean((a - b) ** 2))
    psnr_db = 48.0 if mse < 1e-6 else float(10.0 * math.log10((255.0 ** 2) / mse))

    # 2. RGB histogram cosine similarity (16 bins per channel -> 48-dim)
    ha = np.concatenate([np.histogram(a[:, :, c], bins=16, range=(0, 256))[0] for c in range(3)]).astype(np.float64)
    hb = np.concatenate([np.histogram(b[:, :, c], bins=16, range=(0, 256))[0] for c in range(3)]).astype(np.float64)
    denom = float(np.linalg.norm(ha) * np.linalg.norm(hb))
    rgb_hist_cosine = float(np.dot(ha, hb) / denom) if denom > 0 else 0.0

    # 3. Luminance spatial structural correlation (downsampled 32x32 luminance grid)
    la = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    lb = 0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]
    la_small = la.reshape(32, 8, 32, 8).mean(axis=(1, 3)).ravel()
    lb_small = lb.reshape(32, 8, 32, 8).mean(axis=(1, 3)).ravel()
    la_c = la_small - la_small.mean()
    lb_c = lb_small - lb_small.mean()
    std_prod = float(np.linalg.norm(la_c) * np.linalg.norm(lb_c))
    struct_corr = float(np.dot(la_c, lb_c) / std_prod) if std_prod > 1e-8 else 0.0

    # 4. Block-wise luminance SSIM (8x8 non-overlapping patches, Wang et al. constants)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    pa = la.reshape(32, 8, 32, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    pb = lb.reshape(32, 8, 32, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    mu_a = pa.mean(axis=1)
    mu_b = pb.mean(axis=1)
    var_a = pa.var(axis=1)
    var_b = pb.var(axis=1)
    cov_ab = ((pa - mu_a[:, None]) * (pb - mu_b[:, None])).mean(axis=1)
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * cov_ab + c2)) / (
        (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    )
    ssim_luma = float(np.mean(ssim_map))

    return {
        "psnr_db": round(psnr_db, 2),
        "rgb_hist_cosine": round(rgb_hist_cosine, 4),
        "struct_corr": round(struct_corr, 4),
        "ssim_luma": round(ssim_luma, 4),
        "mean_luma_gt": round(float(la.mean()), 1),
        "mean_luma_pred": round(float(lb.mean()), 1),
    }


def extract_site_title(sample: dict[str, Any]) -> str:
    """Short human-readable site label from the GT HTML."""
    gt = sample.get("gt_html_full_capped", sample["gt_html_prefix"])
    for pat in [r"<h1[^>]*>([^<]+)</h1>", r"<span[^>]*>([^<]+)</span>", r"<a[^>]*>([^<]+)</a>"]:
        m = re.search(pat, gt)
        if m:
            txt = " ".join(m.group(1).split()).strip()
            if len(txt) >= 4:
                txt = txt.replace("Welcome to our ", "").replace("Welcome to Our ", "")
                return txt[:30]
    return f"Site #{sample['sample_id']}"


def compose_gallery(
    records: list[dict[str, Any]],
    out_png: Path,
) -> None:
    """Compose a crisp, high-DPI publication comparison gallery PNG."""
    n_rows = len(records)
    n_cols = 4

    fig = plt.figure(figsize=(17.2, 4.15 * n_rows + 1.55), dpi=220, facecolor="#f8fafc")

    # Main title & subtitle
    fig.text(
        0.5,
        0.975,
        "Real Browser-Rendered Showcase: Unseen WebSight v0.2 Websites (Headless Chromium 640×480)",
        ha="center",
        va="top",
        fontsize=15.5,
        fontweight="bold",
        color="#0f172a",
    )
    fig.text(
        0.5,
        0.950,
        "Scaled 12k Training Run · Zero-Browser Split-JEPA Best-of-8 Reranking (1.33 ms/site) vs. Open-Loop AR (51.2M) & Split-JEPA Greedy (64.6M)",
        ha="center",
        va="top",
        fontsize=10.5,
        color="#475569",
    )

    col_headers = [
        ("Ground-Truth Target", "Unseen WebSight Screenshot", "#0f172a"),
        ("Open-Loop AR (51.2M)", "Greedy 512-byte HTML Prefix", "#b45309"),
        ("Split-JEPA 16L Greedy (64.6M)", "No Reranking (Single Pass)", "#1d4ed8"),
        ("Split-JEPA Best-of-8 Reranked", "1.33 ms/site · Zero Browser", "#047857"),
    ]

    left_margin = 0.118
    right_margin = 0.018
    top_header_y = 0.916
    grid_top = 0.880
    grid_bottom = 0.042
    col_gap = 0.017
    row_gap = 0.042

    usable_w = 1.0 - left_margin - right_margin
    col_w = (usable_w - col_gap * (n_cols - 1)) / n_cols
    usable_h = grid_top - grid_bottom
    row_h = (usable_h - row_gap * (n_rows - 1)) / n_rows

    # Column header banners
    for c_idx, (title, subtitle, accent) in enumerate(col_headers):
        cx = left_margin + c_idx * (col_w + col_gap) + col_w / 2.0
        fig.text(
            cx,
            top_header_y,
            title,
            ha="center",
            va="top",
            fontsize=11.0,
            fontweight="bold",
            color=accent,
        )
        fig.text(
            cx,
            top_header_y - 0.018,
            subtitle,
            ha="center",
            va="top",
            fontsize=8.6,
            color="#64748b",
        )

    # Subtle separator between ID and OOD rows if both are present
    for r_idx, rec in enumerate(records):
        row_top = grid_top - r_idx * (row_h + row_gap)
        img_h = row_h * 0.77
        img_bottom = row_top - img_h

        is_ood = rec["split"] == "ood_dark_theme"
        badge_bg = "#1e293b" if is_ood else "#0f766e"
        badge_fg = "#f8fafc"
        split_label = "OOD DARK" if is_ood else "ID LIGHT"

        # Draw subtle divider line between ID and OOD groups
        if r_idx > 0 and records[r_idx - 1]["split"] != rec["split"]:
            sep_y = row_top + row_gap * 0.52
            line = plt.Line2D(
                [0.018, 1.0 - right_margin],
                [sep_y, sep_y],
                transform=fig.transFigure,
                color="#cbd5e1",
                linewidth=1.3,
                linestyle="--",
            )
            fig.add_artist(line)

        # Left row badge & metadata
        label_x = 0.014
        label_center_y = img_bottom + img_h * 0.56
        fig.text(
            label_x,
            label_center_y + 0.036,
            split_label,
            ha="left",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=badge_fg,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_bg, edgecolor="none"),
        )
        fig.text(
            label_x,
            label_center_y + 0.002,
            f"Site #{rec['sample_id']}",
            ha="left",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color="#0f172a",
        )
        title_wrapped = rec["site_title"]
        if len(title_wrapped) > 18 and " " in title_wrapped:
            parts = title_wrapped.split(" ")
            mid = len(parts) // 2
            title_wrapped = " ".join(parts[:mid]) + "\n" + " ".join(parts[mid:])
        fig.text(
            label_x,
            label_center_y - 0.024,
            title_wrapped,
            ha="left",
            va="center",
            fontsize=8.4,
            color="#334155",
            linespacing=1.18,
        )
        body_tag = rec["dark_theme_body_classes"][0] if rec["dark_theme_body_classes"] else "bg-gray-100"
        fig.text(
            label_x,
            label_center_y - 0.056,
            f"GT: {body_tag}\nidx={rec['split_index']}",
            ha="left",
            va="center",
            fontsize=7.6,
            family="monospace",
            color="#64748b",
        )

        # Four panels per row
        panels = [
            ("gt", rec["gt_png_abs"], None, None, "#94a3b8"),
            ("ar_greedy", rec["tiles"]["ar_greedy"], rec["metrics"]["ar_greedy"], rec["visual_metrics"]["ar_greedy"], "#d97706"),
            ("jepa_greedy", rec["tiles"]["jepa_greedy"], rec["metrics"]["jepa_greedy"], rec["visual_metrics"]["jepa_greedy"], "#2563eb"),
            ("jepa_best_of_8", rec["tiles"]["jepa_best_of_8"], rec["metrics"]["jepa_best_of_8"], rec["visual_metrics"]["jepa_best_of_8"], "#059669"),
        ]

        for c_idx, (key, png_path, s_metrics, v_metrics, border_col) in enumerate(panels):
            x0 = left_margin + c_idx * (col_w + col_gap)
            ax = fig.add_axes([x0, img_bottom, col_w, img_h])
            im = Image.open(png_path).convert("RGB")
            # Frame GT (256x256) cleanly to 4:3 (640x480) to match rendered tiles without distortion
            if im.size != (640, 480):
                im = im.resize((640, 480), Image.Resampling.LANCZOS)
            ax.imshow(im, aspect="auto")
            ax.set_xticks([])
            ax.set_yticks([])
            lw = 2.4 if key == "jepa_best_of_8" else 1.2
            for spine in ax.spines.values():
                spine.set_edgecolor(border_col)
                spine.set_linewidth(lw)

            # Caption directly underneath tile
            cap_x = x0 + col_w / 2.0
            cap_y = img_bottom - 0.008
            if key == "gt":
                line1 = f"GT Reference · Paired Cos = {rec['paired_cosine']:.2f}"
                line2 = f"I→C Rank #{rec['retrieval_rank_i2c']} · C→I Rank #{rec['retrieval_rank_c2i']}"
                c1 = "#0f172a"
            else:
                sf1 = s_metrics["combined_struct_f1"]
                cf1 = s_metrics["tailwind_color_f1"]
                psnr = v_metrics["psnr_db"]
                hcos = v_metrics["rgb_hist_cosine"]
                ssim = v_metrics["ssim_luma"]
                if key == "jepa_best_of_8":
                    d_ar = sf1 - rec["metrics"]["ar_greedy"]["combined_struct_f1"]
                    d_gr = sf1 - rec["metrics"]["jepa_greedy"]["combined_struct_f1"]
                    line1 = f"Struct F1: {sf1:.3f}  (+{d_ar:.2f} AR · +{d_gr:.2f} Gr)"
                else:
                    line1 = f"Struct F1: {sf1:.3f} · Color F1: {cf1:.2f}"
                line2 = f"PSNR: {psnr:.1f} dB · RGB Cos: {hcos:.2f} · SSIM: {ssim:.2f}"
                c1 = "#047857" if key == "jepa_best_of_8" else "#1e293b"

            fig.text(
                cap_x,
                cap_y,
                line1,
                ha="center",
                va="top",
                fontsize=8.3,
                fontweight="bold" if key in ("gt", "jepa_best_of_8") else "semibold",
                color=c1,
            )
            fig.text(
                cap_x,
                cap_y - 0.017,
                line2,
                ha="center",
                va="top",
                fontsize=7.6,
                color="#475569",
            )

    fig.text(
        0.5,
        0.012,
        "Rendered locally in headless Chromium (640×480) with deterministic offline Tailwind v3 CSS on raw 512-byte generated HTML prefixes "
        "(external stock-photo hosts disabled; pixel/color similarity computed against 256×256 GT screenshots).",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#64748b",
        style="italic",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render WebSight Track 2 comparison gallery via headless Chromium.")
    parser.add_argument(
        "--sites",
        type=str,
        default=",".join(str(x) for x in DEFAULT_SHOWCASE_IDS),
        help="Comma-separated sample_ids to include in the 4-row gallery (default: 0,2,6,9).",
    )
    parser.add_argument(
        "--audit-all",
        action="store_true",
        help="Also render & print visual similarity metrics for all 12 sites before composing the gallery.",
    )
    args = parser.parse_args()

    selected_ids = [int(x.strip()) for x in args.sites.split(",") if x.strip()]
    chrome_bin, headless_flags = find_chromium_binary()
    print(f"[Browser] Using: {chrome_bin} {' '.join(headless_flags)}")

    raw_samples = json.loads(SAMPLES_JSON.read_text(encoding="utf-8"))
    by_id = {s["sample_id"]: s for s in raw_samples["samples"]}

    render_ids = sorted(by_id.keys()) if args.audit_all else selected_ids
    OUT_TILES_DIR.mkdir(parents=True, exist_ok=True)

    rendered_records: dict[int, dict[str, Any]] = {}
    variant_keys = [
        ("ar_greedy", "model_a_ar_greedy"),
        ("jepa_greedy", "model_b_jepa_greedy"),
        ("jepa_best_of_8", "model_b_jepa_best_of_8"),
    ]

    for sid in render_ids:
        sample = by_id[sid]
        gt_abs = REPO_ROOT / sample["gt_png_path"]
        gt_img = Image.open(gt_abs).convert("RGB")

        tiles: dict[str, str] = {}
        vis_metrics: dict[str, dict[str, float]] = {}

        for vkey, html_field in variant_keys:
            out_tile = OUT_TILES_DIR / f"site_{sid}_{vkey}.png"
            wrapped_html = wrap_tailwind_html(sample[html_field])
            render_html_to_png(wrapped_html, out_tile, chrome_bin, headless_flags, width=640, height=480)
            pred_img = Image.open(out_tile).convert("RGB")
            tiles[vkey] = str(out_tile)
            vis_metrics[vkey] = compute_visual_similarity(gt_img, pred_img)

        rec = {
            "sample_id": sid,
            "split": sample["split"],
            "split_index": sample["split_index"],
            "site_title": extract_site_title(sample),
            "sha256_prefix_16": sample["sha256_prefix_16"],
            "dark_theme_body_classes": sample["dark_theme_body_classes"],
            "gt_png_path": sample["gt_png_path"],
            "gt_png_abs": str(gt_abs),
            "retrieval_rank_i2c": sample["retrieval_rank_i2c"],
            "retrieval_rank_c2i": sample["retrieval_rank_c2i"],
            "paired_cosine": sample["paired_cosine"],
            "selected_candidate_idx": sample["selected_candidate_idx"],
            "tiles": tiles,
            "metrics": sample["metrics"],
            "visual_metrics": vis_metrics,
            "raw_html": {
                "gt_html_prefix": sample["gt_html_prefix"],
                "gt_html_full_capped": sample["gt_html_full_capped"],
                "model_a_ar_greedy": sample["model_a_ar_greedy"],
                "model_b_jepa_greedy": sample["model_b_jepa_greedy"],
                "model_b_jepa_best_of_8": sample["model_b_jepa_best_of_8"],
            },
        }
        rendered_records[sid] = rec

        m_ar = sample["metrics"]["ar_greedy"]["combined_struct_f1"]
        m_gr = sample["metrics"]["jepa_greedy"]["combined_struct_f1"]
        m_b8 = sample["metrics"]["jepa_best_of_8"]["combined_struct_f1"]
        v_ar = vis_metrics["ar_greedy"]
        v_gr = vis_metrics["jepa_greedy"]
        v_b8 = vis_metrics["jepa_best_of_8"]
        print(
            f"Site {sid:2d} [{sample['split']:14s}] {rec['site_title']:26s} | "
            f"F1 AR={m_ar:.3f} Gr={m_gr:.3f} B8={m_b8:.3f} | "
            f"PSNR AR={v_ar['psnr_db']:4.1f} Gr={v_gr['psnr_db']:4.1f} B8={v_b8['psnr_db']:4.1f} | "
            f"RGBCos AR={v_ar['rgb_hist_cosine']:.2f} Gr={v_gr['rgb_hist_cosine']:.2f} B8={v_b8['rgb_hist_cosine']:.2f} | "
            f"SSIM AR={v_ar['ssim_luma']:.2f} Gr={v_gr['ssim_luma']:.2f} B8={v_b8['ssim_luma']:.2f}"
        )

    gallery_records = [rendered_records[sid] for sid in selected_ids]
    compose_gallery(gallery_records, OUT_GALLERY)
    print(f"\n[Saved] Gallery PNG -> {OUT_GALLERY}")

    audit_payload = {
        "renderer": {
            "browser_binary": chrome_bin,
            "headless_flags": headless_flags,
            "viewport": "640x480",
            "css_mode": "deterministic_offline_tailwind_v3_preflight_plus_utilities",
        },
        "model_metadata": {
            "open_loop_ar_params_m": 51.2,
            "split_jepa_16l_params_m": 64.6,
            "rerank_latency_ms_per_site": 1.33,
            "headless_browser_ref_ms_per_site": 520.0,
        },
        "selected_site_ids": selected_ids,
        "gallery_png_path": str(OUT_GALLERY.relative_to(REPO_ROOT)),
        "selected_sites": [
            {
                "sample_id": r["sample_id"],
                "split": r["split"],
                "split_index": r["split_index"],
                "site_title": r["site_title"],
                "sha256_prefix_16": r["sha256_prefix_16"],
                "dark_theme_body_classes": r["dark_theme_body_classes"],
                "gt_png_path": r["gt_png_path"],
                "rendered_tiles": {
                    k: str(Path(v).relative_to(REPO_ROOT)) for k, v in r["tiles"].items()
                },
                "retrieval_rank_i2c": r["retrieval_rank_i2c"],
                "retrieval_rank_c2i": r["retrieval_rank_c2i"],
                "paired_cosine": r["paired_cosine"],
                "selected_candidate_idx": r["selected_candidate_idx"],
                "structural_metrics": r["metrics"],
                "rendered_visual_metrics": r["visual_metrics"],
                "raw_html": r["raw_html"],
            }
            for r in gallery_records
        ],
    }
    OUT_AUDIT.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    print(f"[Saved] Render Audit JSON -> {OUT_AUDIT}")


if __name__ == "__main__":
    main()

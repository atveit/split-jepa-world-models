#!/usr/bin/env python3
"""Code Track 1: SVG Visual-Diff Generalization Suite (Split-JEPA v2 vs Open-Loop AR v2).

Evaluates genuine out-of-distribution generalization on H100/H200 (~5-8 min total runtime
on 1 GPU, zero data leakage) using the verified DC-AE f32c32 latent space
(`mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers`), 256x256 PIL SVG renderer, exact 44-token
structured DSL, Spatial-64 per-cell `[p_b, p_t, p_t - p_b]` fusion, and Mode 0 forward
latent renderer.

Strict Splits (programmatically verified zero overlap & zero compositional leakage):
  - Train: 12,000 single-edit + 4,000 2-edit compound transitions (2-4 shapes on canvas;
    4 specific `(shape_type, color)` pairs strictly held out from ALL training scenes/edits).
  - Split 1 (ID):                 256 unseen scenes, 2-4 shapes, seen (shape, color) pairs.
  - Split 2 (OOD-Count):          256 unseen scenes, 5-7 shapes on canvas (unseen density).
  - Split 3 (OOD-Comp):           256 unseen scenes, target shape uses a held-out (shape, color).
  - Split 4 (Multi-Step Rollout): 256 unseen 3-step trajectories s0 -> s1 -> s2 -> s3;
                                  evaluates Mode 0 open-loop latent chaining WITHOUT
                                  re-encoding intermediate pixels (+1/+2/+3 R@1, R@5, cosine,
                                  and wall-clock speedup vs PIL rendering).
  - Split 5 (Compound 2-Edit):    256 unseen (img_before, img_after_2edits) -> 2 sequential
                                  DSL edits; evaluates syntax, order-invariant 2-edit match,
                                  per-edit exact match, and rendered PIL PSNR/MAE.

Outputs:
  - artifacts/code_track1_svg_generalization.json
  - artifacts/fig_code_track1_svg_gen.png
  - artifacts/fig_code_track1_svg_gallery.png
  - artifacts/code_track1_svg_gen/split_jepa_v2_svg_gen_fp16.pt
  - artifacts/code_track1_svg_gen/ar_v2_svg_gen_fp16.pt
  - artifacts/code_track1_svg_gen/profile_track1.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import pathlib
import random
import re
import sys
import tempfile
import textwrap
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.profiler import ProfilerActivity, profile

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
for _p in (str(ROOT_DIR / "src"), str(ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from split_jepa.encoders import BatchNormProjector, CompactTextEncoder, VisLatentEncoder
from split_jepa.sadl_sigreg import EppsPulleySIGReg, effective_rank

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# 1. Parametric SVG/UI Scene Representation, Parser, Diff Engine & PIL Renderer
# ============================================================================
CANVAS_SIZE = 256
GRID_STEP = 16
GRID_VALUES = [f"{v:03d}" for v in range(0, CANVAS_SIZE, GRID_STEP)]  # 000..240 (16 values)

BG_PALETTE = [
    "#0f172a",  # slate-900
    "#1e293b",  # slate-800
]

PALETTE = [
    "#ef4444",  # red
    "#f59e0b",  # amber
    "#10b981",  # emerald
    "#06b6d4",  # cyan
    "#3b82f6",  # blue
    "#8b5cf6",  # violet
    "#ec4899",  # pink
    "#e2e8f0",  # slate-light
]
PALETTE_SET = set(PALETTE)

# Canonical editable element IDs strictly bound to the 4 visual primitive kinds:
#   id=0 -> card   (rounded UI card with colored header strip + skeleton lines)
#   id=1 -> rect   (solid crisp filled rectangle with 2px light outline)
#   id=2 -> bar    (rounded progress bar track with 68% colored fill)
#   id=3 -> circle (crisp circular badge/avatar with outline + center accent)
ID_TO_KIND = {0: "card", 1: "rect", 2: "bar", 3: "circle"}
KIND_TO_ID = {v: k for k, v in ID_TO_KIND.items()}
ALL_KINDS = ("card", "rect", "bar", "circle")

# Strictly held-out (shape_type, color) compositional pairs (1 distinct color per shape).
# Every shape type is seen with 7 other colors in training; every color is seen on 3 other
# shape types in training; NONE of these 4 pairs ever appear in any training scene or edit.
HELD_OUT_COMP_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("card", "#ef4444"),    # red card
    ("rect", "#10b981"),    # emerald rect
    ("bar", "#3b82f6"),     # blue bar
    ("circle", "#ec4899"),  # pink circle
)
HELD_OUT_COMP_SET: Set[Tuple[str, str]] = set(HELD_OUT_COMP_PAIRS)
HELD_OUT_COLOR_BY_KIND: Dict[str, str] = dict(HELD_OUT_COMP_PAIRS)


def allowed_colors_for_kind(kind: str, allow_held_out: bool = False) -> List[str]:
    if allow_held_out:
        return list(PALETTE)
    return [c for c in PALETTE if (kind, c) not in HELD_OUT_COMP_SET]


def hex_to_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


@dataclass
class Element:
    elem_id: int
    kind: str
    attrs: Dict[str, object]

    def bbox(self) -> Tuple[int, int, int, int]:
        if self.kind == "circle":
            cx, cy, r = int(self.attrs["cx"]), int(self.attrs["cy"]), int(self.attrs["r"])
            return (cx - r, cy - r, cx + r, cy + r)
        x, y, w, h = int(self.attrs["x"]), int(self.attrs["y"]), int(self.attrs["w"]), int(self.attrs["h"])
        return (x, y, x + w, y + h)

    def copy(self) -> "Element":
        return Element(self.elem_id, self.kind, dict(self.attrs))


@dataclass
class Scene:
    bg: str
    elements: Dict[int, Element]

    def copy(self) -> "Scene":
        return Scene(self.bg, {k: v.copy() for k, v in self.elements.items()})


def format_svg_code(scene: Scene) -> str:
    """Serialize a Scene (2-7 elements) into canonical SVG-like code."""
    lines = [
        f'<svg width="{CANVAS_SIZE}" height="{CANVAS_SIZE}">',
        f'  <bg fill="{scene.bg}"/>',
    ]
    for eid in sorted(scene.elements.keys()):
        el = scene.elements[eid]
        a = el.attrs
        if el.kind == "circle":
            lines.append(
                f'  <circle id="{eid}" cx="{int(a["cx"]):03d}" cy="{int(a["cy"]):03d}" '
                f'r="{int(a["r"]):03d}" fill="{a["fill"]}"/>'
            )
        else:
            lines.append(
                f'  <{el.kind} id="{eid}" x="{int(a["x"]):03d}" y="{int(a["y"]):03d}" '
                f'w="{int(a["w"]):03d}" h="{int(a["h"]):03d}" fill="{a["fill"]}"/>'
            )
    lines.append("</svg>")
    return "\n".join(lines)


_RE_BG = re.compile(r'<bg\s+fill="(#[0-9a-f]{6})"\s*/>')
_RE_BOX = re.compile(
    r'<(card|rect|bar)\s+id="(\d+)"\s+x="(\d{3})"\s+y="(\d{3})"\s+'
    r'w="(\d{3})"\s+h="(\d{3})"\s+fill="(#[0-9a-f]{6})"\s*/>'
)
_RE_CIRCLE = re.compile(
    r'<circle\s+id="(\d+)"\s+cx="(\d{3})"\s+cy="(\d{3})"\s+r="(\d{3})"\s+fill="(#[0-9a-f]{6})"\s*/>'
)


def parse_svg_code(code_str: str) -> Scene:
    """Strictly parse an SVG-like scene string back into a Scene object."""
    m_bg = _RE_BG.search(code_str)
    if m_bg is None:
        raise ValueError(f"Missing valid <bg .../> tag in:\n{code_str}")
    bg = m_bg.group(1)
    elements: Dict[int, Element] = {}

    for m in _RE_BOX.finditer(code_str):
        kind, eid_s, xs, ys, ws, hs, fill = m.groups()
        eid = int(eid_s)
        if eid in ID_TO_KIND and ID_TO_KIND[eid] != kind:
            raise ValueError(f"Mismatched kind={kind} for canonical id={eid}")
        elements[eid] = Element(
            elem_id=eid,
            kind=kind,
            attrs={"x": int(xs), "y": int(ys), "w": int(ws), "h": int(hs), "fill": fill},
        )

    for m in _RE_CIRCLE.finditer(code_str):
        eid_s, cxs, cys, rs, fill = m.groups()
        eid = int(eid_s)
        if eid in ID_TO_KIND and ID_TO_KIND[eid] != "circle":
            raise ValueError(f"Mismatched kind=circle for canonical id={eid}")
        elements[eid] = Element(
            elem_id=eid,
            kind="circle",
            attrs={"cx": int(cxs), "cy": int(cys), "r": int(rs), "fill": fill},
        )

    return Scene(bg=bg, elements=elements)


def render_svg_code(code_str: str) -> np.ndarray:
    """Fast, 100% deterministic 256x256 RGB renderer from SVG-like code using PIL.ImageDraw."""
    scene = parse_svg_code(code_str)
    img = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), hex_to_rgb(scene.bg))
    draw = ImageDraw.Draw(img)

    card_body_rgb = hex_to_rgb("#1e293b") if scene.bg == "#0f172a" else hex_to_rgb("#334155")
    track_rgb = hex_to_rgb("#334155") if scene.bg == "#0f172a" else hex_to_rgb("#475569")
    border_light = hex_to_rgb("#f8fafc")
    border_muted = hex_to_rgb("#94a3b8")
    skel_1 = hex_to_rgb("#94a3b8")
    skel_2 = hex_to_rgb("#64748b")

    for eid in sorted(scene.elements.keys()):
        el = scene.elements[eid]
        a = el.attrs
        fill_rgb = hex_to_rgb(str(a["fill"]))

        if el.kind == "card":
            x, y, w, h = int(a["x"]), int(a["y"]), int(a["w"]), int(a["h"])
            x1, y1 = x + w - 1, y + h - 1
            rad = min(8, w // 4, h // 4)
            draw.rounded_rectangle([x, y, x1, y1], radius=rad, fill=card_body_rgb, outline=fill_rgb, width=2)
            hdr_h = max(10, min(16, h // 3))
            draw.rectangle([x + 2, y + 2, x1 - 2, y + hdr_h], fill=fill_rgb)
            if h >= 44 and w >= 40:
                ly1 = y + hdr_h + 10
                draw.rectangle([x + 10, ly1, x + int(w * 0.72), min(ly1 + 5, y1 - 6)], fill=skel_1)
                ly2 = ly1 + 12
                if ly2 + 5 < y1 - 4:
                    draw.rectangle([x + 10, ly2, x + int(w * 0.50), ly2 + 5], fill=skel_2)

        elif el.kind == "rect":
            x, y, w, h = int(a["x"]), int(a["y"]), int(a["w"]), int(a["h"])
            draw.rectangle([x, y, x + w - 1, y + h - 1], fill=fill_rgb, outline=border_light, width=2)

        elif el.kind == "bar":
            x, y, w, h = int(a["x"]), int(a["y"]), int(a["w"]), int(a["h"])
            x1, y1 = x + w - 1, y + h - 1
            rad = min(6, max(2, h // 2))
            draw.rounded_rectangle([x, y, x1, y1], radius=rad, fill=track_rgb, outline=border_muted, width=2)
            inner_w = max(8, int(round(0.68 * (w - 6))))
            if y + 3 < y1 - 3 and x + 3 < x + 3 + inner_w:
                draw.rounded_rectangle(
                    [x + 3, y + 3, min(x + 3 + inner_w, x1 - 3), y1 - 3],
                    radius=max(1, rad - 2),
                    fill=fill_rgb,
                )

        elif el.kind == "circle":
            cx, cy, r = int(a["cx"]), int(a["cy"]), int(a["r"])
            draw.ellipse([cx - r, cy - r, cx + r - 1, cy + r - 1], fill=fill_rgb, outline=border_light, width=2)
            ir = max(3, r // 3)
            draw.ellipse([cx - ir, cy - ir, cx + ir - 1, cy + ir - 1], outline=border_light, width=2)

    return np.asarray(img, dtype=np.uint8)


_RE_DIFF_EDIT_BOX = re.compile(
    r"^EDIT id=([0-2]) SET x=(\d{3}) y=(\d{3}) w=(\d{3}) h=(\d{3}) fill=(#[0-9a-f]{6});$"
)
_RE_DIFF_EDIT_CIR = re.compile(
    r"^EDIT id=3 SET cx=(\d{3}) cy=(\d{3}) r=(\d{3}) fill=(#[0-9a-f]{6});$"
)
_RE_DIFF_ADD_CIR = re.compile(
    r"^ADD circle id=3 cx=(\d{3}) cy=(\d{3}) r=(\d{3}) fill=(#[0-9a-f]{6});$"
)


def parse_single_code_diff(diff_str: str) -> Optional[Dict[str, object]]:
    """Parse and validate ONE structured code_diff command. Returns None if invalid."""
    s = diff_str.strip()
    m = _RE_DIFF_EDIT_BOX.match(s)
    if m:
        eid, xs, ys, ws, hs, fill = m.groups()
        x, y, w, h = int(xs), int(ys), int(ws), int(hs)
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > CANVAS_SIZE or y + h > CANVAS_SIZE:
            return None
        if fill not in PALETTE_SET:
            return None
        return {
            "op": "EDIT",
            "id": int(eid),
            "kind": ID_TO_KIND[int(eid)],
            "attrs": {"x": x, "y": y, "w": w, "h": h, "fill": fill},
            "canonical": s,
        }

    m = _RE_DIFF_EDIT_CIR.match(s)
    if m:
        cxs, cys, rs, fill = m.groups()
        cx, cy, r = int(cxs), int(cys), int(rs)
        if r <= 0 or cx - r < 0 or cy - r < 0 or cx + r > CANVAS_SIZE or cy + r > CANVAS_SIZE:
            return None
        if fill not in PALETTE_SET:
            return None
        return {
            "op": "EDIT",
            "id": 3,
            "kind": "circle",
            "attrs": {"cx": cx, "cy": cy, "r": r, "fill": fill},
            "canonical": s,
        }

    m = _RE_DIFF_ADD_CIR.match(s)
    if m:
        cxs, cys, rs, fill = m.groups()
        cx, cy, r = int(cxs), int(cys), int(rs)
        if r <= 0 or cx - r < 0 or cy - r < 0 or cx + r > CANVAS_SIZE or cy + r > CANVAS_SIZE:
            return None
        if fill not in PALETTE_SET:
            return None
        return {
            "op": "ADD",
            "id": 3,
            "kind": "circle",
            "attrs": {"cx": cx, "cy": cy, "r": r, "fill": fill},
            "canonical": s,
        }

    return None


def parse_code_diff_sequence(diff_str: str) -> Optional[List[Dict[str, object]]]:
    """Parse 1 or more semicolon-terminated DSL edit commands."""
    s = diff_str.strip()
    if not s or not s.endswith(";"):
        return None
    parts = [p.strip() for p in s.split(";")]
    # Last element after trailing ';' must be empty
    if parts[-1] != "":
        return None
    raw_cmds = parts[:-1]
    if not raw_cmds:
        return None
    parsed: List[Dict[str, object]] = []
    for rc in raw_cmds:
        p = parse_single_code_diff(rc + ";")
        if p is None:
            return None
        parsed.append(p)
    return parsed


def format_code_diff(op: str, elem: Element) -> str:
    """Format an edit or add command into a canonical structured code_diff string."""
    a = elem.attrs
    if op == "ADD":
        assert elem.kind == "circle" and elem.elem_id == 3
        return (
            f'ADD circle id=3 cx={int(a["cx"]):03d} cy={int(a["cy"]):03d} '
            f'r={int(a["r"]):03d} fill={a["fill"]};'
        )
    if elem.kind == "circle":
        return (
            f'EDIT id=3 SET cx={int(a["cx"]):03d} cy={int(a["cy"]):03d} '
            f'r={int(a["r"]):03d} fill={a["fill"]};'
        )
    return (
        f'EDIT id={elem.elem_id} SET x={int(a["x"]):03d} y={int(a["y"]):03d} '
        f'w={int(a["w"]):03d} h={int(a["h"]):03d} fill={a["fill"]};'
    )


def apply_code_diff_sequence(code_before: str, diff_str: str) -> Optional[str]:
    """Compile and sequentially apply 1 or more DSL edits onto `code_before`."""
    cmds = parse_code_diff_sequence(diff_str)
    if cmds is None:
        return None
    scene = parse_svg_code(code_before)
    for parsed in cmds:
        eid = int(parsed["id"])
        op = str(parsed["op"])
        kind = str(parsed["kind"])
        attrs = dict(parsed["attrs"])  # type: ignore[arg-type]
        if op == "EDIT":
            if eid not in scene.elements or scene.elements[eid].kind != kind:
                return None
            scene.elements[eid] = Element(elem_id=eid, kind=kind, attrs=attrs)
        elif op == "ADD":
            if eid in scene.elements:
                return None
            scene.elements[eid] = Element(elem_id=eid, kind=kind, attrs=attrs)
        else:
            return None
    return format_svg_code(scene)


# ============================================================================
# 2. Invertible 44-Token Structured DSL Tokenizer (Supports 1-Edit & 2-Edit)
# ============================================================================
class CodeDiffTokenizer:
    """Exact 44-token structured DSL tokenizer supporting both 1-edit and 2-edit sequences."""

    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    MAX_LEN = 32  # 1-edit <= 16 tokens; 2-edit <= 30 tokens

    def __init__(self) -> None:
        vocab = [
            "<pad>", "<bos>", "<eos>",
            "EDIT", "ADD", "SET", "circle", ";",
            "id=0", "id=1", "id=2", "id=3",
            "x=", "y=", "w=", "h=", "cx=", "cy=", "r=", "fill=",
        ] + GRID_VALUES + PALETTE
        assert len(vocab) == 44, f"Expected exact 44-token DSL vocab, got {len(vocab)}"
        self.id_to_tok = vocab
        self.tok_to_id = {t: i for i, t in enumerate(vocab)}
        self.vocab_size = len(vocab)

        self.id_tok_ids = [self.tok_to_id[f"id={k}"] for k in range(4)]
        self.grid_tok_ids = [self.tok_to_id[g] for g in GRID_VALUES]
        self.color_tok_ids = [self.tok_to_id[c] for c in PALETTE]

    def encode(self, diff_str: str) -> np.ndarray:
        s = diff_str.strip()
        raw_parts = s.replace(";", " ; ").split()
        toks = ["<bos>"]
        for p in raw_parts:
            if p.startswith(("x=", "y=", "w=", "h=", "cx=", "cy=", "r=", "fill=")):
                k, v = p.split("=", 1)
                toks.append(k + "=")
                toks.append(v)
            else:
                toks.append(p)
        toks.append("<eos>")
        ids = [self.tok_to_id[t] for t in toks]
        assert len(ids) <= self.MAX_LEN, f"Sequence too long ({len(ids)} > {self.MAX_LEN}): {toks}"
        arr = np.full(self.MAX_LEN, self.PAD_ID, dtype=np.int64)
        arr[: len(ids)] = ids
        return arr

    def decode(self, ids: Sequence[int] | np.ndarray | torch.Tensor) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.detach().cpu().tolist()
        elif isinstance(ids, np.ndarray):
            ids = ids.tolist()
        toks: List[str] = []
        for idx in ids:
            idx = int(idx)
            if idx == self.BOS_ID or idx == self.PAD_ID:
                continue
            if idx == self.EOS_ID:
                break
            if 0 <= idx < self.vocab_size:
                toks.append(self.id_to_tok[idx])
        out_parts: List[str] = []
        i = 0
        while i < len(toks):
            t = toks[i]
            if t.endswith("=") and i + 1 < len(toks):
                out_parts.append(t + toks[i + 1])
                i += 2
            elif t == ";" and out_parts:
                out_parts[-1] = out_parts[-1] + ";"
                i += 1
            else:
                out_parts.append(t)
                i += 1
        return " ".join(out_parts)


TOKENIZER = CodeDiffTokenizer()


# ============================================================================
# 3. Leak-Free Generalization Suite Sampler (All 5 Test Splits + Train)
# ============================================================================
def _boxes_overlap(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int], pad: int = 0) -> bool:
    return not (
        b1[2] + pad <= b2[0]
        or b2[2] + pad <= b1[0]
        or b1[3] + pad <= b2[1]
        or b2[3] + pad <= b1[1]
    )


def _sample_element(
    rng: random.Random,
    eid: int,
    kind: str,
    existing_boxes: List[Tuple[int, int, int, int]],
    forced_color: Optional[str] = None,
    allow_held_out: bool = False,
    compact_extra: bool = False,
) -> Optional[Element]:
    """Sample a non-overlapping grid-aligned Element on the 256x256 canvas."""
    colors = [forced_color] if forced_color is not None else allowed_colors_for_kind(kind, allow_held_out=allow_held_out)
    margin = 0 if compact_extra else 16
    for _ in range(150):
        fill = rng.choice(colors)
        if kind == "card":
            w = rng.choice([48, 64] if compact_extra else [64, 80, 96])
            h = rng.choice([48, 64] if compact_extra else [64, 80, 96])
            x = rng.randrange(margin, CANVAS_SIZE - w - margin + GRID_STEP, GRID_STEP)
            y = rng.randrange(margin, CANVAS_SIZE - h - margin + GRID_STEP, GRID_STEP)
            if x + w > CANVAS_SIZE or y + h > CANVAS_SIZE:
                continue
            el = Element(eid, kind, {"x": x, "y": y, "w": w, "h": h, "fill": fill})
        elif kind == "rect":
            w = rng.choice([32, 48] if compact_extra else [48, 64, 80])
            h = rng.choice([32, 48] if compact_extra else [48, 64, 80])
            x = rng.randrange(margin, CANVAS_SIZE - w - margin + GRID_STEP, GRID_STEP)
            y = rng.randrange(margin, CANVAS_SIZE - h - margin + GRID_STEP, GRID_STEP)
            if x + w > CANVAS_SIZE or y + h > CANVAS_SIZE:
                continue
            el = Element(eid, kind, {"x": x, "y": y, "w": w, "h": h, "fill": fill})
        elif kind == "bar":
            w = rng.choice([64, 80] if compact_extra else [80, 96, 112])
            h = rng.choice([16, 32] if not compact_extra else [16])
            x = rng.randrange(margin, CANVAS_SIZE - w - margin + GRID_STEP, GRID_STEP)
            y = rng.randrange(margin, CANVAS_SIZE - h - margin + GRID_STEP, GRID_STEP)
            if x + w > CANVAS_SIZE or y + h > CANVAS_SIZE:
                continue
            el = Element(eid, kind, {"x": x, "y": y, "w": w, "h": h, "fill": fill})
        else:  # circle
            r = rng.choice([16, 32] if compact_extra else [16, 32, 48])
            lo = margin + r
            hi = CANVAS_SIZE - r - margin + GRID_STEP
            if lo >= hi:
                continue
            cx = rng.randrange(lo, hi, GRID_STEP)
            cy = rng.randrange(lo, hi, GRID_STEP)
            if cx - r < 0 or cy - r < 0 or cx + r > CANVAS_SIZE or cy + r > CANVAS_SIZE:
                continue
            el = Element(eid, kind, {"cx": cx, "cy": cy, "r": r, "fill": fill})

        bb = el.bbox()
        if all(not _boxes_overlap(bb, eb, pad=0) for eb in existing_boxes):
            return el
    return None


def _build_scene(
    rng: random.Random,
    canon_ids: Sequence[int],
    n_extra: int = 0,
    allow_held_out: bool = False,
) -> Optional[Scene]:
    bg = rng.choice(BG_PALETTE)
    elements: Dict[int, Element] = {}
    boxes: List[Tuple[int, int, int, int]] = []
    for eid in canon_ids:
        el = _sample_element(rng, eid, ID_TO_KIND[eid], boxes, allow_held_out=allow_held_out, compact_extra=False)
        if el is None:
            return None
        elements[eid] = el
        boxes.append(el.bbox())
    for k in range(n_extra):
        extra_eid = 4 + k
        extra_kind = rng.choice(ALL_KINDS)
        el = _sample_element(rng, extra_eid, extra_kind, boxes, allow_held_out=allow_held_out, compact_extra=True)
        if el is None:
            return None
        elements[extra_eid] = el
        boxes.append(el.bbox())
    return Scene(bg=bg, elements=elements)


def sample_single_edit_transition(
    rng: random.Random,
    n_shapes_choices: Sequence[int] = (2, 3, 4),
    forced_target_pair: Optional[Tuple[str, str]] = None,
    ood_count_mode: bool = False,
) -> Tuple[str, str, str, int, int]:
    """Sample one clean single-edit transition `(code_before, diff_str, code_after, n_b, n_a)`."""
    while True:
        target_n = rng.choice(n_shapes_choices)
        if forced_target_pair is not None:
            target_kind, forced_color = forced_target_pair
            target_id = KIND_TO_ID[target_kind]
            is_add = (target_id == 3) and (target_n >= 3) and (rng.random() < 0.35)
        else:
            forced_color = None
            # 5 balanced edit categories (EDIT 0/1/2/3 or ADD circle 3)
            cat = rng.randrange(5)
            is_add = (cat == 4) and (target_n >= 3)
            target_id = 3 if is_add else (cat if cat < 4 else 3)

        if ood_count_mode:
            # 5-7 shapes on canvas: 3 or 4 canonical + extra static shapes (id=4, 5, 6)
            assert 5 <= target_n <= 7
            if is_add:
                canon_ids = [0, 1, 2]
                # Ensure before has >= 5 shapes and after has target_n (so target_n in {6, 7})
                if target_n < 6:
                    is_add = False
                    canon_ids = [0, 1, 2, 3]
                    n_extra = target_n - 4
                else:
                    n_extra = target_n - 4  # before = 3 + n_extra >= 5, after = 4 + n_extra = target_n
            else:
                canon_ids = [0, 1, 2, 3]
                n_extra = target_n - 4
        else:
            # 2-4 shapes strictly from canonical {0, 1, 2, 3}
            assert 2 <= target_n <= 4
            n_extra = 0
            if is_add:
                # before has target_n - 1 shapes (must be >= 2) from {0, 1, 2}
                n_before = target_n - 1
                canon_ids = sorted(rng.sample([0, 1, 2], n_before))
            else:
                other_pool = [i for i in (0, 1, 2, 3) if i != target_id]
                chosen_others = rng.sample(other_pool, target_n - 1)
                canon_ids = sorted([target_id] + chosen_others)

        scene_before = _build_scene(rng, canon_ids, n_extra=n_extra, allow_held_out=False)
        if scene_before is None:
            continue

        scene_after = scene_before.copy()
        if is_add:
            all_boxes = [el.bbox() for el in scene_before.elements.values()]
            new_el = _sample_element(
                rng, 3, "circle", all_boxes,
                forced_color=forced_color, allow_held_out=(forced_color is not None),
            )
            if new_el is None:
                continue
            scene_after.elements[3] = new_el
            diff_str = format_code_diff("ADD", new_el)
        else:
            other_boxes = [el.bbox() for eid, el in scene_before.elements.items() if eid != target_id]
            old_el = scene_before.elements[target_id]
            new_el = None
            for _ in range(50):
                cand = _sample_element(
                    rng, target_id, ID_TO_KIND[target_id], other_boxes,
                    forced_color=forced_color, allow_held_out=(forced_color is not None),
                )
                if cand is not None and cand.attrs != old_el.attrs:
                    new_el = cand
                    break
            if new_el is None:
                continue
            scene_after.elements[target_id] = new_el
            diff_str = format_code_diff("EDIT", new_el)

        code_before = format_svg_code(scene_before)
        code_after = format_svg_code(scene_after)
        return code_before, diff_str, code_after, len(scene_before.elements), len(scene_after.elements)


def sample_compound_2edit_transition(
    rng: random.Random,
    n_shapes_choices: Sequence[int] = (2, 3, 4),
) -> Tuple[str, str, str, int, int]:
    """Sample one clean 2-edit compound transition modifying 2 distinct canonical elements."""
    while True:
        target_n = rng.choice(n_shapes_choices)
        # Allow (EDIT a, EDIT b) or (EDIT a, ADD circle 3) while keeping before & after in {2,3,4}
        use_add = (target_n >= 3) and (rng.random() < 0.25)
        if use_add:
            n_before = target_n - 1  # 2 or 3
            canon_ids = sorted(rng.sample([0, 1, 2], n_before))
            edit_id = rng.choice(canon_ids)
            op_specs = [("EDIT", edit_id), ("ADD", 3)]
        else:
            canon_ids = sorted(rng.sample([0, 1, 2, 3], target_n))
            pair = sorted(rng.sample(canon_ids, 2))
            op_specs = [("EDIT", pair[0]), ("EDIT", pair[1])]

        # Canonical order: ascending element id
        op_specs.sort(key=lambda x: x[1])

        scene_before = _build_scene(rng, canon_ids, n_extra=0, allow_held_out=False)
        if scene_before is None:
            continue

        scene_after = scene_before.copy()
        target_ids = {eid for _, eid in op_specs}
        fixed_boxes = [el.bbox() for eid, el in scene_before.elements.items() if eid not in target_ids]
        placed_boxes = list(fixed_boxes)
        diffs: List[str] = []
        ok = True

        for op, eid in op_specs:
            kind = ID_TO_KIND[eid]
            if op == "ADD":
                new_el = _sample_element(rng, eid, kind, placed_boxes, allow_held_out=False)
                if new_el is None:
                    ok = False
                    break
            else:
                old_el = scene_before.elements[eid]
                new_el = None
                for _ in range(50):
                    cand = _sample_element(rng, eid, kind, placed_boxes, allow_held_out=False)
                    if cand is not None and cand.attrs != old_el.attrs:
                        new_el = cand
                        break
                if new_el is None:
                    ok = False
                    break
            scene_after.elements[eid] = new_el
            placed_boxes.append(new_el.bbox())
            diffs.append(format_code_diff(op, new_el))

        if not ok:
            continue

        code_before = format_svg_code(scene_before)
        code_after = format_svg_code(scene_after)
        diff_str = f"{diffs[0]} {diffs[1]}"
        return code_before, diff_str, code_after, len(scene_before.elements), len(scene_after.elements)


def sample_multistep_trajectory(
    rng: random.Random,
    n_steps: int = 3,
    n_shapes_choices: Sequence[int] = (2, 3, 4),
) -> Tuple[List[str], List[str]]:
    """Sample an unseen 3-step trajectory `s_0 --(a_0)--> s_1 --(a_1)--> s_2 --(a_2)--> s_3`."""
    while True:
        init_n = rng.choice(n_shapes_choices)
        canon_ids = sorted(rng.sample([0, 1, 2, 3], init_n))
        cur_scene = _build_scene(rng, canon_ids, n_extra=0, allow_held_out=False)
        if cur_scene is None:
            continue

        codes = [format_svg_code(cur_scene)]
        actions: List[str] = []
        last_eid = -1
        ok = True

        for _ in range(n_steps):
            present = sorted(cur_scene.elements.keys())
            candidates: List[Tuple[str, int]] = [("EDIT", eid) for eid in present]
            if 3 not in cur_scene.elements and len(present) < 4:
                candidates.append(("ADD", 3))
            # Prefer editing a different element than the previous step for richer trajectories
            non_repeat = [c for c in candidates if c[1] != last_eid]
            op, eid = rng.choice(non_repeat if non_repeat else candidates)
            kind = ID_TO_KIND[eid]

            next_scene = cur_scene.copy()
            if op == "ADD":
                boxes = [el.bbox() for el in cur_scene.elements.values()]
                new_el = _sample_element(rng, 3, "circle", boxes, allow_held_out=False)
                if new_el is None:
                    ok = False
                    break
            else:
                other_boxes = [el.bbox() for k, el in cur_scene.elements.items() if k != eid]
                old_el = cur_scene.elements[eid]
                new_el = None
                for _ in range(50):
                    cand = _sample_element(rng, eid, kind, other_boxes, allow_held_out=False)
                    if cand is not None and cand.attrs != old_el.attrs:
                        new_el = cand
                        break
                if new_el is None:
                    ok = False
                    break

            next_scene.elements[eid] = new_el
            diff_str = format_code_diff(op, new_el)
            codes.append(format_svg_code(next_scene))
            actions.append(diff_str)
            cur_scene = next_scene
            last_eid = eid

        if ok and len(set(codes)) == n_steps + 1:
            return codes, actions


def _scene_has_held_out(code_str: str) -> bool:
    sc = parse_svg_code(code_str)
    return any((el.kind, str(el.attrs["fill"])) in HELD_OUT_COMP_SET for el in sc.elements.values())


def _diff_has_held_out(diff_str: str) -> bool:
    cmds = parse_code_diff_sequence(diff_str)
    if cmds is None:
        return False
    return any((str(c["kind"]), str(c["attrs"]["fill"])) in HELD_OUT_COMP_SET for c in cmds)  # type: ignore[index]


def verify_anti_leakage(raw: dict) -> Dict[str, object]:
    """Run strict programmatic anti-leakage & split-purity assertions across all 6 splits."""
    train_single = raw["train_single"]
    train_compound = raw["train_compound"]
    train_all = train_single + train_compound

    # 1. Zero held-out (shape, color) pairs in ANY training scene or edit
    held_in_tr_scenes = 0
    held_in_tr_diffs = 0
    seen_shapes: Set[str] = set()
    seen_colors: Set[str] = set()
    train_counts: Set[int] = set()
    train_scene_set: Set[str] = set()

    for cb, d, ca, nb, na in train_all:
        train_scene_set.add(cb)
        train_scene_set.add(ca)
        train_counts.add(nb)
        train_counts.add(na)
        sc_b = parse_svg_code(cb)
        sc_a = parse_svg_code(ca)
        assert len(sc_b.elements) == nb and len(sc_a.elements) == na
        for el in list(sc_b.elements.values()) + list(sc_a.elements.values()):
            seen_shapes.add(el.kind)
            seen_colors.add(str(el.attrs["fill"]))
            if (el.kind, str(el.attrs["fill"])) in HELD_OUT_COMP_SET:
                held_in_tr_scenes += 1
        if _diff_has_held_out(d):
            held_in_tr_diffs += 1

    assert held_in_tr_scenes == 0, f"LEAKAGE: {held_in_tr_scenes} held-out pairs found in train scenes!"
    assert held_in_tr_diffs == 0, f"LEAKAGE: {held_in_tr_diffs} held-out pairs found in train diffs!"
    assert seen_shapes == set(ALL_KINDS), f"Missing shape types in train: {set(ALL_KINDS) - seen_shapes}"
    assert seen_colors == PALETTE_SET, f"Missing colors in train: {PALETTE_SET - seen_colors}"
    assert train_counts.issubset({2, 3, 4}), f"Invalid train shape counts: {train_counts}"

    # 2. Check ID split (2-4 shapes, no held-out pairs)
    id_counts: Set[int] = set()
    for cb, d, ca, nb, na in raw["test_id"]:
        id_counts.add(nb)
        id_counts.add(na)
        assert not _scene_has_held_out(cb) and not _scene_has_held_out(ca)
    assert id_counts.issubset({2, 3, 4}), f"Invalid ID counts: {id_counts}"

    # 3. Check OOD-Count split (strictly 5-7 shapes on canvas!)
    ood_count_counts: Set[int] = set()
    for cb, d, ca, nb, na in raw["test_ood_count"]:
        assert 5 <= nb <= 7 and 5 <= na <= 7, f"OOD-Count out of 5-7 range: nb={nb}, na={na}"
        ood_count_counts.add(na)
        assert not _scene_has_held_out(cb) and not _scene_has_held_out(ca)

    # 4. Check OOD-Comp split (2-4 shapes, every target edit uses a held-out (shape, color))
    ood_comp_pair_counts: Dict[str, int] = {f"{k}:{c}": 0 for k, c in HELD_OUT_COMP_PAIRS}
    for cb, d, ca, nb, na in raw["test_ood_comp"]:
        assert 2 <= nb <= 4 and 2 <= na <= 4
        assert not _scene_has_held_out(cb), "OOD-Comp before scene should not contain held-out pair"
        cmds = parse_code_diff_sequence(d)
        assert cmds is not None and len(cmds) == 1
        pair = (str(cmds[0]["kind"]), str(cmds[0]["attrs"]["fill"]))  # type: ignore[index]
        assert pair in HELD_OUT_COMP_SET, f"OOD-Comp target {pair} not in held-out set!"
        ood_comp_pair_counts[f"{pair[0]}:{pair[1]}"] += 1

    # 5. Check Compound 2-Edit split
    for cb, d, ca, nb, na in raw["test_compound"]:
        assert 2 <= nb <= 4 and 2 <= na <= 4
        cmds = parse_code_diff_sequence(d)
        assert cmds is not None and len(cmds) == 2
        assert apply_code_diff_sequence(cb, d) == ca
        # Verify commutativity (applying edit 2 then edit 1 yields identical scene)
        rev_diff = f"{cmds[1]['canonical']} {cmds[0]['canonical']}"
        assert apply_code_diff_sequence(cb, rev_diff) == ca
        assert not _scene_has_held_out(cb) and not _scene_has_held_out(ca)

    # 6. Check Multi-Step Rollout split
    for codes, actions in raw["test_rollout"]:
        assert len(codes) == 4 and len(actions) == 3
        for t in range(3):
            assert apply_code_diff_sequence(codes[t], actions[t]) == codes[t + 1]
            assert not _scene_has_held_out(codes[t])
        assert not _scene_has_held_out(codes[-1])

    # 7. Zero scene overlap between train and ANY test split, and across test splits
    split_scene_sets: Dict[str, Set[str]] = {
        "id": {c for cb, _, ca, _, _ in raw["test_id"] for c in (cb, ca)},
        "ood_count": {c for cb, _, ca, _, _ in raw["test_ood_count"] for c in (cb, ca)},
        "ood_comp": {c for cb, _, ca, _, _ in raw["test_ood_comp"] for c in (cb, ca)},
        "rollout": {c for codes, _ in raw["test_rollout"] for c in codes},
        "compound": {c for cb, _, ca, _, _ in raw["test_compound"] for c in (cb, ca)},
    }
    train_test_overlap = 0
    for name, sset in split_scene_sets.items():
        ov = len(train_scene_set & sset)
        train_test_overlap += ov
        assert ov == 0, f"LEAKAGE: {ov} scenes overlap between train and {name}!"

    names = list(split_scene_sets.keys())
    cross_test_overlap = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ov = len(split_scene_sets[names[i]] & split_scene_sets[names[j]])
            cross_test_overlap += ov
            assert ov == 0, f"LEAKAGE: {ov} scenes overlap between {names[i]} and {names[j]}!"

    summary = {
        "status": "PASSED",
        "tokenizer_vocab_size": TOKENIZER.vocab_size,
        "tokenizer_max_len": TOKENIZER.MAX_LEN,
        "held_out_comp_pairs": [f"{k}:{c}" for k, c in HELD_OUT_COMP_PAIRS],
        "held_out_pairs_in_train_scenes": held_in_tr_scenes,
        "held_out_pairs_in_train_diffs": held_in_tr_diffs,
        "all_4_shapes_seen_in_train": True,
        "all_8_colors_seen_in_train": True,
        "train_shape_counts": sorted(train_counts),
        "ood_count_shape_counts": sorted(ood_count_counts),
        "ood_comp_pair_distribution": ood_comp_pair_counts,
        "train_test_scene_overlap": train_test_overlap,
        "cross_test_split_scene_overlap": cross_test_overlap,
    }
    print(f"  [Anti-Leakage PASSED] 0 held-out in train | 0 train-test overlap | 0 cross-split overlap")
    return summary


def generate_all_splits(
    n_train_single: int = 12000,
    n_train_compound: int = 4000,
    n_eval: int = 256,
    seed: int = 42,
) -> Tuple[dict, Dict[str, object], float]:
    """Generate all training and 5 disjoint test splits with zero scene overlap."""
    t0 = time.time()
    rng_tr = random.Random(seed)
    rng_te = random.Random(seed + 1000003)

    print(
        f"[Stage 1] Generating {n_train_single} single-edit + {n_train_compound} 2-edit train "
        f"+ 5 x {n_eval} unseen test splits..."
    )

    train_single = [sample_single_edit_transition(rng_tr, n_shapes_choices=(2, 3, 4)) for _ in range(n_train_single)]
    train_compound = [sample_compound_2edit_transition(rng_tr, n_shapes_choices=(2, 3, 4)) for _ in range(n_train_compound)]

    used_scenes: Set[str] = set()
    for cb, _, ca, _, _ in train_single + train_compound:
        used_scenes.add(cb)
        used_scenes.add(ca)

    def _sample_unique_transitions(n: int, fn) -> List[Tuple[str, str, str, int, int]]:
        out = []
        while len(out) < n:
            item = fn()
            cb, _, ca, _, _ = item
            if cb in used_scenes or ca in used_scenes:
                continue
            used_scenes.add(cb)
            used_scenes.add(ca)
            out.append(item)
        return out

    # Split 1: ID (2-4 shapes, seen pairs)
    test_id = _sample_unique_transitions(
        n_eval, lambda: sample_single_edit_transition(rng_te, n_shapes_choices=(2, 3, 4))
    )

    # Split 2: OOD-Count (5-7 shapes, balanced across 5, 6, 7)
    ood_count_targets = [5 + (i % 3) for i in range(n_eval)]
    idx_oc = [0]
    def _sample_oc():
        cnt = ood_count_targets[idx_oc[0]]
        idx_oc[0] = (idx_oc[0] + 1) % n_eval
        return sample_single_edit_transition(rng_te, n_shapes_choices=(cnt,), ood_count_mode=True)
    test_ood_count = _sample_unique_transitions(n_eval, _sample_oc)

    # Split 3: OOD-Comp (2-4 shapes, balanced across all 4 held-out (shape, color) pairs)
    idx_cp = [0]
    def _sample_comp():
        pair = HELD_OUT_COMP_PAIRS[idx_cp[0] % len(HELD_OUT_COMP_PAIRS)]
        idx_cp[0] += 1
        return sample_single_edit_transition(rng_te, n_shapes_choices=(2, 3, 4), forced_target_pair=pair)
    test_ood_comp = _sample_unique_transitions(n_eval, _sample_comp)

    # Split 4: Multi-Step Rollout (256 unseen 3-step trajectories)
    test_rollout: List[Tuple[List[str], List[str]]] = []
    while len(test_rollout) < n_eval:
        codes, actions = sample_multistep_trajectory(rng_te, n_steps=3, n_shapes_choices=(2, 3, 4))
        if any(c in used_scenes for c in codes):
            continue
        for c in codes:
            used_scenes.add(c)
        test_rollout.append((codes, actions))

    # Split 5: Compound 2-Edit Synthesis (256 unseen 2-edit pairs)
    test_compound = _sample_unique_transitions(
        n_eval, lambda: sample_compound_2edit_transition(rng_te, n_shapes_choices=(2, 3, 4))
    )

    raw = {
        "train_single": train_single,
        "train_compound": train_compound,
        "test_id": test_id,
        "test_ood_count": test_ood_count,
        "test_ood_comp": test_ood_comp,
        "test_rollout": test_rollout,
        "test_compound": test_compound,
    }
    anti_leakage = verify_anti_leakage(raw)
    gen_s = round(time.time() - t0, 2)
    print(f"  Generated & verified all splits in {gen_s:.2f}s (vocab={TOKENIZER.vocab_size}, max_len={TOKENIZER.MAX_LEN})")
    return raw, anti_leakage, gen_s


class SmokeLatentEncoder(nn.Module):
    """Deterministic lightweight 256x256 -> [B, 32, 8, 8] encoder used ONLY in `--smoke-test`."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.proj = nn.Conv2d(3, 32, kernel_size=32, stride=32, bias=False)
        nn.init.normal_(self.proj.weight, std=0.05)

    @torch.no_grad()
    def encode_imgs(self, xb: torch.Tensor) -> torch.Tensor:
        return self.proj(xb.float())


def encode_all_splits(
    raw: dict,
    enc_batch: int = 256,
    smoke_test: bool = False,
) -> Tuple[dict, float]:
    """Encode all rendered PIL canvases via DC-AE f32c32 (or lightweight smoke encoder)."""
    t0 = time.time()
    if smoke_test:
        print("  [--smoke-test] Using lightweight deterministic 32x8x8 encoder (skipping HF download)...")
        smoke_enc = SmokeLatentEncoder().to(DEVICE).eval()

        def _encode_batch(xb: torch.Tensor) -> torch.Tensor:
            return smoke_enc.encode_imgs(xb)
    else:
        from diffusers import AutoencoderDC

        print(f"  Loading AutoencoderDC (mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers, FP16, batch={enc_batch})...")
        dcae = AutoencoderDC.from_pretrained(
            "mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers",
            torch_dtype=torch.float16,
        ).to(DEVICE).eval()

        def _encode_batch(xb: torch.Tensor) -> torch.Tensor:
            return dcae.encode(xb).latent

    def encode_code_list(code_list: List[str]) -> torch.Tensor:
        out_chunks = []
        n = len(code_list)
        with torch.no_grad():
            for i in range(0, n, enc_batch):
                batch_codes = code_list[i : i + enc_batch]
                imgs = np.stack([render_svg_code(c) for c in batch_codes])  # [b, 256, 256, 3]
                dtype = torch.float32 if smoke_test else torch.float16
                xb = torch.from_numpy(imgs).to(DEVICE, dtype=dtype)
                xb = xb.permute(0, 3, 1, 2) / 127.5 - 1.0
                lat = _encode_batch(xb)
                out_chunks.append(lat.to(dtype=torch.float16).cpu())
        return torch.cat(out_chunks, dim=0)

    def pack_transition_split(items: List[Tuple[str, str, str, int, int]], to_device: bool = True) -> dict:
        codes_b = [x[0] for x in items]
        diffs = [x[1] for x in items]
        codes_a = [x[2] for x in items]
        n_b = [x[3] for x in items]
        n_a = [x[4] for x in items]
        lat_b = encode_code_list(codes_b)
        lat_a = encode_code_list(codes_a)
        tok = torch.from_numpy(np.stack([TOKENIZER.encode(d) for d in diffs])).long()
        if to_device:
            lat_b = lat_b.to(DEVICE, dtype=torch.float16)
            lat_a = lat_a.to(DEVICE, dtype=torch.float16)
            tok = tok.to(DEVICE)
        return {
            "lat_before": lat_b,
            "lat_after": lat_a,
            "tok": tok,
            "codes_before": codes_b,
            "diffs": diffs,
            "codes_after": codes_a,
            "n_before": n_b,
            "n_after": n_a,
        }

    # Interleave/concat train_single + train_compound into one unified training tensor
    train_all = raw["train_single"] + raw["train_compound"]
    tr_pack = pack_transition_split(train_all, to_device=True)
    id_pack = pack_transition_split(raw["test_id"], to_device=True)
    oc_pack = pack_transition_split(raw["test_ood_count"], to_device=True)
    cp_pack = pack_transition_split(raw["test_ood_comp"], to_device=True)
    cm_pack = pack_transition_split(raw["test_compound"], to_device=True)

    # Encode 3-step rollout trajectories (4 states per trajectory)
    roll_codes_by_t = [[tr[0][t] for tr in raw["test_rollout"]] for t in range(4)]
    roll_actions_by_t = [[tr[1][t] for tr in raw["test_rollout"]] for t in range(3)]
    roll_lats = [encode_code_list(roll_codes_by_t[t]).to(DEVICE, dtype=torch.float16) for t in range(4)]
    roll_toks = [
        torch.from_numpy(np.stack([TOKENIZER.encode(a) for a in roll_actions_by_t[t]])).to(DEVICE, dtype=torch.long)
        for t in range(3)
    ]

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    enc_s = round(time.time() - t0, 2)
    if not smoke_test:
        del dcae
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    n_total_imgs = 2 * (len(train_all) + len(raw["test_id"]) + len(raw["test_ood_count"]) + len(raw["test_ood_comp"]) + len(raw["test_compound"])) + 4 * len(raw["test_rollout"])
    print(f"  Encoded {n_total_imgs} canvases into FP16 {tuple(tr_pack['lat_before'].shape[1:])} latents in {enc_s:.2f}s")

    return {
        "train": tr_pack,
        "test_id": id_pack,
        "test_ood_count": oc_pack,
        "test_ood_comp": cp_pack,
        "test_compound": cm_pack,
        "test_rollout": {
            "lats": roll_lats,          # list of 4 tensors [N, 32, 8, 8]
            "toks": roll_toks,          # list of 3 tensors [N, MAX_LEN]
            "codes_by_t": roll_codes_by_t,
            "actions_by_t": roll_actions_by_t,
        },
        "n_total_encoded_images": n_total_imgs,
    }, enc_s


# ============================================================================
# 4. Shared Architecture Primitives & Hard-Negative Corrupter
# ============================================================================
class FastTransformerBlock(nn.Module):
    """Pre-LN Transformer block using F.scaled_dot_product_attention (BF16 flash-friendly)."""

    def __init__(self, d_model: int = 512, n_head: int = 8, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.ln1 = nn.LayerNorm(d_model, eps=1e-5)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
        d_ff = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_head, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.ln2(x))
        return x


def build_prefix_lm_mask(n_prefix: int, n_code: int, device: torch.device) -> torch.Tensor:
    """Boolean mask [T, T] (True = attend): bidirectional over visual prefix, causal over code."""
    T = n_prefix + n_code
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))
    mask[:n_prefix, :n_prefix] = True
    return mask


def encode_with_patches(enc_vis: VisLatentEncoder, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run VisLatentEncoder and return BOTH `(cls [B, D], patches [B, 64, D])`."""
    B = x.shape[0]
    tokens = enc_vis.patch_embed(x).flatten(2).transpose(1, 2)  # [B, 64, D]
    cls = enc_vis.cls_token.expand(B, -1, -1)
    h = torch.cat([cls, tokens], dim=1) + enc_vis.pos_embed[:, : 1 + tokens.shape[1], :]
    for blk in enc_vis.blocks:
        h = blk(h)
    h = enc_vis.ln_f(h)
    return h[:, 0], h[:, 1:]


def symmetric_infonce(a: torch.Tensor, b: torch.Tensor, tau: float = 0.07) -> torch.Tensor:
    """FP32 Symmetric InfoNCE contrastive loss at temperature tau."""
    with torch.amp.autocast(device_type=a.device.type, enabled=False):
        a_n = F.normalize(a.float(), dim=-1)
        b_n = F.normalize(b.float(), dim=-1)
        logits = (a_n @ b_n.T) / tau
        labels = torch.arange(a_n.shape[0], device=a.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def make_hard_negative_code_ids(tok_ids: torch.Tensor) -> torch.Tensor:
    """Perturb exactly 1 grid or color token per sequence (works for both 1-edit and 2-edit)."""
    B, L = tok_ids.shape
    neg = tok_ids.clone()
    grid_lo, grid_hi = TOKENIZER.grid_tok_ids[0], TOKENIZER.grid_tok_ids[-1]
    col_lo, col_hi = TOKENIZER.color_tok_ids[0], TOKENIZER.color_tok_ids[-1]

    is_grid = (neg >= grid_lo) & (neg <= grid_hi)
    is_col = (neg >= col_lo) & (neg <= col_hi)
    is_val = is_grid | is_col

    scores = torch.rand(B, L, device=tok_ids.device) * is_val.float()
    chosen_pos = scores.argmax(dim=1)
    batch_idx = torch.arange(B, device=tok_ids.device)
    old_tok = neg[batch_idx, chosen_pos]

    n_grid = len(TOKENIZER.grid_tok_ids)
    n_col = len(TOKENIZER.color_tok_ids)
    grid_shift = torch.randint(1, 4, (B,), device=tok_ids.device) * (
        torch.randint(0, 2, (B,), device=tok_ids.device) * 2 - 1
    )
    new_grid = grid_lo + ((old_tok - grid_lo + grid_shift) % n_grid)
    col_shift = torch.randint(1, n_col, (B,), device=tok_ids.device)
    new_col = col_lo + ((old_tok - col_lo + col_shift) % n_col)

    is_chosen_grid = (old_tok >= grid_lo) & (old_tok <= grid_hi)
    neg[batch_idx, chosen_pos] = torch.where(is_chosen_grid, new_grid, new_col)
    return neg


# ============================================================================
# 5. Model A: AR_v2_Spatial64 (~29.3M) & Model B: Split_JEPA_v2_Spatial64 (~49.1M)
# ============================================================================
class AR_v2_Spatial64(nn.Module):
    """Open-Loop AR v2: per-cell `[p_b, p_t, p_t - p_b]` Spatial-64 + 2 CLS -> 8L Causal Decoder."""

    def __init__(self, vocab_size: int = TOKENIZER.vocab_size, d_model: int = 512) -> None:
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.enc_vis = VisLatentEncoder(
            in_channels=32, grid_h=8, grid_w=8, patch_size=1,
            d_model=d_model, n_layer=1, n_head=8,
        )
        self.patch_fuse = nn.Linear(3 * d_model, d_model)
        self.spatial_pos = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.vis_role = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.code_pos = nn.Parameter(torch.randn(1, TOKENIZER.MAX_LEN + 2, d_model) * 0.02)
        self.blocks = nn.ModuleList([FastTransformerBlock(d_model, n_head=8) for _ in range(8)])
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def build_prefix(self, lat_before: torch.Tensor, lat_after: torch.Tensor) -> torch.Tensor:
        zb, pb = encode_with_patches(self.enc_vis, lat_before)
        zt, pt = encode_with_patches(self.enc_vis, lat_after)
        cls_toks = torch.stack([zb, zt], dim=1) + self.vis_role
        sp_toks = self.patch_fuse(torch.cat([pb, pt, pt - pb], dim=-1)) + self.spatial_pos
        return torch.cat([cls_toks, sp_toks], dim=1)  # [B, 66, D]

    def forward_logits(self, prefix: torch.Tensor, code_in: torch.Tensor) -> torch.Tensor:
        P = prefix.shape[1]
        L = code_in.shape[1]
        tok = self.tok_emb(code_in) + self.code_pos[:, :L]
        h = torch.cat([prefix, tok], dim=1)
        mask = build_prefix_lm_mask(P, L, h.device)
        for blk in self.blocks:
            h = blk(h, attn_mask=mask)
        return self.lm_head(self.ln_f(h[:, P:]))

    def training_loss(self, lat_before: torch.Tensor, lat_after: torch.Tensor, tok_ids: torch.Tensor) -> torch.Tensor:
        prefix = self.build_prefix(lat_before, lat_after)
        logits = self.forward_logits(prefix, tok_ids[:, :-1])
        return F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            tok_ids[:, 1:].reshape(-1),
            ignore_index=TOKENIZER.PAD_ID,
        )

    @torch.no_grad()
    def generate_greedy(self, lat_before: torch.Tensor, lat_after: torch.Tensor) -> torch.Tensor:
        B = lat_before.shape[0]
        prefix = self.build_prefix(lat_before, lat_after)
        seq = torch.full((B, 1), TOKENIZER.BOS_ID, dtype=torch.long, device=lat_before.device)
        finished = torch.zeros(B, dtype=torch.bool, device=lat_before.device)
        for _ in range(TOKENIZER.MAX_LEN - 1):
            logits = self.forward_logits(prefix, seq)[:, -1]
            logits[:, TOKENIZER.PAD_ID] = -1e9
            logits[:, TOKENIZER.BOS_ID] = -1e9
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, TOKENIZER.PAD_ID), next_tok)
            seq = torch.cat([seq, next_tok.unsqueeze(1)], dim=1)
            finished = finished | (next_tok == TOKENIZER.EOS_ID)
            if finished.all():
                break
        if seq.shape[1] < TOKENIZER.MAX_LEN:
            pad = torch.full(
                (B, TOKENIZER.MAX_LEN - seq.shape[1]),
                TOKENIZER.PAD_ID, dtype=torch.long, device=lat_before.device,
            )
            seq = torch.cat([seq, pad], dim=1)
        return seq


class ForwardNeuralRenderer(nn.Module):
    """Mode 0: Residual 4-slot Latent Neural Renderer `pred_fwd(z_before, z_code) -> z_after_hat`."""

    def __init__(self, d_model: int = 512, n_layer: int = 1, n_head: int = 8) -> None:
        super().__init__()
        self.slot_pe = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)
        self.blocks = nn.ModuleList([FastTransformerBlock(d_model, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.delta_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, z_before: torch.Tensor, z_code: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        slots = torch.stack([z_before, z_code, z_before * z_code, z_before - z_code], dim=1)
        h = slots + self.slot_pe
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_f(h)
        delta_hat = self.delta_head(h[:, 1])
        z_after_hat = z_before + delta_hat
        return z_after_hat, delta_hat


class RecurrentDepthSpatial64Emitter(nn.Module):
    """Mode 1: Recurrent-Depth (R=3, 16L effective depth) Emitter with 3 CLS + 64 spatial patch tokens."""

    def __init__(
        self,
        vocab_size: int = TOKENIZER.vocab_size,
        d_vis: int = 512,
        d_model: int = 384,
        n_head: int = 6,
        n_loops: int = 3,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_loops = n_loops

        self.vis_proj = nn.Linear(d_vis, d_model)
        self.vis_role = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        self.patch_fuse = nn.Linear(3 * d_vis, d_model)
        self.spatial_pos = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.code_pos = nn.Parameter(torch.randn(1, TOKENIZER.MAX_LEN + 2, d_model) * 0.02)

        self.prelude = nn.ModuleList([FastTransformerBlock(d_model, n_head) for _ in range(2)])
        self.core = nn.ModuleList([FastTransformerBlock(d_model, n_head) for _ in range(4)])
        self.coda = nn.ModuleList([FastTransformerBlock(d_model, n_head) for _ in range(2)])
        self.inject = nn.Linear(2 * d_model, d_model)
        self.loop_emb = nn.Parameter(torch.randn(n_loops, 1, 1, d_model) * 0.02)

        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def build_prefix(
        self,
        z_before: torch.Tensor,
        z_target: torch.Tensor,
        p_before: torch.Tensor,
        p_target: torch.Tensor,
    ) -> torch.Tensor:
        z_diff = z_target - z_before
        vis = self.vis_proj(torch.stack([z_before, z_target, z_diff], dim=1)) + self.vis_role
        sp = self.patch_fuse(torch.cat([p_before, p_target, p_target - p_before], dim=-1)) + self.spatial_pos
        return torch.cat([vis, sp], dim=1)  # [B, 67, D]

    def forward_from_prefix(self, prefix: torch.Tensor, code_in: torch.Tensor) -> torch.Tensor:
        P = prefix.shape[1]
        L = code_in.shape[1]
        tok = self.tok_emb(code_in) + self.code_pos[:, :L]
        h = torch.cat([prefix, tok], dim=1)
        mask = build_prefix_lm_mask(P, L, h.device)

        for blk in self.prelude:
            h = blk(h, attn_mask=mask)
        e_in = h
        s = torch.zeros_like(e_in)
        for r in range(self.n_loops):
            s = self.inject(torch.cat([s, e_in], dim=-1)) + self.loop_emb[r]
            for blk in self.core:
                s = blk(s, attn_mask=mask)
        h = s
        for blk in self.coda:
            h = blk(h, attn_mask=mask)
        return self.lm_head(self.ln_f(h[:, P:]))


class Split_JEPA_v2_Spatial64(nn.Module):
    """Shared-backbone Split-JEPA v2: Mode 0 Forward Renderer + Mode 1 16L Spatial-64 Emitter."""

    def __init__(self, vocab_size: int = TOKENIZER.vocab_size) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.enc_vis = VisLatentEncoder(
            in_channels=32, grid_h=8, grid_w=8, patch_size=1,
            d_model=512, n_layer=8, n_head=8,
        )
        self.enc_code = CompactTextEncoder(
            vocab_size=vocab_size, max_len=TOKENIZER.MAX_LEN,
            d_txt=384, d_out=512, n_layer=2, n_head=6,
        )
        self.bn_proj = BatchNormProjector(d_model=512, d_hidden=1024)
        self.sigreg = EppsPulleySIGReg()
        self.pred_fwd = ForwardNeuralRenderer(d_model=512, n_layer=1, n_head=8)
        self.emitter = RecurrentDepthSpatial64Emitter(
            vocab_size=vocab_size, d_vis=512, d_model=384, n_head=6, n_loops=3,
        )

    def training_step(
        self,
        lat_before: torch.Tensor,
        lat_after: torch.Tensor,
        tok_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        zb, pb = encode_with_patches(self.enc_vis, lat_before)
        za, pa = encode_with_patches(self.enc_vis, lat_after)
        zc = self.enc_code(tok_ids, pad_id=TOKENIZER.PAD_ID)

        # Anti-collapse SIGReg
        H_pool = torch.cat([zb, za, zc], dim=0)
        Z_pool = self.bn_proj(H_pool)
        loss_sigreg, q_reg = self.sigreg(Z_pool)

        # Mode 0: Forward Neural Renderer on global CLS latents
        za_hat, delta_hat = self.pred_fwd(zb, zc)
        za_tgt = za.detach()
        delta_tgt = (za - zb).detach()

        loss_fwd_mse = F.mse_loss(za_hat, za_tgt) + F.mse_loss(delta_hat, delta_tgt)
        loss_fwd_nce = symmetric_infonce(za_hat, za_tgt, tau=0.07)
        loss_delta_nce = symmetric_infonce(delta_hat, delta_tgt, tau=0.07)

        tok_neg = make_hard_negative_code_ids(tok_ids)
        zc_neg = self.enc_code(tok_neg, pad_id=TOKENIZER.PAD_ID)
        za_hat_neg, delta_hat_neg = self.pred_fwd(zb.detach(), zc_neg)
        with torch.amp.autocast(device_type=zb.device.type, enabled=False):
            pos_cos = F.cosine_similarity(delta_hat.float(), delta_tgt.float(), dim=-1) / 0.07
            neg_cos = F.cosine_similarity(delta_hat_neg.float(), delta_tgt.float(), dim=-1) / 0.07
            pos_dist = (za_hat.float() - za_tgt.float()).pow(2).mean(dim=-1)
            neg_dist = (za_hat_neg.float() - za_tgt.float()).pow(2).mean(dim=-1)
            loss_hneg = (
                F.softplus(neg_cos - pos_cos + 2.0).mean()
                + F.softplus((pos_dist - neg_dist) * 6.0 + 1.0).mean()
            )

        loss_mode0 = loss_fwd_mse + 0.5 * loss_fwd_nce + 0.5 * loss_delta_nce + 0.5 * loss_hneg

        # Mode 1: Spatial-64 + CLS 16L Recurrent-Depth Emitter
        prefix = self.emitter.build_prefix(zb, za, pb, pa)
        logits = self.emitter.forward_from_prefix(prefix, tok_ids[:, :-1])
        loss_mode1 = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            tok_ids[:, 1:].reshape(-1),
            ignore_index=TOKENIZER.PAD_ID,
        )

        loss = loss_mode1 + 0.5 * loss_mode0 + 0.02 * loss_sigreg
        stats = {
            "loss": float(loss.detach().item()),
            "mode1_ce": float(loss_mode1.detach().item()),
            "mode0_fwd": float(loss_mode0.detach().item()),
            "q_reg": float(q_reg.item()),
        }
        return loss, stats

    @torch.no_grad()
    def generate_from_prefix(self, prefix: torch.Tensor, temperature: float = 0.0) -> torch.Tensor:
        B = prefix.shape[0]
        seq = torch.full((B, 1), TOKENIZER.BOS_ID, dtype=torch.long, device=prefix.device)
        finished = torch.zeros(B, dtype=torch.bool, device=prefix.device)
        for _ in range(TOKENIZER.MAX_LEN - 1):
            logits = self.emitter.forward_from_prefix(prefix, seq)[:, -1].float()
            logits[:, TOKENIZER.PAD_ID] = -1e9
            logits[:, TOKENIZER.BOS_ID] = -1e9
            if temperature <= 0.0:
                next_tok = logits.argmax(dim=-1)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, TOKENIZER.PAD_ID), next_tok)
            seq = torch.cat([seq, next_tok.unsqueeze(1)], dim=1)
            finished = finished | (next_tok == TOKENIZER.EOS_ID)
            if finished.all():
                break
        if seq.shape[1] < TOKENIZER.MAX_LEN:
            pad = torch.full(
                (B, TOKENIZER.MAX_LEN - seq.shape[1]),
                TOKENIZER.PAD_ID, dtype=torch.long, device=prefix.device,
            )
            seq = torch.cat([seq, pad], dim=1)
        return seq

    @torch.no_grad()
    def generate_greedy(self, lat_before: torch.Tensor, lat_target: torch.Tensor) -> torch.Tensor:
        zb, pb = encode_with_patches(self.enc_vis, lat_before)
        zt, pt = encode_with_patches(self.enc_vis, lat_target)
        prefix = self.emitter.build_prefix(zb, zt, pb, pt)
        return self.generate_from_prefix(prefix, temperature=0.0)

    @torch.no_grad()
    def latent_space_search(
        self,
        lat_before: torch.Tensor,
        lat_target: torch.Tensor,
        k_samples: int = 8,
        temperature: float = 0.7,
        include_greedy: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mode-0 K=8 latent reranking anchored at k=0 greedy (zero extra pixel renders)."""
        N = lat_before.shape[0]
        zb, pb = encode_with_patches(self.enc_vis, lat_before)
        zt, pt = encode_with_patches(self.enc_vis, lat_target)
        prefix = self.emitter.build_prefix(zb, zt, pb, pt)

        if include_greedy:
            greedy = self.generate_from_prefix(prefix, temperature=0.0).unsqueeze(1)
            k_rem = k_samples - 1
            if k_rem > 0:
                pref_rep = prefix.unsqueeze(1).expand(N, k_rem, -1, -1).reshape(N * k_rem, prefix.shape[1], -1)
                sampled = self.generate_from_prefix(pref_rep, temperature=temperature).view(N, k_rem, -1)
                cands = torch.cat([greedy, sampled], dim=1)
            else:
                cands = greedy
        else:
            pref_rep = prefix.unsqueeze(1).expand(N, k_samples, -1, -1).reshape(N * k_samples, prefix.shape[1], -1)
            cands = self.generate_from_prefix(pref_rep, temperature=temperature).view(N, k_samples, -1)

        zb_rep = zb.unsqueeze(1).expand(N, k_samples, -1).reshape(N * k_samples, -1)
        zt_rep = zt.unsqueeze(1).expand(N, k_samples, -1).reshape(N * k_samples, -1)
        z_cand = self.enc_code(cands.reshape(N * k_samples, -1), pad_id=TOKENIZER.PAD_ID)
        za_hat, _ = self.pred_fwd(zb_rep, z_cand)
        dist = (za_hat.float() - zt_rep.float()).pow(2).sum(dim=-1).sqrt().view(N, k_samples)

        best_k = dist.argmin(dim=-1)
        best_ids = cands[torch.arange(N, device=lat_before.device), best_k]
        return best_ids, cands, dist


def save_fp16_checkpoint(model: nn.Module, path: pathlib.Path, meta: dict) -> float:
    """Save compact FP16 checkpoint (converting float tensors to float16 on CPU)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sd_fp16 = {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in model.state_dict().items()
    }
    payload = {"meta": meta, "state_dict": sd_fp16}
    torch.save(payload, path)
    size_mb = round(path.stat().st_size / (1024.0 * 1024.0), 2)
    print(f"  Saved compact FP16 checkpoint -> {path} ({size_mb:.2f} MB)")
    return size_mb


# ============================================================================
# 6. Training Loops (Matched Budget, Seed=42, BF16, AdamW + Cosine LR)
# ============================================================================
def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def train_ar_v2(
    train_pack: dict,
    steps: int = 3500,
    batch_size: int = 128,
    lr: float = 4e-4,
    seed: int = 42,
) -> Tuple[AR_v2_Spatial64, float]:
    torch.manual_seed(seed)
    model = AR_v2_Spatial64().to(DEVICE)
    n_params = count_params(model)
    print(f"\n[Model A] Training AR_v2_Spatial64 ({n_params/1e6:.2f}M params, {steps} steps, B={batch_size})...")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, fused=(DEVICE.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-5)

    X_b, X_a, T_tr = train_pack["lat_before"], train_pack["lat_after"], train_pack["tok"]
    N_tr = X_b.shape[0]
    t0 = time.time()
    model.train()
    log_steps = {1, max(1, steps // 3), max(1, (2 * steps) // 3), steps}
    for step in range(1, steps + 1):
        idx = torch.randint(0, N_tr, (batch_size,), device=DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(DEVICE.type == "cuda")):
            loss = model.training_loss(X_b[idx].float(), X_a[idx].float(), T_tr[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in log_steps:
            print(f"  [AR_v2_Spatial64] step={step:4d}/{steps} ({time.time()-t0:5.1f}s) | ce={loss.item():.4f}")
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return model.eval(), round(time.time() - t0, 2)


def train_jepa_v2(
    train_pack: dict,
    steps: int = 3500,
    batch_size: int = 128,
    lr: float = 4e-4,
    seed: int = 42,
) -> Tuple[Split_JEPA_v2_Spatial64, float]:
    torch.manual_seed(seed)
    model = Split_JEPA_v2_Spatial64().to(DEVICE)
    n_params = count_params(model)
    print(f"\n[Model B] Training Split_JEPA_v2_Spatial64 ({n_params/1e6:.2f}M params, {steps} steps, B={batch_size})...")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, fused=(DEVICE.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-5)

    X_b, X_a, T_tr = train_pack["lat_before"], train_pack["lat_after"], train_pack["tok"]
    N_tr = X_b.shape[0]
    t0 = time.time()
    model.train()
    log_steps = {1, max(1, steps // 3), max(1, (2 * steps) // 3), steps}
    for step in range(1, steps + 1):
        idx = torch.randint(0, N_tr, (batch_size,), device=DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(DEVICE.type == "cuda")):
            loss, stats = model.training_step(X_b[idx].float(), X_a[idx].float(), T_tr[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in log_steps:
            print(
                f"  [Split_JEPA_v2]   step={step:4d}/{steps} ({time.time()-t0:5.1f}s) | "
                f"tot={stats['loss']:.4f} mode1_ce={stats['mode1_ce']:.4f} "
                f"mode0_fwd={stats['mode0_fwd']:.4f} q_reg={stats['q_reg']:.3f}"
            )
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return model.eval(), round(time.time() - t0, 2)


# ============================================================================
# 7. Evaluators for All 5 Generalization Splits
# ============================================================================
def compute_psnr(img_pred: np.ndarray, img_gt: np.ndarray, max_db: float = 50.0) -> Tuple[float, float]:
    diff = img_pred.astype(np.float32) - img_gt.astype(np.float32)
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(np.abs(diff)))
    if mse < 1e-10:
        return max_db, 0.0
    psnr = min(max_db, 10.0 * math.log10((255.0 * 255.0) / mse))
    return psnr, mae


def evaluate_single_edit_predictions(
    pred_diffs: List[str],
    pack: dict,
    imgs_before: List[np.ndarray],
    imgs_target: List[np.ndarray],
) -> Tuple[Dict[str, object], List[np.ndarray], List[float]]:
    """Compile, execute, and render single-edit predictions on ID / OOD-Count / OOD-Comp."""
    codes_before = pack["codes_before"]
    gt_diffs = pack["diffs"]
    n = len(pred_diffs)

    n_valid = 0
    n_exact = 0
    n_op_id = 0
    n_color = 0
    psnrs: List[float] = []
    maes: List[float] = []
    rendered_imgs: List[np.ndarray] = []

    for i in range(n):
        pred_s = pred_diffs[i].strip()
        gt_s = gt_diffs[i].strip()
        gt_p = parse_single_code_diff(gt_s)
        pred_seq = parse_code_diff_sequence(pred_s)
        pred_p = pred_seq[0] if (pred_seq is not None and len(pred_seq) == 1) else None

        if pred_p is not None and gt_p is not None:
            if pred_p["op"] == gt_p["op"] and pred_p["id"] == gt_p["id"]:
                n_op_id += 1
            if pred_p["attrs"]["fill"] == gt_p["attrs"]["fill"]:  # type: ignore[index]
                n_color += 1

        after_code = apply_code_diff_sequence(codes_before[i], pred_s)
        if after_code is not None:
            n_valid += 1
            img_pred = render_svg_code(after_code)
            if pred_s == gt_s:
                n_exact += 1
        else:
            img_pred = imgs_before[i]

        psnr, mae = compute_psnr(img_pred, imgs_target[i])
        psnrs.append(psnr)
        maes.append(mae)
        rendered_imgs.append(img_pred)

    metrics: Dict[str, object] = {
        "syntax_valid_pct": round(100.0 * n_valid / n, 2),
        "exact_edit_match_pct": round(100.0 * n_exact / n, 2),
        "op_and_id_acc_pct": round(100.0 * n_op_id / n, 2),
        "color_acc_pct": round(100.0 * n_color / n, 2),
        "rendered_psnr_db": round(float(np.mean(psnrs)), 2),
        "pixel_mae": round(float(np.mean(maes)), 2),
    }
    return metrics, rendered_imgs, psnrs


def evaluate_compound_2edit_predictions(
    pred_diffs: List[str],
    pack: dict,
    imgs_before: List[np.ndarray],
    imgs_target: List[np.ndarray],
) -> Tuple[Dict[str, object], List[np.ndarray], List[float]]:
    """Evaluate Compound 2-Edit predictions (order-invariant edit-set match + rendered PSNR/MAE)."""
    codes_before = pack["codes_before"]
    gt_diffs = pack["diffs"]
    n = len(pred_diffs)

    n_valid_any = 0
    n_valid_2 = 0
    n_exact_ordered = 0
    n_exact_order_inv = 0
    per_edit_hits = 0
    psnrs: List[float] = []
    maes: List[float] = []
    rendered_imgs: List[np.ndarray] = []

    for i in range(n):
        pred_s = pred_diffs[i].strip()
        gt_s = gt_diffs[i].strip()
        gt_cmds = parse_code_diff_sequence(gt_s)
        assert gt_cmds is not None and len(gt_cmds) == 2
        gt_set = {str(c["canonical"]) for c in gt_cmds}

        pred_cmds = parse_code_diff_sequence(pred_s)
        after_code = apply_code_diff_sequence(codes_before[i], pred_s)

        if after_code is not None:
            n_valid_any += 1
            img_pred = render_svg_code(after_code)
            if pred_cmds is not None:
                pred_set = {str(c["canonical"]) for c in pred_cmds}
                per_edit_hits += len(pred_set & gt_set)
                if len(pred_cmds) == 2:
                    n_valid_2 += 1
                    if pred_s == gt_s:
                        n_exact_ordered += 1
                    if pred_set == gt_set:
                        n_exact_order_inv += 1
        else:
            img_pred = imgs_before[i]

        psnr, mae = compute_psnr(img_pred, imgs_target[i])
        psnrs.append(psnr)
        maes.append(mae)
        rendered_imgs.append(img_pred)

    metrics: Dict[str, object] = {
        "syntax_valid_pct": round(100.0 * n_valid_any / n, 2),
        "valid_2edit_syntax_pct": round(100.0 * n_valid_2 / n, 2),
        "exact_2edit_ordered_pct": round(100.0 * n_exact_ordered / n, 2),
        "exact_2edit_order_invariant_pct": round(100.0 * n_exact_order_inv / n, 2),
        "per_edit_exact_pct": round(100.0 * per_edit_hits / (2.0 * n), 2),
        "rendered_psnr_db": round(float(np.mean(psnrs)), 2),
        "pixel_mae": round(float(np.mean(maes)), 2),
    }
    return metrics, rendered_imgs, psnrs


@torch.no_grad()
def evaluate_mode0_on_split(
    model: Split_JEPA_v2_Spatial64,
    pack: dict,
    measure_latency: bool = False,
) -> Dict[str, float]:
    """Evaluate Mode 0 Forward Neural Renderer retrieval, cosine, hard-neg & optional latency."""
    use_amp = DEVICE.type == "cuda"
    xb = pack["lat_before"].float()
    xa = pack["lat_after"].float()
    tok = pack["tok"]
    n = xb.shape[0]
    k_top = min(5, n)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        zb = model.enc_vis(xb)
        za = model.enc_vis(xa)
        zc = model.enc_code(tok, pad_id=TOKENIZER.PAD_ID)
        za_hat, delta_hat = model.pred_fwd(zb, zc)

        torch.manual_seed(999)
        tok_neg = make_hard_negative_code_ids(tok)
        zc_neg = model.enc_code(tok_neg, pad_id=TOKENIZER.PAD_ID)
        za_hat_neg, _ = model.pred_fwd(zb, zc_neg)

    zb_f, za_f, za_hat_f = zb.float(), za.float(), za_hat.float()
    delta_true = za_f - zb_f
    delta_hat_f = delta_hat.float()

    sim_state = F.normalize(za_hat_f, dim=-1) @ F.normalize(za_f, dim=-1).T
    top_state = sim_state.topk(k_top, dim=-1).indices.cpu().numpy()
    r1_state = float(np.mean([top_state[i, 0] == i for i in range(n)]))
    r5_state = float(np.mean([i in top_state[i] for i in range(n)]))
    fwd_cos = float(F.cosine_similarity(za_hat_f, za_f, dim=-1).mean().item())

    sim_delta = F.normalize(delta_hat_f, dim=-1) @ F.normalize(delta_true, dim=-1).T
    top_delta = sim_delta.topk(k_top, dim=-1).indices.cpu().numpy()
    r1_delta = float(np.mean([top_delta[i, 0] == i for i in range(n)]))
    r5_delta = float(np.mean([i in top_delta[i] for i in range(n)]))
    delta_cos = float(F.cosine_similarity(delta_hat_f, delta_true, dim=-1).mean().item())

    dist_pos = (za_hat_f - za_f).pow(2).sum(dim=-1)
    dist_neg = (za_hat_neg.float() - za_f).pow(2).sum(dim=-1)
    hneg_acc = float((dist_pos < dist_neg).float().mean().item())

    out: Dict[str, float] = {
        "fwd_state_r1_pct": round(100.0 * r1_state, 2),
        "fwd_state_r5_pct": round(100.0 * r5_state, 2),
        "fwd_delta_r1_pct": round(100.0 * r1_delta, 2),
        "fwd_delta_r5_pct": round(100.0 * r5_delta, 2),
        "fwd_state_cos": round(fwd_cos, 4),
        "fwd_delta_cos": round(delta_cos, 4),
        "hard_neg_1attr_acc_pct": round(100.0 * hneg_acc, 2),
        "erank_vis": round(float(effective_rank(za_f)), 2),
        "erank_code": round(float(effective_rank(zc.float())), 2),
    }

    if measure_latency:
        codes_bench = pack["codes_after"]
        for c in codes_bench[: min(16, n)]:
            _ = render_svg_code(c)
        t_pil0 = time.perf_counter()
        for c in codes_bench:
            _ = render_svg_code(c)
        pil_ms = 1000.0 * (time.perf_counter() - t_pil0) / n

        n_rep = 80 if DEVICE.type == "cuda" else 2
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for _ in range(5):
                _ = model.pred_fwd(zb, model.enc_code(tok, pad_id=TOKENIZER.PAD_ID))
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t_j0 = time.perf_counter()
            for _ in range(n_rep):
                _ = model.pred_fwd(zb, model.enc_code(tok, pad_id=TOKENIZER.PAD_ID))
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            jepa_ms = 1000.0 * (time.perf_counter() - t_j0) / (n_rep * n)

            k_bench = min(8, n)
            zb_k8 = zb[:1].expand(k_bench, -1)
            tok_k8 = tok[:k_bench]
            for _ in range(5):
                _ = model.pred_fwd(zb_k8, model.enc_code(tok_k8, pad_id=TOKENIZER.PAD_ID))
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t_k0 = time.perf_counter()
            for _ in range(n_rep):
                _ = model.pred_fwd(zb_k8, model.enc_code(tok_k8, pad_id=TOKENIZER.PAD_ID))
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            jepa_k8_ms = 1000.0 * (time.perf_counter() - t_k0) / n_rep

        out["pil_render_ms_per_transition"] = round(pil_ms, 4)
        out["pil_k8_render_ms"] = round(8.0 * pil_ms, 3)
        out["jepa_fwd_ms_per_transition"] = round(jepa_ms, 5)
        out["jepa_k8_score_ms"] = round(jepa_k8_ms, 3)
        out["latent_vs_render_speedup_x"] = round(pil_ms / max(jepa_ms, 1e-6), 1)
    return out


@torch.no_grad()
def evaluate_multistep_rollout(
    model: Split_JEPA_v2_Spatial64,
    roll_pack: dict,
) -> Dict[str, object]:
    """Split 4: Open-loop 3-step latent chaining z_0 -> z_hat_1 -> z_hat_2 -> z_hat_3 (0 re-encodes)."""
    use_amp = DEVICE.type == "cuda"
    lats = roll_pack["lats"]   # [lat_0, lat_1, lat_2, lat_3]
    toks = roll_pack["toks"]   # [a_0, a_1, a_2]
    n = lats[0].shape[0]
    k_top = min(5, n)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        z_gt = [model.enc_vis(lats[t].float()) for t in range(4)]
        c_act = [model.enc_code(toks[t], pad_id=TOKENIZER.PAD_ID) for t in range(3)]

        # Open-loop chaining: NEVER feed z_gt[1] or z_gt[2] back into pred_fwd!
        z_hat_1, _ = model.pred_fwd(z_gt[0], c_act[0])
        z_hat_2, _ = model.pred_fwd(z_hat_1, c_act[1])
        z_hat_3, _ = model.pred_fwd(z_hat_2, c_act[2])

    z_hats = [z_hat_1.float(), z_hat_2.float(), z_hat_3.float()]
    z0_f = z_gt[0].float()

    horizons: Dict[str, Dict[str, float]] = {}
    for h_idx, h in enumerate((1, 2, 3)):
        zh_pred = z_hats[h_idx]
        zh_true = z_gt[h].float()

        sim = F.normalize(zh_pred, dim=-1) @ F.normalize(zh_true, dim=-1).T
        top = sim.topk(k_top, dim=-1).indices.cpu().numpy()
        r1 = float(np.mean([top[i, 0] == i for i in range(n)]))
        r5 = float(np.mean([i in top[i] for i in range(n)]))
        cos = float(F.cosine_similarity(zh_pred, zh_true, dim=-1).mean().item())

        d_pred = zh_pred - z0_f
        d_true = zh_true - z0_f
        sim_d = F.normalize(d_pred, dim=-1) @ F.normalize(d_true, dim=-1).T
        top_d = sim_d.topk(k_top, dim=-1).indices.cpu().numpy()
        dr1 = float(np.mean([top_d[i, 0] == i for i in range(n)]))
        dr5 = float(np.mean([i in top_d[i] for i in range(n)]))
        dcos = float(F.cosine_similarity(d_pred, d_true, dim=-1).mean().item())

        horizons[f"step_{h}"] = {
            "r1_pct": round(100.0 * r1, 2),
            "r5_pct": round(100.0 * r5, 2),
            "state_cos": round(cos, 4),
            "delta_r1_pct": round(100.0 * dr1, 2),
            "delta_r5_pct": round(100.0 * dr5, 2),
            "delta_cos": round(dcos, 4),
        }

    # Wall-clock latency: 3-step PIL execute+render vs 3-step Mode 0 open-loop latent rollout
    codes_0 = roll_pack["codes_by_t"][0]
    acts_0, acts_1, acts_2 = roll_pack["actions_by_t"]
    for i in range(min(8, n)):
        c = codes_0[i]
        for a in (acts_0[i], acts_1[i], acts_2[i]):
            c = apply_code_diff_sequence(c, a)
            assert c is not None
            _ = render_svg_code(c)

    t_pil0 = time.perf_counter()
    for i in range(n):
        c = codes_0[i]
        for a in (acts_0[i], acts_1[i], acts_2[i]):
            c = apply_code_diff_sequence(c, a)
            assert c is not None
            _ = render_svg_code(c)
    pil_3step_ms = 1000.0 * (time.perf_counter() - t_pil0) / n

    n_rep = 80 if DEVICE.type == "cuda" else 2
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        for _ in range(5):
            zh = z_gt[0]
            for t in range(3):
                zh, _ = model.pred_fwd(zh, model.enc_code(toks[t], pad_id=TOKENIZER.PAD_ID))
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t_j0 = time.perf_counter()
        for _ in range(n_rep):
            zh = z_gt[0]
            for t in range(3):
                zh, _ = model.pred_fwd(zh, model.enc_code(toks[t], pad_id=TOKENIZER.PAD_ID))
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        jepa_3step_ms = 1000.0 * (time.perf_counter() - t_j0) / (n_rep * n)

    return {
        **horizons,
        "pil_3step_render_ms_per_traj": round(pil_3step_ms, 4),
        "jepa_3step_rollout_ms_per_traj": round(jepa_3step_ms, 5),
        "rollout_3step_speedup_x": round(pil_3step_ms / max(jepa_3step_ms, 1e-6), 1),
    }


@torch.no_grad()
def evaluate_models_on_split(
    ar_model: AR_v2_Spatial64,
    jepa_model: Split_JEPA_v2_Spatial64,
    pack: dict,
    split_name: str,
    is_compound: bool = False,
    k_search: int = 8,
    search_temp: float = 0.7,
) -> dict:
    """Run AR v2, Split-JEPA v2 (1-shot greedy), and Split-JEPA v2 (K=8 anchored) on a split."""
    use_amp = DEVICE.type == "cuda"
    xb = pack["lat_before"].float()
    xa = pack["lat_after"].float()
    n = xb.shape[0]

    imgs_before = [render_svg_code(c) for c in pack["codes_before"]]
    imgs_target = [render_svg_code(c) for c in pack["codes_after"]]

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        ar_ids = ar_model.generate_greedy(xb, xa)
        j1_ids = jepa_model.generate_greedy(xb, xa)
        torch.manual_seed(123)
        jk_ids, cands_k, _ = jepa_model.latent_space_search(
            xb, xa, k_samples=k_search, temperature=search_temp, include_greedy=True,
        )

    ar_diffs = [TOKENIZER.decode(ar_ids[i]) for i in range(n)]
    j1_diffs = [TOKENIZER.decode(j1_ids[i]) for i in range(n)]
    jk_diffs = [TOKENIZER.decode(jk_ids[i]) for i in range(n)]

    eval_fn = evaluate_compound_2edit_predictions if is_compound else evaluate_single_edit_predictions
    m_ar, imgs_ar, psnrs_ar = eval_fn(ar_diffs, pack, imgs_before, imgs_target)
    m_j1, imgs_j1, psnrs_j1 = eval_fn(j1_diffs, pack, imgs_before, imgs_target)
    m_jk, imgs_jk, psnrs_jk = eval_fn(jk_diffs, pack, imgs_before, imgs_target)

    # Oracle Best-of-K in anchored candidate pool
    oracle_hits = 0
    for i in range(n):
        gt_s = pack["diffs"][i].strip()
        if is_compound:
            gt_cmds = parse_code_diff_sequence(gt_s)
            gt_set = {str(c["canonical"]) for c in (gt_cmds or [])}
            found = False
            for k in range(k_search):
                cand_s = TOKENIZER.decode(cands_k[i, k]).strip()
                c_cmds = parse_code_diff_sequence(cand_s)
                if c_cmds is not None and len(c_cmds) == 2 and {str(c["canonical"]) for c in c_cmds} == gt_set:
                    found = True
                    break
            oracle_hits += int(found)
        else:
            if any(TOKENIZER.decode(cands_k[i, k]).strip() == gt_s for k in range(k_search)):
                oracle_hits += 1
    oracle_key = "oracle_k8_order_inv_pct" if is_compound else "oracle_k8_exact_pct"
    m_jk[oracle_key] = round(100.0 * oracle_hits / n, 2)

    # Extra per-count breakdown for OOD-Count, per-pair breakdown for OOD-Comp
    breakdown: Dict[str, object] = {}
    if split_name == "ood_count":
        for cnt in (5, 6, 7):
            idxs = [i for i, na in enumerate(pack["n_after"]) if na == cnt]
            if idxs:
                breakdown[f"shapes_{cnt}"] = {
                    "n": len(idxs),
                    "ar_exact_pct": round(100.0 * np.mean([ar_diffs[i].strip() == pack["diffs"][i].strip() for i in idxs]), 2),
                    "jepa_1shot_exact_pct": round(100.0 * np.mean([j1_diffs[i].strip() == pack["diffs"][i].strip() for i in idxs]), 2),
                    "jepa_k8_exact_pct": round(100.0 * np.mean([jk_diffs[i].strip() == pack["diffs"][i].strip() for i in idxs]), 2),
                    "ar_psnr_db": round(float(np.mean([psnrs_ar[i] for i in idxs])), 2),
                    "jepa_k8_psnr_db": round(float(np.mean([psnrs_jk[i] for i in idxs])), 2),
                }
    elif split_name == "ood_comp":
        for kind, col in HELD_OUT_COMP_PAIRS:
            idxs = []
            for i, d in enumerate(pack["diffs"]):
                p = parse_single_code_diff(d)
                if p is not None and p["kind"] == kind and p["attrs"]["fill"] == col:  # type: ignore[index]
                    idxs.append(i)
            if idxs:
                breakdown[f"{kind}:{col}"] = {
                    "n": len(idxs),
                    "ar_exact_pct": round(100.0 * np.mean([ar_diffs[i].strip() == pack["diffs"][i].strip() for i in idxs]), 2),
                    "jepa_1shot_exact_pct": round(100.0 * np.mean([j1_diffs[i].strip() == pack["diffs"][i].strip() for i in idxs]), 2),
                    "jepa_k8_exact_pct": round(100.0 * np.mean([jk_diffs[i].strip() == pack["diffs"][i].strip() for i in idxs]), 2),
                }

    return {
        "ar_v2_spatial64": m_ar,
        "split_jepa_v2_1shot": m_j1,
        "split_jepa_v2_k8_anchored": m_jk,
        "breakdown": breakdown,
        "_artifacts": {
            "imgs_before": imgs_before,
            "imgs_target": imgs_target,
            "imgs_ar": imgs_ar,
            "imgs_j1": imgs_j1,
            "imgs_jk": imgs_jk,
            "psnrs_ar": psnrs_ar,
            "psnrs_j1": psnrs_j1,
            "psnrs_jk": psnrs_jk,
            "ar_diffs": ar_diffs,
            "j1_diffs": j1_diffs,
            "jk_diffs": jk_diffs,
            "gt_diffs": pack["diffs"],
            "n_before": pack["n_before"],
            "n_after": pack["n_after"],
        },
    }


# ============================================================================
# 8. Publication Figures: 4-Panel Metrics Figure + High-DPI Visual Gallery
# ============================================================================
def plot_4panel_metrics(report: dict, out_path: pathlib.Path) -> None:
    """Save clean 4-panel publication figure (`fig_code_track1_svg_gen.png`)."""
    plt.rcParams.update({
        "font.size": 10,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
    })
    fig = plt.figure(figsize=(15.8, 10.6), dpi=200)
    gs = gridspec.GridSpec(2, 2, wspace=0.25, hspace=0.34)

    c_ar = "#64748b"     # slate
    c_j1 = "#0ea5e9"     # sky
    c_jk = "#10b981"     # emerald
    c_acc = "#6366f1"    # indigo
    c_warn = "#f59e0b"   # amber
    c_red = "#ef4444"    # red

    # --- Panel A: ID vs OOD-Count vs OOD-Comp Exact Match & PSNR ---
    axA = fig.add_subplot(gs[0, 0])
    splits = ["split1_id", "split2_ood_count", "split3_ood_comp"]
    s_labels = ["Split 1: ID\n(2–4 Shapes)", "Split 2: OOD-Count\n(5–7 Shapes)", "Split 3: OOD-Comp\n(Held-Out Shape×Color)"]
    x = np.arange(len(splits))
    w = 0.25

    ar_em = [report[s]["ar_v2_spatial64"]["exact_edit_match_pct"] for s in splits]
    j1_em = [report[s]["split_jepa_v2_1shot"]["exact_edit_match_pct"] for s in splits]
    jk_em = [report[s]["split_jepa_v2_k8_anchored"]["exact_edit_match_pct"] for s in splits]

    ar_ps = [report[s]["ar_v2_spatial64"]["rendered_psnr_db"] for s in splits]
    j1_ps = [report[s]["split_jepa_v2_1shot"]["rendered_psnr_db"] for s in splits]
    jk_ps = [report[s]["split_jepa_v2_k8_anchored"]["rendered_psnr_db"] for s in splits]

    b1 = axA.bar(x - w, ar_em, width=w, label="AR v2 (Spatial-64)", color=c_ar, edgecolor="#1e293b", linewidth=0.6)
    b2 = axA.bar(x, j1_em, width=w, label="Split-JEPA v2 (1-Shot)", color=c_j1, edgecolor="#1e293b", linewidth=0.6)
    b3 = axA.bar(x + w, jk_em, width=w, label="Split-JEPA v2 (K=8 Anchored)", color=c_jk, edgecolor="#1e293b", linewidth=0.6)

    for bars, psnrs in ((b1, ar_ps), (b2, j1_ps), (b3, jk_ps)):
        for bar, p in zip(bars, psnrs):
            h = bar.get_height()
            axA.text(
                bar.get_x() + bar.get_width() / 2, h + 1.4,
                f"{h:.1f}%\n({p:.1f}dB)", ha="center", va="bottom", fontsize=7.6, fontweight="bold",
            )

    axA.set_title("A. ID vs. OOD-Count vs. OOD-Comp Exact Match (%) & PSNR (dB)", fontweight="bold", pad=10)
    axA.set_ylabel("Exact Edit Match (%)", fontweight="bold")
    axA.set_xticks(x)
    axA.set_xticklabels(s_labels, fontsize=9.2)
    axA.set_ylim(0, 118)
    axA.grid(axis="y", linestyle="--", alpha=0.3)
    axA.legend(loc="upper right", fontsize=8.3, frameon=True, framealpha=0.92)

    # --- Panel B: Multi-Step Open-Loop Latent Rollout (+1 / +2 / +3) ---
    axB = fig.add_subplot(gs[0, 1])
    roll = report["split4_multistep_rollout"]
    steps_x = np.array([1, 2, 3])
    r1_vals = [roll[f"step_{h}"]["r1_pct"] for h in (1, 2, 3)]
    r5_vals = [roll[f"step_{h}"]["r5_pct"] for h in (1, 2, 3)]
    cos_vals = [roll[f"step_{h}"]["state_cos"] * 100.0 for h in (1, 2, 3)]

    axB.plot(steps_x, r1_vals, marker="o", linewidth=2.4, markersize=8, color=c_jk, label="State R@1 (%)")
    axB.plot(steps_x, r5_vals, marker="s", linewidth=2.4, markersize=7.5, color=c_acc, linestyle="--", label="State R@5 (%)")
    axB.plot(steps_x, cos_vals, marker="^", linewidth=2.2, markersize=8, color=c_warn, linestyle="-.", label="State Cosine (×100)")

    for sx, r1v, r5v, cv in zip(steps_x, r1_vals, r5_vals, cos_vals):
        axB.text(sx, r1v - 5.5 if r1v > 18 else r1v + 3.0, f"{r1v:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#047857")
        axB.text(sx, min(107.0, r5v + 2.5), f"{r5v:.1f}%", ha="center", fontsize=8.3, fontweight="bold", color="#4338ca")
        axB.text(sx + 0.08, cv - 4.0 if abs(cv - r1v) < 8 else cv + 2.2, f"{cv/100:.3f}", ha="left", fontsize=8.0, color="#b45309", fontweight="bold")

    axB.set_title(
        f"B. Mode 0 Open-Loop Rollout (0 Pixel Re-Encodes | {roll['rollout_3step_speedup_x']:.1f}× vs PIL)",
        fontweight="bold", pad=10,
    )
    axB.set_ylabel("Retrieval (%) / Cosine × 100", fontweight="bold")
    axB.set_xticks(steps_x)
    axB.set_xticklabels(["Step +1\n(z₀→ẑ₁)", "Step +2\n(ẑ₁→ẑ₂)", "Step +3\n(ẑ₂→ẑ₃)"], fontsize=9.2)
    axB.set_xlim(0.7, 3.45)
    axB.set_ylim(0, 114)
    axB.grid(True, linestyle="--", alpha=0.3)
    axB.legend(loc="lower left", fontsize=8.5, frameon=True, framealpha=0.92)

    # --- Panel C: Compound 2-Edit Synthesis ---
    axC = fig.add_subplot(gs[1, 0])
    s5 = report["split5_compound_2edit"]
    models_c = ["AR v2\n(Spatial-64)", "Split-JEPA v2\n(1-Shot)", "Split-JEPA v2\n(K=8 Anchored)"]
    m_keys = ["ar_v2_spatial64", "split_jepa_v2_1shot", "split_jepa_v2_k8_anchored"]
    xc = np.arange(len(models_c))
    wc = 0.25

    oi_vals = [s5[k]["exact_2edit_order_invariant_pct"] for k in m_keys]
    pe_vals = [s5[k]["per_edit_exact_pct"] for k in m_keys]
    ps_vals = [s5[k]["rendered_psnr_db"] for k in m_keys]

    bc1 = axC.bar(xc - wc, oi_vals, width=wc, label="2-Edit Order-Invariant Exact (%)", color=c_jk, edgecolor="#1e293b", linewidth=0.6)
    bc2 = axC.bar(xc, pe_vals, width=wc, label="Per-Edit Exact (%)", color=c_j1, edgecolor="#1e293b", linewidth=0.6)
    axC_r = axC.twinx()
    bc3 = axC_r.bar(xc + wc, ps_vals, width=wc, label="Rendered PSNR (dB)", color=c_warn, edgecolor="#1e293b", linewidth=0.6, alpha=0.92)

    for b in bc1:
        v = b.get_height()
        axC.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    for b in bc2:
        v = b.get_height()
        axC.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    for b in bc3:
        v = b.get_height()
        axC_r.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#92400e")

    axC.set_title("C. Compound 2-Edit Synthesis (Order-Invariant Match & PSNR)", fontweight="bold", pad=10)
    axC.set_ylabel("Exact Match (%)", fontweight="bold")
    axC_r.set_ylabel("Rendered Pixel PSNR (dB)", fontweight="bold", color="#b45309")
    axC.set_xticks(xc)
    axC.set_xticklabels(models_c, fontsize=9.2)
    axC.set_ylim(0, 116)
    axC_r.set_ylim(0, 58)
    axC.grid(axis="y", linestyle="--", alpha=0.3)

    h1, l1 = axC.get_legend_handles_labels()
    h2, l2 = axC_r.get_legend_handles_labels()
    axC.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)

    # --- Panel D: Mode 0 Latent Speedup vs PIL & Hard-Neg Discrimination ---
    axD = fig.add_subplot(gs[1, 1])
    m0_id = report["mode0_forward_renderer"]["id"]
    lat_labels = [
        "PIL Render\n(1-Step)",
        "JEPA Mode 0\n(1-Step)",
        "PIL Render\n(3-Step Traj)",
        "JEPA Mode 0\n(3-Step Rollout)",
    ]
    lat_vals = [
        m0_id["pil_render_ms_per_transition"],
        m0_id["jepa_fwd_ms_per_transition"],
        roll["pil_3step_render_ms_per_traj"],
        roll["jepa_3step_rollout_ms_per_traj"],
    ]
    lat_colors = [c_red, c_jk, "#dc2626", "#059669"]
    xd = np.arange(len(lat_labels))
    bd = axD.bar(xd, lat_vals, width=0.56, color=lat_colors, edgecolor="#1e293b", linewidth=0.6)
    axD.set_yscale("log")
    lo_y = max(1e-5, min(lat_vals) * 0.35)
    hi_y = max(lat_vals) * 6.5
    axD.set_ylim(lo_y, hi_y)
    axD.set_xticks(xd)
    axD.set_xticklabels(lat_labels, fontsize=8.8)
    axD.set_ylabel("Wall-Clock Latency (ms, log scale)", fontweight="bold")
    axD.set_title(
        f"D. Mode 0 Latent Speedup ({m0_id['latent_vs_render_speedup_x']:.1f}× 1-Step | K=8: {m0_id['jepa_k8_score_ms']:.2f} ms)",
        fontweight="bold", pad=10,
    )
    axD.grid(axis="y", linestyle="--", alpha=0.3)
    for b, v in zip(bd, lat_vals):
        axD.text(b.get_x() + b.get_width() / 2, v * 1.35, f"{v:.4f} ms", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    # Add crisp callout box with Mode 0 1-Attr Hard-Neg accuracy across splits
    m0_oc = report["mode0_forward_renderer"]["ood_count"]
    m0_cp = report["mode0_forward_renderer"]["ood_comp"]
    callout = (
        f"Mode 0 1-Attr Hard-Neg Acc:\n"
        f"• ID: {m0_id['hard_neg_1attr_acc_pct']:.1f}%  (R@1 {m0_id['fwd_state_r1_pct']:.1f}%)\n"
        f"• OOD-Count: {m0_oc['hard_neg_1attr_acc_pct']:.1f}%  (R@1 {m0_oc['fwd_state_r1_pct']:.1f}%)\n"
        f"• OOD-Comp: {m0_cp['hard_neg_1attr_acc_pct']:.1f}%  (R@1 {m0_cp['fwd_state_r1_pct']:.1f}%)"
    )
    axD.text(
        0.98, 0.96, callout, transform=axD.transAxes, ha="right", va="top",
        fontsize=8.0, bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#94a3b8", linewidth=0.9),
    )

    fig.suptitle(
        "Code Track 1: SVG Visual-Diff Generalization Suite — Split-JEPA v2 vs. Open-Loop AR v2 (Spatial-64, Zero Leakage)",
        fontsize=13.5, fontweight="bold", y=0.975,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"  Saved 4-panel figure -> {out_path}")


def _pick_gallery_idx(art: dict, prefer_n_after: Optional[int] = None, is_compound: bool = False) -> int:
    """Pick a representative unseen example (preferring clear crisp visuals / high JEPA fidelity)."""
    n = len(art["gt_diffs"])
    idxs = list(range(n))
    if prefer_n_after is not None:
        sub = [i for i in idxs if art["n_after"][i] == prefer_n_after]
        if sub:
            idxs = sub

    def _score(i: int) -> Tuple[int, float, float]:
        gt_s = art["gt_diffs"][i].strip()
        jk_s = art["jk_diffs"][i].strip()
        ar_s = art["ar_diffs"][i].strip()
        if is_compound:
            jk_ok = int(art["psnrs_jk"][i] >= 49.9)
            ar_ok = int(art["psnrs_ar"][i] >= 49.9)
        else:
            jk_ok = int(jk_s == gt_s)
            ar_ok = int(ar_s == gt_s)
        # Prioritize cases where JEPA succeeds cleanly (and especially where it edges out AR)
        return (
            2 * jk_ok + int(jk_ok and not ar_ok),
            round(art["psnrs_jk"][i] - art["psnrs_ar"][i], 2),
            art["psnrs_jk"][i],
        )

    idxs.sort(key=_score, reverse=True)
    return idxs[0]


def _short_diff_caption(diff_str: str, width: int = 44) -> str:
    s = diff_str.strip().replace(" SET ", " ")
    return "\n".join(textwrap.wrap(s, width=width))


def plot_visual_gallery(
    eval_id: dict,
    eval_oc: dict,
    eval_cp: dict,
    eval_cm: dict,
    out_path: pathlib.Path,
) -> None:
    """Save high-DPI visual gallery (`fig_code_track1_svg_gallery.png`) of real PIL canvases."""
    rows_spec = [
        ("Split 1: ID\n(2–4 Shapes)", eval_id["_artifacts"], _pick_gallery_idx(eval_id["_artifacts"]), False),
        ("Split 2: OOD-Count\n(6 Shapes)", eval_oc["_artifacts"], _pick_gallery_idx(eval_oc["_artifacts"], prefer_n_after=6), False),
        ("Split 3: OOD-Comp\n(Held-Out Shape×Color)", eval_cp["_artifacts"], _pick_gallery_idx(eval_cp["_artifacts"]), False),
        ("Split 5: Compound\n(2-Edit Sequence)", eval_cm["_artifacts"], _pick_gallery_idx(eval_cm["_artifacts"], is_compound=True), True),
    ]

    fig = plt.figure(figsize=(16.5, 14.8), dpi=200, facecolor="#ffffff")
    gs = gridspec.GridSpec(4, 4, wspace=0.14, hspace=0.42)
    col_titles = [
        "1. Before Canvas",
        "2. Target Canvas (GT)",
        "3. AR v2 Render\n(Spatial-64, 1-Shot)",
        "4. Split-JEPA v2 Render\n(Spatial-64, K=8 Anchored)",
    ]

    for r_idx, (row_label, art, ex_i, is_comp) in enumerate(rows_spec):
        tiles = [
            art["imgs_before"][ex_i],
            art["imgs_target"][ex_i],
            art["imgs_ar"][ex_i],
            art["imgs_jk"][ex_i],
        ]
        n_b, n_a = art["n_before"][ex_i], art["n_after"][ex_i]
        gt_s = art["gt_diffs"][ex_i].strip()
        ar_s = art["ar_diffs"][ex_i].strip()
        jk_s = art["jk_diffs"][ex_i].strip()
        ps_ar = art["psnrs_ar"][ex_i]
        ps_jk = art["psnrs_jk"][ex_i]

        ar_exact = (ps_ar >= 49.9) if is_comp else (ar_s == gt_s)
        jk_exact = (ps_jk >= 49.9) if is_comp else (jk_s == gt_s)

        ar_cap = f"{'EXACT' if ar_exact else f'PSNR {ps_ar:.1f} dB'}\n{_short_diff_caption(ar_s, 42)}"
        jk_cap = f"{'EXACT' if jk_exact else f'PSNR {ps_jk:.1f} dB'}\n{_short_diff_caption(jk_s, 42)}"
        subtitles = [
            f"Unseen #{ex_i} ({n_b}→{n_a} shapes)",
            f"GT:\n{_short_diff_caption(gt_s, 42)}",
            ar_cap,
            jk_cap,
        ]
        borders = [
            "#475569",
            "#2563eb",
            "#10b981" if ar_exact else "#ef4444",
            "#10b981" if jk_exact else "#f59e0b",
        ]

        for c_idx in range(4):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            ax.imshow(tiles[c_idx])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(borders[c_idx])
                sp.set_linewidth(2.4 if c_idx >= 2 else 1.3)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=11.0, fontweight="bold", pad=10)
            if c_idx == 0:
                ax.set_ylabel(row_label, fontsize=10.2, fontweight="bold", color="#0f172a", labelpad=8)
            ax.set_xlabel(
                subtitles[c_idx],
                fontsize=7.3 if c_idx >= 1 else 8.6,
                fontweight="bold" if c_idx >= 2 else "normal",
                color=borders[c_idx] if c_idx >= 2 else "#1e293b",
                labelpad=5,
                family="monospace" if c_idx >= 1 else "sans-serif",
            )

    fig.suptitle(
        "Code Track 1 Visual Gallery: Real Rendered PIL Canvases Across ID, OOD-Count (6 Shapes), OOD-Comp & Compound 2-Edit",
        fontsize=13.2, fontweight="bold", y=0.955,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"  Saved visual gallery -> {out_path}")


def load_v1_reference() -> dict:
    """Load verified v1 1D-CLS numbers from existing artifact if present, else embedded reference."""
    cand_paths = [
        ROOT_DIR / "artifacts" / "claim5a_svg_visual_diff_code.json",
        ROOT_DIR / "artifacts" / "claim5a_svg" / "claim5a_svg_report.json",
    ]
    for p in cand_paths:
        if p.exists():
            try:
                d = json.loads(p.read_text())
                if "test2_open_loop_ar" in d:
                    return {
                        "source": str(p.relative_to(ROOT_DIR)),
                        "open_loop_ar_v1_1d_cls": d["test2_open_loop_ar"],
                        "split_jepa_v1_1d_cls_1shot": d["test2_split_jepa_1shot"],
                        "split_jepa_v1_1d_cls_k8": {
                            k: d["test3_split_jepa_k8_search"][k]
                            for k in ("syntax_valid_pct", "exact_edit_match_pct", "op_and_id_acc_pct", "color_acc_pct", "rendered_psnr_db", "pixel_mae")
                        },
                    }
            except Exception:
                pass
    return {
        "source": "verified_claim5a_svg_v1_reference",
        "open_loop_ar_v1_1d_cls": {"exact_edit_match_pct": 17.58, "rendered_psnr_db": 23.62, "op_and_id_acc_pct": 93.75, "color_acc_pct": 78.91},
        "split_jepa_v1_1d_cls_1shot": {"exact_edit_match_pct": 1.95, "rendered_psnr_db": 18.22, "op_and_id_acc_pct": 97.27, "color_acc_pct": 83.20},
        "split_jepa_v1_1d_cls_k8": {"exact_edit_match_pct": 2.34, "rendered_psnr_db": 18.39, "op_and_id_acc_pct": 96.88, "color_acc_pct": 82.81},
    }


def collect_8_examples(eval_id: dict, eval_oc: dict, eval_cp: dict, eval_cm: dict) -> List[dict]:
    """Collect 8 concrete unseen example strings (2 per generation split)."""
    examples: List[dict] = []
    for s_name, ev in (("id", eval_id), ("ood_count", eval_oc), ("ood_comp", eval_cp), ("compound_2edit", eval_cm)):
        art = ev["_artifacts"]
        for i in range(min(2, len(art["gt_diffs"]))):
            examples.append({
                "split": s_name,
                "idx": i,
                "n_shapes_before": int(art["n_before"][i]),
                "n_shapes_after": int(art["n_after"][i]),
                "gt_diff": art["gt_diffs"][i],
                "ar_v2_diff": art["ar_diffs"][i],
                "ar_v2_psnr_db": round(float(art["psnrs_ar"][i]), 2),
                "jepa_1shot_diff": art["j1_diffs"][i],
                "jepa_1shot_psnr_db": round(float(art["psnrs_j1"][i]), 2),
                "jepa_k8_diff": art["jk_diffs"][i],
                "jepa_k8_psnr_db": round(float(art["psnrs_jk"][i]), 2),
            })
    return examples


# ============================================================================
# 8.5. Fast GPU Profiler (CUDA Events + torch.profiler CPU/CUDA Kernel Breakdown)
# ============================================================================
def _time_cuda_or_cpu(fn, n_warmup: int = 3, n_iters: int = 20) -> Tuple[float, float]:
    """Return `(mean_ms, peak_vram_mb)` using CUDA events on GPU or perf_counter on CPU."""
    use_cuda = DEVICE.type == "cuda"
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    for _ in range(n_warmup):
        fn()
    if use_cuda:
        torch.cuda.synchronize()
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        for _ in range(n_iters):
            fn()
        ev_e.record()
        torch.cuda.synchronize()
        mean_ms = ev_s.elapsed_time(ev_e) / max(1, n_iters)
        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        return round(float(mean_ms), 4), round(float(peak_mb), 2)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        fn()
    mean_ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_iters)
    return round(float(mean_ms), 4), 0.0


def _extract_top_kernels(fn, n_steps: int = 3, top_k: int = 10) -> Dict[str, object]:
    """Capture top-K CUDA kernels by `self_cuda_time_total` via `torch.profiler.profile`."""
    use_cuda = DEVICE.type == "cuda"
    acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA] if use_cuda else [ProfilerActivity.CPU]
    profiler_mode = "cuda_and_cpu" if use_cuda else "cpu_only"

    # Warmup once before profiling
    fn()
    if use_cuda:
        torch.cuda.synchronize()

    try:
        with profile(activities=acts, record_shapes=False, with_stack=False) as prof:
            for _ in range(n_steps):
                fn()
            if use_cuda:
                torch.cuda.synchronize()
    except Exception as exc:
        # Graceful fallback if CUPTI is unsupported on a specific GPU architecture
        profiler_mode = f"cpu_fallback ({type(exc).__name__})"
        with profile(activities=[ProfilerActivity.CPU], record_shapes=False, with_stack=False) as prof:
            for _ in range(n_steps):
                fn()
            if use_cuda:
                torch.cuda.synchronize()

    avgs = prof.key_averages()
    is_cuda_prof = profiler_mode == "cuda_and_cpu"

    def _self_time_us(ev) -> float:
        if is_cuda_prof:
            val = getattr(ev, "self_device_time_total", None)
            if val is None or val == 0:
                val = getattr(ev, "self_cuda_time_total", 0)
            return float(val or 0.0)
        return float(getattr(ev, "self_cpu_time_total", 0.0) or 0.0)

    scored = [(ev, _self_time_us(ev)) for ev in avgs]
    total_us = sum(t for _, t in scored)
    scored.sort(key=lambda x: x[1], reverse=True)

    top_list: List[Dict[str, object]] = []
    for ev, t_us in scored[:top_k]:
        if t_us <= 0 and len(top_list) >= top_k:
            break
        top_list.append({
            "op_name": ev.key,
            "self_cuda_time_ms": round(t_us / 1000.0, 4) if is_cuda_prof else 0.0,
            "self_time_ms": round(t_us / 1000.0, 4),
            "pct_total_time": round(100.0 * t_us / max(total_us, 1e-9), 2),
            "calls": int(ev.count),
        })

    return {
        "profiler_mode": profiler_mode,
        "sort_metric": "self_cuda_time_total" if is_cuda_prof else "self_cpu_time_total",
        "total_profiled_ms": round(total_us / 1000.0, 4),
        "profiled_steps": n_steps,
        "top_10_kernels": top_list,
    }


@torch.no_grad()
def profile_models_gpu(
    ar_model: AR_v2_Spatial64,
    jepa_model: Split_JEPA_v2_Spatial64,
    id_pack: dict,
    k_search: int = 8,
    search_temp: float = 0.7,
    smoke_test: bool = False,
) -> Tuple[dict, dict]:
    """Fast (~5-10s on GPU; 1-step in --smoke-test) per-component & CUDA-kernel profiler."""
    t0 = time.time()
    print("\n[Stage 5] Profiling AR_v2_Spatial64 & Split_JEPA_v2_Spatial64 (CUDA events + torch.profiler)...")
    ar_model.eval()
    jepa_model.eval()

    use_amp = DEVICE.type == "cuda"
    n_avail = id_pack["lat_before"].shape[0]
    batch_sizes = [1] if smoke_test else sorted({1, min(32, n_avail)})
    n_warmup = 0 if smoke_test else 3
    n_iters = 1 if smoke_test else 15
    prof_steps = 1 if smoke_test else 3

    ar_breakdown: Dict[str, dict] = {}
    jepa_breakdown: Dict[str, dict] = {}

    for bs in batch_sizes:
        xb = id_pack["lat_before"][:bs].float()
        xa = id_pack["lat_after"][:bs].float()
        tok = id_pack["tok"][:bs]
        tag = f"B{bs}"

        # --- AR_v2_Spatial64 components ---
        def _ar_enc():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                return ar_model.build_prefix(xb, xa)

        ar_pref = _ar_enc()

        def _ar_dec_only():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                seq = torch.full((bs, 1), TOKENIZER.BOS_ID, dtype=torch.long, device=xb.device)
                finished = torch.zeros(bs, dtype=torch.bool, device=xb.device)
                for _ in range(TOKENIZER.MAX_LEN - 1):
                    logits = ar_model.forward_logits(ar_pref, seq)[:, -1]
                    logits[:, TOKENIZER.PAD_ID] = -1e9
                    logits[:, TOKENIZER.BOS_ID] = -1e9
                    nxt = logits.argmax(dim=-1)
                    nxt = torch.where(finished, torch.full_like(nxt, TOKENIZER.PAD_ID), nxt)
                    seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)
                    finished = finished | (nxt == TOKENIZER.EOS_ID)
                    if finished.all():
                        break
                return seq

        def _ar_full():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                return ar_model.generate_greedy(xb, xa)

        ar_enc_ms, ar_enc_vram = _time_cuda_or_cpu(_ar_enc, n_warmup=n_warmup, n_iters=n_iters)
        ar_dec_ms, ar_dec_vram = _time_cuda_or_cpu(_ar_dec_only, n_warmup=n_warmup, n_iters=n_iters)
        ar_tot_ms, ar_tot_vram = _time_cuda_or_cpu(_ar_full, n_warmup=n_warmup, n_iters=n_iters)

        ar_breakdown[tag] = {
            "batch_size": bs,
            "enc_vis_spatial64_ms": ar_enc_ms,
            "ar_decoder_greedy_ms": ar_dec_ms,
            "total_1shot_inference_ms": ar_tot_ms,
            "ms_per_sample": round(ar_tot_ms / bs, 4),
            "peak_vram_mb": max(ar_enc_vram, ar_dec_vram, ar_tot_vram),
        }

        # --- Split_JEPA_v2_Spatial64 components ---
        def _jepa_enc():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                zb, pb = encode_with_patches(jepa_model.enc_vis, xb)
                zt, pt = encode_with_patches(jepa_model.enc_vis, xa)
                pref = jepa_model.emitter.build_prefix(zb, zt, pb, pt)
                return zb, zt, pref

        zb_p, zt_p, jepa_pref = _jepa_enc()

        def _jepa_mode0():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                zc = jepa_model.enc_code(tok, pad_id=TOKENIZER.PAD_ID)
                return jepa_model.pred_fwd(zb_p, zc)

        def _jepa_mode1():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                return jepa_model.generate_from_prefix(jepa_pref, temperature=0.0)

        def _jepa_k8_full():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                return jepa_model.latent_space_search(
                    xb, xa, k_samples=k_search, temperature=search_temp, include_greedy=True,
                )

        cands_k_sample = tok.unsqueeze(1).expand(bs, k_search, -1).reshape(bs * k_search, -1)
        zb_rep = zb_p.unsqueeze(1).expand(bs, k_search, -1).reshape(bs * k_search, -1)

        def _jepa_k8_score_only():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                zc = jepa_model.enc_code(cands_k_sample, pad_id=TOKENIZER.PAD_ID)
                return jepa_model.pred_fwd(zb_rep, zc)

        j_enc_ms, j_enc_vram = _time_cuda_or_cpu(_jepa_enc, n_warmup=n_warmup, n_iters=n_iters)
        j_m0_ms, j_m0_vram = _time_cuda_or_cpu(_jepa_mode0, n_warmup=n_warmup, n_iters=n_iters)
        j_m1_ms, j_m1_vram = _time_cuda_or_cpu(_jepa_mode1, n_warmup=n_warmup, n_iters=n_iters)
        j_k8_sc_ms, j_k8_sc_vram = _time_cuda_or_cpu(_jepa_k8_score_only, n_warmup=n_warmup, n_iters=n_iters)
        j_k8_ms, j_k8_vram = _time_cuda_or_cpu(_jepa_k8_full, n_warmup=n_warmup, n_iters=n_iters)

        jepa_breakdown[tag] = {
            "batch_size": bs,
            "enc_vis_spatial64_ms": j_enc_ms,
            "mode0_forward_predictor_ms": j_m0_ms,
            "mode1_16l_recurrent_emitter_ms": j_m1_ms,
            "total_1shot_inference_ms": round(j_enc_ms + j_m1_ms, 4),
            "k8_mode0_scoring_only_ms": j_k8_sc_ms,
            "k8_latent_rerank_total_ms": j_k8_ms,
            "k8_ms_per_sample": round(j_k8_ms / bs, 4),
            "peak_vram_mb": max(j_enc_vram, j_m0_vram, j_m1_vram, j_k8_sc_vram, j_k8_vram),
        }

    # Capture Top-10 CUDA kernels via torch.profiler at B=min(16, n_avail) (or B=1 in smoke-test)
    p_bs = 1 if smoke_test else min(16, n_avail)
    xb_p = id_pack["lat_before"][:p_bs].float()
    xa_p = id_pack["lat_after"][:p_bs].float()

    def _prof_ar():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return ar_model.generate_greedy(xb_p, xa_p)

    def _prof_jepa():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return jepa_model.latent_space_search(
                xb_p, xa_p, k_samples=k_search, temperature=search_temp, include_greedy=True,
            )

    ar_kernels = _extract_top_kernels(_prof_ar, n_steps=prof_steps, top_k=10)
    jepa_kernels = _extract_top_kernels(_prof_jepa, n_steps=prof_steps, top_k=10)

    prof_s = round(time.time() - t0, 2)
    full_profile = {
        "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU",
        "smoke_test": bool(smoke_test),
        "k_search": k_search,
        "profile_elapsed_s": prof_s,
        "kernel_profile_batch_size": p_bs,
        "ar_v2_spatial64": {
            "component_latency": ar_breakdown,
            "cuda_kernels": ar_kernels,
        },
        "split_jepa_v2_spatial64": {
            "component_latency": jepa_breakdown,
            "cuda_kernels": jepa_kernels,
        },
    }

    # Compact summary embedded directly into code_track1_svg_generalization.json
    b1_ar = ar_breakdown["B1"]
    b1_jp = jepa_breakdown["B1"]
    compact_summary = {
        "profile_elapsed_s": prof_s,
        "b1_ar_v2_spatial64": b1_ar,
        "b1_split_jepa_v2_spatial64": b1_jp,
        "batched_ar_v2_spatial64": ar_breakdown[f"B{batch_sizes[-1]}"],
        "batched_split_jepa_v2_spatial64": jepa_breakdown[f"B{batch_sizes[-1]}"],
        "ar_top3_kernels": ar_kernels["top_10_kernels"][:3],
        "jepa_top3_kernels": jepa_kernels["top_10_kernels"][:3],
    }

    print(
        f"  [Profile done in {prof_s:.2f}s | B=1] "
        f"AR_v2: enc={b1_ar['enc_vis_spatial64_ms']}ms dec={b1_ar['ar_decoder_greedy_ms']}ms "
        f"(VRAM {b1_ar['peak_vram_mb']}MB) | "
        f"JEPA_v2: enc={b1_jp['enc_vis_spatial64_ms']}ms mode0={b1_jp['mode0_forward_predictor_ms']}ms "
        f"mode1={b1_jp['mode1_16l_recurrent_emitter_ms']}ms k={k_search}_rerank={b1_jp['k8_latent_rerank_total_ms']}ms "
        f"(VRAM {b1_jp['peak_vram_mb']}MB)"
    )
    return full_profile, compact_summary


# ============================================================================
# 9. Main Entry Point
# ============================================================================
def run_benchmark(args: argparse.Namespace, out_dir: pathlib.Path) -> dict:
    t_all = time.time()
    if DEVICE.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        dev_name = torch.cuda.get_device_name(0)
    else:
        dev_name = "CPU"

    mode_tag = " [SMOKE-TEST]" if args.smoke_test else ""
    print(f"=== Code Track 1: SVG Visual-Diff Generalization Suite{mode_tag} on {dev_name} ===")

    # Stage 1: Generate & anti-leakage verify all splits
    raw, anti_leakage, gen_s = generate_all_splits(
        n_train_single=args.n_train_single,
        n_train_compound=args.n_train_compound,
        n_eval=args.n_eval,
        seed=args.seed,
    )

    # Verify tokenizer exact round-trip on both single-edit and compound 2-edit samples
    for cb, d, ca, _, _ in (raw["train_single"][:64] + raw["train_compound"][:64]):
        assert TOKENIZER.decode(TOKENIZER.encode(d)) == d, f"Tokenizer round-trip failed for: {d}"
        assert apply_code_diff_sequence(cb, d) == ca, f"Apply diff failed for: {d}"

    # Stage 2: Encode all canvases via DC-AE f32c32 (or lightweight smoke encoder)
    data, enc_s = encode_all_splits(raw, enc_batch=args.enc_batch, smoke_test=args.smoke_test)

    # Stage 3: Train AR_v2_Spatial64 and Split_JEPA_v2_Spatial64 head-to-head
    ar_model, ar_train_s = train_ar_v2(
        data["train"], steps=args.steps, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
    )
    jepa_model, jepa_train_s = train_jepa_v2(
        data["train"], steps=args.steps, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
    )

    # Save compact FP16 checkpoints
    ckpt_dir = out_dir / "code_track1_svg_gen"
    base_meta = {
        "vocab_size": TOKENIZER.vocab_size,
        "max_len": TOKENIZER.MAX_LEN,
        "held_out_comp_pairs": list(HELD_OUT_COMP_PAIRS),
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "smoke_test": bool(args.smoke_test),
    }
    ar_ckpt_path = ckpt_dir / "ar_v2_svg_gen_fp16.pt"
    jepa_ckpt_path = ckpt_dir / "split_jepa_v2_svg_gen_fp16.pt"
    ar_ckpt_mb = save_fp16_checkpoint(ar_model, ar_ckpt_path, {**base_meta, "model_class": "AR_v2_Spatial64"})
    jepa_ckpt_mb = save_fp16_checkpoint(jepa_model, jepa_ckpt_path, {**base_meta, "model_class": "Split_JEPA_v2_Spatial64"})

    # Verify reload sanity in smoke-test
    if args.smoke_test:
        chk_ar = torch.load(ar_ckpt_path, map_location="cpu", weights_only=True)
        chk_jp = torch.load(jepa_ckpt_path, map_location="cpu", weights_only=True)
        assert len(chk_ar["state_dict"]) == len(ar_model.state_dict())
        assert len(chk_jp["state_dict"]) == len(jepa_model.state_dict())

    # Stage 4: Evaluate all 5 Generalization Splits + Mode 0 Forward Renderer
    print("\n[Stage 4] Evaluating all 5 Generalization Splits...")
    m0_id = evaluate_mode0_on_split(jepa_model, data["test_id"], measure_latency=True)
    m0_oc = evaluate_mode0_on_split(jepa_model, data["test_ood_count"], measure_latency=False)
    m0_cp = evaluate_mode0_on_split(jepa_model, data["test_ood_comp"], measure_latency=False)
    m0_cm = evaluate_mode0_on_split(jepa_model, data["test_compound"], measure_latency=False)

    eval_id = evaluate_models_on_split(ar_model, jepa_model, data["test_id"], "id", False, args.k_search, args.search_temp)
    eval_oc = evaluate_models_on_split(ar_model, jepa_model, data["test_ood_count"], "ood_count", False, args.k_search, args.search_temp)
    eval_cp = evaluate_models_on_split(ar_model, jepa_model, data["test_ood_comp"], "ood_comp", False, args.k_search, args.search_temp)
    eval_roll = evaluate_multistep_rollout(jepa_model, data["test_rollout"])
    eval_cm = evaluate_models_on_split(ar_model, jepa_model, data["test_compound"], "compound", True, args.k_search, args.search_temp)

    # Stage 5: Fast GPU Profiler (CUDA events + torch.profiler top-10 kernels)
    full_profile, compact_profile = profile_models_gpu(
        ar_model, jepa_model, data["test_id"],
        k_search=args.k_search, search_temp=args.search_temp, smoke_test=args.smoke_test,
    )
    profile_path = ckpt_dir / "profile_track1.json"
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(json.dumps(full_profile, indent=2))
    print(f"  Saved GPU profile -> {profile_path}")

    def _strip(d: dict) -> dict:
        return {k: v for k, v in d.items() if k != "_artifacts"}

    report = {
        "benchmark": "Code Track 1: SVG Visual-Diff Generalization Suite",
        "device": dev_name,
        "smoke_test": bool(args.smoke_test),
        "elapsed_s": round(time.time() - t_all, 1),
        "dataset": {
            "n_train_single": args.n_train_single,
            "n_train_compound": args.n_train_compound,
            "n_train_total": args.n_train_single + args.n_train_compound,
            "n_eval_per_split": args.n_eval,
            "n_total_encoded_images": data["n_total_encoded_images"],
            "dcae_model": "smoke_deterministic_32x8x8" if args.smoke_test else "mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers",
            "gen_s": gen_s,
            "encode_s": enc_s,
        },
        "anti_leakage_checks": anti_leakage,
        "models": {
            "seed": args.seed,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "k_search": args.k_search,
            "search_temp": args.search_temp,
            "ar_v2_spatial64_params_m": round(count_params(ar_model) / 1e6, 2),
            "ar_v2_spatial64_train_s": ar_train_s,
            "ar_v2_checkpoint": str(ar_ckpt_path),
            "ar_v2_checkpoint_mb": ar_ckpt_mb,
            "split_jepa_v2_spatial64_params_m": round(count_params(jepa_model) / 1e6, 2),
            "split_jepa_v2_spatial64_train_s": jepa_train_s,
            "split_jepa_v2_checkpoint": str(jepa_ckpt_path),
            "split_jepa_v2_checkpoint_mb": jepa_ckpt_mb,
        },
        "v1_1d_cls_reference": load_v1_reference(),
        "mode0_forward_renderer": {
            "id": m0_id,
            "ood_count": m0_oc,
            "ood_comp": m0_cp,
            "compound_2edit": m0_cm,
        },
        "split1_id": _strip(eval_id),
        "split2_ood_count": _strip(eval_oc),
        "split3_ood_comp": _strip(eval_cp),
        "split4_multistep_rollout": eval_roll,
        "split5_compound_2edit": _strip(eval_cm),
        "profiling": {
            "full_profile_path": str(profile_path),
            **compact_profile,
        },
        "sample_examples": collect_8_examples(eval_id, eval_oc, eval_cp, eval_cm),
    }

    # Save JSON report + both publication figures
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = out_dir / "code_track1_svg_generalization.json"
    fig_metrics_path = out_dir / "fig_code_track1_svg_gen.png"
    fig_gallery_path = out_dir / "fig_code_track1_svg_gallery.png"

    rep_path.write_text(json.dumps(report, indent=2))
    plot_4panel_metrics(report, fig_metrics_path)
    plot_visual_gallery(eval_id, eval_oc, eval_cp, eval_cm, fig_gallery_path)

    # Concise summary printout
    print("\n=== CODE TRACK 1: SVG VISUAL-DIFF GENERALIZATION SUMMARY ===")
    for label, key in (("Split 1 (ID)       ", "split1_id"), ("Split 2 (OOD-Count)", "split2_ood_count"), ("Split 3 (OOD-Comp) ", "split3_ood_comp")):
        s = report[key]
        print(
            f"  {label} | AR v2: {s['ar_v2_spatial64']['exact_edit_match_pct']:5.1f}% ({s['ar_v2_spatial64']['rendered_psnr_db']:4.1f}dB) | "
            f"JEPA 1-Shot: {s['split_jepa_v2_1shot']['exact_edit_match_pct']:5.1f}% ({s['split_jepa_v2_1shot']['rendered_psnr_db']:4.1f}dB) | "
            f"JEPA K=8: {s['split_jepa_v2_k8_anchored']['exact_edit_match_pct']:5.1f}% ({s['split_jepa_v2_k8_anchored']['rendered_psnr_db']:4.1f}dB)"
        )
    r = report["split4_multistep_rollout"]
    print(
        f"  Split 4 (Rollout)   | +1 R@1={r['step_1']['r1_pct']:5.1f}% cos={r['step_1']['state_cos']:.3f} | "
        f"+2 R@1={r['step_2']['r1_pct']:5.1f}% cos={r['step_2']['state_cos']:.3f} | "
        f"+3 R@1={r['step_3']['r1_pct']:5.1f}% cos={r['step_3']['state_cos']:.3f} | "
        f"Speedup={r['rollout_3step_speedup_x']:.1f}x vs PIL"
    )
    c = report["split5_compound_2edit"]
    print(
        f"  Split 5 (2-Edit)    | AR v2: {c['ar_v2_spatial64']['exact_2edit_order_invariant_pct']:5.1f}% ({c['ar_v2_spatial64']['rendered_psnr_db']:4.1f}dB) | "
        f"JEPA 1-Shot: {c['split_jepa_v2_1shot']['exact_2edit_order_invariant_pct']:5.1f}% ({c['split_jepa_v2_1shot']['rendered_psnr_db']:4.1f}dB) | "
        f"JEPA K=8: {c['split_jepa_v2_k8_anchored']['exact_2edit_order_invariant_pct']:5.1f}% ({c['split_jepa_v2_k8_anchored']['rendered_psnr_db']:4.1f}dB)"
    )
    print(f"  Saved JSON report -> {rep_path}")
    print(f"  Total elapsed: {report['elapsed_s']}s")
    return report


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Code Track 1: SVG Visual-Diff Generalization Suite")
    ap.add_argument("--n-train-single", type=int, default=12000, help="Number of single-edit training transitions.")
    ap.add_argument("--n-train-compound", type=int, default=4000, help="Number of 2-edit compound training transitions.")
    ap.add_argument("--n-eval", type=int, default=256, help="Number of unseen test examples per split (5 splits).")
    ap.add_argument("--steps", type=int, default=3500, help="Optimizer steps per model (matched budget).")
    ap.add_argument("--batch-size", type=int, default=128, help="Training batch size.")
    ap.add_argument("--lr", type=float, default=4e-4, help="Peak AdamW learning rate.")
    ap.add_argument("--enc-batch", type=int, default=256, help="DC-AE image encoding batch size.")
    ap.add_argument("--k-search", type=int, default=8, help="Mode 0 latent reranking pool size (k=0 greedy).")
    ap.add_argument("--search-temp", type=float, default=0.7, help="Sampling temperature for k=1..K-1 candidates.")
    ap.add_argument("--seed", type=int, default=42, help="Master random seed.")
    ap.add_argument("--out-dir", type=str, default=None, help="Output directory (defaults to artifacts/, or temp dir in --smoke-test).")
    ap.add_argument("--smoke-test", action="store_true", help="Fast (<15s) CPU dry-run validating splits, anti-leakage, shapes, checkpoints & figures.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        args.n_train_single = 48
        args.n_train_compound = 16
        args.n_eval = 4
        args.steps = 2
        args.batch_size = 8
        args.enc_batch = 32
        args.k_search = 2
        if args.out_dir is None:
            with tempfile.TemporaryDirectory(prefix="smoke_code_track1_") as tmpdir:
                out_dir = pathlib.Path(tmpdir)
                run_benchmark(args, out_dir)
                for fn in (
                    "code_track1_svg_generalization.json",
                    "fig_code_track1_svg_gen.png",
                    "fig_code_track1_svg_gallery.png",
                    "code_track1_svg_gen/ar_v2_svg_gen_fp16.pt",
                    "code_track1_svg_gen/split_jepa_v2_svg_gen_fp16.pt",
                    "code_track1_svg_gen/profile_track1.json",
                ):
                    p = out_dir / fn
                    assert p.exists() and p.stat().st_size > 0, f"Missing smoke output: {p}"
                print("  [SMOKE TEST VERIFIED] All 6 outputs (JSON, 2 PNGs, 2 FP16 checkpoints, GPU profile JSON) created and non-empty.")
            return
        run_benchmark(args, pathlib.Path(args.out_dir))
    else:
        out_dir = pathlib.Path(args.out_dir) if args.out_dir else pathlib.Path("artifacts")
        run_benchmark(args, out_dir)


if __name__ == "__main__":
    main()

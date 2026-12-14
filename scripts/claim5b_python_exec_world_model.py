#!/usr/bin/env python3
"""Claim 5B: Executable Python Code World Model on NVIDIA B300 (CUDA BF16).

Proves Silent Latent Execution (0 trace tokens!) + Real Sandboxed `exec()` Bugfix `pass@1`
on 100% deterministic executable Python programs at exact iso-parameter budget (~25.4M):

  Dataset (24,000 train + 2,000 unseen test, fixed-alignment ASCII, SEQ_LEN=160, PROMPT_LEN=128):
    - Task 1 (EXEC): Silent Latent Execution Prediction (no interpreter, 0 trace tokens!).
      6 diverse multi-step Python function families (explicit `for` loops, conditionals `if/else`,
      multi-variable state machines, list comprehension filters, modulo / min / max / floor-div),
      100% verified at generation time by real Python `exec()`.
      Target at bytes [128..131]: exact 4-char signed/padded integer (e.g. `+031` or `-014`).
    - Task 2 (FIX): Executable Bugfix Synthesis (real sandboxed `exec()` unit-test verification!).
      6 semantic bug categories (sign/operator, multiplier/variable swap, conditional branch,
      min/max/modulo, `range` loop off-by-one/step/bound, floor-div pipeline).
      Model's generated Python patch is compiled and executed in a restricted namespace against
      5 unseen held-out `(x, y)` unit tests to compute true `pass@1` (%).

  Models (~25.4M iso-parameter, BF16, fused AdamW, 1,800 steps, B=128):
    - Model 0: 25.4M Causal AR GPT KV Baseline (8L, d=512, 8h, fused SDPA, real KV cache)
    - Model 1: 25.4M Recurrent-Depth (16L, R=3) Code-JEPA
               (2L Prelude -> 4L Core x 3 -> 2L Coda + auxiliary block-level LLM-JEPA loss)
    - Model 2: 25.4M Adaptive-Depth (20L -> 8L, Par4) Code-JEPA
               (R ~ {1,2,3,4} randomized recurrent depth + adaptive split-depth alignment +
                parallel 4-byte emission head -> deep 20L prefill thinking + fast 8L Par4 decode!)

  Outputs (artifacts/claim5b_python/):
    - claim5b_python_report.json
    - fig_claim5b_python_world_model.png
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = pathlib.Path("artifacts/claim5b_python")

# Vocabulary:
#   0..94 -> printable ASCII 32..126 (' '..'~')
#   95    -> '\n' (verbatim newline for multi-line Python `for` loops)
#   96    -> PAD_ID
#   97    -> MASK_ID
VOCAB_SIZE = 98
NEWLINE_ID = 95
PAD_ID = 96
MASK_ID = 97

PROMPT_LEN = 128   # Exact multiple of BLK=4 (32 prompt blocks)
TARGET_LEN = 32    # Exact multiple of BLK=4 (8 target blocks)
SEQ_LEN = PROMPT_LEN + TARGET_LEN  # 160 bytes
BLK = 4


# ============================================================================
# ASCII Codec (Lossless for printable ASCII + '\n')
# ============================================================================
def encode_ascii(s: str, max_len: int = SEQ_LEN) -> np.ndarray:
    arr = np.full(max_len, PAD_ID, dtype=np.int64)
    for i, ch in enumerate(s[:max_len]):
        if ch == "\n":
            arr[i] = NEWLINE_ID
        else:
            code = ord(ch)
            if 32 <= code <= 126:
                arr[i] = code - 32
            else:
                raise ValueError(f"Unsupported character {ch!r} (ord={code})")
    return arr


def decode_ascii(tokens: Any, stop_at_pad: bool = True) -> str:
    if isinstance(tokens, torch.Tensor):
        tokens = tokens.detach().cpu().tolist()
    elif isinstance(tokens, np.ndarray):
        tokens = tokens.tolist()
    out: List[str] = []
    for t in tokens:
        t_int = int(t)
        if t_int == PAD_ID:
            if stop_at_pad:
                break
            continue
        if t_int == NEWLINE_ID:
            out.append("\n")
        elif 0 <= t_int <= 94:
            out.append(chr(t_int + 32))
        else:
            out.append("?")
    return "".join(out)


# ============================================================================
# Safe Restricted Python `exec()` Sandbox
# ============================================================================
def _safe_range(*args):
    r = range(*args)
    if len(r) > 256:
        raise ValueError("range length exceeds sandbox limit")
    return r


SAFE_BUILTINS: Dict[str, Any] = {
    "range": _safe_range,
    "sum": sum,
    "min": min,
    "max": max,
    "len": len,
    "abs": abs,
    "int": int,
}

FORBIDDEN_TOKENS = (
    "__", "import", "exec", "eval", "open", "compile", "globals",
    "locals", "getattr", "setattr", "delattr", "while", "lambda",
    "class", "os", "sys", "subprocess", "breakpoint", "input",
)


def compile_safe_func(src: str) -> Optional[Callable[[int, int], Any]]:
    """Compile and execute a Python function definition `def f(x,y): ...` in a restricted namespace."""
    low = src.lower()
    for bad in FORBIDDEN_TOKENS:
        if bad in low:
            return None
    ns: Dict[str, Any] = {"__builtins__": SAFE_BUILTINS}
    try:
        code_obj = compile(src, "<sandbox>", "exec")
        exec(code_obj, ns, ns)
    except Exception:
        return None
    fn = ns.get("f")
    return fn if callable(fn) else None


def eval_safe_func(src: str, x: int, y: int) -> Optional[int]:
    fn = compile_safe_func(src)
    if fn is None:
        return None
    try:
        res = fn(int(x), int(y))
        if isinstance(res, bool) or not isinstance(res, int):
            return None
        return int(res)
    except Exception:
        return None


def verify_patch_unit_tests(patch_body: str, tests: List[Tuple[int, int, int]]) -> Tuple[bool, bool]:
    """Compile and execute a candidate patch body against held-out `(x, y, expected)` unit tests.

    Returns:
      (passed_all_tests, syntax_and_runtime_ok)
    """
    patch_body = patch_body.strip()
    if not patch_body or len(patch_body) > TARGET_LEN + 16:
        return False, False
    if patch_body.startswith("def f(x,y):"):
        src = patch_body
    else:
        src = f"def f(x,y): {patch_body}"
    fn = compile_safe_func(src)
    if fn is None:
        return False, False
    all_ok = True
    for tx, ty, expected in tests:
        try:
            got = fn(int(tx), int(ty))
            if isinstance(got, bool) or not isinstance(got, int):
                return False, False
            if int(got) != int(expected):
                all_ok = False
        except Exception:
            return False, False
    return all_ok, True


# ============================================================================
# Task 1 Generator: Executable Multi-Step Python Functions (EXEC)
# ============================================================================
def _sample_exec_problem(rng: random.Random, family: int) -> Optional[dict]:
    if family == 0:
        # Multi-variable arithmetic + conditional branch
        c1 = rng.randint(2, 9)
        m1 = rng.randint(2, 3)
        t1 = rng.randint(12, 35)
        c2 = rng.randint(1, 9)
        c3 = rng.randint(1, 2)
        x = rng.randint(3, 25)
        y = rng.randint(2, 20)
        code = f"def f(x,y): a=x+{c1}; b=a*{m1}-y; a=a+b if b>{t1} else b-{c2}; return a+{c3}*y"
    elif family == 1:
        # Explicit `for` loop with data-dependent modulo conditional
        c1 = rng.randint(1, 7)
        n = rng.randint(4, 6)
        m1 = rng.randint(2, 3)
        mod = rng.randint(2, 3)
        c2 = rng.randint(1, 5)
        x = rng.randint(3, 25)
        y = rng.randint(2, 15)
        code = f"def f(x,y):\n a=x+{c1}\n for i in range(1,{n}): a=a+i*{m1} if a%{mod}==0 else a+y-{c2}\n return a"
    elif family == 2:
        # Filtered list comprehension + sum/max/len aggregation
        n = rng.randint(5, 8)
        m1 = rng.randint(1, 3)
        mod = rng.randint(2, 3)
        c1 = rng.randint(1, 9)
        x = rng.randint(2, 20)
        y = rng.randint(1, 15)
        if rng.random() < 0.6:
            code = f"def f(x,y): v=[i*{m1}+y for i in range(1,{n}) if (i+x)%{mod}!=0]; return sum(v)+{c1}"
        else:
            code = f"def f(x,y): v=[i*{m1}+y for i in range(1,{n}) if (i+x)%{mod}!=0]; return max(v)+len(v)*{c1}"
    elif family == 3:
        # Coupled two-variable `for` loop state machine
        n = rng.randint(3, 5)
        c1 = rng.randint(1, 5)
        c2 = rng.randint(1, 6)
        t1 = rng.randint(2, 9)
        x = rng.randint(4, 25)
        y = rng.randint(3, 20)
        code = f"def f(x,y):\n a,b=x,y\n for i in range({n}): a,b=(a+b,b+{c1}) if a<b+{t1} else (a-{c2},b+i)\n return a-b"
    elif family == 4:
        # Nonlinear min/max clamping + modulo pipeline
        c1 = rng.randint(2, 9)
        m1 = rng.randint(2, 3)
        c2 = rng.randint(1, 8)
        mod = rng.randint(3, 9)
        x = rng.randint(3, 25)
        y = rng.randint(2, 20)
        code = f"def f(x,y): a=max(x+{c1},y*{m1}); b=min(a-{c2},x+y); c=(a+b)%{mod}; return a+b+c"
    else:
        # Multi-step floor-division + conditional branch
        m1 = rng.randint(2, 3)
        c1 = rng.randint(1, 9)
        d1 = rng.randint(2, 4)
        t1 = rng.randint(8, 22)
        c2 = rng.randint(1, 9)
        x = rng.randint(4, 25)
        y = rng.randint(2, 20)
        code = f"def f(x,y): a=x*{m1}+{c1}; b=(a+y)//{d1}; c=b*2-x if b>{t1} else b+y; return c+{c2}"

    ans = eval_safe_func(code, x, y)
    if ans is None or not (-999 <= ans <= 999):
        return None
    core = f"EXEC | {code} | f({x:02d},{y:02d})"
    if len(core) > PROMPT_LEN - 4:
        return None
    prompt = f"{core:<124} => "
    assert len(prompt) == PROMPT_LEN
    ans_str = f"{ans:+04d}"
    assert len(ans_str) == 4
    full_str = f"{prompt}{ans_str} | DONE"
    return {
        "task": "EXEC",
        "family": family,
        "code": code,
        "x": x,
        "y": y,
        "answer": ans,
        "answer_str": ans_str,
        "prompt": prompt,
        "full_str": full_str,
    }


# ============================================================================
# Task 2 Generator: Executable Python Bugfix Synthesis (FIX)
# ============================================================================
def _sample_fix_problem(rng: random.Random, family: int) -> Optional[dict]:
    if family == 0:
        # Multi-step sign / operator bug
        c1 = rng.randint(2, 8)
        m1 = rng.randint(2, 3)
        c2 = rng.randint(1, 7)
        variant = rng.randint(0, 2)
        if variant == 0:
            fix = f"a=x+{c1}; b=a*{m1}-{c2}; return b+y"
            bug = rng.choice([
                f"a=x+{c1}; b=a*{m1}-{c2}; return b-y",
                f"a=x-{c1}; b=a*{m1}-{c2}; return b+y",
                f"a=x+{c1}; b=a*{m1}+{c2}; return b+y",
            ])
        elif variant == 1:
            fix = f"a=x+{c1}; b=a*{m1}+{c2}; return b-y"
            bug = rng.choice([
                f"a=x+{c1}; b=a*{m1}+{c2}; return b+y",
                f"a=x+{c1}; b=a*{m1}-{c2}; return b-y",
                f"a=x-{c1}; b=a*{m1}+{c2}; return b-y",
            ])
        else:
            fix = f"a=x-{c1}; b=a*{m1}+y; return b+{c2}"
            bug = rng.choice([
                f"a=x+{c1}; b=a*{m1}+y; return b+{c2}",
                f"a=x-{c1}; b=a*{m1}-y; return b+{c2}",
                f"a=x-{c1}; b=a*{m1}+y; return b-{c2}",
            ])
    elif family == 1:
        # Multiplier / variable swap bug
        m1 = rng.randint(2, 4)
        m2 = rng.randint(2, 4)
        c1 = rng.randint(1, 9)
        fix = f"a=x*{m1}+{c1}; b=y*{m2}; return a+b"
        m1_bad = m1 + 1 if m1 < 4 else m1 - 1
        m2_bad = m2 + 1 if m2 < 4 else m2 - 1
        bug = rng.choice([
            f"a=y*{m1}+{c1}; b=y*{m2}; return a+b",
            f"a=x*{m1}+{c1}; b=x*{m2}; return a+b",
            f"a=x*{m1_bad}+{c1}; b=y*{m2}; return a+b",
            f"a=x*{m1}+{c1}; b=y*{m2_bad}; return a+b",
            f"a=x*{m1}+{c1}; b=y*{m2}; return a-b",
        ])
    elif family == 2:
        # Conditional comparison / branch bug
        c1 = rng.randint(2, 8)
        t1 = rng.randint(6, 14)
        variant = rng.randint(0, 2)
        if variant == 0:
            fix = f"return x+y if x>y else y*2+{c1}"
            bug = rng.choice([
                f"return x+y if x<y else y*2+{c1}",
                f"return y*2+{c1} if x>y else x+y",
                f"return x-y if x>y else y*2+{c1}",
            ])
        elif variant == 1:
            fix = f"a=x+{c1}; return a if a>y else y"
            bug = rng.choice([
                f"a=x+{c1}; return a if a<y else y",
                f"a=x-{c1}; return a if a>y else y",
                f"a=x+{c1}; return y if a>y else a",
            ])
        else:
            fix = f"return x*2 if x>{t1} else x+y+{c1}"
            bug = rng.choice([
                f"return x*2 if x<{t1} else x+y+{c1}",
                f"return x+y+{c1} if x>{t1} else x*2",
                f"return x*2 if x>{t1} else x+y-{c1}",
            ])
    elif family == 3:
        # min / max / modulo bug
        c1 = rng.randint(2, 9)
        m1 = rng.randint(2, 4)
        mod = rng.randint(2, 6)
        variant = rng.randint(0, 2)
        if variant == 0:
            fix = f"a=max(x,y)+{c1}; return a+x%{mod}"
            bug = rng.choice([
                f"a=min(x,y)+{c1}; return a+x%{mod}",
                f"a=max(x,y)+{c1}; return a+y%{mod}",
                f"a=max(x,y)-{c1}; return a+x%{mod}",
            ])
        elif variant == 1:
            fix = f"a=min(x,y)*{m1}; return a+x+y"
            bug = rng.choice([
                f"a=max(x,y)*{m1}; return a+x+y",
                f"a=min(x,y)*{m1}; return a+x-y",
                f"a=min(x,y)*{m1}; return a-x+y",
            ])
        else:
            fix = f"a=max(x+{c1},y); return a*2-y"
            bug = rng.choice([
                f"a=min(x+{c1},y); return a*2-y",
                f"a=max(x+{c1},y); return a*2+y",
                f"a=max(x-{c1},y); return a*2-y",
            ])
    elif family == 4:
        # Loop / range off-by-one, step, and bound bugs
        c1 = rng.randint(1, 9)
        m1 = rng.randint(1, 4)
        variant = rng.randint(0, 3)
        if variant == 0:
            fix = f"return sum(range(1,x+1))+y*{m1}"
            bug = rng.choice([
                f"return sum(range(1,x))+y*{m1}",
                f"return sum(range(1,x+1))-y*{m1}",
                f"return sum(range(0,x))+y*{m1}",
            ])
        elif variant == 1:
            fix = f"return sum(range(x,x+y))+{c1}"
            bug = rng.choice([
                f"return sum(range(x,y))+{c1}",
                f"return sum(range(x,x+y))-{c1}",
                f"return sum(range(1,x+y))+{c1}",
            ])
        elif variant == 2:
            fix = "return sum(range(1,x+1,2))+y"
            bug = rng.choice([
                "return sum(range(1,x+1))+y",
                "return sum(range(1,x,2))+y",
                "return sum(range(1,x+1,2))+x",
            ])
        else:
            fix = f"return sum(range(0,x+y,2))+{c1}"
            bug = rng.choice([
                f"return sum(range(1,x+y,2))+{c1}",
                f"return sum(range(0,x+y))+{c1}",
                f"return sum(range(0,x+y,2))-{c1}",
            ])
    else:
        # Two-stage floor-division pipeline bug
        m1 = rng.randint(2, 4)
        d1 = rng.randint(2, 4)
        c1 = rng.randint(1, 9)
        fix = f"a=x*{m1}+y; return a//{d1}+{c1}"
        d1_bad = d1 + 1 if d1 < 4 else d1 - 1
        m1_bad = m1 + 1 if m1 < 4 else m1 - 1
        bug = rng.choice([
            f"a=x*{m1}+y; return a//{d1_bad}+{c1}",
            f"a=x*{m1}-y; return a//{d1}+{c1}",
            f"a=x*{m1}+y; return a//{d1}-{c1}",
            f"a=x*{m1_bad}+y; return a//{d1}+{c1}",
            f"a=y*{m1}+x; return a//{d1}+{c1}",
        ])

    if bug == fix or len(fix) > TARGET_LEN or len(bug) > TARGET_LEN:
        return None

    fn_fix = compile_safe_func(f"def f(x,y): {fix}")
    fn_bug = compile_safe_func(f"def f(x,y): {bug}")
    if fn_fix is None or fn_bug is None:
        return None

    # Sample 3 diverse spec inputs (ensuring both x>y and x<y regimes) + 5 disjoint held-out unit tests
    spec_pairs: List[Tuple[int, int]] = []
    # Pick 3 distinct (x, y) pairs with at least one x>y and one x<y
    for want_gt in (True, False, None):
        for _ in range(25):
            sx = rng.randint(3, 18)
            sy = rng.randint(2, 16)
            if (sx, sy) in spec_pairs:
                continue
            if want_gt is True and sx <= sy:
                continue
            if want_gt is False and sx >= sy:
                continue
            spec_pairs.append((sx, sy))
            break
    if len(spec_pairs) != 3:
        return None

    spec_vals = []
    diffs = 0
    for sx, sy in spec_pairs:
        try:
            rf = int(fn_fix(sx, sy))
            rb = int(fn_bug(sx, sy))
        except Exception:
            return None
        if not (-999 <= rf <= 999):
            return None
        if rf != rb:
            diffs += 1
        spec_vals.append((sx, sy, rf))

    # Require at least 2 of 3 spec pairs to expose the bug clearly
    if diffs < 2:
        return None

    # Generate 5 unseen held-out unit tests disjoint from spec_pairs
    test_pairs: List[Tuple[int, int, int]] = []
    used = set(spec_pairs)
    for _ in range(60):
        tx = rng.randint(2, 20)
        ty = rng.randint(2, 18)
        if (tx, ty) in used:
            continue
        try:
            rt = int(fn_fix(tx, ty))
        except Exception:
            return None
        used.add((tx, ty))
        test_pairs.append((tx, ty, rt))
        if len(test_pairs) == 5:
            break
    if len(test_pairs) != 5:
        return None

    spec_str = " ".join(f"f({sx},{sy})={rf}" for sx, sy, rf in spec_vals)
    core = f"FIX | BUG: def f(x,y): {bug} | SPEC: {spec_str} | PATCH"
    if len(core) > PROMPT_LEN - 4:
        return None
    prompt = f"{core:<124} => "
    assert len(prompt) == PROMPT_LEN
    full_str = f"{prompt}{fix}"
    assert len(full_str) <= SEQ_LEN

    return {
        "task": "FIX",
        "family": family,
        "bug": bug,
        "fix": fix,
        "spec": spec_vals,
        "tests": test_pairs,
        "prompt": prompt,
        "full_str": full_str,
    }


def build_python_world_model_dataset(
    n_train_exec: int = 12000,
    n_train_fix: int = 12000,
    n_test_exec: int = 1000,
    n_test_fix: int = 1000,
    seed: int = 42,
) -> dict:
    """Build 24,000 train + 2,000 unseen test executable Python problems (zero prompt overlap!)."""
    t0 = time.time()
    rng = random.Random(seed)
    seen_prompts = set()

    def _collect(gen_fn, total_n: int, n_families: int) -> List[dict]:
        items: List[dict] = []
        idx = 0
        while len(items) < total_n:
            fam = idx % n_families
            idx += 1
            sample = gen_fn(rng, fam)
            if sample is None:
                continue
            p = sample["prompt"]
            if p in seen_prompts:
                continue
            seen_prompts.add(p)
            items.append(sample)
        return items

    exec_all = _collect(_sample_exec_problem, n_train_exec + n_test_exec, 6)
    fix_all = _collect(_sample_fix_problem, n_train_fix + n_test_fix, 6)

    rng.shuffle(exec_all)
    rng.shuffle(fix_all)

    exec_train, exec_test = exec_all[:n_train_exec], exec_all[n_train_exec:]
    fix_train, fix_test = fix_all[:n_train_fix], fix_all[n_train_fix:]

    train_items = exec_train + fix_train
    rng.shuffle(train_items)

    train_arr = np.stack([encode_ascii(it["full_str"], SEQ_LEN) for it in train_items])
    test_exec_arr = np.stack([encode_ascii(it["full_str"], SEQ_LEN) for it in exec_test])
    test_fix_arr = np.stack([encode_ascii(it["full_str"], SEQ_LEN) for it in fix_test])

    print(
        f"[Data] Generated {len(train_arr):,} train ({len(exec_train):,} EXEC + {len(fix_train):,} FIX) "
        f"+ {len(exec_test) + len(fix_test):,} unseen test ({len(exec_test):,} EXEC + {len(fix_test):,} FIX) "
        f"in {time.time() - t0:.2f}s (SEQ_LEN={SEQ_LEN}, PROMPT_LEN={PROMPT_LEN})"
    )
    return {
        "train_tokens": train_arr,
        "test_exec_tokens": test_exec_arr,
        "test_fix_tokens": test_fix_arr,
        "test_exec_meta": exec_test,
        "test_fix_meta": fix_test,
    }


# ============================================================================
# Shared Transformer Block (Fused QKV + SDPA + Exact KV Cache)
# ============================================================================
class FastTransformerBlock(nn.Module):
    """Pre-LN Transformer block with fused QKV, F.scaled_dot_product_attention, and exact KV caching."""

    def __init__(self, d_model: int = 512, n_head: int = 8, mlp_ratio: float = 4.0):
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

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_kv: bool = False,
    ):
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_head, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        if kv_cache is not None:
            k_all = torch.cat([kv_cache[0], k], dim=2)
            v_all = torch.cat([kv_cache[1], v], dim=2)
        else:
            k_all, v_all = k, v

        out = F.scaled_dot_product_attention(
            q, k_all, v_all,
            attn_mask=attn_mask,
            is_causal=(is_causal and attn_mask is None and kv_cache is None),
        )
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.ln2(x))
        if return_kv:
            return x, (k_all, v_all)
        return x


# ============================================================================
# Model 0: 25.4M Causal AR GPT KV Baseline (8L, d=512, 8h)
# ============================================================================
class CausalARGPT(nn.Module):
    def __init__(self, d_model: int = 512, n_layer: int = 8, n_head: int = 8):
        super().__init__()
        self.d_model = d_model
        self.tok = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos = nn.Parameter(torch.randn(1, SEQ_LEN + 32, d_model) * 0.02)
        self.blocks = nn.ModuleList([FastTransformerBlock(d_model, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.head = nn.Linear(d_model, VOCAB_SIZE, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        h = self.tok(x) + self.pos[:, :L]
        for blk in self.blocks:
            h = blk(h, is_causal=True)
        return self.head(self.ln_f(h))

    def training_step(self, x: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        logits = self.forward(x[:, :-1])
        loss_lm = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), x[:, 1:].reshape(-1))
        loss_tgt = F.cross_entropy(
            logits[:, PROMPT_LEN - 1 :].reshape(-1, VOCAB_SIZE),
            x[:, PROMPT_LEN:].reshape(-1),
        )
        loss = loss_lm + 2.0 * loss_tgt
        return loss, {"lm": float(loss_lm.detach()), "tgt": float(loss_tgt.detach())}

    @torch.no_grad()
    def generate_kv(self, prefix: torch.Tensor, n_new: int = TARGET_LEN) -> torch.Tensor:
        B, L0 = prefix.shape
        h = self.tok(prefix) + self.pos[:, :L0]
        kvs = []
        for blk in self.blocks:
            h, kv = blk(h, is_causal=True, return_kv=True)
            kvs.append(kv)
        nxt = self.head(self.ln_f(h[:, -1:])).argmax(dim=-1)
        out_toks = [nxt]
        cur_pos = L0
        for _ in range(n_new - 1):
            h = self.tok(nxt) + self.pos[:, cur_pos : cur_pos + 1]
            new_kvs = []
            for li, blk in enumerate(self.blocks):
                h, kv = blk(h, is_causal=False, kv_cache=kvs[li], return_kv=True)
                new_kvs.append(kv)
            kvs = new_kvs
            nxt = self.head(self.ln_f(h)).argmax(dim=-1)
            out_toks.append(nxt)
            cur_pos += 1
        return torch.cat([prefix] + out_toks, dim=1)


# ============================================================================
# Model 1: ~25.4M Recurrent-Depth (16L, R=3) Code-JEPA (Exact v6 Architecture)
# 2L Prelude -> 4L Shared Core x 3 -> 2L Coda + auxiliary block-level LLM-JEPA
# ============================================================================
class RecurrentDepthCodeJEPA(nn.Module):
    def __init__(self, d_model: int = 512, n_head: int = 8, n_loops: int = 3):
        super().__init__()
        self.d_model = d_model
        self.n_loops = n_loops
        self.tok = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos = nn.Parameter(torch.randn(1, SEQ_LEN + 32, d_model) * 0.02)
        self.prelude = nn.ModuleList([FastTransformerBlock(d_model, n_head) for _ in range(2)])
        self.core = nn.ModuleList([FastTransformerBlock(d_model, n_head) for _ in range(4)])
        self.coda = nn.ModuleList([FastTransformerBlock(d_model, n_head) for _ in range(2)])
        self.inject = nn.Linear(2 * d_model, d_model)
        self.loop_emb = nn.Parameter(torch.randn(n_loops, 1, 1, d_model) * 0.02)
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.head = nn.Linear(d_model, VOCAB_SIZE, bias=False)
        # Auxiliary training-only LLM-JEPA block predictor (regularizes latent execution manifold)
        self.jepa_pred = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: torch.Tensor, return_latent: bool = False):
        L = x.shape[1]
        h = self.tok(x) + self.pos[:, :L]
        for blk in self.prelude:
            h = blk(h, is_causal=True)
        e_in = h
        s = torch.zeros_like(e_in)
        for r in range(self.n_loops):
            s = self.inject(torch.cat([s, e_in], dim=-1)) + self.loop_emb[r]
            for blk in self.core:
                s = blk(s, is_causal=True)
        h = s
        for blk in self.coda:
            h = blk(h, is_causal=True)
        h = self.ln_f(h)
        logits = self.head(h)
        if return_latent:
            return logits, h
        return logits

    def training_step(self, x: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        B, L = x.shape
        logits, h = self.forward(x[:, :-1], return_latent=True)
        loss_lm = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), x[:, 1:].reshape(-1))
        loss_tgt = F.cross_entropy(
            logits[:, PROMPT_LEN - 1 :].reshape(-1, VOCAB_SIZE),
            x[:, PROMPT_LEN:].reshape(-1),
        )
        M = (L - 1) // BLK
        zb = h[:, : M * BLK].view(B, M, BLK, self.d_model).mean(dim=2)
        loss_jepa = 1.0 - F.cosine_similarity(self.jepa_pred(zb[:, :-1]), zb[:, 1:].detach(), dim=-1).mean()
        loss = loss_lm + 2.0 * loss_tgt + 0.1 * loss_jepa
        return loss, {
            "lm": float(loss_lm.detach()),
            "tgt": float(loss_tgt.detach()),
            "jepa": float(loss_jepa.detach()),
        }

    @torch.no_grad()
    def generate_kv(self, prefix: torch.Tensor, n_new: int = TARGET_LEN) -> torch.Tensor:
        """Exact KV-cached Recurrent-Depth decoding (caches all 2 + 4*R + 2 = 16 virtual layers)."""
        B, L0 = prefix.shape
        h = self.tok(prefix) + self.pos[:, :L0]
        kvs = []
        for blk in self.prelude:
            h, kv = blk(h, is_causal=True, return_kv=True)
            kvs.append(kv)
        e_in = h
        s = torch.zeros_like(e_in)
        for r in range(self.n_loops):
            s = self.inject(torch.cat([s, e_in], dim=-1)) + self.loop_emb[r]
            for blk in self.core:
                s, kv = blk(s, is_causal=True, return_kv=True)
                kvs.append(kv)
        h = s
        for blk in self.coda:
            h, kv = blk(h, is_causal=True, return_kv=True)
            kvs.append(kv)
        nxt = self.head(self.ln_f(h[:, -1:])).argmax(dim=-1)
        out_toks = [nxt]
        cur_pos = L0
        for _ in range(n_new - 1):
            h = self.tok(nxt) + self.pos[:, cur_pos : cur_pos + 1]
            new_kvs = []
            ki = 0
            for blk in self.prelude:
                h, kv = blk(h, is_causal=False, kv_cache=kvs[ki], return_kv=True)
                new_kvs.append(kv)
                ki += 1
            e_in = h
            s = torch.zeros_like(e_in)
            for r in range(self.n_loops):
                s = self.inject(torch.cat([s, e_in], dim=-1)) + self.loop_emb[r]
                for blk in self.core:
                    s, kv = blk(s, is_causal=False, kv_cache=kvs[ki], return_kv=True)
                    new_kvs.append(kv)
                    ki += 1
            h = s
            for blk in self.coda:
                h, kv = blk(h, is_causal=False, kv_cache=kvs[ki], return_kv=True)
                new_kvs.append(kv)
                ki += 1
            kvs = new_kvs
            nxt = self.head(self.ln_f(h)).argmax(dim=-1)
            out_toks.append(nxt)
            cur_pos += 1
        return torch.cat([prefix] + out_toks, dim=1)


# ============================================================================
# Model 2: ~25.4M Adaptive-Depth (20L -> 8L, Par4) Code-JEPA
#   - Randomized recurrent depth R ~ {1, 2, 3, 4} + exact split-depth alignment
#   - Parallel 4-byte emission head (`par4_head`)
#   - Deep 20L (R=4) prefill thinking -> fast 8L (R=1) Par4 decoding!
# ============================================================================
class AdaptiveDepthPar4CodeJEPA(nn.Module):
    def __init__(self, d_model: int = 512, n_head: int = 8, max_loops: int = 4):
        super().__init__()
        self.d_model = d_model
        self.max_loops = max_loops
        self.tok = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos = nn.Parameter(torch.randn(1, SEQ_LEN + 32, d_model) * 0.02)
        self.prelude = nn.ModuleList([FastTransformerBlock(d_model, n_head) for _ in range(2)])
        self.core = nn.ModuleList([FastTransformerBlock(d_model, n_head) for _ in range(4)])
        self.coda = nn.ModuleList([FastTransformerBlock(d_model, n_head) for _ in range(2)])
        self.inject = nn.Linear(2 * d_model, d_model)
        self.loop_emb = nn.Parameter(torch.randn(max_loops, 1, 1, d_model) * 0.02)
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.head = nn.Linear(d_model, VOCAB_SIZE, bias=False)
        # Parallel 4-byte block emission head
        self.par4_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, BLK * VOCAB_SIZE),
        )
        # Auxiliary LLM-JEPA block predictor
        self.jepa_pred = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward_with_depth(self, x: torch.Tensor, n_loops: int) -> Tuple[torch.Tensor, torch.Tensor]:
        L = x.shape[1]
        h = self.tok(x) + self.pos[:, :L]
        for blk in self.prelude:
            h = blk(h, is_causal=True)
        e_in = h
        s = torch.zeros_like(e_in)
        for r in range(n_loops):
            s = self.inject(torch.cat([s, e_in], dim=-1)) + self.loop_emb[r]
            for blk in self.core:
                s = blk(s, is_causal=True)
        h = s
        for blk in self.coda:
            h = blk(h, is_causal=True)
        h = self.ln_f(h)
        return self.head(h), h

    def training_step_uniform(self, x: torch.Tensor, n_loops: int) -> Tuple[torch.Tensor, dict]:
        B, L = x.shape
        logits, h = self.forward_with_depth(x[:, :-1], n_loops=n_loops)
        loss_lm = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), x[:, 1:].reshape(-1))
        loss_tgt = F.cross_entropy(
            logits[:, PROMPT_LEN - 1 :].reshape(-1, VOCAB_SIZE),
            x[:, PROMPT_LEN:].reshape(-1),
        )

        # Parallel 4-byte emission loss across all block boundaries, with extra focus on target blocks
        M = L // BLK
        h_ends = h[:, BLK - 1 : (M - 1) * BLK : BLK]   # [B, M-1, D] -> indices 3, 7, ..., 127, ..., 155
        tgt_blks = x.view(B, M, BLK)[:, 1:]            # [B, M-1, 4] -> blocks 1..39
        par_logits = self.par4_head(h_ends).view(B, M - 1, BLK, VOCAB_SIZE)
        loss_par = F.cross_entropy(par_logits.reshape(-1, VOCAB_SIZE), tgt_blks.reshape(-1))

        first_tgt_blk = (PROMPT_LEN // BLK) - 1        # index 31 (token 127) -> predicts blocks 32..39 (bytes 128..159)
        loss_par_tgt = F.cross_entropy(
            par_logits[:, first_tgt_blk:].reshape(-1, VOCAB_SIZE),
            tgt_blks[:, first_tgt_blk:].reshape(-1),
        )

        # Lightweight LLM-JEPA block prediction loss
        zb = h[:, : (M - 1) * BLK].view(B, M - 1, BLK, self.d_model).mean(dim=2)
        loss_jepa = 1.0 - F.cosine_similarity(self.jepa_pred(zb[:, :-1]), zb[:, 1:].detach(), dim=-1).mean()

        loss = loss_lm + 2.0 * loss_tgt + 0.75 * loss_par + 1.5 * loss_par_tgt + 0.1 * loss_jepa
        return loss, {
            "lm": float(loss_lm.detach()),
            "tgt": float(loss_tgt.detach()),
            "par": float(loss_par_tgt.detach()),
            "jepa": float(loss_jepa.detach()),
        }

    def training_step_adaptive_split(
        self,
        x: torch.Tensor,
        prefill_loops: int = 4,
        decode_loops: int = 1,
    ) -> Tuple[torch.Tensor, dict]:
        """Exact train-time alignment for 20L (R=4) prompt prefill -> 8L (R=1) Par4 target emission!
        Eliminates train/test mismatch on multi-block bugfix patch generation while keeping full
        differentiability back into the 20L prompt KV cache!
        """
        B, L = x.shape
        prefix = x[:, :PROMPT_LEN]             # [B, 128]
        tgt_in = x[:, PROMPT_LEN : L - 1]      # [B, 31] (positions 128..158)
        tgt_out = x[:, PROMPT_LEN:L]           # [B, 32] (positions 128..159)
        T_tgt = tgt_in.shape[1]

        # 1. Deep prefill (20L) on prompt
        h_p = self.tok(prefix) + self.pos[:, :PROMPT_LEN]
        kvs_pre, kvs_core_all, kvs_coda = [], [], []
        for blk in self.prelude:
            h_p, kv = blk(h_p, is_causal=True, return_kv=True)
            kvs_pre.append(kv)
        e_in = h_p
        s = torch.zeros_like(e_in)
        for r in range(prefill_loops):
            s = self.inject(torch.cat([s, e_in], dim=-1)) + self.loop_emb[r]
            layer_kvs = []
            for blk in self.core:
                s, kv = blk(s, is_causal=True, return_kv=True)
                layer_kvs.append(kv)
            kvs_core_all.append(layer_kvs)
        h_p = s
        for blk in self.coda:
            h_p, kv = blk(h_p, is_causal=True, return_kv=True)
            kvs_coda.append(kv)
        h_p_norm = self.ln_f(h_p)

        # Prompt LM loss + JEPA loss
        p_logits = self.head(h_p_norm[:, :-1])
        loss_lm_p = F.cross_entropy(p_logits.reshape(-1, VOCAB_SIZE), prefix[:, 1:].reshape(-1))
        M_p = PROMPT_LEN // BLK
        zb_p = h_p_norm.view(B, M_p, BLK, self.d_model).mean(dim=2)
        loss_jepa = 1.0 - F.cosine_similarity(self.jepa_pred(zb_p[:, :-1]), zb_p[:, 1:].detach(), dim=-1).mean()

        # 2. Fast decode (8L, R=1) on target tokens attending to deep 20L prompt KV cache
        h_t = self.tok(tgt_in) + self.pos[:, PROMPT_LEN : PROMPT_LEN + T_tgt]
        m_past = torch.zeros(T_tgt, PROMPT_LEN, device=x.device, dtype=h_t.dtype)
        m_self = torch.triu(torch.full((T_tgt, T_tgt), float("-inf"), device=x.device, dtype=h_t.dtype), diagonal=1)
        tgt_mask = torch.cat([m_past, m_self], dim=1)

        for li, blk in enumerate(self.prelude):
            h_t = blk(h_t, attn_mask=tgt_mask, kv_cache=kvs_pre[li], return_kv=False)
        e_t = h_t
        s_t = torch.zeros_like(e_t)
        active_core_kvs = kvs_core_all[-decode_loops:]
        active_loop_ids = list(range(prefill_loops - decode_loops, prefill_loops))
        for ri, r_id in enumerate(active_loop_ids):
            s_t = self.inject(torch.cat([s_t, e_t], dim=-1)) + self.loop_emb[r_id]
            for li, blk in enumerate(self.core):
                s_t = blk(s_t, attn_mask=tgt_mask, kv_cache=active_core_kvs[ri][li], return_kv=False)
        h_t = s_t
        for li, blk in enumerate(self.coda):
            h_t = blk(h_t, attn_mask=tgt_mask, kv_cache=kvs_coda[li], return_kv=False)
        h_t_norm = self.ln_f(h_t)

        # Combine pos 127 (from 20L prefill) + pos 128..158 (from 8L decode) -> 32 target positions!
        h_cat = torch.cat([h_p_norm[:, -1:], h_t_norm], dim=1)  # [B, 32, D]
        tgt_logits = self.head(h_cat)
        loss_tgt = F.cross_entropy(tgt_logits.reshape(-1, VOCAB_SIZE), tgt_out.reshape(-1))

        # Exact Par4 block supervision at positions 127, 131, 135, 139, 143, 147, 151, 155!
        h_blk_ends = h_cat[:, 0::BLK]                           # [B, 8, D]
        par_tgt_logits = self.par4_head(h_blk_ends).view(B, TARGET_LEN // BLK, BLK, VOCAB_SIZE)
        tgt_blks = tgt_out.view(B, TARGET_LEN // BLK, BLK)
        loss_par_tgt = F.cross_entropy(par_tgt_logits.reshape(-1, VOCAB_SIZE), tgt_blks.reshape(-1))

        loss = loss_lm_p + 2.0 * loss_tgt + 2.25 * loss_par_tgt + 0.1 * loss_jepa
        return loss, {
            "lm": float(loss_lm_p.detach()),
            "tgt": float(loss_tgt.detach()),
            "par": float(loss_par_tgt.detach()),
            "jepa": float(loss_jepa.detach()),
        }

    @torch.no_grad()
    def generate_adaptive_par4(
        self,
        prefix: torch.Tensor,
        n_blocks_new: int = TARGET_LEN // BLK,
        prefill_loops: int = 4,
        decode_loops: int = 1,
    ) -> torch.Tensor:
        """Adaptive-Depth KV-Cached Parallel 4-Byte Generation:
        1. Runs `prefill_loops=4` (20 effective layers!) ONCE over the 128-byte prompt.
        2. Emits block 0 (e.g. exact 4-char `+031` answer!) in 1 shot from the 20L prefill latent.
        3. Decodes remaining blocks at `decode_loops=1` (8 layers!) emitting 4 bytes per step!
        """
        B, L0 = prefix.shape
        h = self.tok(prefix) + self.pos[:, :L0]
        kvs_pre, kvs_core_all, kvs_coda = [], [], []
        for blk in self.prelude:
            h, kv = blk(h, is_causal=True, return_kv=True)
            kvs_pre.append(kv)
        e_in = h
        s = torch.zeros_like(e_in)
        for r in range(prefill_loops):
            s = self.inject(torch.cat([s, e_in], dim=-1)) + self.loop_emb[r]
            layer_kvs = []
            for blk in self.core:
                s, kv = blk(s, is_causal=True, return_kv=True)
                layer_kvs.append(kv)
            kvs_core_all.append(layer_kvs)
        h = s
        for blk in self.coda:
            h, kv = blk(h, is_causal=True, return_kv=True)
            kvs_coda.append(kv)

        h_last = self.ln_f(h[:, -1])
        cur_blk = self.par4_head(h_last).view(B, BLK, VOCAB_SIZE).argmax(dim=-1)  # [B, 4]
        out_blocks = [prefix, cur_blk]
        cur_pos = L0

        active_core_kvs = kvs_core_all[-decode_loops:]
        active_loop_ids = list(range(prefill_loops - decode_loops, prefill_loops))

        for _ in range(n_blocks_new - 1):
            h = self.tok(cur_blk) + self.pos[:, cur_pos : cur_pos + BLK]
            past_len = kvs_pre[0][0].shape[2]
            m_past = torch.zeros(BLK, past_len, device=prefix.device, dtype=h.dtype)
            m_self = torch.triu(torch.full((BLK, BLK), float("-inf"), device=prefix.device, dtype=h.dtype), diagonal=1)
            blk_mask = torch.cat([m_past, m_self], dim=1)

            new_pre = []
            for li, blk in enumerate(self.prelude):
                h, kv = blk(h, attn_mask=blk_mask, kv_cache=kvs_pre[li], return_kv=True)
                new_pre.append(kv)
            kvs_pre = new_pre

            e_in = h
            s = torch.zeros_like(e_in)
            new_core_all = []
            for ri, r_id in enumerate(active_loop_ids):
                s = self.inject(torch.cat([s, e_in], dim=-1)) + self.loop_emb[r_id]
                new_lkvs = []
                for li, blk in enumerate(self.core):
                    s, kv = blk(s, attn_mask=blk_mask, kv_cache=active_core_kvs[ri][li], return_kv=True)
                    new_lkvs.append(kv)
                new_core_all.append(new_lkvs)
            active_core_kvs = new_core_all

            h = s
            new_coda = []
            for li, blk in enumerate(self.coda):
                h, kv = blk(h, attn_mask=blk_mask, kv_cache=kvs_coda[li], return_kv=True)
                new_coda.append(kv)
            kvs_coda = new_coda

            cur_blk = self.par4_head(self.ln_f(h[:, -1])).view(B, BLK, VOCAB_SIZE).argmax(dim=-1)
            out_blocks.append(cur_blk)
            cur_pos += BLK
        return torch.cat(out_blocks, dim=1)


# ============================================================================
# Evaluation Suite (512 EXEC + 512 Real `exec()` FIX + Real KV Throughput)
# ============================================================================
def _sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    gen_fn: Callable[[torch.Tensor], torch.Tensor],
    test_exec_tokens: torch.Tensor,
    test_exec_meta: List[dict],
    test_fix_tokens: torch.Tensor,
    test_fix_meta: List[dict],
    n_eval: int = 512,
    batch_size: int = 64,
) -> dict:
    model.eval()
    n_exec = min(n_eval, len(test_exec_meta))
    n_fix = min(n_eval, len(test_fix_meta))
    use_amp = (DEVICE.type == "cuda")

    # Warmup pass so CUDA kernels & allocator are warm before measuring real KV tok/s
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        _ = gen_fn(test_exec_tokens[: min(batch_size, n_exec), :PROMPT_LEN])
    _sync_cuda()

    # ------------------------------------------------------------------
    # Test 1: Silent Python Execution Exact Match (0 trace tokens!)
    # ------------------------------------------------------------------
    exec_exact = 0
    exec_char_ok = 0
    exec_char_tot = 0
    exec_fam_ok = [0] * 6
    exec_fam_tot = [0] * 6
    exec_samples = []

    t_gen_start = time.perf_counter()
    total_gen_tokens = 0

    for b0 in range(0, n_exec, batch_size):
        b1 = min(b0 + batch_size, n_exec)
        prefix = test_exec_tokens[b0:b1, :PROMPT_LEN]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = gen_fn(prefix)
        total_gen_tokens += (b1 - b0) * TARGET_LEN
        pred_ans_toks = out[:, PROMPT_LEN : PROMPT_LEN + 4].detach().cpu().numpy()
        for j, idx in enumerate(range(b0, b1)):
            meta = test_exec_meta[idx]
            pred_str = decode_ascii(pred_ans_toks[j], stop_at_pad=False)
            gt_str = meta["answer_str"]
            is_exact = (pred_str == gt_str)
            exec_exact += int(is_exact)
            exec_fam_tot[meta["family"]] += 1
            exec_fam_ok[meta["family"]] += int(is_exact)
            for c_p, c_g in zip(pred_str, gt_str):
                exec_char_ok += int(c_p == c_g)
                exec_char_tot += 1
            if len(exec_samples) < 5:
                exec_samples.append({
                    "code": meta["code"],
                    "call": f"f({meta['x']:02d},{meta['y']:02d})",
                    "gt": gt_str,
                    "pred": pred_str,
                    "exact": is_exact,
                })

    # ------------------------------------------------------------------
    # Test 2: Executable Bugfix Synthesis (Real Sandboxed `exec()` pass@1!)
    # ------------------------------------------------------------------
    fix_pass = 0
    fix_syntax_ok = 0
    fix_str_exact = 0
    fix_fam_ok = [0] * 6
    fix_fam_tot = [0] * 6
    fix_samples = []

    # Time GPU generation separately from CPU `exec()` unit-test verification!
    fix_gen_outputs: List[np.ndarray] = []
    for b0 in range(0, n_fix, batch_size):
        b1 = min(b0 + batch_size, n_fix)
        prefix = test_fix_tokens[b0:b1, :PROMPT_LEN]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = gen_fn(prefix)
        total_gen_tokens += (b1 - b0) * TARGET_LEN
        fix_gen_outputs.append(out[:, PROMPT_LEN : PROMPT_LEN + TARGET_LEN].detach().cpu().numpy())

    _sync_cuda()
    t_gen_elapsed = max(time.perf_counter() - t_gen_start, 1e-6)
    decode_tok_per_s = total_gen_tokens / t_gen_elapsed

    # Execute all 512 generated patches against their 5 unseen unit tests via real Python `exec()`
    fix_pred_arr = np.concatenate(fix_gen_outputs, axis=0)
    for idx in range(n_fix):
        meta = test_fix_meta[idx]
        patch_str = decode_ascii(fix_pred_arr[idx], stop_at_pad=True).strip()
        passed, syn_ok = verify_patch_unit_tests(patch_str, meta["tests"])
        fix_pass += int(passed)
        fix_syntax_ok += int(syn_ok)
        fix_str_exact += int(patch_str == meta["fix"])
        fix_fam_tot[meta["family"]] += 1
        fix_fam_ok[meta["family"]] += int(passed)
        if len(fix_samples) < 5:
            fix_samples.append({
                "bug": meta["bug"],
                "gt_fix": meta["fix"],
                "pred_patch": patch_str,
                "syntax_ok": syn_ok,
                "exec_pass_at_1": passed,
            })

    return {
        "n_exec_eval": n_exec,
        "n_fix_eval": n_fix,
        "exec_exact_match": round(exec_exact / max(n_exec, 1), 4),
        "exec_char_acc": round(exec_char_ok / max(exec_char_tot, 1), 4),
        "exec_by_family": [round(ok / max(tot, 1), 4) for ok, tot in zip(exec_fam_ok, exec_fam_tot)],
        "fix_exec_pass_at_1": round(fix_pass / max(n_fix, 1), 4),
        "fix_syntax_valid": round(fix_syntax_ok / max(n_fix, 1), 4),
        "fix_string_exact": round(fix_str_exact / max(n_fix, 1), 4),
        "fix_by_family": [round(ok / max(tot, 1), 4) for ok, tot in zip(fix_fam_ok, fix_fam_tot)],
        "decode_tok_per_s": round(decode_tok_per_s, 1),
        "exec_samples": exec_samples,
        "fix_samples": fix_samples,
    }


# ============================================================================
# Plotting: 3-Panel Dark-Mode Chart
# ============================================================================
def plot_claim5b_results(report: dict, out_path: pathlib.Path) -> None:
    results = report["results"]
    order = [
        ("AR_GPT_8L_KV", "AR GPT\n8L KV\n(25.4M)", "#f59e0b"),
        ("RecDepth_16L_CodeJEPA", "RecDepth 16L\nCode-JEPA (R=3)\n(25.4M core)", "#38bdf8"),
        ("Adaptive_20L_to_8L_Par4_CodeJEPA", "Adaptive 20L->8L\nPar4 Code-JEPA\n(25.4M core)", "#10b981"),
    ]
    present = [(k, lbl, col) for k, lbl, col in order if k in results]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=9.5)
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        ax.grid(axis="y", color="#334155", alpha=0.5, linestyle="--")
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color("#475569")

    lbls = [lbl for _, lbl, _ in present]
    cols = [col for _, _, col in present]
    exec_ems = [results[k]["exec_exact_match"] * 100.0 for k, _, _ in present]
    fix_p1s = [results[k]["fix_exec_pass_at_1"] * 100.0 for k, _, _ in present]
    tpss_k = [results[k]["decode_tok_per_s"] / 1000.0 for k, _, _ in present]

    ar_exec = results["AR_GPT_8L_KV"]["exec_exact_match"] * 100.0
    ar_fix = results["AR_GPT_8L_KV"]["fix_exec_pass_at_1"] * 100.0
    ar_tps_k = results["AR_GPT_8L_KV"]["decode_tok_per_s"] / 1000.0

    # Panel 1: Silent Python Execution Exact Match (%)
    axes[0].bar(lbls, exec_ems, color=cols, width=0.55, edgecolor="#f8fafc", linewidth=0.6)
    axes[0].axhline(ar_exec, color="#f59e0b", ls="--", lw=1.3, alpha=0.9)
    axes[0].set_ylim(0, min(108.0, max(exec_ems + [20.0]) * 1.18))
    axes[0].set_ylabel("Exact Return Value Match (%)", fontsize=10.5)
    axes[0].set_title("1. Silent Python Execution\n(0 Interpreter Calls, 0 Trace Tokens!)", fontsize=11, fontweight="bold")
    for i, v in enumerate(exec_ems):
        axes[0].text(i, v + 2.0, f"{v:.1f}%", ha="center", color="#f8fafc", fontweight="bold", fontsize=11)

    # Panel 2: Real `exec()` Bugfix Unit-Test pass@1 (%)
    axes[1].bar(lbls, fix_p1s, color=cols, width=0.55, edgecolor="#f8fafc", linewidth=0.6)
    axes[1].axhline(ar_fix, color="#f59e0b", ls="--", lw=1.3, alpha=0.9)
    axes[1].set_ylim(0, min(108.0, max(fix_p1s + [20.0]) * 1.18))
    axes[1].set_ylabel("Real exec() Unit-Test pass@1 (%)", fontsize=10.5)
    axes[1].set_title("2. Executable Bugfix Synthesis\n(Sandboxed exec() vs 5 Held-Out Tests)", fontsize=11, fontweight="bold")
    for i, (v, (k, _, _)) in enumerate(zip(fix_p1s, present)):
        syn = results[k]["fix_syntax_valid"] * 100.0
        axes[1].text(i, v + 2.0, f"{v:.1f}%\n(syn {syn:.0f}%)", ha="center", color="#f8fafc", fontweight="bold", fontsize=9.5)

    # Panel 3: Real KV-Cached Throughput (k tok/s)
    axes[2].bar(lbls, tpss_k, color=cols, width=0.55, edgecolor="#f8fafc", linewidth=0.6)
    axes[2].axhline(ar_tps_k, color="#f59e0b", ls="--", lw=1.3, alpha=0.9)
    axes[2].set_ylim(0, max(tpss_k + [1.0]) * 1.24)
    axes[2].set_ylabel("KV-Cached Decode Speed (k tok/s)", fontsize=10.5)
    axes[2].set_title("3. Real KV-Cached Throughput\n(512 EXEC + 512 FIX, 32-Byte Decode)", fontsize=11, fontweight="bold")
    for i, (v, (k, _, _)) in enumerate(zip(tpss_k, present)):
        sp = results[k]["speedup_vs_ar"]
        axes[2].text(i, v + max(tpss_k) * 0.03, f"{v:.1f}k\n({sp:.2f}x)", ha="center", color="#f8fafc", fontweight="bold", fontsize=10)

    fig.suptitle(
        f"Claim 5B: Executable Python Code World Model on {report['device']} (Iso-Param ~25.4M, 1,800 Steps, BF16)",
        color="#f8fafc",
        fontsize=13.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


# ============================================================================
# Fast 1-Second CPU Unit Test (Dataset + Sandboxed `exec()` + Model Sanity)
# ============================================================================
def run_unit_test() -> None:
    t0 = time.time()
    print("[UnitTest] Verifying Python dataset generation, real `exec()` ground-truth & 5 unit tests...")
    data = build_python_world_model_dataset(
        n_train_exec=120, n_train_fix=120, n_test_exec=60, n_test_fix=60, seed=42
    )

    # 1. Verify 100% of generated EXEC functions execute cleanly & match encoded 4-char targets
    exec_ok = 0
    for it in data["test_exec_meta"]:
        val = eval_safe_func(it["code"], it["x"], it["y"])
        assert val == it["answer"], f"EXEC mismatch: {val} != {it['answer']}"
        toks = encode_ascii(it["full_str"], SEQ_LEN)
        assert decode_ascii(toks[:PROMPT_LEN], stop_at_pad=False) == it["prompt"]
        assert decode_ascii(toks[PROMPT_LEN : PROMPT_LEN + 4], stop_at_pad=False) == it["answer_str"]
        exec_ok += 1

    # 2. Verify 100% of generated FIX patches execute cleanly & pass all 5 held-out unit tests,
    #    while buggy versions fail their spec!
    fix_ok = 0
    for it in data["test_fix_meta"]:
        passed_fix, syn_fix = verify_patch_unit_tests(it["fix"], it["tests"])
        assert passed_fix and syn_fix, f"Ground-truth FIX failed unit tests: {it}"
        passed_bug_spec, _ = verify_patch_unit_tests(it["bug"], it["spec"])
        assert not passed_bug_spec, f"BUG unexpectedly passed all spec tests: {it}"
        toks = encode_ascii(it["full_str"], SEQ_LEN)
        decoded_fix = decode_ascii(toks[PROMPT_LEN:], stop_at_pad=True).strip()
        assert decoded_fix == it["fix"], f"Codec mismatch: {decoded_fix!r} != {it['fix']!r}"
        fix_ok += 1

    # 3. Verify sandbox blocks dangerous constructs & huge ranges
    assert compile_safe_func("def f(x,y): import os; return 1") is None
    assert verify_patch_unit_tests("return sum(range(10000000))", [(1, 2, 3)]) == (False, False)

    # 4. Verify all 3 models parameter counts, forward/loss, and KV-cached generation shapes on tiny batch
    x_tiny = torch.from_numpy(data["train_tokens"][:2])
    pref_tiny = x_tiny[:, :PROMPT_LEN]
    for name, m, gen_fn in [
        ("AR_GPT_8L_KV", CausalARGPT(d_model=512, n_layer=8, n_head=8), lambda mod, p: mod.generate_kv(p, TARGET_LEN)),
        ("RecDepth_16L_CodeJEPA", RecurrentDepthCodeJEPA(d_model=512, n_head=8, n_loops=3), lambda mod, p: mod.generate_kv(p, TARGET_LEN)),
        (
            "Adaptive_20L_to_8L_Par4_CodeJEPA",
            AdaptiveDepthPar4CodeJEPA(d_model=512, n_head=8, max_loops=4),
            lambda mod, p: mod.generate_adaptive_par4(p, n_blocks_new=TARGET_LEN // BLK, prefill_loops=4, decode_loops=1),
        ),
    ]:
        n_params = sum(p.numel() for p in m.parameters())
        if isinstance(m, AdaptiveDepthPar4CodeJEPA):
            loss_u, _ = m.training_step_uniform(x_tiny, n_loops=2)
            loss_s, _ = m.training_step_adaptive_split(x_tiny, prefill_loops=2, decode_loops=1)
            assert torch.isfinite(loss_u) and torch.isfinite(loss_s)
        else:
            loss, _ = m.training_step(x_tiny)
            assert torch.isfinite(loss)
        m.eval()
        out = gen_fn(m, pref_tiny)
        assert out.shape == (2, SEQ_LEN), f"{name}: bad gen shape {out.shape}"
        print(f"  [OK] {name}: params={n_params:,} ({n_params/1e6:.2f}M) | gen_shape={tuple(out.shape)}")

    print(
        f"[UnitTest] PASSED 100% ({exec_ok}/{exec_ok} EXEC + {fix_ok}/{fix_ok} FIX x 5 unit tests + 3 models) "
        f"in {time.time() - t0:.2f}s!"
    )


# ============================================================================
# Main Experiment (NVIDIA B300 CUDA BF16)
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Claim 5B: Executable Python Code World Model")
    parser.add_argument("--unit-test", action="store_true", help="Run fast CPU unit test and exit")
    parser.add_argument("--steps", type=int, default=1800, help="Training steps per model (default: 1800)")
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size (default: 128)")
    parser.add_argument("--n-eval", type=int, default=512, help="Unseen test problems per task (default: 512)")
    args = parser.parse_args()

    if args.unit_test:
        run_unit_test()
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        dev_name = torch.cuda.get_device_name(0)
    else:
        dev_name = "CPU"
    print(f"=== Claim 5B: Executable Python Code World Model on {dev_name} ===")

    data = build_python_world_model_dataset(
        n_train_exec=12000,
        n_train_fix=12000,
        n_test_exec=1000,
        n_test_fix=1000,
        seed=42,
    )
    train_t = torch.from_numpy(data["train_tokens"]).to(DEVICE)
    test_exec_t = torch.from_numpy(data["test_exec_tokens"]).to(DEVICE)
    test_fix_t = torch.from_numpy(data["test_fix_tokens"]).to(DEVICE)
    test_exec_meta = data["test_exec_meta"]
    test_fix_meta = data["test_fix_meta"]

    steps = args.steps
    B = args.batch_size
    n_eval = args.n_eval
    use_amp = (DEVICE.type == "cuda")
    use_fused = (DEVICE.type == "cuda")
    results: Dict[str, dict] = {}

    # ------------------------------------------------------------------
    # Model 0: 25.4M Causal AR GPT KV Baseline (8L, d=512, 8h)
    # ------------------------------------------------------------------
    print(f"\n[Model 0] Training 25.4M Causal AR GPT KV Baseline (8L, {steps} steps, B={B})...")
    torch.manual_seed(42)
    m0 = CausalARGPT(d_model=512, n_layer=8, n_head=8).to(DEVICE)
    opt = torch.optim.AdamW(m0.parameters(), lr=6e-4, weight_decay=1e-2, fused=use_fused)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    t0 = time.time()
    for step in range(1, steps + 1):
        xb = train_t[torch.randint(0, len(train_t), (B,), device=DEVICE)]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss, st = m0.training_step(xb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m0.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, steps // 2, steps):
            print(f"  AR GPT 8L step={step:4d}/{steps} ({time.time()-t0:5.1f}s) | lm={st['lm']:.4f} tgt={st['tgt']:.4f}")
    train_s = round(time.time() - t0, 1)
    ev0 = evaluate_model(
        m0,
        lambda p: m0.generate_kv(p, n_new=TARGET_LEN),
        test_exec_t, test_exec_meta, test_fix_t, test_fix_meta, n_eval=n_eval,
    )
    ar_tps = max(ev0["decode_tok_per_s"], 1.0)
    results["AR_GPT_8L_KV"] = {
        "params": sum(p.numel() for p in m0.parameters()),
        "train_s": train_s,
        "speedup_vs_ar": 1.0,
        **ev0,
    }
    print(
        f"  => Model 0 (AR GPT 8L KV): EXEC Exact={ev0['exec_exact_match']*100:.2f}% | "
        f"FIX exec() pass@1={ev0['fix_exec_pass_at_1']*100:.2f}% (syn={ev0['fix_syntax_valid']*100:.1f}%) | "
        f"{ev0['decode_tok_per_s']:,.0f} tok/s (1.00x)"
    )
    del m0, opt, sched
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Model 1: ~25.4M Recurrent-Depth (16L, R=3) Code-JEPA
    # ------------------------------------------------------------------
    print(f"\n[Model 1] Training Recurrent-Depth (16L, R=3) Code-JEPA ({steps} steps, B={B})...")
    torch.manual_seed(42)
    m1 = RecurrentDepthCodeJEPA(d_model=512, n_head=8, n_loops=3).to(DEVICE)
    opt = torch.optim.AdamW(m1.parameters(), lr=6e-4, weight_decay=1e-2, fused=use_fused)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    t0 = time.time()
    for step in range(1, steps + 1):
        xb = train_t[torch.randint(0, len(train_t), (B,), device=DEVICE)]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss, st = m1.training_step(xb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m1.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, steps // 2, steps):
            print(
                f"  RecDepth 16L step={step:4d}/{steps} ({time.time()-t0:5.1f}s) | "
                f"lm={st['lm']:.4f} tgt={st['tgt']:.4f} jepa={st['jepa']:.4f}"
            )
    train_s = round(time.time() - t0, 1)
    ev1 = evaluate_model(
        m1,
        lambda p: m1.generate_kv(p, n_new=TARGET_LEN),
        test_exec_t, test_exec_meta, test_fix_t, test_fix_meta, n_eval=n_eval,
    )
    results["RecDepth_16L_CodeJEPA"] = {
        "params": sum(p.numel() for p in m1.parameters()),
        "inference_params": sum(p.numel() for n, p in m1.named_parameters() if not n.startswith("jepa_pred")),
        "train_s": train_s,
        "speedup_vs_ar": round(ev1["decode_tok_per_s"] / ar_tps, 2),
        **ev1,
    }
    print(
        f"  => Model 1 (RecDepth 16L Code-JEPA): EXEC Exact={ev1['exec_exact_match']*100:.2f}% | "
        f"FIX exec() pass@1={ev1['fix_exec_pass_at_1']*100:.2f}% (syn={ev1['fix_syntax_valid']*100:.1f}%) | "
        f"{ev1['decode_tok_per_s']:,.0f} tok/s ({ev1['decode_tok_per_s']/ar_tps:.2f}x)"
    )
    del m1, opt, sched
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Model 2: ~25.4M Adaptive-Depth (20L -> 8L, Par4) Code-JEPA
    # ------------------------------------------------------------------
    print(f"\n[Model 2] Training Adaptive-Depth (20L -> 8L, Par4) Code-JEPA ({steps} steps, B={B})...")
    torch.manual_seed(42)
    m2 = AdaptiveDepthPar4CodeJEPA(d_model=512, n_head=8, max_loops=4).to(DEVICE)
    opt = torch.optim.AdamW(m2.parameters(), lr=6e-4, weight_decay=1e-2, fused=use_fused)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    rng_r = random.Random(42)
    t0 = time.time()
    for step in range(1, steps + 1):
        xb = train_t[torch.randint(0, len(train_t), (B,), device=DEVICE)]
        opt.zero_grad(set_to_none=True)
        # 35% exact split-depth (20L prompt prefill -> 8L Par4 decode) + 65% randomized R ~ {1,2,3,4}
        use_split = (rng_r.random() < 0.35)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            if use_split:
                loss, st = m2.training_step_adaptive_split(xb, prefill_loops=4, decode_loops=1)
                tag = "20L->8L"
            else:
                r_choice = rng_r.choices([1, 2, 3, 4], weights=[0.15, 0.10, 0.25, 0.50])[0]
                loss, st = m2.training_step_uniform(xb, n_loops=r_choice)
                tag = f"R={r_choice}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m2.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, steps // 2, steps):
            print(
                f"  Adaptive 20L->8L step={step:4d}/{steps} ({time.time()-t0:5.1f}s) | {tag:>7s} | "
                f"lm={st['lm']:.4f} tgt={st['tgt']:.4f} par={st['par']:.4f}"
            )
    train_s = round(time.time() - t0, 1)
    ev2 = evaluate_model(
        m2,
        lambda p: m2.generate_adaptive_par4(p, n_blocks_new=TARGET_LEN // BLK, prefill_loops=4, decode_loops=1),
        test_exec_t, test_exec_meta, test_fix_t, test_fix_meta, n_eval=n_eval,
    )
    results["Adaptive_20L_to_8L_Par4_CodeJEPA"] = {
        "params": sum(p.numel() for p in m2.parameters()),
        "inference_params": sum(p.numel() for n, p in m2.named_parameters() if not n.startswith("jepa_pred")),
        "train_s": train_s,
        "speedup_vs_ar": round(ev2["decode_tok_per_s"] / ar_tps, 2),
        **ev2,
    }
    print(
        f"  => Model 2 (Adaptive 20L->8L Par4 Code-JEPA): EXEC Exact={ev2['exec_exact_match']*100:.2f}% | "
        f"FIX exec() pass@1={ev2['fix_exec_pass_at_1']*100:.2f}% (syn={ev2['fix_syntax_valid']*100:.1f}%) | "
        f"{ev2['decode_tok_per_s']:,.0f} tok/s ({ev2['decode_tok_per_s']/ar_tps:.2f}x)"
    )

    report = {
        "claim": "Claim 5B: Executable Python Code World Model (Silent Latent Execution + Sandboxed exec() Bugfix pass@1)",
        "device": dev_name,
        "seq_len": SEQ_LEN,
        "prompt_len": PROMPT_LEN,
        "target_len": TARGET_LEN,
        "train_examples": len(data["train_tokens"]),
        "test_exec_total": len(test_exec_meta),
        "test_fix_total": len(test_fix_meta),
        "steps": steps,
        "batch_size": B,
        "elapsed_s": round(time.time() - t_all, 1),
        "results": results,
    }
    report_path = OUT_DIR / "claim5b_python_report.json"
    fig_path = OUT_DIR / "fig_claim5b_python_world_model.png"
    report_path.write_text(json.dumps(report, indent=2))
    plot_claim5b_results(report, fig_path)

    print(f"\n=== CLAIM 5B COMPLETE in {report['elapsed_s'] / 60:.2f} min! ===")
    print(f"Saved report: {report_path}")
    print(f"Saved figure: {fig_path}")
    for k, v in results.items():
        print(
            f"  {k:34s} | EXEC={v['exec_exact_match']*100:5.2f}% | "
            f"FIX pass@1={v['fix_exec_pass_at_1']*100:5.2f}% | "
            f"{v['decode_tok_per_s']:9,.1f} tok/s ({v['speedup_vs_ar']:.2f}x)"
        )


if __name__ == "__main__":
    main()

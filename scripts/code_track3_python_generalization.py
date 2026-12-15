#!/usr/bin/env python3
"""Code Track 3: Executable Python Generalization, Real MBPP Bugfix,
Lossless Par4 SpecVerify & Trace-Aligned Silent EXEC.

Self-contained, production-grade PyTorch benchmark designed for 1x H100/H200 (~8-11 min, BF16)
with zero data leakage and real sandboxed Python `exec()` verification:

  Experiment A — Real-World MBPP Bugfix + True OOD Generalization (4 Arms, ~26-28M):
    - Real MBPP (`google-research-datasets/mbpp`, `full`):
        * Train pool = train + validation + prompt (474 tasks); Test = official `test` (500 tasks).
        * Strict zero `task_id` and zero normalized code overlap assertions.
        * Surgical AST-level semantic bug injector (+<->-, *<->//, <<->=, ><->=, ==<->!=,
          off-by-one constants, boolean/logical flips, min<->max, [::-1] slice flips).
        * Strict sandboxed `exec()` filtering: keep ONLY pairs where GT passes 100% of real
          MBPP `test_list` assertions AND buggy code is valid Python AST that FAILS >= 1 assert.
        * Train-only synthetic multi-line AST-bugfix bridge teaches arbitrary-identifier line-diff
          repair without ever touching held-out MBPP test functions.
    - Algorithmic OOD Generalization Suite (6 families):
        * ID-FIX: Families 0..4 unseen prompts (loop upper bounds <= 7).
        * LOFO-OOD-FIX: Family 5 (modulo-comprehension + floor-div branching) completely held out
          from FIX training -> zero-shot `exec() pass@1` transfer!
        * LEN-OOD-FIX & LEN-OOD-EXEC: Train loop bounds <= 7, test on unseen longer loops 10..14!
    - 4 Parameter-Matched Arms (~26-28M, identical step budget):
        * Arm 1: AR_GPT_8L_KV (8L causal GPT, real KV cache)
        * Arm 2: RecDepth_16L_CodeJEPA (2L Prelude -> 4L Core x 3 -> 2L Coda = 16L, 1-tok KV)
        * Arm 3: Adaptive_20L_to_8L_Par4 (20L R=4 prefill -> 8L R=1 raw parallel 4-tok emission)
        * Arm 4: Adaptive_20L_to_8L_Par4_SpecVerify (identical trunk + exact lossless 4-token
                 speculative verification with O(1) KV rollback & 100.0% exactness proof!)

  Experiment B — Trace-Aligned Latent JEPA for Silent EXEC (Testing the 12% Wall!):
    - Multi-step Python loops: Train ID `range(1, 5..7)` vs OOD-Length `range(1, 8..11)`.
    - 3 Parameter-Matched Models (~26-27M, silent 0-CoT inference):
        * AR_GPT_8L (8L causal GPT)
        * JEPA_NoTrace (20L Recurrent-Depth Code-JEPA, block-level JEPA only)
        * JEPA_TraceAligned (identical 20L inference trunk + train-only EMA Trace Encoder aligned
          at every recurrent core pass r=0..3 to serialized loop execution states via
          InfoNCE + cosine + Epps-Pulley SIGReg; discarded at inference -> 0 CoT tokens!)

  Outputs:
    - artifacts/code_track3_python_generalization.json
    - artifacts/fig_code_track3_python_gen.png
    - artifacts/code_track3_python_gen/adaptive_par4_code_jepa_fp16.pt
    - artifacts/code_track3_python_gen/jepa_trace_exec_fp16.pt
"""
from __future__ import annotations

import argparse
import ast
import builtins as _py_builtins
import copy
import json
import math
import os
import pathlib
import random
import re
import signal
import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", category=SyntaxWarning)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# Shared Lossless ASCII Vocabulary
#   0..94 -> printable ASCII 32..126 (' '..'~')
#   95    -> '\n'
#   96    -> PAD_ID
#   97    -> MASK_ID
# ============================================================================
VOCAB_SIZE = 98
NEWLINE_ID = 95
PAD_ID = 96
MASK_ID = 97
BLK = 4

# Experiment A sequence layout (all exact multiples of BLK=4)
PROMPT_LEN_A = 384   # 96 blocks of 4 (fits real multi-line MBPP + failing assert!)
TARGET_LEN_A = 64    # 16 blocks of 4 (fits repaired MBPP line or synthetic patch!)
SEQ_LEN_A = PROMPT_LEN_A + TARGET_LEN_A  # 448

# Experiment B sequence layout (silent multi-step loop EXEC)
PROMPT_LEN_B = 128   # 32 blocks of 4
TARGET_LEN_B = 32    # 8 blocks of 4
SEQ_LEN_B = PROMPT_LEN_B + TARGET_LEN_B  # 160
TRACE_STR_LEN = 32   # Per-checkpoint serialized trace string length
N_TRACE_STEPS = 4    # Matches R=4 recurrent core passes!


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def encode_ascii(s: str, max_len: int) -> np.ndarray:
    arr = np.full(max_len, PAD_ID, dtype=np.int64)
    for i, ch in enumerate(s[:max_len]):
        if ch == "\n":
            arr[i] = NEWLINE_ID
        else:
            code = ord(ch)
            if 32 <= code <= 126:
                arr[i] = code - 32
            else:
                arr[i] = ord("?") - 32
    return arr


def decode_ascii(tokens: Any, stop_at_pad: bool = True) -> str:
    if isinstance(tokens, torch.Tensor):
        tokens = tokens.detach().cpu().tolist()
    elif isinstance(tokens, np.ndarray):
        tokens = tokens.tolist()
    out: List[str] = []
    for t in tokens:
        ti = int(t)
        if ti == PAD_ID:
            if stop_at_pad:
                break
            continue
        if ti == NEWLINE_ID:
            out.append("\n")
        elif 0 <= ti <= 94:
            out.append(chr(ti + 32))
        else:
            out.append("?")
    return "".join(out)


def is_printable_ascii(s: str) -> bool:
    return all((32 <= ord(ch) <= 126) or ch == "\n" for ch in s)


# ============================================================================
# Self-Contained Epps-Pulley SIGReg & Shannon Effective Rank (FP32)
# ============================================================================
@torch.no_grad()
def effective_rank(U: torch.Tensor, eps: float = 1e-12) -> float:
    """Roy-Vetterli Shannon effective rank exp(-sum p_i log p_i) of centered U."""
    Uf = U.detach().float()
    if Uf.ndim != 2 or Uf.size(0) < 2:
        return 1.0
    Uc = Uf - Uf.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Uc)
    lam = s.pow(2)
    total = lam.sum().clamp_min(eps)
    p = (lam / total).clamp_min(eps)
    entropy = -(p * torch.log(p)).sum()
    return float(torch.exp(entropy).item())


class EppsPulleySIGReg(nn.Module):
    """1D Cramer-Wold sketched Epps-Pulley isotropic Gaussian test (LeJEPA SIGReg)."""

    def __init__(self, num_slices: int = 512, num_knots: int = 17, t_max: float = 3.0):
        super().__init__()
        self.num_slices = num_slices
        t = torch.linspace(0.0, t_max, num_knots, dtype=torch.float32)
        dt = t_max / (num_knots - 1)
        phi = torch.exp(-0.5 * t.pow(2))
        weights = torch.full((num_knots,), 2.0 * dt, dtype=torch.float32)
        weights[0] = dt
        weights[-1] = dt
        self.register_buffer("t_grid", t)
        self.register_buffer("phi", phi)
        self.register_buffer("combined_weights", weights * phi)

    def forward(self, Z: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=Z.device.type, enabled=False):
            Zf = Z.float()
            N, D = Zf.shape
            if N < 2:
                return Zf.new_zeros(())
            # Standardize per-feature lightly or apply direct Epps-Pulley on normalized projections
            W = torch.randn(D, self.num_slices, device=Zf.device, dtype=torch.float32)
            W = F.normalize(W, dim=0)
            proj = Zf @ W  # [N, K]
            angles = proj.unsqueeze(-1) * self.t_grid.view(1, 1, -1)  # [N, K, M]
            ecf_real = torch.cos(angles).mean(dim=0)
            ecf_imag = torch.sin(angles).mean(dim=0)
            err = (ecf_real - self.phi.unsqueeze(0)).pow(2) + ecf_imag.pow(2)
            ep_int = (err * self.combined_weights.unsqueeze(0)).sum(dim=-1).mean()
            return float(N) * ep_int


# ============================================================================
# Safe Sandboxed Python `exec()` Verifiers (Synthetic + Real MBPP)
# ============================================================================
def _safe_range_synth(*args):
    r = range(*args)
    if len(r) > 512:
        raise ValueError("range length exceeds synthetic sandbox limit")
    return r


def _safe_range_mbpp(*args):
    r = range(*args)
    if len(r) > 10000:
        raise ValueError("range length exceeds MBPP sandbox limit")
    return r


SAFE_SYNTH_BUILTINS: Dict[str, Any] = {
    "range": _safe_range_synth,
    "sum": sum,
    "min": min,
    "max": max,
    "len": len,
    "abs": abs,
    "int": int,
    "sorted": sorted,
    "list": list,
    "tuple": tuple,
    "set": set,
    "bool": bool,
    "enumerate": enumerate,
    "zip": zip,
    "all": all,
    "any": any,
    "True": True,
    "False": False,
    "None": None,
}

SYNTH_FORBIDDEN = (
    "__", "import", "exec", "eval", "open", "compile", "globals",
    "locals", "getattr", "setattr", "delattr", "while", "lambda",
    "class", "os", "sys", "subprocess", "breakpoint", "input",
)

SAFE_MBPP_MODULES = {
    "math", "re", "collections", "itertools", "functools", "heapq",
    "bisect", "string", "operator", "fractions", "decimal", "statistics",
    "copy", "array", "cmath",
}

MBPP_FORBIDDEN_SUBSTRINGS = (
    "import os", "from os", "import sys", "from sys", "subprocess",
    "socket", "shutil", "pathlib", "urllib", "http", "open(",
    "eval(", "exec(", "compile(", "breakpoint(", "input(",
    "__subclasses__", "__globals__", "__builtins__", "__class__",
    "__import__", "globals(", "locals(", "getattr(", "setattr(", "delattr(",
)


def _safe_mbpp_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in SAFE_MBPP_MODULES:
        raise ImportError(f"Blocked module in sandbox: {name}")
    return _py_builtins.__import__(name, globals, locals, fromlist, level)


SAFE_MBPP_BUILTINS: Dict[str, Any] = {
    k: getattr(_py_builtins, k)
    for k in (
        "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
        "callable", "chr", "complex", "dict", "divmod", "enumerate", "filter",
        "float", "format", "frozenset", "hash", "hex", "int", "isinstance",
        "issubclass", "iter", "len", "list", "map", "max", "min", "next",
        "object", "oct", "ord", "pow", "reversed", "round", "set", "slice",
        "sorted", "str", "sum", "tuple", "type", "zip",
        "Exception", "ValueError", "TypeError", "IndexError", "KeyError",
        "ZeroDivisionError", "StopIteration", "AssertionError",
        "True", "False", "None",
    )
    if hasattr(_py_builtins, k)
}
SAFE_MBPP_BUILTINS["range"] = _safe_range_mbpp
SAFE_MBPP_BUILTINS["__import__"] = _safe_mbpp_import


class _SandboxTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _SandboxTimeout("Execution timed out in sandbox")


_HAS_SIGALRM = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")


def compile_safe_synth_func(src: str) -> Optional[Callable[[int, int], Any]]:
    """Compile and execute `def f(x,y): ...` in a restricted namespace (preserved from Claim 5B)."""
    low = src.lower()
    for bad in SYNTH_FORBIDDEN:
        if bad in low:
            return None
    ns: Dict[str, Any] = {"__builtins__": SAFE_SYNTH_BUILTINS}
    try:
        code_obj = compile(src, "<sandbox>", "exec")
        exec(code_obj, ns, ns)
    except Exception:
        return None
    fn = ns.get("f")
    return fn if callable(fn) else None


def eval_safe_synth_func(src: str, x: int, y: int) -> Optional[int]:
    fn = compile_safe_synth_func(src)
    if fn is None:
        return None
    try:
        res = fn(int(x), int(y))
        if isinstance(res, bool) or not isinstance(res, int):
            return None
        return int(res)
    except Exception:
        return None


def verify_synth_patch_unit_tests(
    patch_body: str, tests: List[Tuple[int, int, int]]
) -> Tuple[bool, bool]:
    """Compile and execute candidate synthetic patch body against held-out `(x, y, expected)` tests."""
    patch_body = patch_body.strip()
    if not patch_body or len(patch_body) > TARGET_LEN_A + 16:
        return False, False
    if patch_body.startswith("def f(x,y):"):
        src = patch_body
    else:
        src = f"def f(x,y): {patch_body}"
    fn = compile_safe_synth_func(src)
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


def verify_mbpp_code(
    code: str,
    test_list: List[str],
    setup_code: str = "",
    timeout_s: float = 0.06,
    stop_on_first_fail: bool = False,
) -> Tuple[bool, int, int, bool, int, bool]:
    """Execute real MBPP Python code + `test_list` assertions in a strict sandbox.

    Returns:
      (passed_all, n_passed, n_total, syntax_ok, first_fail_idx, timed_out)
    """
    if not code or not test_list:
        return False, 0, len(test_list), False, -1, False
    low = code.lower()
    for bad in MBPP_FORBIDDEN_SUBSTRINGS:
        if bad in low:
            return False, 0, len(test_list), False, -1, False
    try:
        code_obj = compile(code, "<mbpp_sandbox>", "exec")
    except Exception:
        return False, 0, len(test_list), False, -1, False

    ns: Dict[str, Any] = {"__builtins__": SAFE_MBPP_BUILTINS}
    old_handler = None
    if _HAS_SIGALRM:
        old_handler = signal.signal(signal.SIGALRM, _alarm_handler)

    timed_out = False
    try:
        if _HAS_SIGALRM:
            signal.setitimer(signal.ITIMER_REAL, timeout_s)
        if setup_code and setup_code.strip():
            exec(compile(setup_code, "<mbpp_setup>", "exec"), ns, ns)
        exec(code_obj, ns, ns)
    except _SandboxTimeout:
        timed_out = True
        if _HAS_SIGALRM:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old_handler)
        return False, 0, len(test_list), True, -1, True
    except Exception:
        if _HAS_SIGALRM:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old_handler)
        return False, 0, len(test_list), False, -1, False

    n_ok = 0
    first_fail = -1
    for i, t_stmt in enumerate(test_list):
        try:
            if _HAS_SIGALRM:
                signal.setitimer(signal.ITIMER_REAL, timeout_s)
            exec(compile(t_stmt, "<mbpp_test>", "exec"), ns, ns)
            n_ok += 1
        except _SandboxTimeout:
            timed_out = True
            if first_fail == -1:
                first_fail = i
            if stop_on_first_fail:
                break
        except Exception:
            if first_fail == -1:
                first_fail = i
            if stop_on_first_fail:
                break

    if _HAS_SIGALRM:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)
    return (n_ok == len(test_list) and not timed_out), n_ok, len(test_list), True, first_fail, timed_out


def apply_line_patch(buggy_code: str, pred_patch: str) -> Optional[str]:
    """Apply a generated line-level patch `L<k>: <repaired_line>` to `buggy_code`."""
    pred_line = pred_patch.split("\n", 1)[0].rstrip("\r")
    m = re.match(r"^L(\d+):(.*)$", pred_line)
    if not m:
        return None
    line_num = int(m.group(1))
    rest = m.group(2)
    # Strip the single delimiter space after `L<k>:` while preserving Python indentation!
    if rest.startswith(" "):
        rest = rest[1:]
    lines = buggy_code.splitlines()
    if not (1 <= line_num <= len(lines)):
        return None
    patched = list(lines)
    patched[line_num - 1] = rest
    return "\n".join(patched)


def verify_mbpp_line_patch(
    buggy_code: str,
    pred_patch: str,
    test_list: List[str],
    setup_code: str = "",
) -> Tuple[bool, bool, Optional[str]]:
    """Apply candidate line patch to buggy MBPP function & run 100% of real MBPP unit tests.

    Returns:
      (passed_all_tests, syntax_ok, patched_code_or_none)
    """
    patched_code = apply_line_patch(buggy_code, pred_patch)
    if patched_code is None:
        return False, False, None
    passed_all, _, _, syn_ok, _, timed_out = verify_mbpp_code(
        patched_code, test_list, setup_code=setup_code, timeout_s=0.08, stop_on_first_fail=False
    )
    return (passed_all and not timed_out), syn_ok, patched_code


# ============================================================================
# AST-Level Semantic Bug Injector (Real Python AST Node Spans!)
# ============================================================================
def normalize_python_code(code: str) -> str:
    """Normalize CRLF, tabs -> 2 spaces, drop blank/comment-only lines for clean ASCII encoding."""
    raw_lines = code.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "  ").splitlines()
    out: List[str] = []
    for ln in raw_lines:
        stripped = ln.rstrip()
        if not stripped.strip() or stripped.lstrip().startswith("#"):
            continue
        out.append(stripped)
    return "\n".join(out)


def canonical_code_fingerprint(code: str) -> str:
    """Whitespace-insensitive fingerprint for strict zero-leakage deduplication."""
    return re.sub(r"\s+", " ", normalize_python_code(code)).strip()


def _replace_span(line: str, c0: int, c1: int, old_tok: str, new_tok: str) -> Optional[str]:
    seg = line[c0:c1]
    idx = seg.find(old_tok)
    if idx < 0:
        return None
    pos = c0 + idx
    return line[:pos] + new_tok + line[pos + len(old_tok) :]


def generate_ast_semantic_bugs(code: str, max_candidates: int = 24) -> List[Dict[str, Any]]:
    """Programmatically inject clean, realistic AST-level semantic bugs into a single line.

    Every candidate is verified to be valid Python syntax via `ast.parse()` (zero syntax errors!).
    Bug categories:
      - `op_flip`:      `+ <-> -`, `* <-> //`, `/ <-> //`, `% <-> //`, `+= <-> -=`
      - `cmp_flip`:     `< <-> <=`, `> <-> >=`, `== <-> !=`, `< <-> >`
      - `off_by_one`:   small integer constants `0 <-> 1`, `1 <-> 2`, `n <-> n±1`
      - `bool_flip`:    `True <-> False` (incl. `reverse=True/False`), `and <-> or`
      - `slice_flip`:   `[::-1] -> [::1]`
      - `builtin_flip`: `min( <-> max(`
    """
    lines = code.splitlines()
    try:
        tree = ast.parse(code)
    except Exception:
        return []

    seen_codes = {code}
    candidates: List[Dict[str, Any]] = []

    def _try_add(ln_idx: int, new_line: Optional[str], kind: str) -> None:
        if new_line is None or not (0 <= ln_idx < len(lines)):
            return
        if new_line == lines[ln_idx]:
            return
        if len(f"L{ln_idx + 1}: {lines[ln_idx]}") > TARGET_LEN_A:
            return
        if not is_printable_ascii(new_line):
            return
        mut_lines = list(lines)
        mut_lines[ln_idx] = new_line
        mut_code = "\n".join(mut_lines)
        if mut_code in seen_codes:
            return
        try:
            ast.parse(mut_code)
        except Exception:
            return
        seen_codes.add(mut_code)
        candidates.append({
            "line_idx": ln_idx,
            "line_num": ln_idx + 1,
            "gt_line": lines[ln_idx],
            "bug_line": new_line,
            "buggy_code": mut_code,
            "bug_kind": kind,
        })

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", None)
        end_lineno = getattr(node, "end_lineno", None)
        if lineno is None or end_lineno is None or lineno != end_lineno:
            continue
        ln_idx = lineno - 1
        if not (0 <= ln_idx < len(lines)):
            continue
        line = lines[ln_idx]
        lstr = line.lstrip()
        if lstr.startswith(("def ", "import ", "from ", "class ")):
            continue

        # 1. Binary operator flips (+ <-> -, * <-> //, / <-> //, % <-> //)
        if isinstance(node, ast.BinOp):
            lc = getattr(node.left, "end_col_offset", None)
            rc = getattr(node.right, "col_offset", None)
            if lc is not None and rc is not None and lc <= rc:
                if isinstance(node.op, ast.Add):
                    _try_add(ln_idx, _replace_span(line, lc, rc, "+", "-"), "op_flip")
                elif isinstance(node.op, ast.Sub):
                    _try_add(ln_idx, _replace_span(line, lc, rc, "-", "+"), "op_flip")
                elif isinstance(node.op, ast.Mult):
                    _try_add(ln_idx, _replace_span(line, lc, rc, "*", "//"), "op_flip")
                    _try_add(ln_idx, _replace_span(line, lc, rc, "*", "+"), "op_flip")
                elif isinstance(node.op, ast.FloorDiv):
                    _try_add(ln_idx, _replace_span(line, lc, rc, "//", "*"), "op_flip")
                elif isinstance(node.op, ast.Div):
                    _try_add(ln_idx, _replace_span(line, lc, rc, "/", "//"), "op_flip")
                elif isinstance(node.op, ast.Mod):
                    _try_add(ln_idx, _replace_span(line, lc, rc, "%", "//"), "op_flip")

        # 2. Augmented assignment flips (+= <-> -=)
        elif isinstance(node, ast.AugAssign):
            lc = getattr(node.target, "end_col_offset", None)
            rc = getattr(node.value, "col_offset", None)
            if lc is not None and rc is not None and lc <= rc:
                if isinstance(node.op, ast.Add):
                    _try_add(ln_idx, _replace_span(line, lc, rc, "+=", "-="), "op_flip")
                elif isinstance(node.op, ast.Sub):
                    _try_add(ln_idx, _replace_span(line, lc, rc, "-=", "+="), "op_flip")

        # 3. Comparator flips (< <-> <=, > <-> >=, == <-> !=, < <-> >)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            lc = getattr(node.left, "end_col_offset", None)
            rc = getattr(node.comparators[0], "col_offset", None)
            if lc is not None and rc is not None and lc <= rc:
                op = node.ops[0]
                if isinstance(op, ast.Lt):
                    _try_add(ln_idx, _replace_span(line, lc, rc, "<", "<="), "cmp_flip")
                    _try_add(ln_idx, _replace_span(line, lc, rc, "<", ">"), "cmp_flip")
                elif isinstance(op, ast.LtE):
                    _try_add(ln_idx, _replace_span(line, lc, rc, "<=", "<"), "cmp_flip")
                elif isinstance(op, ast.Gt):
                    _try_add(ln_idx, _replace_span(line, lc, rc, ">", ">="), "cmp_flip")
                    _try_add(ln_idx, _replace_span(line, lc, rc, ">", "<"), "cmp_flip")
                elif isinstance(op, ast.GtE):
                    _try_add(ln_idx, _replace_span(line, lc, rc, ">=", ">"), "cmp_flip")
                elif isinstance(op, ast.Eq):
                    _try_add(ln_idx, _replace_span(line, lc, rc, "==", "!="), "cmp_flip")
                elif isinstance(op, ast.NotEq):
                    _try_add(ln_idx, _replace_span(line, lc, rc, "!=", "=="), "cmp_flip")

        # 4. Off-by-one integer constants & Boolean flips (covers reverse=True/False too!)
        elif isinstance(node, ast.Constant):
            c0 = getattr(node, "col_offset", None)
            c1 = getattr(node, "end_col_offset", None)
            if c0 is not None and c1 is not None:
                val = node.value
                if isinstance(val, bool):
                    if val is True and line[c0:c1] == "True":
                        _try_add(ln_idx, line[:c0] + "False" + line[c1:], "bool_flip")
                    elif val is False and line[c0:c1] == "False":
                        _try_add(ln_idx, line[:c0] + "True" + line[c1:], "bool_flip")
                elif type(val) is int and 0 <= val <= 5 and line[c0:c1] == str(val):
                    if val == 0:
                        _try_add(ln_idx, line[:c0] + "1" + line[c1:], "off_by_one")
                    elif val == 1:
                        _try_add(ln_idx, line[:c0] + "0" + line[c1:], "off_by_one")
                        _try_add(ln_idx, line[:c0] + "2" + line[c1:], "off_by_one")
                    else:
                        _try_add(ln_idx, line[:c0] + str(val - 1) + line[c1:], "off_by_one")
                        _try_add(ln_idx, line[:c0] + str(val + 1) + line[c1:], "off_by_one")

        # 5. Logical operator flips (and <-> or)
        elif isinstance(node, ast.BoolOp) and len(node.values) == 2:
            lc = getattr(node.values[0], "end_col_offset", None)
            rc = getattr(node.values[1], "col_offset", None)
            if lc is not None and rc is not None and lc <= rc:
                if isinstance(node.op, ast.And):
                    _try_add(ln_idx, _replace_span(line, lc, rc, "and", "or"), "bool_flip")
                elif isinstance(node.op, ast.Or):
                    _try_add(ln_idx, _replace_span(line, lc, rc, "or", "and"), "bool_flip")

        # 6. Reversed slice flip ([::-1] -> [::1])
        elif isinstance(node, ast.Slice) and isinstance(node.step, ast.UnaryOp):
            if isinstance(node.step.op, ast.USub) and isinstance(node.step.operand, ast.Constant) and node.step.operand.value == 1:
                c0 = getattr(node.step, "col_offset", None)
                c1 = getattr(node.step, "end_col_offset", None)
                if c0 is not None and c1 is not None and line[c0:c1] == "-1":
                    _try_add(ln_idx, line[:c0] + "1" + line[c1:], "slice_flip")

        # 7. Built-in semantic flip (min <-> max)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            c0 = getattr(node.func, "col_offset", None)
            c1 = getattr(node.func, "end_col_offset", None)
            if c0 is not None and c1 is not None:
                if node.func.id == "min" and line[c0:c1] == "min":
                    _try_add(ln_idx, line[:c0] + "max" + line[c1:], "builtin_flip")
                elif node.func.id == "max" and line[c0:c1] == "max":
                    _try_add(ln_idx, line[:c0] + "min" + line[c1:], "builtin_flip")

    return candidates[:max_candidates]


def format_mbpp_prompt_and_target(
    buggy_code: str,
    failing_assert: str,
    line_num: int,
    gt_line: str,
) -> Optional[Tuple[str, str, str]]:
    """Format a multi-line bugfix pair into fixed PROMPT_LEN_A + TARGET_LEN_A alignment."""
    numbered = "\n".join(f"L{i + 1}: {ln}" for i, ln in enumerate(buggy_code.splitlines()))
    fail_clean = " ".join(failing_assert.strip().split())
    core = f"MBPP | {numbered} | FAIL: {fail_clean} | PATCH"
    target = f"L{line_num}: {gt_line}"
    if len(core) > PROMPT_LEN_A - 4 or len(target) > TARGET_LEN_A:
        return None
    if not is_printable_ascii(core) or not is_printable_ascii(target):
        return None
    prompt = f"{core:<{PROMPT_LEN_A - 4}} => "
    assert len(prompt) == PROMPT_LEN_A
    full_str = f"{prompt}{target}"
    assert len(full_str) <= SEQ_LEN_A
    return prompt, target, full_str


# ============================================================================
# Real MBPP Dataset Loader (`google-research-datasets/mbpp`, Zero Leakage!)
# ============================================================================
def build_real_mbpp_dataset(
    seed: int = 42,
    max_bugs_per_train_fn: int = 8,
    max_bugs_per_test_fn: int = 1,
    max_train_raw: Optional[int] = None,
    max_test_raw: Optional[int] = None,
) -> Dict[str, Any]:
    """Load `google-research-datasets/mbpp` (`full`) with strict split separation, AST bug
    injection, and real sandboxed `exec()` filtering."""
    t0 = time.time()
    rng = random.Random(seed)
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/mbpp", "full")
    train_raw = list(ds["train"]) + list(ds["validation"]) + list(ds["prompt"])
    test_raw = list(ds["test"])

    if max_train_raw is not None:
        train_raw = train_raw[:max_train_raw]
    if max_test_raw is not None:
        test_raw = test_raw[:max_test_raw]

    # Strict zero-leakage check on task_id!
    train_ids = {int(r["task_id"]) for r in train_raw}
    test_ids = {int(r["task_id"]) for r in test_raw}
    assert len(train_ids & test_ids) == 0, "LEAKAGE: overlapping MBPP task_ids between train and test!"

    train_fps = {canonical_code_fingerprint(r["code"]) for r in train_raw}
    # Drop any test function whose normalized code matches a train function (assert 0 overlap!)
    test_raw_clean = [
        r for r in test_raw if canonical_code_fingerprint(r["code"]) not in train_fps
    ]
    test_fps = {canonical_code_fingerprint(r["code"]) for r in test_raw_clean}
    assert len(train_fps & test_fps) == 0, "LEAKAGE: overlapping normalized MBPP code!"

    def _extract_pairs(rows: List[dict], max_per_fn: int, split_name: str) -> Tuple[List[dict], dict]:
        pairs: List[dict] = []
        gt_pass_count = 0
        fns_with_pair = 0
        bug_kind_counts: Dict[str, int] = {}

        for row in rows:
            code = normalize_python_code(row["code"])
            if not code or not is_printable_ascii(code):
                continue
            # Quick length pre-filter before running exec()
            numbered_est = sum(len(l) + 5 for l in code.splitlines())
            if numbered_est > PROMPT_LEN_A - 36:
                continue
            tests = [str(t).strip() for t in row["test_list"] if str(t).strip()]
            setup = str(row.get("test_setup_code") or "").strip()
            if not tests:
                continue

            # Step 1: Verify ground-truth function passes 100% of real MBPP asserts!
            gt_ok, _, _, gt_syn, _, gt_to = verify_mbpp_code(
                code, tests, setup_code=setup, timeout_s=0.06, stop_on_first_fail=True
            )
            if not (gt_ok and gt_syn and not gt_to):
                continue
            gt_pass_count += 1

            # Step 2: Generate AST semantic bug candidates & verify each via real exec()!
            cands = generate_ast_semantic_bugs(code, max_candidates=24)
            rng.shuffle(cands)
            kept_here = 0
            for cand in cands:
                if kept_here >= max_per_fn:
                    break
                # Verify buggy code fails >= 1 real MBPP assert and does not time out!
                bok, _, _, bsyn, fail_idx, bto = verify_mbpp_code(
                    cand["buggy_code"], tests, setup_code=setup, timeout_s=0.05, stop_on_first_fail=True
                )
                if not bsyn or bok or bto or fail_idx < 0:
                    continue
                fmt = format_mbpp_prompt_and_target(
                    cand["buggy_code"], tests[fail_idx], cand["line_num"], cand["gt_line"]
                )
                if fmt is None:
                    continue
                prompt, target, full_str = fmt
                pairs.append({
                    "task": "MBPP_FIX",
                    "split": split_name,
                    "task_id": int(row["task_id"]),
                    "gt_code": code,
                    "buggy_code": cand["buggy_code"],
                    "line_num": cand["line_num"],
                    "gt_line": cand["gt_line"],
                    "bug_line": cand["bug_line"],
                    "bug_kind": cand["bug_kind"],
                    "failing_assert": tests[fail_idx],
                    "test_list": tests,
                    "setup_code": setup,
                    "prompt": prompt,
                    "target": target,
                    "full_str": full_str,
                })
                bug_kind_counts[cand["bug_kind"]] = bug_kind_counts.get(cand["bug_kind"], 0) + 1
                kept_here += 1
            if kept_here > 0:
                fns_with_pair += 1

        stats = {
            "raw_tasks": len(rows),
            "gt_verified_pass_all": gt_pass_count,
            "functions_with_valid_ast_bugs": fns_with_pair,
            "total_verified_pairs": len(pairs),
            "bug_kind_counts": bug_kind_counts,
        }
        return pairs, stats

    mbpp_train, train_stats = _extract_pairs(train_raw, max_bugs_per_train_fn, "mbpp_train")
    mbpp_test, test_stats = _extract_pairs(test_raw_clean, max_bugs_per_test_fn, "mbpp_test")

    # Final post-extraction zero-leakage assertion
    tr_ids_final = {p["task_id"] for p in mbpp_train}
    te_ids_final = {p["task_id"] for p in mbpp_test}
    assert len(tr_ids_final & te_ids_final) == 0, "Post-filter MBPP task_id leakage!"
    tr_fps_final = {canonical_code_fingerprint(p["gt_code"]) for p in mbpp_train}
    te_fps_final = {canonical_code_fingerprint(p["gt_code"]) for p in mbpp_test}
    assert len(tr_fps_final & te_fps_final) == 0, "Post-filter MBPP code leakage!"

    print(
        f"[MBPP] Built real verified AST-bugfix pairs in {time.time() - t0:.2f}s | "
        f"train={len(mbpp_train)} pairs ({train_stats['functions_with_valid_ast_bugs']} fns) | "
        f"held-out test={len(mbpp_test)} pairs ({test_stats['functions_with_valid_ast_bugs']} fns) | "
        f"zero overlap verified!"
    )
    return {
        "train": mbpp_train,
        "test": mbpp_test,
        "train_stats": train_stats,
        "test_stats": test_stats,
        "zero_leakage_verified": True,
    }


# ============================================================================
# Train-Only Synthetic Multi-Line Python AST-Bugfix Bridge (Zero MBPP Overlap!)
# Teaches general Python line-diff AST repair across arbitrary variable names.
# ============================================================================
_FN_NAMES = [
    "calc_val", "filter_seq", "count_hits", "find_best", "sum_items",
    "transform_arr", "check_cond", "merge_nums", "clamp_list", "score_seq",
    "slice_vals", "sort_data", "eval_pair", "step_total", "pick_edge",
    "rev_filter", "bound_sum", "scale_arr", "diff_calc", "scan_nums",
]
_VAR_PAIRS = [
    ("arr", "k"), ("nums", "m"), ("vals", "t"), ("seq", "n"),
    ("data", "lim"), ("xs", "d"), ("items", "p"), ("lst", "v"),
]


def _sample_synth_multiline_fn(rng: random.Random) -> Tuple[str, List[str]]:
    """Sample a diverse realistic multi-line Python function + assert tests."""
    fn = rng.choice(_FN_NAMES) + f"_{rng.randint(1, 99)}"
    a_var, b_var = rng.choice(_VAR_PAIRS)
    tpl = rng.randint(0, 9)

    if tpl == 0:
        # Filtered accumulator with comparator & modulo
        mod = rng.randint(2, 5)
        c1 = rng.randint(1, 5)
        op_cmp = rng.choice(["==", "!="])
        code = (
            f"def {fn}({a_var}, {b_var}):\n"
            f"  res = 0\n"
            f"  for x in {a_var}:\n"
            f"    if x % {mod} {op_cmp} 0:\n"
            f"      res += x + {b_var}\n"
            f"  return res + {c1}"
        )
        inputs = [([rng.randint(1, 15) for _ in range(rng.randint(4, 7))], rng.randint(1, 6)) for _ in range(3)]
    elif tpl == 1:
        # Count elements above/below threshold with comparator
        op_cmp = rng.choice([">", ">=", "<", "<="])
        c1 = rng.randint(0, 3)
        code = (
            f"def {fn}({a_var}, {b_var}):\n"
            f"  cnt = {c1}\n"
            f"  for x in {a_var}:\n"
            f"    if x {op_cmp} {b_var}:\n"
            f"      cnt += 1\n"
            f"  return cnt"
        )
        inputs = [([rng.randint(1, 14) for _ in range(6)], rng.randint(4, 11)) for _ in range(3)]
    elif tpl == 2:
        # Sorted with reverse flag + slice indexing
        rev = rng.choice(["True", "False"])
        idx = rng.randint(0, 2)
        code = (
            f"def {fn}({a_var}, {b_var}):\n"
            f"  out = sorted({a_var}, reverse={rev})\n"
            f"  return out[{idx}] + {b_var}"
        )
        inputs = [([rng.randint(1, 20) for _ in range(5)], rng.randint(1, 8)) for _ in range(3)]
    elif tpl == 3:
        # Reversed slice + arithmetic
        c1 = rng.randint(1, 4)
        code = (
            f"def {fn}({a_var}, {b_var}):\n"
            f"  rev = {a_var}[::-1]\n"
            f"  return rev[0] * {c1} + rev[1] - {b_var}"
        )
        inputs = [([rng.randint(2, 18) for _ in range(5)], rng.randint(1, 7)) for _ in range(3)]
    elif tpl == 4:
        # min / max clamping over list
        bm = rng.choice(["min", "max"])
        c1 = rng.randint(1, 5)
        code = (
            f"def {fn}({a_var}, {b_var}):\n"
            f"  best = {bm}({a_var})\n"
            f"  if best > {b_var}:\n"
            f"    return best - {c1}\n"
            f"  return best + {b_var}"
        )
        inputs = [([rng.randint(1, 20) for _ in range(5)], rng.randint(4, 15)) for _ in range(3)]
    elif tpl == 5:
        # Boolean and/or range check
        lo = rng.randint(2, 6)
        hi = rng.randint(10, 16)
        bop = rng.choice(["and", "or"])
        code = (
            f"def {fn}({a_var}, {b_var}):\n"
            f"  out = []\n"
            f"  for x in {a_var}:\n"
            f"    if x >= {lo} {bop} x <= {hi}:\n"
            f"      out.append(x + {b_var})\n"
            f"  return sum(out)"
        )
        inputs = [([rng.randint(0, 20) for _ in range(6)], rng.randint(1, 5)) for _ in range(3)]
    elif tpl == 6:
        # Floor division / multiplication helper
        m1 = rng.randint(2, 4)
        d1 = rng.randint(2, 4)
        c1 = rng.randint(1, 6)
        code = (
            f"def {fn}(x, y):\n"
            f"  a = x * {m1} + y\n"
            f"  b = a // {d1}\n"
            f"  return b + {c1}"
        )
        inputs = [(rng.randint(3, 20), rng.randint(2, 15)) for _ in range(3)]
    elif tpl == 7:
        # Indexed loop with off-by-one range bound
        c1 = rng.randint(1, 3)
        code = (
            f"def {fn}({a_var}, {b_var}):\n"
            f"  tot = 0\n"
            f"  for i in range(1, len({a_var})):\n"
            f"    tot += {a_var}[i] * {c1}\n"
            f"  return tot - {b_var}"
        )
        inputs = [([rng.randint(1, 12) for _ in range(5)], rng.randint(1, 7)) for _ in range(3)]
    elif tpl == 8:
        # String/list palindrome or equality predicate returning bool
        code = (
            f"def {fn}(s, k):\n"
            f"  rev = s[::-1]\n"
            f"  if len(s) >= k and s == rev:\n"
            f"    return True\n"
            f"  return False"
        )
        s_pool = ["aba", "abba", "abc", "racecar", "xy", "noon", "hello", "madam"]
        inputs = [(rng.choice(s_pool), rng.randint(2, 5)) for _ in range(3)]
    else:
        # Two-stage loop with conditional update
        c1 = rng.randint(1, 4)
        c2 = rng.randint(1, 4)
        code = (
            f"def {fn}(x, y):\n"
            f"  acc = x\n"
            f"  for i in range(1, {rng.randint(4, 7)}):\n"
            f"    if acc > y:\n"
            f"      acc -= i + {c1}\n"
            f"    else:\n"
            f"      acc += i + {c2}\n"
            f"  return acc"
        )
        inputs = [(rng.randint(3, 18), rng.randint(4, 16)) for _ in range(3)]

    # Compute exact assert tests via real sandbox execution
    ns: Dict[str, Any] = {"__builtins__": SAFE_MBPP_BUILTINS}
    exec(compile(code, "<synth_gen>", "exec"), ns, ns)
    f_obj = ns[fn]
    tests: List[str] = []
    for arg1, arg2 in inputs:
        expected = f_obj(arg1, arg2)
        tests.append(f"assert {fn}({arg1!r}, {arg2!r}) == {expected!r}")
    return code, tests


def build_synth_multiline_bridge(n_pairs: int, seed: int = 123) -> List[dict]:
    """Generate train-only synthetic multi-line AST bugfix pairs in the exact MBPP schema."""
    rng = random.Random(seed)
    items: List[dict] = []
    seen = set()
    attempts = 0
    while len(items) < n_pairs and attempts < n_pairs * 8:
        attempts += 1
        try:
            code, tests = _sample_synth_multiline_fn(rng)
        except Exception:
            continue
        cands = generate_ast_semantic_bugs(code, max_candidates=6)
        rng.shuffle(cands)
        for cand in cands:
            bok, _, _, bsyn, fail_idx, bto = verify_mbpp_code(
                cand["buggy_code"], tests, timeout_s=0.04, stop_on_first_fail=True
            )
            if not bsyn or bok or bto or fail_idx < 0:
                continue
            fmt = format_mbpp_prompt_and_target(
                cand["buggy_code"], tests[fail_idx], cand["line_num"], cand["gt_line"]
            )
            if fmt is None:
                continue
            prompt, target, full_str = fmt
            if prompt in seen:
                continue
            seen.add(prompt)
            items.append({
                "task": "SYNTH_MBPP_BRIDGE",
                "prompt": prompt,
                "target": target,
                "full_str": full_str,
            })
            break
    return items


# ============================================================================
# Algorithmic 6-Family FIX & EXEC Generators (with LOFO-OOD & LEN-OOD!)
# ============================================================================
def _sample_exec_problem_a(
    rng: random.Random,
    family: int,
    ood_length: bool = False,
    prompt_len: int = PROMPT_LEN_A,
) -> Optional[dict]:
    """Algorithmic EXEC problem; train uses loop bounds <= 7, `ood_length=True` uses 10..14."""
    if ood_length:
        # Force loop families with unseen longer ranges 10..14!
        family = rng.choice([1, 2, 3])
    if family == 0:
        c1, m1, t1, c2, c3 = rng.randint(2, 9), rng.randint(2, 3), rng.randint(12, 35), rng.randint(1, 9), rng.randint(1, 2)
        x, y = rng.randint(3, 25), rng.randint(2, 20)
        code = f"def f(x,y): a=x+{c1}; b=a*{m1}-y; a=a+b if b>{t1} else b-{c2}; return a+{c3}*y"
    elif family == 1:
        c1 = rng.randint(1, 7)
        n = rng.randint(10, 14) if ood_length else rng.randint(4, 7)
        m1, mod, c2 = rng.randint(2, 3), rng.randint(2, 3), rng.randint(1, 5)
        x, y = rng.randint(3, 20), rng.randint(2, 12)
        code = f"def f(x,y):\n a=x+{c1}\n for i in range(1,{n}): a=a+i*{m1} if a%{mod}==0 else a+y-{c2}\n return a"
    elif family == 2:
        n = rng.randint(10, 14) if ood_length else rng.randint(5, 7)
        m1, mod, c1 = rng.randint(1, 3), rng.randint(2, 3), rng.randint(1, 9)
        x, y = rng.randint(2, 18), rng.randint(1, 12)
        if rng.random() < 0.6:
            code = f"def f(x,y): v=[i*{m1}+y for i in range(1,{n}) if (i+x)%{mod}!=0]; return sum(v)+{c1}"
        else:
            code = f"def f(x,y): v=[i*{m1}+y for i in range(1,{n}) if (i+x)%{mod}!=0]; return max(v)+len(v)*{c1}"
    elif family == 3:
        n = rng.randint(10, 14) if ood_length else rng.randint(4, 7)
        c1, c2, t1 = rng.randint(1, 5), rng.randint(1, 6), rng.randint(2, 9)
        x, y = rng.randint(4, 20), rng.randint(3, 15)
        code = f"def f(x,y):\n a,b=x,y\n for i in range(1,{n}): a,b=(a+b,b+{c1}) if a<b+{t1} else (a-{c2},b+i)\n return a-b"
    elif family == 4:
        c1, m1, c2, mod = rng.randint(2, 9), rng.randint(2, 3), rng.randint(1, 8), rng.randint(3, 9)
        x, y = rng.randint(3, 25), rng.randint(2, 20)
        code = f"def f(x,y): a=max(x+{c1},y*{m1}); b=min(a-{c2},x+y); c=(a+b)%{mod}; return a+b+c"
    else:
        m1, c1, d1, t1, c2 = rng.randint(2, 3), rng.randint(1, 9), rng.randint(2, 4), rng.randint(8, 22), rng.randint(1, 9)
        x, y = rng.randint(4, 25), rng.randint(2, 20)
        code = f"def f(x,y): a=x*{m1}+{c1}; b=(a+y)//{d1}; c=b*2-x if b>{t1} else b+y; return c+{c2}"

    ans = eval_safe_synth_func(code, x, y)
    if ans is None or not (-999 <= ans <= 999):
        return None
    core = f"EXEC | {code} | f({x:02d},{y:02d})"
    if len(core) > prompt_len - 4:
        return None
    prompt = f"{core:<{prompt_len - 4}} => "
    ans_str = f"{ans:+04d}"
    full_str = f"{prompt}{ans_str} | DONE"
    return {
        "task": "EXEC_LEN_OOD" if ood_length else "EXEC_ID",
        "family": family,
        "code": code,
        "x": x,
        "y": y,
        "answer": ans,
        "answer_str": ans_str,
        "prompt": prompt,
        "full_str": full_str,
    }


def _sample_fix_problem_a(
    rng: random.Random,
    family: int,
    ood_length: bool = False,
) -> Optional[dict]:
    """Algorithmic 6-family FIX generator.
    - Families 0..4 are trained in ID-FIX (with loop bounds <= 7 in Family 4!).
    - Family 5 (modulo-comprehension / conditional branching) is HELD OUT completely from FIX training
      for Leave-One-Family-Out (`LOFO-OOD`) zero-shot transfer testing!
    - `ood_length=True` tests Family 4 on unseen longer loops `range(1, 10..14)`!
    """
    if ood_length:
        family = 4

    if family == 0:
        c1, m1, c2 = rng.randint(2, 8), rng.randint(2, 3), rng.randint(1, 7)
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
        m1, m2, c1 = rng.randint(2, 4), rng.randint(2, 4), rng.randint(1, 9)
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
        c1, t1 = rng.randint(2, 8), rng.randint(6, 14)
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
        c1, m1, mod = rng.randint(2, 9), rng.randint(2, 4), rng.randint(2, 6)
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
        # Loop / range off-by-one, step, and bound bugs with explicit loop upper bound N!
        # Train ID: N in [4..7]; LEN-OOD: N in [10..14]!
        n = rng.randint(10, 14) if ood_length else rng.randint(4, 7)
        c1, m1 = rng.randint(1, 9), rng.randint(1, 3)
        variant = rng.randint(0, 2)
        if variant == 0:
            fix = f"return sum(range(1,{n}))+x*{m1}+y"
            bug = rng.choice([
                f"return sum(range(1,{n - 1}))+x*{m1}+y",
                f"return sum(range(1,{n}))+x*{m1}-y",
                f"return sum(range(1,{n}))-x*{m1}+y",
            ])
        elif variant == 1:
            fix = f"return sum(range(1,{n},2))+x+y*{m1}"
            bug = rng.choice([
                f"return sum(range(1,{n}))+x+y*{m1}",
                f"return sum(range(0,{n},2))+x+y*{m1}",
                f"return sum(range(1,{n},2))+x-y*{m1}",
            ])
        else:
            fix = f"return sum(i+x for i in range(1,{n}))+{c1}"
            bug = rng.choice([
                f"return sum(i-x for i in range(1,{n}))+{c1}",
                f"return sum(i+y for i in range(1,{n}))+{c1}",
                f"return sum(i+x for i in range(1,{n}))-{c1}",
            ])
    else:
        # Family 5 (HELD OUT COMPLETELY FROM FIX TRAINING FOR LOFO-OOD!)
        # Modulo-filtered comprehension + conditional / branching arithmetic
        n = rng.randint(5, 7)
        m1, mod, c1 = rng.randint(2, 3), rng.randint(2, 4), rng.randint(1, 8)
        variant = rng.randint(0, 1)
        if variant == 0:
            fix = f"v=[i*{m1}+y for i in range(1,{n}) if (i+x)%{mod}!=0]; return sum(v)+{c1}"
            bug = rng.choice([
                f"v=[i*{m1}+y for i in range(1,{n}) if (i+x)%{mod}==0]; return sum(v)+{c1}",
                f"v=[i*{m1}-y for i in range(1,{n}) if (i+x)%{mod}!=0]; return sum(v)+{c1}",
                f"v=[i*{m1}+y for i in range(1,{n}) if (i+x)%{mod}!=0]; return sum(v)-{c1}",
            ])
        else:
            fix = f"a=x*{m1}+y; return a%{mod}+{c1} if a>y*2 else a+{c1}"
            bug = rng.choice([
                f"a=x*{m1}+y; return a%{mod}+{c1} if a<y*2 else a+{c1}",
                f"a=x*{m1}-y; return a%{mod}+{c1} if a>y*2 else a+{c1}",
                f"a=x*{m1}+y; return a%{mod}-{c1} if a>y*2 else a+{c1}",
            ])

    if bug == fix or len(fix) > TARGET_LEN_A or len(bug) > TARGET_LEN_A:
        return None
    fn_fix = compile_safe_synth_func(f"def f(x,y): {fix}")
    fn_bug = compile_safe_synth_func(f"def f(x,y): {bug}")
    if fn_fix is None or fn_bug is None:
        return None

    spec_pairs: List[Tuple[int, int]] = []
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
    if diffs < 2:
        return None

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
    if len(core) > PROMPT_LEN_A - 4:
        return None
    prompt = f"{core:<{PROMPT_LEN_A - 4}} => "
    full_str = f"{prompt}{fix}"
    assert len(prompt) == PROMPT_LEN_A and len(full_str) <= SEQ_LEN_A

    tag = "LEN_OOD_FIX" if ood_length else ("LOFO_OOD_FIX" if family == 5 else "ID_FIX")
    return {
        "task": tag,
        "family": family,
        "bug": bug,
        "fix": fix,
        "spec": spec_vals,
        "tests": test_pairs,
        "prompt": prompt,
        "full_str": full_str,
    }


def build_experiment_a_dataset(
    n_train_id_fix: int = 8000,
    n_train_exec: int = 4000,
    n_train_synth_bridge: int = 6000,
    n_test_id_fix: int = 300,
    n_test_lofo_fix: int = 300,
    n_test_len_fix: int = 300,
    n_test_id_exec: int = 300,
    n_test_len_exec: int = 300,
    mbpp_max_train_raw: Optional[int] = None,
    mbpp_max_test_raw: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Assemble full Experiment A dataset (Real MBPP + Bridge + ID/LOFO-OOD/LEN-OOD)."""
    t0 = time.time()
    rng = random.Random(seed)
    seen_prompts = set()

    def _collect(gen_fn, n_total: int, families: List[int], **kwargs) -> List[dict]:
        items: List[dict] = []
        idx = 0
        max_tries = n_total * 20 + 500
        while len(items) < n_total and idx < max_tries:
            fam = families[idx % len(families)]
            idx += 1
            sample = gen_fn(rng, fam, **kwargs)
            if sample is None or sample["prompt"] in seen_prompts:
                continue
            seen_prompts.add(sample["prompt"])
            items.append(sample)
        return items

    # 1. Real MBPP (strict official train+val+prompt vs held-out test!)
    mbpp = build_real_mbpp_dataset(
        seed=seed,
        max_bugs_per_train_fn=8,
        max_bugs_per_test_fn=1,
        max_train_raw=mbpp_max_train_raw,
        max_test_raw=mbpp_max_test_raw,
    )

    # 2. Train-only synthetic multi-line AST-bugfix bridge (zero MBPP overlap!)
    synth_bridge = build_synth_multiline_bridge(n_train_synth_bridge, seed=seed + 101)

    # 3. Synthetic 6-family FIX (ONLY Families 0..4 in train; Family 5 strictly held out for LOFO-OOD!)
    id_fix_all = _collect(_sample_fix_problem_a, n_train_id_fix + n_test_id_fix, [0, 1, 2, 3, 4], ood_length=False)
    rng.shuffle(id_fix_all)
    train_id_fix, test_id_fix = id_fix_all[:n_train_id_fix], id_fix_all[n_train_id_fix:]

    # Strictly held-out LOFO-OOD (Family 5) and LEN-OOD (Family 4 with range 10..14)
    test_lofo_fix = _collect(_sample_fix_problem_a, n_test_lofo_fix, [5], ood_length=False)
    test_len_fix = _collect(_sample_fix_problem_a, n_test_len_fix, [4], ood_length=True)

    # 4. Synthetic EXEC (train loop bounds <= 7; LEN-OOD loop bounds 10..14)
    id_exec_all = _collect(_sample_exec_problem_a, n_train_exec + n_test_id_exec, [0, 1, 2, 3, 4, 5], ood_length=False)
    rng.shuffle(id_exec_all)
    train_id_exec, test_id_exec = id_exec_all[:n_train_exec], id_exec_all[n_train_exec:]
    test_len_exec = _collect(_sample_exec_problem_a, n_test_len_exec, [1, 2, 3], ood_length=True)

    # Upsample real MBPP train pairs ~3x so real MBPP syntax gets strong gradient signal
    mbpp_train_upsampled = mbpp["train"] * 3 if len(mbpp["train"]) > 0 else []
    train_items = train_id_fix + train_id_exec + synth_bridge + mbpp_train_upsampled
    rng.shuffle(train_items)

    # Strict assertion: ZERO Family 5 in FIX training, ZERO MBPP test prompts in train!
    for it in train_items:
        if it.get("task") in ("ID_FIX", "LOFO_OOD_FIX", "LEN_OOD_FIX"):
            assert it["family"] != 5, "LEAKAGE: Family 5 found in FIX training!"
    mbpp_test_prompts = {it["prompt"] for it in mbpp["test"]}
    train_prompts = {it["prompt"] for it in train_items}
    assert len(mbpp_test_prompts & train_prompts) == 0, "LEAKAGE: MBPP test prompt in train!"

    def _encode_list(lst: List[dict]) -> np.ndarray:
        if not lst:
            return np.zeros((0, SEQ_LEN_A), dtype=np.int64)
        return np.stack([encode_ascii(it["full_str"], SEQ_LEN_A) for it in lst])

    print(
        f"[ExpA Data] Built in {time.time() - t0:.2f}s | train={len(train_items):,} "
        f"(ID-FIX={len(train_id_fix)}, EXEC={len(train_id_exec)}, Bridge={len(synth_bridge)}, "
        f"MBPPx3={len(mbpp_train_upsampled)}) | "
        f"Test: ID-FIX={len(test_id_fix)}, LOFO-OOD={len(test_lofo_fix)}, LEN-OOD={len(test_len_fix)}, "
        f"Real-MBPP={len(mbpp['test'])}, ID-EXEC={len(test_id_exec)}, LEN-EXEC={len(test_len_exec)}"
    )
    return {
        "train_tokens": _encode_list(train_items),
        "test_id_fix_tokens": _encode_list(test_id_fix),
        "test_id_fix_meta": test_id_fix,
        "test_lofo_fix_tokens": _encode_list(test_lofo_fix),
        "test_lofo_fix_meta": test_lofo_fix,
        "test_len_fix_tokens": _encode_list(test_len_fix),
        "test_len_fix_meta": test_len_fix,
        "test_mbpp_tokens": _encode_list(mbpp["test"]),
        "test_mbpp_meta": mbpp["test"],
        "test_id_exec_tokens": _encode_list(test_id_exec),
        "test_id_exec_meta": test_id_exec,
        "test_len_exec_tokens": _encode_list(test_len_exec),
        "test_len_exec_meta": test_len_exec,
        "mbpp_stats": {
            "train": mbpp["train_stats"],
            "test": mbpp["test_stats"],
            "zero_leakage_verified": mbpp["zero_leakage_verified"],
        },
        "train_breakdown": {
            "id_fix": len(train_id_fix),
            "id_exec": len(train_id_exec),
            "synth_multiline_bridge": len(synth_bridge),
            "mbpp_train_unique": len(mbpp["train"]),
            "mbpp_train_upsampled": len(mbpp_train_upsampled),
            "total": len(train_items),
        },
    }


# ============================================================================
# Experiment B Dataset: Multi-Step Loops with Serialized Execution Traces!
# Train ID: range(1, 5..7) | Test OOD-Length: range(1, 8..11)
# ============================================================================
def _sample_traced_loop_problem(rng: random.Random, ood_length: bool = False) -> Optional[dict]:
    """Generate a multi-step Python loop + exact serialized intermediate execution trace."""
    style = rng.randint(0, 1)
    n = rng.randint(8, 11) if ood_length else rng.randint(5, 7)

    if style == 0:
        c1 = rng.randint(1, 6)
        m1 = rng.randint(2, 3)
        mod = rng.randint(2, 3)
        c2 = rng.randint(1, 5)
        x = rng.randint(3, 20)
        y = rng.randint(2, 12)
        code = f"def f(x,y):\n a=x+{c1}\n for i in range(1,{n}): a=a+i*{m1} if a%{mod}==0 else a+y-{c2}\n return a"
        # Step-by-step exact execution trace
        a = x + c1
        raw_steps: List[str] = []
        for idx_i, i in enumerate(range(1, n), start=1):
            a = a + i * m1 if a % mod == 0 else a + y - c2
            raw_steps.append(f"s{idx_i:02d} i={i:02d} a={a:+05d} y={y:+03d}")
        ans = a
    else:
        c1 = rng.randint(1, 5)
        c2 = rng.randint(1, 6)
        t1 = rng.randint(2, 9)
        x = rng.randint(4, 20)
        y = rng.randint(3, 15)
        code = f"def f(x,y):\n a,b=x,y\n for i in range(1,{n}): a,b=(a+b,b+{c1}) if a<b+{t1} else (a-{c2},b+i)\n return a-b"
        a, b = x, y
        raw_steps = []
        for idx_i, i in enumerate(range(1, n), start=1):
            if a < b + t1:
                a, b = a + b, b + c1
            else:
                a, b = a - c2, b + i
            raw_steps.append(f"s{idx_i:02d} a={a:+05d} b={b:+04d} d={a-b:+05d}")
        ans = a - b

    # Cross-check against real sandboxed `exec()`!
    real_ans = eval_safe_synth_func(code, x, y)
    if real_ans is None or real_ans != ans or not (-999 <= ans <= 999):
        return None

    core = f"EXEC | {code} | f({x:02d},{y:02d})"
    if len(core) > PROMPT_LEN_B - 4:
        return None
    prompt = f"{core:<{PROMPT_LEN_B - 4}} => "
    ans_str = f"{ans:+04d}"
    full_str = f"{prompt}{ans_str} | DONE"

    # Extract exactly N_TRACE_STEPS=4 evenly spaced checkpoints across the loop trace
    L_s = len(raw_steps)
    ckpt_indices = [min(L_s - 1, int(round((r + 1) * (L_s - 1) / float(N_TRACE_STEPS)))) for r in range(N_TRACE_STEPS)]
    ckpt_indices[-1] = L_s - 1
    trace_strs = [raw_steps[ci] for ci in ckpt_indices]
    trace_strs[-1] = f"fin ret={ans:+04d} {raw_steps[-1]}"[:TRACE_STR_LEN]

    return {
        "style": style,
        "loop_n": n,
        "code": code,
        "x": x,
        "y": y,
        "answer": ans,
        "answer_str": ans_str,
        "prompt": prompt,
        "full_str": full_str,
        "trace_strs": trace_strs,
    }


def build_experiment_b_dataset(
    n_train: int = 16000,
    n_test_id: int = 512,
    n_test_ood: int = 512,
    seed: int = 77,
) -> Dict[str, Any]:
    """Build controlled multi-step loop EXEC dataset with serialized intermediate traces."""
    t0 = time.time()
    rng = random.Random(seed)
    seen = set()

    def _collect_b(total: int, ood_length: bool) -> List[dict]:
        items: List[dict] = []
        tries = 0
        while len(items) < total and tries < total * 15 + 200:
            tries += 1
            s = _sample_traced_loop_problem(rng, ood_length=ood_length)
            if s is None or s["prompt"] in seen:
                continue
            seen.add(s["prompt"])
            items.append(s)
        return items

    id_all = _collect_b(n_train + n_test_id, ood_length=False)
    rng.shuffle(id_all)
    train_items, test_id = id_all[:n_train], id_all[n_train:]
    test_ood = _collect_b(n_test_ood, ood_length=True)

    train_toks = np.stack([encode_ascii(it["full_str"], SEQ_LEN_B) for it in train_items])
    train_traces = np.stack([
        np.stack([encode_ascii(ts, TRACE_STR_LEN) for ts in it["trace_strs"]])
        for it in train_items
    ])  # [N_train, 4, TRACE_STR_LEN]
    test_id_toks = np.stack([encode_ascii(it["full_str"], SEQ_LEN_B) for it in test_id])
    test_ood_toks = np.stack([encode_ascii(it["full_str"], SEQ_LEN_B) for it in test_ood])

    print(
        f"[ExpB Data] Built traced loop EXEC dataset in {time.time() - t0:.2f}s | "
        f"train={len(train_items):,} (range 5..7) | test_id={len(test_id)} | test_ood={len(test_ood)} (range 8..11)"
    )
    return {
        "train_tokens": train_toks,
        "train_traces": train_traces,
        "test_id_tokens": test_id_toks,
        "test_id_meta": test_id,
        "test_ood_tokens": test_ood_toks,
        "test_ood_meta": test_ood,
    }


# ============================================================================
# Shared Transformer Block (Fused QKV + SDPA + Pre-Allocated O(1) KV Cache)
# ============================================================================
class FastTransformerBlock(nn.Module):
    """Pre-LN Transformer block with fused QKV, SDPA, and BOTH dynamic & pre-allocated KV cache."""

    def __init__(self, d_model: int = 512, n_head: int = 8, d_ff: int = 2048):
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.ln1 = nn.LayerNorm(d_model, eps=1e-5)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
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
        kv_buf: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        start_pos: int = 0,
    ):
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_head, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        if kv_buf is not None:
            # In-place write into pre-allocated KV buffer (zero allocation & O(1) rollback!)
            k_buf, v_buf = kv_buf
            k_buf[:, :, start_pos : start_pos + T, :] = k
            v_buf[:, :, start_pos : start_pos + T, :] = v
            k_all = k_buf[:, :, : start_pos + T, :]
            v_all = v_buf[:, :, : start_pos + T, :]
            if T == 1:
                out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
            elif start_pos == 0 and attn_mask is None:
                out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
            else:
                out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask, is_causal=False)
        else:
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


def _alloc_kv_buffers(
    n_layers: int, batch_size: int, n_head: int, max_len: int, head_dim: int,
    device: torch.device, dtype: torch.dtype,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    return [
        (
            torch.empty(batch_size, n_head, max_len, head_dim, device=device, dtype=dtype),
            torch.empty(batch_size, n_head, max_len, head_dim, device=device, dtype=dtype),
        )
        for _ in range(n_layers)
    ]


# ============================================================================
# Arm 1: ~26.6M Causal AR GPT KV Baseline (8L, d=512, 8h, d_ff=2176)
# ============================================================================
class CausalARGPT(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        n_layer: int = 8,
        n_head: int = 8,
        d_ff: int = 2176,
        max_seq_len: int = SEQ_LEN_A,
        prompt_len: int = PROMPT_LEN_A,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_layer = n_layer
        self.n_head = n_head
        self.prompt_len = prompt_len
        self.tok = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_seq_len + 32, d_model) * 0.02)
        self.blocks = nn.ModuleList([FastTransformerBlock(d_model, n_head, d_ff=d_ff) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.head = nn.Linear(d_model, VOCAB_SIZE, bias=False)

    def count_params(self) -> Dict[str, int]:
        tot = sum(p.numel() for p in self.parameters())
        return {"total_params": tot, "inference_params": tot}

    def forward(self, x: torch.Tensor, return_latent: bool = False):
        L = x.shape[1]
        h = self.tok(x) + self.pos[:, :L]
        for blk in self.blocks:
            h = blk(h, is_causal=True)
        h = self.ln_f(h)
        logits = self.head(h)
        return (logits, h) if return_latent else logits

    def training_step(self, x: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        logits = self.forward(x[:, :-1])
        loss_lm = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), x[:, 1:].reshape(-1))
        loss_tgt = F.cross_entropy(
            logits[:, self.prompt_len - 1 :].reshape(-1, VOCAB_SIZE),
            x[:, self.prompt_len :].reshape(-1),
        )
        loss = loss_lm + 2.0 * loss_tgt
        return loss, {"lm": float(loss_lm.detach()), "tgt": float(loss_tgt.detach())}

    @torch.no_grad()
    def generate_kv(
        self, prefix: torch.Tensor, n_new: int = TARGET_LEN_A, dtype: Optional[torch.dtype] = None
    ) -> torch.Tensor:
        B, L0 = prefix.shape
        device = prefix.device
        kv_dtype = dtype if dtype is not None else (torch.bfloat16 if device.type == "cuda" else torch.float32)
        kv_bufs = _alloc_kv_buffers(
            self.n_layer, B, self.n_head, L0 + n_new + 8, self.d_model // self.n_head, device, kv_dtype
        )
        with torch.amp.autocast(device_type=device.type, dtype=kv_dtype, enabled=(device.type == "cuda" and kv_dtype != torch.float32)):
            h = self.tok(prefix) + self.pos[:, :L0]
            for li, blk in enumerate(self.blocks):
                h = blk(h, kv_buf=kv_bufs[li], start_pos=0)
            nxt = self.head(self.ln_f(h[:, -1:])).argmax(dim=-1)
            out_toks = [nxt]
            cur_pos = L0
            for _ in range(n_new - 1):
                h = self.tok(nxt) + self.pos[:, cur_pos : cur_pos + 1]
                for li, blk in enumerate(self.blocks):
                    h = blk(h, kv_buf=kv_bufs[li], start_pos=cur_pos)
                nxt = self.head(self.ln_f(h)).argmax(dim=-1)
                out_toks.append(nxt)
                cur_pos += 1
        return torch.cat([prefix] + out_toks, dim=1)


# ============================================================================
# Arm 2: ~26.1M Recurrent-Depth (16L, R=3) Code-JEPA
# ============================================================================
class RecurrentDepthCodeJEPA(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        n_head: int = 8,
        d_ff: int = 2048,
        n_loops: int = 3,
        max_seq_len: int = SEQ_LEN_A,
        prompt_len: int = PROMPT_LEN_A,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.n_loops = n_loops
        self.prompt_len = prompt_len
        self.tok = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_seq_len + 32, d_model) * 0.02)
        self.prelude = nn.ModuleList([FastTransformerBlock(d_model, n_head, d_ff=d_ff) for _ in range(2)])
        self.core = nn.ModuleList([FastTransformerBlock(d_model, n_head, d_ff=d_ff) for _ in range(4)])
        self.coda = nn.ModuleList([FastTransformerBlock(d_model, n_head, d_ff=d_ff) for _ in range(2)])
        self.inject = nn.Linear(2 * d_model, d_model)
        self.loop_emb = nn.Parameter(torch.randn(n_loops, 1, 1, d_model) * 0.02)
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.head = nn.Linear(d_model, VOCAB_SIZE, bias=False)
        # Train-only auxiliary LLM-JEPA block predictor
        self.jepa_pred = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def count_params(self) -> Dict[str, int]:
        tot = sum(p.numel() for p in self.parameters())
        tr_only = sum(p.numel() for p in self.jepa_pred.parameters())
        return {"total_params": tot, "inference_params": tot - tr_only}

    def forward(self, x: torch.Tensor, return_latent: bool = False, return_loop_states: bool = False):
        L = x.shape[1]
        h = self.tok(x) + self.pos[:, :L]
        for blk in self.prelude:
            h = blk(h, is_causal=True)
        e_in = h
        s = torch.zeros_like(e_in)
        loop_states = []
        for r in range(self.n_loops):
            s = self.inject(torch.cat([s, e_in], dim=-1)) + self.loop_emb[r]
            for blk in self.core:
                s = blk(s, is_causal=True)
            if return_loop_states:
                loop_states.append(s)
        h = s
        for blk in self.coda:
            h = blk(h, is_causal=True)
        h = self.ln_f(h)
        logits = self.head(h)
        if return_loop_states:
            return logits, h, loop_states
        if return_latent:
            return logits, h
        return logits

    def training_step(self, x: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        B, L = x.shape
        logits, h = self.forward(x[:, :-1], return_latent=True)
        loss_lm = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), x[:, 1:].reshape(-1))
        loss_tgt = F.cross_entropy(
            logits[:, self.prompt_len - 1 :].reshape(-1, VOCAB_SIZE),
            x[:, self.prompt_len :].reshape(-1),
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
    def generate_kv(
        self, prefix: torch.Tensor, n_new: int = TARGET_LEN_A, dtype: Optional[torch.dtype] = None
    ) -> torch.Tensor:
        """Exact pre-allocated KV-cached Recurrent-Depth decoding (2 + 4*R + 2 virtual layers)."""
        B, L0 = prefix.shape
        device = prefix.device
        n_eff = 2 + 4 * self.n_loops + 2
        kv_dtype = dtype if dtype is not None else (torch.bfloat16 if device.type == "cuda" else torch.float32)
        kv_bufs = _alloc_kv_buffers(
            n_eff, B, self.n_head, L0 + n_new + 8, self.d_model // self.n_head, device, kv_dtype
        )
        with torch.amp.autocast(device_type=device.type, dtype=kv_dtype, enabled=(device.type == "cuda" and kv_dtype != torch.float32)):
            # Prefill
            h = self.tok(prefix) + self.pos[:, :L0]
            ki = 0
            for blk in self.prelude:
                h = blk(h, kv_buf=kv_bufs[ki], start_pos=0)
                ki += 1
            e_in = h
            s = torch.zeros_like(e_in)
            for r in range(self.n_loops):
                s = self.inject(torch.cat([s, e_in], dim=-1)) + self.loop_emb[r]
                for blk in self.core:
                    s = blk(s, kv_buf=kv_bufs[ki], start_pos=0)
                    ki += 1
            h = s
            for blk in self.coda:
                h = blk(h, kv_buf=kv_bufs[ki], start_pos=0)
                ki += 1
            nxt = self.head(self.ln_f(h[:, -1:])).argmax(dim=-1)
            out_toks = [nxt]
            cur_pos = L0

            for _ in range(n_new - 1):
                h = self.tok(nxt) + self.pos[:, cur_pos : cur_pos + 1]
                ki = 0
                for blk in self.prelude:
                    h = blk(h, kv_buf=kv_bufs[ki], start_pos=cur_pos)
                    ki += 1
                e_in = h
                s = torch.zeros_like(e_in)
                for r in range(self.n_loops):
                    s = self.inject(torch.cat([s, e_in], dim=-1)) + self.loop_emb[r]
                    for blk in self.core:
                        s = blk(s, kv_buf=kv_bufs[ki], start_pos=cur_pos)
                        ki += 1
                h = s
                for blk in self.coda:
                    h = blk(h, kv_buf=kv_bufs[ki], start_pos=cur_pos)
                    ki += 1
                nxt = self.head(self.ln_f(h)).argmax(dim=-1)
                out_toks.append(nxt)
                cur_pos += 1
        return torch.cat([prefix] + out_toks, dim=1)


# ============================================================================
# Arms 3 & 4: ~27.4M Adaptive-Depth (20L -> 8L, Par4 + Lossless SpecVerify)
# ============================================================================
class Par4LookaheadDraftHead(nn.Module):
    """Lightweight parallel 3-lookahead draft head conditioned on `(h_t, tok(d_0))`.

    Together with exact trunk token `d_0 = argmax(head(h_t))`, forms a 4-token block
    `[d_0, d_1, d_2, d_3]` used for BOTH:
      - Arm 3 (Raw Par4): emit all 4 tokens per 8L step with zero rollback
      - Arm 4 (Lossless Par4_SpecVerify): verify `[d_0, d_1, d_2, d_3]` in ONE parallel
        8L trunk pass with O(1) KV rollback -> mathematically 100.0% bit-exact!
    """

    def __init__(self, d_model: int = 512, vocab_size: int = VOCAB_SIZE, d_mid: int = 256, n_extra: int = 3):
        super().__init__()
        self.n_extra = n_extra
        self.in_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.adapters = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_model, eps=1e-5),
                nn.Linear(d_model, d_mid),
                nn.GELU(approximate="tanh"),
                nn.Linear(d_mid, d_model),
            )
            for _ in range(n_extra)
        ])
        self.ln_out = nn.LayerNorm(d_model, eps=1e-5)
        self.out_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, h_t: torch.Tensor, e0: torch.Tensor) -> torch.Tensor:
        # h_t, e0: [..., D] -> returns [..., 3, V]
        ctx = self.in_proj(torch.cat([h_t, e0], dim=-1))
        outs = [self.ln_out(h_t + ad(ctx)) for ad in self.adapters]
        return self.out_head(torch.stack(outs, dim=-2))


class AdaptiveDepthPar4CodeJEPA(nn.Module):
    """Adaptive-Depth 20L->8L Code-JEPA supporting Raw Par4 AND exact Lossless Par4_SpecVerify."""

    def __init__(
        self,
        d_model: int = 512,
        n_head: int = 8,
        d_ff: int = 2048,
        max_loops: int = 4,
        max_seq_len: int = SEQ_LEN_A,
        prompt_len: int = PROMPT_LEN_A,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.max_loops = max_loops
        self.prompt_len = prompt_len
        self.tok = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_seq_len + 32, d_model) * 0.02)
        self.prelude = nn.ModuleList([FastTransformerBlock(d_model, n_head, d_ff=d_ff) for _ in range(2)])
        self.core = nn.ModuleList([FastTransformerBlock(d_model, n_head, d_ff=d_ff) for _ in range(4)])
        self.coda = nn.ModuleList([FastTransformerBlock(d_model, n_head, d_ff=d_ff) for _ in range(2)])
        self.inject = nn.Linear(2 * d_model, d_model)
        self.loop_emb = nn.Parameter(torch.randn(max_loops, 1, 1, d_model) * 0.02)
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.head = nn.Linear(d_model, VOCAB_SIZE, bias=False)
        self.par4_draft = Par4LookaheadDraftHead(d_model=d_model, vocab_size=VOCAB_SIZE, d_mid=256, n_extra=3)
        # Train-only auxiliary LLM-JEPA block predictor
        self.jepa_pred = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def count_params(self) -> Dict[str, int]:
        tot = sum(p.numel() for p in self.parameters())
        tr_only = sum(p.numel() for p in self.jepa_pred.parameters())
        return {"total_params": tot, "inference_params": tot - tr_only}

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

    def _compute_par4_lookahead_loss(
        self, h: torch.Tensor, y_targets: torch.Tensor, stride: int = 1
    ) -> torch.Tensor:
        """Train Par4 draft head at every valid offset so SpecVerify works at ANY rollback offset!

        h: [B, T, D] where h[:, t] predicts y_targets[:, t] = d_0,
           and par4_draft(h[:, t], tok(d_0)) predicts [y_targets[:, t+1], y_targets[:, t+2], y_targets[:, t+3]].
        """
        T = h.shape[1]
        max_t = T - 3
        if max_t <= 0:
            return h.new_zeros(())
        pos = torch.arange(0, max_t, stride, device=h.device)
        h_sel = h[:, pos, :]                         # [B, M, D]
        d0 = y_targets[:, pos]                       # [B, M]
        e0 = self.tok(d0).detach()                   # detach so Par4 never perturbs main tok_emb
        draft_logits = self.par4_draft(h_sel, e0)    # [B, M, 3, V]
        weights = (1.0, 0.85, 0.70)
        loss = h.new_zeros(())
        for k in range(3):
            tgt_k = y_targets[:, pos + (k + 1)]
            loss = loss + weights[k] * F.cross_entropy(
                draft_logits[:, :, k, :].reshape(-1, VOCAB_SIZE), tgt_k.reshape(-1)
            )
        return loss / sum(weights)

    def training_step_uniform(self, x: torch.Tensor, n_loops: int) -> Tuple[torch.Tensor, dict]:
        B, L = x.shape
        logits, h = self.forward_with_depth(x[:, :-1], n_loops=n_loops)
        y_all = x[:, 1:]
        loss_lm = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y_all.reshape(-1))
        loss_tgt = F.cross_entropy(
            logits[:, self.prompt_len - 1 :].reshape(-1, VOCAB_SIZE),
            x[:, self.prompt_len :].reshape(-1),
        )
        # Par4 loss on subsampled prompt + EVERY target position!
        loss_par_p = self._compute_par4_lookahead_loss(h[:, : self.prompt_len], y_all[:, : self.prompt_len], stride=4)
        loss_par_t = self._compute_par4_lookahead_loss(
            h[:, self.prompt_len - 1 :], x[:, self.prompt_len :], stride=1
        )
        # Auxiliary block-level LLM-JEPA loss
        M = (L - 1) // BLK
        zb = h[:, : M * BLK].view(B, M, BLK, self.d_model).mean(dim=2)
        loss_jepa = 1.0 - F.cosine_similarity(self.jepa_pred(zb[:, :-1]), zb[:, 1:].detach(), dim=-1).mean()

        loss = loss_lm + 2.0 * loss_tgt + 0.5 * loss_par_p + 1.5 * loss_par_t + 0.1 * loss_jepa
        return loss, {
            "lm": float(loss_lm.detach()),
            "tgt": float(loss_tgt.detach()),
            "par": float(loss_par_t.detach()),
            "jepa": float(loss_jepa.detach()),
        }

    def training_step_adaptive_split(
        self, x: torch.Tensor, prefill_loops: int = 4, decode_loops: int = 1
    ) -> Tuple[torch.Tensor, dict]:
        """Exact train-time alignment for 20L (R=4) prompt prefill -> 8L (R=1) decode + Par4!"""
        B, L = x.shape
        P = self.prompt_len
        prefix = x[:, :P]
        tgt_in = x[:, P : L - 1]
        tgt_out = x[:, P:L]
        T_tgt = tgt_in.shape[1]

        # 1. Deep 20L (R=4) prompt prefill
        h_p = self.tok(prefix) + self.pos[:, :P]
        kvs_pre, kvs_core_all, kvs_coda = [], [], []
        for blk in self.prelude:
            h_p, kv = blk(h_p, is_causal=True, return_kv=True)
            kvs_pre.append(kv)
        e_in = h_p
        s = torch.zeros_like(e_in)
        for r in range(prefill_loops):
            s = self.inject(torch.cat([s, e_in], dim=-1)) + self.loop_emb[r]
            lkvs = []
            for blk in self.core:
                s, kv = blk(s, is_causal=True, return_kv=True)
                lkvs.append(kv)
            kvs_core_all.append(lkvs)
        h_p = s
        for blk in self.coda:
            h_p, kv = blk(h_p, is_causal=True, return_kv=True)
            kvs_coda.append(kv)
        h_p_norm = self.ln_f(h_p)

        p_logits = self.head(h_p_norm[:, :-1])
        loss_lm_p = F.cross_entropy(p_logits.reshape(-1, VOCAB_SIZE), prefix[:, 1:].reshape(-1))
        M_p = P // BLK
        zb_p = h_p_norm.view(B, M_p, BLK, self.d_model).mean(dim=2)
        loss_jepa = 1.0 - F.cosine_similarity(self.jepa_pred(zb_p[:, :-1]), zb_p[:, 1:].detach(), dim=-1).mean()

        # 2. Fast 8L (R=1) target decode attending to deep 20L prompt KV cache
        h_t = self.tok(tgt_in) + self.pos[:, P : P + T_tgt]
        m_past = torch.zeros(T_tgt, P, device=x.device, dtype=h_t.dtype)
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

        # Combine pos P-1 (20L prefill) + pos P..L-2 (8L decode) -> exact TARGET_LEN positions!
        h_cat = torch.cat([h_p_norm[:, -1:], h_t_norm], dim=1)
        tgt_logits = self.head(h_cat)
        loss_tgt = F.cross_entropy(tgt_logits.reshape(-1, VOCAB_SIZE), tgt_out.reshape(-1))
        loss_par_t = self._compute_par4_lookahead_loss(h_cat, tgt_out, stride=1)

        loss = loss_lm_p + 2.0 * loss_tgt + 2.0 * loss_par_t + 0.1 * loss_jepa
        return loss, {
            "lm": float(loss_lm_p.detach()),
            "tgt": float(loss_tgt.detach()),
            "par": float(loss_par_t.detach()),
            "jepa": float(loss_jepa.detach()),
        }

    def _prefill_20l_to_8l_kv(
        self,
        prefix: torch.Tensor,
        max_new: int,
        prefill_loops: int,
        decode_loops: int,
        kv_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]], List[int]]:
        """Run 20L (R=4) prefill ONCE and populate the 8L active pre-allocated KV buffers!"""
        B, L0 = prefix.shape
        device = prefix.device
        max_len = L0 + max_new + 16
        n_active = 2 + 4 * decode_loops + 2
        kv_bufs = _alloc_kv_buffers(
            n_active, B, self.n_head, max_len, self.d_model // self.n_head, device, kv_dtype
        )
        active_loop_ids = list(range(prefill_loops - decode_loops, prefill_loops))
        active_loop_set = {rid: idx for idx, rid in enumerate(active_loop_ids)}

        h = self.tok(prefix) + self.pos[:, :L0]
        # Prelude -> kv_bufs[0..1]
        for li, blk in enumerate(self.prelude):
            h = blk(h, kv_buf=kv_bufs[li], start_pos=0)
        e_in = h
        s = torch.zeros_like(e_in)
        for r in range(prefill_loops):
            s = self.inject(torch.cat([s, e_in], dim=-1)) + self.loop_emb[r]
            if r in active_loop_set:
                ri = active_loop_set[r]
                base = 2 + 4 * ri
                for li, blk in enumerate(self.core):
                    s = blk(s, kv_buf=kv_bufs[base + li], start_pos=0)
            else:
                for blk in self.core:
                    s = blk(s, is_causal=True)
        h = s
        coda_base = 2 + 4 * decode_loops
        for li, blk in enumerate(self.coda):
            h = blk(h, kv_buf=kv_bufs[coda_base + li], start_pos=0)
        h_last = self.ln_f(h[:, -1, :])  # [B, D]
        return h_last, kv_bufs, active_loop_ids

    def _decode_8l_step(
        self,
        toks: torch.Tensor,
        kv_bufs: List[Tuple[torch.Tensor, torch.Tensor]],
        start_pos: int,
        active_loop_ids: List[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run `T` tokens (`T=1` or `T=4`) through the exact 8L decode trunk using pre-allocated KV buffers."""
        B, T = toks.shape
        device = toks.device
        h = self.tok(toks) + self.pos[:, start_pos : start_pos + T]
        attn_mask = None
        if T > 1:
            k_pos = torch.arange(start_pos + T, device=device)
            q_pos = start_pos + torch.arange(T, device=device).unsqueeze(1)
            attn_mask = k_pos.unsqueeze(0) <= q_pos  # bool [T, start_pos + T]

        ki = 0
        for blk in self.prelude:
            h = blk(h, attn_mask=attn_mask, kv_buf=kv_bufs[ki], start_pos=start_pos)
            ki += 1
        e_in = h
        s = torch.zeros_like(e_in)
        for r_id in active_loop_ids:
            s = self.inject(torch.cat([s, e_in], dim=-1)) + self.loop_emb[r_id]
            for blk in self.core:
                s = blk(s, attn_mask=attn_mask, kv_buf=kv_bufs[ki], start_pos=start_pos)
                ki += 1
        h = s
        for blk in self.coda:
            h = blk(h, attn_mask=attn_mask, kv_buf=kv_bufs[ki], start_pos=start_pos)
            ki += 1
        h = self.ln_f(h)
        return self.head(h), h

    @torch.no_grad()
    def generate_adaptive_1tok_kv(
        self,
        prefix: torch.Tensor,
        n_new: int = TARGET_LEN_A,
        prefill_loops: int = 4,
        decode_loops: int = 1,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Exact 1-token greedy reference output of the 20L->8L Adaptive trunk (for lossless proof!)."""
        device = prefix.device
        L0 = prefix.shape[1]
        kv_dtype = dtype if dtype is not None else (torch.bfloat16 if device.type == "cuda" else torch.float32)
        use_amp = (device.type == "cuda" and kv_dtype != torch.float32)
        with torch.amp.autocast(device_type=device.type, dtype=kv_dtype, enabled=use_amp):
            h_last, kv_bufs, active_loop_ids = self._prefill_20l_to_8l_kv(
                prefix, n_new, prefill_loops, decode_loops, kv_dtype
            )
            cur_tok = self.head(h_last).argmax(dim=-1)  # [B]
            generated = [cur_tok]
            kv_len = L0
            for _ in range(n_new - 1):
                logits, _ = self._decode_8l_step(cur_tok.unsqueeze(1), kv_bufs, kv_len, active_loop_ids)
                kv_len += 1
                cur_tok = logits[:, 0, :].argmax(dim=-1)
                generated.append(cur_tok)
        return torch.cat([prefix, torch.stack(generated, dim=1)], dim=1)

    @torch.no_grad()
    def generate_adaptive_par4_raw_kv(
        self,
        prefix: torch.Tensor,
        n_new: int = TARGET_LEN_A,
        prefill_loops: int = 4,
        decode_loops: int = 1,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Arm 3: Raw Adaptive 20L->8L Par4 block emission (4 tokens per 8L step, zero rollback)."""
        assert n_new % BLK == 0
        n_blocks = n_new // BLK
        device = prefix.device
        L0 = prefix.shape[1]
        kv_dtype = dtype if dtype is not None else (torch.bfloat16 if device.type == "cuda" else torch.float32)
        use_amp = (device.type == "cuda" and kv_dtype != torch.float32)
        with torch.amp.autocast(device_type=device.type, dtype=kv_dtype, enabled=use_amp):
            h_last, kv_bufs, active_loop_ids = self._prefill_20l_to_8l_kv(
                prefix, n_new, prefill_loops, decode_loops, kv_dtype
            )
            d0 = self.head(h_last).argmax(dim=-1)                        # [B]
            d123 = self.par4_draft(h_last, self.tok(d0)).argmax(dim=-1)  # [B, 3]
            cur_blk = torch.cat([d0.unsqueeze(1), d123], dim=1)          # [B, 4]
            out_blocks = [prefix, cur_blk]
            kv_len = L0
            for _ in range(n_blocks - 1):
                _, h_blk = self._decode_8l_step(cur_blk, kv_bufs, kv_len, active_loop_ids)
                kv_len += BLK
                h_last = h_blk[:, -1, :]
                d0 = self.head(h_last).argmax(dim=-1)
                d123 = self.par4_draft(h_last, self.tok(d0)).argmax(dim=-1)
                cur_blk = torch.cat([d0.unsqueeze(1), d123], dim=1)
                out_blocks.append(cur_blk)
        return torch.cat(out_blocks, dim=1)

    @torch.no_grad()
    def generate_adaptive_par4_spec_kv(
        self,
        prefix: torch.Tensor,
        n_new: int = TARGET_LEN_A,
        prefill_loops: int = 4,
        decode_loops: int = 1,
        dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Arm 4: Mathematically 100% lossless Adaptive 20L->8L Par4 Speculative Verification (B=1).

        Drafts 3 lookahead tokens `[d_1, d_2, d_3]` alongside exact `cur_tok` (`d_0`), verifies
        all 4 tokens `[cur_tok, d_1, d_2, d_3]` in ONE parallel 8L trunk pass, accepts longest
        exact greedy prefix + guaranteed exact bonus/correction token (1..4 tok/step), and
        performs O(1) KV-cache rollback!
        """
        assert prefix.shape[0] == 1, "Exact prefix-rollback SpecVerify operates at batch_size=1"
        device = prefix.device
        L0 = prefix.shape[1]
        kv_dtype = dtype if dtype is not None else (torch.bfloat16 if device.type == "cuda" else torch.float32)
        use_amp = (device.type == "cuda" and kv_dtype != torch.float32)

        accepted_full: List[int] = []
        accepted_code: List[int] = []
        pos_matches_full = [0, 0, 0]
        pos_matches_code = [0, 0, 0]
        n_steps_full = 0
        n_steps_code = 0
        hit_pad = False

        with torch.amp.autocast(device_type=device.type, dtype=kv_dtype, enabled=use_amp):
            h_last, kv_bufs, active_loop_ids = self._prefill_20l_to_8l_kv(
                prefix, n_new, prefill_loops, decode_loops, kv_dtype
            )
            cur_tok = self.head(h_last).argmax(dim=-1)  # [1]
            t0_int = int(cur_tok.item())
            generated: List[int] = [t0_int]
            if t0_int == PAD_ID:
                hit_pad = True
            kv_len = L0

            while len(generated) < n_new:
                draft = self.par4_draft(h_last, self.tok(cur_tok)).argmax(dim=-1)  # [1, 3]
                cand = torch.cat([cur_tok.unsqueeze(1), draft], dim=1)             # [1, 4]

                ver_logits, ver_h = self._decode_8l_step(cand, kv_bufs, kv_len, active_loop_ids)
                ver_pred = ver_logits.argmax(dim=-1)  # [1, 4] -> [t1, t2, t3, t4]

                d_list = draft[0].tolist()
                t_list = ver_pred[0].tolist()
                k = 0
                for j in range(3):
                    if d_list[j] == t_list[j]:
                        k += 1
                        pos_matches_full[j] += 1
                        if not hit_pad:
                            pos_matches_code[j] += 1
                    else:
                        break

                new_toks = d_list[:k] + [t_list[k]]
                generated.extend(new_toks)
                accepted_full.append(k + 1)
                n_steps_full += 1
                if not hit_pad:
                    accepted_code.append(k + 1)
                    n_steps_code += 1
                    if PAD_ID in new_toks:
                        hit_pad = True

                # O(1) KV cache rollback!
                kv_len += k + 1
                cur_tok = ver_pred[:, k]
                h_last = ver_h[:, k, :]

        gen_tensor = torch.tensor(generated[:n_new], device=device, dtype=torch.long).unsqueeze(0)
        out = torch.cat([prefix, gen_tensor], dim=1)
        stats = {
            "n_verify_steps": n_steps_full,
            "mean_accepted_full": float(np.mean(accepted_full)) if accepted_full else 1.0,
            "mean_accepted_code": float(np.mean(accepted_code)) if accepted_code else 1.0,
            "accepted_counts_code": accepted_code,
            "accepted_counts_full": accepted_full,
            "accept_rate_per_pos_full": [m / max(n_steps_full, 1) for m in pos_matches_full],
            "accept_rate_per_pos_code": [m / max(n_steps_code, 1) for m in pos_matches_code],
        }
        return out, stats


# ============================================================================
# Experiment B: Trace-Aligned Latent JEPA for Silent EXEC
# ============================================================================
class TraceStateEncoder(nn.Module):
    """Lightweight train-only encoder for serialized intermediate loop traces."""

    def __init__(self, d_model: int = 512, n_head: int = 8, max_len: int = TRACE_STR_LEN):
        super().__init__()
        self.tok = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_len + 4, d_model) * 0.02)
        self.blocks = nn.ModuleList([FastTransformerBlock(d_model, n_head, d_ff=d_model * 2) for _ in range(2)])
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.recon_head = nn.Linear(d_model, VOCAB_SIZE, bias=False)

    def encode_and_recon(self, trace_toks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # trace_toks: [N, L_t] -> returns (pooled_z [N, D], recon_logits [N, L_t, V])
        L = trace_toks.shape[1]
        h = self.tok(trace_toks) + self.pos[:, :L]
        for blk in self.blocks:
            h = blk(h, is_causal=True)
        h = self.ln_f(h)
        # Mask out PAD tokens for clean mean pooling
        valid = (trace_toks != PAD_ID).float().unsqueeze(-1)
        pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return pooled, self.recon_head(h)


class TraceAlignedExecJEPA(nn.Module):
    """20L Recurrent-Depth Code-JEPA (2L Prelude + 4L Core x 4 + 2L Coda) with optional
    train-only Trace-Aligned Latent JEPA (EMA TraceEncoder + InfoNCE + Cosine + SIGReg).

    At inference time, ALL trace modules are unused / discarded -> 100% SILENT 0-CoT EXEC!
    """

    def __init__(
        self,
        d_model: int = 512,
        n_head: int = 8,
        d_ff: int = 2048,
        n_loops: int = N_TRACE_STEPS,
        use_trace_alignment: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.n_loops = n_loops
        self.use_trace_alignment = use_trace_alignment
        self.backbone = RecurrentDepthCodeJEPA(
            d_model=d_model,
            n_head=n_head,
            d_ff=d_ff,
            n_loops=n_loops,
            max_seq_len=SEQ_LEN_B,
            prompt_len=PROMPT_LEN_B,
        )
        if use_trace_alignment:
            # Train-only latent predictors mapping each recurrent core state s_r[:, P-1] -> trace latent space
            self.trace_preds = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(d_model, eps=1e-5),
                    nn.Linear(d_model, d_model),
                    nn.GELU(),
                    nn.Linear(d_model, d_model),
                )
                for _ in range(n_loops)
            ])
            # Online trace encoder (learns structured numerical trace representation via LM + SIGReg)
            self.trace_enc_online = TraceStateEncoder(d_model=d_model, n_head=n_head, max_len=TRACE_STR_LEN)
            # EMA target trace encoder (stop-grad target for JEPA alignment!)
            self.trace_enc_ema = copy.deepcopy(self.trace_enc_online)
            for p in self.trace_enc_ema.parameters():
                p.requires_grad_(False)
            self.sigreg = EppsPulleySIGReg(num_slices=512, num_knots=17, t_max=3.0)
        else:
            self.trace_preds = None
            self.trace_enc_online = None
            self.trace_enc_ema = None
            self.sigreg = None

    def count_params(self) -> Dict[str, int]:
        bb = self.backbone.count_params()
        tot = sum(p.numel() for p in self.parameters())
        return {"total_params": tot, "inference_params": bb["inference_params"]}

    @torch.no_grad()
    def update_ema(self, decay: float = 0.99) -> None:
        if not self.use_trace_alignment or self.trace_enc_ema is None or self.trace_enc_online is None:
            return
        for p_ema, p_on in zip(self.trace_enc_ema.parameters(), self.trace_enc_online.parameters()):
            p_ema.data.mul_(decay).add_(p_on.data, alpha=1.0 - decay)

    def training_step(
        self, x: torch.Tensor, trace_toks: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, dict]:
        B, L = x.shape
        logits, h, loop_states = self.backbone.forward(
            x[:, :-1], return_latent=True, return_loop_states=True
        )
        loss_lm = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), x[:, 1:].reshape(-1))
        # Extra focus on the 4-char signed answer tokens [PROMPT_LEN_B .. PROMPT_LEN_B + 4]!
        loss_tgt = F.cross_entropy(
            logits[:, PROMPT_LEN_B - 1 :].reshape(-1, VOCAB_SIZE),
            x[:, PROMPT_LEN_B :].reshape(-1),
        )
        loss_ans = F.cross_entropy(
            logits[:, PROMPT_LEN_B - 1 : PROMPT_LEN_B + 3].reshape(-1, VOCAB_SIZE),
            x[:, PROMPT_LEN_B : PROMPT_LEN_B + 4].reshape(-1),
        )
        M = (L - 1) // BLK
        zb = h[:, : M * BLK].view(B, M, BLK, self.d_model).mean(dim=2)
        loss_jepa_blk = 1.0 - F.cosine_similarity(
            self.backbone.jepa_pred(zb[:, :-1]), zb[:, 1:].detach(), dim=-1
        ).mean()

        loss = loss_lm + 2.0 * loss_tgt + 1.5 * loss_ans + 0.1 * loss_jepa_blk
        stats = {
            "lm": float(loss_lm.detach()),
            "ans": float(loss_ans.detach()),
            "jepa_blk": float(loss_jepa_blk.detach()),
            "infonce": 0.0,
            "cos_tr": 0.0,
            "sigreg": 0.0,
        }

        if self.use_trace_alignment and trace_toks is not None:
            # trace_toks: [B, 4, TRACE_STR_LEN]
            # 1. Train online TraceStateEncoder with next-char reconstruction on serialized trace strings
            flat_tr = trace_toks.view(B * self.n_loops, TRACE_STR_LEN)
            z_on, recon_logits = self.trace_enc_online.encode_and_recon(flat_tr[:, :-1])
            loss_tr_lm = F.cross_entropy(
                recon_logits.reshape(-1, VOCAB_SIZE),
                flat_tr[:, 1:].reshape(-1),
                ignore_index=PAD_ID,
            )
            # 2. Compute frozen EMA target embeddings for each of the 4 execution checkpoints!
            with torch.no_grad():
                z_ema_flat, _ = self.trace_enc_ema.encode_and_recon(flat_tr[:, :-1])
                z_ema = z_ema_flat.view(B, self.n_loops, self.d_model).detach()

            # 3. Align recurrent core pass r -> EMA trace state r via InfoNCE + Cosine + SIGReg!
            loss_infonce = x.new_zeros((), dtype=torch.float32)
            loss_cos_tr = x.new_zeros((), dtype=torch.float32)
            pred_stack = []
            labels = torch.arange(B, device=x.device)
            temp = 0.07
            for r in range(self.n_loops):
                # Prompt-end latent state at recurrent iteration r (exact moment before silent emission!)
                s_r = loop_states[r][:, PROMPT_LEN_B - 1, :]  # [B, D]
                p_r = self.trace_preds[r](s_r)                # [B, D]
                pred_stack.append(p_r)

                p_n = F.normalize(p_r.float(), dim=-1)
                z_n = F.normalize(z_ema[:, r, :].float(), dim=-1)
                loss_cos_tr = loss_cos_tr + (1.0 - (p_n * z_n).sum(dim=-1)).mean()
                sim = (p_n @ z_n.T) / temp
                loss_infonce = loss_infonce + F.cross_entropy(sim, labels)

            loss_infonce = loss_infonce / float(self.n_loops)
            loss_cos_tr = loss_cos_tr / float(self.n_loops)

            # Epps-Pulley SIGReg on stacked predicted latent states + online trace encoder outputs
            all_pred_z = torch.cat(pred_stack, dim=0)
            loss_sig = 0.5 * (self.sigreg(all_pred_z) + self.sigreg(z_on))

            loss = loss + 0.35 * loss_tr_lm + 0.25 * loss_infonce + 0.35 * loss_cos_tr + 0.02 * loss_sig
            stats["infonce"] = float(loss_infonce.detach())
            stats["cos_tr"] = float(loss_cos_tr.detach())
            stats["sigreg"] = float(loss_sig.detach())

        return loss, stats

    @torch.no_grad()
    def generate_silent_kv(self, prefix: torch.Tensor, n_new: int = TARGET_LEN_B) -> torch.Tensor:
        """Pure silent 0-CoT inference via the 20L recurrent backbone only!"""
        return self.backbone.generate_kv(prefix, n_new=n_new)

    @torch.no_grad()
    def extract_prompt_latents(self, prefix: torch.Tensor) -> torch.Tensor:
        _, h = self.backbone.forward(prefix, return_latent=True)
        return h[:, -1, :]


# ============================================================================
# Evaluation Utilities (Experiment A: Real MBPP, ID, LOFO-OOD, LEN-OOD, SpecVerify)
# ============================================================================
@torch.no_grad()
def _generate_dataset_batched(
    gen_fn: Callable[[torch.Tensor], torch.Tensor],
    tokens: torch.Tensor,
    prompt_len: int,
    target_len: int,
    batch_size: int = 32,
) -> np.ndarray:
    n = len(tokens)
    if n == 0:
        return np.zeros((0, target_len), dtype=np.int64)
    outs = []
    for b0 in range(0, n, batch_size):
        b1 = min(b0 + batch_size, n)
        out = gen_fn(tokens[b0:b1, :prompt_len])
        outs.append(out[:, prompt_len : prompt_len + target_len].detach().cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def _generate_dataset_spec_b1(
    model: AdaptiveDepthPar4CodeJEPA,
    tokens: torch.Tensor,
    prompt_len: int,
    target_len: int,
    prefill_loops: int = 4,
    decode_loops: int = 1,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    n = len(tokens)
    if n == 0:
        return np.zeros((0, target_len), dtype=np.int64), {
            "alpha_bar_code": 1.0,
            "alpha_bar_full": 1.0,
            "accept_dist_code": [1.0, 0.0, 0.0, 0.0],
            "accept_rate_per_pos_code": [0.0, 0.0, 0.0],
        }
    outs = []
    acc_code_all: List[int] = []
    acc_full_all: List[int] = []
    pos_code_all: List[List[float]] = []
    for i in range(n):
        out, st = model.generate_adaptive_par4_spec_kv(
            tokens[i : i + 1, :prompt_len],
            n_new=target_len,
            prefill_loops=prefill_loops,
            decode_loops=decode_loops,
        )
        outs.append(out[:, prompt_len : prompt_len + target_len].detach().cpu().numpy())
        acc_code_all.extend(st["accepted_counts_code"])
        acc_full_all.extend(st["accepted_counts_full"])
        pos_code_all.append(st["accept_rate_per_pos_code"])

    dist_code = [
        float(np.mean([c == k for c in acc_code_all])) if acc_code_all else (1.0 if k == 1 else 0.0)
        for k in (1, 2, 3, 4)
    ]
    return np.concatenate(outs, axis=0), {
        "alpha_bar_code": round(float(np.mean(acc_code_all)) if acc_code_all else 1.0, 4),
        "alpha_bar_full": round(float(np.mean(acc_full_all)) if acc_full_all else 1.0, 4),
        "accept_dist_code": [round(v, 4) for v in dist_code],
        "accept_rate_per_pos_code": [round(float(np.mean([r[j] for r in pos_code_all])), 4) for j in range(3)],
        "n_code_steps": len(acc_code_all),
    }


def _score_synth_fix(preds: np.ndarray, meta: List[dict], max_examples: int = 4) -> Dict[str, Any]:
    n = len(meta)
    passed_cnt, syn_cnt, exact_cnt = 0, 0, 0
    examples = []
    for i in range(n):
        patch_str = decode_ascii(preds[i], stop_at_pad=True).strip()
        passed, syn_ok = verify_synth_patch_unit_tests(patch_str, meta[i]["tests"])
        passed_cnt += int(passed)
        syn_cnt += int(syn_ok)
        exact_cnt += int(patch_str == meta[i]["fix"])
        if len(examples) < max_examples:
            examples.append({
                "bug": meta[i]["bug"],
                "gt_fix": meta[i]["fix"],
                "pred_patch": patch_str,
                "syntax_ok": syn_ok,
                "exec_pass_at_1": passed,
            })
    return {
        "n_eval": n,
        "exec_pass_at_1": round(passed_cnt / max(n, 1), 4),
        "syntax_valid": round(syn_cnt / max(n, 1), 4),
        "string_exact": round(exact_cnt / max(n, 1), 4),
        "examples": examples,
    }


def _score_mbpp_fix(preds: np.ndarray, meta: List[dict], max_examples: int = 8) -> Dict[str, Any]:
    n = len(meta)
    passed_cnt, syn_cnt, exact_cnt, loc_ok_cnt = 0, 0, 0, 0
    by_kind_ok: Dict[str, int] = {}
    by_kind_tot: Dict[str, int] = {}
    examples = []
    passed_examples = []

    for i in range(n):
        m = meta[i]
        pred_str = decode_ascii(preds[i], stop_at_pad=True).split("\n", 1)[0].rstrip("\r")
        passed, syn_ok, patched_code = verify_mbpp_line_patch(
            m["buggy_code"], pred_str, m["test_list"], setup_code=m["setup_code"]
        )
        loc_match = pred_str.startswith(f"L{m['line_num']}:")
        passed_cnt += int(passed)
        syn_cnt += int(syn_ok)
        loc_ok_cnt += int(loc_match)
        exact_cnt += int(pred_str.strip() == m["target"].strip())
        bk = m["bug_kind"]
        by_kind_tot[bk] = by_kind_tot.get(bk, 0) + 1
        by_kind_ok[bk] = by_kind_ok.get(bk, 0) + int(passed)

        rec = {
            "task_id": m["task_id"],
            "bug_kind": bk,
            "bug_line": f"L{m['line_num']}: {m['bug_line']}",
            "gt_patch": m["target"],
            "pred_patch": pred_str,
            "failing_assert": m["failing_assert"],
            "n_real_tests": len(m["test_list"]),
            "syntax_ok": syn_ok,
            "exec_pass_at_1": passed,
        }
        if passed and len(passed_examples) < max_examples // 2:
            passed_examples.append(rec)
        if len(examples) < max_examples:
            examples.append(rec)

    # Prioritize showing real passing MBPP examples first alongside diverse samples
    merged_examples = passed_examples + [e for e in examples if e not in passed_examples][: max_examples - len(passed_examples)]
    return {
        "n_eval": n,
        "exec_pass_at_1": round(passed_cnt / max(n, 1), 4),
        "syntax_valid": round(syn_cnt / max(n, 1), 4),
        "line_loc_acc": round(loc_ok_cnt / max(n, 1), 4),
        "string_exact": round(exact_cnt / max(n, 1), 4),
        "by_bug_kind": {
            k: round(by_kind_ok.get(k, 0) / max(by_kind_tot[k], 1), 4) for k in sorted(by_kind_tot)
        },
        "examples": merged_examples,
    }


def _score_exec(preds: np.ndarray, meta: List[dict]) -> Dict[str, Any]:
    n = len(meta)
    exact_cnt = 0
    char_ok = 0
    char_tot = 0
    abs_errs: List[float] = []
    within_5 = 0
    for i in range(n):
        pred_str = decode_ascii(preds[i, :4], stop_at_pad=False)
        gt_str = meta[i]["answer_str"]
        exact_cnt += int(pred_str == gt_str)
        for cp, cg in zip(pred_str, gt_str):
            char_ok += int(cp == cg)
            char_tot += 1
        try:
            pval = int(pred_str)
            err = abs(pval - int(meta[i]["answer"]))
            abs_errs.append(float(err))
            if err <= 5:
                within_5 += 1
        except Exception:
            pass
    return {
        "n_eval": n,
        "exact_match": round(exact_cnt / max(n, 1), 4),
        "char_acc": round(char_ok / max(char_tot, 1), 4),
        "parse_rate": round(len(abs_errs) / max(n, 1), 4),
        "mae": round(float(np.mean(abs_errs)) if abs_errs else 999.0, 2),
        "within_5_acc": round(within_5 / max(n, 1), 4),
    }


@torch.no_grad()
def benchmark_interactive_kv_throughput(
    gen_b1_fn: Callable[[torch.Tensor], torch.Tensor],
    prompts: torch.Tensor,
    n_prompts: int = 32,
    n_new: int = TARGET_LEN_A,
) -> Dict[str, float]:
    """Measure true B=1 interactive KV-cached wall-clock throughput (apples-to-apples across all 4 arms!)."""
    n_p = min(n_prompts, len(prompts))
    # Warmup
    _ = gen_b1_fn(prompts[0:1, :PROMPT_LEN_A])
    _sync_cuda()

    t0 = time.perf_counter()
    for i in range(n_p):
        _ = gen_b1_fn(prompts[i : i + 1, :PROMPT_LEN_A])
    _sync_cuda()
    elapsed = max(time.perf_counter() - t0, 1e-9)
    tok_per_s = float(n_p * n_new) / elapsed
    return {
        "n_prompts": n_p,
        "elapsed_s": round(elapsed, 4),
        "kv_b1_tok_per_s": round(tok_per_s, 1),
    }


@torch.no_grad()
def verify_par4_spec_lossless_exactness(
    model: AdaptiveDepthPar4CodeJEPA,
    prompts: torch.Tensor,
    n_check: int = 16,
    n_new: int = TARGET_LEN_A,
) -> Dict[str, Any]:
    """Prove 100.0% token-for-token exact agreement between `Par4_SpecVerify` and 1-tok greedy trunk."""
    model.eval()
    n_c = min(n_check, len(prompts))
    # 1. Native dtype check (BF16 on GPU, FP32 on CPU)
    native_dtype = torch.bfloat16 if DEVICE.type == "cuda" else torch.float32
    matched_toks_nat = 0
    exact_prompts_nat = 0
    tot_toks = n_c * n_new
    for i in range(n_c):
        p = prompts[i : i + 1, :PROMPT_LEN_A]
        ref = model.generate_adaptive_1tok_kv(p, n_new=n_new, dtype=native_dtype)
        spec, _ = model.generate_adaptive_par4_spec_kv(p, n_new=n_new, dtype=native_dtype)
        eq = (ref[:, PROMPT_LEN_A:] == spec[:, PROMPT_LEN_A:])
        matched_toks_nat += int(eq.sum().item())
        if bool(eq.all().item()):
            exact_prompts_nat += 1

    # 2. Strict FP32 bit-exactness verification (immune to BF16 SDPA kernel tie-flip)
    n_fp32 = min(8, n_c)
    matched_toks_f32 = 0
    exact_prompts_f32 = 0
    for i in range(n_fp32):
        p = prompts[i : i + 1, :PROMPT_LEN_A]
        ref32 = model.generate_adaptive_1tok_kv(p, n_new=n_new, dtype=torch.float32)
        spec32, _ = model.generate_adaptive_par4_spec_kv(p, n_new=n_new, dtype=torch.float32)
        eq32 = (ref32[:, PROMPT_LEN_A:] == spec32[:, PROMPT_LEN_A:])
        matched_toks_f32 += int(eq32.sum().item())
        if bool(eq32.all().item()):
            exact_prompts_f32 += 1

    fp32_exact = (exact_prompts_f32 == n_fp32)
    assert fp32_exact, (
        f"CRITICAL: Par4_SpecVerify FP32 exactness FAILED! "
        f"{exact_prompts_f32}/{n_fp32} prompts, {matched_toks_f32}/{n_fp32 * n_new} tokens!"
    )
    return {
        "n_prompts_native": n_c,
        "native_dtype": str(native_dtype).replace("torch.", ""),
        "native_exact_prompts": exact_prompts_nat,
        "native_token_match_rate": round(matched_toks_nat / max(tot_toks, 1), 6),
        "n_prompts_fp32": n_fp32,
        "fp32_exact_prompts": exact_prompts_f32,
        "fp32_token_match_rate": round(matched_toks_f32 / max(n_fp32 * n_new, 1), 6),
        "lossless_verified": fp32_exact,
    }


def save_compact_fp16_checkpoint(model: nn.Module, path: pathlib.Path, metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Save compact FP16 inference weights (excluding train-only JEPA/trace heads) + metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {}
    for k, v in model.state_dict().items():
        # Strip train-only auxiliary modules so saved checkpoint is lean inference-ready FP16!
        if any(k.startswith(pref) for pref in ("jepa_pred.", "backbone.jepa_pred.", "trace_preds.", "trace_enc_online.", "trace_enc_ema.", "sigreg.")):
            continue
        sd[k] = v.detach().cpu().to(torch.float16) if v.is_floating_point() else v.detach().cpu()
    payload = {"state_dict_fp16": sd, "metadata": metadata}
    torch.save(payload, path)
    size_mb = path.stat().st_size / (1024.0 * 1024.0)
    print(f"[Checkpoint] Saved compact FP16 checkpoint: {path} ({size_mb:.2f} MB, {len(sd)} tensors)")
    return {"path": str(path), "size_mb": round(size_mb, 2), "n_tensors": len(sd)}


# ============================================================================
# Fast GPU Profiling Block (CUDA Events + torch.profiler Top-10 Kernels)
# Profiles AR_GPT_8L_KV, Adaptive_20L_to_8L_Par4, Adaptive_20L_to_8L_Par4_SpecVerify
# ============================================================================
class _PhaseTimer:
    """Exact CUDA-event timer on GPU with perf_counter fallback on CPU."""

    def __init__(self, use_cuda: bool):
        self.use_cuda = use_cuda
        self.total_ms = 0.0
        self._pairs: List[Tuple[Any, Any]] = []

    def start(self):
        if self.use_cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev
        return time.perf_counter()

    def stop(self, token) -> None:
        if self.use_cuda:
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_end.record()
            self._pairs.append((token, ev_end))
        else:
            self.total_ms += (time.perf_counter() - token) * 1000.0

    def finalize_ms(self) -> float:
        if self.use_cuda and self._pairs:
            torch.cuda.synchronize()
            self.total_ms += sum(s.elapsed_time(e) for s, e in self._pairs)
            self._pairs.clear()
        return self.total_ms


@torch.no_grad()
def _profile_ar_8l_breakdown(
    model: CausalARGPT, prompts: torch.Tensor, n_new: int = TARGET_LEN_A
) -> Dict[str, Any]:
    model.eval()
    device = prompts.device
    use_cuda = (device.type == "cuda")
    kv_dtype = torch.bfloat16 if use_cuda else torch.float32
    use_amp = use_cuda
    n_p = len(prompts)
    L0 = prompts.shape[1]

    # Warmup
    _ = model.generate_kv(prompts[0:1], n_new=n_new, dtype=kv_dtype)
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    t_prefill = _PhaseTimer(use_cuda)
    t_decode = _PhaseTimer(use_cuda)
    t_kv_alloc = _PhaseTimer(use_cuda)

    with torch.amp.autocast(device_type=device.type, dtype=kv_dtype, enabled=use_amp):
        for i in range(n_p):
            prefix = prompts[i : i + 1]
            tk0 = t_kv_alloc.start()
            kv_bufs = _alloc_kv_buffers(
                model.n_layer, 1, model.n_head, L0 + n_new + 8, model.d_model // model.n_head, device, kv_dtype
            )
            t_kv_alloc.stop(tk0)

            tp0 = t_prefill.start()
            h = model.tok(prefix) + model.pos[:, :L0]
            for li, blk in enumerate(model.blocks):
                h = blk(h, kv_buf=kv_bufs[li], start_pos=0)
            nxt = model.head(model.ln_f(h[:, -1:])).argmax(dim=-1)
            t_prefill.stop(tp0)

            td0 = t_decode.start()
            cur_pos = L0
            for _ in range(n_new - 1):
                h = model.tok(nxt) + model.pos[:, cur_pos : cur_pos + 1]
                for li, blk in enumerate(model.blocks):
                    h = blk(h, kv_buf=kv_bufs[li], start_pos=cur_pos)
                nxt = model.head(model.ln_f(h)).argmax(dim=-1)
                cur_pos += 1
            t_decode.stop(td0)

    pref_ms = t_prefill.finalize_ms() / max(n_p, 1)
    dec_ms = t_decode.finalize_ms() / max(n_p, 1)
    kv_ms = t_kv_alloc.finalize_ms() / max(n_p, 1)
    tot_ms = pref_ms + dec_ms + kv_ms
    peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2) if use_cuda else 0.0
    return {
        "n_samples": n_p,
        "prefill_8l_ms": round(pref_ms, 3),
        "decode_8l_1tok_kv_ms": round(dec_ms, 3),
        "kv_cache_alloc_ms": round(kv_ms, 3),
        "total_ms_per_sample": round(tot_ms, 3),
        "tok_per_s": round(float(n_new) / max(tot_ms / 1000.0, 1e-9), 1),
        "peak_vram_mb": round(peak_mb, 2),
    }


@torch.no_grad()
def _profile_adaptive_par4_raw_breakdown(
    model: AdaptiveDepthPar4CodeJEPA, prompts: torch.Tensor, n_new: int = TARGET_LEN_A
) -> Dict[str, Any]:
    model.eval()
    device = prompts.device
    use_cuda = (device.type == "cuda")
    kv_dtype = torch.bfloat16 if use_cuda else torch.float32
    use_amp = use_cuda
    n_p = len(prompts)
    L0 = prompts.shape[1]
    n_blocks = n_new // BLK

    _ = model.generate_adaptive_par4_raw_kv(prompts[0:1], n_new=n_new, dtype=kv_dtype)
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    t_prefill = _PhaseTimer(use_cuda)
    t_draft = _PhaseTimer(use_cuda)
    t_kv_upd = _PhaseTimer(use_cuda)

    with torch.amp.autocast(device_type=device.type, dtype=kv_dtype, enabled=use_amp):
        for i in range(n_p):
            prefix = prompts[i : i + 1]
            tp0 = t_prefill.start()
            h_last, kv_bufs, active_loop_ids = model._prefill_20l_to_8l_kv(
                prefix, n_new, prefill_loops=4, decode_loops=1, kv_dtype=kv_dtype
            )
            t_prefill.stop(tp0)

            td0 = t_draft.start()
            d0 = model.head(h_last).argmax(dim=-1)
            d123 = model.par4_draft(h_last, model.tok(d0)).argmax(dim=-1)
            cur_blk = torch.cat([d0.unsqueeze(1), d123], dim=1)
            t_draft.stop(td0)

            kv_len = L0
            for _ in range(n_blocks - 1):
                tk0 = t_kv_upd.start()
                _, h_blk = model._decode_8l_step(cur_blk, kv_bufs, kv_len, active_loop_ids)
                kv_len += BLK
                h_last = h_blk[:, -1, :]
                t_kv_upd.stop(tk0)

                td1 = t_draft.start()
                d0 = model.head(h_last).argmax(dim=-1)
                d123 = model.par4_draft(h_last, model.tok(d0)).argmax(dim=-1)
                cur_blk = torch.cat([d0.unsqueeze(1), d123], dim=1)
                t_draft.stop(td1)

    pref_ms = t_prefill.finalize_ms() / max(n_p, 1)
    draft_ms = t_draft.finalize_ms() / max(n_p, 1)
    kv_upd_ms = t_kv_upd.finalize_ms() / max(n_p, 1)
    tot_ms = pref_ms + draft_ms + kv_upd_ms
    peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2) if use_cuda else 0.0
    return {
        "n_samples": n_p,
        "prefill_20l_recurrent_ms": round(pref_ms, 3),
        "par4_block_draft_ms": round(draft_ms, 3),
        "decode_8l_kv_update_ms": round(kv_upd_ms, 3),
        "total_ms_per_sample": round(tot_ms, 3),
        "tok_per_s": round(float(n_new) / max(tot_ms / 1000.0, 1e-9), 1),
        "peak_vram_mb": round(peak_mb, 2),
    }


@torch.no_grad()
def _profile_adaptive_specverify_breakdown(
    model: AdaptiveDepthPar4CodeJEPA, prompts: torch.Tensor, n_new: int = TARGET_LEN_A
) -> Dict[str, Any]:
    model.eval()
    device = prompts.device
    use_cuda = (device.type == "cuda")
    kv_dtype = torch.bfloat16 if use_cuda else torch.float32
    use_amp = use_cuda
    n_p = len(prompts)
    L0 = prompts.shape[1]

    _, _ = model.generate_adaptive_par4_spec_kv(prompts[0:1], n_new=n_new, dtype=kv_dtype)
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    t_prefill = _PhaseTimer(use_cuda)
    t_draft = _PhaseTimer(use_cuda)
    t_verify = _PhaseTimer(use_cuda)
    t_kv_rb = _PhaseTimer(use_cuda)
    total_steps = 0
    total_acc = []

    with torch.amp.autocast(device_type=device.type, dtype=kv_dtype, enabled=use_amp):
        for i in range(n_p):
            prefix = prompts[i : i + 1]
            tp0 = t_prefill.start()
            h_last, kv_bufs, active_loop_ids = model._prefill_20l_to_8l_kv(
                prefix, n_new, prefill_loops=4, decode_loops=1, kv_dtype=kv_dtype
            )
            cur_tok = model.head(h_last).argmax(dim=-1)
            t_prefill.stop(tp0)

            n_gen = 1
            kv_len = L0
            while n_gen < n_new:
                td0 = t_draft.start()
                draft = model.par4_draft(h_last, model.tok(cur_tok)).argmax(dim=-1)
                cand = torch.cat([cur_tok.unsqueeze(1), draft], dim=1)
                t_draft.stop(td0)

                tv0 = t_verify.start()
                ver_logits, ver_h = model._decode_8l_step(cand, kv_bufs, kv_len, active_loop_ids)
                ver_pred = ver_logits.argmax(dim=-1)
                t_verify.stop(tv0)

                tr0 = t_kv_rb.start()
                d_list = draft[0].tolist()
                t_list = ver_pred[0].tolist()
                k = 0
                for j in range(3):
                    if d_list[j] == t_list[j]:
                        k += 1
                    else:
                        break
                n_gen += k + 1
                kv_len += k + 1
                cur_tok = ver_pred[:, k]
                h_last = ver_h[:, k, :]
                total_steps += 1
                total_acc.append(k + 1)
                t_kv_rb.stop(tr0)

    pref_ms = t_prefill.finalize_ms() / max(n_p, 1)
    draft_ms = t_draft.finalize_ms() / max(n_p, 1)
    verify_ms = t_verify.finalize_ms() / max(n_p, 1)
    rb_ms = t_kv_rb.finalize_ms() / max(n_p, 1)
    tot_ms = pref_ms + draft_ms + verify_ms + rb_ms
    peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2) if use_cuda else 0.0
    return {
        "n_samples": n_p,
        "prefill_20l_recurrent_ms": round(pref_ms, 3),
        "par4_block_draft_ms": round(draft_ms, 3),
        "spec_verify_8l_batched_ms": round(verify_ms, 3),
        "kv_rollback_accept_ms": round(rb_ms, 3),
        "mean_verify_steps": round(total_steps / max(n_p, 1), 2),
        "mean_alpha_bar_full": round(float(np.mean(total_acc)) if total_acc else 1.0, 3),
        "total_ms_per_sample": round(tot_ms, 3),
        "tok_per_s": round(float(n_new) / max(tot_ms / 1000.0, 1e-9), 1),
        "peak_vram_mb": round(peak_mb, 2),
    }


@torch.no_grad()
def _extract_top_profiler_kernels(
    run_fn: Callable[[], Any], device: torch.device, top_k: int = 10
) -> List[Dict[str, Any]]:
    """Capture top-k CUDA kernels (or CPU ops on CPU) via `torch.profiler.profile`."""
    use_cuda = (device.type == "cuda")
    activities = [torch.profiler.ProfilerActivity.CPU]
    if use_cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities, record_shapes=False) as prof:
        run_fn()
        if use_cuda:
            torch.cuda.synchronize()
    avgs = prof.key_averages()

    def _get_self_us(evt) -> float:
        if use_cuda:
            val = getattr(evt, "self_device_time_total", None)
            if val is None or val == 0:
                val = getattr(evt, "self_cuda_time_total", 0.0)
            return float(val or 0.0)
        return float(getattr(evt, "self_cpu_time_total", 0.0) or 0.0)

    scored = [(evt, _get_self_us(evt)) for evt in avgs]
    scored = [(e, t) for e, t in scored if t > 0.0]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    total_us = sum(t for _, t in scored) or 1.0

    top: List[Dict[str, Any]] = []
    for evt, self_us in scored[:top_k]:
        top.append({
            "op_name": str(evt.key),
            "self_cuda_time_ms" if use_cuda else "self_cpu_time_ms": round(self_us / 1000.0, 3),
            "pct_of_total": round(100.0 * self_us / total_us, 2),
            "calls": int(evt.count),
        })
    return top


@torch.no_grad()
def run_gpu_profiling_suite(
    m_adaptive: AdaptiveDepthPar4CodeJEPA,
    prompts: torch.Tensor,
    args,
    out_dir: pathlib.Path,
    n_profile_samples: int = 8,
    n_kernel_iters: int = 2,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fast (~5-10s) GPU profiling block for AR_GPT_8L_KV, Adaptive_20L_to_8L_Par4, and
    Adaptive_20L_to_8L_Par4_SpecVerify using CUDA events + `torch.profiler.profile`."""
    t0 = time.perf_counter()
    print("\n" + "=" * 78)
    print("GPU PROFILING: Per-Component Inference Breakdown + Top-10 CUDA Kernels")
    print("=" * 78)
    device = prompts.device
    n_s = min(n_profile_samples, len(prompts))
    prof_prompts = prompts[:n_s, :PROMPT_LEN_A]

    # Instantiate matching AR_GPT_8L_KV architecture on device for exact kernel/latency comparison
    m_ar = CausalARGPT(
        d_model=args.d_model,
        n_layer=8,
        n_head=args.n_head,
        d_ff=args.d_ff_ar,
        max_seq_len=SEQ_LEN_A,
        prompt_len=PROMPT_LEN_A,
    ).to(device).eval()

    # 1. Per-component CUDA-event latency breakdown + peak VRAM
    bd_ar = _profile_ar_8l_breakdown(m_ar, prof_prompts, n_new=TARGET_LEN_A)
    bd_par4 = _profile_adaptive_par4_raw_breakdown(m_adaptive, prof_prompts, n_new=TARGET_LEN_A)
    bd_spec = _profile_adaptive_specverify_breakdown(m_adaptive, prof_prompts, n_new=TARGET_LEN_A)

    # 2. Top-10 CUDA kernels via torch.profiler.profile(activities=[CPU, CUDA])
    p0 = prof_prompts[0:1]

    def _run_ar_k():
        for _ in range(n_kernel_iters):
            m_ar.generate_kv(p0, n_new=TARGET_LEN_A)

    def _run_par4_k():
        for _ in range(n_kernel_iters):
            m_adaptive.generate_adaptive_par4_raw_kv(p0, n_new=TARGET_LEN_A)

    def _run_spec_k():
        for _ in range(n_kernel_iters):
            m_adaptive.generate_adaptive_par4_spec_kv(p0, n_new=TARGET_LEN_A)

    top_ar = _extract_top_profiler_kernels(_run_ar_k, device, top_k=10)
    top_par4 = _extract_top_profiler_kernels(_run_par4_k, device, top_k=10)
    top_spec = _extract_top_profiler_kernels(_run_spec_k, device, top_k=10)

    del m_ar
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    elapsed_s = round(time.perf_counter() - t0, 2)
    full_profile = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "elapsed_s": elapsed_s,
        "prompt_len": PROMPT_LEN_A,
        "target_len": TARGET_LEN_A,
        "n_profile_samples": n_s,
        "arms": {
            "AR_GPT_8L_KV": {
                "breakdown": bd_ar,
                "top_10_kernels": top_ar,
            },
            "Adaptive_20L_to_8L_Par4": {
                "breakdown": bd_par4,
                "top_10_kernels": top_par4,
            },
            "Adaptive_20L_to_8L_Par4_SpecVerify": {
                "breakdown": bd_spec,
                "top_10_kernels": top_spec,
            },
        },
    }

    prof_path = out_dir / "code_track3_python_gen" / "profile_track3.json"
    prof_path.parent.mkdir(parents=True, exist_ok=True)
    prof_path.write_text(json.dumps(full_profile, indent=2))

    # Compact summary embedded directly in code_track3_python_generalization.json
    compact_summary = {
        "profile_json_path": str(prof_path),
        "elapsed_s": elapsed_s,
        "AR_GPT_8L_KV": bd_ar,
        "Adaptive_20L_to_8L_Par4": bd_par4,
        "Adaptive_20L_to_8L_Par4_SpecVerify": bd_spec,
        "top_5_specverify_kernels": top_spec[:5],
    }

    print(
        f"  [Profile] AR_GPT_8L_KV: {bd_ar['total_ms_per_sample']:.2f} ms/sample "
        f"(prefill={bd_ar['prefill_8l_ms']:.2f}ms, decode={bd_ar['decode_8l_1tok_kv_ms']:.2f}ms) | "
        f"{bd_ar['tok_per_s']:.1f} tok/s | peak={bd_ar['peak_vram_mb']:.1f} MB"
    )
    print(
        f"  [Profile] Adaptive_Par4: {bd_par4['total_ms_per_sample']:.2f} ms/sample "
        f"(20L_prefill={bd_par4['prefill_20l_recurrent_ms']:.2f}ms, par4_draft={bd_par4['par4_block_draft_ms']:.2f}ms, "
        f"8L_kv_upd={bd_par4['decode_8l_kv_update_ms']:.2f}ms) | {bd_par4['tok_per_s']:.1f} tok/s | peak={bd_par4['peak_vram_mb']:.1f} MB"
    )
    print(
        f"  [Profile] SpecVerify:    {bd_spec['total_ms_per_sample']:.2f} ms/sample "
        f"(20L_prefill={bd_spec['prefill_20l_recurrent_ms']:.2f}ms, par4_draft={bd_spec['par4_block_draft_ms']:.2f}ms, "
        f"8L_verify={bd_spec['spec_verify_8l_batched_ms']:.2f}ms, rb={bd_spec['kv_rollback_accept_ms']:.2f}ms) | "
        f"{bd_spec['tok_per_s']:.1f} tok/s | ᾱ={bd_spec['mean_alpha_bar_full']:.2f} | peak={bd_spec['peak_vram_mb']:.1f} MB"
    )
    print(f"  [Profile] Saved detailed kernel profile to {prof_path} ({elapsed_s:.2f}s)")
    return full_profile, compact_summary


# ============================================================================
# 4-Panel Publication Matplotlib Chart (`artifacts/fig_code_track3_python_gen.png`)
# ============================================================================
def plot_track3_figure(report: dict, out_path: pathlib.Path) -> None:
    exp_a = report["experiment_a"]["arms"]
    exp_b = report["experiment_b"]["models"]

    arm_order = [
        ("AR_GPT_8L_KV", "AR GPT 8L\n(KV)", "#f59e0b"),
        ("RecDepth_16L_CodeJEPA", "RecDepth 16L\nCode-JEPA", "#38bdf8"),
        ("Adaptive_20L_to_8L_Par4", "Adaptive 20L->8L\nPar4 (Raw)", "#a855f7"),
        ("Adaptive_20L_to_8L_Par4_SpecVerify", "Adaptive 20L->8L\nPar4 SpecVerify", "#10b981"),
    ]
    present_a = [(k, lbl, col) for k, lbl, col in arm_order if k in exp_a]

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.5), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=9.5)
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        ax.grid(axis="y", color="#334155", alpha=0.45, linestyle="--")
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color("#475569")

    # ------------------------------------------------------------------
    # Panel A: Real MBPP & OOD FIX exec() pass@1 across all 4 arms
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    suites = [
        ("id_fix", "ID-FIX\n(Fam 0-4)"),
        ("lofo_ood_fix", "LOFO-OOD\n(Fam 5 Zero-Shot)"),
        ("len_ood_fix", "LEN-OOD\n(Loop 10..14)"),
        ("real_mbpp_fix", "Real MBPP\n(Held-Out Test)"),
    ]
    x = np.arange(len(suites))
    w = 0.19
    for ai, (k, lbl, col) in enumerate(present_a):
        vals = [exp_a[k][sk]["exec_pass_at_1"] * 100.0 for sk, _ in suites]
        offset = (ai - (len(present_a) - 1) / 2.0) * w
        bars = ax.bar(x + offset, vals, width=w, label=lbl.replace("\n", " "), color=col, edgecolor="#f8fafc", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.1f}", ha="center", va="bottom", color="#f8fafc", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in suites], color="#e2e8f0", fontsize=9.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Real Sandboxed exec() pass@1 (%)", fontsize=10)
    ax.set_title("A. Real MBPP & True OOD Bugfix Generalization (exec() pass@1)", fontsize=11.5, fontweight="bold")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.2, loc="upper right")

    # ------------------------------------------------------------------
    # Panel B: Speed-vs-Accuracy Pareto Frontier (KV tok/s vs pass@1)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ax.grid(axis="x", color="#334155", alpha=0.45, linestyle="--")
    xs_tps = []
    ys_avg = []
    ys_mbpp = []
    for k, lbl, col in present_a:
        tps = exp_a[k]["kv_b1_tok_per_s"]
        sp = exp_a[k]["speedup_vs_ar"]
        mbpp_p1 = exp_a[k]["real_mbpp_fix"]["exec_pass_at_1"] * 100.0
        avg_p1 = np.mean([
            exp_a[k]["id_fix"]["exec_pass_at_1"],
            exp_a[k]["lofo_ood_fix"]["exec_pass_at_1"],
            exp_a[k]["len_ood_fix"]["exec_pass_at_1"],
            exp_a[k]["real_mbpp_fix"]["exec_pass_at_1"],
        ]) * 100.0
        xs_tps.append(tps)
        ys_avg.append(avg_p1)
        ys_mbpp.append(mbpp_p1)
        marker = "*" if "SpecVerify" in k else ("D" if "Par4" in k else "o")
        msize = 280 if "SpecVerify" in k else 150
        ax.scatter(tps, avg_p1, s=msize, color=col, marker=marker, edgecolor="#f8fafc", linewidth=1.2, zorder=5)
        ax.scatter(tps, mbpp_p1, s=70, color=col, marker="^", alpha=0.85, edgecolor="#f8fafc", linewidth=0.7, zorder=4)
        ax.plot([tps, tps], [mbpp_p1, avg_p1], color=col, linestyle=":", alpha=0.6, linewidth=1.2)
        tag = f"{lbl.splitlines()[0]}\n({sp:.2f}x | Avg {avg_p1:.1f}% | MBPP {mbpp_p1:.1f}%)"
        ax.annotate(
            tag,
            xy=(tps, avg_p1),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            color="#f8fafc",
            fontsize=8.2,
            fontweight="bold",
        )
    ax.set_xlabel("Interactive B=1 KV-Cached Decode Speed (tok/s)", fontsize=10)
    ax.set_ylabel("Sandboxed exec() pass@1 (%): Circles=4-Suite Avg, ▲=Real MBPP", fontsize=9.5)
    ax.set_title("B. Speed-vs-Accuracy Frontier (Par4 & Lossless SpecVerify)", fontsize=11.5, fontweight="bold")
    if xs_tps:
        ax.set_xlim(0, max(xs_tps) * 1.25)
    ax.set_ylim(0, min(110, max(ys_avg + ys_mbpp + [20.0]) * 1.22))

    # ------------------------------------------------------------------
    # Panel C: Experiment B — Trace-Aligned Silent EXEC (ID vs OOD-Length)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    b_order = [
        ("AR_GPT_8L", "AR GPT 8L\n(Silent)", "#f59e0b"),
        ("JEPA_NoTrace", "JEPA 20L\nNo Trace", "#38bdf8"),
        ("JEPA_TraceAligned", "JEPA 20L\nTrace-Aligned\n(0 CoT @ Test)", "#10b981"),
    ]
    present_b = [(k, lbl, col) for k, lbl, col in b_order if k in exp_b]
    xb = np.arange(len(present_b))
    wb = 0.34
    id_vals = [exp_b[k]["id_exec"]["exact_match"] * 100.0 for k, _, _ in present_b]
    ood_vals = [exp_b[k]["ood_len_exec"]["exact_match"] * 100.0 for k, _, _ in present_b]
    b1 = ax.bar(xb - wb / 2, id_vals, width=wb, label="ID Loops (range 5..7)", color="#38bdf8", edgecolor="#f8fafc", linewidth=0.6)
    b2 = ax.bar(xb + wb / 2, ood_vals, width=wb, label="OOD-Length Loops (range 8..11)", color="#f472b6", edgecolor="#f8fafc", linewidth=0.6)
    ax.axhline(12.1, color="#f59e0b", linestyle="--", linewidth=1.3, alpha=0.9, label="Part 5 Silent EXEC Wall (12.1%)")
    for bar, v, (k, _, _) in zip(b1, id_vals, present_b):
        mae = exp_b[k]["id_exec"]["mae"]
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%\n(MAE {mae:.1f})", ha="center", va="bottom", color="#f8fafc", fontsize=8.0, fontweight="bold")
    for bar, v, (k, _, _) in zip(b2, ood_vals, present_b):
        mae = exp_b[k]["ood_len_exec"]["mae"]
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%\n(MAE {mae:.1f})", ha="center", va="bottom", color="#f8fafc", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl, _ in present_b], color="#e2e8f0", fontsize=9.5)
    ax.set_ylim(0, min(108, max(id_vals + ood_vals + [20.0]) * 1.32))
    ax.set_ylabel("Silent Exact Return Match (%, 0 CoT Tokens)", fontsize=10)
    ax.set_title("C. Trace-Aligned Latent JEPA for Silent EXEC (Testing 12% Wall)", fontsize=11.5, fontweight="bold")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.3, loc="upper left")

    # ------------------------------------------------------------------
    # Panel D: Par4_SpecVerify Accepted Tokens/Step Distribution (Code-Only)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    spec_arm = exp_a.get("Adaptive_20L_to_8L_Par4_SpecVerify", {})
    spec_stats = spec_arm.get("spec_stats_by_suite", {})
    suite_keys = [
        ("id_fix", "ID-FIX"),
        ("real_mbpp_fix", "Real MBPP"),
        ("lofo_ood_fix", "LOFO-OOD"),
        ("len_ood_fix", "LEN-OOD"),
    ]
    xd = np.arange(len(suite_keys))
    colors_k = ["#ef4444", "#f59e0b", "#38bdf8", "#10b981"]
    bottoms = np.zeros(len(suite_keys))
    for k_idx, k_tok in enumerate([1, 2, 3, 4]):
        heights = [spec_stats.get(sk, {}).get("accept_dist_code", [1, 0, 0, 0])[k_idx] * 100.0 for sk, _ in suite_keys]
        ax.bar(xd, heights, bottom=bottoms, width=0.52, label=f"Accept {k_tok} tok/step", color=colors_k[k_idx], edgecolor="#0f172a", linewidth=0.5)
        bottoms += np.array(heights)
    for i, (sk, _) in enumerate(suite_keys):
        ab = spec_stats.get(sk, {}).get("alpha_bar_code", 1.0)
        ax.text(i, 102.0, f"ᾱ = {ab:.2f}", ha="center", va="bottom", color="#f8fafc", fontsize=10.0, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels([s[1] for s in suite_keys], color="#e2e8f0", fontsize=9.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Share of SpecVerify Steps (%, Code Tokens Only)", fontsize=9.8)
    exact_info = spec_arm.get("lossless_proof", {})
    exact_tag = f"100.0% FP32 Exact" if exact_info.get("lossless_verified") else "Verify"
    ax.set_title(f"D. SpecVerify Acceptance Distribution ({exact_tag})", fontsize=11.5, fontweight="bold")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5, loc="lower right", ncol=2)

    fig.suptitle(
        f"Code Track 3: Real MBPP Bugfix, OOD Generalization, Lossless Par4 SpecVerify & Trace-Aligned Silent EXEC ({report['device']})",
        color="#f8fafc",
        fontsize=13.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


# ============================================================================
# Training & Evaluation Orchestration
# ============================================================================
def run_experiment_a(args, out_dir: pathlib.Path) -> Tuple[Dict[str, Any], Dict[str, Any], torch.Tensor]:
    print("\n" + "=" * 78)
    print("EXPERIMENT A: Real MBPP Bugfix + LOFO-OOD + LEN-OOD + Lossless Par4 SpecVerify")
    print("=" * 78)
    data = build_experiment_a_dataset(
        n_train_id_fix=args.n_train_id_fix,
        n_train_exec=args.n_train_exec,
        n_train_synth_bridge=args.n_train_bridge,
        n_test_id_fix=args.n_eval_a,
        n_test_lofo_fix=args.n_eval_a,
        n_test_len_fix=args.n_eval_a,
        n_test_id_exec=args.n_eval_a,
        n_test_len_exec=args.n_eval_a,
        mbpp_max_train_raw=args.mbpp_max_train_raw,
        mbpp_max_test_raw=args.mbpp_max_test_raw,
        seed=args.seed,
    )

    train_t = torch.from_numpy(data["train_tokens"]).to(DEVICE)
    eval_tensors = {
        "id_fix": torch.from_numpy(data["test_id_fix_tokens"]).to(DEVICE),
        "lofo_ood_fix": torch.from_numpy(data["test_lofo_fix_tokens"]).to(DEVICE),
        "len_ood_fix": torch.from_numpy(data["test_len_fix_tokens"]).to(DEVICE),
        "real_mbpp_fix": torch.from_numpy(data["test_mbpp_tokens"]).to(DEVICE),
        "id_exec": torch.from_numpy(data["test_id_exec_tokens"]).to(DEVICE),
        "len_ood_exec": torch.from_numpy(data["test_len_exec_tokens"]).to(DEVICE),
    }
    eval_metas = {
        "id_fix": data["test_id_fix_meta"],
        "lofo_ood_fix": data["test_lofo_fix_meta"],
        "len_ood_fix": data["test_len_fix_meta"],
        "real_mbpp_fix": data["test_mbpp_meta"],
        "id_exec": data["test_id_exec_meta"],
        "len_ood_exec": data["test_len_exec_meta"],
    }

    # Build a mixed prompt set for B=1 interactive KV throughput benchmark (ID + MBPP + OOD)
    bench_chunks = [t[: min(8, len(t))] for k, t in eval_tensors.items() if k in ("id_fix", "real_mbpp_fix", "lofo_ood_fix", "len_ood_fix") and len(t) > 0]
    bench_prompts = torch.cat(bench_chunks, dim=0)

    steps = args.steps_a
    B = args.batch_size_a
    d_model = args.d_model
    n_head = args.n_head
    d_ff_ar = args.d_ff_ar
    d_ff_jepa = args.d_ff_jepa
    use_amp = (DEVICE.type == "cuda")
    use_fused = (DEVICE.type == "cuda")
    arms_out: Dict[str, Any] = {}

    def _eval_arm_batched(name: str, model: nn.Module, gen_fn: Callable[[torch.Tensor], torch.Tensor], gen_b1_fn: Callable[[torch.Tensor], torch.Tensor], train_s: float, ar_tps_ref: Optional[float]) -> Dict[str, Any]:
        model.eval()
        eb = min(32, max(1, B))
        res_id = _score_synth_fix(_generate_dataset_batched(gen_fn, eval_tensors["id_fix"], PROMPT_LEN_A, TARGET_LEN_A, eb), eval_metas["id_fix"])
        res_lofo = _score_synth_fix(_generate_dataset_batched(gen_fn, eval_tensors["lofo_ood_fix"], PROMPT_LEN_A, TARGET_LEN_A, eb), eval_metas["lofo_ood_fix"])
        res_len = _score_synth_fix(_generate_dataset_batched(gen_fn, eval_tensors["len_ood_fix"], PROMPT_LEN_A, TARGET_LEN_A, eb), eval_metas["len_ood_fix"])
        res_mbpp = _score_mbpp_fix(_generate_dataset_batched(gen_fn, eval_tensors["real_mbpp_fix"], PROMPT_LEN_A, TARGET_LEN_A, eb), eval_metas["real_mbpp_fix"])
        res_ex_id = _score_exec(_generate_dataset_batched(gen_fn, eval_tensors["id_exec"], PROMPT_LEN_A, TARGET_LEN_A, eb), eval_metas["id_exec"])
        res_ex_len = _score_exec(_generate_dataset_batched(gen_fn, eval_tensors["len_ood_exec"], PROMPT_LEN_A, TARGET_LEN_A, eb), eval_metas["len_ood_exec"])
        thr = benchmark_interactive_kv_throughput(gen_b1_fn, bench_prompts, n_prompts=args.n_thr_prompts, n_new=TARGET_LEN_A)
        tps = thr["kv_b1_tok_per_s"]
        ref = tps if ar_tps_ref is None else max(ar_tps_ref, 1e-6)
        pinfo = model.count_params()
        rec = {
            **pinfo,
            "train_s": train_s,
            "kv_b1_tok_per_s": tps,
            "speedup_vs_ar": round(tps / ref, 2),
            "throughput_detail": thr,
            "id_fix": res_id,
            "lofo_ood_fix": res_lofo,
            "len_ood_fix": res_len,
            "real_mbpp_fix": res_mbpp,
            "id_exec": res_ex_id,
            "len_ood_exec": res_ex_len,
        }
        print(
            f"  => {name:34s} | params={pinfo['inference_params']/1e6:.2f}M | "
            f"ID={res_id['exec_pass_at_1']*100:5.1f}% | LOFO={res_lofo['exec_pass_at_1']*100:5.1f}% | "
            f"LEN={res_len['exec_pass_at_1']*100:5.1f}% | MBPP={res_mbpp['exec_pass_at_1']*100:5.1f}% | "
            f"{tps:7.1f} tok/s ({rec['speedup_vs_ar']:.2f}x)"
        )
        return rec

    # ------------------------------------------------------------------
    # Arm 1: AR_GPT_8L_KV
    # ------------------------------------------------------------------
    print(f"\n[Arm 1] Training AR_GPT_8L_KV ({steps} steps, B={B}, d={d_model})...")
    seed_everything(args.seed)
    m1 = CausalARGPT(d_model=d_model, n_layer=8, n_head=n_head, d_ff=d_ff_ar, max_seq_len=SEQ_LEN_A, prompt_len=PROMPT_LEN_A).to(DEVICE)
    opt = torch.optim.AdamW(m1.parameters(), lr=6e-4, weight_decay=1e-2, fused=use_fused)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=5e-5)
    t0 = time.time()
    for step in range(1, steps + 1):
        xb = train_t[torch.randint(0, len(train_t), (B,), device=DEVICE)]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, st = m1.training_step(xb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m1.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, max(1, steps // 2), steps):
            print(f"  AR_GPT_8L step={step:4d}/{steps} ({time.time()-t0:5.1f}s) | lm={st['lm']:.4f} tgt={st['tgt']:.4f}")
    train_s = round(time.time() - t0, 1)
    arms_out["AR_GPT_8L_KV"] = _eval_arm_batched(
        "AR_GPT_8L_KV",
        m1,
        lambda p: m1.generate_kv(p, n_new=TARGET_LEN_A),
        lambda p: m1.generate_kv(p, n_new=TARGET_LEN_A),
        train_s,
        ar_tps_ref=None,
    )
    ar_tps = arms_out["AR_GPT_8L_KV"]["kv_b1_tok_per_s"]
    del m1, opt, sched
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Arm 2: RecDepth_16L_CodeJEPA
    # ------------------------------------------------------------------
    print(f"\n[Arm 2] Training RecDepth_16L_CodeJEPA ({steps} steps, B={B}, d={d_model})...")
    seed_everything(args.seed)
    m2 = RecurrentDepthCodeJEPA(d_model=d_model, n_head=n_head, d_ff=d_ff_jepa, n_loops=3, max_seq_len=SEQ_LEN_A, prompt_len=PROMPT_LEN_A).to(DEVICE)
    opt = torch.optim.AdamW(m2.parameters(), lr=6e-4, weight_decay=1e-2, fused=use_fused)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=5e-5)
    t0 = time.time()
    for step in range(1, steps + 1):
        xb = train_t[torch.randint(0, len(train_t), (B,), device=DEVICE)]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, st = m2.training_step(xb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m2.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, max(1, steps // 2), steps):
            print(f"  RecDepth_16L step={step:4d}/{steps} ({time.time()-t0:5.1f}s) | lm={st['lm']:.4f} tgt={st['tgt']:.4f} jepa={st['jepa']:.4f}")
    train_s = round(time.time() - t0, 1)
    arms_out["RecDepth_16L_CodeJEPA"] = _eval_arm_batched(
        "RecDepth_16L_CodeJEPA",
        m2,
        lambda p: m2.generate_kv(p, n_new=TARGET_LEN_A),
        lambda p: m2.generate_kv(p, n_new=TARGET_LEN_A),
        train_s,
        ar_tps_ref=ar_tps,
    )
    del m2, opt, sched
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Arms 3 & 4: Adaptive_20L_to_8L_Par4 (Raw) + Adaptive_20L_to_8L_Par4_SpecVerify (Lossless!)
    # ------------------------------------------------------------------
    print(f"\n[Arms 3 & 4] Training Adaptive_20L_to_8L_Par4 Code-JEPA ({steps} steps, B={B}, d={d_model})...")
    seed_everything(args.seed)
    m3 = AdaptiveDepthPar4CodeJEPA(d_model=d_model, n_head=n_head, d_ff=d_ff_jepa, max_loops=4, max_seq_len=SEQ_LEN_A, prompt_len=PROMPT_LEN_A).to(DEVICE)
    opt = torch.optim.AdamW(m3.parameters(), lr=6e-4, weight_decay=1e-2, fused=use_fused)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=5e-5)
    rng_r = random.Random(args.seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        xb = train_t[torch.randint(0, len(train_t), (B,), device=DEVICE)]
        opt.zero_grad(set_to_none=True)
        use_split = (rng_r.random() < 0.40)
        with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=use_amp):
            if use_split:
                loss, st = m3.training_step_adaptive_split(xb, prefill_loops=4, decode_loops=1)
                tag = "20L->8L"
            else:
                r_choice = rng_r.choices([1, 2, 3, 4], weights=[0.15, 0.10, 0.25, 0.50])[0]
                loss, st = m3.training_step_uniform(xb, n_loops=r_choice)
                tag = f"R={r_choice}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m3.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, max(1, steps // 2), steps):
            print(f"  Adaptive 20L->8L step={step:4d}/{steps} ({time.time()-t0:5.1f}s) | {tag:>7s} | lm={st['lm']:.4f} tgt={st['tgt']:.4f} par={st['par']:.4f}")
    train_s = round(time.time() - t0, 1)

    # Save compact FP16 checkpoint for Adaptive 20L->8L Par4 Code-JEPA
    ckpt_dir = out_dir / "code_track3_python_gen"
    ckpt_a_info = save_compact_fp16_checkpoint(
        m3,
        ckpt_dir / "adaptive_par4_code_jepa_fp16.pt",
        metadata={
            "model": "AdaptiveDepthPar4CodeJEPA",
            "d_model": d_model,
            "n_head": n_head,
            "d_ff": d_ff_jepa,
            "max_loops": 4,
            "prompt_len": PROMPT_LEN_A,
            "target_len": TARGET_LEN_A,
            "vocab_size": VOCAB_SIZE,
            "steps": steps,
        },
    )

    # Evaluate Arm 3 (Raw Par4)
    arms_out["Adaptive_20L_to_8L_Par4"] = _eval_arm_batched(
        "Adaptive_20L_to_8L_Par4",
        m3,
        lambda p: m3.generate_adaptive_par4_raw_kv(p, n_new=TARGET_LEN_A, prefill_loops=4, decode_loops=1),
        lambda p: m3.generate_adaptive_par4_raw_kv(p, n_new=TARGET_LEN_A, prefill_loops=4, decode_loops=1),
        train_s,
        ar_tps_ref=ar_tps,
    )

    # Evaluate Arm 4 (Exact Lossless Par4_SpecVerify!)
    m3.eval()
    print("\n[Arm 4] Verifying 100.0% lossless bit-exactness & evaluating Adaptive_20L_to_8L_Par4_SpecVerify...")
    lossless_proof = verify_par4_spec_lossless_exactness(
        m3, bench_prompts, n_check=args.n_exact_check, n_new=TARGET_LEN_A
    )
    print(
        f"  [Lossless Proof] FP32 exact: {lossless_proof['fp32_exact_prompts']}/{lossless_proof['n_prompts_fp32']} "
        f"({lossless_proof['fp32_token_match_rate']*100:.2f}%) | "
        f"Native ({lossless_proof['native_dtype']}): {lossless_proof['native_exact_prompts']}/{lossless_proof['n_prompts_native']} "
        f"({lossless_proof['native_token_match_rate']*100:.2f}%)"
    )

    spec_preds_id, st_id = _generate_dataset_spec_b1(m3, eval_tensors["id_fix"], PROMPT_LEN_A, TARGET_LEN_A)
    spec_preds_lofo, st_lofo = _generate_dataset_spec_b1(m3, eval_tensors["lofo_ood_fix"], PROMPT_LEN_A, TARGET_LEN_A)
    spec_preds_len, st_len = _generate_dataset_spec_b1(m3, eval_tensors["len_ood_fix"], PROMPT_LEN_A, TARGET_LEN_A)
    spec_preds_mbpp, st_mbpp = _generate_dataset_spec_b1(m3, eval_tensors["real_mbpp_fix"], PROMPT_LEN_A, TARGET_LEN_A)
    spec_preds_ex_id, st_ex_id = _generate_dataset_spec_b1(m3, eval_tensors["id_exec"], PROMPT_LEN_A, TARGET_LEN_A)
    spec_preds_ex_len, st_ex_len = _generate_dataset_spec_b1(m3, eval_tensors["len_ood_exec"], PROMPT_LEN_A, TARGET_LEN_A)

    res4_id = _score_synth_fix(spec_preds_id, eval_metas["id_fix"])
    res4_lofo = _score_synth_fix(spec_preds_lofo, eval_metas["lofo_ood_fix"])
    res4_len = _score_synth_fix(spec_preds_len, eval_metas["len_ood_fix"])
    res4_mbpp = _score_mbpp_fix(spec_preds_mbpp, eval_metas["real_mbpp_fix"])
    res4_ex_id = _score_exec(spec_preds_ex_id, eval_metas["id_exec"])
    res4_ex_len = _score_exec(spec_preds_ex_len, eval_metas["len_ood_exec"])

    thr_spec = benchmark_interactive_kv_throughput(
        lambda p: m3.generate_adaptive_par4_spec_kv(p, n_new=TARGET_LEN_A, prefill_loops=4, decode_loops=1)[0],
        bench_prompts,
        n_prompts=args.n_thr_prompts,
        n_new=TARGET_LEN_A,
    )
    thr_own_1tok = benchmark_interactive_kv_throughput(
        lambda p: m3.generate_adaptive_1tok_kv(p, n_new=TARGET_LEN_A, prefill_loops=4, decode_loops=1),
        bench_prompts,
        n_prompts=args.n_thr_prompts,
        n_new=TARGET_LEN_A,
    )
    spec_tps = thr_spec["kv_b1_tok_per_s"]
    mean_alpha_code = round(float(np.mean([st_id["alpha_bar_code"], st_mbpp["alpha_bar_code"], st_lofo["alpha_bar_code"], st_len["alpha_bar_code"]])), 4)
    mean_alpha_full = round(float(np.mean([st_id["alpha_bar_full"], st_mbpp["alpha_bar_full"], st_lofo["alpha_bar_full"], st_len["alpha_bar_full"]])), 4)
    pinfo3 = m3.count_params()
    arms_out["Adaptive_20L_to_8L_Par4_SpecVerify"] = {
        **pinfo3,
        "train_s": train_s,
        "kv_b1_tok_per_s": spec_tps,
        "own_1tok_kv_b1_tok_per_s": thr_own_1tok["kv_b1_tok_per_s"],
        "speedup_vs_ar": round(spec_tps / max(ar_tps, 1e-6), 2),
        "speedup_vs_own_1tok": round(spec_tps / max(thr_own_1tok["kv_b1_tok_per_s"], 1e-6), 2),
        "mean_alpha_bar_code": mean_alpha_code,
        "mean_alpha_bar_full": mean_alpha_full,
        "lossless_proof": lossless_proof,
        "spec_stats_by_suite": {
            "id_fix": st_id,
            "real_mbpp_fix": st_mbpp,
            "lofo_ood_fix": st_lofo,
            "len_ood_fix": st_len,
            "id_exec": st_ex_id,
            "len_ood_exec": st_ex_len,
        },
        "throughput_detail": thr_spec,
        "id_fix": res4_id,
        "lofo_ood_fix": res4_lofo,
        "len_ood_fix": res4_len,
        "real_mbpp_fix": res4_mbpp,
        "id_exec": res4_ex_id,
        "len_ood_exec": res4_ex_len,
    }
    print(
        f"  => {'Adaptive_20L_to_8L_Par4_SpecVerify':34s} | params={pinfo3['inference_params']/1e6:.2f}M | "
        f"ID={res4_id['exec_pass_at_1']*100:5.1f}% | LOFO={res4_lofo['exec_pass_at_1']*100:5.1f}% | "
        f"LEN={res4_len['exec_pass_at_1']*100:5.1f}% | MBPP={res4_mbpp['exec_pass_at_1']*100:5.1f}% | "
        f"ᾱ_code={mean_alpha_code:.2f} | {spec_tps:7.1f} tok/s ({spec_tps/max(ar_tps,1e-6):.2f}x AR, "
        f"{spec_tps/max(thr_own_1tok['kv_b1_tok_per_s'],1e-6):.2f}x own 1-tok)"
    )

    del m3, opt, sched
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    exp_a_report = {
        "seq_len": SEQ_LEN_A,
        "prompt_len": PROMPT_LEN_A,
        "target_len": TARGET_LEN_A,
        "steps": steps,
        "batch_size": B,
        "mbpp_stats": data["mbpp_stats"],
        "train_breakdown": data["train_breakdown"],
        "arms": arms_out,
    }
    return exp_a_report, ckpt_a_info, bench_prompts.detach().cpu()


def run_experiment_b(args, out_dir: pathlib.Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print("\n" + "=" * 78)
    print("EXPERIMENT B: Trace-Aligned Latent JEPA for Silent EXEC (Testing the 12% Wall)")
    print("=" * 78)
    data = build_experiment_b_dataset(
        n_train=args.n_train_b,
        n_test_id=args.n_eval_b,
        n_test_ood=args.n_eval_b,
        seed=args.seed + 35,
    )
    train_t = torch.from_numpy(data["train_tokens"]).to(DEVICE)
    train_tr = torch.from_numpy(data["train_traces"]).to(DEVICE)
    test_id_t = torch.from_numpy(data["test_id_tokens"]).to(DEVICE)
    test_ood_t = torch.from_numpy(data["test_ood_tokens"]).to(DEVICE)

    steps = args.steps_b
    B = args.batch_size_b
    d_model = args.d_model
    n_head = args.n_head
    d_ff_ar = args.d_ff_ar
    d_ff_jepa = args.d_ff_jepa
    use_amp = (DEVICE.type == "cuda")
    use_fused = (DEVICE.type == "cuda")
    models_out: Dict[str, Any] = {}
    ckpt_b_info: Dict[str, Any] = {}

    def _eval_b(name: str, model: nn.Module, gen_fn: Callable[[torch.Tensor], torch.Tensor], lat_fn: Callable[[torch.Tensor], torch.Tensor], train_s: float) -> Dict[str, Any]:
        model.eval()
        eb = min(64, max(1, B))
        pred_id = _generate_dataset_batched(gen_fn, test_id_t, PROMPT_LEN_B, TARGET_LEN_B, eb)
        pred_ood = _generate_dataset_batched(gen_fn, test_ood_t, PROMPT_LEN_B, TARGET_LEN_B, eb)
        res_id = _score_exec(pred_id, data["test_id_meta"])
        res_ood = _score_exec(pred_ood, data["test_ood_meta"])
        # Compute latent effective rank on ID test prompts
        with torch.no_grad():
            n_lat = min(256, len(test_id_t))
            with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=use_amp):
                z_lat = lat_fn(test_id_t[:n_lat, :PROMPT_LEN_B])
            erank = round(effective_rank(z_lat), 2)
        pinfo = model.count_params()
        rec = {
            **pinfo,
            "train_s": train_s,
            "latent_effective_rank": erank,
            "id_exec": res_id,
            "ood_len_exec": res_ood,
        }
        print(
            f"  => {name:20s} | params={pinfo['inference_params']/1e6:.2f}M | "
            f"ID Exact={res_id['exact_match']*100:5.2f}% (char={res_id['char_acc']*100:5.1f}%, MAE={res_id['mae']:5.1f}) | "
            f"OOD-Len Exact={res_ood['exact_match']*100:5.2f}% (char={res_ood['char_acc']*100:5.1f}%, MAE={res_ood['mae']:5.1f}) | "
            f"eRank={erank:.1f}"
        )
        return rec

    # 1. AR_GPT_8L
    print(f"\n[ExpB 1/3] Training AR_GPT_8L ({steps} steps, B={B})...")
    seed_everything(args.seed + 1)
    mb1 = CausalARGPT(d_model=d_model, n_layer=8, n_head=n_head, d_ff=d_ff_ar, max_seq_len=SEQ_LEN_B, prompt_len=PROMPT_LEN_B).to(DEVICE)
    opt = torch.optim.AdamW(mb1.parameters(), lr=6e-4, weight_decay=1e-2, fused=use_fused)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=5e-5)
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(train_t), (B,), device=DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, st = mb1.training_step(train_t[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mb1.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, max(1, steps // 2), steps):
            print(f"  AR_GPT_8L step={step:4d}/{steps} ({time.time()-t0:5.1f}s) | lm={st['lm']:.4f} tgt={st['tgt']:.4f}")
    models_out["AR_GPT_8L"] = _eval_b(
        "AR_GPT_8L",
        mb1,
        lambda p: mb1.generate_kv(p, n_new=TARGET_LEN_B),
        lambda p: mb1.forward(p, return_latent=True)[1][:, -1, :],
        round(time.time() - t0, 1),
    )
    del mb1, opt, sched
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. JEPA_NoTrace (20L R=4, block-level JEPA only)
    print(f"\n[ExpB 2/3] Training JEPA_NoTrace (20L R=4, {steps} steps, B={B})...")
    seed_everything(args.seed + 1)
    mb2 = TraceAlignedExecJEPA(d_model=d_model, n_head=n_head, d_ff=d_ff_jepa, n_loops=N_TRACE_STEPS, use_trace_alignment=False).to(DEVICE)
    opt = torch.optim.AdamW(mb2.parameters(), lr=6e-4, weight_decay=1e-2, fused=use_fused)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=5e-5)
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(train_t), (B,), device=DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, st = mb2.training_step(train_t[idx], trace_toks=None)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mb2.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, max(1, steps // 2), steps):
            print(f"  JEPA_NoTrace step={step:4d}/{steps} ({time.time()-t0:5.1f}s) | lm={st['lm']:.4f} ans={st['ans']:.4f}")
    models_out["JEPA_NoTrace"] = _eval_b(
        "JEPA_NoTrace",
        mb2,
        lambda p: mb2.generate_silent_kv(p, n_new=TARGET_LEN_B),
        lambda p: mb2.extract_prompt_latents(p),
        round(time.time() - t0, 1),
    )
    del mb2, opt, sched
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. JEPA_TraceAligned (20L R=4 + EMA TraceEncoder + InfoNCE + Cosine + SIGReg; 0 CoT @ inference!)
    print(f"\n[ExpB 3/3] Training JEPA_TraceAligned (20L R=4 + EMA Trace InfoNCE/Cos/SIGReg, {steps} steps, B={B})...")
    seed_everything(args.seed + 1)
    mb3 = TraceAlignedExecJEPA(d_model=d_model, n_head=n_head, d_ff=d_ff_jepa, n_loops=N_TRACE_STEPS, use_trace_alignment=True).to(DEVICE)
    opt = torch.optim.AdamW([p for p in mb3.parameters() if p.requires_grad], lr=6e-4, weight_decay=1e-2, fused=use_fused)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=5e-5)
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(train_t), (B,), device=DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, st = mb3.training_step(train_t[idx], trace_toks=train_tr[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mb3.parameters(), 1.0)
        opt.step()
        mb3.update_ema(decay=0.99)
        sched.step()
        if step in (1, max(1, steps // 2), steps):
            print(
                f"  JEPA_TraceAligned step={step:4d}/{steps} ({time.time()-t0:5.1f}s) | "
                f"lm={st['lm']:.4f} ans={st['ans']:.4f} infoNCE={st['infonce']:.3f} "
                f"cos={st['cos_tr']:.3f} sig={st['sigreg']:.3f}"
            )
    models_out["JEPA_TraceAligned"] = _eval_b(
        "JEPA_TraceAligned",
        mb3,
        lambda p: mb3.generate_silent_kv(p, n_new=TARGET_LEN_B),
        lambda p: mb3.extract_prompt_latents(p),
        round(time.time() - t0, 1),
    )

    ckpt_dir = out_dir / "code_track3_python_gen"
    ckpt_b_info = save_compact_fp16_checkpoint(
        mb3,
        ckpt_dir / "jepa_trace_exec_fp16.pt",
        metadata={
            "model": "TraceAlignedExecJEPA",
            "d_model": d_model,
            "n_head": n_head,
            "d_ff": d_ff_jepa,
            "n_loops": N_TRACE_STEPS,
            "prompt_len": PROMPT_LEN_B,
            "target_len": TARGET_LEN_B,
            "vocab_size": VOCAB_SIZE,
            "steps": steps,
        },
    )

    del mb3, opt, sched
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    exp_b_report = {
        "seq_len": SEQ_LEN_B,
        "prompt_len": PROMPT_LEN_B,
        "target_len": TARGET_LEN_B,
        "train_range": "range(1, 5..7)",
        "ood_range": "range(1, 8..11)",
        "steps": steps,
        "batch_size": B,
        "n_train": len(data["train_tokens"]),
        "n_test_id": len(data["test_id_meta"]),
        "n_test_ood": len(data["test_ood_meta"]),
        "models": models_out,
    }
    return exp_b_report, ckpt_b_info


# ============================================================================
# Fast Local CPU Smoke Test (<15s)
# ============================================================================
def run_smoke_test(out_dir: pathlib.Path) -> None:
    t0 = time.time()
    print("[SmokeTest] Verifying AST bug injector, real MBPP exec() verifier, zero leakage, "
          "full ~27M param counts, Par4_SpecVerify 100.0% bit-exactness, & tiny end-to-end run...")

    # 1. Verify AST bug injector & real sandboxed MBPP exec() on a real MBPP subset
    mbpp = build_real_mbpp_dataset(seed=42, max_bugs_per_train_fn=2, max_bugs_per_test_fn=1, max_train_raw=10, max_test_raw=10)
    assert mbpp["zero_leakage_verified"] is True
    assert len(mbpp["train"]) > 0 and len(mbpp["test"]) > 0, "Expected verified real MBPP AST-bug pairs!"
    for item in mbpp["test"][:4]:
        # Ground-truth line patch MUST pass 100% of real MBPP unit tests
        p_ok, p_syn, _ = verify_mbpp_line_patch(item["buggy_code"], item["target"], item["test_list"], item["setup_code"])
        assert p_ok and p_syn, f"GT MBPP line patch failed real exec(): {item['task_id']}"
        # Leaving buggy line unpatched MUST FAIL at least 1 real MBPP unit test
        b_ok, _, _ = verify_mbpp_line_patch(item["buggy_code"], f"L{item['line_num']}: {item['bug_line']}", item["test_list"], item["setup_code"])
        assert not b_ok, f"Buggy MBPP line unexpectedly passed all tests: {item['task_id']}"
    # Verify sandbox blocks dangerous imports
    bad_ok, _, _, bad_syn, _, _ = verify_mbpp_code("import os\ndef f(): return os.getcwd()", ["assert f()"])
    assert not bad_ok and not bad_syn, "Sandbox failed to block `import os`!"
    print(f"  [OK] Real MBPP AST bug injector + sandbox verifier + zero leakage ({len(mbpp['train'])} tr / {len(mbpp['test'])} te)")

    # 2. Verify FULL-SCALE (~26-28M) parameter counts across all 4 arms
    for name, mod in [
        ("AR_GPT_8L_KV", CausalARGPT(d_model=512, n_layer=8, n_head=8, d_ff=2176)),
        ("RecDepth_16L_CodeJEPA", RecurrentDepthCodeJEPA(d_model=512, n_head=8, d_ff=2048, n_loops=3)),
        ("Adaptive_20L_to_8L_Par4", AdaptiveDepthPar4CodeJEPA(d_model=512, n_head=8, d_ff=2048, max_loops=4)),
        ("TraceAlignedExecJEPA", TraceAlignedExecJEPA(d_model=512, n_head=8, d_ff=2048, n_loops=4, use_trace_alignment=True)),
    ]:
        pi = mod.count_params()
        assert 25_000_000 <= pi["inference_params"] <= 29_000_000, f"{name} params out of ~26-28M band: {pi}"
        print(f"  [OK] Full-scale {name:26s}: inference={pi['inference_params']/1e6:.2f}M, total={pi['total_params']/1e6:.2f}M")
        del mod

    # 3. Tiny end-to-end run (d_model=32, 2 steps) verifying training, Par4_SpecVerify 100.0% exactness,
    #    Trace-Aligned JEPA, compact FP16 checkpoints, GPU profiling block, JSON & 4-panel chart!
    smoke_args = argparse.Namespace(
        seed=42,
        d_model=32,
        n_head=4,
        d_ff_ar=128,
        d_ff_jepa=128,
        steps_a=2,
        steps_b=2,
        batch_size_a=4,
        batch_size_b=4,
        n_train_id_fix=12,
        n_train_exec=6,
        n_train_bridge=12,
        n_eval_a=2,
        n_train_b=12,
        n_eval_b=2,
        n_thr_prompts=2,
        n_exact_check=2,
        mbpp_max_train_raw=8,
        mbpp_max_test_raw=8,
    )
    smoke_out = out_dir / "_smoke_tmp"
    exp_a, ckpt_a, bench_prompts_cpu = run_experiment_a(smoke_args, smoke_out)
    exp_b, ckpt_b = run_experiment_b(smoke_args, smoke_out)

    # Verify lossless exactness assertion passed 100.0%
    proof = exp_a["arms"]["Adaptive_20L_to_8L_Par4_SpecVerify"]["lossless_proof"]
    assert proof["lossless_verified"] is True and proof["fp32_token_match_rate"] == 1.0
    assert proof["native_token_match_rate"] == 1.0

    # Verify compact FP16 checkpoints load cleanly & run 1-step profiling block!
    for cinfo in (ckpt_a, ckpt_b):
        loaded = torch.load(cinfo["path"], map_location="cpu", weights_only=True)
        assert "state_dict_fp16" in loaded and len(loaded["state_dict_fp16"]) > 10

    m_prof = AdaptiveDepthPar4CodeJEPA(
        d_model=smoke_args.d_model, n_head=smoke_args.n_head, d_ff=smoke_args.d_ff_jepa,
        max_loops=4, max_seq_len=SEQ_LEN_A, prompt_len=PROMPT_LEN_A,
    ).to(DEVICE)
    ckpt_loaded = torch.load(ckpt_a["path"], map_location=DEVICE, weights_only=True)
    m_prof.load_state_dict({k: v.float() for k, v in ckpt_loaded["state_dict_fp16"].items()}, strict=False)
    m_prof.eval()
    full_prof, compact_prof = run_gpu_profiling_suite(
        m_prof, bench_prompts_cpu.to(DEVICE), smoke_args, smoke_out, n_profile_samples=1, n_kernel_iters=1
    )
    assert pathlib.Path(compact_prof["profile_json_path"]).exists()
    assert len(full_prof["arms"]["Adaptive_20L_to_8L_Par4_SpecVerify"]["top_10_kernels"]) > 0
    del m_prof

    # Verify JSON & 4-panel PNG render cleanly
    report = {
        "benchmark": "Code Track 3 Smoke Test",
        "device": "CPU (smoke)",
        "elapsed_s": round(time.time() - t0, 2),
        "checkpoints": {"adaptive_par4": ckpt_a, "jepa_trace_exec": ckpt_b},
        "profiling": compact_prof,
        "experiment_a": exp_a,
        "experiment_b": exp_b,
    }
    json_p = smoke_out / "code_track3_smoke.json"
    png_p = smoke_out / "fig_code_track3_smoke.png"
    json_p.write_text(json.dumps(report, indent=2))
    plot_track3_figure(report, png_p)
    assert json_p.exists() and png_p.exists() and png_p.stat().st_size > 10_000

    # Clean up temporary smoke folder so workspace stays spotless
    import shutil
    shutil.rmtree(smoke_out, ignore_errors=True)
    print(f"\n[SmokeTest] PASSED 100% in {time.time() - t0:.2f}s!")


# ============================================================================
# CLI Main Entrypoint
# ============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Code Track 3: Real MBPP Bugfix, OOD Generalization, Lossless Par4 SpecVerify & Trace-Aligned Silent EXEC"
    )
    parser.add_argument("--smoke-test", action="store_true", help="Run fast (<15s) local CPU verification & exit")
    parser.add_argument("--out-dir", type=str, default="artifacts", help="Base output directory (default: artifacts)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-head", type=int, default=8)
    parser.add_argument("--d-ff-ar", type=int, default=2176)
    parser.add_argument("--d-ff-jepa", type=int, default=2048)
    parser.add_argument("--steps-a", type=int, default=2400, help="Training steps per arm in Experiment A (default: 2400)")
    parser.add_argument("--steps-b", type=int, default=2000, help="Training steps per model in Experiment B (default: 2000)")
    parser.add_argument("--batch-size-a", type=int, default=96)
    parser.add_argument("--batch-size-b", type=int, default=128)
    parser.add_argument("--n-train-id-fix", type=int, default=8000)
    parser.add_argument("--n-train-exec", type=int, default=4000)
    parser.add_argument("--n-train-bridge", type=int, default=6000)
    parser.add_argument("--n-eval-a", type=int, default=256)
    parser.add_argument("--n-train-b", type=int, default=16000)
    parser.add_argument("--n-eval-b", type=int, default=512)
    parser.add_argument("--n-thr-prompts", type=int, default=32)
    parser.add_argument("--n-exact-check", type=int, default=16)
    parser.add_argument("--mbpp-max-train-raw", type=int, default=None)
    parser.add_argument("--mbpp-max-test-raw", type=int, default=None)
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    if args.smoke_test:
        run_smoke_test(out_dir)
        return

    t_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        dev_name = torch.cuda.get_device_name(0)
    else:
        dev_name = "CPU"
    print(f"=== Code Track 3: Executable Python Generalization on {dev_name} ===")

    exp_a, ckpt_a, bench_prompts_cpu = run_experiment_a(args, out_dir)
    exp_b, ckpt_b = run_experiment_b(args, out_dir)

    # Fast (~5-10s) GPU profiling block at end using the real trained Adaptive_20L_to_8L_Par4 checkpoint
    m_prof = AdaptiveDepthPar4CodeJEPA(
        d_model=args.d_model, n_head=args.n_head, d_ff=args.d_ff_jepa,
        max_loops=4, max_seq_len=SEQ_LEN_A, prompt_len=PROMPT_LEN_A,
    ).to(DEVICE)
    ckpt_loaded = torch.load(ckpt_a["path"], map_location=DEVICE, weights_only=True)
    m_prof.load_state_dict({k: v.float() for k, v in ckpt_loaded["state_dict_fp16"].items()}, strict=False)
    m_prof.eval()
    _, compact_prof = run_gpu_profiling_suite(
        m_prof, bench_prompts_cpu.to(DEVICE), args, out_dir, n_profile_samples=8, n_kernel_iters=2
    )
    del m_prof
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report = {
        "benchmark": "Code Track 3: Executable Python Generalization, Real MBPP Bugfix, Lossless Par4 SpecVerify & Trace-Aligned Silent EXEC",
        "device": dev_name,
        "elapsed_s": round(time.time() - t_all, 1),
        "checkpoints": {
            "adaptive_par4_code_jepa": ckpt_a,
            "jepa_trace_exec": ckpt_b,
        },
        "profiling": compact_prof,
        "experiment_a": exp_a,
        "experiment_b": exp_b,
    }

    report_path = out_dir / "code_track3_python_generalization.json"
    fig_path = out_dir / "fig_code_track3_python_gen.png"
    report_path.write_text(json.dumps(report, indent=2))
    plot_track3_figure(report, fig_path)

    print(f"\n=== CODE TRACK 3 COMPLETE in {report['elapsed_s'] / 60.0:.2f} min! ===")
    print(f"  Report:      {report_path}")
    print(f"  Figure:      {fig_path}")
    print(f"  Profile:     {compact_prof['profile_json_path']}")
    print(f"  CheckpointA: {ckpt_a['path']} ({ckpt_a['size_mb']:.2f} MB)")
    print(f"  CheckpointB: {ckpt_b['path']} ({ckpt_b['size_mb']:.2f} MB)")


if __name__ == "__main__":
    main()

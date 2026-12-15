#!/usr/bin/env python3
"""Track 2: Official MTEB Code / CoIR Zero-Leakage Size-Adjusted SOTA Benchmark.

Runs a clean, apples-to-apples 6-model showdown (3 off-the-shelf baselines + 3 trained arms)
on 1x GPU (CUDA BF16, B=256) proving size-adjusted SOTA on official unseen code retrieval:

Official Verified HuggingFace Datasets (Zero-Leakage Protocol):
  - Training Set (100% public, strictly repo-disjoint from all eval splits):
      * Default (`coir_csn_python`): `CoIR-Retrieval/CodeSearchNet` `python-qrels` (`train`,
        251,820 pairs) joined with `python-corpus` (docstrings) and `python-queries` (Python
        code). NOTE: Verified live schema of `CoIR-Retrieval/CodeSearchNet` stores Python code
        in `python-queries` and docstrings in `python-corpus`; we strip docstrings cleanly via
        Python AST/regex so there is zero lexical shortcut!
      * Optional (`st_codesearchnet`): `sentence-transformers/codesearchnet` (`pair`, `train`,
        1,375,067 multi-lang `(comment, code)` pairs).
      * Explicit Zero-Leakage Deduplication: hashes every normalized code body & docstring/query
        from ALL eval corpora (`CoSQA` full 20,604 corpus + test queries, `CoIR-Retrieval/CodeSearchNet`
        `python` test 14,918 corpus + queries, and `mteb/CodeSearchNetRetrieval` python test) and
        drops ANY overlapping training pair before training!
      * 3rd Platonic JEPA View (constructed on-the-fly for every training code sample):
        clean AST structural signature summary (`def name(args) | calls: ... | returns: ... | flow: ...`)
        so the embedder learns a unified 3-view manifold (`docstring <-> code <-> AST signature`).

  - Official Unseen Test Benchmarks (NEVER touched in training):
      1. `CoIR-Retrieval/cosqa` official `test` split:
         500 unseen web-search Python queries (`default/test`, `queries/queries`) over the
         FULL 20,604 real Python function corpus (`corpus/corpus`).
      2. `CoIR-Retrieval/CodeSearchNet` official `python` `test` split:
         1,000 unseen docstring queries over ALL 14,918 unseen docstring-stripped Python test
         functions (`python-qrels/test`, `python-corpus`, `python-queries`).
      3. Bonus official `mteb/CodeSearchNetRetrieval` `python` `test` split (1,000 unseen
         docstring queries over 1,000 pre-stripped Python functions) logged in the JSON report.

Models Evaluated (6-Model Showdown):
  - Baseline 0a: Off-the-shelf `sentence-transformers/all-MiniLM-L6-v2` (22.7M)
  - Baseline 0b: Off-the-shelf `BAAI/bge-small-en-v1.5` (33.4M)
  - Baseline 0c: Off-the-shelf `BAAI/bge-large-en-v1.5` (335.1M, 10x larger!)
  - Arm 1:       `Standard-33M` (`bge-small` warm-start, 12L, InfoNCE only, identical data/steps)
  - Arm 2:       `JEPA-Embed-33M (Scratch)` (Recurrent-Depth 16L [2+4x3+2] + Queue-SADL +
                 SIGReg + 3-View Multi-View Platonic JEPA, zero pretrained weights, ~31.4M)
  - Arm 3:       `JEPA-Embed-33M (Warm + RecDepth-16L)` (`bge-small` warm-start + Recurrent-Depth
                 16L [4+4x2+4, zero-init residual gate] + Queue-SADL + SIGReg + 3-View Platonic
                 JEPA, exact 33.4M inference params!)

Outputs (`artifacts/embed_track2_mteb_code/`):
  - `track2_mteb_code_report.json`
  - `fig_track2_mteb_code_jepa.png`
  - `arm3_jepa_embed_33m_best.pt`
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import pathlib
import random
import re
import sys
import textwrap
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Allow direct execution from repo root or scripts/
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from split_jepa.jepa_embedder import (  # noqa: E402
    PlatonicJEPAPredictor,
    QueueSADLSIGReg,
    RecurrentDepthJEPAEmbedder,
    compute_retrieval_metrics,
    symmetric_infonce_loss,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# ============================================================================
# 1. Text Normalization, Docstring Stripping & 3rd Platonic AST View
# ============================================================================

_TRIPLE_QUOTE_DOC_RE = re.compile(
    r'([ \t]*(?:async[ \t]+)?def[ \t]+[^\n]+:\s*\n[ \t]*)(?:[rRuUfFbB]{0,2})(?:"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\')[ \t]*\n?',
    re.MULTILINE,
)
_DEF_SIG_RE = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)", re.MULTILINE)
_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_.]*)\s*\(")
_RET_RE = re.compile(r"\breturn\b([^\n;]{0,60})")
_PY_KEYWORDS = ("if", "elif", "else", "for", "while", "try", "except", "with", "yield", "raise", "assert", "lambda", "async", "await")


def normalize_for_dedup(text: str) -> str:
    """Whitespace-insensitive lowercase fingerprint for exact zero-leakage dedup."""
    return re.sub(r"\s+", " ", text.strip()).lower()


def hash_text(text: str) -> str:
    return hashlib.sha1(normalize_for_dedup(text).encode("utf-8", errors="ignore")).hexdigest()


def strip_python_docstring(code: str) -> str:
    """Remove leading function/class/module docstring from Python code cleanly.

    Uses Python's `ast` first (exact line spans, zero false positives), falling back
    to a conservative regex for Python-2 or snippet-only code that fails `ast.parse`.
    """
    if not code or not code.strip():
        return ""
    dedented = textwrap.dedent(code)
    try:
        tree = ast.parse(dedented)
        lines = dedented.splitlines(keepends=True)
        spans_to_remove: List[Tuple[int, int]] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    doc_node = node.body[0]
                    start = getattr(doc_node, "lineno", None)
                    end = getattr(doc_node, "end_lineno", None)
                    if start is not None and end is not None:
                        spans_to_remove.append((start - 1, end))
        if spans_to_remove:
            drop_lines: Set[int] = set()
            for s, e in spans_to_remove:
                for idx in range(max(0, s), min(len(lines), e)):
                    drop_lines.add(idx)
            cleaned = "".join(ln for i, ln in enumerate(lines) if i not in drop_lines).strip()
            if cleaned:
                return cleaned
    except SyntaxError:
        pass

    # Fallback regex for Python 2 / incomplete snippets
    cleaned = _TRIPLE_QUOTE_DOC_RE.sub(r"\1", dedented, count=1).strip()
    return cleaned if cleaned else dedented.strip()


def _unparse_short(node: Optional[ast.AST], max_chars: int = 40) -> str:
    if node is None:
        return ""
    try:
        txt = ast.unparse(node)
    except Exception:
        txt = type(node).__name__
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt[:max_chars]


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def build_structural_signature_view(code: str) -> str:
    """Construct the 3rd Platonic JEPA View: compact AST structural signature summary.

    Extracts:
      - Function signature (`def name(args) -> ret_ann`)
      - Distinct callee names (`calls: ...`)
      - Return / raise expressions (`returns: ...`, `raises: ...`)
      - Control-flow & structural keywords (`flow: ...`)
      - Referenced attributes / imports (`attrs: ...`)

    Falls back gracefully to regex signature + call + keyword extraction for Python-2
    or non-Python code (when using `st_codesearchnet`).
    """
    cleaned = strip_python_docstring(code)
    dedented = textwrap.dedent(cleaned)

    try:
        tree = ast.parse(dedented)
        sig_str = ""
        calls: List[str] = []
        seen_calls: Set[str] = set()
        returns: List[str] = []
        raises: List[str] = []
        flow: List[str] = []
        seen_flow: Set[str] = set()
        attrs: List[str] = []
        seen_attrs: Set[str] = set()

        def add_flow(tag: str) -> None:
            if tag not in seen_flow:
                seen_flow.add(tag)
                flow.append(tag)

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not sig_str:
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                arg_parts: List[str] = []
                for a in node.args.posonlyargs + node.args.args:
                    if a.annotation is not None:
                        arg_parts.append(f"{a.arg}:{_unparse_short(a.annotation, 18)}")
                    else:
                        arg_parts.append(a.arg)
                if node.args.vararg:
                    arg_parts.append(f"*{node.args.vararg.arg}")
                for a in node.args.kwonlyargs:
                    arg_parts.append(a.arg)
                if node.args.kwarg:
                    arg_parts.append(f"**{node.args.kwarg.arg}")
                ret_ann = f" -> {_unparse_short(node.returns, 24)}" if node.returns is not None else ""
                sig_str = f"{prefix} {node.name}({', '.join(arg_parts[:10])}){ret_ann}"
                if isinstance(node, ast.AsyncFunctionDef):
                    add_flow("async")
            elif isinstance(node, ast.Call):
                cname = _call_name(node.func)
                if cname and cname not in seen_calls and len(calls) < 12:
                    seen_calls.add(cname)
                    calls.append(cname)
            elif isinstance(node, ast.Return):
                add_flow("return")
                if node.value is not None and len(returns) < 4:
                    returns.append(_unparse_short(node.value, 32))
            elif isinstance(node, ast.Raise):
                add_flow("raise")
                if node.exc is not None and len(raises) < 3:
                    raises.append(_unparse_short(node.exc, 28))
            elif isinstance(node, ast.For):
                add_flow("for")
            elif isinstance(node, ast.AsyncFor):
                add_flow("async_for")
            elif isinstance(node, ast.While):
                add_flow("while")
            elif isinstance(node, ast.If):
                add_flow("if")
            elif isinstance(node, ast.Try):
                add_flow("try_except")
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                add_flow("with")
            elif isinstance(node, (ast.Yield, ast.YieldFrom)):
                add_flow("yield")
            elif isinstance(node, (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
                add_flow("comprehension")
            elif isinstance(node, ast.Lambda):
                add_flow("lambda")
            elif isinstance(node, ast.Assert):
                add_flow("assert")
            elif isinstance(node, ast.Attribute):
                aname = node.attr
                if aname and not aname.startswith("__") and aname not in seen_attrs and len(attrs) < 10:
                    seen_attrs.add(aname)
                    attrs.append(aname)

        parts: List[str] = []
        if sig_str:
            parts.append(sig_str)
        if calls:
            parts.append("calls: " + ", ".join(calls))
        if returns:
            parts.append("returns: " + "; ".join(returns))
        if raises:
            parts.append("raises: " + ", ".join(raises))
        if flow:
            parts.append("flow: " + ", ".join(flow))
        if not calls and attrs:
            parts.append("attrs: " + ", ".join(attrs))
        if parts:
            return " | ".join(parts)
    except SyntaxError:
        pass

    # Regex fallback (Python 2 or non-Python multi-lang code)
    parts = []
    m_def = _DEF_SIG_RE.search(dedented)
    if m_def:
        args_clean = re.sub(r"\s+", " ", m_def.group(2)).strip()[:80]
        parts.append(f"def {m_def.group(1)}({args_clean})")
    else:
        first_line = next((ln.strip() for ln in dedented.splitlines() if ln.strip()), "")
        if first_line:
            parts.append(first_line[:100])

    raw_calls = []
    seen_c: Set[str] = set()
    skip_kw = set(_PY_KEYWORDS) | {"def", "class", "return", "print", "function", "switch", "catch"}
    if m_def:
        skip_kw.add(m_def.group(1))
    for m in _CALL_RE.finditer(dedented):
        name = m.group(1)
        if name not in skip_kw and name not in seen_c:
            seen_c.add(name)
            raw_calls.append(name)
            if len(raw_calls) >= 12:
                break
    if raw_calls:
        parts.append("calls: " + ", ".join(raw_calls))

    rets = [re.sub(r"\s+", " ", m.group(1)).strip()[:32] for m in _RET_RE.finditer(dedented)]
    rets = [r for r in rets if r][:3]
    if rets:
        parts.append("returns: " + "; ".join(rets))

    kws = [kw for kw in _PY_KEYWORDS if re.search(rf"\b{kw}\b", dedented)]
    if kws:
        parts.append("flow: " + ", ".join(kws[:8]))

    return " | ".join(parts) if parts else dedented[:160]


# ============================================================================
# 2. Official HuggingFace Dataset Loaders + Zero-Leakage Deduplication
# ============================================================================


@dataclass
class EvalBenchmark:
    name: str
    display_name: str
    queries: List[str]
    corpus: List[str]
    qrels: List[Dict[int, float]]
    meta: Dict[str, Any]


@dataclass
class TrainTriple:
    docstring: str
    code: str
    ast_sig: str


def load_cosqa_eval() -> Tuple[EvalBenchmark, Set[str], Set[str]]:
    """Load official `CoIR-Retrieval/cosqa` test split (500 queries x 20,604 corpus).

    Verified live HF schema:
      - config='queries', split='queries' -> ['_id', 'partition', 'text', 'title', 'language', 'meta_information'] (20,604)
      - config='corpus',  split='corpus'  -> ['_id', 'partition', 'text', 'title', 'language', 'meta_information'] (20,604)
      - config='default', split='test'    -> ['query-id', 'corpus-id', 'score'] (500)
    """
    from datasets import load_dataset

    t0 = time.time()
    q_ds = load_dataset("CoIR-Retrieval/cosqa", "queries", split="queries")
    c_ds = load_dataset("CoIR-Retrieval/cosqa", "corpus", split="corpus")
    qrels_ds = load_dataset("CoIR-Retrieval/cosqa", "default", split="test")

    query_text_by_id = {row["_id"]: row["text"] for row in q_ds}

    corpus_texts: List[str] = []
    corpus_id_to_idx: Dict[str, int] = {}
    code_hashes: Set[str] = set()
    for row in c_ds:
        cid = row["_id"]
        txt = row["text"]
        corpus_id_to_idx[cid] = len(corpus_texts)
        corpus_texts.append(txt)
        code_hashes.add(hash_text(txt))
        code_hashes.add(hash_text(strip_python_docstring(txt)))

    # Group qrels by query-id preserving deterministic order
    qrels_by_qid: Dict[str, Dict[int, float]] = {}
    for row in qrels_ds:
        qid = row["query-id"]
        cid = row["corpus-id"]
        score = float(row["score"])
        if score <= 0.0:
            continue
        if qid in query_text_by_id and cid in corpus_id_to_idx:
            qrels_by_qid.setdefault(qid, {})[corpus_id_to_idx[cid]] = score

    eval_queries: List[str] = []
    eval_qrels: List[Dict[int, float]] = []
    query_hashes: Set[str] = set()
    for qid, rel_map in qrels_by_qid.items():
        qtxt = query_text_by_id[qid]
        eval_queries.append(qtxt)
        eval_qrels.append(rel_map)
        query_hashes.add(hash_text(qtxt))

    # Also hash ALL cosqa queries so zero cosqa queries appear in train
    for row in q_ds:
        query_hashes.add(hash_text(row["text"]))

    bench = EvalBenchmark(
        name="cosqa",
        display_name="CoSQA (500q x 20.6k)",
        queries=eval_queries,
        corpus=corpus_texts,
        qrels=eval_qrels,
        meta={
            "hf_dataset": "CoIR-Retrieval/cosqa",
            "split": "test",
            "num_queries": len(eval_queries),
            "num_corpus": len(corpus_texts),
            "load_s": round(time.time() - t0, 1),
        },
    )
    print(
        f"[Data] CoSQA official test loaded in {bench.meta['load_s']}s: "
        f"{len(eval_queries)} queries over {len(corpus_texts):,} functions"
    )
    return bench, code_hashes, query_hashes


def load_csn_python_eval_and_train(
    *,
    train_source: str = "coir_csn_python",
    max_train_pairs: int = 150_000,
    n_csn_test_queries: int = 1_000,
    cosqa_code_hashes: Set[str],
    cosqa_query_hashes: Set[str],
    seed: int = 42,
    include_mteb_csn: bool = True,
) -> Tuple[List[TrainTriple], EvalBenchmark, Optional[EvalBenchmark], Dict[str, Any]]:
    """Load official CodeSearchNet Python eval benchmark(s) + strictly deduplicated training triples.

    Verified live HF schema of `CoIR-Retrieval/CodeSearchNet`:
      - `python-queries` (`split='queries'`, 280,652 rows): `_id`, `partition`, `text` (PYTHON CODE!), `title`, `language`
      - `python-corpus`  (`split='corpus'`,  280,310 rows): `_id`, `partition`, `text` (DOCSTRING!),   `title`, `language`
      - `python-qrels`   (`train`=251,820, `valid`=13,914, `test`=14,918): `query-id` (code `_id`), `corpus-id` (doc `_id`), `score`

    Because `python-queries` contains Python functions with embedded docstrings and `python-corpus`
    contains the docstrings, we:
      1. Form genuine Text-to-Code Retrieval: Query = docstring (`python-corpus`), Corpus = docstring-stripped Python code (`python-queries`).
      2. Evaluate `n_csn_test_queries` (1,000) unseen test docstring queries over the FULL 14,918 unseen test Python code corpus.
      3. Optionally also load official `mteb/CodeSearchNetRetrieval` (`python-queries`, `python-corpus`, `python-qrels`, `test`, 1,000 x 1,000).
      4. Deduplicate the training split against EVERY eval code body (raw + stripped) and docstring/query across ALL benchmarks!
    """
    from datasets import load_dataset

    t0 = time.time()
    rng = random.Random(seed)

    # 1. Load CoIR-Retrieval/CodeSearchNet Python configs
    print("[Data] Loading CoIR-Retrieval/CodeSearchNet (python-corpus, python-queries, python-qrels)...")
    csn_doc_ds = load_dataset("CoIR-Retrieval/CodeSearchNet", "python-corpus", split="corpus")
    csn_code_ds = load_dataset("CoIR-Retrieval/CodeSearchNet", "python-queries", split="queries")
    csn_qrels_test = load_dataset("CoIR-Retrieval/CodeSearchNet", "python-qrels", split="test")

    # Build lookup tables by _id (and track test partition directly)
    doc_by_id: Dict[str, str] = {}
    code_by_id: Dict[str, str] = {}
    for row in csn_doc_ds:
        doc_by_id[row["_id"]] = row["text"]
    for row in csn_code_ds:
        code_by_id[row["_id"]] = row["text"]

    # Build official CoIR-Retrieval/CodeSearchNet Python TEST benchmark (Text-to-Code, docstring-stripped)
    test_pairs_all: List[Tuple[str, str, str]] = []  # (doc_id, docstring, stripped_code)
    eval_code_hashes: Set[str] = set(cosqa_code_hashes)
    eval_doc_hashes: Set[str] = set(cosqa_query_hashes)

    test_corpus_texts: List[str] = []
    test_code_id_to_idx: Dict[str, int] = {}
    test_qrels_by_doc_id: Dict[str, Dict[int, float]] = {}

    for row in csn_qrels_test:
        if float(row["score"]) <= 0.0:
            continue
        code_id = row["query-id"]
        doc_id = row["corpus-id"]
        raw_code = code_by_id.get(code_id, "")
        doc_txt = doc_by_id.get(doc_id, "")
        if not raw_code.strip() or not doc_txt.strip():
            continue
        stripped = strip_python_docstring(raw_code)
        if not stripped.strip():
            continue

        eval_code_hashes.add(hash_text(raw_code))
        eval_code_hashes.add(hash_text(stripped))
        eval_doc_hashes.add(hash_text(doc_txt))

        if code_id not in test_code_id_to_idx:
            test_code_id_to_idx[code_id] = len(test_corpus_texts)
            test_corpus_texts.append(stripped)

        c_idx = test_code_id_to_idx[code_id]
        test_qrels_by_doc_id.setdefault(doc_id, {})[c_idx] = float(row["score"])
        test_pairs_all.append((doc_id, doc_txt, stripped))

    # Deterministic 1,000 unseen test queries over the FULL unseen test corpus (14,918 functions)
    unique_test_doc_ids = list(test_qrels_by_doc_id.keys())
    if n_csn_test_queries < len(unique_test_doc_ids):
        rng_eval = random.Random(seed)
        sampled_doc_ids = rng_eval.sample(unique_test_doc_ids, n_csn_test_queries)
    else:
        sampled_doc_ids = unique_test_doc_ids

    csn_eval_queries = [doc_by_id[did] for did in sampled_doc_ids]
    csn_eval_qrels = [test_qrels_by_doc_id[did] for did in sampled_doc_ids]

    csn_bench = EvalBenchmark(
        name="csn_python_test",
        display_name=f"CSN-Python Test ({len(csn_eval_queries)}q x {len(test_corpus_texts)/1000:.1f}k)",
        queries=csn_eval_queries,
        corpus=test_corpus_texts,
        qrels=csn_eval_qrels,
        meta={
            "hf_dataset": "CoIR-Retrieval/CodeSearchNet",
            "config_note": "Text-to-Code: python-corpus (docstring query) -> docstring-stripped python-queries (Python code corpus)",
            "split": "test",
            "num_queries": len(csn_eval_queries),
            "total_test_queries_available": len(unique_test_doc_ids),
            "num_corpus": len(test_corpus_texts),
            "docstring_stripped": True,
        },
    )
    print(
        f"[Data] CSN-Python official test ready: {len(csn_eval_queries)} unseen queries "
        f"over {len(test_corpus_texts):,} unseen docstring-stripped functions"
    )

    # 2. Bonus official `mteb/CodeSearchNetRetrieval` (1,000 x 1,000, pre-stripped)
    mteb_bench: Optional[EvalBenchmark] = None
    if include_mteb_csn:
        try:
            mq = load_dataset("mteb/CodeSearchNetRetrieval", "python-queries", split="test")
            mc = load_dataset("mteb/CodeSearchNetRetrieval", "python-corpus", split="test")
            mr = load_dataset("mteb/CodeSearchNetRetrieval", "python-qrels", split="test")

            mq_by_id = {r["id"]: r["text"] for r in mq}
            mc_texts: List[str] = []
            mc_id_to_idx: Dict[str, int] = {}
            for r in mc:
                mc_id_to_idx[r["id"]] = len(mc_texts)
                mc_texts.append(r["text"])
                eval_code_hashes.add(hash_text(r["text"]))
                eval_code_hashes.add(hash_text(strip_python_docstring(r["text"])))
            for r in mq:
                eval_doc_hashes.add(hash_text(r["text"]))

            mqrels_map: Dict[str, Dict[int, float]] = {}
            for r in mr:
                if float(r["score"]) > 0 and r["query-id"] in mq_by_id and r["corpus-id"] in mc_id_to_idx:
                    mqrels_map.setdefault(r["query-id"], {})[mc_id_to_idx[r["corpus-id"]]] = float(r["score"])

            mq_list = [mq_by_id[qid] for qid in mqrels_map]
            mr_list = [mqrels_map[qid] for qid in mqrels_map]
            mteb_bench = EvalBenchmark(
                name="mteb_csn_python",
                display_name=f"MTEB-CSN-Py ({len(mq_list)}q x {len(mc_texts)})",
                queries=mq_list,
                corpus=mc_texts,
                qrels=mr_list,
                meta={
                    "hf_dataset": "mteb/CodeSearchNetRetrieval",
                    "split": "test",
                    "num_queries": len(mq_list),
                    "num_corpus": len(mc_texts),
                },
            )
            print(f"[Data] MTEB/CodeSearchNetRetrieval bonus eval loaded: {len(mq_list)}q x {len(mc_texts)}c")
        except Exception as e:
            print(f"[Data] Warning: skipping bonus mteb/CodeSearchNetRetrieval ({e})")

    # 3. Build strictly disjoint, explicitly deduplicated training set + 3rd Platonic AST view
    raw_pairs: List[Tuple[str, str]] = []
    if train_source == "coir_csn_python":
        csn_qrels_train = load_dataset("CoIR-Retrieval/CodeSearchNet", "python-qrels", split="train")
        for row in csn_qrels_train:
            if float(row["score"]) <= 0.0:
                continue
            raw_code = code_by_id.get(row["query-id"], "")
            doc_txt = doc_by_id.get(row["corpus-id"], "")
            if raw_code and doc_txt:
                raw_pairs.append((doc_txt, raw_code))
    elif train_source == "st_codesearchnet":
        # Verified live schema: config='pair', split='train', columns=['comment', 'code'] (1,375,067 rows)
        st_ds = load_dataset("sentence-transformers/codesearchnet", "pair", split="train")
        n_scan = min(len(st_ds), max_train_pairs * 2)
        idxs = rng.sample(range(len(st_ds)), n_scan) if n_scan < len(st_ds) else list(range(len(st_ds)))
        for idx in idxs:
            row = st_ds[idx]
            raw_pairs.append((row["comment"], row["code"]))
    else:
        raise ValueError(f"Unsupported --train-source: {train_source!r}")

    rng.shuffle(raw_pairs)

    dedup_code_overlap = 0
    dedup_doc_overlap = 0
    dedup_internal_dup = 0
    filtered_short = 0
    seen_train_code_hashes: Set[str] = set()
    train_triples: List[TrainTriple] = []

    t_ast = time.time()
    for doc_txt, raw_code in raw_pairs:
        doc_clean = doc_txt.strip()
        if len(doc_clean) < 10 or len(raw_code.strip()) < 20:
            filtered_short += 1
            continue

        # Strip docstring from code so training has ZERO docstring-copy leakage
        code_clean = strip_python_docstring(raw_code)
        if len(code_clean) < 16:
            filtered_short += 1
            continue

        h_raw = hash_text(raw_code)
        h_clean = hash_text(code_clean)
        h_doc = hash_text(doc_clean)

        if h_raw in eval_code_hashes or h_clean in eval_code_hashes:
            dedup_code_overlap += 1
            continue
        if h_doc in eval_doc_hashes:
            dedup_doc_overlap += 1
            continue
        if h_clean in seen_train_code_hashes:
            dedup_internal_dup += 1
            continue

        seen_train_code_hashes.add(h_clean)
        ast_sig = build_structural_signature_view(code_clean)
        train_triples.append(TrainTriple(docstring=doc_clean, code=code_clean, ast_sig=ast_sig))
        if len(train_triples) >= max_train_pairs:
            break

    # Final hard assertion verifying ZERO leakage between train and eval hashes
    leak_count = sum(
        1
        for tr in train_triples
        if hash_text(tr.code) in eval_code_hashes or hash_text(tr.docstring) in eval_doc_hashes
    )
    assert leak_count == 0, f"Leakage assertion failed: {leak_count} overlapping items!"

    data_audit = {
        "train_source": train_source,
        "raw_train_candidates": len(raw_pairs),
        "dedup_removed_eval_code_overlap": dedup_code_overlap,
        "dedup_removed_eval_doc_overlap": dedup_doc_overlap,
        "dedup_removed_internal_dups": dedup_internal_dup,
        "filtered_short": filtered_short,
        "final_train_triples": len(train_triples),
        "zero_leakage_verified": True,
        "eval_code_hash_count": len(eval_code_hashes),
        "eval_doc_hash_count": len(eval_doc_hashes),
        "ast_view_prep_s": round(time.time() - t_ast, 1),
        "total_data_prep_s": round(time.time() - t0, 1),
        "sample_ast_view": train_triples[0].ast_sig[:220] if train_triples else "",
    }
    print(
        f"[Data] Prepared {len(train_triples):,} zero-leakage 3-view training triples in "
        f"{data_audit['ast_view_prep_s']}s (removed eval overlap: code={dedup_code_overlap}, "
        f"doc={dedup_doc_overlap}, internal_dup={dedup_internal_dup})"
    )
    if train_triples:
        print(f"  Sample AST 3rd view: {train_triples[0].ast_sig[:140]}")

    return train_triples, csn_bench, mteb_bench, data_audit


# ============================================================================
# 3. Dataset & Batch Collation
# ============================================================================


class ThreeViewCodeDataset(Dataset):
    def __init__(self, triples: Sequence[TrainTriple]) -> None:
        self.triples = triples

    def __len__(self) -> int:
        return len(self.triples)

    def __getitem__(self, idx: int) -> Tuple[str, str, str]:
        t = self.triples[idx]
        return t.docstring, t.code, t.ast_sig


def make_collate_fn(tokenizer: Any, max_query_len: int, max_code_len: int, max_ast_len: int, use_ast_view: bool):
    def collate(batch: List[Tuple[str, str, str]]) -> Dict[str, Dict[str, torch.Tensor]]:
        docs = [b[0] for b in batch]
        codes = [b[1] for b in batch]
        out = {
            "doc": dict(
                tokenizer(
                    docs,
                    padding=True,
                    truncation=True,
                    max_length=max_query_len,
                    return_tensors="pt",
                )
            ),
            "code": dict(
                tokenizer(
                    codes,
                    padding=True,
                    truncation=True,
                    max_length=max_code_len,
                    return_tensors="pt",
                )
            ),
        }
        if use_ast_view:
            asts = [b[2] for b in batch]
            out["ast"] = dict(
                tokenizer(
                    asts,
                    padding=True,
                    truncation=True,
                    max_length=max_ast_len,
                    return_tensors="pt",
                )
            )
        return out

    return collate


# ============================================================================
# 4. Off-the-Shelf Baseline Encoder & Unified Evaluation Pipeline
# ============================================================================


class OffTheShelfHFEncoder(nn.Module):
    """Clean HuggingFace AutoModel wrapper supporting CLS (BGE) and Mean (MiniLM) pooling."""

    def __init__(self, model_name: str, pooling: str = "cls") -> None:
        super().__init__()
        from transformers import AutoModel

        self.model_name = model_name
        self.pooling = pooling
        self.backbone = AutoModel.from_pretrained(model_name)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.backbone.parameters())

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = out.last_hidden_state
        if self.pooling == "cls":
            h = last_hidden[:, 0, :]
        elif self.pooling == "mean":
            mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden.dtype)
            h = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        else:
            raise ValueError(f"Unknown pooling mode: {self.pooling}")
        return F.normalize(h.float(), p=2, dim=-1)


@torch.no_grad()
def encode_texts(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    batch_size: int = 512,
    max_length: int = 192,
    prefix: str = "",
    use_amp: bool = True,
) -> torch.Tensor:
    """Encode a list of strings into L2-normalized FP32 embeddings on GPU/CPU.

    Sorts by character length internally for minimal padding waste (2-3x faster!),
    then restores exact original order.
    """
    model.eval()
    n = len(texts)
    if n == 0:
        return torch.empty(0, 1, dtype=torch.float32)

    prefixed = [prefix + t for t in texts] if prefix else list(texts)
    order = sorted(range(n), key=lambda i: len(prefixed[i]))
    sorted_texts = [prefixed[i] for i in order]

    chunks: List[torch.Tensor] = []
    for start in range(0, n, batch_size):
        batch_txt = sorted_texts[start : start + batch_size]
        enc = tokenizer(
            batch_txt,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(DEVICE, non_blocking=True)
        attention_mask = enc["attention_mask"].to(DEVICE, non_blocking=True)
        with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=(use_amp and DEVICE.type == "cuda")):
            emb = model(input_ids=input_ids, attention_mask=attention_mask)
        chunks.append(F.normalize(emb.float(), p=2, dim=-1).cpu())

    sorted_embs = torch.cat(chunks, dim=0)
    restored = torch.empty_like(sorted_embs)
    idx_tensor = torch.tensor(order, dtype=torch.long)
    restored[idx_tensor] = sorted_embs
    return restored


@torch.no_grad()
def evaluate_on_benchmarks(
    model: nn.Module,
    tokenizer: Any,
    benchmarks: Sequence[EvalBenchmark],
    *,
    query_prefix: str = "",
    eval_batch_size: int = 512,
    max_query_len: int = 96,
    max_code_len: int = 192,
    use_amp: bool = True,
) -> Dict[str, Dict[str, float]]:
    results: Dict[str, Dict[str, float]] = {}
    for bench in benchmarks:
        t0 = time.time()
        q_embs = encode_texts(
            model,
            tokenizer,
            bench.queries,
            batch_size=eval_batch_size,
            max_length=max_query_len,
            prefix=query_prefix,
            use_amp=use_amp,
        )
        d_embs = encode_texts(
            model,
            tokenizer,
            bench.corpus,
            batch_size=eval_batch_size,
            max_length=max_code_len,
            prefix="",
            use_amp=use_amp,
        )
        # Run retrieval matrix multiply on GPU for instant exact top-k
        q_dev = q_embs.to(DEVICE)
        d_dev = d_embs.to(DEVICE)
        metrics = compute_retrieval_metrics(
            q_dev,
            d_dev,
            bench.qrels,
            ks=(1, 5, 10, 50),
            chunk_size=512,
            num_anisotropy_pairs=2000,
            seed=42,
        )
        metrics["eval_s"] = round(time.time() - t0, 2)
        results[bench.name] = {k: round(float(v), 5) for k, v in metrics.items()}
        print(
            f"    [{bench.display_name}] nDCG@10={metrics['nDCG@10']:.4f} | "
            f"MRR@10={metrics['MRR@10']:.4f} | R@10={metrics['Recall@10']:.4f} | "
            f"R@50={metrics['Recall@50']:.4f} | eRank={metrics['effective_rank']:.1f} | "
            f"aniso={metrics['anisotropy_mean_cos']:.4f} ({metrics['eval_s']}s)"
        )
        del q_dev, d_dev
    return results


# ============================================================================
# 5. Training Engine for Arm 1 (InfoNCE), Arm 2 (Scratch JEPA), Arm 3 (Warm JEPA)
# ============================================================================


def _cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def train_arm(
    *,
    arm_name: str,
    model: RecurrentDepthJEPAEmbedder,
    tokenizer: Any,
    triples: Sequence[TrainTriple],
    use_jepa: bool,
    steps: int,
    batch_size: int,
    lr: float,
    max_query_len: int,
    max_code_len: int,
    max_ast_len: int,
    queue_size: int = 2048,
    sadl_every_k: int = 4,
    sadl_warmup_steps: int = 100,
    sigreg_weight: float = 0.08,
    sadl_weight: float = 0.08,
    jepa_pred_weight: float = 0.08,
    ast_view_weight: float = 0.35,
    num_workers: int = 4,
    seed: int = 42,
    use_amp: bool = True,
) -> Dict[str, Any]:
    """Train one embedder arm (Arm 1 Standard InfoNCE, Arm 2 Scratch JEPA, or Arm 3 Warm JEPA)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = model.to(DEVICE)
    model.train()

    # Learnable log logit-scale initialized to ln(20.0) (tau = 0.05)
    log_logit_scale = nn.Parameter(torch.tensor(math.log(20.0), device=DEVICE, dtype=torch.float32))

    predictor: Optional[PlatonicJEPAPredictor] = None
    reg: Optional[QueueSADLSIGReg] = None
    if use_jepa:
        predictor = PlatonicJEPAPredictor(d_model=model.d_model, d_hidden=model.d_model).to(DEVICE)
        reg = QueueSADLSIGReg(
            d_model=model.d_model,
            d_hidden=2 * model.d_model,
            queue_size=queue_size,
            every_k=sadl_every_k,
        ).to(DEVICE)

    # Separate param groups: give recurrent loop gates & auxiliary heads a faster LR on warm-start
    base_params: List[nn.Parameter] = []
    fast_params: List[nn.Parameter] = [log_logit_scale]
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if model.mode == "warm_bge" and ("loop_gate" in name or "loop_emb" in name):
            fast_params.append(p)
        else:
            base_params.append(p)
    if predictor is not None:
        fast_params.extend(p for p in predictor.parameters() if p.requires_grad)
    if reg is not None:
        fast_params.extend(p for p in reg.parameters() if p.requires_grad)

    fast_lr_mult = 5.0 if model.mode == "warm_bge" else 1.0
    param_groups = [
        {"params": base_params, "lr": lr, "weight_decay": 0.01},
        {"params": fast_params, "lr": lr * fast_lr_mult, "weight_decay": 0.0},
    ]

    use_fused = DEVICE.type == "cuda"
    opt = torch.optim.AdamW(param_groups, fused=use_fused)
    warmup_steps = max(1, int(0.08 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: _cosine_warmup_lr(s, total_steps=steps, warmup_steps=warmup_steps),
    )

    ds = ThreeViewCodeDataset(triples)
    collate_fn = make_collate_fn(
        tokenizer,
        max_query_len=max_query_len,
        max_code_len=max_code_len,
        max_ast_len=max_ast_len,
        use_ast_view=use_jepa,
    )
    eff_workers = num_workers if len(ds) >= 512 else 0
    loader = DataLoader(
        ds,
        batch_size=min(batch_size, len(ds)),
        shuffle=True,
        drop_last=(len(ds) >= batch_size),
        num_workers=eff_workers,
        pin_memory=(DEVICE.type == "cuda"),
        collate_fn=collate_fn,
        persistent_workers=(eff_workers > 0),
    )

    data_iter = iter(loader)
    t0 = time.time()
    log_interval = max(1, steps // 6)
    history: List[Dict[str, float]] = []

    for step in range(1, steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        doc_ids = batch["doc"]["input_ids"].to(DEVICE, non_blocking=True)
        doc_mask = batch["doc"]["attention_mask"].to(DEVICE, non_blocking=True)
        code_ids = batch["code"]["input_ids"].to(DEVICE, non_blocking=True)
        code_mask = batch["code"]["attention_mask"].to(DEVICE, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        logit_scale = log_logit_scale.exp().clamp(1.0, 50.0)
        should_log = step in (1, steps) or (step % log_interval == 0)

        with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=(use_amp and DEVICE.type == "cuda")):
            h_doc, z_doc = model.forward_pre_norm(doc_ids, doc_mask)
            h_code, z_code = model.forward_pre_norm(code_ids, code_mask)

            if not use_jepa:
                loss_nce = symmetric_infonce_loss(z_doc, z_code, logit_scale=logit_scale)
                loss = loss_nce
                loss_ast_val = 0.0
                loss_jepa_val = 0.0
                loss_sigreg_val = 0.0
                loss_sadl_val = 0.0
                sadl_stats: Dict[str, float] = {}
            else:
                ast_ids = batch["ast"]["input_ids"].to(DEVICE, non_blocking=True)
                ast_mask = batch["ast"]["attention_mask"].to(DEVICE, non_blocking=True)
                h_ast, z_ast = model.forward_pre_norm(ast_ids, ast_mask)

                # Primary (docstring <-> code) InfoNCE + Platonic JEPA predictor
                l_qc, l_nce_qc, l_jepa_qc = symmetric_infonce_loss(
                    z_doc,
                    z_code,
                    logit_scale=logit_scale,
                    h_view1=h_doc,
                    h_view2=h_code,
                    jepa_predictor=predictor,
                    jepa_weight=jepa_pred_weight,
                    return_components=True,
                )
                # 3rd Platonic View: (docstring <-> AST signature) & (code <-> AST signature)
                l_da, l_nce_da, l_jepa_da = symmetric_infonce_loss(
                    z_doc,
                    z_ast,
                    logit_scale=logit_scale,
                    h_view1=h_doc,
                    h_view2=h_ast,
                    jepa_predictor=predictor,
                    jepa_weight=jepa_pred_weight,
                    return_components=True,
                )
                l_ca, l_nce_ca, l_jepa_ca = symmetric_infonce_loss(
                    z_code,
                    z_ast,
                    logit_scale=logit_scale,
                    h_view1=h_code,
                    h_view2=h_ast,
                    jepa_predictor=predictor,
                    jepa_weight=jepa_pred_weight,
                    return_components=True,
                )

                loss_mv = l_qc + ast_view_weight * 0.5 * (l_da + l_ca)

                # Queue-SADL + Epps-Pulley SIGReg over all 3 views [3B, D] + FIFO queue (N >= 2048 > D)
                h_reg = torch.cat([h_doc, h_code, h_ast], dim=0)
                pre_eff_n = float(max((reg.filled_size if reg is not None else 0) + h_reg.shape[0], 1))
                loss_sadl, loss_sigreg_raw, sadl_stats = reg(
                    h_reg,
                    step=step - 1,
                    log_stats=should_log,
                )
                # Scale Epps-Pulley SIGReg by 1/N so gradient magnitude is invariant to queue size N
                loss_sigreg = loss_sigreg_raw / pre_eff_n

                # Smooth SADL warmup (SIGReg leads for `sadl_warmup_steps`, then SADL ramps in)
                if step <= sadl_warmup_steps:
                    sadl_ramp = 0.0
                else:
                    sadl_ramp = min(1.0, float(step - sadl_warmup_steps) / float(max(sadl_warmup_steps, 1)))

                loss = loss_mv + sigreg_weight * loss_sigreg + (sadl_weight * sadl_ramp) * loss_sadl
                loss_nce = l_nce_qc
                loss_ast_val = float((0.5 * (l_nce_da + l_nce_ca)).detach().item()) if should_log else 0.0
                loss_jepa_val = float(((l_jepa_qc + 0.5 * (l_jepa_da + l_jepa_ca)) / 1.5).detach().item()) if should_log else 0.0
                loss_sigreg_val = float(loss_sigreg.detach().item()) if should_log else 0.0
                loss_sadl_val = float(loss_sadl.detach().item()) if should_log else 0.0

        loss.backward()
        all_params = base_params + fast_params
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()

        if should_log:
            gate_mag = 0.0
            if getattr(model, "loop_gate", None) is not None:
                gate_mag = float(torch.tanh(model.loop_gate.detach()).abs().mean().item())
            rec = {
                "step": step,
                "elapsed_s": round(time.time() - t0, 1),
                "loss": round(float(loss.detach().item()), 4),
                "nce_qc": round(float(loss_nce.detach().item()), 4),
                "nce_ast": round(loss_ast_val, 4),
                "jepa_pred": round(loss_jepa_val, 4),
                "sigreg_ep": round(loss_sigreg_val, 5),
                "sadl": round(loss_sadl_val, 5),
                "logit_scale": round(float(logit_scale.detach().item()), 2),
                "loop_gate_abs": round(gate_mag, 4),
            }
            if sadl_stats:
                rec["sadl_k_over_q"] = round(float(sadl_stats.get("sadl_k_over_q", 0.0)), 3)
            history.append(rec)
            print(
                f"  [{arm_name}] step={step:4d}/{steps} ({rec['elapsed_s']:5.1f}s) | "
                f"loss={rec['loss']:.4f} | nce_qc={rec['nce_qc']:.4f} | "
                f"ast={rec['nce_ast']:.4f} | jepa={rec['jepa_pred']:.4f} | "
                f"sigreg={rec['sigreg_ep']:.4f} | sadl={rec['sadl']:.4f} | "
                f"scale={rec['logit_scale']:.1f} | gate={rec['loop_gate_abs']:.3f}"
            )

    train_s = round(time.time() - t0, 1)
    loop_gate_final = (
        [round(float(x), 4) for x in torch.tanh(model.loop_gate.detach()).cpu().tolist()]
        if getattr(model, "loop_gate", None) is not None
        else []
    )
    return {
        "train_s": train_s,
        "steps": steps,
        "batch_size": min(batch_size, len(ds)),
        "lr": lr,
        "effective_depth": model.effective_depth,
        "inference_params": model.count_parameters(),
        "aux_train_params": (
            (sum(p.numel() for p in predictor.parameters()) if predictor is not None else 0)
            + (sum(p.numel() for p in reg.parameters()) if reg is not None else 0)
        ),
        "final_logit_scale": round(float(log_logit_scale.detach().exp().clamp(1.0, 50.0).item()), 3),
        "final_loop_gate_tanh": loop_gate_final,
        "history": history,
    }


# ============================================================================
# 6. Publication-Grade 4-Panel Comparison Figure
# ============================================================================


def plot_track2_results(report: Dict[str, Any], fig_path: pathlib.Path) -> None:
    models = report["models"]
    order = [
        ("MiniLM_L6_v2_22M", "MiniLM-L6\n(22.7M)", "#94a3b8"),
        ("BGE_Small_v15_33M", "BGE-Small\n(33.4M)", "#64748b"),
        ("BGE_Large_v15_335M", "BGE-Large\n(335M, 10x)", "#334155"),
        ("Arm1_Standard_33M_InfoNCE", "Arm 1: Std\nInfoNCE (33M)", "#f59e0b"),
        ("Arm2_JEPA_Embed_33M_Scratch", "Arm 2: JEPA\nScratch (31M)", "#3b82f6"),
        ("Arm3_JEPA_Embed_33M_Warm_RecDepth16L", "Arm 3: JEPA-16L\nWarm (33.4M)", "#10b981"),
    ]
    present = [(k, lbl, col) for k, lbl, col in order if k in models]
    labels = [lbl for _, lbl, _ in present]
    colors = [col for _, _, col in present]
    x = np.arange(len(present))

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    def _bar_panel(ax, bench_key: str, title: str) -> None:
        w = 0.25
        ndcg = [models[k]["eval"][bench_key]["nDCG@10"] for k, _, _ in present]
        mrr = [models[k]["eval"][bench_key]["MRR@10"] for k, _, _ in present]
        r10 = [models[k]["eval"][bench_key]["Recall@10"] for k, _, _ in present]

        b1 = ax.bar(x - w, ndcg, width=w, label="nDCG@10", color=colors, edgecolor="#0f172a", linewidth=0.7)
        b2 = ax.bar(x, mrr, width=w, label="MRR@10", color=colors, alpha=0.68, edgecolor="#0f172a", linewidth=0.5, hatch="//")
        b3 = ax.bar(x + w, r10, width=w, label="Recall@10", color=colors, alpha=0.40, edgecolor="#0f172a", linewidth=0.5)

        if "BGE_Large_v15_335M" in models:
            ref = models["BGE_Large_v15_335M"]["eval"][bench_key]["nDCG@10"]
            ax.axhline(ref, color="#334155", linestyle="--", linewidth=1.2, alpha=0.8, label=f"BGE-Large 335M nDCG@10 ({ref:.3f})")

        for rect, val in zip(b1, ndcg):
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                val + 0.012,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#0f172a",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(0.0, min(1.08, max(max(r10), max(ndcg), 0.1) + 0.15))
        ax.set_ylabel("Score", fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

    # Panel A: CoSQA
    _bar_panel(axes[0, 0], "cosqa", "A. Official CoSQA Test (500 Queries x 20,604 Functions)")
    # Panel B: CodeSearchNet Python Test
    _bar_panel(axes[0, 1], "csn_python_test", "B. Official CodeSearchNet-Python Test (1,000q x 14,918 Corpus)")

    # Panel C: Size-Adjusted Efficiency Frontier (Avg nDCG@10 vs Params log-scale)
    ax_c = axes[1, 0]
    for k, lbl, col in present:
        m = models[k]
        params_m = m["inference_params"] / 1e6
        avg_ndcg = 0.5 * (m["eval"]["cosqa"]["nDCG@10"] + m["eval"]["csn_python_test"]["nDCG@10"])
        marker = "*" if "Arm3" in k else ("D" if "Arm" in k else "o")
        size = 280 if "Arm3" in k else 130
        ax_c.scatter(params_m, avg_ndcg, s=size, color=col, marker=marker, edgecolor="#0f172a", linewidth=1.0, zorder=5)
        dx = 1.06 if params_m < 100 else 0.72
        dy = 0.008 if "Arm3" in k else -0.022 if "Arm1" in k else 0.006
        ax_c.annotate(
            lbl.replace("\n", " ") + f"\n({avg_ndcg:.3f})",
            xy=(params_m, avg_ndcg),
            xytext=(params_m * dx, avg_ndcg + dy),
            fontsize=8.2,
            fontweight="bold" if "Arm3" in k else "normal",
            color="#0f172a",
        )
    ax_c.set_xscale("log")
    ax_c.set_xlim(15, 650)
    ax_c.set_xlabel("Inference Parameters (Millions, log scale)", fontsize=10, fontweight="bold")
    ax_c.set_ylabel("Average nDCG@10 (CoSQA + CSN-Py)", fontsize=10, fontweight="bold")
    ax_c.set_title("C. Size-Adjusted Efficiency Frontier (33M vs 335M 10x Baseline)", fontsize=11.5, fontweight="bold", pad=8)
    ax_c.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # Panel D: Isotropic Geometry (Effective Rank vs Anisotropy on CoSQA 20.6k Corpus)
    ax_d = axes[1, 1]
    for k, lbl, col in present:
        ev = models[k]["eval"]["cosqa"]
        er = ev["effective_rank"]
        aniso = ev["anisotropy_mean_cos"]
        marker = "*" if "Arm3" in k else ("D" if "Arm" in k else "o")
        size = 280 if "Arm3" in k else 130
        ax_d.scatter(aniso, er, s=size, color=col, marker=marker, edgecolor="#0f172a", linewidth=1.0, zorder=5)
        ax_d.annotate(
            lbl.replace("\n", " ") + f"\n(eRank={er:.0f}, cos={aniso:.2f})",
            xy=(aniso, er),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold" if "Arm3" in k else "normal",
            color="#0f172a",
        )
    ax_d.set_xlabel("Anisotropy: Mean Pairwise Cosine (Lower = More Isotropic)", fontsize=10, fontweight="bold")
    ax_d.set_ylabel("Shannon Effective Rank (Higher = Richer Manifold)", fontsize=10, fontweight="bold")
    ax_d.set_title("D. Representation Geometry (CoSQA 20.6k Corpus): Breaking Cone Collapse", fontsize=11.5, fontweight="bold", pad=8)
    ax_d.invert_xaxis()  # Right = better (lower anisotropy, higher effective rank!)
    ax_d.grid(True, linestyle=":", alpha=0.5)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    fig.suptitle(
        "Track 2: Official MTEB Code / CoIR Zero-Leakage Showdown — Recurrent-Depth 16L JEPA + Queue-SADL + SIGReg",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)


# ============================================================================
# 7. Main Orchestrator
# ============================================================================


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Track 2: Official MTEB Code / CoIR JEPA Embedder Benchmark")
    ap.add_argument("--train-source", choices=["coir_csn_python", "st_codesearchnet"], default="coir_csn_python")
    ap.add_argument("--max-train-pairs", type=int, default=150_000)
    ap.add_argument("--n-csn-test-queries", type=int, default=1_000)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--eval-batch-size", type=int, default=512)
    ap.add_argument("--max-query-len", type=int, default=96)
    ap.add_argument("--max-code-len", type=int, default=192)
    ap.add_argument("--max-ast-len", type=int, default=96)
    ap.add_argument("--lr-warm", type=float, default=5e-5)
    ap.add_argument("--lr-scratch", type=float, default=6e-4)
    ap.add_argument("--queue-size", type=int, default=2048)
    ap.add_argument("--sadl-every-k", type=int, default=4)
    ap.add_argument("--sadl-warmup-steps", type=int, default=100)
    ap.add_argument("--sigreg-weight", type=float, default=0.08)
    ap.add_argument("--sadl-weight", type=float, default=0.08)
    ap.add_argument("--jepa-pred-weight", type=float, default=0.08)
    ap.add_argument("--ast-view-weight", type=float, default=0.35)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default="artifacts/embed_track2_mteb_code")
    ap.add_argument("--skip-bge-large", action="store_true", help="Skip 335M BGE-Large baseline (for quick dev)")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test (small subset, 10 steps, skips BGE-Large)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t_all = time.time()

    if args.smoke:
        args.max_train_pairs = 512
        args.n_csn_test_queries = 64
        args.steps = 10
        args.batch_size = 32
        args.eval_batch_size = 64
        args.sadl_warmup_steps = 2
        args.sadl_every_k = 2
        args.queue_size = 512
        args.num_workers = 0
        args.skip_bge_large = True

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if DEVICE.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        dev_name = torch.cuda.get_device_name(0)
    else:
        dev_name = "CPU"

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== TRACK 2: Official MTEB Code / CoIR JEPA Embedder Showdown ({dev_name}) ===")
    print(f"    steps={args.steps} | B={args.batch_size} | train_source={args.train_source} | max_train={args.max_train_pairs:,}")

    # 1. Load official eval benchmarks + strictly deduplicated 3-view training set
    cosqa_bench, cosqa_code_hashes, cosqa_query_hashes = load_cosqa_eval()
    train_triples, csn_bench, mteb_bench, data_audit = load_csn_python_eval_and_train(
        train_source=args.train_source,
        max_train_pairs=args.max_train_pairs,
        n_csn_test_queries=args.n_csn_test_queries,
        cosqa_code_hashes=cosqa_code_hashes,
        cosqa_query_hashes=cosqa_query_hashes,
        seed=args.seed,
        include_mteb_csn=(not args.smoke),
    )

    if args.smoke:
        # Shrink eval corpus for instant smoke verification
        cosqa_bench.queries = cosqa_bench.queries[:32]
        cosqa_bench.qrels = cosqa_bench.qrels[:32]
        keep_ids = sorted({d for rm in cosqa_bench.qrels for d in rm} | set(range(min(256, len(cosqa_bench.corpus)))))
        remap = {old: new for new, old in enumerate(keep_ids)}
        cosqa_bench.corpus = [cosqa_bench.corpus[i] for i in keep_ids]
        cosqa_bench.qrels = [{remap[d]: s for d, s in rm.items()} for rm in cosqa_bench.qrels]

        csn_bench.queries = csn_bench.queries[:32]
        csn_bench.qrels = csn_bench.qrels[:32]
        keep_c = sorted({d for rm in csn_bench.qrels for d in rm} | set(range(min(256, len(csn_bench.corpus)))))
        remap_c = {old: new for new, old in enumerate(keep_c)}
        csn_bench.corpus = [csn_bench.corpus[i] for i in keep_c]
        csn_bench.qrels = [{remap_c[d]: s for d, s in rm.items()} for rm in csn_bench.qrels]

    eval_benchmarks: List[EvalBenchmark] = [cosqa_bench, csn_bench]
    if mteb_bench is not None:
        eval_benchmarks.append(mteb_bench)

    from transformers import AutoTokenizer

    bge_tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
    model_results: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Baseline 0a: Off-the-shelf all-MiniLM-L6-v2 (22.7M)
    # ------------------------------------------------------------------
    print("\n[Baseline 0a] Evaluating off-the-shelf sentence-transformers/all-MiniLM-L6-v2 (22.7M)...")
    minilm_tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    minilm = OffTheShelfHFEncoder("sentence-transformers/all-MiniLM-L6-v2", pooling="mean").to(DEVICE)
    ev_0a = evaluate_on_benchmarks(
        minilm,
        minilm_tok,
        eval_benchmarks,
        query_prefix="",
        eval_batch_size=args.eval_batch_size,
        max_query_len=args.max_query_len,
        max_code_len=args.max_code_len,
    )
    model_results["MiniLM_L6_v2_22M"] = {
        "kind": "baseline_off_the_shelf",
        "hf_model": "sentence-transformers/all-MiniLM-L6-v2",
        "inference_params": minilm.count_parameters(),
        "effective_depth": 6,
        "query_prefix": "",
        "eval": ev_0a,
    }
    del minilm
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Baseline 0b: Off-the-shelf BAAI/bge-small-en-v1.5 (33.4M)
    # ------------------------------------------------------------------
    print("\n[Baseline 0b] Evaluating off-the-shelf BAAI/bge-small-en-v1.5 (33.4M, official query prompt)...")
    bge_small = OffTheShelfHFEncoder("BAAI/bge-small-en-v1.5", pooling="cls").to(DEVICE)
    ev_0b = evaluate_on_benchmarks(
        bge_small,
        bge_tok,
        eval_benchmarks,
        query_prefix=BGE_QUERY_PREFIX,
        eval_batch_size=args.eval_batch_size,
        max_query_len=args.max_query_len,
        max_code_len=args.max_code_len,
    )
    model_results["BGE_Small_v15_33M"] = {
        "kind": "baseline_off_the_shelf",
        "hf_model": "BAAI/bge-small-en-v1.5",
        "inference_params": bge_small.count_parameters(),
        "effective_depth": 12,
        "query_prefix": BGE_QUERY_PREFIX,
        "eval": ev_0b,
    }
    del bge_small
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Baseline 0c: Off-the-shelf BAAI/bge-large-en-v1.5 (335.1M, 10x!)
    # ------------------------------------------------------------------
    if not args.skip_bge_large:
        print("\n[Baseline 0c] Evaluating off-the-shelf BAAI/bge-large-en-v1.5 (335.1M, 10x larger)...")
        bge_large_tok = AutoTokenizer.from_pretrained("BAAI/bge-large-en-v1.5")
        bge_large = OffTheShelfHFEncoder("BAAI/bge-large-en-v1.5", pooling="cls").to(DEVICE)
        ev_0c = evaluate_on_benchmarks(
            bge_large,
            bge_large_tok,
            eval_benchmarks,
            query_prefix=BGE_QUERY_PREFIX,
            eval_batch_size=max(64, args.eval_batch_size // 2),
            max_query_len=args.max_query_len,
            max_code_len=args.max_code_len,
        )
        model_results["BGE_Large_v15_335M"] = {
            "kind": "baseline_off_the_shelf",
            "hf_model": "BAAI/bge-large-en-v1.5",
            "inference_params": bge_large.count_parameters(),
            "effective_depth": 24,
            "query_prefix": BGE_QUERY_PREFIX,
            "eval": ev_0c,
        }
        del bge_large
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Arm 1: Standard-33M (bge-small warm-start, 12L, InfoNCE only)
    # ------------------------------------------------------------------
    print(f"\n[Arm 1] Training Standard-33M (bge-small warm-start, 12L, InfoNCE only, {args.steps} steps, B={args.batch_size})...")
    arm1 = RecurrentDepthJEPAEmbedder(
        mode="warm_bge",
        model_name="BAAI/bge-small-en-v1.5",
        use_recurrent_depth=False,
        n_loops=1,
    )
    arm1_train = train_arm(
        arm_name="Arm1-Std-33M",
        model=arm1,
        tokenizer=bge_tok,
        triples=train_triples,
        use_jepa=False,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr_warm,
        max_query_len=args.max_query_len,
        max_code_len=args.max_code_len,
        max_ast_len=args.max_ast_len,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    print("  Evaluating Arm 1 (Standard-33M InfoNCE)...")
    ev_1 = evaluate_on_benchmarks(
        arm1,
        bge_tok,
        eval_benchmarks,
        query_prefix="",
        eval_batch_size=args.eval_batch_size,
        max_query_len=args.max_query_len,
        max_code_len=args.max_code_len,
    )
    model_results["Arm1_Standard_33M_InfoNCE"] = {
        "kind": "trained_arm",
        "architecture": "bge-small-en-v1.5 (12L, standard InfoNCE)",
        "inference_params": arm1_train["inference_params"],
        "effective_depth": arm1_train["effective_depth"],
        "train": arm1_train,
        "eval": ev_1,
    }
    del arm1
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Arm 2: JEPA-Embed-33M (Scratch, RecDepth-16L + Queue-SADL + SIGReg + 3-View Platonic JEPA)
    # ------------------------------------------------------------------
    print(
        f"\n[Arm 2] Training JEPA-Embed-33M (Scratch, RecDepth-16L [2+4x3+2] + Queue-SADL + SIGReg + 3-View JEPA, "
        f"{args.steps} steps, B={args.batch_size})..."
    )
    arm2 = RecurrentDepthJEPAEmbedder(
        mode="scratch",
        vocab_size=bge_tok.vocab_size,
        d_model=384,
        n_head=6,
        d_ff=1536,
        max_len=512,
        n_prelude=2,
        n_core=4,
        n_coda=2,
        n_loops=3,
        dropout=0.05,
    )
    arm2_train = train_arm(
        arm_name="Arm2-JEPA-Scratch",
        model=arm2,
        tokenizer=bge_tok,
        triples=train_triples,
        use_jepa=True,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr_scratch,
        max_query_len=args.max_query_len,
        max_code_len=args.max_code_len,
        max_ast_len=args.max_ast_len,
        queue_size=args.queue_size,
        sadl_every_k=args.sadl_every_k,
        sadl_warmup_steps=args.sadl_warmup_steps,
        sigreg_weight=args.sigreg_weight,
        sadl_weight=args.sadl_weight,
        jepa_pred_weight=args.jepa_pred_weight,
        ast_view_weight=args.ast_view_weight,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    print("  Evaluating Arm 2 (JEPA-Embed-33M Scratch)...")
    ev_2 = evaluate_on_benchmarks(
        arm2,
        bge_tok,
        eval_benchmarks,
        query_prefix="",
        eval_batch_size=args.eval_batch_size,
        max_query_len=args.max_query_len,
        max_code_len=args.max_code_len,
    )
    model_results["Arm2_JEPA_Embed_33M_Scratch"] = {
        "kind": "trained_arm",
        "architecture": "Recurrent-Depth 16L [2+4x3+2] Scratch + Queue-SADL + SIGReg + 3-View Platonic JEPA",
        "inference_params": arm2_train["inference_params"],
        "effective_depth": arm2_train["effective_depth"],
        "train": arm2_train,
        "eval": ev_2,
    }
    del arm2
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Arm 3: JEPA-Embed-33M (Warm + RecDepth-16L + Queue-SADL + SIGReg + 3-View Platonic JEPA)
    # ------------------------------------------------------------------
    print(
        f"\n[Arm 3] Training JEPA-Embed-33M (Warm bge-small + RecDepth-16L [4+4x2+4] + Queue-SADL + SIGReg + 3-View JEPA, "
        f"{args.steps} steps, B={args.batch_size})..."
    )
    arm3 = RecurrentDepthJEPAEmbedder(
        mode="warm_bge",
        model_name="BAAI/bge-small-en-v1.5",
        use_recurrent_depth=True,
        n_loops=2,  # 4 prelude + 4x2 recurrent core + 4 coda = 16 effective layers, exact 33.4M params!
    )
    arm3_train = train_arm(
        arm_name="Arm3-JEPA-Warm-16L",
        model=arm3,
        tokenizer=bge_tok,
        triples=train_triples,
        use_jepa=True,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr_warm,
        max_query_len=args.max_query_len,
        max_code_len=args.max_code_len,
        max_ast_len=args.max_ast_len,
        queue_size=args.queue_size,
        sadl_every_k=args.sadl_every_k,
        sadl_warmup_steps=args.sadl_warmup_steps,
        sigreg_weight=args.sigreg_weight,
        sadl_weight=args.sadl_weight,
        jepa_pred_weight=args.jepa_pred_weight,
        ast_view_weight=args.ast_view_weight,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    print("  Evaluating Arm 3 (JEPA-Embed-33M Warm + RecDepth-16L)...")
    ev_3 = evaluate_on_benchmarks(
        arm3,
        bge_tok,
        eval_benchmarks,
        query_prefix="",
        eval_batch_size=args.eval_batch_size,
        max_query_len=args.max_query_len,
        max_code_len=args.max_code_len,
    )
    model_results["Arm3_JEPA_Embed_33M_Warm_RecDepth16L"] = {
        "kind": "trained_arm",
        "architecture": "bge-small Warm + Recurrent-Depth 16L [4+4x2+4] + Queue-SADL + SIGReg + 3-View Platonic JEPA",
        "inference_params": arm3_train["inference_params"],
        "effective_depth": arm3_train["effective_depth"],
        "train": arm3_train,
        "eval": ev_3,
    }

    # Save Arm 3 checkpoint
    ckpt_path = out_dir / "arm3_jepa_embed_33m_best.pt"
    torch.save(
        {
            "state_dict": arm3.state_dict(),
            "mode": arm3.mode,
            "base_model": "BAAI/bge-small-en-v1.5",
            "use_recurrent_depth": True,
            "n_loops": 2,
            "effective_depth": arm3.effective_depth,
            "inference_params": arm3.count_parameters(),
            "tokenizer": "BAAI/bge-small-en-v1.5",
            "eval": ev_3,
            "args": vars(args),
        },
        ckpt_path,
    )
    print(f"\n[Checkpoint] Saved Arm 3 checkpoint: {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)")

    # Assemble & save JSON report + 4-panel figure
    summary_table: Dict[str, Dict[str, float]] = {}
    for k, v in model_results.items():
        c_ev = v["eval"]["cosqa"]
        s_ev = v["eval"]["csn_python_test"]
        summary_table[k] = {
            "params_m": round(v["inference_params"] / 1e6, 2),
            "cosqa_ndcg10": c_ev["nDCG@10"],
            "cosqa_mrr10": c_ev["MRR@10"],
            "cosqa_r10": c_ev["Recall@10"],
            "cosqa_r50": c_ev["Recall@50"],
            "cosqa_erank": c_ev["effective_rank"],
            "cosqa_aniso": c_ev["anisotropy_mean_cos"],
            "csn_ndcg10": s_ev["nDCG@10"],
            "csn_mrr10": s_ev["MRR@10"],
            "csn_r10": s_ev["Recall@10"],
            "csn_r50": s_ev["Recall@50"],
            "csn_erank": s_ev["effective_rank"],
            "csn_aniso": s_ev["anisotropy_mean_cos"],
            "avg_ndcg10": round(0.5 * (c_ev["nDCG@10"] + s_ev["nDCG@10"]), 5),
        }

    report = {
        "track": "Track 2: Official MTEB Code / CoIR Zero-Leakage Size-Adjusted SOTA Benchmark",
        "device": dev_name,
        "elapsed_s": round(time.time() - t_all, 1),
        "config": vars(args),
        "data_audit": data_audit,
        "benchmarks": {b.name: b.meta for b in eval_benchmarks},
        "summary_table": summary_table,
        "models": model_results,
        "arm3_checkpoint": str(ckpt_path),
    }

    report_path = out_dir / "track2_mteb_code_report.json"
    fig_path = out_dir / "fig_track2_mteb_code_jepa.png"
    report_path.write_text(json.dumps(report, indent=2))
    plot_track2_results(report, fig_path)

    print(f"\n=== TRACK 2 COMPLETE in {report['elapsed_s'] / 60:.2f} min ===")
    print(f"Report: {report_path}")
    print(f"Figure: {fig_path}")
    print("\nSummary Leaderboard:")
    print(
        f"{'Model':38s} | {'Params':>7s} | {'CoSQA nDCG':>10s} | {'CSN nDCG':>8s} | "
        f"{'Avg nDCG':>8s} | {'eRank':>6s} | {'Aniso':>6s}"
    )
    print("-" * 102)
    for k, row in summary_table.items():
        print(
            f"{k:38s} | {row['params_m']:6.1f}M | {row['cosqa_ndcg10']:10.4f} | "
            f"{row['csn_ndcg10']:8.4f} | {row['avg_ndcg10']:8.4f} | "
            f"{row['cosqa_erank']:6.1f} | {row['cosqa_aniso']:6.4f}"
        )


if __name__ == "__main__":
    main()

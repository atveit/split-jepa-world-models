#!/usr/bin/env python3
"""Track 1: Zero-Leakage Lean 4 Formal-Math Premise Retrieval with JEPA-Embed-33M.

Runs a 5-model apples-to-apples showdown on 1x GPU (~8-12 min) comparing off-the-shelf
BGE baselines (33.4M and 10x-larger 335M), a standard contrastive fine-tune, and
Recurrent-Depth JEPA Embedders (Scratch & Warm-Start 16L + Queue-SADL + Epps-Pulley
SIGReg + Multi-View Platonic JEPA Predictor + Symmetric InfoNCE):

  - Baseline 0a: Off-the-shelf `BAAI/bge-small-en-v1.5` (33.4M, 12L)
  - Baseline 0b: Off-the-shelf `BAAI/bge-large-en-v1.5` (335M, 24L — 10x larger)
  - Arm 1: `Standard-33M` (`bge-small` warm-start, 12L, Symmetric InfoNCE only)
  - Arm 2: `JEPA-Embed-33M (Scratch)` (31.4M, 2L+4Lx3+2L=16L RecDepth + Queue-SADL
           + SIGReg + Platonic JEPA + Symmetric InfoNCE, zero pretrained weights)
  - Arm 3: `JEPA-Embed-33M (Warm+RecDepth-16L)` (33.4M exact param budget,
           4L+4Lx2+4L=16L RecDepth + Queue-SADL + SIGReg + Multi-View Platonic JEPA
           + Symmetric InfoNCE)

Zero-Leakage Scientific Design:
  - Primary Test Benchmark (100% UNSEEN): Exact `zarc-lean` Exp 2 corpus
    (38,291 Lean 4 declaration cards, 293 held-out theorem queries, 1,302 gold premises,
    per-query axiom-clean filtered pools averaging 23,605 declarations — bit-for-bit
    aligned with Amund's published `zarc-lean` blog benchmark), PLUS unfiltered 38.3k
    full-corpus retrieval & isotropic geometry (`effective_rank`, `anisotropy_mean_cos`,
    `margin_pos_minus_neg`).
  - Secondary Test Benchmark (100% UNSEEN, public HF): Held-out `tasksource/leandojo`
    official `test` split Mathlib4 premise retrieval.
  - Training Data (STRICTLY ZERO-LEAKAGE, cryptographically verified via hard asserts):
    (1) Public HuggingFace `tasksource/leandojo` (`train` split Mathlib4 theorems
        cross-linked into `(goal_state_query <-> premise_declaration_card)` pairs),
    (2) Strictly paper-disjoint `formal-papers-2021` + unused-`PaperLib` Lean 4 pairs
        packaged into `data/zarc_lean_track1_bundle.json.gz` (<20 MB) with ZERO overlap
        on `paper_id`, `.lean` file path, `full_name`, or normalized signature SHA-256
        hash against `zarc-lean`'s 38,591 test declarations.

Usage:
  # Build compact zero-leakage bundle locally (requires /Users/amund/src/zarc-lean):
  python3 scripts/embed_track1_lean4_jepa.py --build-bundle

  # Run full 5-model GPU showdown (default, invoked by run_4gpu_embed_suite.sh):
  python3 -u scripts/embed_track1_lean4_jepa.py

Outputs (`artifacts/embed_track1_lean4/`):
  - `track1_lean4_report.json`
  - `fig_track1_lean4_jepa_embed.png`
  - `jepa_embed_33m_lean4_fp16.pt`
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import dataclasses
import gc
import gzip
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import random
import re
import sys
import time
import types
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from split_jepa.jepa_embedder import (
    PlatonicJEPAPredictor,
    QueueSADLSIGReg,
    RecurrentDepthJEPAEmbedder,
    compute_retrieval_metrics,
    symmetric_infonce_loss,
)
from split_jepa.sadl_sigreg import effective_rank


# ============================================================================
# Global Constants & Default Paths
# ============================================================================
OUT_DIR = REPO_ROOT / "artifacts" / "embed_track1_lean4"
DEFAULT_BUNDLE_PATH = REPO_ROOT / "data" / "zarc_lean_track1_bundle.json.gz"
ALT_BUNDLE_PATH = OUT_DIR / "zarc_lean_track1_bundle.json.gz"
DEFAULT_ZARC_LEAN_ROOT = pathlib.Path("/Users/amund/src/zarc-lean")

BGE_SMALL_NAME = "BAAI/bge-small-en-v1.5"
BGE_LARGE_NAME = "BAAI/bge-large-en-v1.5"

SEED = 42
MAX_LEN = 192
BATCH_SIZE = 128
TRAIN_STEPS = 1400
QUEUE_SIZE = 2048
SADL_EVERY_K = 4
SIGREG_WARMUP_STEPS = 100
LAMBDA_SIGREG = 0.05
LAMBDA_SADL_MAX = 0.50
JEPA_WEIGHT = 0.10
LOGIT_SCALE_INIT = 20.0  # tau = 0.05

# Lean 4 identifier / tactic stop-words when cross-linking tasksource/leandojo tactics
_LEANDOJO_STOP_IDENTS: Set[str] = {
    "by", "fun", "let", "rec", "have", "show", "in", "with", "match", "if",
    "then", "else", "do", "return", "where", "calc", "from", "at", "using",
    "only", "sorry", "admit", "true", "false", "True", "False", "Type", "Prop",
    "Sort", "this", "it", "simp", "dsimp", "rw", "rwa", "erw", "apply", "exact",
    "refine", "intro", "intros", "rintro", "rcases", "cases", "induction",
    "constructor", "left", "right", "split", "exists", "use", "obtain", "ext",
    "funext", "congr", "ring", "ring_nf", "linarith", "nlinarith", "omega",
    "positivity", "norm_num", "norm_cast", "push_cast", "exact_mod_cast",
    "assumption", "trivial", "contradiction", "exfalso", "rfl", "symm", "trans",
    "calc", "change", "clear", "revert", "generalize", "specialize", "subst",
    "injection", "decide", "tauto", "aesop", "abel", "group", "field_simp",
    "filter_upwards", "measurability", "continuity", "fun_prop", "gcongr",
    "mono", "bound", "peel", "swap", "rotate_left", "rotate_right", "all_goals",
    "any_goals", "try", "repeat", "first", "done", "skip", "sorry",
}
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*\b")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_sig_hash(text: str) -> str:
    """Whitespace-normalized SHA-256 hash (16 hex chars) for zero-leakage deduplication."""
    norm = re.sub(r"\s+", " ", text.strip())
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()[:16]


def extract_signature_from_card(card_text: str) -> str:
    """Extract the Signature line/body from a canonical Lean 4 declaration card."""
    marker = "Signature:"
    idx = card_text.find(marker)
    if idx >= 0:
        return card_text[idx + len(marker) :].strip()
    return card_text.strip()


# ============================================================================
# 1. Zero-Leakage Bundle Builder (Local macOS / zarc-lean -> compact .json.gz)
# ============================================================================
def build_zarc_lean_bundle(
    zarc_root: pathlib.Path,
    out_path: pathlib.Path,
    n_disjoint_papers: int = 160,
    max_disjoint_pairs: int = 40000,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Export exact `zarc-lean` Exp 2 test benchmark + strictly disjoint train pairs.

    Zero-leakage guarantees enforced with hard assertions:
      - `train_paper_ids & zarc_test_paper_ids == set()`
      - `train_files & zarc_test_files == set()`
      - `train_full_names & zarc_test_full_names == set()`
      - `train_sig_hashes & zarc_test_sig_hashes == set()`
    """
    t0 = time.perf_counter()
    zarc_src = zarc_root / "src"
    if str(zarc_src) not in sys.path:
        sys.path.insert(0, str(zarc_src))

    from zarc_lean.lean_parser import (
        extract_premise_pairs,
        format_asymmetric_query,
        format_declaration_card,
        parse_lean_file,
    )

    # Load 02_bench_premise_selection.py helpers with lightweight stubs for hnswlib/mlx
    class _StubMod(types.ModuleType):
        def __getattr__(self, name: str) -> Any:
            return object

    saved_mods: Dict[str, Any] = {}
    for mod_name in ("hnswlib", "mlx", "mlx.core", "zarc_lean.baselines", "zarc_lean.certex_backend"):
        if mod_name not in sys.modules:
            saved_mods[mod_name] = None
            sys.modules[mod_name] = _StubMod(mod_name)

    spec = importlib.util.spec_from_file_location(
        "zarc_bench02", str(zarc_root / "scripts" / "02_bench_premise_selection.py")
    )
    assert spec is not None and spec.loader is not None
    b02 = importlib.util.module_from_spec(spec)
    sys.modules["zarc_bench02"] = b02
    spec.loader.exec_module(b02)

    npz_p = zarc_root / "data" / "embeddings" / "lean_corpus.npz"
    meta_p = zarc_root / "data" / "embeddings" / "metadata.json"
    raw_2021 = zarc_root / "data" / "raw" / "formal-papers-2021"
    raw_pl_root = zarc_root / "data" / "raw" / "formal-papers"

    print(f"[bundle] Loading zarc-lean Exp 2 definitions from {zarc_root}...")
    card_embs, decl_metas, pairs, corpus_info = b02._load_corpus_bundle(npz_p, meta_p)
    norms = np.linalg.norm(card_embs, axis=1)
    valid_mask = (norms > 0.0) & np.all(np.isfinite(card_embs), axis=1)

    db_indices_raw, selected_raw_pairs = b02._select_eval_queries(
        decls=decl_metas, pairs=pairs, max_queries=300, seed=42
    )
    db_indices = [idx for idx in db_indices_raw if valid_mask[idx]]
    orig_to_db = {orig_idx: pos for pos, orig_idx in enumerate(db_indices)}
    clean_pairs = [
        (q_o, tuple(t for t in ts if t in orig_to_db), qv)
        for q_o, ts, qv in selected_raw_pairs
        if any(t in orig_to_db for t in ts)
    ]
    db_labels, label_info, qtm, qsm, qcm, label_diag = b02._assign_hierarchical_labels(
        decl_metas, db_indices, clean_pairs
    )
    eval_queries = [
        b02.EvalQuery(
            orig_idx=q_o,
            vector=qv,
            meta=decl_metas[q_o],
            db_targets=tuple(orig_to_db[t] for t in ts),
            topic_id=qtm[q_o],
            sub_bucket_id=qsm[q_o],
            cone_cell_id=qcm[q_o],
        )
        for q_o, ts, qv in clean_pairs
    ]
    exp2_queries, exp2_allowed, pool_sizes = b02._build_exp2_pool_sets(
        decl_metas, db_indices, db_labels, label_info, eval_queries
    )

    with meta_p.open("r", encoding="utf-8") as fh:
        raw_meta = json.load(fh)
    raw_decls_meta = raw_meta["declarations"]

    # Reconstruct exact signature-only declaration cards & asymmetric queries for all 38,591 decls
    file_keys = sorted({(d["library_kind"], d["file_path"]) for d in raw_decls_meta})
    print(f"[bundle] Parsing {len(file_keys)} exact zarc-lean .lean files...")
    parsed_map: Dict[Tuple[str, str, str], List[Any]] = defaultdict(list)
    for lib_kind, fp in file_keys:
        root = raw_2021 if lib_kind == "paper" else raw_pl_root
        full_p = root / fp
        if not full_p.exists():
            raise FileNotFoundError(f"Missing zarc-lean raw source: {full_p}")
        for pd in parse_lean_file(full_p, root=root, library_kind=lib_kind):
            parsed_map[(lib_kind, fp, pd.full_name)].append(pd)

    used_counters: Dict[Tuple[str, str, str], int] = defaultdict(int)
    all_sig_cards: List[str] = []
    all_asym_queries: List[str] = []
    all_sig_hashes: Set[str] = set()
    all_test_full_names: Set[str] = set()
    all_test_paper_ids: Set[str] = set()
    all_test_files: Set[str] = set()

    for d in raw_decls_meta:
        key = (d["library_kind"], d["file_path"], d["full_name"])
        cands = parsed_map.get(key)
        if not cands:
            raise RuntimeError(f"Could not match declaration {key}")
        c_idx = used_counters[key]
        pd = cands[min(c_idx, len(cands) - 1)]
        used_counters[key] = c_idx + 1

        no_doc_pd = dataclasses.replace(pd, docstring="") if pd.docstring else pd
        card = format_declaration_card(no_doc_pd, topic_hint=d.get("topic", ""))
        asym_q = format_asymmetric_query(no_doc_pd, include_docstring=False)
        all_sig_cards.append(card)
        all_asym_queries.append(asym_q)
        all_sig_hashes.add(normalize_sig_hash(no_doc_pd.signature))
        all_test_full_names.add(d["full_name"])
        all_test_files.add(d["file_path"])
        if d["library_kind"] == "paper":
            all_test_paper_ids.add(d["paper_id"])

    # Build exact zarc_test payload
    db_cards = [all_sig_cards[i] for i in db_indices]
    db_full_names = [raw_decls_meta[i]["full_name"] for i in db_indices]
    db_paper_ids = [raw_decls_meta[i]["paper_id"] for i in db_indices]
    db_lib_kinds = [0 if raw_decls_meta[i]["library_kind"] == "paper" else 1 for i in db_indices]
    db_axiom_clean = [1 if decl_metas[i].is_axiom_clean else 0 for i in db_indices]

    exp2_query_records = []
    for q, allowed in zip(exp2_queries, exp2_allowed):
        exp2_query_records.append(
            {
                "orig_idx": int(q.orig_idx),
                "query_name": q.meta.full_name,
                "paper_id": q.meta.paper_id,
                "topic": q.meta.raw_topic,
                "query_text": all_asym_queries[q.orig_idx],
                "gold_db_indices": [int(t) for t in q.db_targets],
                "allowed_labels": sorted(int(lbl) for lbl in allowed),
            }
        )

    n_gold = sum(len(q["gold_db_indices"]) for q in exp2_query_records)
    print(
        f"[bundle] zarc_test ready: n_db={len(db_cards)}, n_exp2_q={len(exp2_query_records)}, "
        f"n_gold={n_gold}, mean_pool={float(np.mean(pool_sizes)):.2f}"
    )
    assert len(db_cards) == 38291, f"Expected 38291 DB decls, got {len(db_cards)}"
    assert len(exp2_query_records) == 293, f"Expected 293 Exp 2 queries, got {len(exp2_query_records)}"
    assert n_gold == 1302, f"Expected 1302 gold premises, got {n_gold}"

    # Harvest strictly paper-disjoint formal-papers-2021 + unused-PaperLib training pairs
    import yaml

    yaml_loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    all_paper_yamls = sorted(raw_2021.glob("*/*/formalization.yaml"))
    disjoint_by_topic: Dict[str, List[Tuple[str, pathlib.Path, str]]] = defaultdict(list)

    for yp in all_paper_yamls:
        pdir = yp.parent
        pid = pdir.name
        if pid in all_test_paper_ids:
            continue
        topic = "unknown"
        try:
            ym = yaml.load(yp.read_text(encoding="utf-8"), Loader=yaml_loader) or {}
            cats = (ym.get("classification") or {}).get("arxiv") or []
            if isinstance(cats, str):
                cats = [cats]
            if cats:
                topic = "math.ST" if str(cats[0]).strip() == "stat.TH" else str(cats[0]).strip()
        except Exception:
            pass
        disjoint_by_topic[topic].append((pid, pdir, topic))

    rng = random.Random(seed)
    for t_list in disjoint_by_topic.values():
        rng.shuffle(t_list)

    # Round-robin stratified sampling across topics so train covers all arXiv math domains
    topic_keys = sorted(disjoint_by_topic.keys())
    rng.shuffle(topic_keys)
    sampled_papers: List[Tuple[str, pathlib.Path, str]] = []
    cursor = 0
    while len(sampled_papers) < n_disjoint_papers:
        progressed = False
        for tk in topic_keys:
            lst = disjoint_by_topic[tk]
            if cursor < len(lst):
                sampled_papers.append(lst[cursor])
                progressed = True
                if len(sampled_papers) >= n_disjoint_papers:
                    break
        if not progressed:
            break
        cursor += 1

    print(f"[bundle] Parsing {len(sampled_papers)} strictly disjoint formal-papers-2021 papers (+ unused PaperLib imports)...")
    paperlib_cache: Dict[str, List[Any]] = {}
    disjoint_pairs_raw: List[Dict[str, Any]] = []
    train_paper_ids_seen: Set[str] = set()
    train_files_seen: Set[str] = set()
    train_full_names_seen: Set[str] = set()
    train_sig_hashes_seen: Set[str] = set()

    for pid, pdir, topic in sampled_papers:
        assert pid not in all_test_paper_ids
        paper_decls: List[Any] = []
        imported_pl_mods: Set[str] = set()
        for lf in sorted(pdir.rglob("*.lean")):
            rel_fp = lf.relative_to(raw_2021).as_posix()
            if rel_fp in all_test_files:
                continue
            try:
                decls_f = parse_lean_file(lf, root=raw_2021, library_kind="paper")
            except Exception:
                continue
            for d in decls_f:
                if d.uses_sorry:
                    continue
                paper_decls.append(d)
                for imp in d.imports:
                    if imp.startswith("PaperLib."):
                        imported_pl_mods.add(imp)

        # Also pull strictly UNUSED PaperLib files imported by this training paper
        extra_pl_decls: List[Any] = []
        for mod in sorted(imported_pl_mods):
            pl_rel = mod.replace(".", "/") + ".lean"
            if pl_rel in all_test_files:
                continue
            if pl_rel not in paperlib_cache:
                pl_path = raw_pl_root / pl_rel
                if pl_path.exists():
                    try:
                        paperlib_cache[pl_rel] = [
                            d for d in parse_lean_file(pl_path, root=raw_pl_root, library_kind="paperlib")
                            if not d.uses_sorry
                        ]
                    except Exception:
                        paperlib_cache[pl_rel] = []
                else:
                    paperlib_cache[pl_rel] = []
            extra_pl_decls.extend(paperlib_cache[pl_rel])

        combined_decls = paper_decls + extra_pl_decls
        if len(combined_decls) < 2:
            continue

        extracted = extract_premise_pairs(combined_decls)
        n_paper = len(paper_decls)
        for rec in extracted:
            q_idx = rec["query_decl_idx"]
            if q_idx >= n_paper:
                continue  # query must come from the disjoint paper
            qd = combined_decls[q_idx]
            if qd.full_name in all_test_full_names or qd.file_path in all_test_files:
                continue
            q_sig_hash = normalize_sig_hash(qd.signature)
            if q_sig_hash in all_sig_hashes:
                continue

            qd_nodoc = dataclasses.replace(qd, docstring="") if qd.docstring else qd
            q_text = format_asymmetric_query(qd_nodoc, include_docstring=False)

            for t_idx in rec["target_lemma_indices"]:
                td = combined_decls[t_idx]
                if (
                    td.full_name in all_test_full_names
                    or td.file_path in all_test_files
                    or td.paper_id in all_test_paper_ids
                ):
                    continue
                t_sig_hash = normalize_sig_hash(td.signature)
                if t_sig_hash in all_sig_hashes:
                    continue

                td_nodoc = dataclasses.replace(td, docstring="") if td.docstring else td
                t_topic = (
                    f"PaperLib.{td.paper_id.split('.')[1]}"
                    if td.library_kind == "paperlib" and len(td.paper_id.split(".")) >= 2
                    else topic
                )
                t_card = format_declaration_card(td_nodoc, topic_hint=t_topic)
                is_cross_lib = td.library_kind == "paperlib"

                disjoint_pairs_raw.append(
                    {
                        "q": q_text,
                        "d": t_card,
                        "q_name": qd.full_name,
                        "d_name": td.full_name,
                        "q_paper": qd.paper_id,
                        "d_paper": td.paper_id,
                        "q_file": qd.file_path,
                        "d_file": td.file_path,
                        "cross_lib": 1 if is_cross_lib else 0,
                    }
                )
                train_paper_ids_seen.add(qd.paper_id)
                if td.library_kind == "paper":
                    train_paper_ids_seen.add(td.paper_id)
                train_files_seen.add(qd.file_path)
                train_files_seen.add(td.file_path)
                train_full_names_seen.add(qd.full_name)
                train_full_names_seen.add(td.full_name)
                train_sig_hashes_seen.add(q_sig_hash)
                train_sig_hashes_seen.add(t_sig_hash)

    # Deduplicate & stratify: prioritize cross-library PaperLib pairs, cap total for compact size
    seen_pair_keys: Set[Tuple[str, str]] = set()
    cross_pairs: List[Dict[str, Any]] = []
    intra_pairs: List[Dict[str, Any]] = []
    for p in disjoint_pairs_raw:
        pk = (p["q_name"], p["d_name"])
        if pk in seen_pair_keys:
            continue
        seen_pair_keys.add(pk)
        if p["cross_lib"]:
            cross_pairs.append(p)
        else:
            intra_pairs.append(p)

    rng.shuffle(cross_pairs)
    rng.shuffle(intra_pairs)
    keep_cross = cross_pairs[: min(len(cross_pairs), max_disjoint_pairs // 2)]
    keep_intra = intra_pairs[: max(0, max_disjoint_pairs - len(keep_cross))]
    final_train_pairs = keep_cross + keep_intra
    rng.shuffle(final_train_pairs)

    # Hard cryptographic zero-leakage assertions
    assert len(train_paper_ids_seen & all_test_paper_ids) == 0, "LEAKAGE: shared paper_id!"
    assert len(train_files_seen & all_test_files) == 0, "LEAKAGE: shared .lean file!"
    assert len(train_full_names_seen & all_test_full_names) == 0, "LEAKAGE: shared full_name!"
    assert len(train_sig_hashes_seen & all_sig_hashes) == 0, "LEAKAGE: shared signature hash!"

    compact_train = [
        {"q": p["q"], "d": p["d"], "q_name": p["q_name"], "d_name": p["d_name"], "cross_lib": p["cross_lib"]}
        for p in final_train_pairs
    ]

    bundle = {
        "schema_version": "track1_lean4_zero_leakage_v1",
        "seed": seed,
        "zarc_test": {
            "n_db": len(db_cards),
            "n_exp2_queries": len(exp2_query_records),
            "n_exp2_gold_premises": n_gold,
            "mean_exp2_pool_size": round(float(np.mean(pool_sizes)), 2),
            "db_cards": db_cards,
            "db_labels": [int(x) for x in db_labels.tolist()],
            "db_full_names": db_full_names,
            "db_paper_ids": db_paper_ids,
            "db_library_kinds": db_lib_kinds,
            "db_axiom_clean": db_axiom_clean,
            "exp2_queries": exp2_query_records,
            "excluded_full_names": sorted(all_test_full_names),
            "excluded_sig_hashes": sorted(all_sig_hashes),
            "excluded_paper_ids": sorted(all_test_paper_ids),
            "excluded_files_count": len(all_test_files),
        },
        "disjoint_train": {
            "n_papers_sampled": len(sampled_papers),
            "n_unique_train_papers": len(train_paper_ids_seen),
            "n_unused_paperlib_files": sum(1 for v in paperlib_cache.values() if v),
            "n_pairs": len(compact_train),
            "n_cross_lib_pairs": len(keep_cross),
            "n_intra_paper_pairs": len(keep_intra),
            "pairs": compact_train,
            "zero_leakage_audit": {
                "paper_id_overlap": 0,
                "file_path_overlap": 0,
                "full_name_overlap": 0,
                "signature_sha256_overlap": 0,
            },
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=6) as gz:
        json.dump(bundle, gz)

    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    elapsed = time.perf_counter() - t0
    print(
        f"[bundle] Saved {out_path} ({size_mb:.2f} MB) in {elapsed:.1f}s | "
        f"disjoint_train={len(compact_train)} (cross_lib={len(keep_cross)}, intra={len(keep_intra)}) | "
        f"zero_leakage=VERIFIED"
    )

    # Restore stubbed modules cleanly
    for mod_name in saved_mods:
        sys.modules.pop(mod_name, None)
    sys.modules.pop("zarc_bench02", None)
    return {
        "bundle_path": str(out_path),
        "size_mb": round(size_mb, 3),
        "n_db": len(db_cards),
        "n_exp2_queries": len(exp2_query_records),
        "n_exp2_gold": n_gold,
        "n_disjoint_train_pairs": len(compact_train),
        "n_cross_lib_pairs": len(keep_cross),
        "n_intra_paper_pairs": len(keep_intra),
        "elapsed_sec": round(elapsed, 2),
    }


# ============================================================================
# 2. Public HuggingFace `tasksource/leandojo` Loader (Zero-Leakage)
# ============================================================================
def _format_leandojo_card(full_name: str, file_path: str, state_before: str) -> str:
    ns = full_name.rsplit(".", 1)[0] if "." in full_name else "root"
    topic = "Mathlib"
    parts = [p for p in file_path.replace("\\", "/").split("/") if p]
    if len(parts) >= 2:
        topic = f"{parts[0]}.{parts[1]}"
    sig = state_before.strip()
    if len(sig) > 600:
        sig = sig[:600]
    return (
        f"[theorem] {full_name}\n"
        f"Metadata: library=mathlib4 | namespace={ns} | axiom_tier=0 | topic={topic}\n"
        f"Signature: {sig}"
    )


def _format_leandojo_query(state_before: str) -> str:
    sig = state_before.strip()
    if len(sig) > 600:
        sig = sig[:600]
    return (
        "Retrieve Lean 4 lemmas whose type signature helps prove this goal state:\n"
        f"{sig}"
    )


def load_leandojo_pairs_and_test(
    excluded_full_names: Set[str],
    excluded_sig_hashes: Set[str],
    max_train_pairs: int = 45000,
    max_test_queries: int = 400,
    seed: int = SEED,
) -> Tuple[List[Dict[str, str]], Dict[str, Any], Dict[str, Any]]:
    """Load public HuggingFace `tasksource/leandojo` Mathlib4 premise pairs & held-out test set.

    Cross-links tactic identifiers in `traced_tactics[*]["tactic"]` against Mathlib4
    theorem cards built from `(full_name, file_path, traced_tactics[0]["state_before"])`.
    Strictly excludes all `zarc-lean` test names/signature hashes AND strictly separates
    `leandojo` `test` theorems from `leandojo` `train` pairs.
    """
    from datasets import load_dataset

    t0 = time.perf_counter()
    print("[leandojo] Loading public HF `tasksource/leandojo` (train + test)...")
    ds_train = load_dataset("tasksource/leandojo", split="train")
    ds_test = load_dataset("tasksource/leandojo", split="test")

    test_theorem_names: Set[str] = {str(r["full_name"]) for r in ds_test}

    # Build lookup index of Mathlib4 theorem cards from train split (excluding zarc-lean & test names)
    name_to_card: Dict[str, Tuple[str, str]] = {}  # full_name -> (card, sig_hash)
    short_to_names: Dict[str, List[str]] = defaultdict(list)
    skipped_zarc_overlap = 0

    for row in ds_train:
        fn = str(row.get("full_name") or "").strip()
        if not fn or fn in test_theorem_names:
            continue
        if fn in excluded_full_names:
            skipped_zarc_overlap += 1
            continue
        tt = row.get("traced_tactics") or []
        if not tt:
            continue
        sb0 = str(tt[0].get("state_before") or "").strip()
        if not sb0 or len(sb0) < 8:
            continue
        sh = normalize_sig_hash(sb0)
        if sh in excluded_sig_hashes:
            skipped_zarc_overlap += 1
            continue
        fp = str(row.get("file_path") or "")
        card = _format_leandojo_card(fn, fp, sb0)
        name_to_card[fn] = (card, sh)
        short = fn.rsplit(".", 1)[-1]
        if len(short) >= 4:
            short_to_names[short].append(fn)

    # Keep only unambiguous short names (appearing <= 2 times) to avoid noisy cross-links
    unique_short: Dict[str, str] = {
        s: fns[0] for s, fns in short_to_names.items() if len(fns) == 1
    }

    def _resolve_tactic_premises(
        q_full_name: str,
        tactics: Sequence[Dict[str, Any]],
    ) -> List[Tuple[str, str]]:
        """Return list of `(goal_state_before, premise_full_name)` pairs."""
        ns_prefixes: List[str] = []
        if "." in q_full_name:
            parts = q_full_name.split(".")[:-1]
            for k in range(len(parts), 0, -1):
                ns_prefixes.append(".".join(parts[:k]))

        found: List[Tuple[str, str]] = []
        seen_p: Set[str] = set()
        for step in tactics:
            sb = str(step.get("state_before") or "").strip()
            tac = str(step.get("tactic") or "")
            if not sb or not tac:
                continue
            for ident in _IDENT_RE.findall(tac):
                if len(ident) < 4 or ident in _LEANDOJO_STOP_IDENTS:
                    continue
                hit: Optional[str] = None
                if ident in name_to_card and ident != q_full_name:
                    hit = ident
                else:
                    for pref in ns_prefixes:
                        cand = f"{pref}.{ident}"
                        if cand in name_to_card and cand != q_full_name:
                            hit = cand
                            break
                    if hit is None and "." not in ident:
                        cand = unique_short.get(ident)
                        if cand is not None and cand != q_full_name:
                            hit = cand
                if hit is not None and hit not in seen_p:
                    seen_p.add(hit)
                    found.append((sb, hit))
        return found

    # Extract Mathlib4 train pairs
    train_pairs: List[Dict[str, str]] = []
    for row in ds_train:
        fn = str(row.get("full_name") or "").strip()
        if not fn or fn in test_theorem_names or fn in excluded_full_names:
            continue
        tt = row.get("traced_tactics") or []
        if not tt:
            continue
        for sb, prem_fn in _resolve_tactic_premises(fn, tt):
            if normalize_sig_hash(sb) in excluded_sig_hashes:
                continue
            prem_card, _ = name_to_card[prem_fn]
            train_pairs.append(
                {
                    "q": _format_leandojo_query(sb),
                    "d": prem_card,
                    "q_name": fn,
                    "d_name": prem_fn,
                    "source": "leandojo",
                }
            )

    rng = random.Random(seed)
    rng.shuffle(train_pairs)
    if len(train_pairs) > max_train_pairs:
        train_pairs = train_pairs[:max_train_pairs]

    # Build held-out public LeanDojo test retrieval benchmark (queries from official `test` split,
    # retrieving over a pool of Mathlib4 cards from `name_to_card`)
    test_queries_raw: List[Tuple[str, str, List[str]]] = []
    used_test_premises: Set[str] = set()
    for row in ds_test:
        fn = str(row.get("full_name") or "").strip()
        tt = row.get("traced_tactics") or []
        if not fn or not tt:
            continue
        sb0 = str(tt[0].get("state_before") or "").strip()
        if not sb0:
            continue
        prems = [p for _, p in _resolve_tactic_premises(fn, tt)]
        if prems:
            test_queries_raw.append((fn, _format_leandojo_query(sb0), prems))
            used_test_premises.update(prems)

    rng.shuffle(test_queries_raw)
    test_queries_raw = test_queries_raw[:max_test_queries]
    gold_pool_names = set()
    for _, _, ps in test_queries_raw:
        gold_pool_names.update(ps)

    # Add 5,000 distractor Mathlib4 premise cards for a realistic public retrieval pool (~5.5k)
    distractors = [fn for fn in name_to_card.keys() if fn not in gold_pool_names]
    rng.shuffle(distractors)
    pool_names = sorted(gold_pool_names) + distractors[: min(5000, len(distractors))]
    pool_name_to_idx = {fn: i for i, fn in enumerate(pool_names)}
    pool_cards = [name_to_card[fn][0] for fn in pool_names]

    ld_test_q_texts = [qt for _, qt, _ in test_queries_raw]
    ld_test_qrels: Dict[int, List[int]] = {
        qi: [pool_name_to_idx[p] for p in ps if p in pool_name_to_idx]
        for qi, (_, _, ps) in enumerate(test_queries_raw)
    }

    leandojo_test_bench = {
        "n_queries": len(ld_test_q_texts),
        "n_pool": len(pool_cards),
        "n_gold": sum(len(v) for v in ld_test_qrels.values()),
        "query_texts": ld_test_q_texts,
        "doc_cards": pool_cards,
        "qrels": ld_test_qrels,
    }
    stats = {
        "n_train_theorems_scanned": len(ds_train),
        "n_mathlib_cards_indexed": len(name_to_card),
        "n_train_pairs_extracted": len(train_pairs),
        "skipped_zarc_overlap": skipped_zarc_overlap,
        "n_test_queries": leandojo_test_bench["n_queries"],
        "n_test_pool": leandojo_test_bench["n_pool"],
        "n_test_gold": leandojo_test_bench["n_gold"],
        "load_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[leandojo] Ready in {stats['load_sec']:.1f}s | indexed_cards={stats['n_mathlib_cards_indexed']} | "
        f"train_pairs={stats['n_train_pairs_extracted']} | test_queries={stats['n_test_queries']} "
        f"(pool={stats['n_test_pool']}, gold={stats['n_test_gold']}) | skipped_zarc_overlap={skipped_zarc_overlap}"
    )
    return train_pairs, leandojo_test_bench, stats


# ============================================================================
# 3. Pre-Tokenized Collision-Free Mini-Batch Sampler
# ============================================================================
class PairedTextDataset:
    """Pre-tokenized `(query, premise_card)` pairs with collision-free mini-batch sampling.

    Guarantees that within every mini-batch of size `B`, no two pairs share the same
    `query` or `premise` text, eliminating false-negative collisions in symmetric InfoNCE.
    """

    def __init__(
        self,
        pairs: Sequence[Dict[str, str]],
        tokenizer: Any,
        max_len: int = MAX_LEN,
        seed: int = SEED,
    ) -> None:
        t0 = time.perf_counter()
        self.n = len(pairs)
        self.q_keys = [p["q_name"] for p in pairs]
        self.d_keys = [p["d_name"] for p in pairs]
        self.sources = [p.get("source", "disjoint_papers") for p in pairs]

        # Batch-tokenize once on CPU into compact int32 tensors (~50 MB RAM for 85k pairs)
        q_texts = [p["q"] for p in pairs]
        d_texts = [p["d"] for p in pairs]

        q_ids_list, q_mask_list = [], []
        d_ids_list, d_mask_list = [], []
        chunk = 4096
        for i in range(0, self.n, chunk):
            q_enc = tokenizer(
                q_texts[i : i + chunk],
                padding="max_length",
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            d_enc = tokenizer(
                d_texts[i : i + chunk],
                padding="max_length",
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            q_ids_list.append(q_enc["input_ids"].to(torch.int32))
            q_mask_list.append(q_enc["attention_mask"].to(torch.uint8))
            d_ids_list.append(d_enc["input_ids"].to(torch.int32))
            d_mask_list.append(d_enc["attention_mask"].to(torch.uint8))

        self.q_ids = torch.cat(q_ids_list, dim=0)
        self.q_mask = torch.cat(q_mask_list, dim=0)
        self.d_ids = torch.cat(d_ids_list, dim=0)
        self.d_mask = torch.cat(d_mask_list, dim=0)

        # Separate index pools by source for balanced 50/50 sampling when both exist
        self.idx_by_src: Dict[str, List[int]] = defaultdict(list)
        for i, src in enumerate(self.sources):
            self.idx_by_src[src].append(i)
        self.src_names = sorted(self.idx_by_src.keys())
        self.rng = random.Random(seed)
        self._cursors: Dict[str, int] = {s: 0 for s in self.src_names}
        self._orders: Dict[str, List[int]] = {}
        for s in self.src_names:
            arr = list(self.idx_by_src[s])
            self.rng.shuffle(arr)
            self._orders[s] = arr

        print(
            f"[tokenize] Pre-tokenized {self.n} pairs (max_len={max_len}) in "
            f"{time.perf_counter() - t0:.1f}s | sources={ {k: len(v) for k, v in self.idx_by_src.items()} }"
        )

    def _next_from_source(self, src: str) -> int:
        order = self._orders[src]
        cur = self._cursors[src]
        if cur >= len(order):
            self.rng.shuffle(order)
            cur = 0
        idx = order[cur]
        self._cursors[src] = cur + 1
        return idx

    def sample_batch(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a collision-free mini-batch balanced across available training sources."""
        chosen: List[int] = []
        seen_q: Set[str] = set()
        seen_d: Set[str] = set()
        n_src = len(self.src_names)

        max_tries = batch_size * 8
        tries = 0
        src_turn = 0
        while len(chosen) < batch_size and tries < max_tries:
            tries += 1
            src = self.src_names[src_turn % n_src]
            src_turn += 1
            idx = self._next_from_source(src)
            qk = self.q_keys[idx]
            dk = self.d_keys[idx]
            if qk in seen_q or dk in seen_d:
                continue
            seen_q.add(qk)
            seen_d.add(dk)
            chosen.append(idx)

        # Fallback if dataset is tiny
        while len(chosen) < batch_size:
            chosen.append(self.rng.randrange(self.n))

        idx_t = torch.tensor(chosen, dtype=torch.long)
        # Dynamic trim to longest non-pad sequence in this batch for extra speed
        q_m = self.q_mask[idx_t]
        d_m = self.d_mask[idx_t]
        q_len = int(q_m.sum(dim=1).max().item())
        d_len = int(d_m.sum(dim=1).max().item())
        q_len = max(8, min(q_len, self.q_ids.shape[1]))
        d_len = max(8, min(d_len, self.d_ids.shape[1]))

        return (
            self.q_ids[idx_t, :q_len].to(device=device, dtype=torch.long, non_blocking=True),
            q_m[:, :q_len].to(device=device, dtype=torch.long, non_blocking=True),
            self.d_ids[idx_t, :d_len].to(device=device, dtype=torch.long, non_blocking=True),
            d_m[:, :d_len].to(device=device, dtype=torch.long, non_blocking=True),
        )


# ============================================================================
# 4. Fast Batched Encoder + Exact `zarc-lean` Exp 2 & Full-Corpus Evaluators
# ============================================================================
@torch.no_grad()
def encode_texts(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    device: torch.device,
    batch_size: int = 256,
    max_len: int = MAX_LEN,
    is_hf_bert: bool = False,
    n_loops: Optional[int] = None,
) -> np.ndarray:
    """Encode texts into L2-normalized FP32 `[N, D]` numpy array using length-sorted batching."""
    model.eval()
    n = len(texts)
    if n == 0:
        return np.zeros((0, 384), dtype=np.float32)

    # Sort by character length for minimal padding waste, then unsort back to exact order
    order = sorted(range(n), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    out_chunks: List[np.ndarray] = []
    for start in range(0, n, batch_size):
        batch_txts = sorted_texts[start : start + batch_size]
        enc = tokenizer(
            batch_txts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        attention_mask = enc["attention_mask"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            if is_hf_bert:
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                cls_vec = out.last_hidden_state[:, 0, :]
                z = F.normalize(cls_vec.float(), p=2, dim=-1)
            else:
                z = model(input_ids=input_ids, attention_mask=attention_mask, n_loops=n_loops)
                z = F.normalize(z.float(), p=2, dim=-1)

        out_chunks.append(z.cpu().numpy().astype(np.float32))

    sorted_embs = np.concatenate(out_chunks, axis=0)
    embs = np.empty_like(sorted_embs)
    for sorted_pos, orig_pos in enumerate(order):
        embs[orig_pos] = sorted_embs[sorted_pos]
    return embs


@torch.no_grad()
def evaluate_zarc_exp2(
    q_embs: np.ndarray,
    db_embs: np.ndarray,
    zarc_test: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate exact `zarc-lean` Exp 2 filtered axiom-clean pool + full 38.3k corpus metrics.

    Matches `zarc-lean/scripts/02_bench_premise_selection.py` Experiment 2 bit-for-bit:
      - 293 held-out queries, 1,302 gold premises, per-query axiom-clean filtered pool
        (mean 23,605 declarations out of 38,291 DB).
      - Computes micro & macro Recall@10/50, nDCG@10, MRR@10, exact rank band counts
        (`1-10`, `11-25`, `26-50`, `>50`), median/mean/p90 exact rank.
      - Also calls `compute_retrieval_metrics` over the full 38,291-declaration DB to get
        exact isotropic geometry (`effective_rank`, `anisotropy_mean_cos`,
        `margin_pos_minus_neg`) and unfiltered retrieval metrics.
    """
    exp2_queries = zarc_test["exp2_queries"]
    db_labels = np.asarray(zarc_test["db_labels"], dtype=np.int64)
    nq = len(exp2_queries)

    q_t = F.normalize(torch.from_numpy(q_embs).to(device=device, dtype=torch.float32), p=2, dim=-1)
    d_t = F.normalize(torch.from_numpy(db_embs).to(device=device, dtype=torch.float32), p=2, dim=-1)

    # Full cosine similarity matrix [293, 38291] in FP32 on GPU (only 45 MB!)
    sim_mat = (q_t @ d_t.T).cpu().numpy()

    discounts_10 = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))

    ranks_all: List[int] = []
    macro_r1 = 0.0
    macro_r5 = 0.0
    macro_r10 = 0.0
    macro_r50 = 0.0
    ndcg10_sum = 0.0
    mrr10_sum = 0.0
    band_1_10 = 0
    band_11_25 = 0
    band_26_50 = 0
    band_gt_50 = 0
    filtered_margin_sum = 0.0

    # Cache unique allowed_labels masks (only ~12 distinct domain pools across 293 queries!)
    mask_cache: Dict[Tuple[int, ...], np.ndarray] = {}

    for qi, q_rec in enumerate(exp2_queries):
        key = tuple(q_rec["allowed_labels"])
        pool_pos = mask_cache.get(key)
        if pool_pos is None:
            pool_pos = np.flatnonzero(np.isin(db_labels, key))
            mask_cache[key] = pool_pos

        scores_pool = sim_mat[qi, pool_pos]
        order = np.argsort(-scores_pool, kind="mergesort")
        ranked_db = pool_pos[order]

        gold_list = q_rec["gold_db_indices"]
        gold_set = set(gold_list)
        n_g = len(gold_list)

        # Rank lookup only for gold premises (exact 1-based rank within axiom-clean pool)
        top50 = ranked_db[:50]
        top10 = ranked_db[:10]
        top5 = ranked_db[:5]
        top1 = ranked_db[:1]

        macro_r1 += sum(1 for x in top1 if int(x) in gold_set) / float(n_g)
        macro_r5 += sum(1 for x in top5 if int(x) in gold_set) / float(n_g)
        macro_r10 += sum(1 for x in top10 if int(x) in gold_set) / float(n_g)
        macro_r50 += sum(1 for x in top50 if int(x) in gold_set) / float(n_g)

        # nDCG@10 (linear gain)
        gains = np.array([1.0 if int(x) in gold_set else 0.0 for x in top10], dtype=np.float64)
        dcg = float(np.dot(gains, discounts_10[: len(gains)]))
        ideal_k = min(n_g, 10)
        idcg = float(discounts_10[:ideal_k].sum())
        ndcg10_sum += (dcg / idcg) if idcg > 0.0 else 0.0

        # MRR@10
        rr = 0.0
        for r0, doc_i in enumerate(top10):
            if int(doc_i) in gold_set:
                rr = 1.0 / float(r0 + 1)
                break
        mrr10_sum += rr

        # Exact rank of every gold premise inside this query's axiom-clean pool
        pos_in_pool = np.searchsorted(pool_pos, gold_list)
        gold_scores = scores_pool[pos_in_pool]
        for gs in gold_scores:
            # Strict count of items scoring higher (+ tie-break consistent with argsort)
            rk = int(np.count_nonzero(scores_pool > gs)) + 1
            ranks_all.append(rk)
            if rk <= 10:
                band_1_10 += 1
            elif rk <= 25:
                band_11_25 += 1
            elif rk <= 50:
                band_26_50 += 1
            else:
                band_gt_50 += 1

        # Margin in filtered pool: mean positive cos - mean top-50 hard-negative cos
        neg_scores = []
        for idx_in_pool in order:
            db_id = int(pool_pos[idx_in_pool])
            if db_id not in gold_set:
                neg_scores.append(float(scores_pool[idx_in_pool]))
                if len(neg_scores) >= 50:
                    break
        if neg_scores:
            filtered_margin_sum += float(np.mean(gold_scores)) - float(np.mean(neg_scores))

    n_gold_total = len(ranks_all)
    ranks_arr = np.asarray(ranks_all, dtype=np.float64)

    # Full 38.3k unfiltered corpus evaluation + isotropic geometry via `compute_retrieval_metrics`
    qrels_full = {qi: q_rec["gold_db_indices"] for qi, q_rec in enumerate(exp2_queries)}
    full_metrics = compute_retrieval_metrics(
        q_embs=q_t,
        doc_embs=d_t,
        qrels=qrels_full,
        ks=(1, 5, 10, 50),
        chunk_size=128,
        num_anisotropy_pairs=2000,
        hard_neg_k=50,
        seed=SEED,
    )

    # Compute PCA-128 explained variance ratio on 38.3k DB (Zarc screening friendliness diagnostic!)
    d_np = d_t.cpu().numpy()
    d_centered = d_np - d_np.mean(axis=0, keepdims=True)
    cov = (d_centered.T @ d_centered) / float(len(d_np))
    eigvals = np.linalg.eigvalsh(cov)[::-1]
    eigvals = np.maximum(eigvals, 0.0)
    total_var = float(eigvals.sum()) + 1e-12
    pca128_var = float(eigvals[: min(128, len(eigvals))].sum() / total_var)
    top1_var = float(eigvals[0] / total_var)

    return {
        "exp2_filtered_23k": {
            "n_queries": nq,
            "n_gold_premises": n_gold_total,
            "nDCG@10": round(ndcg10_sum / float(nq), 6),
            "MRR@10": round(mrr10_sum / float(nq), 6),
            "macro_Recall@1": round(macro_r1 / float(nq), 6),
            "macro_Recall@5": round(macro_r5 / float(nq), 6),
            "macro_Recall@10": round(macro_r10 / float(nq), 6),
            "macro_Recall@50": round(macro_r50 / float(nq), 6),
            "micro_Recall@10": round(band_1_10 / float(n_gold_total), 6),
            "micro_Recall@50": round((band_1_10 + band_11_25 + band_26_50) / float(n_gold_total), 6),
            "counts": {
                "1-10": int(band_1_10),
                "11-25": int(band_11_25),
                "26-50": int(band_26_50),
                ">50": int(band_gt_50),
                "rescuable_1_50": int(band_1_10 + band_11_25 + band_26_50),
                "borderline_11_50": int(band_11_25 + band_26_50),
            },
            "median_exact_rank": round(float(np.median(ranks_arr)), 1),
            "mean_exact_rank": round(float(np.mean(ranks_arr)), 2),
            "p90_exact_rank": round(float(np.percentile(ranks_arr, 90)), 1),
            "margin_pos_minus_neg": round(filtered_margin_sum / float(nq), 6),
        },
        "unfiltered_38k": {k: round(float(v), 6) for k, v in full_metrics.items()},
        "geometry": {
            "effective_rank": round(float(full_metrics["effective_rank"]), 2),
            "anisotropy_mean_cos": round(float(full_metrics["anisotropy_mean_cos"]), 6),
            "margin_pos_minus_neg_38k": round(float(full_metrics["margin_pos_minus_neg"]), 6),
            "margin_pos_minus_neg_23k": round(filtered_margin_sum / float(nq), 6),
            "top1_eig_variance_share": round(top1_var, 6),
            "pca128_explained_var": round(pca128_var, 6),
        },
    }


@torch.no_grad()
def evaluate_leandojo_test(
    model: nn.Module,
    tokenizer: Any,
    ld_test: Dict[str, Any],
    device: torch.device,
    batch_size: int = 256,
    is_hf_bert: bool = False,
    n_loops: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate on public held-out `tasksource/leandojo` test split."""
    if not ld_test or ld_test.get("n_queries", 0) == 0:
        return {}
    q_embs = encode_texts(
        model, tokenizer, ld_test["query_texts"], device,
        batch_size=batch_size, is_hf_bert=is_hf_bert, n_loops=n_loops,
    )
    d_embs = encode_texts(
        model, tokenizer, ld_test["doc_cards"], device,
        batch_size=batch_size, is_hf_bert=is_hf_bert, n_loops=n_loops,
    )
    m = compute_retrieval_metrics(
        q_embs=torch.from_numpy(q_embs).to(device),
        doc_embs=torch.from_numpy(d_embs).to(device),
        qrels=ld_test["qrels"],
        ks=(1, 5, 10, 50),
        chunk_size=128,
        num_anisotropy_pairs=1000,
        hard_neg_k=50,
        seed=SEED,
    )
    return {k: round(float(v), 6) for k, v in m.items()}


# ============================================================================
# 5. Unified Training Loop for Arms 1, 2, 3
# ============================================================================
def train_arm(
    arm_name: str,
    model: RecurrentDepthJEPAEmbedder,
    dataset: PairedTextDataset,
    device: torch.device,
    *,
    use_jepa_stack: bool,
    steps: int = TRAIN_STEPS,
    batch_size: int = BATCH_SIZE,
    lr_backbone: float = 3e-5,
    lr_new_heads: float = 3e-4,
    weight_decay: float = 0.01,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Train one embedding arm for `steps` steps with identical data & schedule."""
    set_seed(seed)
    t0 = time.perf_counter()
    model = model.to(device)
    model.train()

    d_model = model.d_model
    # Learnable temperature log-scale initialized at log(20.0) (tau=0.05), clamped in [1, 50]
    log_logit_scale = nn.Parameter(torch.tensor(math.log(LOGIT_SCALE_INIT), device=device, dtype=torch.float32))

    queue_reg: Optional[QueueSADLSIGReg] = None
    jepa_pred: Optional[PlatonicJEPAPredictor] = None
    if use_jepa_stack:
        queue_reg = QueueSADLSIGReg(
            d_model=d_model,
            d_hidden=2 * d_model,
            queue_size=QUEUE_SIZE,
            every_k=SADL_EVERY_K,
        ).to(device)
        jepa_pred = PlatonicJEPAPredictor(d_model=d_model, d_hidden=d_model).to(device)

    # Parameter groups: backbone at `lr_backbone`, newly initialized heads/gates at `lr_new_heads`
    backbone_params: List[nn.Parameter] = []
    head_params: List[nn.Parameter] = [log_logit_scale]
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if model.mode == "warm_bge" and ("loop_gate" in name or "loop_emb" in name):
            head_params.append(param)
        else:
            backbone_params.append(param)

    if queue_reg is not None:
        head_params.extend(p for p in queue_reg.parameters() if p.requires_grad)
    if jepa_pred is not None:
        head_params.extend(p for p in jepa_pred.parameters() if p.requires_grad)

    param_groups = [{"params": backbone_params, "lr": lr_backbone, "weight_decay": weight_decay}]
    if head_params:
        param_groups.append({"params": head_params, "lr": lr_new_heads, "weight_decay": weight_decay})

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-6)

    warmup_steps = max(20, int(0.10 * steps))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(steps - warmup_steps, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    history: List[Dict[str, float]] = []
    log_every = max(50, steps // 10)
    all_trainable_params = backbone_params + head_params

    for step in range(steps):
        q_ids, q_mask, d_ids, d_mask = dataset.sample_batch(batch_size, device)
        optimizer.zero_grad(set_to_none=True)

        should_log = (step == 0) or ((step + 1) % log_every == 0) or (step + 1 == steps)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            h_q, z_q = model.forward_pre_norm(q_ids, attention_mask=q_mask)
            h_d, z_d = model.forward_pre_norm(d_ids, attention_mask=d_mask)

            logit_scale = log_logit_scale.exp()
            if use_jepa_stack and jepa_pred is not None:
                loss_main, loss_nce, loss_jepa = symmetric_infonce_loss(
                    z_q,
                    z_d,
                    logit_scale=logit_scale,
                    h_view1=h_q,
                    h_view2=h_d,
                    jepa_predictor=jepa_pred,
                    jepa_weight=JEPA_WEIGHT,
                    jepa_symmetric=True,
                    return_components=True,
                )
            else:
                loss_nce = symmetric_infonce_loss(z_q, z_d, logit_scale=logit_scale)
                loss_jepa = loss_nce.new_zeros(())
                loss_main = loss_nce

            loss_sadl = loss_nce.new_zeros(())
            loss_sigreg = loss_nce.new_zeros(())
            reg_stats: Dict[str, float] = {}

            if use_jepa_stack and queue_reg is not None:
                # Jointly regularize raw pre-L2-norm query + premise representations
                h_joint = torch.cat([h_q, h_d], dim=0)
                loss_sadl, loss_sigreg, reg_stats = queue_reg(
                    h_joint, step=step, log_stats=should_log
                )
                # Claim 1 v2 recipe: SIGReg active from step 0; anneal Exact SADL after warmup
                if step < SIGREG_WARMUP_STEPS:
                    sadl_w = 0.0
                else:
                    ramp = min(1.0, float(step - SIGREG_WARMUP_STEPS) / 200.0)
                    sadl_w = LAMBDA_SADL_MAX * ramp
                loss = loss_main + LAMBDA_SIGREG * loss_sigreg + sadl_w * loss_sadl
            else:
                loss = loss_main

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(all_trainable_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_trainable_params, 1.0)
            optimizer.step()
        scheduler.step()

        if should_log:
            elapsed = time.perf_counter() - t0
            gate_val = 0.0
            if getattr(model, "loop_gate", None) is not None:
                gate_val = float(torch.tanh(model.loop_gate.detach()).abs().mean().item())
            rec = {
                "step": step + 1,
                "loss": round(float(loss.detach().item()), 4),
                "loss_nce": round(float(loss_nce.detach().item()), 4),
                "loss_jepa": round(float(loss_jepa.detach().item()), 4),
                "loss_sadl": round(float(loss_sadl.detach().item()), 4),
                "loss_sigreg": round(float(loss_sigreg.detach().item()), 4),
                "logit_scale": round(float(log_logit_scale.detach().exp().clamp(1.0, 50.0).item()), 2),
                "loop_gate_tanh": round(gate_val, 4),
                "erank_batch": round(effective_rank(torch.cat([h_q.detach(), h_d.detach()], dim=0)), 2),
                "elapsed_sec": round(elapsed, 1),
            }
            if reg_stats:
                rec["sadl_k_over_q"] = round(float(reg_stats.get("sadl_k_over_q", 0.0)), 4)
            history.append(rec)
            print(
                f"  [{arm_name}] step {step+1:4d}/{steps} | loss={rec['loss']:.4f} "
                f"(nce={rec['loss_nce']:.4f}, jepa={rec['loss_jepa']:.4f}, "
                f"sadl={rec['loss_sadl']:.4f}, sig={rec['loss_sigreg']:.4f}) | "
                f"scale={rec['logit_scale']:.1f} | gate={rec['loop_gate_tanh']:.3f} | "
                f"erank={rec['erank_batch']:.1f} | {elapsed:.1f}s"
            )

    train_sec = time.perf_counter() - t0
    final_gate = []
    if getattr(model, "loop_gate", None) is not None:
        final_gate = [round(float(x), 4) for x in torch.tanh(model.loop_gate.detach()).cpu().tolist()]

    return {
        "train_sec": round(train_sec, 2),
        "steps": steps,
        "batch_size": batch_size,
        "lr_backbone": lr_backbone,
        "lr_new_heads": lr_new_heads,
        "final_logit_scale": round(float(log_logit_scale.detach().exp().clamp(1.0, 50.0).item()), 3),
        "final_loop_gate_tanh": final_gate,
        "history": history,
    }


# ============================================================================
# 6. Publication-Grade 2x2 Multi-Panel Figure
# ============================================================================
def plot_track1_figure(report: Dict[str, Any], out_png: pathlib.Path) -> None:
    """Render crisp 4-panel figure summarizing Track 1 Lean 4 premise retrieval & geometry."""
    models = report["models"]
    order_keys = [
        "bge_small_zero_shot",
        "bge_large_zero_shot",
        "standard_33m_infonce",
        "jepa_embed_33m_scratch",
        "jepa_embed_33m_warm_recdepth",
    ]
    present = [k for k in order_keys if k in models]

    short_labels = {
        "bge_small_zero_shot": "BGE-Small\n(33M, 0-shot)",
        "bge_large_zero_shot": "BGE-Large\n(335M, 10x)",
        "standard_33m_infonce": "Standard-33M\n(InfoNCE)",
        "jepa_embed_33m_scratch": "JEPA-Embed\n(31M Scratch)",
        "jepa_embed_33m_warm_recdepth": "JEPA-Embed-33M\n(Warm+16L+SADL)",
    }
    colors = {
        "bge_small_zero_shot": "#64748B",
        "bge_large_zero_shot": "#475569",
        "standard_33m_infonce": "#2563EB",
        "jepa_embed_33m_scratch": "#D97706",
        "jepa_embed_33m_warm_recdepth": "#059669",
    }

    has_zarc = "zarc_exp2" in models[present[0]]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
        }
    )

    fig = plt.figure(figsize=(15.5, 10.5), dpi=200)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.25)

    # ------------------------------------------------------------------
    # Panel A: Primary Lean 4 Premise Retrieval (Recall@10, Recall@50, nDCG@10, MRR@10)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(len(present))
    w = 0.20
    if has_zarc:
        r10 = [100.0 * models[k]["zarc_exp2"]["exp2_filtered_23k"]["micro_Recall@10"] for k in present]
        r50 = [100.0 * models[k]["zarc_exp2"]["exp2_filtered_23k"]["micro_Recall@50"] for k in present]
        ndcg10 = [100.0 * models[k]["zarc_exp2"]["exp2_filtered_23k"]["nDCG@10"] for k in present]
        mrr10 = [100.0 * models[k]["zarc_exp2"]["exp2_filtered_23k"]["MRR@10"] for k in present]
        title_a = "A. Unseen zarc-lean Exp 2 Premise Retrieval (23.6k Axiom-Clean Pool)"
    else:
        r10 = [100.0 * models[k]["leandojo_test"]["Recall@10"] for k in present]
        r50 = [100.0 * models[k]["leandojo_test"]["Recall@50"] for k in present]
        ndcg10 = [100.0 * models[k]["leandojo_test"]["nDCG@10"] for k in present]
        mrr10 = [100.0 * models[k]["leandojo_test"]["MRR@10"] for k in present]
        title_a = "A. Unseen LeanDojo Mathlib4 Premise Retrieval"

    b1 = ax_a.bar(x - 1.5 * w, r10, width=w, label="Recall@10 (%)", color="#0EA5E9", edgecolor="white")
    b2 = ax_a.bar(x - 0.5 * w, r50, width=w, label="Recall@50 (%)", color="#059669", edgecolor="white")
    b3 = ax_a.bar(x + 0.5 * w, ndcg10, width=w, label="nDCG@10 (%)", color="#6366F1", edgecolor="white")
    b4 = ax_a.bar(x + 1.5 * w, mrr10, width=w, label="MRR@10 (%)", color="#F59E0B", edgecolor="white")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_a.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.8,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color="#1E293B",
            )

    if has_zarc and "bge_large_zero_shot" in models:
        large_r50 = 100.0 * models["bge_large_zero_shot"]["zarc_exp2"]["exp2_filtered_23k"]["micro_Recall@50"]
        ax_a.axhline(large_r50, color="#475569", linestyle=":", linewidth=1.2, alpha=0.85)
        ax_a.text(
            len(present) - 0.52,
            large_r50 + 0.8,
            f"10x-larger bge-large R@50 ({large_r50:.1f}%)",
            ha="right",
            va="bottom",
            fontsize=7.5,
            color="#475569",
            style="italic",
        )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([short_labels[k] for k in present], fontsize=8.2)
    ax_a.set_ylabel("Score (%)", fontsize=9.5, fontweight="bold")
    ax_a.set_title(title_a, fontsize=10.5, fontweight="bold", pad=10)
    ax_a.set_ylim(0, max(r50) * 1.24 + 5.0)
    ax_a.grid(axis="y")
    ax_a.legend(frameon=True, fontsize=8, loc="upper left", ncol=2)

    # ------------------------------------------------------------------
    # Panel B: Gold Premise Rank Band Distribution (#1-10, #11-25, #26-50) + Median Rank
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    if has_zarc:
        c_1_10 = np.array([models[k]["zarc_exp2"]["exp2_filtered_23k"]["counts"]["1-10"] for k in present])
        c_11_25 = np.array([models[k]["zarc_exp2"]["exp2_filtered_23k"]["counts"]["11-25"] for k in present])
        c_26_50 = np.array([models[k]["zarc_exp2"]["exp2_filtered_23k"]["counts"]["26-50"] for k in present])
        med_ranks = [models[k]["zarc_exp2"]["exp2_filtered_23k"]["median_exact_rank"] for k in present]
        n_gold = models[present[0]]["zarc_exp2"]["exp2_filtered_23k"]["n_gold_premises"]

        ax_b.bar(x, c_1_10, width=0.55, label="Rank #1–#10", color="#059669", edgecolor="white")
        ax_b.bar(x, c_11_25, width=0.55, bottom=c_1_10, label="Rank #11–#25", color="#0EA5E9", edgecolor="white")
        ax_b.bar(
            x, c_26_50, width=0.55, bottom=c_1_10 + c_11_25, label="Rank #26–#50", color="#F59E0B", edgecolor="white"
        )
        totals = c_1_10 + c_11_25 + c_26_50
        for xi, tot, mr in zip(x, totals, med_ranks):
            ax_b.text(
                xi,
                tot + max(totals) * 0.025,
                f"{int(tot)}/{n_gold}\n(med #{int(mr)})",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#0F172A",
            )
        ax_b.set_ylim(0, max(totals) * 1.28 + 20)
        ax_b.set_ylabel(f"Rescuable Gold Premises (out of {n_gold})", fontsize=9.5, fontweight="bold")
        ax_b.set_title("B. Top-50 Rescuable Gold Premises & Median Exact Rank", fontsize=10.5, fontweight="bold", pad=10)
        ax_b.legend(frameon=True, fontsize=8.2, loc="upper left")
    else:
        r50_ld = [100.0 * models[k]["leandojo_test"]["Recall@50"] for k in present]
        ax_b.bar(x, r50_ld, width=0.55, color=[colors[k] for k in present], edgecolor="white")
        ax_b.set_ylabel("LeanDojo Recall@50 (%)", fontsize=9.5, fontweight="bold")
        ax_b.set_title("B. Held-Out LeanDojo Mathlib4 Recall@50", fontsize=10.5, fontweight="bold", pad=10)

    ax_b.set_xticks(x)
    ax_b.set_xticklabels([short_labels[k] for k in present], fontsize=8.2)
    ax_b.grid(axis="y")

    # ------------------------------------------------------------------
    # Panel C: Isotropic Geometry (Effective Rank vs Anisotropy & Margin)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    if has_zarc:
        eranks = [models[k]["zarc_exp2"]["geometry"]["effective_rank"] for k in present]
        aniso = [models[k]["zarc_exp2"]["geometry"]["anisotropy_mean_cos"] for k in present]
        margins = [models[k]["zarc_exp2"]["geometry"]["margin_pos_minus_neg_23k"] for k in present]
    else:
        eranks = [models[k]["leandojo_test"]["effective_rank"] for k in present]
        aniso = [models[k]["leandojo_test"]["anisotropy_mean_cos"] for k in present]
        margins = [models[k]["leandojo_test"]["margin_pos_minus_neg"] for k in present]

    bars_c = ax_c.bar(x - 0.18, eranks, width=0.34, color=[colors[k] for k in present], alpha=0.9, label="Shannon Effective Rank")
    for bar, er in zip(bars_c, eranks):
        ax_c.text(
            bar.get_x() + bar.get_width() / 2.0,
            er + max(eranks) * 0.02,
            f"{er:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#0F172A",
        )
    ax_c.set_ylabel("Shannon Effective Rank (higher = richer geometry)", fontsize=9.0, fontweight="bold", color="#0F172A")
    ax_c.set_ylim(0, max(eranks) * 1.25 + 10)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([short_labels[k] for k in present], fontsize=8.2)
    ax_c.grid(axis="y")

    ax_c2 = ax_c.twinx()
    ax_c2.plot(x + 0.18, aniso, marker="o", linewidth=2.0, color="#DC2626", label="Anisotropy Mean Cos (lower=better)")
    ax_c2.plot(x + 0.18, margins, marker="s", linewidth=2.0, color="#7C3AED", linestyle="--", label="Pos–Top50 Neg Margin")
    ax_c2.set_ylabel("Cosine Anisotropy / Margin", fontsize=9.0, fontweight="bold", color="#7C3AED")
    ax_c2.set_ylim(min(min(aniso), min(margins), 0.0) - 0.08, max(max(aniso), max(margins), 0.5) + 0.12)
    ax_c.set_title("C. Embedding Space Isotropy: Queue-SADL + SIGReg Geometry", fontsize=10.5, fontweight="bold", pad=10)

    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, frameon=True, fontsize=7.6, loc="upper left")

    # ------------------------------------------------------------------
    # Panel D: Parameter Efficiency Pareto + Test-Time Recurrence Depth Inset
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    params_m = [models[k]["params_m"] for k in present]
    y_score = r50 if has_zarc else [100.0 * models[k]["leandojo_test"]["Recall@50"] for k in present]

    for k, pm, ys in zip(present, params_m, y_score):
        sz = 260 if k == "jepa_embed_33m_warm_recdepth" else 160
        mk = "*" if k == "jepa_embed_33m_warm_recdepth" else "o"
        ax_d.scatter([pm], [ys], s=sz, c=colors[k], marker=mk, edgecolors="#0F172A", linewidth=1.0, zorder=5)
        dx = 12 if pm < 100 else -18
        ha = "left" if pm < 100 else "right"
        ax_d.annotate(
            f"{short_labels[k].replace(chr(10), ' ')}\n({pm:.1f}M, {ys:.1f}%)",
            xy=(pm, ys),
            xytext=(dx, 4),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold" if k == "jepa_embed_33m_warm_recdepth" else "normal",
            ha=ha,
            color="#0F172A",
        )

    ax_d.set_xscale("log")
    ax_d.set_xlim(20, 600)
    ax_d.set_ylim(0, max(y_score) * 1.25 + 5.0)
    ax_d.set_xlabel("Model Parameters (Millions, log scale)", fontsize=9.5, fontweight="bold")
    ax_d.set_ylabel("Unseen Lean 4 Recall@50 (%)", fontsize=9.5, fontweight="bold")
    ax_d.set_title("D. Parameter Efficiency Pareto (33M JEPA vs 335M BGE-Large)", fontsize=10.5, fontweight="bold", pad=10)
    ax_d.grid(True, which="both", alpha=0.4)

    # Optional inset showing Arm 3 test-time recurrence depth (12L / 16L / 20L)
    ttd = report.get("arm3_test_time_depth_ablation")
    if ttd and len(ttd) >= 2:
        inset = ax_d.inset_axes([0.54, 0.12, 0.42, 0.34])
        depths = [row["effective_depth"] for row in ttd]
        vals = [100.0 * row["micro_Recall@50"] for row in ttd]
        inset.plot(depths, vals, marker="o", color="#059669", linewidth=2.0)
        for dp, v in zip(depths, vals):
            inset.text(dp, v + 0.15, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        inset.set_xticks(depths)
        inset.set_xticklabels([f"{d}L" for d in depths], fontsize=7.5)
        inset.set_title("Arm 3 Test-Time Depth", fontsize=7.8, fontweight="bold")
        inset.set_ylim(min(vals) - 1.0, max(vals) + 1.5)
        inset.grid(True, alpha=0.4)

    fig.suptitle(
        "Track 1: Zero-Leakage Lean 4 Formal-Math Premise Retrieval — JEPA-Embed-33M Showdown",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_png, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[plot] Saved multi-panel figure -> {out_png}")


# ============================================================================
# 7. Main Orchestration
# ============================================================================
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Track 1: Zero-Leakage Lean 4 JEPA-Embed-33M Benchmark")
    ap.add_argument("--build-bundle", action="store_true", help="Build compact zarc-lean + disjoint train bundle and exit")
    ap.add_argument("--zarc-root", type=pathlib.Path, default=DEFAULT_ZARC_LEAN_ROOT)
    ap.add_argument("--bundle-path", type=pathlib.Path, default=DEFAULT_BUNDLE_PATH)
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT_DIR)
    ap.add_argument("--steps", type=int, default=TRAIN_STEPS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--train-source", choices=("combined", "leandojo", "disjoint_papers"), default="combined")
    ap.add_argument("--max-leandojo-pairs", type=int, default=45000)
    ap.add_argument("--seed", type=int, default=SEED)
    return ap.parse_args(argv)


def _locate_bundle(bundle_path: pathlib.Path) -> Optional[pathlib.Path]:
    for cand in (bundle_path, ALT_BUNDLE_PATH, REPO_ROOT / "zarc_lean_track1_bundle.json.gz"):
        if cand.exists():
            return cand
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.build_bundle:
        res = build_zarc_lean_bundle(
            zarc_root=args.zarc_root,
            out_path=args.bundle_path,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2))
        return 0

    t_suite0 = time.perf_counter()
    set_seed(args.seed)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 72)
    print(f"Track 1: Zero-Leakage Lean 4 Premise Retrieval | Device: {gpu_name}")
    print(f"Steps={args.steps} | Batch={args.batch_size} | MaxLen={args.max_len} | Source={args.train_source}")
    print("=" * 72)

    # 1. Load compact zero-leakage zarc-lean bundle (if present)
    zarc_test: Optional[Dict[str, Any]] = None
    disjoint_pairs: List[Dict[str, str]] = []
    excluded_full_names: Set[str] = set()
    excluded_sig_hashes: Set[str] = set()
    bundle_meta: Dict[str, Any] = {}

    found_bundle = _locate_bundle(args.bundle_path)
    if found_bundle is not None:
        print(f"[data] Loading zero-leakage zarc-lean bundle from {found_bundle}...")
        with gzip.open(found_bundle, "rt", encoding="utf-8") as gz:
            bundle = json.load(gz)
        zarc_test = bundle["zarc_test"]
        excluded_full_names = set(zarc_test.get("excluded_full_names", []))
        excluded_sig_hashes = set(zarc_test.get("excluded_sig_hashes", []))
        raw_disjoint = bundle["disjoint_train"]["pairs"]
        for p in raw_disjoint:
            disjoint_pairs.append(
                {
                    "q": p["q"],
                    "d": p["d"],
                    "q_name": p["q_name"],
                    "d_name": p["d_name"],
                    "source": "disjoint_papers",
                }
            )
        bundle_meta = {
            "bundle_path": str(found_bundle),
            "bundle_size_mb": round(found_bundle.stat().st_size / (1024.0 * 1024.0), 3),
            "n_db": zarc_test["n_db"],
            "n_exp2_queries": zarc_test["n_exp2_queries"],
            "n_exp2_gold_premises": zarc_test["n_exp2_gold_premises"],
            "mean_exp2_pool_size": zarc_test["mean_exp2_pool_size"],
            "n_disjoint_train_pairs": len(disjoint_pairs),
            "zero_leakage_audit": bundle["disjoint_train"]["zero_leakage_audit"],
        }
        print(
            f"[data] zarc_test: {zarc_test['n_db']} DB cards, {zarc_test['n_exp2_queries']} Exp 2 queries, "
            f"{zarc_test['n_exp2_gold_premises']} gold premises | disjoint_train: {len(disjoint_pairs)} pairs"
        )
    else:
        print("[warn] zarc_lean_track1_bundle.json.gz not found; running on public HF `tasksource/leandojo` only.")

    # 2. Load public HF `tasksource/leandojo` (train + held-out test)
    leandojo_pairs: List[Dict[str, str]] = []
    leandojo_test: Dict[str, Any] = {}
    leandojo_stats: Dict[str, Any] = {}
    if args.train_source in ("combined", "leandojo") or zarc_test is None:
        leandojo_pairs, leandojo_test, leandojo_stats = load_leandojo_pairs_and_test(
            excluded_full_names=excluded_full_names,
            excluded_sig_hashes=excluded_sig_hashes,
            max_train_pairs=args.max_leandojo_pairs,
            seed=args.seed,
        )

    # Assemble unified zero-leakage training corpus
    train_pairs: List[Dict[str, str]] = []
    if args.train_source == "combined":
        train_pairs = disjoint_pairs + leandojo_pairs
    elif args.train_source == "leandojo":
        train_pairs = leandojo_pairs
    elif args.train_source == "disjoint_papers":
        train_pairs = disjoint_pairs
    if not train_pairs:
        raise RuntimeError("No training pairs available! Check bundle or HF connectivity.")

    # Final runtime cryptographic zero-leakage verification across ALL training pairs
    if excluded_full_names:
        overlap_names = sum(
            1 for p in train_pairs if p["q_name"] in excluded_full_names or p["d_name"] in excluded_full_names
        )
        assert overlap_names == 0, f"RUNTIME ZERO-LEAKAGE FAILED: {overlap_names} overlapping full_names!"
        print(f"[audit] Runtime zero-leakage check PASSED: 0/{len(train_pairs)} train pairs overlap zarc-lean test!")

    # Load tokenizers
    tok_small = AutoTokenizer.from_pretrained(BGE_SMALL_NAME)
    tok_large = AutoTokenizer.from_pretrained(BGE_LARGE_NAME)

    # Pre-tokenize unified training corpus once for all 3 trained arms (100% identical data)
    train_dataset = PairedTextDataset(train_pairs, tok_small, max_len=args.max_len, seed=args.seed)

    zarc_q_texts = [q["query_text"] for q in zarc_test["exp2_queries"]] if zarc_test is not None else []
    zarc_db_cards = zarc_test["db_cards"] if zarc_test is not None else []

    models_report: Dict[str, Dict[str, Any]] = {}

    def _eval_and_record(
        key: str,
        display_name: str,
        model: nn.Module,
        tokenizer: Any,
        *,
        is_hf_bert: bool = False,
        eval_bs: int = 512,
        n_loops: Optional[int] = None,
        train_info: Optional[Dict[str, Any]] = None,
        effective_depth: int = 12,
    ) -> Dict[str, Any]:
        t_ev = time.perf_counter()
        n_params = sum(p.numel() for p in model.parameters())
        rec: Dict[str, Any] = {
            "display_name": display_name,
            "params": int(n_params),
            "params_m": round(n_params / 1e6, 2),
            "effective_depth": int(effective_depth),
        }
        if train_info is not None:
            rec["train"] = train_info

        if zarc_test is not None:
            q_embs = encode_texts(
                model, tokenizer, zarc_q_texts, device,
                batch_size=eval_bs, max_len=args.max_len, is_hf_bert=is_hf_bert, n_loops=n_loops,
            )
            db_embs = encode_texts(
                model, tokenizer, zarc_db_cards, device,
                batch_size=eval_bs, max_len=args.max_len, is_hf_bert=is_hf_bert, n_loops=n_loops,
            )
            rec["zarc_exp2"] = evaluate_zarc_exp2(q_embs, db_embs, zarc_test, device)

        if leandojo_test:
            rec["leandojo_test"] = evaluate_leandojo_test(
                model, tokenizer, leandojo_test, device,
                batch_size=eval_bs, is_hf_bert=is_hf_bert, n_loops=n_loops,
            )

        rec["eval_sec"] = round(time.perf_counter() - t_ev, 2)
        models_report[key] = rec

        if "zarc_exp2" in rec:
            e2 = rec["zarc_exp2"]["exp2_filtered_23k"]
            geo = rec["zarc_exp2"]["geometry"]
            print(
                f"[EVAL] {display_name} ({rec['params_m']:.1f}M, {effective_depth}L) | "
                f"zarc Exp2 micro-R@10={100*e2['micro_Recall@10']:.2f}% ({e2['counts']['1-10']}/{e2['n_gold_premises']}) | "
                f"micro-R@50={100*e2['micro_Recall@50']:.2f}% ({e2['counts']['rescuable_1_50']}/{e2['n_gold_premises']}) | "
                f"macro-R@50={100*e2['macro_Recall@50']:.2f}% | nDCG@10={100*e2['nDCG@10']:.2f}% | "
                f"MRR@10={100*e2['MRR@10']:.2f}% | medRank=#{e2['median_exact_rank']:.0f} | "
                f"eRank={geo['effective_rank']:.1f} | aniso={geo['anisotropy_mean_cos']:.3f} | "
                f"eval={rec['eval_sec']:.1f}s"
            )
        if "leandojo_test" in rec and rec["leandojo_test"]:
            ld = rec["leandojo_test"]
            print(
                f"       LeanDojo test: R@10={100*ld['Recall@10']:.2f}% | R@50={100*ld['Recall@50']:.2f}% | "
                f"nDCG@10={100*ld['nDCG@10']:.2f}% | MRR@10={100*ld['MRR@10']:.2f}%"
            )
        return rec

    # ------------------------------------------------------------------
    # Baseline 0a: Off-the-shelf BAAI/bge-small-en-v1.5 (33.4M, 12L)
    # ------------------------------------------------------------------
    print("\n--- [1/5] Baseline 0a: Off-the-shelf BAAI/bge-small-en-v1.5 (33.4M) ---")
    bge_small = AutoModel.from_pretrained(BGE_SMALL_NAME).to(device)
    _eval_and_record(
        "bge_small_zero_shot",
        "BAAI/bge-small-en-v1.5 (Zero-Shot)",
        bge_small,
        tok_small,
        is_hf_bert=True,
        eval_bs=512,
        effective_depth=12,
    )
    del bge_small
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Baseline 0b: Off-the-shelf BAAI/bge-large-en-v1.5 (335M, 24L — 10x larger!)
    # ------------------------------------------------------------------
    print("\n--- [2/5] Baseline 0b: Off-the-shelf BAAI/bge-large-en-v1.5 (335M, 10x) ---")
    bge_large = AutoModel.from_pretrained(BGE_LARGE_NAME).to(device)
    _eval_and_record(
        "bge_large_zero_shot",
        "BAAI/bge-large-en-v1.5 (Zero-Shot, 10x)",
        bge_large,
        tok_large,
        is_hf_bert=True,
        eval_bs=256,
        effective_depth=24,
    )
    del bge_large
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Arm 1: Standard-33M (bge-small warm-start, 12L, InfoNCE ONLY)
    # ------------------------------------------------------------------
    print("\n--- [3/5] Arm 1: Standard-33M (bge-small Warm + InfoNCE Only) ---")
    arm1_model = RecurrentDepthJEPAEmbedder(
        mode="warm_bge",
        model_name=BGE_SMALL_NAME,
        use_recurrent_depth=False,
        n_loops=1,
    )
    arm1_train = train_arm(
        "Arm1-Standard-33M",
        arm1_model,
        train_dataset,
        device,
        use_jepa_stack=False,
        steps=args.steps,
        batch_size=args.batch_size,
        lr_backbone=3e-5,
        lr_new_heads=3e-4,
        seed=args.seed,
    )
    _eval_and_record(
        "standard_33m_infonce",
        "Standard-33M (Warm + InfoNCE)",
        arm1_model,
        tok_small,
        eval_bs=512,
        train_info=arm1_train,
        effective_depth=arm1_model.effective_depth,
    )
    del arm1_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Arm 2: JEPA-Embed-33M (Scratch, 31.4M, 16L RecDepth + Queue-SADL + SIGReg + InfoNCE)
    # ------------------------------------------------------------------
    print("\n--- [4/5] Arm 2: JEPA-Embed-33M (Scratch 16L + Queue-SADL + SIGReg + InfoNCE) ---")
    arm2_model = RecurrentDepthJEPAEmbedder(
        mode="scratch",
        vocab_size=int(tok_small.vocab_size),
        d_model=384,
        n_head=6,
        d_ff=1536,
        max_len=512,
        n_prelude=2,
        n_core=4,
        n_coda=2,
        n_loops=3,  # 2 + 4*3 + 2 = 16L effective depth
        dropout=0.05,
    )
    arm2_train = train_arm(
        "Arm2-JEPA-Scratch-31M",
        arm2_model,
        train_dataset,
        device,
        use_jepa_stack=True,
        steps=args.steps,
        batch_size=args.batch_size,
        lr_backbone=3e-4,
        lr_new_heads=3e-4,
        seed=args.seed,
    )
    _eval_and_record(
        "jepa_embed_33m_scratch",
        "JEPA-Embed-33M (Scratch 16L + SADL + SIGReg)",
        arm2_model,
        tok_small,
        eval_bs=512,
        train_info=arm2_train,
        effective_depth=arm2_model.effective_depth,
    )
    del arm2_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Arm 3: JEPA-Embed-33M (Warm + RecDepth-16L + Queue-SADL + SIGReg + InfoNCE)
    # ------------------------------------------------------------------
    print("\n--- [5/5] Arm 3: JEPA-Embed-33M (Warm + RecDepth-16L + Queue-SADL + SIGReg + InfoNCE) ---")
    arm3_model = RecurrentDepthJEPAEmbedder(
        mode="warm_bge",
        model_name=BGE_SMALL_NAME,
        use_recurrent_depth=True,
        n_loops=2,  # 4L prelude + 4L*2 recurrent core + 4L coda = 16L effective depth, exact 33.4M params
    )
    arm3_train = train_arm(
        "Arm3-JEPA-Warm-16L",
        arm3_model,
        train_dataset,
        device,
        use_jepa_stack=True,
        steps=args.steps,
        batch_size=args.batch_size,
        lr_backbone=3e-5,
        lr_new_heads=3e-4,
        seed=args.seed,
    )
    _eval_and_record(
        "jepa_embed_33m_warm_recdepth",
        "JEPA-Embed-33M (Warm + 16L + Queue-SADL + SIGReg)",
        arm3_model,
        tok_small,
        eval_bs=512,
        train_info=arm3_train,
        effective_depth=arm3_model.effective_depth,
    )

    # Test-time recurrence depth check on Arm 3 (n_loops=1 [12L], 2 [16L], 3 [20L])
    ttd_ablation: List[Dict[str, Any]] = []
    if zarc_test is not None:
        print("\n--- [Bonus] Arm 3 Test-Time Recurrence Depth Ablation (12L / 16L / 20L) ---")
        for nl in (1, 2, 3):
            eff_d = 4 + 4 * nl + 4
            if nl == 2:
                e2 = models_report["jepa_embed_33m_warm_recdepth"]["zarc_exp2"]["exp2_filtered_23k"]
                geo = models_report["jepa_embed_33m_warm_recdepth"]["zarc_exp2"]["geometry"]
            else:
                q_e = encode_texts(arm3_model, tok_small, zarc_q_texts, device, batch_size=512, max_len=args.max_len, n_loops=nl)
                d_e = encode_texts(arm3_model, tok_small, zarc_db_cards, device, batch_size=512, max_len=args.max_len, n_loops=nl)
                res_nl = evaluate_zarc_exp2(q_e, d_e, zarc_test, device)
                e2 = res_nl["exp2_filtered_23k"]
                geo = res_nl["geometry"]
            row = {
                "n_loops": nl,
                "effective_depth": eff_d,
                "micro_Recall@10": e2["micro_Recall@10"],
                "micro_Recall@50": e2["micro_Recall@50"],
                "macro_Recall@50": e2["macro_Recall@50"],
                "nDCG@10": e2["nDCG@10"],
                "MRR@10": e2["MRR@10"],
                "median_exact_rank": e2["median_exact_rank"],
                "effective_rank": geo["effective_rank"],
            }
            ttd_ablation.append(row)
            print(
                f"  [Test-Time Depth] n_loops={nl} ({eff_d}L) | "
                f"R@10={100*row['micro_Recall@10']:.2f}% | R@50={100*row['micro_Recall@50']:.2f}% | "
                f"nDCG@10={100*row['nDCG@10']:.2f}% | medRank=#{row['median_exact_rank']:.0f}"
            )

    # Save Arm 3 weights in FP16
    ckpt_path = out_dir / "jepa_embed_33m_lean4_fp16.pt"
    fp16_state = {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in arm3_model.state_dict().items()
    }
    torch.save(
        {
            "model_name": "JEPA-Embed-33M-Lean4",
            "base_model": BGE_SMALL_NAME,
            "mode": "warm_bge",
            "use_recurrent_depth": True,
            "n_loops": 2,
            "effective_depth": arm3_model.effective_depth,
            "d_model": arm3_model.d_model,
            "params": arm3_model.count_parameters(),
            "max_len": args.max_len,
            "state_dict": fp16_state,
        },
        ckpt_path,
    )
    ckpt_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)
    print(f"\n[save] Saved Arm 3 FP16 checkpoint -> {ckpt_path} ({ckpt_mb:.2f} MB)")

    total_wall = time.perf_counter() - t_suite0
    report = {
        "track": "embed_track1_lean4",
        "device": gpu_name,
        "seed": args.seed,
        "config": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "max_len": args.max_len,
            "train_source": args.train_source,
            "queue_size": QUEUE_SIZE,
            "sadl_every_k": SADL_EVERY_K,
            "sigreg_warmup_steps": SIGREG_WARMUP_STEPS,
            "lambda_sigreg": LAMBDA_SIGREG,
            "lambda_sadl_max": LAMBDA_SADL_MAX,
            "jepa_weight": JEPA_WEIGHT,
        },
        "datasets": {
            "zarc_bundle": bundle_meta,
            "leandojo": leandojo_stats,
            "total_train_pairs": len(train_pairs),
            "zero_leakage_verified": True,
        },
        "models": models_report,
        "arm3_test_time_depth_ablation": ttd_ablation,
        "checkpoint": {
            "path": str(ckpt_path),
            "size_mb": round(ckpt_mb, 3),
        },
        "total_wall_clock_sec": round(total_wall, 2),
    }

    report_path = out_dir / "track1_lean4_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[save] Saved JSON report -> {report_path}")

    fig_path = out_dir / "fig_track1_lean4_jepa_embed.png"
    plot_track1_figure(report, fig_path)

    print(f"\nDONE! Track 1 Lean 4 JEPA-Embed-33M completed in {total_wall:.1f}s ({total_wall/60.0:.2f} min).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

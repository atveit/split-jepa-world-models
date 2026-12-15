#!/usr/bin/env python3
"""Track 3: Official xlangai/BRIGHT Zero-Shot Reasoning-Intensive Retrieval Benchmark.

5-Model Apples-to-Apples Showdown on 1x GPU (BF16, B=128, ~10-14 min):
  - Baseline 0a: Off-the-shelf `BAAI/bge-small-en-v1.5` (33.4M, 12L)
  - Baseline 0b: Off-the-shelf `BAAI/bge-large-en-v1.5` (335.1M, 24L — 10x larger!)
  - Arm 1: `Standard-33M` (bge-small warm-start, symmetric InfoNCE only, identical non-BRIGHT data & steps)
  - Arm 2: `JEPA-Embed-33M (Scratch)` (31.4M, Recurrent-Depth 16L + Queue-SADL + SIGReg + InfoNCE + Multi-View JEPA)
  - Arm 3: `JEPA-Embed-33M (Warm + RecDepth-16L)` (33.4M, bge-small warm-start + zero-init gated RecDepth-16L
            + Queue-SADL + SIGReg + InfoNCE + Multi-View Platonic JEPA)

100% Zero-Shot Non-BRIGHT Reasoning Training Corpus (verified live HF parquet schemas):
  1. `ise-uiuc/Magicoder-OSS-Instruct-75K` (problem <-> solution explanation <-> OSS seed snippet)
  2. `open-r1/OpenR1-Math-220k` (`default/train`, strictly excluding `aops_forum`/`amc_aime` sources!)
  3. `MatrixStudio/Codeforces-Python-Submissions` (`verdict == "OK"`, algorithm-tag sibling problems + Python code)
  4. `sentence-transformers/stackexchange-duplicates` (`post-post-pair/train`, deduplicated vs BRIGHT queries)

Official `xlangai/BRIGHT` Evaluation (4 slices: `leetcode`, `theoremqa_theorems`, `stackoverflow`, `aops`):
  - Exact official `excluded_ids` masking (ignoring `"N/A"` sentinel) before ranking
  - Exact `pytrec_eval`-equivalent `nDCG@10`, `Recall@10`, `Recall@50`, `MRR@10`
  - Official BRIGHT BGE query instructions (`configs/bge/{task}.json`)
  - Exact Roy-Vetterli `effective_rank`, `anisotropy_mean_cos`, and `margin_pos_minus_neg`

Outputs (`artifacts/embed_track3_bright/`):
  - `track3_bright_report.json`
  - `fig_track3_bright_jepa.png`
  - `arm3_jepa_embed_33m_warm_bright.pt`
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pathlib
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModel, AutoTokenizer

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for _p in (str(SRC_DIR), str(ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from split_jepa.jepa_embedder import (
    PlatonicJEPAPredictor,
    QueueSADLSIGReg,
    RecurrentDepthJEPAEmbedder,
    symmetric_infonce_loss,
)
from split_jepa.sadl_sigreg import effective_rank

# ---------------------------------------------------------------------------
# Constants & Official BRIGHT Configuration (verified from xlang-ai/BRIGHT)
# ---------------------------------------------------------------------------

OUT_DIR = ROOT_DIR / "artifacts" / "embed_track3_bright"
BGE_SMALL_ID = "BAAI/bge-small-en-v1.5"
BGE_LARGE_ID = "BAAI/bge-large-en-v1.5"

BRIGHT_SLICES: Tuple[str, ...] = (
    "theoremqa_theorems",
    "stackoverflow",
    "aops",
    "leetcode",
)

# Exact official query instructions from `xlang-ai/BRIGHT/main/configs/bge/*.json`
# and `add_instruct_concatenate(texts, task, instruction)` in `retrievers.py`.
BRIGHT_BGE_INSTRUCTIONS: Dict[str, str] = {
    "leetcode": "Represent this Coding problem for searching relevant examples: ",
    "theoremqa_theorems": "Represent this Math problem for searching relevant theorems: ",
    "stackoverflow": "Represent this stackoverflow post for searching relevant passages: ",
    "aops": "Represent this Math problem for searching relevant examples: ",
}

# Published BRIGHT leaderboard sanity reference (xlangai/BRIGHT official site, 12-task avg):
# bge-large-en-v1.5 (original queries): 13.7 nDCG@10 (short docs) / 14.8 (long docs).
BRIGHT_PUBLISHED_REF = {
    "bge_large_12task_short_ndcg10_pct": 13.7,
    "bge_large_12task_long_ndcg10_pct": 14.8,
}

# Excluded OpenR1-Math sources to guarantee zero overlap with BRIGHT AoPS / AMC / AIME / MATH
OPENR1_BLOCKED_SOURCES: Set[str] = {
    "aops_forum",
    "amc_aime",
    "aops",
    "math",
    "hendrycks_math",
    "theoremqa",
}


# ---------------------------------------------------------------------------
# Utilities: Reproducibility, Text Normalization, Zero-Leakage Fingerprinting
# ---------------------------------------------------------------------------


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


_WS_NONALNUM = re.compile(r"[^a-z0-9]+")


def _normalize_for_hash(text: str) -> str:
    return _WS_NONALNUM.sub(" ", text.lower()).strip()


def _text_fingerprints(text: str) -> Tuple[str, str]:
    norm = _normalize_for_hash(text)
    full_h = hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()
    prefix_h = hashlib.sha256(norm[:120].encode("utf-8", errors="ignore")).hexdigest()
    return full_h, prefix_h


def _truncate_chars(text: str, max_chars: int = 2400) -> str:
    if not text:
        return ""
    text = text.strip()
    return text[:max_chars] if len(text) > max_chars else text


def _extract_first_sentences(text: str, max_chars: int = 380) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars]
    last_dot = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    if last_dot > max_chars // 2:
        return cut[: last_dot + 1]
    return cut


# ---------------------------------------------------------------------------
# 1. Exact Official BRIGHT Loader & Evaluator (with excluded_ids masking)
# ---------------------------------------------------------------------------


@dataclass
class BrightSliceExamples:
    slice_name: str
    query_ids: List[str]
    raw_queries: List[str]
    instructed_queries: List[str]
    gold_ids: List[List[str]]
    excluded_ids: List[List[str]]


def load_bright_examples(slices: Sequence[str]) -> Dict[str, BrightSliceExamples]:
    """Load official `xlangai/BRIGHT` `examples` for all target slices (446 queries total)."""
    out: Dict[str, BrightSliceExamples] = {}
    for sp in slices:
        ds = load_dataset("xlangai/BRIGHT", "examples", split=sp)
        prefix = BRIGHT_BGE_INSTRUCTIONS[sp]
        q_ids: List[str] = []
        raw_qs: List[str] = []
        inst_qs: List[str] = []
        g_ids: List[List[str]] = []
        ex_ids: List[List[str]] = []
        for row in ds:
            qid = str(row["id"])
            q_text = str(row["query"])
            golds = [str(g) for g in row["gold_ids"] if str(g) != "N/A"]
            excls = [str(e) for e in row["excluded_ids"] if str(e) != "N/A"]
            overlap = set(golds).intersection(set(excls))
            if overlap:
                raise AssertionError(
                    f"BRIGHT slice {sp} qid={qid} has gold/excluded overlap: {overlap}"
                )
            q_ids.append(qid)
            raw_qs.append(q_text)
            inst_qs.append(prefix + q_text)
            g_ids.append(golds)
            ex_ids.append(excls)
        out[sp] = BrightSliceExamples(
            slice_name=sp,
            query_ids=q_ids,
            raw_queries=raw_qs,
            instructed_queries=inst_qs,
            gold_ids=g_ids,
            excluded_ids=ex_ids,
        )
        print(
            f"[BRIGHT examples] {sp:20s}: {len(q_ids):4d} queries | "
            f"avg gold={np.mean([len(g) for g in g_ids]):.2f} | "
            f"avg excluded={np.mean([len(e) for e in ex_ids]):.1f}"
        )
    return out


def build_bright_leakage_blocklist(
    bright_examples: Mapping[str, BrightSliceExamples],
) -> Set[str]:
    """Build normalized full & 120-char prefix SHA-256 hashes of all BRIGHT queries."""
    blocked: Set[str] = set()
    for ex in bright_examples.values():
        for q in ex.raw_queries:
            full_h, pref_h = _text_fingerprints(q)
            blocked.add(full_h)
            blocked.add(pref_h)
    return blocked


@torch.no_grad()
def fast_effective_rank(U: torch.Tensor, eps: float = 1e-12) -> float:
    """Exact Roy-Vetterli Shannon effective rank (bit-identical to `sadl_sigreg.effective_rank`).

    Uses D x D covariance `eigvalsh` when N > 4*D so 413,932 x 1024 runs in ~2 ms and 4 MB
    instead of full SVD over 413K rows.
    """
    Uf = U.detach().float()
    N, D = Uf.shape
    if N < 2:
        return 1.0
    if N <= 4 * D:
        return effective_rank(Uf, eps=eps)
    mean = Uf.mean(dim=0, keepdim=True)
    # Accumulate centered covariance in chunks to keep peak GPU RAM tiny
    cov = torch.zeros(D, D, device=Uf.device, dtype=torch.float32)
    chunk = 32768
    for i in range(0, N, chunk):
        c = Uf[i : i + chunk] - mean
        cov.add_(c.T @ c)
    cov.div_(float(N))
    cov = 0.5 * (cov + cov.T)
    eigvals = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    total = eigvals.sum().clamp_min(eps)
    p = (eigvals / total).clamp_min(eps)
    entropy = -(p * torch.log(p)).sum()
    return float(torch.exp(entropy).item())


@torch.no_grad()
def evaluate_bright_slice_exact(
    q_embs: torch.Tensor,
    doc_embs: torch.Tensor,
    doc_ids: Sequence[str],
    examples: BrightSliceExamples,
    device: torch.device,
    chunk_size: int = 128,
    num_anisotropy_pairs: int = 1000,
    hard_neg_k: int = 50,
    seed: int = 42,
) -> Dict[str, float]:
    """Exact official BRIGHT retrieval evaluator with `excluded_ids` masking.

    Matches `xlang-ai/BRIGHT/main/retrievers.py` (`get_scores` + `pytrec_eval`
    `ndcg_cut_10`, `recall_10`, `recall_50`, `recip_rank`) to machine precision:
    - Binary relevance `1.0` for every `gid` in `gold_ids`
    - Masks every `did` in `excluded_ids[qid]` (ignoring `"N/A"`) to `-inf` BEFORE top-k
    - Computes exact `nDCG@10`, `Recall@10`, `Recall@50`, `MRR@10`,
      `effective_rank`, `anisotropy_mean_cos`, and `margin_pos_minus_neg`.
    """
    doc_id_to_idx: Dict[str, int] = {str(did): idx for idx, did in enumerate(doc_ids)}
    Q = len(examples.query_ids)
    M = len(doc_ids)

    q_norm = F.normalize(q_embs.to(device=device, dtype=torch.float32), p=2, dim=-1)
    # Keep doc_embs on device in FP16/BF16 if large, cast chunks or matmul cleanly in FP32
    d_norm = F.normalize(doc_embs.to(device=device, dtype=torch.float32), p=2, dim=-1)

    k_ndcg = min(10, M)
    k_top = min(50, M)
    k_neg = min(hard_neg_k, M)
    discounts = 1.0 / np.log2(np.arange(2, k_ndcg + 2, dtype=np.float64))

    ndcg10_sum = 0.0
    mrr10_sum = 0.0
    rec10_sum = 0.0
    rec50_sum = 0.0
    margin_sum = 0.0
    margin_count = 0
    eval_queries = 0
    total_masked = 0

    for start in range(0, Q, chunk_size):
        end = min(start + chunk_size, Q)
        scores = q_norm[start:end] @ d_norm.T  # [B_q, M] FP32 exact cosine

        # 1. Apply EXACT official BRIGHT `excluded_ids` mask BEFORE ranking!
        for local_i, q_idx in enumerate(range(start, end)):
            ex_indices = [
                doc_id_to_idx[did]
                for did in set(examples.excluded_ids[q_idx])
                if did in doc_id_to_idx
            ]
            if ex_indices:
                idx_t = torch.tensor(ex_indices, device=device, dtype=torch.long)
                scores[local_i, idx_t] = float("-inf")
                total_masked += len(ex_indices)

        # 2. Exact top-50 over non-excluded documents
        top_idx = torch.topk(scores, k=k_top, dim=-1, largest=True, sorted=True).indices.cpu().numpy()

        # 3. Exact positive cosine vs top-50 hard-negative cosine (excluding gold + excluded)
        pos_means: List[Optional[float]] = []
        for local_i, q_idx in enumerate(range(start, end)):
            gold_set = {
                doc_id_to_idx[gid]
                for gid in examples.gold_ids[q_idx]
                if gid in doc_id_to_idx
            }
            if not gold_set:
                pos_means.append(None)
                continue
            pos_t = torch.tensor(sorted(gold_set), device=device, dtype=torch.long)
            pos_means.append(float(scores[local_i, pos_t].mean().item()))
            scores[local_i, pos_t] = float("-inf")

        neg_top = (
            torch.topk(scores, k=k_neg, dim=-1, largest=True, sorted=False).values.cpu().numpy()
            if k_neg > 0
            else None
        )

        # 4. Compute exact pytrec_eval metrics per query
        for local_i, q_idx in enumerate(range(start, end)):
            # Unique gold doc IDs (matching `ground_truth[qid][gid] = 1` in official BRIGHT run.py)
            gold_set_all = set(examples.gold_ids[q_idx])
            if not gold_set_all:
                continue
            eval_queries += 1
            gold_idx_set = {doc_id_to_idx[g] for g in gold_set_all if g in doc_id_to_idx}
            num_rel = len(gold_set_all)

            ranked = top_idx[local_i]

            # nDCG@10 (binary relevance: linear gain == 2^rel - 1)
            gains = np.array(
                [1.0 if int(d_i) in gold_idx_set else 0.0 for d_i in ranked[:k_ndcg]],
                dtype=np.float64,
            )
            dcg = float(np.dot(gains, discounts[: len(gains)]))
            ideal_n = min(num_rel, k_ndcg)
            idcg = float(discounts[:ideal_n].sum())
            ndcg10_sum += (dcg / idcg) if idcg > 0.0 else 0.0

            # MRR@10
            rr = 0.0
            for rank_0, d_i in enumerate(ranked[:k_ndcg]):
                if int(d_i) in gold_idx_set:
                    rr = 1.0 / float(rank_0 + 1)
                    break
            mrr10_sum += rr

            # Recall@10 and Recall@50
            hits10 = sum(1 for d_i in ranked[: min(10, k_top)] if int(d_i) in gold_idx_set)
            hits50 = sum(1 for d_i in ranked[:k_top] if int(d_i) in gold_idx_set)
            rec10_sum += float(hits10) / float(num_rel)
            rec50_sum += float(hits50) / float(num_rel)

            p_mean = pos_means[local_i]
            if p_mean is not None and neg_top is not None:
                neg_row = neg_top[local_i]
                finite_neg = neg_row[np.isfinite(neg_row)]
                if finite_neg.size > 0:
                    margin_sum += p_mean - float(finite_neg.mean())
                    margin_count += 1

    denom = float(max(eval_queries, 1))
    erank = fast_effective_rank(d_norm)

    if M >= 2 and num_anisotropy_pairs > 0:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        idx_a = torch.randint(0, M, (num_anisotropy_pairs,), generator=gen)
        offset = torch.randint(1, M, (num_anisotropy_pairs,), generator=gen)
        idx_b = (idx_a + offset) % M
        aniso = float((d_norm[idx_a.to(device)] * d_norm[idx_b.to(device)]).sum(dim=-1).mean().item())
    else:
        aniso = 0.0

    ndcg10 = ndcg10_sum / denom
    rec10 = rec10_sum / denom
    rec50 = rec50_sum / denom
    mrr10 = mrr10_sum / denom
    margin = (margin_sum / float(margin_count)) if margin_count > 0 else 0.0

    return {
        "nDCG@10": round(ndcg10, 5),
        "nDCG@10_pct": round(100.0 * ndcg10, 2),
        "Recall@10": round(rec10, 5),
        "Recall@50": round(rec50, 5),
        "MRR@10": round(mrr10, 5),
        "effective_rank": round(erank, 2),
        "anisotropy_mean_cos": round(aniso, 5),
        "margin_pos_minus_neg": round(margin, 5),
        "num_queries": eval_queries,
        "num_docs": M,
        "total_excluded_masked": total_masked,
    }


# ---------------------------------------------------------------------------
# 2. Clean 100% Non-BRIGHT Multi-Hop Reasoning Training Corpus
# ---------------------------------------------------------------------------


@dataclass
class ReasoningTriple:
    """Multi-hop Platonic JEPA triple: (problem_view, reasoning_bridge_view, target_doc_view)."""

    view_q: str
    view_r: str
    view_d: str
    source: str


def _is_leaked(texts: Sequence[str], blocklist: Set[str]) -> bool:
    for t in texts:
        full_h, pref_h = _text_fingerprints(t)
        if full_h in blocklist or pref_h in blocklist:
            return True
    return False


def build_non_bright_reasoning_triples(
    blocklist: Set[str],
    per_source: int = 5000,
    seed: int = 42,
) -> Tuple[List[ReasoningTriple], Dict[str, Any]]:
    """Stream 4 verified, un-gated, 100% non-BRIGHT reasoning datasets and construct
    multi-hop Platonic JEPA triples `(problem <-> reasoning/concept <-> code/proof/sibling)`.
    """
    rng = random.Random(seed)
    triples: List[ReasoningTriple] = []
    audit: Dict[str, Any] = {
        "per_source_target": per_source,
        "zero_leakage_dropped": 0,
        "openr1_blocked_sources_skipped": 0,
        "sources": {},
    }

    # --- Source 1: ise-uiuc/Magicoder-OSS-Instruct-75K ---
    # Columns verified: ['lang', 'raw_index', 'index', 'seed', 'openai_fingerprint', 'problem', 'solution']
    t0 = time.time()
    mg_items: List[ReasoningTriple] = []
    ds_mg = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=True)
    for idx, row in enumerate(ds_mg):
        prob = _truncate_chars(str(row.get("problem") or ""), 1600)
        sol = _truncate_chars(str(row.get("solution") or ""), 1800)
        seed_code = _truncate_chars(str(row.get("seed") or ""), 1600)
        lang = str(row.get("lang") or "code")
        if len(prob) < 40 or len(sol) < 40 or len(seed_code) < 30:
            continue
        if _is_leaked((prob, sol, seed_code), blocklist):
            audit["zero_leakage_dropped"] += 1
            continue
        q_txt = BRIGHT_BGE_INSTRUCTIONS["leetcode"] + prob
        # Alternate target between real OSS seed snippet (non-lexical algorithmic analogy!)
        # and full algorithmic solution so retrieval bridges both directions.
        if idx % 2 == 0:
            r_txt = f"Language: {lang}. Algorithmic explanation and solution:\n{sol}"
            d_txt = seed_code
        else:
            r_txt = f"Language: {lang}. Related open-source implementation:\n{seed_code}"
            d_txt = sol
        mg_items.append(ReasoningTriple(q_txt, r_txt, d_txt, "magicoder_oss_75k"))
        if len(mg_items) >= per_source:
            break
    triples.extend(mg_items)
    audit["sources"]["ise-uiuc/Magicoder-OSS-Instruct-75K"] = {
        "count": len(mg_items),
        "load_sec": round(time.time() - t0, 2),
        "columns_used": ["problem", "solution", "seed", "lang"],
    }
    print(f"[Data 1/4] Magicoder-OSS-75K: {len(mg_items)} triples ({time.time() - t0:.1f}s)")

    # --- Source 2: open-r1/OpenR1-Math-220k (STRICTLY excluding aops_forum / amc_aime!) ---
    # Columns verified: ['problem', 'solution', 'answer', 'problem_type', 'question_type', 'source', ...]
    t0 = time.time()
    or1_raw: List[Tuple[str, str, str]] = []
    ds_or1 = load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True)
    for row in ds_or1:
        src = str(row.get("source") or "").lower().strip()
        if any(bad in src for bad in OPENR1_BLOCKED_SOURCES):
            audit["openr1_blocked_sources_skipped"] += 1
            continue
        prob = _truncate_chars(str(row.get("problem") or ""), 1500)
        sol = _truncate_chars(str(row.get("solution") or ""), 1800)
        ptype = str(row.get("problem_type") or "Mathematics").strip()
        if len(prob) < 35 or len(sol) < 40:
            continue
        if _is_leaked((prob, sol), blocklist):
            audit["zero_leakage_dropped"] += 1
            continue
        or1_raw.append((prob, sol, ptype))
        if len(or1_raw) >= per_source:
            break

    # Group by `problem_type` so half of math triples pair problem -> proof/theorem solution
    # and half pair problem -> sibling problem+proof of the same mathematical category!
    by_ptype: Dict[str, List[int]] = defaultdict(list)
    for i, (_, _, pt) in enumerate(or1_raw):
        by_ptype[pt].append(i)

    or1_items: List[ReasoningTriple] = []
    for i, (prob, sol, pt) in enumerate(or1_raw):
        r_txt = f"Mathematical domain: {pt}.\nStep-by-step derivation and theorem usage:\n{sol}"
        if i % 2 == 0:
            q_txt = BRIGHT_BGE_INSTRUCTIONS["theoremqa_theorems"] + prob
            d_txt = sol
        else:
            q_txt = BRIGHT_BGE_INSTRUCTIONS["aops"] + prob
            pool = by_ptype[pt]
            if len(pool) >= 2:
                j = pool[(pool.index(i) + 1) % len(pool)] if len(pool) < 64 else rng.choice(pool)
                if j == i:
                    j = pool[0] if pool[0] != i else pool[1]
                sib_prob, sib_sol, _ = or1_raw[j]
                d_txt = _truncate_chars(f"{sib_prob}\n\nSolution:\n{sib_sol}", 1800)
            else:
                d_txt = sol
        or1_items.append(ReasoningTriple(q_txt, r_txt, d_txt, "openr1_math_clean"))
    triples.extend(or1_items)
    audit["sources"]["open-r1/OpenR1-Math-220k"] = {
        "count": len(or1_items),
        "load_sec": round(time.time() - t0, 2),
        "columns_used": ["problem", "solution", "problem_type", "source"],
        "excluded_sources": sorted(OPENR1_BLOCKED_SOURCES),
        "blocked_skipped": audit["openr1_blocked_sources_skipped"],
    }
    print(
        f"[Data 2/4] OpenR1-Math-220k (clean, non-AoPS/AMC): {len(or1_items)} triples "
        f"(skipped {audit['openr1_blocked_sources_skipped']} blocked-source rows, {time.time() - t0:.1f}s)"
    )

    # --- Source 3: MatrixStudio/Codeforces-Python-Submissions ---
    # Columns verified: ['contestId', 'index', 'name', 'tags', 'problem-description',
    #                    'input-specification', 'verdict', 'code', ...]
    t0 = time.time()
    cf_unique: Dict[Tuple[Any, Any], Tuple[str, Tuple[str, ...], str, str]] = {}
    ds_cf = load_dataset("MatrixStudio/Codeforces-Python-Submissions", split="train", streaming=True)
    scanned_cf = 0
    # Scan up to ~45,000 submissions to harvest up to `per_source` distinct accepted Codeforces problems
    max_scan_cf = max(per_source * 10, 12000)
    for row in ds_cf:
        scanned_cf += 1
        if str(row.get("verdict") or "") != "OK":
            if scanned_cf >= max_scan_cf:
                break
            continue
        key = (row.get("contestId"), row.get("index"))
        if key in cf_unique:
            if scanned_cf >= max_scan_cf:
                break
            continue
        desc = _truncate_chars(str(row.get("problem-description") or ""), 1500)
        code = _truncate_chars(str(row.get("code") or ""), 1600)
        name = str(row.get("name") or "").strip()
        tags_raw = row.get("tags") or []
        tags = tuple(sorted(str(t).strip().lower() for t in tags_raw if str(t).strip()))
        in_spec = _truncate_chars(str(row.get("input-specification") or ""), 400)
        if len(desc) < 40 or len(code) < 30 or not tags:
            if scanned_cf >= max_scan_cf:
                break
            continue
        full_prob = f"{name}\n{desc}".strip()
        if _is_leaked((full_prob, code), blocklist):
            audit["zero_leakage_dropped"] += 1
            if scanned_cf >= max_scan_cf:
                break
            continue
        cf_unique[key] = (full_prob, tags, in_spec, code)
        if len(cf_unique) >= per_source or scanned_cf >= max_scan_cf:
            break

    cf_list = list(cf_unique.values())
    by_tag: Dict[str, List[int]] = defaultdict(list)
    for i, (_, tags, _, _) in enumerate(cf_list):
        # Prefer informative algorithmic tags over generic 'implementation'
        non_impl = [t for t in tags if t != "implementation"]
        primary = non_impl[0] if non_impl else tags[0]
        by_tag[primary].append(i)

    cf_items: List[ReasoningTriple] = []
    for i, (prob, tags, in_spec, code) in enumerate(cf_list):
        tag_str = ", ".join(tags)
        q_txt = BRIGHT_BGE_INSTRUCTIONS["leetcode"] + prob
        r_txt = f"Algorithmic techniques: {tag_str}.\nInput specification: {in_spec}\nPython solution:\n{code}"
        non_impl = [t for t in tags if t != "implementation"]
        primary = non_impl[0] if non_impl else tags[0]
        pool = by_tag[primary]
        if i % 2 == 0 and len(pool) >= 2:
            # Cross-problem algorithmic sibling (zero surface overlap, shared algorithm!)
            j = rng.choice(pool)
            if j == i:
                j = pool[0] if pool[0] != i else pool[1]
            sib_prob, sib_tags, _, sib_code = cf_list[j]
            d_txt = _truncate_chars(f"{sib_prob}\n\nPython solution:\n{sib_code}", 1800)
        else:
            d_txt = code
        cf_items.append(ReasoningTriple(q_txt, r_txt, d_txt, "codeforces_py_ok"))
    triples.extend(cf_items)
    audit["sources"]["MatrixStudio/Codeforces-Python-Submissions"] = {
        "count": len(cf_items),
        "scanned_rows": scanned_cf,
        "load_sec": round(time.time() - t0, 2),
        "columns_used": [
            "contestId",
            "index",
            "name",
            "tags",
            "problem-description",
            "input-specification",
            "verdict",
            "code",
        ],
    }
    print(
        f"[Data 3/4] Codeforces-Python (OK, tag-siblings): {len(cf_items)} unique problems "
        f"(scanned {scanned_cf}, {time.time() - t0:.1f}s)"
    )

    # --- Source 4: sentence-transformers/stackexchange-duplicates (post-post-pair) ---
    # Columns verified: ['post1', 'post2']
    t0 = time.time()
    se_items: List[ReasoningTriple] = []
    ds_se = load_dataset(
        "sentence-transformers/stackexchange-duplicates",
        "post-post-pair",
        split="train",
        streaming=True,
    )
    for row in ds_se:
        p1 = _truncate_chars(str(row.get("post1") or ""), 1500)
        p2 = _truncate_chars(str(row.get("post2") or ""), 1500)
        if len(p1) < 40 or len(p2) < 40:
            continue
        if _is_leaked((p1, p2), blocklist):
            audit["zero_leakage_dropped"] += 1
            continue
        q_txt = BRIGHT_BGE_INSTRUCTIONS["stackoverflow"] + p1
        r_txt = (
            f"Technical equivalence summary:\n"
            f"Question A: {_extract_first_sentences(p1, 340)}\n"
            f"Question B: {_extract_first_sentences(p2, 340)}"
        )
        d_txt = p2
        se_items.append(ReasoningTriple(q_txt, r_txt, d_txt, "stackexchange_duplicates"))
        if len(se_items) >= per_source:
            break
    triples.extend(se_items)
    audit["sources"]["sentence-transformers/stackexchange-duplicates"] = {
        "count": len(se_items),
        "load_sec": round(time.time() - t0, 2),
        "config": "post-post-pair",
        "columns_used": ["post1", "post2"],
    }
    print(f"[Data 4/4] StackExchange-Duplicates: {len(se_items)} triples ({time.time() - t0:.1f}s)")

    rng.shuffle(triples)
    audit["total_triples"] = len(triples)
    print(
        f"[Data Total] {len(triples):,} clean non-BRIGHT reasoning triples ready | "
        f"zero-leakage dropped={audit['zero_leakage_dropped']}"
    )
    return triples, audit


# ---------------------------------------------------------------------------
# 3. Fast Pre-Tokenized Triple Store & Dynamic Padding Collation
# ---------------------------------------------------------------------------


class PreTokenizedTriples:
    """Pre-tokenizes `(view_q, view_r, view_d)` ONCE using the fast Rust WordPiece tokenizer."""

    def __init__(
        self,
        triples: Sequence[ReasoningTriple],
        tokenizer: Any,
        max_len_qd: int = 256,
        max_len_r: int = 192,
    ) -> None:
        t0 = time.time()
        self.pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        n = len(triples)
        self.q_ids: List[List[int]] = []
        self.r_ids: List[List[int]] = []
        self.d_ids: List[List[int]] = []

        chunk = 2048
        for i in range(0, n, chunk):
            sub = triples[i : i + chunk]
            q_enc = tokenizer(
                [t.view_q for t in sub],
                add_special_tokens=True,
                truncation=True,
                max_length=max_len_qd,
                padding=False,
            )["input_ids"]
            r_enc = tokenizer(
                [t.view_r for t in sub],
                add_special_tokens=True,
                truncation=True,
                max_length=max_len_r,
                padding=False,
            )["input_ids"]
            d_enc = tokenizer(
                [t.view_d for t in sub],
                add_special_tokens=True,
                truncation=True,
                max_length=max_len_qd,
                padding=False,
            )["input_ids"]
            self.q_ids.extend(q_enc)
            self.r_ids.extend(r_enc)
            self.d_ids.extend(d_enc)
        print(f"[Tokenize Train] Pre-tokenized {n:,} triples (3 views) in {time.time() - t0:.1f}s")

    def __len__(self) -> int:
        return len(self.q_ids)

    def _pad_batch(
        self, seqs: List[List[int]], device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = len(seqs)
        max_l = max(len(s) for s in seqs)
        # Round up to multiple of 8 for Tensor Core efficiency
        max_l = ((max_l + 7) // 8) * 8
        ids = torch.full((B, max_l), self.pad_id, dtype=torch.long)
        mask = torch.zeros((B, max_l), dtype=torch.long)
        for i, s in enumerate(seqs):
            l = len(s)
            ids[i, :l] = torch.tensor(s, dtype=torch.long)
            mask[i, :l] = 1
        return ids.to(device, non_blocking=True), mask.to(device, non_blocking=True)

    def sample_batch(
        self, indices: Sequence[int], device: torch.device, include_r: bool
    ) -> Dict[str, torch.Tensor]:
        q_in, q_m = self._pad_batch([self.q_ids[i] for i in indices], device)
        d_in, d_m = self._pad_batch([self.d_ids[i] for i in indices], device)
        batch = {"q_ids": q_in, "q_mask": q_m, "d_ids": d_in, "d_mask": d_m}
        if include_r:
            r_in, r_m = self._pad_batch([self.r_ids[i] for i in indices], device)
            batch["r_ids"] = r_in
            batch["r_mask"] = r_m
        return batch


# ---------------------------------------------------------------------------
# 4. Unified Training Routine (Arms 1, 2, 3 — Identical Data, Batch Size & Steps)
# ---------------------------------------------------------------------------


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))
    prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    prog = min(max(prog, 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def train_arm(
    arm_name: str,
    model: RecurrentDepthJEPAEmbedder,
    tok_data: PreTokenizedTriples,
    *,
    device: torch.device,
    use_jepa: bool,
    steps: int,
    batch_size: int,
    base_lr: float,
    head_lr_mult: float = 5.0,
    weight_decay: float = 0.01,
    logit_scale: float = 20.0,
    w_jepa: float = 0.20,
    w_sigreg: float = 0.015,
    w_sadl: float = 0.20,
    sadl_warmup_steps: int = 60,
    jepa_warmup_steps: int = 80,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Optional[PlatonicJEPAPredictor]]:
    """Train Arm 1 (InfoNCE only), Arm 2 (Scratch JEPA), or Arm 3 (Warm RecDepth-16L JEPA)."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    model = model.to(device).train()

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    jepa_pred: Optional[PlatonicJEPAPredictor] = None
    reg: Optional[QueueSADLSIGReg] = None
    if use_jepa:
        jepa_pred = PlatonicJEPAPredictor(d_model=model.d_model).to(device).train()
        reg = QueueSADLSIGReg(
            d_model=model.d_model,
            queue_size=2048,
            every_k=4,
        ).to(device).train()

    # Separate parameter groups so new recurrent gate/loop_emb & JEPA heads adapt cleanly
    backbone_decay, backbone_nodecay = [], []
    head_decay, head_nodecay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_new_rec = ("loop_gate" in name) or ("loop_emb" in name)
        no_wd = is_new_rec or name.endswith(".bias") or ("LayerNorm" in name) or ("ln_" in name)
        if is_new_rec and model.mode == "warm_bge":
            head_nodecay.append(p)
        elif no_wd:
            backbone_nodecay.append(p)
        else:
            backbone_decay.append(p)

    if jepa_pred is not None:
        for name, p in jepa_pred.named_parameters():
            if not p.requires_grad:
                continue
            if name.endswith(".bias") or "LayerNorm" in name:
                head_nodecay.append(p)
            else:
                head_decay.append(p)
    if reg is not None:
        for name, p in reg.named_parameters():
            if not p.requires_grad:
                continue
            if name.endswith(".bias") or "bn" in name or "norm" in name.lower():
                head_nodecay.append(p)
            else:
                head_decay.append(p)

    param_groups = [
        {"params": backbone_decay, "lr": base_lr, "weight_decay": weight_decay, "lr_mult": 1.0},
        {"params": backbone_nodecay, "lr": base_lr, "weight_decay": 0.0, "lr_mult": 1.0},
    ]
    if head_decay:
        param_groups.append(
            {
                "params": head_decay,
                "lr": base_lr * head_lr_mult,
                "weight_decay": weight_decay,
                "lr_mult": head_lr_mult,
            }
        )
    if head_nodecay:
        param_groups.append(
            {
                "params": head_nodecay,
                "lr": base_lr * head_lr_mult,
                "weight_decay": 0.0,
                "lr_mult": head_lr_mult,
            }
        )

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-6)
    warmup_steps = max(10, int(0.10 * steps))

    n_total = len(tok_data)
    perm = rng.permutation(n_total)
    cursor = 0

    history: List[Dict[str, float]] = []
    log_every = max(1, steps // 15)

    n_params = model.count_parameters()
    print(
        f"\n[Train {arm_name}] mode={model.mode} | eff_depth={model.effective_depth}L | "
        f"params={n_params:,} | use_jepa={use_jepa} | steps={steps} | B={batch_size} | lr={base_lr:.1e}"
    )

    for step in range(steps):
        if cursor + batch_size > n_total:
            perm = rng.permutation(n_total)
            cursor = 0
        batch_idx = perm[cursor : cursor + batch_size].tolist()
        cursor += batch_size

        lr_scale = _cosine_lr(step, steps, warmup_steps, min_ratio=0.1)
        for pg in optimizer.param_groups:
            pg["lr"] = base_lr * pg["lr_mult"] * lr_scale

        batch = tok_data.sample_batch(batch_idx, device=device, include_r=use_jepa)
        optimizer.zero_grad(set_to_none=True)

        log_now = (step == 0) or ((step + 1) % log_every == 0) or (step == steps - 1)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            h_q, z_q = model.forward_pre_norm(batch["q_ids"], batch["q_mask"])
            h_d, z_d = model.forward_pre_norm(batch["d_ids"], batch["d_mask"])
            if use_jepa:
                h_r, _ = model.forward_pre_norm(batch["r_ids"], batch["r_mask"])
            else:
                h_r = None

        # Symmetric InfoNCE + optional Multi-View Platonic JEPA & Queue-SADL+SIGReg (all FP32 inside)
        loss_nce = symmetric_infonce_loss(z_q, z_d, logit_scale=logit_scale)
        loss = loss_nce

        loss_jepa_val = 0.0
        loss_sadl_val = 0.0
        loss_sig_val = 0.0
        sadl_stats: Dict[str, float] = {}

        if use_jepa and jepa_pred is not None and reg is not None and h_r is not None:
            # Multi-hop Platonic JEPA: bridge (Problem -> Reasoning -> Target) + (Problem <-> Target)
            jepa_ramp = min(1.0, float(step + 1) / float(max(jepa_warmup_steps, 1)))
            l_qr = jepa_pred.compute_loss(h_q, h_r, symmetric=True)
            l_rd = jepa_pred.compute_loss(h_r, h_d, symmetric=True)
            l_qd = jepa_pred.compute_loss(h_q, h_d, symmetric=True)
            loss_jepa = (l_qr + l_rd + l_qd) / 3.0
            loss = loss + (w_jepa * jepa_ramp) * loss_jepa

            # Queue-SADL + Epps-Pulley SIGReg on raw pre-norm backbone states [H_q; H_d]
            h_pool = torch.cat([h_q, h_d], dim=0)
            loss_sadl, loss_sigreg, sadl_stats = reg(h_pool, step=step, log_stats=log_now)
            sadl_ramp = (
                0.0
                if step < sadl_warmup_steps
                else min(1.0, float(step - sadl_warmup_steps + 1) / float(max(sadl_warmup_steps, 1)))
            )
            loss = loss + w_sigreg * loss_sigreg + (w_sadl * sadl_ramp) * loss_sadl

            if log_now:
                loss_jepa_val = float(loss_jepa.detach().item())
                loss_sadl_val = float(loss_sadl.detach().item())
                loss_sig_val = float(loss_sigreg.detach().item())

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if jepa_pred is not None:
                torch.nn.utils.clip_grad_norm_(jepa_pred.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if jepa_pred is not None:
                torch.nn.utils.clip_grad_norm_(jepa_pred.parameters(), 1.0)
            optimizer.step()

        if log_now:
            rec_gate = (
                float(torch.tanh(model.loop_gate.detach()).abs().mean().item())
                if getattr(model, "loop_gate", None) is not None
                else 0.0
            )
            entry = {
                "step": int(step + 1),
                "loss_total": round(float(loss.detach().item()), 5),
                "loss_nce": round(float(loss_nce.detach().item()), 5),
                "loss_jepa": round(loss_jepa_val, 5),
                "loss_sadl": round(loss_sadl_val, 5),
                "loss_sigreg": round(loss_sig_val, 5),
                "rec_gate_abs_tanh": round(rec_gate, 5),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            if sadl_stats:
                for k in ("sadl_q", "sadl_k", "sadl_k_over_q", "queue_filled"):
                    if k in sadl_stats:
                        entry[k] = round(float(sadl_stats[k]), 4)
            history.append(entry)
            print(
                f"  [{arm_name}] step {step + 1:4d}/{steps} | "
                f"nce={entry['loss_nce']:.4f} | jepa={entry['loss_jepa']:.4f} | "
                f"sadl={entry['loss_sadl']:.4f} | sig={entry['loss_sigreg']:.4f} | "
                f"gate={rec_gate:.4f} | elapsed={time.time() - t0:.1f}s"
            )

    train_sec = round(time.time() - t0, 2)
    model.eval()
    if jepa_pred is not None:
        jepa_pred.eval()
    return {
        "arm_name": arm_name,
        "params": n_params,
        "effective_depth": model.effective_depth,
        "train_sec": train_sec,
        "steps": steps,
        "batch_size": batch_size,
        "base_lr": base_lr,
        "use_jepa": use_jepa,
        "final_loss_nce": history[-1]["loss_nce"] if history else 0.0,
        "final_rec_gate_abs_tanh": history[-1]["rec_gate_abs_tanh"] if history else 0.0,
        "history": history,
    }, jepa_pred


# ---------------------------------------------------------------------------
# 5. Fast Length-Sorted Shared-Tokenization BRIGHT Encoder
# ---------------------------------------------------------------------------


class HFOffTheShelfBGE(nn.Module):
    """Exact off-the-shelf BGE CLS-pooling + L2-normalization wrapper (matches SentenceTransformers)."""

    def __init__(self, model_id: str) -> None:
        super().__init__()
        self.model_id = model_id
        self.backbone = AutoModel.from_pretrained(model_id)
        self.d_model = int(self.backbone.config.hidden_size)
        self.effective_depth = int(self.backbone.config.num_hidden_layers)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        return F.normalize(cls, p=2, dim=-1)


def prepare_sorted_tokenized_batches(
    texts: Sequence[str],
    tokenizer: Any,
    batch_size: int,
    max_length: int = 512,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], np.ndarray]:
    """Sort `texts` by char length and pre-tokenize ONCE into compact int32/uint8 CPU batches.

    Shared across all 5 models (BAAI/bge-small-en-v1.5 and BAAI/bge-large-en-v1.5 share the
    exact same 30,522-token BERT WordPiece vocabulary, SHA256 `07eced375cec144d`).
    """
    n = len(texts)
    lengths = np.fromiter((len(t) for t in texts), dtype=np.int32, count=n)
    order = np.argsort(lengths, kind="mergesort")
    batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for start in range(0, n, batch_size):
        idxs = order[start : start + batch_size]
        batch_texts = [texts[int(i)] for i in idxs]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        batches.append(
            (
                enc["input_ids"].to(dtype=torch.int32),
                enc["attention_mask"].to(dtype=torch.uint8),
            )
        )
    return batches, order


@torch.no_grad()
def encode_pretokenized_batches(
    model: nn.Module,
    batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    order: np.ndarray,
    d_model: int,
    device: torch.device,
    sub_batch_size: Optional[int] = None,
) -> torch.Tensor:
    """Encode pre-tokenized length-sorted batches in BF16 and restore original document order."""
    model.eval()
    n = len(order)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)
    use_amp = device.type == "cuda"

    # Allocate sorted output buffer on CPU FP16 (413K x 1024 x 2B = 848MB) or GPU FP16
    sorted_chunks: List[torch.Tensor] = []
    for ids_cpu, mask_cpu in batches:
        B = ids_cpu.shape[0]
        step = sub_batch_size if (sub_batch_size is not None and sub_batch_size < B) else B
        for s in range(0, B, step):
            ids = ids_cpu[s : s + step].to(device=device, dtype=torch.long, non_blocking=True)
            mask = mask_cpu[s : s + step].to(device=device, dtype=torch.long, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                emb = model(ids, mask)
            sorted_chunks.append(emb.to(dtype=torch.float16).cpu())

    sorted_embs = torch.cat(sorted_chunks, dim=0)
    assert sorted_embs.shape == (n, d_model), f"Expected {(n, d_model)}, got {tuple(sorted_embs.shape)}"

    inv_order = np.empty(n, dtype=np.int64)
    inv_order[order] = np.arange(n, dtype=np.int64)
    return sorted_embs[torch.from_numpy(inv_order)]


# ---------------------------------------------------------------------------
# 6. Publication-Quality Comparison Figure
# ---------------------------------------------------------------------------


def make_comparison_figure(report: Dict[str, Any], out_path: pathlib.Path) -> None:
    """Generate crisp 2x2 comparison figure for Track 3 BRIGHT showdown."""
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    model_order = [
        "bge_small_baseline",
        "bge_large_baseline",
        "arm1_standard_33m",
        "arm2_jepa_scratch_33m",
        "arm3_jepa_warm_recdepth16l_33m",
    ]
    short_labels = {
        "bge_small_baseline": "BGE-small\n(33.4M)",
        "bge_large_baseline": "BGE-large\n(335M, 10x)",
        "arm1_standard_33m": "Standard-33M\n(InfoNCE)",
        "arm2_jepa_scratch_33m": "JEPA-33M\n(Scratch 16L)",
        "arm3_jepa_warm_recdepth16l_33m": "JEPA-33M\n(Warm 16L)",
    }
    legend_labels = {
        "bge_small_baseline": "BGE-small (33.4M, 12L)",
        "bge_large_baseline": "BGE-large (335M, 24L, 10x)",
        "arm1_standard_33m": "Arm 1: Standard-33M (InfoNCE only)",
        "arm2_jepa_scratch_33m": "Arm 2: JEPA-33M Scratch (16L)",
        "arm3_jepa_warm_recdepth16l_33m": "Arm 3: JEPA-33M Warm (RecDepth-16L)",
    }
    colors = {
        "bge_small_baseline": "#7F8C8D",
        "bge_large_baseline": "#2C3E50",
        "arm1_standard_33m": "#E67E22",
        "arm2_jepa_scratch_33m": "#8E44AD",
        "arm3_jepa_warm_recdepth16l_33m": "#16A085",
    }

    slices = list(report["bright_slices"])
    slice_display = {
        "leetcode": "LeetCode",
        "theoremqa_theorems": "TheoremQA-T",
        "stackoverflow": "StackOverflow",
        "aops": "AoPS",
    }

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=180)
    fig.suptitle(
        "Track 3: Official xlangai/BRIGHT Zero-Shot Reasoning Retrieval — 5-Model Showdown (100% Non-BRIGHT Training)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )

    # --- Panel A: Per-Slice & Macro-Avg nDCG@10 (%) ---
    ax = axes[0, 0]
    cats = [slice_display.get(s, s) for s in slices] + ["Macro-Avg"]
    x = np.arange(len(cats))
    width = 0.16
    offsets = np.linspace(-2 * width, 2 * width, len(model_order))
    for m_idx, mk in enumerate(model_order):
        m_res = report["models"][mk]
        vals = [m_res["per_slice"][s]["nDCG@10_pct"] for s in slices] + [
            m_res["macro_avg"]["nDCG@10_pct"]
        ]
        bars = ax.bar(
            x + offsets[m_idx],
            vals,
            width=width * 0.92,
            color=colors[mk],
            label=legend_labels[mk],
            edgecolor="white",
            linewidth=0.4,
        )
        # Annotate Macro-Avg bars cleanly
        bar_avg = bars[-1]
        ax.text(
            bar_avg.get_x() + bar_avg.get_width() / 2.0,
            bar_avg.get_height() + 0.35,
            f"{vals[-1]:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold" if mk == "arm3_jepa_warm_recdepth16l_33m" else "normal",
            color=colors[mk],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Official BRIGHT nDCG@10 (%)")
    ax.set_title("A. Per-Slice & Macro-Avg nDCG@10 (Official excluded_ids Masked)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=1)

    # --- Panel B: Macro-Avg Recall@10 & Recall@50 (%) ---
    ax = axes[0, 1]
    x_m = np.arange(len(model_order))
    r10 = [100.0 * report["models"][mk]["macro_avg"]["Recall@10"] for mk in model_order]
    r50 = [100.0 * report["models"][mk]["macro_avg"]["Recall@50"] for mk in model_order]
    w2 = 0.34
    b1 = ax.bar(x_m - w2 / 2, r10, width=w2, color="#2980B9", label="Macro Recall@10 (%)")
    b2 = ax.bar(x_m + w2 / 2, r50, width=w2, color="#1ABC9C", label="Macro Recall@50 (%)")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                h + 0.4,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )
    ax.set_xticks(x_m)
    ax.set_xticklabels([short_labels[mk] for mk in model_order])
    ax.set_ylabel("Recall (%)")
    ax.set_title("B. Macro-Avg Recall@10 & Recall@50 (33.4M vs 335M 10x Baseline)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel C: Representation Geometry (Effective Rank vs Anisotropy) ---
    ax = axes[1, 0]
    for mk in model_order:
        ma = report["models"][mk]["macro_avg"]
        er = ma["effective_rank"]
        aniso = ma["anisotropy_mean_cos"]
        ndcg = ma["nDCG@10_pct"]
        ax.scatter(
            aniso,
            er,
            s=110 + 12 * ndcg,
            color=colors[mk],
            edgecolors="black",
            linewidths=0.9,
            zorder=4,
            label=f"{legend_labels[mk]} (nDCG={ndcg:.1f})",
        )
        ax.annotate(
            short_labels[mk].replace("\n", " "),
            (aniso, er),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=7.8,
            color=colors[mk],
            fontweight="bold" if mk == "arm3_jepa_warm_recdepth16l_33m" else "normal",
        )
    ax.set_xlabel("Anisotropy: Mean Random-Pair Cosine (Lower = More Isotropic)")
    ax.set_ylabel("Shannon Effective Rank (Higher = Less Collapse)")
    ax.set_title("C. Embedding Manifold Geometry (Bubble Size = nDCG@10)")
    ax.grid(True, alpha=0.25, linestyle="--")

    # --- Panel D: Training Dynamics (InfoNCE Loss + Arm 3 Recurrent Gate Opening) ---
    ax = axes[1, 1]
    ax2 = ax.twinx()
    for mk, ls in [
        ("arm1_standard_33m", "--"),
        ("arm2_jepa_scratch_33m", ":"),
        ("arm3_jepa_warm_recdepth16l_33m", "-"),
    ]:
        tr = report["training"].get(mk, {})
        hist = tr.get("history", [])
        if not hist:
            continue
        xs = [h["step"] for h in hist]
        ys = [h["loss_nce"] for h in hist]
        ax.plot(xs, ys, linestyle=ls, linewidth=2.0, color=colors[mk], label=f"{legend_labels[mk]} (NCE)")
        if mk == "arm3_jepa_warm_recdepth16l_33m":
            gates = [h["rec_gate_abs_tanh"] for h in hist]
            ax2.plot(
                xs,
                gates,
                linestyle="-.",
                linewidth=1.8,
                color="#C0392B",
                label="Arm 3 |tanh(loop_gate)|",
            )
    ax.set_xlabel("Training Step (Identical Non-BRIGHT Corpus, B=128)")
    ax.set_ylabel("Symmetric InfoNCE Loss")
    ax2.set_ylabel("Arm 3 Recurrent Gate |tanh(g)|", color="#C0392B")
    ax2.tick_params(axis="y", labelcolor="#C0392B")
    ax.set_title("D. Training Curves & RecDepth-16L Gated Residual Opening")
    ax.grid(True, alpha=0.25, linestyle="--")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.92, fontsize=7.5)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[Figure] Saved {out_path}")


# ---------------------------------------------------------------------------
# 7. Main End-to-End Showdown Orchestrator
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 3: Official xlangai/BRIGHT JEPA Embedder Showdown")
    p.add_argument("--steps", type=int, default=900, help="Training steps per trained arm (default: 900)")
    p.add_argument("--batch-size", type=int, default=128, help="Training batch size (default: 128)")
    p.add_argument("--per-source", type=int, default=5000, help="Triples per non-BRIGHT source (default: 5000)")
    p.add_argument("--eval-batch-small", type=int, default=512, help="Eval batch size for 33M models")
    p.add_argument("--eval-batch-large", type=int, default=256, help="Eval batch size for 335M bge-large")
    p.add_argument("--max-eval-len", type=int, default=512, help="Max token length for BRIGHT eval (official=512)")
    p.add_argument("--max-train-len", type=int, default=256, help="Max token length for training q/d views")
    p.add_argument("--lr-warm", type=float, default=3e-5, help="Backbone LR for Arm 1 & Arm 3 (warm-start)")
    p.add_argument("--lr-scratch", type=float, default=5e-4, help="LR for Arm 2 (scratch)")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument(
        "--quick-smoke",
        action="store_true",
        help="Fast smoke mode (steps=20, per_source=256, max_docs_per_slice=1000) for debugging only",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick_smoke:
        args.steps = 20
        args.batch_size = 32
        args.per_source = 256
    t_suite = time.time()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(0)
        gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
    else:
        gpu_name = "CPU"
        gpu_vram_gb = 0.0

    print("=" * 78)
    print("Track 3: Official xlangai/BRIGHT Zero-Shot Reasoning-Intensive Retrieval")
    print(f"Device: {device} ({gpu_name}, {gpu_vram_gb:.1f} GB) | Steps: {args.steps} | B={args.batch_size}")
    print(f"Slices: {list(BRIGHT_SLICES)}")
    print("=" * 78)

    # 1. Load shared fast tokenizer (identical 30,522 WordPiece vocab for bge-small & bge-large)
    tokenizer = AutoTokenizer.from_pretrained(BGE_SMALL_ID, use_fast=True)

    # 2. Load official BRIGHT examples FIRST to construct strict zero-leakage blocklist
    bright_examples = load_bright_examples(BRIGHT_SLICES)
    leakage_blocklist = build_bright_leakage_blocklist(bright_examples)
    print(f"[Zero-Leakage] Built hash blocklist with {len(leakage_blocklist):,} BRIGHT query fingerprints")

    # 3. Build 100% non-BRIGHT multi-hop reasoning training triples & pre-tokenize ONCE
    triples, data_audit = build_non_bright_reasoning_triples(
        blocklist=leakage_blocklist,
        per_source=args.per_source,
        seed=args.seed,
    )
    tok_data = PreTokenizedTriples(
        triples=triples,
        tokenizer=tokenizer,
        max_len_qd=args.max_train_len,
        max_len_r=min(192, args.max_train_len),
    )
    del triples
    gc.collect()

    # 4. Train Arms 1, 2, 3 apples-to-apples (offload CPU state_dicts between arms for clean VRAM)
    training_reports: Dict[str, Any] = {}
    trained_cpu_states: Dict[str, Dict[str, torch.Tensor]] = {}
    model_meta: Dict[str, Dict[str, Any]] = {}

    # --- Arm 1: Standard-33M (bge-small warm-start, InfoNCE only) ---
    seed_everything(args.seed + 1)
    arm1 = RecurrentDepthJEPAEmbedder(
        mode="warm_bge",
        model_name=BGE_SMALL_ID,
        use_recurrent_depth=False,
    )
    rep1, _ = train_arm(
        arm_name="arm1_standard_33m",
        model=arm1,
        tok_data=tok_data,
        device=device,
        use_jepa=False,
        steps=args.steps,
        batch_size=args.batch_size,
        base_lr=args.lr_warm,
        seed=args.seed + 101,
    )
    training_reports["arm1_standard_33m"] = rep1
    model_meta["arm1_standard_33m"] = {
        "params": arm1.count_parameters(),
        "effective_depth": arm1.effective_depth,
        "d_model": arm1.d_model,
    }
    trained_cpu_states["arm1_standard_33m"] = {k: v.detach().cpu() for k, v in arm1.state_dict().items()}
    del arm1
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --- Arm 2: JEPA-Embed-33M (Scratch, RecDepth-16L + Queue-SADL + SIGReg + InfoNCE + Multi-View JEPA) ---
    seed_everything(args.seed + 2)
    arm2 = RecurrentDepthJEPAEmbedder(
        mode="scratch",
        vocab_size=tokenizer.vocab_size,
        d_model=384,
        n_head=6,
        d_ff=1536,
        max_len=args.max_eval_len,
        n_prelude=2,
        n_core=4,
        n_coda=2,
        n_loops=3,
    )
    rep2, _ = train_arm(
        arm_name="arm2_jepa_scratch_33m",
        model=arm2,
        tok_data=tok_data,
        device=device,
        use_jepa=True,
        steps=args.steps,
        batch_size=args.batch_size,
        base_lr=args.lr_scratch,
        head_lr_mult=1.0,
        weight_decay=0.02,
        w_jepa=0.25,
        w_sigreg=0.02,
        w_sadl=0.20,
        seed=args.seed + 102,
    )
    training_reports["arm2_jepa_scratch_33m"] = rep2
    model_meta["arm2_jepa_scratch_33m"] = {
        "params": arm2.count_parameters(),
        "effective_depth": arm2.effective_depth,
        "d_model": arm2.d_model,
    }
    trained_cpu_states["arm2_jepa_scratch_33m"] = {k: v.detach().cpu() for k, v in arm2.state_dict().items()}
    del arm2
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --- Arm 3: JEPA-Embed-33M (Warm + RecDepth-16L + Queue-SADL + SIGReg + Multi-View JEPA) ---
    seed_everything(args.seed + 3)
    arm3 = RecurrentDepthJEPAEmbedder(
        mode="warm_bge",
        model_name=BGE_SMALL_ID,
        use_recurrent_depth=True,
        n_loops=2,  # 4L prelude + 4L core * 2 + 4L coda = exact 16L effective depth, 33.36M params!
    )
    rep3, arm3_pred = train_arm(
        arm_name="arm3_jepa_warm_recdepth16l_33m",
        model=arm3,
        tok_data=tok_data,
        device=device,
        use_jepa=True,
        steps=args.steps,
        batch_size=args.batch_size,
        base_lr=args.lr_warm,
        head_lr_mult=5.0,
        weight_decay=0.01,
        w_jepa=0.20,
        w_sigreg=0.015,
        w_sadl=0.20,
        seed=args.seed + 103,
    )
    training_reports["arm3_jepa_warm_recdepth16l_33m"] = rep3
    model_meta["arm3_jepa_warm_recdepth16l_33m"] = {
        "params": arm3.count_parameters(),
        "effective_depth": arm3.effective_depth,
        "d_model": arm3.d_model,
    }
    arm3_cpu_state = {k: v.detach().cpu() for k, v in arm3.state_dict().items()}
    trained_cpu_states["arm3_jepa_warm_recdepth16l_33m"] = arm3_cpu_state

    # Save Arm 3 checkpoint immediately so it is preserved even before eval finishes
    ckpt_path = OUT_DIR / "arm3_jepa_embed_33m_warm_bright.pt"
    torch.save(
        {
            "model_name": "arm3_jepa_warm_recdepth16l_33m",
            "base_model": BGE_SMALL_ID,
            "mode": "warm_bge",
            "use_recurrent_depth": True,
            "n_loops": 2,
            "effective_depth": arm3.effective_depth,
            "params": arm3.count_parameters(),
            "model_state_dict": arm3_cpu_state,
            "jepa_predictor_state_dict": (
                {k: v.detach().cpu() for k, v in arm3_pred.state_dict().items()}
                if arm3_pred is not None
                else None
            ),
            "training_summary": rep3,
        },
        ckpt_path,
    )
    print(f"[Checkpoint] Saved Arm 3 checkpoint -> {ckpt_path}")

    del arm3, arm3_pred, tok_data
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Instantiate all 5 eval models lazily/cleanly on GPU slice-by-slice with SHARED pre-tokenization
    eval_model_keys = [
        "bge_small_baseline",
        "bge_large_baseline",
        "arm1_standard_33m",
        "arm2_jepa_scratch_33m",
        "arm3_jepa_warm_recdepth16l_33m",
    ]
    per_model_slice_results: Dict[str, Dict[str, Dict[str, float]]] = {k: {} for k in eval_model_keys}
    per_model_eval_sec: Dict[str, float] = {k: 0.0 for k in eval_model_keys}

    # Build lightweight model factory so only 1 model sits in GPU VRAM during corpus encoding
    def build_eval_model(mkey: str) -> Tuple[nn.Module, int, int]:
        if mkey == "bge_small_baseline":
            m = HFOffTheShelfBGE(BGE_SMALL_ID)
            model_meta[mkey] = {
                "params": m.count_parameters(),
                "effective_depth": m.effective_depth,
                "d_model": m.d_model,
            }
            return m.to(device).eval(), m.d_model, args.eval_batch_small
        if mkey == "bge_large_baseline":
            m = HFOffTheShelfBGE(BGE_LARGE_ID)
            model_meta[mkey] = {
                "params": m.count_parameters(),
                "effective_depth": m.effective_depth,
                "d_model": m.d_model,
            }
            return m.to(device).eval(), m.d_model, args.eval_batch_large
        if mkey == "arm1_standard_33m":
            m = RecurrentDepthJEPAEmbedder(
                mode="warm_bge", model_name=BGE_SMALL_ID, use_recurrent_depth=False
            )
            m.load_state_dict(trained_cpu_states[mkey])
            return m.to(device).eval(), m.d_model, args.eval_batch_small
        if mkey == "arm2_jepa_scratch_33m":
            m = RecurrentDepthJEPAEmbedder(
                mode="scratch",
                vocab_size=tokenizer.vocab_size,
                d_model=384,
                n_head=6,
                d_ff=1536,
                max_len=args.max_eval_len,
                n_prelude=2,
                n_core=4,
                n_coda=2,
                n_loops=3,
            )
            m.load_state_dict(trained_cpu_states[mkey])
            return m.to(device).eval(), m.d_model, args.eval_batch_small
        if mkey == "arm3_jepa_warm_recdepth16l_33m":
            m = RecurrentDepthJEPAEmbedder(
                mode="warm_bge", model_name=BGE_SMALL_ID, use_recurrent_depth=True, n_loops=2
            )
            m.load_state_dict(trained_cpu_states[mkey])
            return m.to(device).eval(), m.d_model, args.eval_batch_small
        raise ValueError(f"Unknown model key: {mkey}")

    print("\n" + "=" * 78)
    print("Evaluating all 5 models on official xlangai/BRIGHT (shared pre-tokenization per slice)")
    print("=" * 78)

    # Pre-tokenize batches at `eval_batch_small` (512); bge_large sub-batches cleanly at 256!
    for sp in BRIGHT_SLICES:
        t_sp = time.time()
        ex = bright_examples[sp]
        ds_docs = load_dataset("xlangai/BRIGHT", "documents", split=sp)

        if args.quick_smoke:
            # Keep all gold docs + first 1000 docs for smoke testing only
            gold_needed = {gid for gids in ex.gold_ids for gid in gids}
            doc_ids: List[str] = []
            doc_texts: List[str] = []
            seen: Set[str] = set()
            for row in ds_docs:
                did = str(row["id"])
                if did in gold_needed or len(doc_ids) < 1000:
                    if did not in seen:
                        seen.add(did)
                        doc_ids.append(did)
                        doc_texts.append(str(row["content"]))
        else:
            doc_ids = [str(x) for x in ds_docs["id"]]
            doc_texts = [str(x) for x in ds_docs["content"]]

        print(f"\n[BRIGHT Eval: {sp}] Loaded {len(doc_ids):,} docs, {len(ex.query_ids)} queries ({time.time() - t_sp:.1f}s)")
        t_tok = time.time()
        q_batches, q_order = prepare_sorted_tokenized_batches(
            ex.instructed_queries,
            tokenizer=tokenizer,
            batch_size=min(args.eval_batch_small, max(len(ex.instructed_queries), 1)),
            max_length=args.max_eval_len,
        )
        d_batches, d_order = prepare_sorted_tokenized_batches(
            doc_texts,
            tokenizer=tokenizer,
            batch_size=args.eval_batch_small,
            max_length=args.max_eval_len,
        )
        print(f"  [Shared Tokenize] {len(d_batches)} sorted batches in {time.time() - t_tok:.1f}s")
        del doc_texts, ds_docs
        gc.collect()

        for mkey in eval_model_keys:
            t_m = time.time()
            model, d_model, sub_bs = build_eval_model(mkey)
            q_embs = encode_pretokenized_batches(
                model, q_batches, q_order, d_model=d_model, device=device, sub_batch_size=sub_bs
            )
            d_embs = encode_pretokenized_batches(
                model, d_batches, d_order, d_model=d_model, device=device, sub_batch_size=sub_bs
            )
            metrics = evaluate_bright_slice_exact(
                q_embs=q_embs,
                doc_embs=d_embs,
                doc_ids=doc_ids,
                examples=ex,
                device=device,
                seed=args.seed,
            )
            dt_m = time.time() - t_m
            per_model_eval_sec[mkey] += dt_m
            metrics["eval_sec"] = round(dt_m, 2)
            per_model_slice_results[mkey][sp] = metrics
            print(
                f"  {mkey:32s} | nDCG@10={metrics['nDCG@10_pct']:5.2f}% | "
                f"R@10={100*metrics['Recall@10']:5.2f}% | R@50={100*metrics['Recall@50']:5.2f}% | "
                f"erank={metrics['effective_rank']:6.1f} | aniso={metrics['anisotropy_mean_cos']:+.4f} | "
                f"{dt_m:.1f}s"
            )
            del model, q_embs, d_embs
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del q_batches, d_batches, doc_ids
        gc.collect()

    # 6. Aggregate Macro-Avg across the 4 official BRIGHT slices
    models_summary: Dict[str, Any] = {}
    macro_keys = (
        "nDCG@10",
        "nDCG@10_pct",
        "Recall@10",
        "Recall@50",
        "MRR@10",
        "effective_rank",
        "anisotropy_mean_cos",
        "margin_pos_minus_neg",
    )
    for mkey in eval_model_keys:
        sl_res = per_model_slice_results[mkey]
        macro = {
            k: round(float(np.mean([sl_res[s][k] for s in BRIGHT_SLICES])), 5)
            for k in macro_keys
        }
        macro["nDCG@10_pct"] = round(100.0 * macro["nDCG@10"], 2)
        models_summary[mkey] = {
            **model_meta[mkey],
            "total_eval_sec": round(per_model_eval_sec[mkey], 2),
            "per_slice": sl_res,
            "macro_avg": macro,
        }

    # Compute key headline deltas
    ndcg_bge_small = models_summary["bge_small_baseline"]["macro_avg"]["nDCG@10_pct"]
    ndcg_bge_large = models_summary["bge_large_baseline"]["macro_avg"]["nDCG@10_pct"]
    ndcg_arm1 = models_summary["arm1_standard_33m"]["macro_avg"]["nDCG@10_pct"]
    ndcg_arm2 = models_summary["arm2_jepa_scratch_33m"]["macro_avg"]["nDCG@10_pct"]
    ndcg_arm3 = models_summary["arm3_jepa_warm_recdepth16l_33m"]["macro_avg"]["nDCG@10_pct"]

    total_wall_sec = round(time.time() - t_suite, 2)
    report: Dict[str, Any] = {
        "benchmark": "xlangai/BRIGHT",
        "protocol": {
            "zero_shot": True,
            "excluded_ids_masked": True,
            "official_bge_instructions": BRIGHT_BGE_INSTRUCTIONS,
            "published_reference": BRIGHT_PUBLISHED_REF,
            "max_eval_len": args.max_eval_len,
            "quick_smoke": bool(args.quick_smoke),
        },
        "hardware": {
            "device": str(device),
            "gpu_name": gpu_name,
            "gpu_vram_gb": round(gpu_vram_gb, 2),
        },
        "bright_slices": list(BRIGHT_SLICES),
        "training_data_audit": data_audit,
        "training": training_reports,
        "models": models_summary,
        "headline_deltas_ndcg10_pct": {
            "arm3_vs_bge_small": round(ndcg_arm3 - ndcg_bge_small, 2),
            "arm3_vs_arm1_standard": round(ndcg_arm3 - ndcg_arm1, 2),
            "arm3_vs_bge_large_10x": round(ndcg_arm3 - ndcg_bge_large, 2),
            "arm2_scratch_ndcg10_pct": ndcg_arm2,
        },
        "checkpoint_arm3": str(ckpt_path),
        "total_wall_sec": total_wall_sec,
    }

    report_path = OUT_DIR / "track3_bright_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\n[Report] Saved {report_path}")

    fig_path = OUT_DIR / "fig_track3_bright_jepa.png"
    make_comparison_figure(report, fig_path)

    # Print clean summary table
    print("\n" + "=" * 98)
    print(f"TRACK 3 BRIGHT ZERO-SHOT SUMMARY (Total Wall-Clock: {total_wall_sec:.1f}s)")
    print("=" * 98)
    header = (
        f"{'Model':32s} | {'Params':>7s} | {'L':>3s} | "
        f"{'Leet':>6s} | {'TheoT':>6s} | {'SO':>6s} | {'AoPS':>6s} | "
        f"{'Macro':>6s} | {'R@10':>5s} | {'R@50':>5s} | {'eRank':>6s} | {'Aniso':>7s}"
    )
    print(header)
    print("-" * len(header))
    for mkey in eval_model_keys:
        ms = models_summary[mkey]
        ps = ms["per_slice"]
        ma = ms["macro_avg"]
        print(
            f"{mkey:32s} | {ms['params']/1e6:6.1f}M | {ms['effective_depth']:3d} | "
            f"{ps['leetcode']['nDCG@10_pct']:6.2f} | {ps['theoremqa_theorems']['nDCG@10_pct']:6.2f} | "
            f"{ps['stackoverflow']['nDCG@10_pct']:6.2f} | {ps['aops']['nDCG@10_pct']:6.2f} | "
            f"{ma['nDCG@10_pct']:6.2f} | {100*ma['Recall@10']:5.1f} | {100*ma['Recall@50']:5.1f} | "
            f"{ma['effective_rank']:6.1f} | {ma['anisotropy_mean_cos']:+7.4f}"
        )
    print("=" * 98)


if __name__ == "__main__":
    main()

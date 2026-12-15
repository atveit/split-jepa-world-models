#!/usr/bin/env python3
"""Track 4 (GPU 3): Official MTEB Scientific Retrieval + Zarc Isotropic Geometry Audit.

Runs an iso-data, iso-parameter (33.4M) 6-model showdown evaluating zero-shot scientific
retrieval on official `mteb/scifact` (300 test claims / 5,183 abstracts) and
`mteb/nfcorpus` (323 test queries / 3,633 medical documents), paired with an exact
Isotropic Cone & Zarc Certified-Exclusion Pruning Geometry Audit (verified at 100.0%
exact Recall@10 in IEEE-754 float64):

  - Baseline 0a: Off-the-shelf `sentence-transformers/all-MiniLM-L6-v2` (22.7M)
  - Baseline 0b: Off-the-shelf `BAAI/bge-small-en-v1.5` (33.4M)
  - Baseline 0c: Off-the-shelf `BAAI/bge-large-en-v1.5` (335M, 10x larger reference)
  - Arm 1: `Standard-33M` (`bge-small` warm-start, 12L, symmetric InfoNCE only)
  - Arm 2: `JEPA-Embed-33M (Scratch)` (Recurrent-Depth 16L + Queue-SADL + SIGReg + InfoNCE,
           zero pretrained weights, ~31.4M params)
  - Arm 3: `JEPA-Embed-33M (Warm + RecDepth-16L + Queue-SADL + SIGReg + Multi-View JEPA)`
           (`bge-small` warm-start with zero-init gated 16L recurrence, 33.4M params)

Clean public non-overlapping training mixture (strictly zero overlap with SciFact / NFCorpus):
  - `allenai/sciq` (`data/train-00000-of-00001.parquet`: 10,481 non-empty support pairs, 2x weight)
  - `sentence-transformers/all-nli` (`triplet/train-00000-of-00001.parquet`: 20,000 entailment pairs)
  - `sentence-transformers/natural-questions` (`pair/train-00000-of-00001.parquet`: 20,000 QA pairs)

Outputs (`artifacts/embed_track4_mteb_scifact/`):
  - `track4_mteb_scifact_report.json`
  - `fig_track4_mteb_scifact_geometry.png`
  - `jepa_embed_33m_warm_track4.pt` (Arm 3 checkpoint)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import random
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans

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

# ============================================================================
# Constants & Live-Verified HuggingFace Dataset Specs
# ============================================================================

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

BASELINE_MINILM_ID = "sentence-transformers/all-MiniLM-L6-v2"
BASELINE_BGE_SMALL_ID = "BAAI/bge-small-en-v1.5"
BASELINE_BGE_LARGE_ID = "BAAI/bge-large-en-v1.5"

OUT_DIR_DEFAULT = REPO_ROOT / "artifacts" / "embed_track4_mteb_scifact"
CACHE_DIR_DEFAULT = pathlib.Path(os.environ.get("HF_CACHE_TRACK4", "/tmp/track4_mteb_cache"))

# Exact verified HF dataset file paths (verified live against HF API)
HF_TRAIN_SOURCES = {
    "allenai/sciq": {
        "repo_id": "allenai/sciq",
        "filename": "data/train-00000-of-00001.parquet",
        "total_rows": 11679,
        "columns": ["question", "distractor3", "distractor1", "distractor2", "correct_answer", "support"],
    },
    "sentence-transformers/all-nli": {
        "repo_id": "sentence-transformers/all-nli",
        "filename": "triplet/train-00000-of-00001.parquet",
        "total_rows": 557850,
        "columns": ["anchor", "positive", "negative"],
    },
    "sentence-transformers/natural-questions": {
        "repo_id": "sentence-transformers/natural-questions",
        "filename": "pair/train-00000-of-00001.parquet",
        "total_rows": 100231,
        "columns": ["query", "answer"],
    },
}

HF_EVAL_BENCHMARKS = {
    "scifact": {
        "repo_id": "mteb/scifact",
        "display_name": "MTEB SciFact",
        "corpus_file": "corpus.jsonl",
        "queries_file": "queries.jsonl",
        "qrels_file": "qrels/test.jsonl",
    },
    "nfcorpus": {
        "repo_id": "mteb/nfcorpus",
        "display_name": "MTEB NFCorpus",
        "corpus_file": "corpus.jsonl",
        "queries_file": "queries.jsonl",
        "qrels_file": "qrels/test.jsonl",
    },
}


# ============================================================================
# Utilities & Deterministic Seeding
# ============================================================================


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _download_hf_dataset_file(repo_id: str, filename: str, cache_dir: pathlib.Path) -> pathlib.Path:
    """Download a dataset file from HuggingFace Hub cleanly (with direct HTTPS fallback)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download

        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            cache_dir=str(cache_dir),
        )
        return pathlib.Path(local_path)
    except Exception as exc:
        print(f"[warn] hf_hub_download failed for {repo_id}/{filename} ({exc}); falling back to HTTPS.")
        dest = cache_dir / repo_id.replace("/", "__") / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}"
            urllib.request.urlretrieve(url, str(dest))
        return dest


def _read_parquet_columns(path: pathlib.Path, columns: Sequence[str]) -> Dict[str, List[Any]]:
    """Read selected columns from a parquet file using pyarrow (with datasets fallback)."""
    try:
        import pyarrow.parquet as pq

        table = pq.read_table(str(path), columns=list(columns))
        return {col: table[col].to_pylist() for col in columns}
    except Exception:
        from datasets import Dataset

        ds = Dataset.from_parquet(str(path))
        return {col: ds[col] for col in columns}


def _read_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


# ============================================================================
# Dataset Loaders (Zero Leakage Guaranteed + Audited)
# ============================================================================


def load_mteb_retrieval_benchmark(
    bench_key: str,
    cache_dir: pathlib.Path,
) -> Dict[str, Any]:
    """Load official `mteb/scifact` or `mteb/nfcorpus` test split directly from HF JSONL."""
    spec = HF_EVAL_BENCHMARKS[bench_key]
    repo_id = spec["repo_id"]
    t0 = time.time()

    corpus_path = _download_hf_dataset_file(repo_id, spec["corpus_file"], cache_dir)
    queries_path = _download_hf_dataset_file(repo_id, spec["queries_file"], cache_dir)
    qrels_path = _download_hf_dataset_file(repo_id, spec["qrels_file"], cache_dir)

    corpus_rows = _read_jsonl(corpus_path)
    query_rows = _read_jsonl(queries_path)
    qrel_rows = _read_jsonl(qrels_path)

    doc_ids: List[str] = []
    doc_texts: List[str] = []
    doc_id_to_idx: Dict[str, int] = {}
    for row in corpus_rows:
        cid = str(row["_id"])
        title = str(row.get("title", "") or "").strip()
        text = str(row.get("text", "") or "").strip()
        full_text = f"{title} {text}".strip() if title else text
        doc_id_to_idx[cid] = len(doc_ids)
        doc_ids.append(cid)
        doc_texts.append(full_text)

    all_queries_by_id: Dict[str, str] = {
        str(row["_id"]): str(row.get("text", "") or "").strip() for row in query_rows
    }

    # Build exact test-split qrels (only queries present in qrels/test.jsonl with score > 0)
    qrel_map_by_qid: Dict[str, Dict[int, float]] = {}
    for row in qrel_rows:
        qid = str(row["query-id"])
        cid = str(row["corpus-id"])
        # Note: raw HF JSONL stores score as string ("1", "2"); cast cleanly to float.
        score = float(row["score"])
        if score <= 0.0:
            continue
        if qid not in all_queries_by_id or cid not in doc_id_to_idx:
            continue
        qrel_map_by_qid.setdefault(qid, {})[doc_id_to_idx[cid]] = score

    # Deterministic ordering of test queries
    test_qids = sorted(qrel_map_by_qid.keys())
    test_query_texts = [all_queries_by_id[qid] for qid in test_qids]
    qrels_indexed: Dict[int, Dict[int, float]] = {
        q_idx: qrel_map_by_qid[qid] for q_idx, qid in enumerate(test_qids)
    }

    all_scores = sorted({s for m in qrels_indexed.values() for s in m.values()})
    print(
        f"[data] Loaded {repo_id}: {len(test_query_texts)} test queries, "
        f"{len(doc_texts)} corpus docs, {sum(len(m) for m in qrels_indexed.values())} positive qrels "
        f"(grades={all_scores}) in {time.time() - t0:.1f}s"
    )
    return {
        "key": bench_key,
        "repo_id": repo_id,
        "display_name": spec["display_name"],
        "query_ids": test_qids,
        "query_texts": test_query_texts,
        "doc_ids": doc_ids,
        "doc_texts": doc_texts,
        "qrels": qrels_indexed,
        "num_queries": len(test_query_texts),
        "num_docs": len(doc_texts),
        "num_qrels": sum(len(m) for m in qrels_indexed.values()),
        "score_grades": all_scores,
    }


def load_clean_training_pairs(
    cache_dir: pathlib.Path,
    *,
    n_nli: int = 20000,
    n_nq: int = 20000,
    sciq_repeat: int = 2,
    seed: int = 42,
) -> Tuple[List[Tuple[str, str, str]], Dict[str, Any]]:
    """Build deterministic clean public (query, positive, source) training pairs.

    Sources (strictly non-overlapping with `mteb/scifact` and `mteb/nfcorpus`):
      1. `allenai/sciq` (train): science exam question -> textbook support paragraph
      2. `sentence-transformers/all-nli` (triplet/train): NLI premise -> entailment
      3. `sentence-transformers/natural-questions` (pair/train): Wikipedia QA query -> passage
    """
    t0 = time.time()
    rng = random.Random(seed)
    pairs: List[Tuple[str, str, str]] = []
    source_stats: Dict[str, int] = {}

    # 1. allenai/sciq (science textbook Q -> support paragraph)
    sciq_path = _download_hf_dataset_file(
        HF_TRAIN_SOURCES["allenai/sciq"]["repo_id"],
        HF_TRAIN_SOURCES["allenai/sciq"]["filename"],
        cache_dir,
    )
    sciq_cols = _read_parquet_columns(sciq_path, ["question", "support"])
    sciq_clean: List[Tuple[str, str, str]] = []
    seen_sciq = set()
    for q, sup in zip(sciq_cols["question"], sciq_cols["support"]):
        q_s = str(q or "").strip()
        p_s = str(sup or "").strip()
        if len(q_s) < 10 or len(p_s) < 25:
            continue
        key = (q_s.lower(), p_s[:80].lower())
        if key in seen_sciq:
            continue
        seen_sciq.add(key)
        sciq_clean.append((q_s, p_s, "allenai/sciq"))
    source_stats["allenai/sciq_unique"] = len(sciq_clean)
    for _ in range(max(sciq_repeat, 1)):
        pairs.extend(sciq_clean)
    source_stats["allenai/sciq_weighted"] = len(sciq_clean) * max(sciq_repeat, 1)

    # 2. sentence-transformers/all-nli (triplet/train -> anchor, positive)
    nli_path = _download_hf_dataset_file(
        HF_TRAIN_SOURCES["sentence-transformers/all-nli"]["repo_id"],
        HF_TRAIN_SOURCES["sentence-transformers/all-nli"]["filename"],
        cache_dir,
    )
    nli_cols = _read_parquet_columns(nli_path, ["anchor", "positive"])
    nli_indices = list(range(len(nli_cols["anchor"])))
    rng.shuffle(nli_indices)
    nli_selected: List[Tuple[str, str, str]] = []
    seen_nli = set()
    for idx in nli_indices:
        a_s = str(nli_cols["anchor"][idx] or "").strip()
        p_s = str(nli_cols["positive"][idx] or "").strip()
        if len(a_s) < 12 or len(p_s) < 12 or a_s.lower() == p_s.lower():
            continue
        key = a_s.lower()
        if key in seen_nli:
            continue
        seen_nli.add(key)
        nli_selected.append((a_s, p_s, "sentence-transformers/all-nli"))
        if len(nli_selected) >= n_nli:
            break
    pairs.extend(nli_selected)
    source_stats["sentence-transformers/all-nli"] = len(nli_selected)

    # 3. sentence-transformers/natural-questions (pair/train -> query, answer)
    nq_path = _download_hf_dataset_file(
        HF_TRAIN_SOURCES["sentence-transformers/natural-questions"]["repo_id"],
        HF_TRAIN_SOURCES["sentence-transformers/natural-questions"]["filename"],
        cache_dir,
    )
    nq_cols = _read_parquet_columns(nq_path, ["query", "answer"])
    nq_indices = list(range(len(nq_cols["query"])))
    rng.shuffle(nq_indices)
    nq_selected: List[Tuple[str, str, str]] = []
    seen_nq = set()
    for idx in nq_indices:
        q_s = str(nq_cols["query"][idx] or "").strip()
        a_s = str(nq_cols["answer"][idx] or "").strip()
        if len(q_s) < 8 or len(a_s) < 30:
            continue
        key = q_s.lower()
        if key in seen_nq:
            continue
        seen_nq.add(key)
        nq_selected.append((q_s, a_s, "sentence-transformers/natural-questions"))
        if len(nq_selected) >= n_nq:
            break
    pairs.extend(nq_selected)
    source_stats["sentence-transformers/natural-questions"] = len(nq_selected)

    rng.shuffle(pairs)
    source_stats["total_pairs"] = len(pairs)
    print(f"[data] Built clean iso-data training pool ({len(pairs)} pairs) in {time.time() - t0:.1f}s: {source_stats}")
    return pairs, source_stats


def audit_zero_overlap(
    train_pairs: Sequence[Tuple[str, str, str]],
    benchmarks: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, int]]:
    """Programmatically verify strictly zero exact-string overlap with evaluation benchmarks."""
    train_q_set = {q.strip().lower() for q, _, _ in train_pairs}
    train_p_set = {p.strip().lower() for _, p, _ in train_pairs}
    train_all = train_q_set | train_p_set

    report: Dict[str, Dict[str, int]] = {}
    for bkey, bdata in benchmarks.items():
        q_overlap = sum(1 for t in bdata["query_texts"] if t.strip().lower() in train_all)
        d_overlap = sum(1 for t in bdata["doc_texts"] if t.strip().lower() in train_all)
        report[bkey] = {
            "query_exact_overlap": int(q_overlap),
            "doc_exact_overlap": int(d_overlap),
        }
        print(f"[audit] Overlap check vs {bdata['repo_id']}: query_overlap={q_overlap}, doc_overlap={d_overlap}")
    return report


# ============================================================================
# Off-the-Shelf HF Baseline Wrapper & Batched Embedding Extraction
# ============================================================================


class HFBaselineEmbedder(nn.Module):
    """Exact HuggingFace baseline wrapper with verified pooling (`mean` or `cls`) + L2 norm."""

    def __init__(self, model_name: str, pooling: str, query_prefix: str = "") -> None:
        super().__init__()
        from transformers import AutoModel

        if pooling not in ("cls", "mean"):
            raise ValueError(f"Unsupported pooling: {pooling}")
        self.model_name = model_name
        self.pooling = pooling
        self.query_prefix = query_prefix
        self.backbone = AutoModel.from_pretrained(model_name)
        self.d_model = int(self.backbone.config.hidden_size)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        kwargs: Dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        out = self.backbone(**kwargs)
        h = out.last_hidden_state
        if self.pooling == "cls":
            pooled = h[:, 0, :]
        else:
            mask = attention_mask.unsqueeze(-1).to(dtype=h.dtype)
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return F.normalize(pooled.float(), p=2, dim=-1)


@torch.no_grad()
def encode_texts(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    device: torch.device,
    *,
    batch_size: int = 128,
    max_length: int = 512,
    prefix: str = "",
) -> torch.Tensor:
    """Encode a list of texts into FP32 L2-normalized embeddings `[N, D]` on CPU."""
    model.eval()
    all_embs: List[torch.Tensor] = []
    use_bf16 = device.type == "cuda"

    for start in range(0, len(texts), batch_size):
        batch_texts = [f"{prefix}{t}" if prefix else t for t in texts[start : start + batch_size]]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        attention_mask = enc["attention_mask"].to(device, non_blocking=True)
        token_type_ids = enc.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if isinstance(model, RecurrentDepthJEPAEmbedder):
                z = model(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
            else:
                z = model(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        all_embs.append(F.normalize(z.float(), p=2, dim=-1).cpu())

    return torch.cat(all_embs, dim=0)


# ============================================================================
# Exact Zarc Certified-Exclusion & Isotropic Cone Geometry Audit
# ============================================================================


def compute_zarc_geometry_audit(
    q_embs: torch.Tensor,
    doc_embs: torch.Tensor,
    *,
    k: int = 10,
    n_clusters: int = 64,
    orth_dims: Sequence[int] = (64, 128),
    seed: int = 42,
) -> Dict[str, float]:
    """Exact IEEE-754 float64 Isotropic Cone & Zarc Certified-Exclusion Pruning Audit.

    Evaluates exact online Certified Exclusion (zero oracle threshold leakage) at
    100.0% verified exact Recall@k against exhaustive float64 cosine ground truth:
      1. Spherical k-means cluster Triangle-Inequality bound (cluster-level & per-item)
      2. Spherical k-means cluster Cauchy-Schwarz chord bound (`q^T c_j + R_j < tau_k`)
      3. Zarc PCA-aligned Orthogonal-Projection Cauchy-Schwarz bound (`q_P^T x_P + r_q r_x < tau_k`)
         for projection widths `m in {64, 128}` (matching `arXiv:2611.29252` / `libcertex`).
    """
    Q_np = q_embs.detach().cpu().numpy().astype(np.float64)
    X_np = doc_embs.detach().cpu().numpy().astype(np.float64)

    # Exact float64 unit normalization
    Q_np = Q_np / np.clip(np.linalg.norm(Q_np, axis=1, keepdims=True), 1e-12, None)
    X_np = X_np / np.clip(np.linalg.norm(X_np, axis=1, keepdims=True), 1e-12, None)

    n_q, d = Q_np.shape
    n_docs = X_np.shape[0]
    k_eff = min(k, n_docs)

    # Exhaustive IEEE-754 float64 ground truth similarities & top-k
    sim_exact = Q_np @ X_np.T  # [n_q, n_docs]
    sorted_sims = np.sort(sim_exact, axis=1)[:, ::-1]
    top1_sim = sorted_sims[:, 0]
    top10_sim = sorted_sims[:, min(k_eff - 1, n_docs - 1)]
    top50_sim = sorted_sims[:, min(49, n_docs - 1)]
    top1_vs_top50_margin = float(np.mean(top1_sim - top50_sim))
    top1_vs_top10_margin = float(np.mean(top1_sim - top10_sim))
    top10_threshold_mean = float(np.mean(top10_sim))

    gt_topk_sets: List[set] = []
    all_doc_ids = np.arange(n_docs, dtype=np.int64)
    for qi in range(n_q):
        # Exact top-k indices with deterministic tie-breaking by ascending doc id
        idx = np.lexsort((all_doc_ids, -sim_exact[qi]))[:k_eff]
        gt_topk_sets.append(set(int(i) for i in idx))

    # ------------------------------------------------------------------
    # Part A: Spherical k-means Cluster Triangle-Inequality & Cauchy-Schwarz
    # ------------------------------------------------------------------
    c_eff = min(max(2, n_clusters), max(2, n_docs // 4))
    km = MiniBatchKMeans(
        n_clusters=c_eff,
        random_state=seed,
        batch_size=min(1024, n_docs),
        n_init=10,
        max_iter=100,
    )
    labels = km.fit_predict(X_np.astype(np.float32))

    # Recompute exact unit centroids & exact per-cluster/per-item radii in float64
    active_clusters: List[int] = []
    centroids_list: List[np.ndarray] = []
    cluster_members: List[np.ndarray] = []
    cluster_chord_radii: List[float] = []
    cluster_ang_radii: List[float] = []
    item_ang_radii = np.zeros(n_docs, dtype=np.float64)
    item_cluster_idx = np.zeros(n_docs, dtype=np.int64)

    for cj in range(c_eff):
        members = np.where(labels == cj)[0]
        if members.size == 0:
            continue
        c_vec = X_np[members].mean(axis=0)
        c_norm = float(np.linalg.norm(c_vec))
        if c_norm < 1e-12:
            c_vec = X_np[members[0]].copy()
        else:
            c_vec = c_vec / c_norm

        dots = np.clip(X_np[members] @ c_vec, -1.0, 1.0)
        angs = np.arccos(dots)
        chords = np.linalg.norm(X_np[members] - c_vec[None, :], axis=1)

        new_cid = len(active_clusters)
        active_clusters.append(cj)
        centroids_list.append(c_vec)
        cluster_members.append(members)
        cluster_chord_radii.append(float(chords.max()) + 1e-12)
        cluster_ang_radii.append(float(angs.max()) + 1e-12)
        item_ang_radii[members] = angs + 1e-12
        item_cluster_idx[members] = new_cid

    C_mat = np.stack(centroids_list, axis=0)  # [C_act, d]
    R_chord = np.array(cluster_chord_radii, dtype=np.float64)
    R_ang = np.array(cluster_ang_radii, dtype=np.float64)
    cluster_sizes = np.array([m.size for m in cluster_members], dtype=np.int64)

    # Coarse query-to-centroid cosines & angles [n_q, C_act]
    q_c_cos = np.clip(Q_np @ C_mat.T, -1.0, 1.0)
    q_c_ang = np.arccos(q_c_cos)

    # Exact upper bounds for every (query, cluster) pair
    ub_cluster_cs = q_c_cos + R_chord[None, :]
    ub_cluster_sph = np.cos(np.maximum(0.0, q_c_ang - R_ang[None, :]))

    # Online Zarc cluster traversal (visit clusters in descending q^T c_j order,
    # maintain running exact top-k threshold tau_k_cur, certify-exclude whenever ub < tau_k_cur)
    pruned_cs_total = 0
    pruned_sph_total = 0
    pruned_item_sph_total = 0
    recall_sph_hits = 0.0
    recall_cs_hits = 0.0
    recall_item_hits = 0.0

    for qi in range(n_q):
        order = np.argsort(-q_c_cos[qi])

        # 1. Cluster-level Spherical Triangle-Inequality Certified Exclusion
        scored_vals: List[float] = []
        scored_ids: List[int] = []
        pruned_docs_sph = 0
        tau_cur = -2.0
        for cid in order:
            if len(scored_vals) >= k_eff and ub_cluster_sph[qi, cid] < tau_cur - 1e-12:
                pruned_docs_sph += int(cluster_sizes[cid])
                continue
            m = cluster_members[cid]
            sims = sim_exact[qi, m]
            scored_vals.extend(sims.tolist())
            scored_ids.extend(m.tolist())
            if len(scored_vals) >= k_eff:
                arr = np.asarray(scored_vals, dtype=np.float64)
                tau_cur = float(np.partition(arr, len(arr) - k_eff)[len(arr) - k_eff])
        pruned_sph_total += pruned_docs_sph
        arr_v = np.asarray(scored_vals, dtype=np.float64)
        arr_i = np.asarray(scored_ids, dtype=np.int64)
        top_local = np.lexsort((arr_i, -arr_v))[:k_eff]
        found_set = set(int(arr_i[j]) for j in top_local)
        recall_sph_hits += len(found_set & gt_topk_sets[qi]) / float(k_eff)

        # 2. Cluster-level Cauchy-Schwarz Chord Bound Certified Exclusion
        scored_vals_cs: List[float] = []
        scored_ids_cs: List[int] = []
        pruned_docs_cs = 0
        tau_cur_cs = -2.0
        for cid in order:
            if len(scored_vals_cs) >= k_eff and ub_cluster_cs[qi, cid] < tau_cur_cs - 1e-12:
                pruned_docs_cs += int(cluster_sizes[cid])
                continue
            m = cluster_members[cid]
            sims = sim_exact[qi, m]
            scored_vals_cs.extend(sims.tolist())
            scored_ids_cs.extend(m.tolist())
            if len(scored_vals_cs) >= k_eff:
                arr = np.asarray(scored_vals_cs, dtype=np.float64)
                tau_cur_cs = float(np.partition(arr, len(arr) - k_eff)[len(arr) - k_eff])
        pruned_cs_total += pruned_docs_cs
        arr_v = np.asarray(scored_vals_cs, dtype=np.float64)
        arr_i = np.asarray(scored_ids_cs, dtype=np.int64)
        top_local = np.lexsort((arr_i, -arr_v))[:k_eff]
        found_set = set(int(arr_i[j]) for j in top_local)
        recall_cs_hits += len(found_set & gt_topk_sets[qi]) / float(k_eff)

        # 3. Per-Item Spherical Triangle-Inequality Bound Certified Exclusion
        scored_vals_it: List[float] = []
        scored_ids_it: List[int] = []
        pruned_docs_it = 0
        tau_cur_it = -2.0
        for cid in order:
            if len(scored_vals_it) >= k_eff and ub_cluster_sph[qi, cid] < tau_cur_it - 1e-12:
                pruned_docs_it += int(cluster_sizes[cid])
                continue
            m = cluster_members[cid]
            item_ub = np.cos(np.maximum(0.0, q_c_ang[qi, cid] - item_ang_radii[m]))
            if len(scored_vals_it) >= k_eff:
                keep_mask = item_ub >= tau_cur_it - 1e-12
                pruned_docs_it += int((~keep_mask).sum())
                m_eval = m[keep_mask]
            else:
                m_eval = m
            if m_eval.size == 0:
                continue
            sims = sim_exact[qi, m_eval]
            scored_vals_it.extend(sims.tolist())
            scored_ids_it.extend(m_eval.tolist())
            if len(scored_vals_it) >= k_eff:
                arr = np.asarray(scored_vals_it, dtype=np.float64)
                tau_cur_it = float(np.partition(arr, len(arr) - k_eff)[len(arr) - k_eff])
        pruned_item_sph_total += pruned_docs_it
        arr_v = np.asarray(scored_vals_it, dtype=np.float64)
        arr_i = np.asarray(scored_ids_it, dtype=np.int64)
        top_local = np.lexsort((arr_i, -arr_v))[:k_eff]
        found_set = set(int(arr_i[j]) for j in top_local)
        recall_item_hits += len(found_set & gt_topk_sets[qi]) / float(k_eff)

    total_pairs = float(n_q * n_docs)
    cluster_sph_prune = pruned_sph_total / total_pairs
    cluster_cs_prune = pruned_cs_total / total_pairs
    item_sph_prune = pruned_item_sph_total / total_pairs

    recall_sph = recall_sph_hits / float(n_q)
    recall_cs = recall_cs_hits / float(n_q)
    recall_item = recall_item_hits / float(n_q)

    # Hard mathematical soundness assertions (100% exact Recall@10)
    assert recall_sph >= 0.999999, f"Zarc cluster spherical bound broke exactness: {recall_sph}"
    assert recall_cs >= 0.999999, f"Zarc cluster CS bound broke exactness: {recall_cs}"
    assert recall_item >= 0.999999, f"Zarc item spherical bound broke exactness: {recall_item}"

    # ------------------------------------------------------------------
    # Part B: Zarc Orthogonal-Projection Certified Exclusion (`m = 64, 128`)
    # ------------------------------------------------------------------
    # Exact orthonormal PCA basis of corpus X_np (SVD on X_np^T X_np)
    gram = X_np.T @ X_np  # [d, d]
    eigvals, eigvecs = np.linalg.eigh(gram)
    basis_desc = eigvecs[:, ::-1]  # columns ordered by descending energy

    orth_metrics: Dict[str, float] = {}
    for m_dim in orth_dims:
        m_eff = min(int(m_dim), d - 1)
        P = basis_desc[:, :m_eff]  # [d, m_eff]
        Qp = Q_np @ P  # [n_q, m_eff]
        Xp = X_np @ P  # [n_docs, m_eff]

        rq = np.sqrt(np.maximum(0.0, 1.0 - np.sum(Qp * Qp, axis=1)))  # [n_q]
        rx = np.sqrt(np.maximum(0.0, 1.0 - np.sum(Xp * Xp, axis=1)))  # [n_docs]

        proj_sim = Qp @ Xp.T  # [n_q, n_docs]
        # Exact Cauchy-Schwarz upper bound with tiny float64 safety slack
        ub_orth = proj_sim + np.outer(rq, rx) + 1e-12

        # Online seed-top-k screening (no oracle): evaluate exact sims of top-k by proj_sim,
        # compute online tau_k, then certify-exclude every doc with ub_orth < tau_k
        pruned_orth_total = 0
        recall_orth_hits = 0.0
        for qi in range(n_q):
            seed_idx = np.argpartition(-proj_sim[qi], k_eff - 1)[:k_eff]
            seed_sims = sim_exact[qi, seed_idx]
            tau_seed = float(seed_sims.min())
            survivors = np.where(ub_orth[qi] >= tau_seed - 1e-12)[0]
            # Ensure seed set is included in evaluated set
            eval_set = np.union1d(survivors, seed_idx)
            pruned_orth_total += n_docs - int(eval_set.size)

            ev_sims = sim_exact[qi, eval_set]
            top_local = np.lexsort((eval_set, -ev_sims))[:k_eff]
            found_set = set(int(eval_set[j]) for j in top_local)
            recall_orth_hits += len(found_set & gt_topk_sets[qi]) / float(k_eff)

        recall_orth = recall_orth_hits / float(n_q)
        assert recall_orth >= 0.999999, f"Zarc orth-{m_dim} bound broke exactness: {recall_orth}"
        prune_orth = pruned_orth_total / total_pairs
        orth_metrics[f"zarc_orth{m_dim}_prune_rate"] = float(prune_orth)
        orth_metrics[f"zarc_orth{m_dim}_verify_speedup"] = float(1.0 / max(1.0 - prune_orth, 1e-6))
        orth_metrics[f"zarc_orth{m_dim}_energy_captured"] = float(
            np.sum(np.maximum(eigvals[::-1][:m_eff], 0.0)) / max(np.sum(np.maximum(eigvals, 0.0)), 1e-12)
        )

    out: Dict[str, float] = {
        "top1_vs_top50_margin": top1_vs_top50_margin,
        "top1_vs_top10_margin": top1_vs_top10_margin,
        "top10_threshold_mean": top10_threshold_mean,
        "zarc_cluster_sph_prune_rate": float(cluster_sph_prune),
        "zarc_cluster_cs_prune_rate": float(cluster_cs_prune),
        "zarc_item_sph_prune_rate": float(item_sph_prune),
        "zarc_cluster_sph_speedup": float(1.0 / max(1.0 - cluster_sph_prune, 1e-6)),
        "zarc_item_sph_speedup": float(1.0 / max(1.0 - item_sph_prune, 1e-6)),
        "zarc_mean_cluster_radius_deg": float(np.degrees(np.mean(R_ang))),
        "zarc_verified_exact_recall10": float(min(recall_sph, recall_cs, recall_item)),
    }
    out.update(orth_metrics)
    return out


# ============================================================================
# Full Multi-Benchmark Evaluator
# ============================================================================


def evaluate_model_on_benchmarks(
    model_key: str,
    display_name: str,
    model: nn.Module,
    tokenizer: Any,
    benchmarks: Dict[str, Dict[str, Any]],
    device: torch.device,
    *,
    query_prefix: str,
    eval_batch_size: int = 128,
    eval_max_len_query: int = 128,
    eval_max_len_doc: int = 512,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate a model zero-shot on SciFact & NFCorpus + Zarc Exact-Pruning Geometry Audit."""
    t0 = time.time()
    n_params = (
        model.count_parameters()
        if hasattr(model, "count_parameters")
        else sum(p.numel() for p in model.parameters())
    )
    d_model = int(getattr(model, "d_model", 384))
    eff_depth = int(getattr(model, "effective_depth", 0))

    bench_results: Dict[str, Dict[str, float]] = {}
    for bkey, bdata in benchmarks.items():
        tb = time.time()
        q_embs = encode_texts(
            model,
            tokenizer,
            bdata["query_texts"],
            device,
            batch_size=eval_batch_size,
            max_length=eval_max_len_query,
            prefix=query_prefix,
        )
        d_embs = encode_texts(
            model,
            tokenizer,
            bdata["doc_texts"],
            device,
            batch_size=eval_batch_size,
            max_length=eval_max_len_doc,
            prefix="",
        )

        # Official vectorized retrieval + isotropic geometry metrics (on GPU if available)
        ret_metrics = compute_retrieval_metrics(
            q_embs.to(device),
            d_embs.to(device),
            bdata["qrels"],
            ks=(1, 5, 10, 50),
            seed=seed,
        )
        ret_metrics["effective_rank_ratio"] = float(ret_metrics["effective_rank"] / float(d_model))

        # Exact IEEE-754 float64 Zarc Certified-Exclusion Geometry Audit
        zarc_metrics = compute_zarc_geometry_audit(
            q_embs,
            d_embs,
            k=10,
            n_clusters=64,
            orth_dims=(64, 128, 192),
            seed=seed,
        )
        merged = {**ret_metrics, **zarc_metrics}
        merged["eval_seconds"] = round(time.time() - tb, 2)
        bench_results[bkey] = merged

        print(
            f"[eval] {display_name:<42s} | {bkey:<8s} | "
            f"nDCG@10={merged['nDCG@10']:.4f} MRR@10={merged['MRR@10']:.4f} "
            f"R@10={merged['Recall@10']:.4f} R@50={merged['Recall@50']:.4f} | "
            f"erank={merged['effective_rank']:.1f}/{d_model} "
            f"aniso={merged['anisotropy_mean_cos']:.4f} "
            f"m1-50={merged['top1_vs_top50_margin']:.4f} | "
            f"Zarc-Clust={100.0*merged['zarc_cluster_sph_prune_rate']:.1f}% "
            f"Zarc-Item={100.0*merged['zarc_item_sph_prune_rate']:.1f}% "
            f"Zarc-Orth64={100.0*merged['zarc_orth64_prune_rate']:.1f}% "
            f"(exactR@10={merged['zarc_verified_exact_recall10']:.4f})"
        )

    avg_ndcg10 = float(np.mean([bench_results[k]["nDCG@10"] for k in benchmarks]))
    avg_mrr10 = float(np.mean([bench_results[k]["MRR@10"] for k in benchmarks]))
    avg_r10 = float(np.mean([bench_results[k]["Recall@10"] for k in benchmarks]))
    avg_r50 = float(np.mean([bench_results[k]["Recall@50"] for k in benchmarks]))
    avg_erank = float(np.mean([bench_results[k]["effective_rank"] for k in benchmarks]))
    avg_aniso = float(np.mean([bench_results[k]["anisotropy_mean_cos"] for k in benchmarks]))
    avg_zarc_item = float(np.mean([bench_results[k]["zarc_item_sph_prune_rate"] for k in benchmarks]))
    avg_zarc_clust = float(np.mean([bench_results[k]["zarc_cluster_sph_prune_rate"] for k in benchmarks]))
    avg_zarc_orth64 = float(np.mean([bench_results[k]["zarc_orth64_prune_rate"] for k in benchmarks]))
    avg_zarc_orth128 = float(np.mean([bench_results[k]["zarc_orth128_prune_rate"] for k in benchmarks]))

    return {
        "key": model_key,
        "display_name": display_name,
        "num_params": int(n_params),
        "params_millions": round(n_params / 1e6, 2),
        "d_model": d_model,
        "effective_depth": eff_depth,
        "query_prefix": query_prefix,
        "total_eval_seconds": round(time.time() - t0, 2),
        "benchmarks": bench_results,
        "macro_avg": {
            "nDCG@10": avg_ndcg10,
            "MRR@10": avg_mrr10,
            "Recall@10": avg_r10,
            "Recall@50": avg_r50,
            "effective_rank": avg_erank,
            "anisotropy_mean_cos": avg_aniso,
            "zarc_cluster_sph_prune_rate": avg_zarc_clust,
            "zarc_item_sph_prune_rate": avg_zarc_item,
            "zarc_orth64_prune_rate": avg_zarc_orth64,
            "zarc_orth128_prune_rate": avg_zarc_orth128,
        },
    }


# ============================================================================
# Shared Iso-Data Training Loop (Arms 1, 2, 3)
# ============================================================================


def _mask_tokens_for_jepa_view(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mask_token_id: int,
    special_ids: Tuple[int, ...],
    mask_prob: float = 0.20,
) -> torch.Tensor:
    """Create a masked second semantic view of passage tokens for Multi-View JEPA."""
    masked = input_ids.clone()
    valid = attention_mask.bool()
    for sid in special_ids:
        valid = valid & (input_ids != sid)
    drop_mask = valid & (torch.rand_like(input_ids, dtype=torch.float32) < mask_prob)
    masked[drop_mask] = int(mask_token_id)
    return masked


def build_deterministic_batch_schedule(
    num_examples: int,
    steps: int,
    batch_size: int,
    seed: int,
) -> List[List[int]]:
    """Build ONE identical batch index schedule shared across Arms 1, 2, and 3."""
    rng = np.random.default_rng(seed)
    order: List[int] = []
    while len(order) < steps * batch_size:
        perm = rng.permutation(num_examples).tolist()
        order.extend(perm)
    batches: List[List[int]] = []
    for s in range(steps):
        batches.append(order[s * batch_size : (s + 1) * batch_size])
    return batches


def train_arm(
    arm_key: str,
    display_name: str,
    model: RecurrentDepthJEPAEmbedder,
    tokenizer: Any,
    train_pairs: Sequence[Tuple[str, str, str]],
    batch_schedule: Sequence[Sequence[int]],
    device: torch.device,
    *,
    query_prefix: str,
    lr_backbone: float,
    lr_aux: float,
    use_queue_sadl_sigreg: bool,
    use_multiview_jepa: bool,
    lambda_sadl: float = 1.0,
    lambda_sigreg: float = 0.15,
    lambda_jepa: float = 0.25,
    queue_size: int = 2048,
    every_k: int = 4,
    max_len_query: int = 96,
    max_len_doc: int = 256,
    log_every: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train one arm on the exact shared iso-data batch schedule."""
    set_seed(seed)
    model = model.to(device)
    model.train()

    steps = len(batch_schedule)
    warmup_steps = max(1, int(0.10 * steps))
    use_bf16 = device.type == "cuda"

    queue_reg: Optional[QueueSADLSIGReg] = None
    if use_queue_sadl_sigreg:
        queue_reg = QueueSADLSIGReg(
            d_model=model.d_model,
            queue_size=queue_size,
            every_k=every_k,
        ).to(device)

    jepa_pred: Optional[PlatonicJEPAPredictor] = None
    if use_multiview_jepa:
        jepa_pred = PlatonicJEPAPredictor(d_model=model.d_model).to(device)

    # Separate parameter groups so newly initialized recurrent gates & JEPA heads wake up cleanly
    # while warm-started backbone layers stay at a gentle, identical lr_backbone across Arm 1 & Arm 3.
    backbone_params: List[nn.Parameter] = []
    aux_params: List[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name in ("loop_gate", "loop_emb"):
            aux_params.append(p)
        else:
            backbone_params.append(p)
    if queue_reg is not None:
        aux_params.extend([p for p in queue_reg.parameters() if p.requires_grad])
    if jepa_pred is not None:
        aux_params.extend([p for p in jepa_pred.parameters() if p.requires_grad])

    param_groups: List[Dict[str, Any]] = [{"params": backbone_params, "lr": lr_backbone, "weight_decay": 0.01}]
    if aux_params:
        param_groups.append({"params": aux_params, "lr": lr_aux, "weight_decay": 0.01})

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)

    def lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(warmup_steps)
        prog = float(cur_step - warmup_steps) / float(max(steps - warmup_steps, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    mask_token_id = getattr(tokenizer, "mask_token_id", None)
    if mask_token_id is None:
        mask_token_id = 103
    special_ids = tuple(
        int(x)
        for x in (
            getattr(tokenizer, "cls_token_id", 101),
            getattr(tokenizer, "sep_token_id", 102),
            getattr(tokenizer, "pad_token_id", 0),
        )
        if x is not None
    )

    t0 = time.time()
    history: List[Dict[str, float]] = []
    all_trainable = backbone_params + aux_params

    print(
        f"\n[train] Starting {display_name} | params={model.count_parameters()/1e6:.2f}M "
        f"| eff_depth={model.effective_depth}L | steps={steps} | B={len(batch_schedule[0])} "
        f"| lr_bb={lr_backbone:.1e} | lr_aux={lr_aux:.1e} "
        f"| QueueSADL+SIGReg={use_queue_sadl_sigreg} | MultiViewJEPA={use_multiview_jepa}"
    )

    for step_idx, batch_idxs in enumerate(batch_schedule):
        q_texts = [
            f"{query_prefix}{train_pairs[i][0]}" if query_prefix else train_pairs[i][0]
            for i in batch_idxs
        ]
        p_texts = [train_pairs[i][1] for i in batch_idxs]

        q_enc = tokenizer(
            q_texts,
            padding=True,
            truncation=True,
            max_length=max_len_query,
            return_tensors="pt",
        )
        p_enc = tokenizer(
            p_texts,
            padding=True,
            truncation=True,
            max_length=max_len_doc,
            return_tensors="pt",
        )

        q_ids = q_enc["input_ids"].to(device, non_blocking=True)
        q_mask = q_enc["attention_mask"].to(device, non_blocking=True)
        q_tti = q_enc.get("token_type_ids")
        if q_tti is not None:
            q_tti = q_tti.to(device, non_blocking=True)

        p_ids = p_enc["input_ids"].to(device, non_blocking=True)
        p_mask = p_enc["attention_mask"].to(device, non_blocking=True)
        p_tti = p_enc.get("token_type_ids")
        if p_tti is not None:
            p_tti = p_tti.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            H_q, Z_q = model.forward_pre_norm(q_ids, attention_mask=q_mask, token_type_ids=q_tti)
            H_p, Z_p = model.forward_pre_norm(p_ids, attention_mask=p_mask, token_type_ids=p_tti)

            if use_multiview_jepa and jepa_pred is not None:
                loss_nce_jepa, loss_nce, loss_jepa_cross = symmetric_infonce_loss(
                    Z_q,
                    Z_p,
                    logit_scale=20.0,
                    h_view1=H_q,
                    h_view2=H_p,
                    jepa_predictor=jepa_pred,
                    jepa_weight=lambda_jepa,
                    jepa_symmetric=True,
                    return_components=True,
                )
                # Second semantic view: 20% masked passage -> unmasked passage latent prediction
                p_ids_masked = _mask_tokens_for_jepa_view(p_ids, p_mask, mask_token_id, special_ids, mask_prob=0.20)
                H_p_masked, _ = model.forward_pre_norm(p_ids_masked, attention_mask=p_mask, token_type_ids=p_tti)
                loss_jepa_mask = jepa_pred.compute_loss(H_p_masked, H_p, symmetric=False)
                loss_jepa = 0.5 * (loss_jepa_cross + loss_jepa_mask)
                total_loss = loss_nce + lambda_jepa * loss_jepa
            else:
                loss_nce = symmetric_infonce_loss(Z_q, Z_p, logit_scale=20.0)
                loss_jepa = loss_nce.new_zeros(())
                total_loss = loss_nce

        is_log_step = ((step_idx + 1) % log_every == 0) or (step_idx == 0) or (step_idx == steps - 1)

        if queue_reg is not None:
            H_both = torch.cat([H_q, H_p], dim=0)
            loss_sadl, loss_sigreg, sadl_stats = queue_reg(
                H_both,
                step=step_idx,
                log_stats=is_log_step,
                update_queue=True,
            )
            total_loss = total_loss + lambda_sadl * loss_sadl + lambda_sigreg * loss_sigreg
        else:
            loss_sadl = loss_nce.new_zeros(())
            loss_sigreg = loss_nce.new_zeros(())
            sadl_stats = {}

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if is_log_step:
            entry: Dict[str, float] = {
                "step": float(step_idx + 1),
                "total_loss": float(total_loss.detach().item()),
                "loss_nce": float(loss_nce.detach().item()),
                "loss_jepa": float(loss_jepa.detach().item()),
                "loss_sadl": float(loss_sadl.detach().item()),
                "loss_sigreg": float(loss_sigreg.detach().item()),
                "lr": float(scheduler.get_last_lr()[0]),
                "elapsed_s": round(time.time() - t0, 2),
            }
            if model.mode == "warm_bge" and model.loop_gate is not None:
                gates = torch.tanh(model.loop_gate.detach()).cpu().tolist()
                entry["loop_gate_tanh_abs_mean"] = float(np.mean(np.abs(gates)))
            for k_s, v_s in sadl_stats.items():
                entry[k_s] = float(v_s)
            history.append(entry)
            gate_str = (
                f" | gate={entry['loop_gate_tanh_abs_mean']:.4f}"
                if "loop_gate_tanh_abs_mean" in entry
                else ""
            )
            print(
                f"  [{arm_key}] step {step_idx+1:4d}/{steps} | "
                f"tot={entry['total_loss']:.4f} nce={entry['loss_nce']:.4f} "
                f"jepa={entry['loss_jepa']:.4f} sadl={entry['loss_sadl']:.4f} "
                f"sig={entry['loss_sigreg']:.4f}{gate_str} | "
                f"lr={entry['lr']:.2e} | {entry['elapsed_s']:.1f}s"
            )

    train_seconds = round(time.time() - t0, 2)
    final_gates = (
        torch.tanh(model.loop_gate.detach()).cpu().tolist()
        if (model.mode == "warm_bge" and model.loop_gate is not None)
        else []
    )
    return {
        "arm_key": arm_key,
        "train_seconds": train_seconds,
        "steps": steps,
        "batch_size": len(batch_schedule[0]),
        "lr_backbone": lr_backbone,
        "lr_aux": lr_aux,
        "use_queue_sadl_sigreg": use_queue_sadl_sigreg,
        "use_multiview_jepa": use_multiview_jepa,
        "final_loop_gate_tanh": final_gates,
        "history": history,
    }


# ============================================================================
# Publication-Grade 4-Panel Figure Generation
# ============================================================================


def render_comparison_figure(
    results: List[Dict[str, Any]],
    out_path: pathlib.Path,
) -> None:
    """Render crisp 2x2 publication figure covering MTEB retrieval, isotropy, and Zarc pruning."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.alpha": 0.6,
        }
    )

    short_labels = {
        "baseline_minilm_23m": "MiniLM-L6\n(23M)",
        "baseline_bge_small_33m": "BGE-Small\n(33M)",
        "baseline_bge_large_335m": "BGE-Large\n(335M, 10×)",
        "arm1_standard_33m": "Arm 1: Std\nInfoNCE (33M)",
        "arm2_jepa_scratch_31m": "Arm 2: JEPA\nScratch (31M)",
        "arm3_jepa_warm_33m": "Arm 3: JEPA\nWarm 16L (33M)",
    }
    palette = {
        "baseline_minilm_23m": "#94A3B8",
        "baseline_bge_small_33m": "#64748B",
        "baseline_bge_large_335m": "#334155",
        "arm1_standard_33m": "#F59E0B",
        "arm2_jepa_scratch_31m": "#0EA5E9",
        "arm3_jepa_warm_33m": "#10B981",
    }

    labels = [short_labels.get(r["key"], r["display_name"]) for r in results]
    colors = [palette.get(r["key"], "#2563EB") for r in results]
    x = np.arange(len(results))

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")

    # ------------------------------------------------------------------
    # Panel A: Official MTEB Scientific Retrieval nDCG@10 (SciFact & NFCorpus)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    w = 0.36
    sf_ndcg = [r["benchmarks"]["scifact"]["nDCG@10"] for r in results]
    nf_ndcg = [r["benchmarks"]["nfcorpus"]["nDCG@10"] for r in results]

    b1 = ax.bar(x - w / 2, sf_ndcg, width=w, label="mteb/scifact (300 claims / 5,183 docs)", color="#0F766E", edgecolor="#0F172A", linewidth=0.6)
    b2 = ax.bar(x + w / 2, nf_ndcg, width=w, label="mteb/nfcorpus (323 queries / 3,633 docs)", color="#3B82F6", edgecolor="#0F172A", linewidth=0.6)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_title("A. Zero-Shot Official MTEB Scientific Retrieval (nDCG@10)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Official nDCG@10 (higher is better)")
    ax.set_ylim(0.0, max(max(sf_ndcg), max(nf_ndcg)) + 0.14)
    ax.grid(axis="y")
    ax.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", fontsize=8.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel B: Isotropic Cone Geometry (Effective Rank Ratio & Anisotropy)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    erank_sf = [r["benchmarks"]["scifact"]["effective_rank"] for r in results]
    erank_ratio_sf = [100.0 * r["benchmarks"]["scifact"]["effective_rank_ratio"] for r in results]
    aniso_sf = [r["benchmarks"]["scifact"]["anisotropy_mean_cos"] for r in results]

    bars = ax.bar(x, erank_ratio_sf, width=0.52, color=colors, edgecolor="#0F172A", linewidth=0.7, alpha=0.9)
    for idx, (bar, er, ratio) in enumerate(zip(bars, erank_sf, erank_ratio_sf)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            ratio + 1.4,
            f"{ratio:.1f}%\n({er:.0f}d)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )

    ax.set_title("B. SciFact Corpus Isotropic Cone Audit (Rank Utilization & Anisotropy)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Effective Rank / Dim (% — higher = more isotropic)", color="#0F172A")
    ax.set_ylim(0.0, min(115.0, max(erank_ratio_sf) + 22.0))
    ax.grid(axis="y")
    ax.spines["top"].set_visible(False)

    ax2 = ax.twinx()
    ax2.plot(x, aniso_sf, color="#DC2626", marker="D", markersize=6.5, linewidth=2.0, label="Mean Pairwise Cosine (Anisotropy ↓)")
    for xi, ai in zip(x, aniso_sf):
        ax2.text(xi, ai + 0.03, f"{ai:.2f}", color="#B91C1C", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_ylabel("Mean Pairwise Cosine (lower = less narrow-cone)", color="#B91C1C")
    ax2.set_ylim(min(-0.05, min(aniso_sf) - 0.08), max(0.85, max(aniso_sf) + 0.14))
    ax2.spines["top"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="#FEF2F2", fontsize=8.2)

    # ------------------------------------------------------------------
    # Panel C: Zarc Certified-Exclusion Exact Pruning Rate (100% Exact R@10)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    w3 = 0.25
    z_clust = [100.0 * r["benchmarks"]["scifact"]["zarc_cluster_sph_prune_rate"] for r in results]
    z_item = [100.0 * r["benchmarks"]["scifact"]["zarc_item_sph_prune_rate"] for r in results]
    z_orth = [100.0 * r["benchmarks"]["scifact"]["zarc_orth128_prune_rate"] for r in results]

    c1 = ax.bar(x - w3, z_clust, width=w3, label="Zarc Cluster Triangle-Ineq (C=64)", color="#7C3AED", edgecolor="#0F172A", linewidth=0.5)
    c2 = ax.bar(x, z_item, width=w3, label="Zarc Per-Item Spherical Bound (C=64)", color="#059669", edgecolor="#0F172A", linewidth=0.5)
    c3 = ax.bar(x + w3, z_orth, width=w3, label="Zarc Orthogonal Projection (m=128)", color="#EA580C", edgecolor="#0F172A", linewidth=0.5)

    for bars in (c1, c2, c3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold")

    ax.set_title("C. Zarc Certified-Exclusion Pruning on SciFact (100.0% Exact Recall@10)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Exact Corpus Pruned (%) — verified float64 R@10 = 1.00")
    ax.set_ylim(0.0, 108.0)
    ax.grid(axis="y")
    ax.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", fontsize=8.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel D: Retrieval Quality vs Top-1/Top-50 Margin & Zarc Speedup
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    margins = [r["benchmarks"]["scifact"]["top1_vs_top50_margin"] for r in results]
    ndcgs = [r["benchmarks"]["scifact"]["nDCG@10"] for r in results]
    eranks = [r["benchmarks"]["scifact"]["effective_rank"] for r in results]
    z_items = [100.0 * r["benchmarks"]["scifact"]["zarc_item_sph_prune_rate"] for r in results]

    sizes = [max(90.0, e * 1.4) for e in eranks]
    ax.scatter(margins, ndcgs, s=sizes, c=colors, edgecolors="#0F172A", linewidths=1.2, alpha=0.92, zorder=4)

    for r, mx, ny, zp, er in zip(results, margins, ndcgs, z_items, eranks):
        lbl = short_labels.get(r["key"], r["display_name"]).replace("\n", " ")
        ax.annotate(
            f"{lbl}\nZarc={zp:.1f}% | eRank={er:.0f}",
            xy=(mx, ny),
            xytext=(8, -6 if ny > 0.65 else 8),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.88),
        )

    ax.set_title("D. SciFact Accuracy vs Top-1/Top-50 Margin (Bubble = Effective Rank)")
    ax.set_xlabel("Mean (cos(q, top-1) − cos(q, top-50)) Margin (wider = easier exact pruning)")
    ax.set_ylabel("SciFact Official nDCG@10")
    x_pad = max(0.02, 0.22 * (max(margins) - min(margins) + 1e-4))
    y_pad = max(0.05, 0.18 * (max(ndcgs) - min(ndcgs) + 1e-4))
    ax.set_xlim(min(margins) - x_pad * 0.5, max(margins) + x_pad * 1.6)
    ax.set_ylim(max(0.0, min(ndcgs) - y_pad), min(1.0, max(ndcgs) + y_pad))
    ax.grid(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Track 4 (GPU 3): Official MTEB Scientific Retrieval (SciFact + NFCorpus) & Zarc Certified-Exclusion Geometry Audit",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=200)
    plt.close(fig)
    print(f"[fig] Saved comparison figure -> {out_path}")


# ============================================================================
# Main Orchestrator
# ============================================================================


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 4: Official MTEB Scientific Retrieval + Zarc Geometry Audit")
    p.add_argument("--steps", type=int, default=1200, help="Iso-data training steps for Arms 1, 2, 3")
    p.add_argument("--batch-size", type=int, default=128, help="Batch size for Arms 1, 2, 3")
    p.add_argument("--n-nli", type=int, default=20000, help="Clean all-nli entailment pairs to sample")
    p.add_argument("--n-nq", type=int, default=20000, help="Clean natural-questions pairs to sample")
    p.add_argument("--sciq-repeat", type=int, default=2, help="Upsampling factor for allenai/sciq pairs")
    p.add_argument("--lr-warm", type=float, default=2e-5, help="Backbone LR for warm-started Arms 1 & 3")
    p.add_argument("--lr-aux", type=float, default=5e-4, help="LR for newly initialized JEPA/loop heads")
    p.add_argument("--lr-scratch", type=float, default=4e-4, help="LR for Arm 2 (Scratch 16L)")
    p.add_argument("--lambda-sadl", type=float, default=1.0, help="Weight on Exact Queue-SADL loss")
    p.add_argument("--lambda-sigreg", type=float, default=0.15, help="Weight on Epps-Pulley SIGReg loss")
    p.add_argument("--lambda-jepa", type=float, default=0.25, help="Weight on Multi-View Platonic JEPA loss")
    p.add_argument("--eval-batch-size", type=int, default=128, help="Batch size during MTEB encoding")
    p.add_argument("--seed", type=int, default=42, help="Global deterministic seed")
    p.add_argument("--out-dir", type=str, default=str(OUT_DIR_DEFAULT), help="Output artifacts directory")
    p.add_argument("--cache-dir", type=str, default=str(CACHE_DIR_DEFAULT), help="HF dataset cache directory")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_suite_start = time.time()
    set_seed(args.seed)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = pathlib.Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("==========================================================================")
    print("Track 4 (GPU 3): Official MTEB Scientific Retrieval + Zarc Geometry Audit")
    print(f"Device: {device} ({gpu_name}) | PyTorch {torch.__version__}")
    print(f"Steps: {args.steps} | Batch: {args.batch_size} | Seed: {args.seed}")
    print(f"Output Dir: {out_dir}")
    print("==========================================================================")

    from transformers import AutoTokenizer

    # 1. Load live official MTEB benchmarks (SciFact & NFCorpus)
    benchmarks: Dict[str, Dict[str, Any]] = {
        "scifact": load_mteb_retrieval_benchmark("scifact", cache_dir),
        "nfcorpus": load_mteb_retrieval_benchmark("nfcorpus", cache_dir),
    }

    # 2. Build clean non-overlapping training pool + programmatically audit zero overlap
    train_pairs, train_source_stats = load_clean_training_pairs(
        cache_dir,
        n_nli=args.n_nli,
        n_nq=args.n_nq,
        sciq_repeat=args.sciq_repeat,
        seed=args.seed,
    )
    overlap_audit = audit_zero_overlap(train_pairs, benchmarks)

    # Single shared deterministic batch schedule for strict iso-data parity across Arms 1, 2, 3
    batch_schedule = build_deterministic_batch_schedule(
        num_examples=len(train_pairs),
        steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    all_results: List[Dict[str, Any]] = []
    train_logs: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Baseline 0a: sentence-transformers/all-MiniLM-L6-v2 (22.7M)
    # ------------------------------------------------------------------
    print("\n--- Evaluating Baseline 0a: sentence-transformers/all-MiniLM-L6-v2 (22.7M) ---")
    tok_minilm = AutoTokenizer.from_pretrained(BASELINE_MINILM_ID)
    m_minilm = HFBaselineEmbedder(BASELINE_MINILM_ID, pooling="mean", query_prefix="").to(device)
    res_0a = evaluate_model_on_benchmarks(
        "baseline_minilm_23m",
        "Baseline 0a: all-MiniLM-L6-v2 (22.7M)",
        m_minilm,
        tok_minilm,
        benchmarks,
        device,
        query_prefix="",
        eval_batch_size=args.eval_batch_size,
        seed=args.seed,
    )
    all_results.append(res_0a)
    del m_minilm, tok_minilm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Baseline 0b: BAAI/bge-small-en-v1.5 (33.4M)
    # ------------------------------------------------------------------
    print("\n--- Evaluating Baseline 0b: BAAI/bge-small-en-v1.5 (33.4M) ---")
    tok_bge = AutoTokenizer.from_pretrained(BASELINE_BGE_SMALL_ID)
    m_bge_small = HFBaselineEmbedder(BASELINE_BGE_SMALL_ID, pooling="cls", query_prefix=BGE_QUERY_PREFIX).to(device)
    res_0b = evaluate_model_on_benchmarks(
        "baseline_bge_small_33m",
        "Baseline 0b: BAAI/bge-small-en-v1.5 (33.4M)",
        m_bge_small,
        tok_bge,
        benchmarks,
        device,
        query_prefix=BGE_QUERY_PREFIX,
        eval_batch_size=args.eval_batch_size,
        seed=args.seed,
    )
    all_results.append(res_0b)
    del m_bge_small
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Baseline 0c: BAAI/bge-large-en-v1.5 (335M, 10x larger!)
    # ------------------------------------------------------------------
    print("\n--- Evaluating Baseline 0c: BAAI/bge-large-en-v1.5 (335M, 10x) ---")
    tok_bge_large = AutoTokenizer.from_pretrained(BASELINE_BGE_LARGE_ID)
    m_bge_large = HFBaselineEmbedder(BASELINE_BGE_LARGE_ID, pooling="cls", query_prefix=BGE_QUERY_PREFIX).to(device)
    res_0c = evaluate_model_on_benchmarks(
        "baseline_bge_large_335m",
        "Baseline 0c: BAAI/bge-large-en-v1.5 (335M)",
        m_bge_large,
        tok_bge_large,
        benchmarks,
        device,
        query_prefix=BGE_QUERY_PREFIX,
        eval_batch_size=max(32, args.eval_batch_size // 2),
        seed=args.seed,
    )
    all_results.append(res_0c)
    del m_bge_large, tok_bge_large
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Arm 1: Standard-33M (bge-small warm-start, 12L, InfoNCE only)
    # ------------------------------------------------------------------
    print("\n--- Training & Evaluating Arm 1: Standard-33M (Warm BGE, InfoNCE only) ---")
    arm1_model = RecurrentDepthJEPAEmbedder(
        mode="warm_bge",
        model_name=BASELINE_BGE_SMALL_ID,
        use_recurrent_depth=False,
    )
    train_logs["arm1_standard_33m"] = train_arm(
        "arm1_standard_33m",
        "Arm 1: Standard-33M (Warm + InfoNCE)",
        arm1_model,
        tok_bge,
        train_pairs,
        batch_schedule,
        device,
        query_prefix=BGE_QUERY_PREFIX,
        lr_backbone=args.lr_warm,
        lr_aux=args.lr_aux,
        use_queue_sadl_sigreg=False,
        use_multiview_jepa=False,
        seed=args.seed,
    )
    res_arm1 = evaluate_model_on_benchmarks(
        "arm1_standard_33m",
        "Arm 1: Standard-33M (InfoNCE only)",
        arm1_model,
        tok_bge,
        benchmarks,
        device,
        query_prefix=BGE_QUERY_PREFIX,
        eval_batch_size=args.eval_batch_size,
        seed=args.seed,
    )
    all_results.append(res_arm1)
    del arm1_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Arm 2: JEPA-Embed-33M (Scratch, RecDepth-16L + Queue-SADL + SIGReg + InfoNCE)
    # ------------------------------------------------------------------
    print("\n--- Training & Evaluating Arm 2: JEPA-Embed-33M (Scratch, 16L RecDepth) ---")
    arm2_model = RecurrentDepthJEPAEmbedder(
        mode="scratch",
        vocab_size=int(tok_bge.vocab_size),
        d_model=384,
        n_head=6,
        d_ff=1536,
        max_len=512,
        n_prelude=2,
        n_core=4,
        n_coda=2,
        n_loops=3,  # 2 + 4*3 + 2 = 16L effective depth
    )
    train_logs["arm2_jepa_scratch_31m"] = train_arm(
        "arm2_jepa_scratch_31m",
        "Arm 2: JEPA-Embed-33M (Scratch 16L)",
        arm2_model,
        tok_bge,
        train_pairs,
        batch_schedule,
        device,
        query_prefix="",
        lr_backbone=args.lr_scratch,
        lr_aux=args.lr_scratch,
        use_queue_sadl_sigreg=True,
        use_multiview_jepa=False,
        lambda_sadl=args.lambda_sadl,
        lambda_sigreg=args.lambda_sigreg,
        seed=args.seed,
    )
    res_arm2 = evaluate_model_on_benchmarks(
        "arm2_jepa_scratch_31m",
        "Arm 2: JEPA-Embed-33M (Scratch 16L)",
        arm2_model,
        tok_bge,
        benchmarks,
        device,
        query_prefix="",
        eval_batch_size=args.eval_batch_size,
        seed=args.seed,
    )
    all_results.append(res_arm2)
    del arm2_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Arm 3: JEPA-Embed-33M (Warm + RecDepth-16L + Queue-SADL + SIGReg + Multi-View JEPA)
    # ------------------------------------------------------------------
    print("\n--- Training & Evaluating Arm 3: JEPA-Embed-33M (Warm + 16L RecDepth + Queue-SADL + SIGReg + Multi-View JEPA) ---")
    arm3_model = RecurrentDepthJEPAEmbedder(
        mode="warm_bge",
        model_name=BASELINE_BGE_SMALL_ID,
        use_recurrent_depth=True,
        n_loops=2,  # 4 prelude + 4*2 core + 4 coda = 16L effective depth
    )
    train_logs["arm3_jepa_warm_33m"] = train_arm(
        "arm3_jepa_warm_33m",
        "Arm 3: JEPA-Embed-33M (Warm 16L + SADL + SIGReg + JEPA)",
        arm3_model,
        tok_bge,
        train_pairs,
        batch_schedule,
        device,
        query_prefix=BGE_QUERY_PREFIX,
        lr_backbone=args.lr_warm,
        lr_aux=args.lr_aux,
        use_queue_sadl_sigreg=True,
        use_multiview_jepa=True,
        lambda_sadl=args.lambda_sadl,
        lambda_sigreg=args.lambda_sigreg,
        lambda_jepa=args.lambda_jepa,
        seed=args.seed,
    )
    res_arm3 = evaluate_model_on_benchmarks(
        "arm3_jepa_warm_33m",
        "Arm 3: JEPA-Embed-33M (Warm 16L + Full)",
        arm3_model,
        tok_bge,
        benchmarks,
        device,
        query_prefix=BGE_QUERY_PREFIX,
        eval_batch_size=args.eval_batch_size,
        seed=args.seed,
    )
    all_results.append(res_arm3)

    # Save Arm 3 checkpoint cleanly
    ckpt_path = out_dir / "jepa_embed_33m_warm_track4.pt"
    torch.save(
        {
            "model_state_dict": arm3_model.state_dict(),
            "config": {
                "mode": "warm_bge",
                "model_name": BASELINE_BGE_SMALL_ID,
                "use_recurrent_depth": True,
                "n_loops": 2,
                "effective_depth": arm3_model.effective_depth,
                "d_model": arm3_model.d_model,
                "query_prefix": BGE_QUERY_PREFIX,
                "num_params": arm3_model.count_parameters(),
            },
            "eval_results": res_arm3,
            "train_summary": {
                "steps": args.steps,
                "batch_size": args.batch_size,
                "lr_backbone": args.lr_warm,
                "lr_aux": args.lr_aux,
                "lambda_sadl": args.lambda_sadl,
                "lambda_sigreg": args.lambda_sigreg,
                "lambda_jepa": args.lambda_jepa,
                "final_loop_gate_tanh": train_logs["arm3_jepa_warm_33m"]["final_loop_gate_tanh"],
            },
        },
        str(ckpt_path),
    )
    print(f"[ckpt] Saved Arm 3 checkpoint -> {ckpt_path}")

    # ------------------------------------------------------------------
    # Save Full JSON Report & Crisp 4-Panel Figure
    # ------------------------------------------------------------------
    fig_path = out_dir / "fig_track4_mteb_scifact_geometry.png"
    render_comparison_figure(all_results, fig_path)

    report = {
        "track": "track4_mteb_scifact_geometry",
        "hardware": {
            "device": str(device),
            "gpu_name": gpu_name,
            "pytorch_version": torch.__version__,
        },
        "protocol": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "lr_warm": args.lr_warm,
            "lr_aux": args.lr_aux,
            "lr_scratch": args.lr_scratch,
            "lambda_sadl": args.lambda_sadl,
            "lambda_sigreg": args.lambda_sigreg,
            "lambda_jepa": args.lambda_jepa,
            "train_sources": HF_TRAIN_SOURCES,
            "train_source_counts": train_source_stats,
            "eval_benchmarks": {
                k: {
                    "repo_id": v["repo_id"],
                    "num_queries": v["num_queries"],
                    "num_docs": v["num_docs"],
                    "num_qrels": v["num_qrels"],
                    "score_grades": v["score_grades"],
                }
                for k, v in benchmarks.items()
            },
            "zero_overlap_audit": overlap_audit,
        },
        "models": all_results,
        "training_logs": train_logs,
        "artifacts": {
            "report_json": str(out_dir / "track4_mteb_scifact_report.json"),
            "figure_png": str(fig_path),
            "arm3_checkpoint": str(ckpt_path),
        },
        "total_wall_seconds": round(time.time() - t_suite_start, 2),
    }

    report_path = out_dir / "track4_mteb_scifact_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[report] Saved JSON report -> {report_path}")

    # Print clean summary table to stdout / run.log
    print("\n==========================================================================================")
    print(f"TRACK 4 SUMMARY (Total Wall-Clock: {report['total_wall_seconds']:.1f}s)")
    print("==========================================================================================")
    hdr = f"{'Model':<38s} | {'SF nDCG':>7s} | {'NF nDCG':>7s} | {'Avg':>6s} | {'eRank':>6s} | {'Aniso':>6s} | {'Z-Item':>7s} | {'Z-O64':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for r in all_results:
        sf = r["benchmarks"]["scifact"]
        nf = r["benchmarks"]["nfcorpus"]
        avg = r["macro_avg"]
        print(
            f"{r['display_name'][:38]:<38s} | "
            f"{sf['nDCG@10']:7.4f} | {nf['nDCG@10']:7.4f} | {avg['nDCG@10']:6.4f} | "
            f"{sf['effective_rank']:6.1f} | {sf['anisotropy_mean_cos']:6.3f} | "
            f"{100.0*sf['zarc_item_sph_prune_rate']:6.1f}% | {100.0*sf['zarc_orth64_prune_rate']:6.1f}%"
        )
    print("==========================================================================================")


if __name__ == "__main__":
    main()

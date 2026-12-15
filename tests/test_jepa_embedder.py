"""Unit tests for RecurrentDepthJEPAEmbedder, QueueSADLSIGReg, InfoNCE, and retrieval metrics."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import BertConfig, BertModel

from split_jepa.jepa_embedder import (
    PlatonicJEPAPredictor,
    QueueSADLSIGReg,
    RecurrentDepthJEPAEmbedder,
    compute_retrieval_metrics,
    jepa_prediction_loss,
    symmetric_infonce_loss,
)
from split_jepa.sadl_sigreg import ExactSADLLoss


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 1. Scratch Mode (~30-34M params, 16L effective depth, forward/backward)
# ---------------------------------------------------------------------------


def test_scratch_param_count_and_effective_depth():
    model = RecurrentDepthJEPAEmbedder(
        mode="scratch",
        vocab_size=30522,
        d_model=384,
        n_head=6,
        d_ff=1536,
        max_len=512,
        n_prelude=2,
        n_core=4,
        n_coda=2,
        n_loops=3,
    )
    n_params = model.count_parameters()
    assert 30_000_000 <= n_params <= 34_000_000, f"Expected ~30-34M params, got {n_params:,}"
    assert model.effective_depth == 16  # 2 + 4*3 + 2


def test_scratch_forward_backward_and_loop_scaling():
    torch.manual_seed(0)
    # Compact scratch config for fast CPU/GPU forward+backward test
    model = RecurrentDepthJEPAEmbedder(
        mode="scratch",
        vocab_size=512,
        d_model=64,
        n_head=4,
        d_ff=256,
        max_len=32,
        n_prelude=2,
        n_core=4,
        n_coda=2,
        n_loops=3,
    ).to(DEVICE)

    input_ids = torch.randint(1, 512, (4, 16), device=DEVICE)
    attention_mask = torch.tensor(
        [
            [1] * 16,
            [1] * 12 + [0] * 4,
            [1] * 8 + [0] * 8,
            [1] * 4 + [0] * 12,
        ],
        device=DEVICE,
    )

    H, Z = model.forward_pre_norm(input_ids, attention_mask)
    assert H.shape == (4, 64)
    assert Z.shape == (4, 64)
    assert torch.isfinite(H).all() and torch.isfinite(Z).all()
    assert torch.allclose(Z.norm(dim=-1), torch.ones(4, device=DEVICE), atol=1e-5)

    # `forward()` must match `Z` from `forward_pre_norm()`
    Z_direct = model(input_ids, attention_mask)
    assert torch.allclose(Z, Z_direct, atol=1e-6)

    # Backward through both H and Z reaches every parameter (prelude, core, coda, inject, loop_emb, pool)
    loss = H.pow(2).mean() + (Z @ Z.T).mean()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"
    assert model.loop_emb.grad.norm().item() > 0.0
    assert model.inject.weight.grad.norm().item() > 0.0

    # Test-time loop scaling override (n_loops=1 vs 3 vs 4)
    model.eval()
    with torch.no_grad():
        z1 = model(input_ids, attention_mask, n_loops=1)
        z3 = model(input_ids, attention_mask, n_loops=3)
        z4 = model(input_ids, attention_mask, n_loops=4)
    assert z1.shape == z3.shape == z4.shape == (4, 64)
    assert not torch.allclose(z1, z3, atol=1e-4)
    assert not torch.allclose(z3, z4, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. QueueSADLSIGReg: Rank Stability, Lazy Scheduling, Zero Sync, Exact Math
# ---------------------------------------------------------------------------


def test_queue_sadl_rank_stability_and_fifo_wraparound():
    torch.manual_seed(7)
    D = 128
    Q = 512  # N = Q + B > D even with small batch B = 32
    B = 32
    reg = QueueSADLSIGReg(d_model=D, queue_size=Q, every_k=1, num_slices=256).to(DEVICE)

    # Warm up queue past capacity (20 * 32 = 640 > 512) to exercise circular wrap-around
    last_batch = None
    for step in range(20):
        H = torch.randn(B, D, device=DEVICE, requires_grad=True)
        loss_sadl, loss_sigreg, stats = reg(H, step=step, log_stats=(step == 19))
        assert torch.isfinite(loss_sadl) and torch.isfinite(loss_sigreg)
        (loss_sadl + 0.1 * loss_sigreg).backward()
        assert H.grad is not None and torch.isfinite(H.grad).all()
        last_batch = H.detach().float()

    assert reg.filled_size == Q
    assert stats["effective_n"] == float(Q + B)
    assert stats["queue_filled"] == float(Q)
    assert stats["sadl_f_exc_h"] > 0.90
    assert stats["sadl_k_over_q"] > 0.75
    iso_loss_val = loss_sadl.item()

    # Verify latest enqueued batch sits at the tail of the circular buffer
    ptr = reg._queue_ptr
    stored = reg.queue_h[ptr - B : ptr] if ptr >= B else reg.queue_h[-B:]
    assert torch.allclose(stored, last_batch, atol=1e-6)

    # Verify mean-offset collapse fires SADL strongly when queue holds collapsed vectors
    reg.reset_queue()
    assert reg.filled_size == 0
    for _ in range(16):
        reg.enqueue(10.0 + 0.01 * torch.randn(B, D, device=DEVICE))
    H_col = (10.0 + 0.01 * torch.randn(B, D, device=DEVICE)).requires_grad_(True)
    loss_col, loss_sig, stats_col = reg(H_col, step=0, log_stats=True)
    loss_col.backward()
    assert torch.isfinite(loss_col) and torch.isfinite(loss_sig)
    assert loss_col.item() > 10.0 * iso_loss_val and loss_col.item() > 0.5, (
        f"Queue-SADL must fire strongly on mean-offset collapse, got {stats_col}"
    )
    assert stats_col["sadl_f_exc_h"] < 0.05
    assert stats_col["sadl_k"] < stats_col["sadl_q"]
    assert H_col.grad is not None and torch.isfinite(H_col.grad).all()
    assert H_col.grad.norm().item() > 0.0

    # Verify default 2048-vector queue at d_model=384 solves small-batch (B=32 < 384) rank starvation
    reg_384 = QueueSADLSIGReg(d_model=384, queue_size=2048, every_k=4, num_slices=256).to(DEVICE)
    reg_384.enqueue(torch.randn(2048, 384, device=DEVICE))
    H_small = torch.randn(32, 384, device=DEVICE, requires_grad=True)
    l_s, l_r, st_384 = reg_384(H_small, step=0, log_stats=True)
    (l_s + 0.1 * l_r).backward()
    assert st_384["effective_n"] == 2080.0
    assert st_384["sadl_f_exc_h"] > 0.90
    assert torch.isfinite(H_small.grad).all()


def test_queue_sadl_lazy_scheduling_and_zero_item_sync(monkeypatch):
    torch.manual_seed(11)
    reg = QueueSADLSIGReg(d_model=64, queue_size=256, every_k=4, num_slices=128).to(DEVICE)

    # Track any `.item()` calls during hot forward (`log_stats=False`)
    item_calls = []
    orig_item = torch.Tensor.item

    def tracked_item(self, *args, **kwargs):
        item_calls.append(self.shape)
        return orig_item(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "item", tracked_item)

    results = []
    for step in range(8):
        H = torch.randn(16, 64, device=DEVICE, requires_grad=True)
        loss_sadl, loss_sigreg, stats = reg(H, step=step, log_stats=False)
        results.append((step, loss_sadl, loss_sigreg, stats))

    # Zero `.item()` GPU->CPU syncs in hot forward across BOTH active and skipped steps!
    assert len(item_calls) == 0, f"Unexpected .item() calls in hot forward: {item_calls}"

    # Restore `.item` before assertions
    monkeypatch.setattr(torch.Tensor, "item", orig_item)

    # Queue must have received ALL 8 batches (8 * 16 = 128) even on lazy-skipped steps
    assert reg.filled_size == 128

    for step, loss_sadl, loss_sigreg, stats in results:
        assert stats == {}
        if step % 4 == 0:
            assert loss_sigreg.item() > 0.0
        else:
            assert loss_sadl.item() == 0.0 and loss_sigreg.item() == 0.0


def test_queue_sadl_matches_exact_sadl_and_state_dict_roundtrip():
    torch.manual_seed(19)
    reg = QueueSADLSIGReg(d_model=64, queue_size=128, every_k=1, num_slices=128).to(DEVICE)
    reg.enqueue(torch.randn(96, 64, device=DEVICE))

    H = (3.0 + 0.05 * torch.randn(32, 64, device=DEVICE)).requires_grad_(True)
    H_all = torch.cat([H.float(), reg.queue_h[:96]], dim=0)

    reg.eval()
    Z_all = reg.projector(H_all)
    g1 = torch.Generator(device=DEVICE).manual_seed(123)
    g2 = torch.Generator(device=DEVICE).manual_seed(123)

    loss_sadl_q, loss_sig_q, _ = reg(H, step=0, log_stats=False, update_queue=False, generator=g1)
    loss_sig_ref, q_reg_ref = reg.sigreg(Z_all, generator=g2)
    ref_sadl = ExactSADLLoss().to(DEVICE)
    loss_sadl_ref, _ = ref_sadl(H_all, Z_all, q_reg_ref)

    assert torch.allclose(loss_sig_q, loss_sig_ref, atol=1e-6)
    assert torch.allclose(loss_sadl_q, loss_sadl_ref, atol=1e-6)

    # Checkpoint save / load restores queue counters accurately
    sd = copy.deepcopy(reg.state_dict())
    reg2 = QueueSADLSIGReg(d_model=64, queue_size=128, every_k=1, num_slices=128).to(DEVICE)
    reg2.load_state_dict(sd)
    assert reg2.filled_size == 96
    assert torch.equal(reg2.queue_h, reg.queue_h)


# ---------------------------------------------------------------------------
# 3. Warm-Start BGE Mode: Exact Bit-for-Bit Step-0 Equivalence on Tiny Mock BERT
# ---------------------------------------------------------------------------


def _make_tiny_bert(num_layers: int = 12, hidden_size: int = 48) -> BertModel:
    torch.manual_seed(101)
    cfg = BertConfig(
        vocab_size=512,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        intermediate_size=hidden_size * 2,
        max_position_embeddings=64,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    return BertModel(cfg)


@pytest.mark.parametrize("n_loops,expected_depth", [(2, 16), (3, 20)])
def test_warm_bge_zero_init_exact_equivalence_and_gradient_flow(n_loops, expected_depth):
    base_bert = _make_tiny_bert(num_layers=12, hidden_size=48).to(DEVICE).eval()

    # Arm 1: Standard 12-layer BERT baseline
    arm1 = RecurrentDepthJEPAEmbedder(
        mode="warm_bge",
        use_recurrent_depth=False,
        backbone=copy.deepcopy(base_bert),
    ).to(DEVICE).eval()
    assert arm1.effective_depth == 12

    # Arm 3: Recurrent-depth warm-started JEPA embedder (layers 4..7 looped)
    arm3 = RecurrentDepthJEPAEmbedder(
        mode="warm_bge",
        use_recurrent_depth=True,
        n_loops=n_loops,
        backbone=copy.deepcopy(base_bert),
    ).to(DEVICE).eval()
    assert arm3.effective_depth == expected_depth
    assert torch.equal(arm3.loop_gate.detach(), torch.zeros(n_loops - 1, device=DEVICE))

    torch.manual_seed(5)
    input_ids = torch.randint(0, 512, (4, 14), device=DEVICE)
    attention_mask = torch.tensor(
        [
            [1] * 14,
            [1] * 10 + [0] * 4,
            [1] * 7 + [0] * 7,
            [1] * 3 + [0] * 11,
        ],
        device=DEVICE,
    )

    with torch.no_grad():
        ref_H = base_bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        ref_Z = F.normalize(ref_H, p=2, dim=-1)

        arm1_H, arm1_Z = arm1.forward_pre_norm(input_ids, attention_mask)
        arm3_H, arm3_Z = arm3.forward_pre_norm(input_ids, attention_mask)

    # Exact bit-for-bit identity at step 0!
    assert torch.equal(arm1_H, ref_H), f"Arm1 H drift: {(arm1_H - ref_H).abs().max().item()}"
    assert torch.equal(arm1_Z, ref_Z), f"Arm1 Z drift: {(arm1_Z - ref_Z).abs().max().item()}"
    assert torch.equal(arm3_H, ref_H), f"Arm3 H drift at step 0: {(arm3_H - ref_H).abs().max().item()}"
    assert torch.equal(arm3_Z, ref_Z), f"Arm3 Z drift at step 0: {(arm3_Z - ref_Z).abs().max().item()}"

    # Step-0 backward must produce non-zero finite gradients on `loop_gate` so loops open smoothly
    arm3.train()
    H_train, Z_train = arm3.forward_pre_norm(input_ids, attention_mask)
    target = torch.randn_like(Z_train)
    loss = F.mse_loss(Z_train, target)
    loss.backward()
    assert arm3.loop_gate.grad is not None and torch.isfinite(arm3.loop_gate.grad).all()
    assert arm3.loop_gate.grad.abs().min().item() > 0.0, "loop_gate must receive non-zero grad at step 0"

    # After one optimizer step opening loop_gate, outputs diverge cleanly and loop_emb gets grads
    with torch.no_grad():
        arm3.loop_gate.add_(0.1 * arm3.loop_gate.grad.sign())
    arm3.zero_grad()
    _, Z_after = arm3.forward_pre_norm(input_ids, attention_mask)
    assert not torch.allclose(Z_after, ref_Z, atol=1e-5)
    F.mse_loss(Z_after, target).backward()
    assert arm3.loop_emb.grad is not None and arm3.loop_emb.grad.norm().item() > 0.0


def test_warm_bge_exact_33m_config_param_count():
    # Match exact BAAI/bge-small-en-v1.5 architecture config without network download
    bge_cfg = BertConfig(
        vocab_size=30522,
        hidden_size=384,
        num_hidden_layers=12,
        num_attention_heads=6,
        intermediate_size=1536,
        max_position_embeddings=512,
    )
    bge_mock = BertModel(bge_cfg)
    arm1 = RecurrentDepthJEPAEmbedder(mode="warm_bge", use_recurrent_depth=False, backbone=bge_mock)
    arm3 = RecurrentDepthJEPAEmbedder(mode="warm_bge", use_recurrent_depth=True, n_loops=3, backbone=bge_mock)

    assert 33_300_000 <= arm1.count_parameters() <= 33_450_000
    assert 33_300_000 <= arm3.count_parameters() <= 33_450_000
    # Recurrent depth adds only 2*(384 + 1) = 770 params over standard 12L BERT!
    assert arm3.count_parameters() - arm1.count_parameters() == 2 * (384 + 1)


# ---------------------------------------------------------------------------
# 4. Symmetric InfoNCE & Multi-View Platonic JEPA Predictor Loss
# ---------------------------------------------------------------------------


def test_symmetric_infonce_and_platonic_jepa_predictor():
    torch.manual_seed(3)
    B, D = 16, 64
    # Orthonormal basis vectors -> cosine = 1 on diagonal, 0 off-diagonal
    basis = torch.linalg.qr(torch.randn(D, D, device=DEVICE)).Q[:B]

    scale = torch.nn.Parameter(torch.tensor(20.0, device=DEVICE))
    loss_perfect = symmetric_infonce_loss(basis, basis, scale)
    # Exact analytical cross-entropy: -log(e^20 / (e^20 + (B-1)*e^0))
    expected_perfect = -math.log(math.exp(20.0) / (math.exp(20.0) + (B - 1)))
    assert abs(loss_perfect.item() - expected_perfect) < 1e-5

    # Symmetry check: loss(q, d) == loss(d, q)
    q = torch.randn(B, D, device=DEVICE, requires_grad=True)
    d = torch.randn(B, D, device=DEVICE, requires_grad=True)
    l_qd = symmetric_infonce_loss(q, d, scale)
    l_dq = symmetric_infonce_loss(d, q, scale)
    assert torch.allclose(l_qd, l_dq, atol=1e-6)
    l_qd.backward()
    assert scale.grad is not None and torch.isfinite(scale.grad) and scale.grad.abs().item() > 0.0

    # Clamp check at [1.0, 50.0]
    loss_hi = symmetric_infonce_loss(basis, basis, 500.0)
    loss_50 = symmetric_infonce_loss(basis, basis, 50.0)
    loss_lo = symmetric_infonce_loss(basis, basis, 0.01)
    loss_1 = symmetric_infonce_loss(basis, basis, 1.0)
    assert torch.allclose(loss_hi, loss_50, atol=1e-6)
    assert torch.allclose(loss_lo, loss_1, atol=1e-6)

    # Multi-view Platonic JEPA predictor (detaches target when symmetric=False)
    predictor = PlatonicJEPAPredictor(d_model=D).to(DEVICE)
    h1 = torch.randn(B, D, device=DEVICE, requires_grad=True)
    h2 = torch.randn(B, D, device=DEVICE, requires_grad=True)
    loss_dir = jepa_prediction_loss(predictor(h1), h2)
    loss_dir.backward()
    assert h1.grad is not None and h1.grad.norm().item() > 0.0
    assert h2.grad is None, "Target h_view2 must be detached in directional JEPA loss"

    # Zero loss when prediction equals target
    assert jepa_prediction_loss(h2.detach(), h2.detach()).item() < 1e-6

    # Combined InfoNCE + Platonic JEPA loss
    total, nce, jepa = symmetric_infonce_loss(
        q.detach(),
        d.detach(),
        20.0,
        h_view1=h1.detach(),
        h_view2=h2.detach(),
        jepa_predictor=predictor,
        jepa_weight=0.25,
        return_components=True,
    )
    assert torch.allclose(total, nce + 0.25 * jepa, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. Exact Retrieval & Isotropic Geometry Metrics (`compute_retrieval_metrics`)
# ---------------------------------------------------------------------------


def test_compute_retrieval_metrics_exact_ndcg_mrr_recall_margin():
    # Construct 12 orthogonal unit document vectors (D=16) so we control exact cosine similarities!
    D = 16
    M = 12
    docs = np.eye(M, D, dtype=np.float32)

    # Query 0: positive is doc 0 (rel=1), ranked #1 (cos=0.9), rest have cos=0.1..0.0
    q0 = np.zeros(D, dtype=np.float32)
    q0[0] = 0.9
    for j in range(1, M):
        q0[j] = 0.01 * (M - j)
    q0 /= np.linalg.norm(q0)

    # Query 1: two positives: doc 2 (rel=2) ranked #2, doc 5 (rel=1) ranked #4
    # Rank order: doc 7 (#1), doc 2 (#2, rel=2), doc 8 (#3), doc 5 (#4, rel=1), ...
    q1 = np.zeros(D, dtype=np.float32)
    q1[7] = 0.80  # #1 (neg)
    q1[2] = 0.60  # #2 (pos, rel=2)
    q1[8] = 0.40  # #3 (neg)
    q1[5] = 0.20  # #4 (pos, rel=1)
    q1 /= np.linalg.norm(q1)

    # Query 2: single positive doc 11 ranked #11 (outside top-10, inside top-50!)
    q2 = np.zeros(D, dtype=np.float32)
    for j in range(11):
        q2[j] = 0.50 - 0.02 * j  # ranks #1..#11 (docs 0..10)
    q2[11] = 0.05  # rank #12 (outside top-10!)
    q2 /= np.linalg.norm(q2)

    queries = np.stack([q0, q1, q2], axis=0)
    qrels = {
        0: {0: 1.0},
        1: {2: 2.0, 5: 1.0},
        2: {11: 1.0},
    }

    metrics_np = compute_retrieval_metrics(queries, docs, qrels, ks=(1, 5, 10, 50))
    metrics_pt = compute_retrieval_metrics(
        torch.from_numpy(queries).to(DEVICE),
        torch.from_numpy(docs).to(DEVICE),
        qrels,
        ks=(1, 5, 10, 50),
    )

    # Exact hand-calculated values:
    # Q0: rank 1 -> nDCG@10 = 1.0, MRR@10 = 1.0, R@1=1, R@5=1, R@10=1, R@50=1
    ndcg_q0 = 1.0
    mrr_q0 = 1.0

    # Q1: rel=2 at rank 2, rel=1 at rank 4
    dcg_q1 = 2.0 / math.log2(2 + 1) + 1.0 / math.log2(4 + 1)
    idcg_q1 = 2.0 / math.log2(1 + 1) + 1.0 / math.log2(2 + 1)
    ndcg_q1 = dcg_q1 / idcg_q1
    mrr_q1 = 1.0 / 2.0  # first relevant at rank 2

    # Q2: positive at rank 12 -> nDCG@10 = 0, MRR@10 = 0, R@1=R@5=R@10=0, R@50=1
    ndcg_q2 = 0.0
    mrr_q2 = 0.0

    expected_ndcg10 = (ndcg_q0 + ndcg_q1 + ndcg_q2) / 3.0
    expected_mrr10 = (mrr_q0 + mrr_q1 + mrr_q2) / 3.0
    expected_r1 = (1.0 + 0.0 + 0.0) / 3.0
    expected_r5 = (1.0 + 1.0 + 0.0) / 3.0
    expected_r10 = (1.0 + 1.0 + 0.0) / 3.0
    expected_r50 = (1.0 + 1.0 + 1.0) / 3.0

    # Exact hand-calculated margin_pos_minus_neg (since M=12 < 50, all non-positive docs are hard negs)
    cos_mat = queries @ docs.T
    m0 = cos_mat[0, 0] - np.mean([cos_mat[0, j] for j in range(M) if j != 0])
    m1 = np.mean([cos_mat[1, 2], cos_mat[1, 5]]) - np.mean(
        [cos_mat[1, j] for j in range(M) if j not in (2, 5)]
    )
    m2 = cos_mat[2, 11] - np.mean([cos_mat[2, j] for j in range(M) if j != 11])
    expected_margin = float((m0 + m1 + m2) / 3.0)

    for metrics in (metrics_np, metrics_pt):
        assert math.isclose(metrics["nDCG@10"], expected_ndcg10, rel_tol=1e-5, abs_tol=1e-6)
        assert math.isclose(metrics["MRR@10"], expected_mrr10, rel_tol=1e-5, abs_tol=1e-6)
        assert math.isclose(metrics["Recall@1"], expected_r1, rel_tol=1e-5, abs_tol=1e-6)
        assert math.isclose(metrics["Recall@5"], expected_r5, rel_tol=1e-5, abs_tol=1e-6)
        assert math.isclose(metrics["Recall@10"], expected_r10, rel_tol=1e-5, abs_tol=1e-6)
        assert math.isclose(metrics["Recall@50"], expected_r50, rel_tol=1e-5, abs_tol=1e-6)
        assert math.isclose(metrics["margin_pos_minus_neg"], expected_margin, rel_tol=1e-5, abs_tol=1e-5)
        # 12 orthogonal unit docs -> effective rank = 11 (centered simplex of 12 orthogonal vectors), anisotropy = 0.0
        assert math.isclose(metrics["anisotropy_mean_cos"], 0.0, abs_tol=1e-6)
        assert math.isclose(metrics["effective_rank"], 11.0, rel_tol=1e-4)


def test_isotropic_geometry_metrics_distinguish_isotropic_vs_collapsed():
    torch.manual_seed(99)
    M, D = 500, 128
    q_dummy = torch.randn(10, D)
    qrels_dummy = {i: [i] for i in range(10)}

    docs_iso = F.normalize(torch.randn(M, D), p=2, dim=-1)
    # Narrow anisotropic cone around a shared mean direction
    mean_dir = F.normalize(torch.ones(1, D), p=2, dim=-1)
    docs_cone = F.normalize(mean_dir + 0.1 * torch.randn(M, D), p=2, dim=-1)

    m_iso = compute_retrieval_metrics(q_dummy, docs_iso, qrels_dummy, seed=42)
    m_cone = compute_retrieval_metrics(q_dummy, docs_cone, qrels_dummy, seed=42)

    assert m_iso["effective_rank"] > 90.0
    assert abs(m_iso["anisotropy_mean_cos"]) < 0.05
    assert m_cone["anisotropy_mean_cos"] > 0.40
    assert m_iso["anisotropy_mean_cos"] < m_cone["anisotropy_mean_cos"]

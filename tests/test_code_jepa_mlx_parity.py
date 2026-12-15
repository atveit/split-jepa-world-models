"""Rigorous PyTorch <-> Native Apple Silicon MLX parity tests for Code-JEPA Tracks 1-3.

Verifies exact mathematical parity (`max_abs_diff < 2e-3` in FP32 AND 100% identical
greedy decoded tokens) between the real PyTorch model classes in:
  1. `scripts/code_track1_svg_generalization.py` (`Split_JEPA_v2_Spatial64`)
  2. `scripts/code_track2_websight_generalization.py` (`RealWebSplitJEPA`)
  3. `scripts/code_track3_python_generalization.py` (`AdaptiveDepthPar4CodeJEPA`)
and the native Apple Silicon MLX modules in `mlx_client/code_jepa_mlx.py`,
including direct `.pt` checkpoint loading (exact Track 1-3 save formats) and `.npz` export.
"""

from __future__ import annotations

import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mlx.core as mx
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mlx_client.code_jepa_mlx import (
    MLXAdaptivePar4CodeJEPA,
    MLXRealWebSplitJEPA,
    MLXSplitJEPASVG,
    export_pt_to_mlx_npz,
)
from scripts import code_track1_svg_generalization as track1
from scripts import code_track2_websight_generalization as track2
from scripts import code_track3_python_generalization as track3

PARITY_TOL = 2e-3


# ============================================================================
# Task 1: Split_JEPA_v2_Spatial64 (SVG Visual-Diff) Parity
# ============================================================================
def test_track1_svg_jepa_fp32_parity_and_pt_loader(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(101)
    # Real Split_JEPA_v2_Spatial64 class with exact production architecture (44-tok DSL, 8L ViT, 16L emitter)
    pt_model = track1.Split_JEPA_v2_Spatial64(vocab_size=track1.TOKENIZER.vocab_size).eval()

    # Save exact Track 1 `.pt` payload format (FP32 here for tight logit parity check)
    pt_path = tmp_path / "split_jepa_v2_svg_gen_fp32.pt"
    torch.save({"meta": {"model_class": "Split_JEPA_v2_Spatial64"}, "state_dict": pt_model.state_dict()}, pt_path)

    mlx_model, meta = MLXSplitJEPASVG.from_pt(pt_path, dtype=mx.float32)
    assert meta.get("model_class") == "Split_JEPA_v2_Spatial64"

    # Also verify `.npz` export round-trip
    npz_path, n_params = export_pt_to_mlx_npz("svg", pt_path, tmp_path / "svg_mlx", dtype=np.float32)
    assert npz_path.exists() and n_params > 0
    loaded_npz = np.load(npz_path)
    assert "enc_vis.patch_embed.weight" in loaded_npz
    # Conv2d layout converted OIHW (512, 32, 1, 1) -> OHWI (512, 1, 1, 32)
    assert loaded_npz["enc_vis.patch_embed.weight"].shape == (512, 1, 1, 32)

    lat_b = torch.randn(2, 32, 8, 8)
    lat_a = torch.randn(2, 32, 8, 8)
    tok_ids = torch.randint(3, track1.TOKENIZER.vocab_size, (2, track1.TOKENIZER.MAX_LEN))
    tok_ids[:, 0] = track1.TOKENIZER.BOS_ID
    tok_ids[:, 14:] = track1.TOKENIZER.PAD_ID

    with torch.no_grad():
        zb_pt, pb_pt = track1.encode_with_patches(pt_model.enc_vis, lat_b)
        za_pt, pa_pt = track1.encode_with_patches(pt_model.enc_vis, lat_a)
        zc_pt = pt_model.enc_code(tok_ids, pad_id=track1.TOKENIZER.PAD_ID)
        za_hat_pt, delta_hat_pt = pt_model.pred_fwd(zb_pt, zc_pt)
        pref_pt = pt_model.emitter.build_prefix(zb_pt, za_pt, pb_pt, pa_pt)
        logits_pt = pt_model.emitter.forward_from_prefix(pref_pt, tok_ids[:, :-1])
        greedy_pt = pt_model.generate_greedy(lat_b, lat_a)
        dist_pt = (za_hat_pt.float() - za_pt.float()).pow(2).sum(dim=-1).sqrt()

    lat_b_mx = mx.array(lat_b.numpy())
    lat_a_mx = mx.array(lat_a.numpy())
    tok_mx = mx.array(tok_ids.numpy(), dtype=mx.int32)

    zb_mx, pb_mx = mlx_model.encode_visual(lat_b_mx)
    za_mx, pa_mx = mlx_model.encode_visual(lat_a_mx)
    zc_mx = mlx_model.encode_code(tok_mx)
    za_hat_mx, delta_hat_mx = mlx_model.predict_forward_latent(zb_mx, zc_mx)
    pref_mx = mlx_model.emitter.build_prefix(zb_mx, za_mx, pb_mx, pa_mx)
    logits_mx = mlx_model.emitter.forward_from_prefix(pref_mx, tok_mx[:, :-1])
    greedy_mx_recomp = mlx_model.generate_greedy(lat_b_mx, lat_a_mx, use_kv_cache=False)
    greedy_mx_kv = mlx_model.generate_greedy(lat_b_mx, lat_a_mx, use_kv_cache=True)
    dist_mx, _, _ = mlx_model.score_candidates_mode0(zb_mx, za_mx, tok_mx[:, None, :])
    mx.eval(zb_mx, pb_mx, zc_mx, za_hat_mx, delta_hat_mx, pref_mx, logits_mx, greedy_mx_recomp, greedy_mx_kv, dist_mx)

    diff_zb = float(np.max(np.abs(zb_pt.numpy() - np.asarray(zb_mx))))
    diff_pb = float(np.max(np.abs(pb_pt.numpy() - np.asarray(pb_mx))))
    diff_zc = float(np.max(np.abs(zc_pt.numpy() - np.asarray(zc_mx))))
    diff_m0 = float(np.max(np.abs(za_hat_pt.numpy() - np.asarray(za_hat_mx))))
    diff_d0 = float(np.max(np.abs(delta_hat_pt.numpy() - np.asarray(delta_hat_mx))))
    diff_pref = float(np.max(np.abs(pref_pt.numpy() - np.asarray(pref_mx))))
    diff_lg = float(np.max(np.abs(logits_pt.numpy() - np.asarray(logits_mx))))
    diff_dist = float(np.max(np.abs(dist_pt.numpy() - np.asarray(dist_mx[:, 0]))))

    assert diff_zb < PARITY_TOL, f"Track1 enc_vis CLS diff={diff_zb}"
    assert diff_pb < PARITY_TOL, f"Track1 enc_vis patches diff={diff_pb}"
    assert diff_zc < PARITY_TOL, f"Track1 enc_code diff={diff_zc}"
    assert diff_m0 < PARITY_TOL, f"Track1 pred_fwd z_after_hat diff={diff_m0}"
    assert diff_d0 < PARITY_TOL, f"Track1 pred_fwd delta_hat diff={diff_d0}"
    assert diff_pref < PARITY_TOL, f"Track1 emitter prefix diff={diff_pref}"
    assert diff_lg < PARITY_TOL, f"Track1 emitter 16L logits diff={diff_lg}"
    assert diff_dist < PARITY_TOL, f"Track1 Mode 0 L2 score diff={diff_dist}"

    # 100% identical greedy decoded tokens (both full-recompute and KV-cached!)
    assert np.array_equal(greedy_pt.numpy(), np.asarray(greedy_mx_recomp)), "Track1 greedy (recomp) token mismatch"
    assert np.array_equal(greedy_pt.numpy(), np.asarray(greedy_mx_kv)), "Track1 greedy (KV-cache) token mismatch"


# ============================================================================
# Task 2: RealWebSplitJEPA (WebSight 16L HTML/Tailwind) Parity
# ============================================================================
def test_track2_websight_jepa_fp32_parity_and_pt_loader(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(202)
    model_cfg = {
        "d_model": 64,
        "n_head": 4,
        "n_layer_vis": 2,
        "d_txt": 48,
        "n_layer_txt": 2,
        "n_head_txt": 4,
        "n_loops": 3,
        "n_prelude": 2,
        "n_core": 2,
        "n_coda": 2,
        "sigreg_slices": 32,
    }
    max_bytes = 48
    pt_model = track2.RealWebSplitJEPA(max_len=max_bytes, dropout=0.0, **model_cfg).eval()

    # Save exact Track 2 `.pt` payload format (`arch`, `vocab_size`, `max_bytes`, `model_cfg`, `state_dict`)
    pt_path = tmp_path / "split_jepa_websight_16l_fp32.pt"
    torch.save(
        {
            "arch": "RealWebSplitJEPA",
            "vocab_size": track2.VOCAB_SIZE,
            "max_bytes": max_bytes,
            "model_cfg": model_cfg,
            "state_dict": pt_model.state_dict(),
        },
        pt_path,
    )

    mlx_model, meta = MLXRealWebSplitJEPA.from_pt(pt_path, dtype=mx.float32)
    assert meta.get("arch") == "RealWebSplitJEPA"

    # Also verify `.npz` export
    npz_path, n_params = export_pt_to_mlx_npz("websight", pt_path, tmp_path / "websight_mlx", dtype=np.float32)
    assert npz_path.exists() and n_params > 0

    x_vis = torch.randn(2, 32, 8, 8)
    code_ids = torch.randint(32, 126, (2, max_bytes))
    code_ids[:, 32:] = track2.PAD_ID

    with torch.no_grad():
        zv_pt, pv_pt = pt_model.encode_visual(x_vis)
        zc_pt = pt_model.encode_code(code_ids)
        logits_pt = pt_model.forward_logits(x_vis, code_ids)
        gen_pt = pt_model.generate(x_vis, max_len=max_bytes, temperature=0.0)
        cos_pt = F.cosine_similarity(zv_pt.float(), zc_pt.float(), dim=-1)

    x_vis_mx = mx.array(x_vis.numpy())
    code_mx = mx.array(code_ids.numpy(), dtype=mx.int32)

    zv_mx, pv_mx = mlx_model.encode_visual(x_vis_mx)
    zc_mx = mlx_model.encode_code(code_mx)
    logits_mx = mlx_model.forward_logits(x_vis_mx, code_mx)
    gen_mx = mlx_model.generate(x_vis_mx, max_len=max_bytes, temperature=0.0)
    score_mx = mlx_model.score_candidates_mode0(zv_mx, code_mx[:, None, :])
    mx.eval(zv_mx, pv_mx, zc_mx, logits_mx, gen_mx)

    diff_zv = float(np.max(np.abs(zv_pt.numpy() - np.asarray(zv_mx))))
    diff_pv = float(np.max(np.abs(pv_pt.numpy() - np.asarray(pv_mx))))
    diff_zc = float(np.max(np.abs(zc_pt.numpy() - np.asarray(zc_mx))))
    diff_lg = float(np.max(np.abs(logits_pt.numpy() - np.asarray(logits_mx))))
    diff_cos = float(np.max(np.abs(cos_pt.numpy() - score_mx["vis_cos"][:, 0])))

    assert diff_zv < PARITY_TOL, f"Track2 enc_vis CLS diff={diff_zv}"
    assert diff_pv < PARITY_TOL, f"Track2 enc_vis patches diff={diff_pv}"
    assert diff_zc < PARITY_TOL, f"Track2 enc_code diff={diff_zc}"
    assert diff_lg < PARITY_TOL, f"Track2 16L emitter logits diff={diff_lg}"
    assert diff_cos < PARITY_TOL, f"Track2 Mode 0 cosine diff={diff_cos}"

    # 100% identical greedy decoded ASCII bytes!
    assert np.array_equal(gen_pt.numpy(), np.asarray(gen_mx)), "Track2 16L KV-cached greedy token mismatch"


# ============================================================================
# Task 3: AdaptiveDepthPar4CodeJEPA (20L->8L Par4 & Lossless SpecVerify) Parity
# ============================================================================
def test_track3_python_par4_and_specverify_fp32_parity(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(303)
    d_model, n_head, d_ff = 64, 4, 128
    prompt_len, target_len = 48, 24
    pt_model = track3.AdaptiveDepthPar4CodeJEPA(
        d_model=d_model,
        n_head=n_head,
        d_ff=d_ff,
        max_loops=4,
        max_seq_len=prompt_len + target_len,
        prompt_len=prompt_len,
    ).eval()

    # Save exact Track 3 `.pt` payload format (`state_dict_fp16` key with train-only `jepa_pred` stripped)
    sd_lean = {k: v for k, v in pt_model.state_dict().items() if not k.startswith("jepa_pred.")}
    pt_path = tmp_path / "adaptive_par4_code_jepa_fp32.pt"
    torch.save(
        {
            "state_dict_fp16": sd_lean,
            "metadata": {
                "model": "AdaptiveDepthPar4CodeJEPA",
                "d_model": d_model,
                "n_head": n_head,
                "d_ff": d_ff,
                "max_loops": 4,
                "prompt_len": prompt_len,
                "target_len": target_len,
                "vocab_size": track3.VOCAB_SIZE,
            },
        },
        pt_path,
    )

    mlx_model, meta = MLXAdaptivePar4CodeJEPA.from_pt(pt_path, dtype=mx.float32)
    assert meta.get("model") == "AdaptiveDepthPar4CodeJEPA"

    # Verify `.npz` export
    npz_path, n_params = export_pt_to_mlx_npz("python", pt_path, tmp_path / "python_mlx", dtype=np.float32)
    assert npz_path.exists() and n_params > 0

    prefix = torch.randint(0, track3.VOCAB_SIZE - 2, (1, prompt_len))
    prefix_mx = mx.array(prefix.numpy(), dtype=mx.int32)

    with torch.no_grad():
        lg20_pt, h20_pt = pt_model.forward_with_depth(prefix, n_loops=4)
        lg8_pt, h8_pt = pt_model.forward_with_depth(prefix, n_loops=1)
        d0_pt = lg20_pt[:, -1, :].argmax(dim=-1)
        draft_pt = pt_model.par4_draft(h20_pt[:, -1, :], pt_model.tok(d0_pt))

        out_1tok_pt = pt_model.generate_adaptive_1tok_kv(
            prefix, n_new=target_len, prefill_loops=4, decode_loops=1, dtype=torch.float32
        )
        out_par4_pt = pt_model.generate_adaptive_par4_raw_kv(
            prefix, n_new=target_len, prefill_loops=4, decode_loops=1, dtype=torch.float32
        )
        out_spec_pt, stats_pt = pt_model.generate_adaptive_par4_spec_kv(
            prefix, n_new=target_len, prefill_loops=4, decode_loops=1, dtype=torch.float32
        )

    lg20_mx, h20_mx = mlx_model.forward_with_depth(prefix_mx, n_loops=4)
    lg8_mx, h8_mx = mlx_model.forward_with_depth(prefix_mx, n_loops=1)
    d0_mx = mx.argmax(lg20_mx[:, -1, :], axis=-1).astype(mx.int32)
    draft_mx = mlx_model.par4_draft(h20_mx[:, -1, :], mlx_model.tok(d0_mx))

    out_1tok_mx = mlx_model.generate_adaptive_1tok_kv(prefix_mx, n_new=target_len, prefill_loops=4, decode_loops=1)
    out_par4_mx = mlx_model.generate_adaptive_par4_raw_kv(prefix_mx, n_new=target_len, prefill_loops=4, decode_loops=1)
    out_spec_mx, stats_mx = mlx_model.generate_adaptive_par4_spec_kv(
        prefix_mx, n_new=target_len, prefill_loops=4, decode_loops=1
    )
    mx.eval(lg20_mx, h20_mx, lg8_mx, h8_mx, draft_mx, out_1tok_mx, out_par4_mx, out_spec_mx)

    diff_lg20 = float(np.max(np.abs(lg20_pt.numpy() - np.asarray(lg20_mx))))
    diff_h20 = float(np.max(np.abs(h20_pt.numpy() - np.asarray(h20_mx))))
    diff_lg8 = float(np.max(np.abs(lg8_pt.numpy() - np.asarray(lg8_mx))))
    diff_draft = float(np.max(np.abs(draft_pt.numpy() - np.asarray(draft_mx))))

    assert diff_lg20 < PARITY_TOL, f"Track3 20L logits diff={diff_lg20}"
    assert diff_h20 < PARITY_TOL, f"Track3 20L hidden diff={diff_h20}"
    assert diff_lg8 < PARITY_TOL, f"Track3 8L logits diff={diff_lg8}"
    assert diff_draft < PARITY_TOL, f"Track3 Par4 draft logits diff={diff_draft}"

    # 100% identical greedy decoded tokens across ALL 3 decode modes!
    assert np.array_equal(out_1tok_pt.numpy(), np.asarray(out_1tok_mx)), "Track3 1-tok KV mismatch"
    assert np.array_equal(out_par4_pt.numpy(), np.asarray(out_par4_mx)), "Track3 Par4 raw mismatch"
    assert np.array_equal(out_spec_pt.numpy(), np.asarray(out_spec_mx)), "Track3 Par4 SpecVerify mismatch"

    # Mathematically 100% lossless proof inside MLX itself: SpecVerify == 1-tok reference!
    assert np.array_equal(np.asarray(out_1tok_mx), np.asarray(out_spec_mx)), "MLX SpecVerify is not lossless vs 1-tok!"
    assert stats_mx["n_verify_steps"] == stats_pt["n_verify_steps"]
    assert stats_mx["accepted_counts_full"] == stats_pt["accepted_counts_full"]
    assert abs(stats_mx["mean_accepted_full"] - stats_pt["mean_accepted_full"]) < 1e-6


def test_track3_specverify_rollback_multi_accept_lossless() -> None:
    """Exercise partial & full draft acceptance (k in {0, 1, 2, 3}) to verify O(1) KV rollback."""
    torch.manual_seed(404)
    d_model, n_head, d_ff = 64, 4, 128
    prompt_len, target_len = 32, 32
    pt_model = track3.AdaptiveDepthPar4CodeJEPA(
        d_model=d_model,
        n_head=n_head,
        d_ff=d_ff,
        max_loops=4,
        max_seq_len=prompt_len + target_len,
        prompt_len=prompt_len,
    ).eval()

    # Align `par4_draft` to share `head` weights with small adapter perturbation so
    # draft tokens frequently match trunk predictions (exercising k=1,2,3 accept + rollback!).
    with torch.no_grad():
        pt_model.par4_draft.out_head.weight.copy_(pt_model.head.weight)
        for ad in pt_model.par4_draft.adapters:
            ad[3].weight.mul_(0.05)
            ad[3].bias.zero_()
        # Make logits peaky around a small repeating subspace by aligning head rows lightly
        direction = torch.randn(d_model)
        direction = direction - direction.mean()
        pt_model.head.weight[5] = direction * 0.4
        pt_model.par4_draft.out_head.weight[5] = direction * 0.4
        pt_model.head.weight[7] = -direction * 0.4
        pt_model.par4_draft.out_head.weight[7] = -direction * 0.4

    mlx_model = MLXAdaptivePar4CodeJEPA.from_pytorch_model(pt_model, dtype=mx.float32)
    prefix = torch.randint(0, 20, (1, prompt_len))
    prefix_mx = mx.array(prefix.numpy(), dtype=mx.int32)

    with torch.no_grad():
        pt_1tok = pt_model.generate_adaptive_1tok_kv(
            prefix, n_new=target_len, prefill_loops=4, decode_loops=1, dtype=torch.float32
        ).numpy()
        pt_spec, pt_stats = pt_model.generate_adaptive_par4_spec_kv(
            prefix, n_new=target_len, prefill_loops=4, decode_loops=1, dtype=torch.float32
        )

    out_1tok = np.asarray(
        mlx_model.generate_adaptive_1tok_kv(prefix_mx, n_new=target_len, prefill_loops=4, decode_loops=1)
    )
    out_spec, stats = mlx_model.generate_adaptive_par4_spec_kv(
        prefix_mx, n_new=target_len, prefill_loops=4, decode_loops=1
    )
    out_spec_np = np.asarray(out_spec)

    assert np.array_equal(pt_1tok, out_1tok), "MLX 1-tok diverged from PyTorch 1-tok!"
    assert np.array_equal(out_1tok, out_spec_np), "SpecVerify diverged from 1-tok ref during multi-accept rollback!"
    assert np.array_equal(pt_spec.numpy(), out_spec_np), "MLX SpecVerify diverged from PyTorch SpecVerify!"
    assert stats["accepted_counts_full"] == pt_stats["accepted_counts_full"]
    assert stats["mean_accepted_full"] > 1.2, f"Expected multi-token acceptance, got {stats['mean_accepted_full']}"


# ============================================================================
# Exact Production FP16 Checkpoint Save -> Direct MLX FP16 Load Smoke Tests
# ============================================================================
def test_all_three_production_fp16_checkpoint_formats(tmp_path: pathlib.Path) -> None:
    """Verify the exact FP16 checkpoint writers from Tracks 1, 2, and 3 load cleanly into MLX FP16."""
    # 1. Track 1 `save_fp16_checkpoint`
    torch.manual_seed(11)
    m1 = track1.Split_JEPA_v2_Spatial64(vocab_size=track1.TOKENIZER.vocab_size).eval()
    p1 = tmp_path / "split_jepa_v2_svg_gen_fp16.pt"
    track1.save_fp16_checkpoint(m1, p1, {"model_class": "Split_JEPA_v2_Spatial64"})
    mlx1, _ = MLXSplitJEPASVG.from_pt(p1, dtype=mx.float16)
    x1 = mx.random.normal((1, 32, 8, 8)).astype(mx.float16)
    y1 = mlx1.generate_greedy(x1, x1)
    mx.eval(y1)
    assert y1.shape == (1, track1.TOKENIZER.MAX_LEN)

    # 2. Track 2 `save_fp16_checkpoints`
    torch.manual_seed(22)
    cfg2 = {
        "d_model": 64, "n_head": 4, "n_layer_vis": 2, "n_layer_dec": 2,
        "d_txt": 48, "n_layer_txt": 2, "n_head_txt": 4,
        "n_loops": 3, "n_prelude": 2, "n_core": 2, "n_coda": 2, "sigreg_slices": 32,
    }
    m2a = track2.OpenLoopVisionToHTMLAR(max_len=32, d_model=64, n_head=4, n_layer_vis=2, n_layer_dec=2).eval()
    m2b = track2.RealWebSplitJEPA(
        max_len=32, d_model=64, n_head=4, n_layer_vis=2, d_txt=48,
        n_layer_txt=2, n_head_txt=4, n_loops=3, n_prelude=2, n_core=2, n_coda=2, sigreg_slices=32,
    ).eval()
    info2 = track2.save_fp16_checkpoints(
        m2a, m2b, cfg2, 32, {"val_bpb_id": 0.5, "val_bpb_ood": 0.6}, {"val_bpb_id": 0.4, "val_bpb_ood": 0.5}, tmp_path
    )
    mlx2, _ = MLXRealWebSplitJEPA.from_pt(info2["split_jepa_16l_fp16_path"], dtype=mx.float16)
    y2 = mlx2.generate(x1, max_len=32, temperature=0.0)
    mx.eval(y2)
    assert y2.shape == (1, 32)
    assert int(mx.min(y2).item()) >= 32 and int(mx.max(y2).item()) <= 126

    # 3. Track 3 `save_compact_fp16_checkpoint`
    torch.manual_seed(33)
    m3 = track3.AdaptiveDepthPar4CodeJEPA(
        d_model=64, n_head=4, d_ff=128, max_loops=4, max_seq_len=64, prompt_len=40
    ).eval()
    p3 = tmp_path / "adaptive_par4_code_jepa_fp16.pt"
    track3.save_compact_fp16_checkpoint(
        m3,
        p3,
        metadata={
            "model": "AdaptiveDepthPar4CodeJEPA",
            "d_model": 64,
            "n_head": 4,
            "d_ff": 128,
            "max_loops": 4,
            "prompt_len": 40,
            "target_len": 16,
            "vocab_size": track3.VOCAB_SIZE,
        },
    )
    mlx3, _ = MLXAdaptivePar4CodeJEPA.from_pt(p3, dtype=mx.float16)
    pref3 = mx.zeros((1, 40), dtype=mx.int32)
    y3_par4 = mlx3.generate_adaptive_par4_raw_kv(pref3, n_new=16)
    y3_spec, st3 = mlx3.generate_adaptive_par4_spec_kv(pref3, n_new=16)
    mx.eval(y3_par4, y3_spec)
    assert y3_par4.shape == (1, 56)
    assert y3_spec.shape == (1, 56)
    assert st3["n_verify_steps"] >= 1

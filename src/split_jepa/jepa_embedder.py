"""Recurrent-Depth JEPA Text Embedder, Queue-SADL+SIGReg, Symmetric InfoNCE, & Retrieval Metrics.

Implements:
1. `QueueSADLSIGReg`: 2,048-vector circular FIFO queue (detached FP32 buffer) +
   `BatchNormProjector` + `EppsPulleySIGReg` + exact FP32 `ExactSADLLoss` over
   `[current_batch, queue]`, with lazy scheduling (`every_k=4`) and zero `.item()`
   GPU->CPU syncs in hot forward.
2. `RecurrentDepthJEPAEmbedder`:
   - Mode A (`mode="scratch"`, ~31.4M params): 2L prelude -> 4L shared recurrent core
     looped `n_loops=3` times (16L effective depth) with Geiping-style input injection
     -> 2L coda -> attention-masked mean+CLS pooling -> LayerNorm -> L2 norm.
   - Mode B (`mode="warm_bge"`, ~33.4M params): warm-started from `BAAI/bge-small-en-v1.5`
     with `use_recurrent_depth=False` (standard 12L baseline) or `use_recurrent_depth=True`
     (layers 0..3 prelude, middle layers 4..7 looped with zero-initialized gated residual
     injection so step-0 embeddings are bit-for-bit identical to `bge-small-en-v1.5`,
     layers 8..11 coda).
3. `symmetric_infonce_loss`, `PlatonicJEPAPredictor`, and `jepa_prediction_loss`.
4. `compute_retrieval_metrics`: exact vectorized `nDCG@10`, `MRR@10`, `Recall@k`,
   plus isotropic geometry diagnostics (`effective_rank`, `anisotropy_mean_cos`,
   `margin_pos_minus_neg`).
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import BatchNormProjector
from .sadl_sigreg import EppsPulleySIGReg, ExactSADLLoss, _gather_with_grad, effective_rank


# ---------------------------------------------------------------------------
# 1. Queue-SADL + Epps-Pulley SIGReg
# ---------------------------------------------------------------------------


class QueueSADLSIGReg(nn.Module):
    """Circular-FIFO-queued Exact SADL + Epps-Pulley SIGReg regularizer.

    Maintains a `queue_size` (default 2,048) detached FP32 buffer of recent
    backbone representations `H` so covariance estimation satisfies `N > D`
    (e.g. `2048 > 384`), eliminating small-batch rank starvation.

    Supports lazy evaluation (`every_k=4`) while still updating the FIFO queue
    every training step, and performs ZERO `.item()` GPU->CPU syncs during hot
    forward when `log_stats=False`.
    """

    def __init__(
        self,
        d_model: int = 384,
        d_hidden: Optional[int] = None,
        queue_size: int = 2048,
        every_k: int = 4,
        num_slices: int = 1024,
        num_knots: int = 17,
        t_max: float = 3.0,
        snr: float = 9.0,
        ridge: float = 1e-3,
        demand_alpha: float = 0.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if queue_size < 1:
            raise ValueError(f"queue_size must be >= 1, got {queue_size}")
        if every_k < 1:
            raise ValueError(f"every_k must be >= 1, got {every_k}")

        self.d_model = int(d_model)
        self.d_hidden = int(d_hidden) if d_hidden is not None else 2 * self.d_model
        self.queue_size = int(queue_size)
        self.every_k = int(every_k)
        self.eps = float(eps)

        self.projector = BatchNormProjector(d_model=self.d_model, d_hidden=self.d_hidden)
        self.sigreg = EppsPulleySIGReg(num_slices=num_slices, num_knots=num_knots, t_max=t_max)
        self.sadl = ExactSADLLoss(snr=snr, ridge=ridge, demand_alpha=demand_alpha, eps=eps)

        # Detached FP32 circular FIFO queue buffer + checkpoint-persisted counters.
        # Python ints mirror the counters so hot forward never calls `.item()`.
        self.register_buffer("queue_h", torch.zeros(self.queue_size, self.d_model, dtype=torch.float32))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("queue_filled", torch.zeros(1, dtype=torch.long))
        self.register_buffer("step_counter", torch.zeros(1, dtype=torch.long))

        self._queue_ptr: int = 0
        self._queue_filled: int = 0
        self._step: int = 0

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        # Sync Python mirror counters only on checkpoint load (never in hot forward).
        self._queue_ptr = int(self.queue_ptr.item())
        self._queue_filled = int(self.queue_filled.item())
        self._step = int(self.step_counter.item())

    @property
    def filled_size(self) -> int:
        """Number of valid vectors currently stored in the circular FIFO queue."""
        return self._queue_filled

    @torch.no_grad()
    def reset_queue(self) -> None:
        """Clear the FIFO queue and reset pointer/fill counters."""
        self.queue_h.zero_()
        self._queue_ptr = 0
        self._queue_filled = 0
        self.queue_ptr.zero_()
        self.queue_filled.zero_()

    @torch.no_grad()
    def enqueue(self, H: torch.Tensor) -> None:
        """Push detached FP32 backbone vectors `H` (`[B, D]`) into the circular FIFO queue."""
        if H.numel() == 0:
            return
        Hf = H.detach().to(device=self.queue_h.device, dtype=torch.float32)
        B = Hf.shape[0]
        Q = self.queue_size

        if B >= Q:
            self.queue_h.copy_(Hf[-Q:])
            self._queue_ptr = 0
            self._queue_filled = Q
        else:
            ptr = self._queue_ptr
            end = ptr + B
            if end <= Q:
                self.queue_h[ptr:end].copy_(Hf)
            else:
                first = Q - ptr
                self.queue_h[ptr:].copy_(Hf[:first])
                self.queue_h[: B - first].copy_(Hf[first:])
            self._queue_ptr = end % Q
            self._queue_filled = min(Q, self._queue_filled + B)

        # Async CPU->GPU fill (no GPU->CPU synchronization) to keep buffers in sync for checkpoints.
        self.queue_ptr.fill_(self._queue_ptr)
        self.queue_filled.fill_(self._queue_filled)

    def _exact_sadl_no_sync(
        self,
        H_all: torch.Tensor,
        Z_all: torch.Tensor,
        q_reg: torch.Tensor,
        log_stats: bool,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Run exact FP32 SADL using `self.sadl` primitives with zero `.item()` unless `log_stats`."""
        Hf = _gather_with_grad(H_all).float()
        Zf = _gather_with_grad(Z_all.detach()).float()

        Hc = Hf - Hf.mean(dim=0, keepdim=True)
        Zc = Zf - Zf.mean(dim=0, keepdim=True)

        f_exc_h = self.sadl._f_exc(Hf, Hc)
        with torch.no_grad():
            f_exc_z = self.sadl._f_exc(Zf, Zc)
        f_tr = self.sadl._f_tr_cca(Hc, Zc)

        q_r = q_reg.detach().float().clamp(0.0, 1.0)
        alpha = self.sadl.demand_alpha
        eps = self.sadl.eps
        q = (q_r.pow(1.0 - alpha) * f_exc_z.pow(alpha)).clamp(0.0, 1.0)
        k = torch.minimum(f_exc_h, f_tr)

        loss_sadl = F.relu(torch.log(q + eps) - torch.log(k + eps)).pow(2)

        if not log_stats:
            return loss_sadl, {}

        stats = {
            "sadl_loss": float(loss_sadl.detach().item()),
            "sadl_q": float(q.detach().item()),
            "sadl_k": float(k.detach().item()),
            "sadl_q_reg": float(q_r.item()),
            "sadl_f_exc_h": float(f_exc_h.detach().item()),
            "sadl_f_exc_z": float(f_exc_z.detach().item()),
            "sadl_f_tr": float(f_tr.detach().item()),
            "sadl_k_over_q": float((k.detach() / (q.detach() + eps)).item()),
        }
        return loss_sadl, stats

    def forward(
        self,
        H: torch.Tensor,
        step: Optional[int] = None,
        log_stats: bool = False,
        update_queue: Optional[bool] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        """Compute `(loss_sadl, loss_sigreg, stats_dict)` over `[H, queue]`.

        Args:
            H: Raw pre-L2-norm backbone embeddings `[B, D]`.
            step: Optional external global step for lazy scheduling (`step % every_k == 0`).
                When omitted, uses an internal step counter incremented every call.
            log_stats: If `False` (default), returns `{}` with ZERO `.item()` calls.
                If `True`, populates diagnostic floats in `stats_dict`.
            update_queue: Whether to enqueue `H.detach()` after loss computation.
                Defaults to `self.training`.
            generator: Optional PRNG generator passed to `EppsPulleySIGReg`.
        """
        if H.ndim != 2 or H.shape[1] != self.d_model:
            raise ValueError(f"Expected H with shape [B, {self.d_model}], got {tuple(H.shape)}")

        if step is None:
            cur_step = self._step
            self._step += 1
            self.step_counter.fill_(self._step)
        else:
            cur_step = int(step)

        should_update = self.training if update_queue is None else bool(update_queue)
        is_active = (self.every_k <= 1) or (cur_step % self.every_k == 0)

        if not is_active:
            if should_update:
                self.enqueue(H)
            zero = H.new_zeros((), dtype=torch.float32)
            if log_stats:
                return zero, zero, {"sadl_active": 0.0, "queue_filled": float(self._queue_filled)}
            return zero, zero, {}

        with torch.amp.autocast(device_type=H.device.type, enabled=False):
            Hf = H.float()
            filled = self._queue_filled
            if filled > 0:
                q_buf = self.queue_h[:filled] if filled < self.queue_size else self.queue_h
                H_all = torch.cat([Hf, q_buf], dim=0)
            else:
                H_all = Hf

            if H_all.shape[0] < 2:
                if should_update:
                    self.enqueue(H)
                zero = H.new_zeros((), dtype=torch.float32)
                return zero, zero, ({"sadl_active": 0.0, "queue_filled": float(self._queue_filled)} if log_stats else {})

            # Project [current_batch, queue] in FP32 via BatchNormProjector
            Z_all = self.projector(H_all)
            loss_sigreg, q_reg = self.sigreg(Z_all, generator=generator)
            loss_sadl, stats = self._exact_sadl_no_sync(H_all, Z_all, q_reg, log_stats=log_stats)

            if log_stats:
                stats["sigreg_loss"] = float(loss_sigreg.detach().item())
                stats["sadl_active"] = 1.0
                stats["queue_filled"] = float(filled)
                stats["effective_n"] = float(H_all.shape[0])

        # Enqueue AFTER computing losses so current batch is never duplicated in [H, queue]
        if should_update:
            self.enqueue(H)

        return loss_sadl, loss_sigreg, stats


# ---------------------------------------------------------------------------
# 2. Recurrent-Depth JEPA Embedder (Mode A: scratch ~31.4M, Mode B: warm_bge ~33.4M)
# ---------------------------------------------------------------------------


class _SwiGLU(nn.Module):
    """SwiGLU feed-forward network (`d_model -> d_ff -> d_model`)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff)
        self.w_up = nn.Linear(d_model, d_ff)
        self.w_down = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.drop(F.silu(self.w_gate(x)) * self.w_up(x)))


class _RecurrentTransformerBlock(nn.Module):
    """Pre-LN bidirectional Transformer block with SDPA attention and SwiGLU FFN."""

    def __init__(
        self,
        d_model: int = 384,
        n_head: int = 6,
        d_ff: int = 1536,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_head ({n_head})")
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.dropout = float(dropout)

        self.ln_1 = nn.LayerNorm(d_model, eps=1e-5)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.ln_2 = nn.LayerNorm(d_model, eps=1e-5)
        self.ffn = _SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        sdpa_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        h = self.ln_1(x)
        qkv = self.qkv_proj(h).view(B, L, 3, self.n_head, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, L, hd]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=sdpa_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.resid_drop(self.out_proj(attn_out))
        x = x + self.resid_drop(self.ffn(self.ln_2(x)))
        return x


def _bert_extended_attention_mask(
    backbone: nn.Module,
    attention_mask: Optional[torch.Tensor],
    embedding_output: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Compute BERT attention mask compatible with transformers v4, v5.0–5.26, and v5.27+."""
    if hasattr(backbone, "_create_attention_masks"):
        import inspect

        params = inspect.signature(backbone._create_attention_masks).parameters
        kwargs: Dict[str, Any] = {
            "attention_mask": attention_mask,
            "encoder_attention_mask": None,
            "embedding_output": embedding_output,
            "encoder_hidden_states": None,
        }
        if "cache" in params:
            kwargs["cache"] = None
        if "past_key_values" in params:
            kwargs["past_key_values"] = None
        if "position_ids" in params:
            kwargs["position_ids"] = None
        ext_mask, _ = backbone._create_attention_masks(**kwargs)
        return ext_mask
    # Fallback for transformers v4
    if attention_mask is None:
        attention_mask = torch.ones(
            embedding_output.shape[:2],
            device=embedding_output.device,
            dtype=torch.long,
        )
    return backbone.get_extended_attention_mask(
        attention_mask,
        embedding_output.shape[:2],
        embedding_output.device,
    )


def _run_bert_layer(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    ext_attention_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    """Invoke a single HuggingFace `BertLayer` across transformers v4 (tuple) and v5 (Tensor)."""
    out = layer(hidden_states, ext_attention_mask)
    return out[0] if isinstance(out, tuple) else out


class RecurrentDepthJEPAEmbedder(nn.Module):
    """Recurrent-Depth JEPA text embedder supporting scratch (~31.4M) and warm_bge (~33.4M) modes.

    Exposes:
    - `forward_pre_norm(input_ids, attention_mask)` -> `(H, Z)` where `H` is the raw
      pre-L2-norm backbone vector (for `QueueSADLSIGReg` & JEPA predictor) and `Z` is
      the L2-normalized unit vector (for `symmetric_infonce_loss` & cosine retrieval).
    - `forward(input_ids, attention_mask)` -> `Z` (L2-normalized embedding).
    """

    def __init__(
        self,
        mode: str = "scratch",
        # Scratch mode architecture params (~31.44M params at defaults)
        vocab_size: int = 30522,
        d_model: int = 384,
        n_head: int = 6,
        d_ff: int = 1536,
        max_len: int = 512,
        n_prelude: int = 2,
        n_core: int = 4,
        n_coda: int = 2,
        n_loops: int = 3,
        dropout: float = 0.0,
        # Warm-start BGE mode params
        model_name: str = "BAAI/bge-small-en-v1.5",
        use_recurrent_depth: bool = True,
        backbone: Optional[nn.Module] = None,
        warm_prelude_layers: Optional[int] = None,
        warm_core_layers: Optional[int] = None,
    ) -> None:
        super().__init__()
        if mode not in ("scratch", "warm_bge"):
            raise ValueError(f"mode must be 'scratch' or 'warm_bge', got {mode!r}")
        if n_loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {n_loops}")

        self.mode = mode
        self.n_loops = int(n_loops)

        if mode == "scratch":
            self.use_recurrent_depth = True
            self.vocab_size = int(vocab_size)
            self.d_model = int(d_model)
            self.n_head = int(n_head)
            self.d_ff = int(d_ff)
            self.max_len = int(max_len)

            self.tok_emb = nn.Embedding(self.vocab_size, self.d_model)
            self.pos_emb = nn.Parameter(torch.randn(1, self.max_len, self.d_model) * 0.02)
            self.emb_ln = nn.LayerNorm(self.d_model, eps=1e-5)
            self.emb_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

            self.prelude = nn.ModuleList(
                [_RecurrentTransformerBlock(self.d_model, self.n_head, self.d_ff, dropout) for _ in range(n_prelude)]
            )
            self.core = nn.ModuleList(
                [_RecurrentTransformerBlock(self.d_model, self.n_head, self.d_ff, dropout) for _ in range(n_core)]
            )
            self.coda = nn.ModuleList(
                [_RecurrentTransformerBlock(self.d_model, self.n_head, self.d_ff, dropout) for _ in range(n_coda)]
            )

            # Geiping-style input injection: inject(cat([s, e_in])) + loop_emb[r]
            self.inject = nn.Linear(2 * self.d_model, self.d_model)
            self.inject_ln = nn.LayerNorm(self.d_model, eps=1e-5)
            self.loop_emb = nn.Parameter(torch.randn(self.n_loops, 1, self.d_model) * 0.02)

            # Attention-masked mean + CLS pooling -> LayerNorm
            self.pool_proj = nn.Linear(2 * self.d_model, self.d_model)
            self.ln_f = nn.LayerNorm(self.d_model, eps=1e-5)

            self._init_scratch_weights()
        else:
            self.use_recurrent_depth = bool(use_recurrent_depth)
            if backbone is None:
                from transformers import AutoModel

                backbone = AutoModel.from_pretrained(model_name)
            self.backbone = backbone
            self.d_model = int(self.backbone.config.hidden_size)
            self.max_len = int(getattr(self.backbone.config, "max_position_embeddings", 512))
            self.vocab_size = int(self.backbone.config.vocab_size)

            num_layers = len(self.backbone.encoder.layer)
            if num_layers < 3 and self.use_recurrent_depth:
                raise ValueError(
                    f"Recurrent warm_bge requires at least 3 encoder layers, got {num_layers}"
                )

            # For 12-layer BERT: 0..3 prelude (4), 4..7 core (4), 8..11 coda (4).
            p_len = warm_prelude_layers if warm_prelude_layers is not None else num_layers // 3
            c_len = warm_core_layers if warm_core_layers is not None else num_layers // 3
            if p_len < 0 or c_len < 1 or p_len + c_len > num_layers:
                raise ValueError(
                    f"Invalid layer split prelude={p_len}, core={c_len} for {num_layers} layers"
                )
            self._warm_prelude_end = p_len
            self._warm_core_end = p_len + c_len
            self._warm_num_layers = num_layers

            if self.use_recurrent_depth and self.n_loops > 1:
                # Zero-initialized gate for loops r >= 1 guarantees exact bit-for-bit
                # identity to the base BERT model at step 0, while avoiding unused DDP params.
                n_extra = self.n_loops - 1
                self.loop_gate = nn.Parameter(torch.zeros(n_extra))
                self.loop_emb = nn.Parameter(torch.randn(n_extra, 1, self.d_model) * 0.02)
            else:
                self.register_parameter("loop_gate", None)
                self.register_parameter("loop_emb", None)

    def _init_scratch_weights(self) -> None:
        eff_depth = max(self.effective_depth, 1)
        resid_std = 0.02 / math.sqrt(2.0 * eff_depth)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        # Scale residual branch output projections for stable deep recurrence
        for blk_list in (self.prelude, self.core, self.coda):
            for blk in blk_list:
                nn.init.normal_(blk.out_proj.weight, mean=0.0, std=resid_std)
                nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=resid_std)

    @property
    def effective_depth(self) -> int:
        if self.mode == "scratch":
            return len(self.prelude) + len(self.core) * self.n_loops + len(self.coda)
        if not self.use_recurrent_depth:
            return self._warm_num_layers
        prelude_len = self._warm_prelude_end
        core_len = self._warm_core_end - self._warm_prelude_end
        coda_len = self._warm_num_layers - self._warm_core_end
        return prelude_len + core_len * self.n_loops + coda_len

    def count_parameters(self, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def _forward_scratch(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        n_loops: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L = input_ids.shape
        if L > self.max_len:
            input_ids = input_ids[:, : self.max_len]
            if attention_mask is not None:
                attention_mask = attention_mask[:, : self.max_len]
            L = self.max_len

        x = self.tok_emb(input_ids) + self.pos_emb[:, :L, :]
        x = self.emb_drop(self.emb_ln(x))

        sdpa_mask: Optional[torch.Tensor] = None
        if attention_mask is not None:
            # Boolean mask [B, 1, 1, L] where True = valid key token to attend to
            valid = attention_mask.to(dtype=torch.bool)
            # Guard against pathological all-zero rows to prevent NaN softmax
            all_pad = ~valid.any(dim=1, keepdim=True)
            if all_pad.any():
                valid = valid | all_pad
            sdpa_mask = valid[:, None, None, :]

        # 2L Prelude
        e_in = x
        for blk in self.prelude:
            e_in = blk(e_in, sdpa_mask=sdpa_mask)

        # 4L Shared Recurrent Core looped `loops` times with Geiping-style input injection
        loops = self.n_loops if n_loops is None else int(n_loops)
        s = e_in
        max_emb_idx = self.loop_emb.shape[0] - 1
        for r in range(loops):
            emb_r = self.loop_emb[min(r, max_emb_idx)]
            s = self.inject_ln(self.inject(torch.cat([s, e_in], dim=-1))) + emb_r
            for blk in self.core:
                s = blk(s, sdpa_mask=sdpa_mask)

        # 2L Coda
        h = s
        for blk in self.coda:
            h = blk(h, sdpa_mask=sdpa_mask)

        # Attention-masked mean + CLS pooling -> LayerNorm
        cls_vec = h[:, 0, :]
        if attention_mask is not None:
            mask_f = attention_mask.unsqueeze(-1).to(dtype=h.dtype)
            mean_vec = (h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        else:
            mean_vec = h.mean(dim=1)

        H = self.ln_f(self.pool_proj(torch.cat([cls_vec, mean_vec], dim=-1)))
        Z = F.normalize(H, p=2, dim=-1)
        return H, Z

    def _run_bert_slice(
        self,
        hidden_states: torch.Tensor,
        ext_mask: Optional[torch.Tensor],
        start: int,
        end: int,
    ) -> torch.Tensor:
        h = hidden_states
        layers = self.backbone.encoder.layer
        for idx in range(start, end):
            h = _run_bert_layer(layers[idx], h, ext_mask)
        return h

    def _forward_warm_bge(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        n_loops: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        embedding_output = self.backbone.embeddings(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
        )
        ext_mask = _bert_extended_attention_mask(self.backbone, attention_mask, embedding_output)

        if not self.use_recurrent_depth:
            h = self._run_bert_slice(embedding_output, ext_mask, 0, self._warm_num_layers)
        else:
            p_end = self._warm_prelude_end
            c_end = self._warm_core_end
            loops = self.n_loops if n_loops is None else int(n_loops)

            # Prelude: layers 0..3
            h = self._run_bert_slice(embedding_output, ext_mask, 0, p_end)

            # Recurrent middle block: layers 4..7
            # r = 0 is the exact standard forward pass through layers 4..7.
            h = self._run_bert_slice(h, ext_mask, p_end, c_end)

            # r >= 1 uses zero-initialized gated residual loop injection:
            #   h = h + tanh(loop_gate[r-1]) * (loop_block(h + loop_emb[r-1]) - h)
            if loops > 1 and self.loop_gate is not None and self.loop_emb is not None:
                max_idx = self.loop_gate.shape[0] - 1
                for r in range(1, loops):
                    idx = min(r - 1, max_idx)
                    h_loop = self._run_bert_slice(h + self.loop_emb[idx], ext_mask, p_end, c_end)
                    h = h + torch.tanh(self.loop_gate[idx]) * (h_loop - h)

            # Coda: layers 8..11
            h = self._run_bert_slice(h, ext_mask, c_end, self._warm_num_layers)

        # Standard BGE CLS pooling (raw pre-L2-norm H) + L2 normalization (Z)
        H = h[:, 0, :]
        Z = F.normalize(H, p=2, dim=-1)
        return H, Z

    def forward_pre_norm(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        n_loops: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(H, Z)`: raw pre-L2-norm backbone vector `H` and L2-normalized `Z`."""
        if self.mode == "scratch":
            return self._forward_scratch(input_ids, attention_mask=attention_mask, n_loops=n_loops)
        return self._forward_warm_bge(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            n_loops=n_loops,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        n_loops: Optional[int] = None,
    ) -> torch.Tensor:
        """Return L2-normalized embedding `Z` of shape `[B, d_model]`."""
        _, Z = self.forward_pre_norm(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            n_loops=n_loops,
        )
        return Z


# ---------------------------------------------------------------------------
# 3. Symmetric InfoNCE + Multi-View Platonic JEPA Predictor Loss
# ---------------------------------------------------------------------------


class PlatonicJEPAPredictor(nn.Module):
    """Lightweight 2-layer MLP predictor for multi-view Platonic JEPA loss."""

    def __init__(self, d_model: int = 384, d_hidden: Optional[int] = None) -> None:
        super().__init__()
        hidden = int(d_hidden) if d_hidden is not None else int(d_model)
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)

    def compute_loss(
        self,
        h_view1: torch.Tensor,
        h_view2: torch.Tensor,
        symmetric: bool = True,
        mse_weight: float = 1.0,
        cos_weight: float = 1.0,
    ) -> torch.Tensor:
        """Compute `pred(H_view1) -> H_view2.detach()` MSE + cosine loss (optionally symmetric)."""
        loss_12 = jepa_prediction_loss(
            self.forward(h_view1),
            h_view2,
            mse_weight=mse_weight,
            cos_weight=cos_weight,
        )
        if not symmetric:
            return loss_12
        loss_21 = jepa_prediction_loss(
            self.forward(h_view2),
            h_view1,
            mse_weight=mse_weight,
            cos_weight=cos_weight,
        )
        return 0.5 * (loss_12 + loss_21)


def jepa_prediction_loss(
    pred_h: torch.Tensor,
    target_h: torch.Tensor,
    mse_weight: float = 1.0,
    cos_weight: float = 1.0,
) -> torch.Tensor:
    """Multi-view Platonic JEPA prediction loss: MSE + (1 - cosine) against detached target."""
    with torch.amp.autocast(device_type=pred_h.device.type, enabled=False):
        p = pred_h.float()
        t = target_h.detach().float()
        loss_mse = F.mse_loss(p, t)
        loss_cos = (1.0 - F.cosine_similarity(p, t, dim=-1)).mean()
        return mse_weight * loss_mse + cos_weight * loss_cos


def symmetric_infonce_loss(
    q_emb: torch.Tensor,
    d_emb: torch.Tensor,
    logit_scale: Union[float, torch.Tensor] = 20.0,
    *,
    scale_min: float = 1.0,
    scale_max: float = 50.0,
    h_view1: Optional[torch.Tensor] = None,
    h_view2: Optional[torch.Tensor] = None,
    jepa_predictor: Optional[nn.Module] = None,
    jepa_weight: float = 0.0,
    jepa_symmetric: bool = True,
    return_components: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Temperature-scaled symmetric InfoNCE (`tau=0.05` => `logit_scale=20.0`, clamped `[1, 50]`).

    Optionally adds a multi-view Platonic JEPA prediction loss
    (`pred(H_view1) -> H_view2.detach()`, MSE + cosine) when `jepa_predictor`,
    `h_view1`, `h_view2`, and `jepa_weight > 0` are supplied.
    """
    if q_emb.shape != d_emb.shape or q_emb.ndim != 2:
        raise ValueError(
            f"q_emb and d_emb must share 2D shape [B, D], got {tuple(q_emb.shape)} vs {tuple(d_emb.shape)}"
        )

    with torch.amp.autocast(device_type=q_emb.device.type, enabled=False):
        q = F.normalize(q_emb.float(), p=2, dim=-1)
        d = F.normalize(d_emb.float(), p=2, dim=-1)

        if isinstance(logit_scale, torch.Tensor):
            scale = logit_scale.float().clamp(min=scale_min, max=scale_max)
        else:
            scale = min(max(float(logit_scale), scale_min), scale_max)

        logits = scale * (q @ d.T)
        labels = torch.arange(q.shape[0], device=q.device, dtype=torch.long)
        loss_q2d = F.cross_entropy(logits, labels)
        loss_d2q = F.cross_entropy(logits.T, labels)
        loss_nce = 0.5 * (loss_q2d + loss_d2q)

        loss_jepa = loss_nce.new_zeros(())
        if (
            jepa_predictor is not None
            and h_view1 is not None
            and h_view2 is not None
            and jepa_weight > 0.0
        ):
            if isinstance(jepa_predictor, PlatonicJEPAPredictor):
                loss_jepa = jepa_predictor.compute_loss(h_view1, h_view2, symmetric=jepa_symmetric)
            else:
                loss_jepa = jepa_prediction_loss(jepa_predictor(h_view1), h_view2)
                if jepa_symmetric:
                    loss_jepa = 0.5 * (loss_jepa + jepa_prediction_loss(jepa_predictor(h_view2), h_view1))

        total_loss = loss_nce + float(jepa_weight) * loss_jepa

    if return_components:
        return total_loss, loss_nce, loss_jepa
    return total_loss


# ---------------------------------------------------------------------------
# 4. Vectorized Retrieval & Isotropic Geometry Evaluator
# ---------------------------------------------------------------------------


def _normalize_qrels(
    qrels: Union[
        Mapping[int, Union[Mapping[int, float], Iterable[int], int]],
        Sequence[Union[Mapping[int, float], Iterable[int], int]],
    ],
    num_queries: int,
    num_docs: int,
) -> List[Dict[int, float]]:
    """Normalize diverse `qrels` representations to `List[Dict[doc_idx, rel_score]]`."""
    normalized: List[Dict[int, float]] = [{} for _ in range(num_queries)]

    if isinstance(qrels, Mapping):
        items = qrels.items()
    else:
        items = enumerate(qrels)

    for q_idx_raw, rel_entry in items:
        q_idx = int(q_idx_raw)
        if q_idx < 0 or q_idx >= num_queries:
            continue
        parsed: Dict[int, float] = {}
        if isinstance(rel_entry, Mapping):
            for d_idx, score in rel_entry.items():
                d_i = int(d_idx)
                s_f = float(score)
                if 0 <= d_i < num_docs and s_f > 0.0:
                    parsed[d_i] = s_f
        elif isinstance(rel_entry, (int, np.integer)):
            d_i = int(rel_entry)
            if 0 <= d_i < num_docs:
                parsed[d_i] = 1.0
        else:
            for d_idx in rel_entry:
                d_i = int(d_idx)
                if 0 <= d_i < num_docs:
                    parsed[d_i] = 1.0
        normalized[q_idx] = parsed

    return normalized


@torch.no_grad()
def compute_retrieval_metrics(
    q_embs: Union[torch.Tensor, np.ndarray],
    doc_embs: Union[torch.Tensor, np.ndarray],
    qrels: Union[
        Mapping[int, Union[Mapping[int, float], Iterable[int], int]],
        Sequence[Union[Mapping[int, float], Iterable[int], int]],
    ],
    ks: Sequence[int] = (1, 5, 10, 50),
    *,
    chunk_size: int = 512,
    num_anisotropy_pairs: int = 1000,
    hard_neg_k: int = 50,
    seed: int = 42,
) -> Dict[str, float]:
    """Exact GPU/NumPy vectorized retrieval & isotropic geometry evaluator.

    Computes:
    - `nDCG@10` (standard BEIR / TREC linear-gain discounted cumulative gain)
    - `MRR@10`
    - `Recall@k` for every `k` in `ks` (default `1, 5, 10, 50`)
    - `effective_rank`: Roy-Vetterli Shannon effective rank of `doc_embs`
    - `anisotropy_mean_cos`: mean pairwise cosine across `num_anisotropy_pairs`
      (default 1,000) random distinct doc pairs (lower = more isotropic)
    - `margin_pos_minus_neg`: mean positive cosine minus mean top-50 hard-negative cosine
    """
    q_t = torch.as_tensor(q_embs, dtype=torch.float32)
    d_t = torch.as_tensor(doc_embs, dtype=torch.float32, device=q_t.device)
    if q_t.ndim != 2 or d_t.ndim != 2 or q_t.shape[1] != d_t.shape[1]:
        raise ValueError(
            f"Expected 2D embeddings with matching D, got q={tuple(q_t.shape)}, doc={tuple(d_t.shape)}"
        )

    Q, D = q_t.shape
    M = d_t.shape[0]
    device = q_t.device

    q_norm = F.normalize(q_t, p=2, dim=-1)
    d_norm = F.normalize(d_t, p=2, dim=-1)

    ks_sorted = tuple(sorted(set(int(k) for k in ks if int(k) > 0)))
    max_k_eval = min(M, max((10,) + ks_sorted))
    k_ndcg = min(10, M)
    k_mrr = min(10, M)
    k_neg = min(int(hard_neg_k), M)

    qrels_norm = _normalize_qrels(qrels, Q, M)

    # Precompute DCG discount factors: 1 / log2(rank + 1) for ranks 1..k_ndcg
    discounts = 1.0 / np.log2(np.arange(2, k_ndcg + 2, dtype=np.float64))

    ndcg10_sum = 0.0
    mrr10_sum = 0.0
    recall_sums: Dict[int, float] = {k: 0.0 for k in ks_sorted}
    margin_sum = 0.0
    margin_count = 0
    eval_queries = 0

    for start in range(0, Q, max(int(chunk_size), 1)):
        end = min(start + max(int(chunk_size), 1), Q)
        # [B_chunk, M] exact cosine similarity matrix on GPU/CPU
        scores = q_norm[start:end] @ d_norm.T

        # Top-K retrieved indices for retrieval metrics
        top_indices = torch.topk(scores, k=max_k_eval, dim=-1, largest=True, sorted=True).indices.cpu().numpy()

        # Gather exact positive cosines and mask positives to -inf for exact top-50 hard negatives
        pos_means: List[Optional[float]] = []
        has_any_pos = False
        for local_i, q_idx in enumerate(range(start, end)):
            rel_map = qrels_norm[q_idx]
            if not rel_map:
                pos_means.append(None)
                continue
            has_any_pos = True
            pos_ids = torch.tensor(list(rel_map.keys()), device=device, dtype=torch.long)
            pos_cos = scores[local_i, pos_ids]
            pos_means.append(float(pos_cos.mean().item()))
            scores[local_i, pos_ids] = float("-inf")

        if has_any_pos and k_neg > 0:
            neg_top = torch.topk(scores, k=k_neg, dim=-1, largest=True, sorted=False).values.cpu().numpy()
        else:
            neg_top = None

        for local_i, q_idx in enumerate(range(start, end)):
            rel_map = qrels_norm[q_idx]
            if not rel_map:
                continue
            eval_queries += 1
            ranked = top_indices[local_i]

            # nDCG@10 (linear gain rel / log2(rank + 1), matching BEIR / pytrec_eval)
            gains = np.array([rel_map.get(int(doc_id), 0.0) for doc_id in ranked[:k_ndcg]], dtype=np.float64)
            dcg = float(np.dot(gains, discounts[: len(gains)]))
            ideal_rels = sorted(rel_map.values(), reverse=True)[:k_ndcg]
            idcg = float(np.dot(np.array(ideal_rels, dtype=np.float64), discounts[: len(ideal_rels)]))
            ndcg10_sum += (dcg / idcg) if idcg > 0.0 else 0.0

            # MRR@10
            rr = 0.0
            for rank_0, doc_id in enumerate(ranked[:k_mrr]):
                if int(doc_id) in rel_map:
                    rr = 1.0 / float(rank_0 + 1)
                    break
            mrr10_sum += rr

            # Recall@k
            num_rel = float(len(rel_map))
            for k in ks_sorted:
                kk = min(k, max_k_eval)
                hits = sum(1 for doc_id in ranked[:kk] if int(doc_id) in rel_map)
                recall_sums[k] += float(hits) / num_rel

            # Margin: mean positive cosine - mean top-50 hard-negative cosine
            p_mean = pos_means[local_i]
            if p_mean is not None and neg_top is not None:
                neg_row = neg_top[local_i]
                finite_neg = neg_row[np.isfinite(neg_row)]
                if finite_neg.size > 0:
                    margin_sum += p_mean - float(finite_neg.mean())
                    margin_count += 1

    denom = float(max(eval_queries, 1))
    metrics: Dict[str, float] = {
        "nDCG@10": ndcg10_sum / denom if eval_queries > 0 else 0.0,
        "MRR@10": mrr10_sum / denom if eval_queries > 0 else 0.0,
    }
    for k in ks_sorted:
        metrics[f"Recall@{k}"] = recall_sums[k] / denom if eval_queries > 0 else 0.0

    # Isotropic geometry metrics over corpus embeddings
    metrics["effective_rank"] = effective_rank(d_norm) if M >= 2 else 1.0

    if M >= 2 and num_anisotropy_pairs > 0:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        idx_a = torch.randint(0, M, (int(num_anisotropy_pairs),), generator=gen)
        offset = torch.randint(1, M, (int(num_anisotropy_pairs),), generator=gen)
        idx_b = (idx_a + offset) % M
        pair_cos = (d_norm[idx_a.to(device)] * d_norm[idx_b.to(device)]).sum(dim=-1)
        metrics["anisotropy_mean_cos"] = float(pair_cos.mean().item())
    else:
        metrics["anisotropy_mean_cos"] = 0.0

    metrics["margin_pos_minus_neg"] = (margin_sum / float(margin_count)) if margin_count > 0 else 0.0
    return metrics

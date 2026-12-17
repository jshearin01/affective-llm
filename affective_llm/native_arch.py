"""Standalone Native Affective Architecture: Limbic-Gated Fast-Weight Transformer (LG-FWT).

Implements ALL affective mechanisms natively inside a static-weight PyTorch / Hugging Face
forward graph with ZERO external forward hooks, ZERO external LogitsProcessors, and ZERO
runtime weight mutation:

  1. AffectiveLimbicState (S_t): Recurrent state tensor bundle (e_t, h_trigger, fast_mem,
     phase_counters, self_telemetry) persisted alongside KV-cache outside the text prompt.
  2. Native LimbicRecurrentCell (inside middle layer): Bounded-step anti-hijack appraisal.
  3. BilinearFastWeightLinear: Exact on-demand Delta W(e_t) via static low-rank basis
     factorization (supports heterogeneous multi-user batching B > 1 in different moods!).
  4. AffectiveAdaRMSNorm: Native post-q_norm attention sharpness modulation.
  5. AffectiveHeadGateLinear & AffectiveMLPGateLinear: Native reasoning-head & MLP effort gates.
  6. AffectiveDeltaFastMemory: Emotion-gated Hebbian/Delta-Rule associative memory F_t.
  7. StochasticAttractorJumpModule: Native reparameterized PCA creative drift & fluster jumps.
  8. AffectiveRefinementGate: Native final-block early-exit vs. scrutiny residual gating.
  9. AffectivePhaseLMHead: Native confidence scaling, sentence-boundary <think> budgeting,
     post-</think> EOS guard, bidirectional EOS verbosity, and mid-tail novelty boost.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from affective_llm.appraisal import AppraisalModule, SelfTelemetry
from affective_llm.config import AffectiveConfig, DynamicLoRAConfig, resolve_hardware_settings
from affective_llm.decision import (
    CandidateSuffixTrie,
    DecisionQuestion,
    DecisionResult,
    QUESTION_TYPE_TO_IDX,
    QuestionDecision,
    build_question_decision,
    format_decision_prompt,
    format_question_suffix,
    format_state_prefix,
    kv_cache_seq_len,
    question_from_dict,
    select_and_clone_kv_cache,
)
from affective_llm.dynamic_lora import AffectiveHyperRouter, get_text_config, get_transformer_layers
from affective_llm.manifold import AffectiveDynamics, AffectiveState
from affective_llm.mechanisms import PacingPlan, build_affective_attention_bias, compute_pacing_plan
from affective_llm.model import split_thinking_and_response


@dataclass
class AffectiveLimbicState:
    """Native recurrent state S_t carried alongside past_key_values (batch-capable [B, ...])."""

    e_t: torch.Tensor  # [B, state_dim] continuous 12D affective manifold
    h_trigger: torch.Tensor  # [B, hidden_size] peak-salience emotional attractor vector
    fast_mem: torch.Tensor  # [B, mem_dim, mem_dim] Delta-rule associative fast memory F_t
    phase_counters: torch.Tensor  # [B, 3]: [in_think (0/1), think_tokens, visible_tokens]
    self_telemetry: torch.Tensor  # [B, 5]: rumination feedback vector
    jump_counts: torch.Tensor  # [B]: jumps fired during current turn
    think_truncated: torch.Tensor  # [B]: bool flag whether </think> was closed by budget

    @classmethod
    def init_neutral(
        cls,
        batch_size: int,
        config: AffectiveConfig,
        hidden_size: int,
        mem_dim: int = 32,
        device: torch.device | str = "cpu",
    ) -> "AffectiveLimbicState":
        base = AffectiveState.neutral(config.manifold, device=device, dtype=torch.float32).vector
        e_t = base.unsqueeze(0).expand(batch_size, -1).clone()
        return cls(
            e_t=e_t,
            h_trigger=torch.zeros(batch_size, hidden_size, device=device, dtype=torch.float32),
            fast_mem=torch.zeros(batch_size, mem_dim, mem_dim, device=device, dtype=torch.float32),
            phase_counters=torch.zeros(batch_size, 3, device=device, dtype=torch.long),
            self_telemetry=torch.zeros(batch_size, 5, device=device, dtype=torch.float32),
            jump_counts=torch.zeros(batch_size, device=device, dtype=torch.long),
            think_truncated=torch.zeros(batch_size, device=device, dtype=torch.bool),
        )

    @property
    def batch_size(self) -> int:
        return int(self.e_t.shape[0])

    def detach_clone(self) -> "AffectiveLimbicState":
        return AffectiveLimbicState(
            e_t=self.e_t.detach().clone(),
            h_trigger=self.h_trigger.detach().clone(),
            fast_mem=self.fast_mem.detach().clone(),
            phase_counters=self.phase_counters.detach().clone(),
            self_telemetry=self.self_telemetry.detach().clone(),
            jump_counts=self.jump_counts.detach().clone(),
            think_truncated=self.think_truncated.detach().clone(),
        )

    def reset_turn_counters(self) -> None:
        self.phase_counters.zero_()
        self.jump_counts.zero_()
        self.think_truncated.zero_()

    def slice_item(self, idx: int) -> "AffectiveLimbicState":
        return AffectiveLimbicState(
            e_t=self.e_t[idx : idx + 1].detach().clone(),
            h_trigger=self.h_trigger[idx : idx + 1].detach().clone(),
            fast_mem=self.fast_mem[idx : idx + 1].detach().clone(),
            phase_counters=self.phase_counters[idx : idx + 1].detach().clone(),
            self_telemetry=self.self_telemetry[idx : idx + 1].detach().clone(),
            jump_counts=self.jump_counts[idx : idx + 1].detach().clone(),
            think_truncated=self.think_truncated[idx : idx + 1].detach().clone(),
        )

    def index_select(self, indices: torch.Tensor) -> "AffectiveLimbicState":
        """Select/repeat batch entries along dim 0 (used during suffix-trie & multi-question branching)."""
        idx_e = indices.to(device=self.e_t.device)
        return AffectiveLimbicState(
            e_t=self.e_t.index_select(0, idx_e),
            h_trigger=self.h_trigger.index_select(0, indices.to(device=self.h_trigger.device)),
            fast_mem=self.fast_mem.index_select(0, indices.to(device=self.fast_mem.device)),
            phase_counters=self.phase_counters.index_select(0, indices.to(device=self.phase_counters.device)).clone(),
            self_telemetry=self.self_telemetry.index_select(0, indices.to(device=self.self_telemetry.device)),
            jump_counts=self.jump_counts.index_select(0, indices.to(device=self.jump_counts.device)).clone(),
            think_truncated=self.think_truncated.index_select(0, indices.to(device=self.think_truncated.device)).clone(),
        )

    @classmethod
    def concat(cls, items: Sequence["AffectiveLimbicState"]) -> "AffectiveLimbicState":
        return cls(
            e_t=torch.cat([x.e_t for x in items], dim=0),
            h_trigger=torch.cat([x.h_trigger for x in items], dim=0),
            fast_mem=torch.cat([x.fast_mem for x in items], dim=0),
            phase_counters=torch.cat([x.phase_counters for x in items], dim=0),
            self_telemetry=torch.cat([x.self_telemetry for x in items], dim=0),
            jump_counts=torch.cat([x.jump_counts for x in items], dim=0),
            think_truncated=torch.cat([x.think_truncated for x in items], dim=0),
        )

    def to_device(self, device: torch.device | str) -> "AffectiveLimbicState":
        return AffectiveLimbicState(
            e_t=self.e_t.to(device),
            h_trigger=self.h_trigger.to(device),
            fast_mem=self.fast_mem.to(device),
            phase_counters=self.phase_counters.to(device),
            self_telemetry=self.self_telemetry.to(device),
            jump_counts=self.jump_counts.to(device),
            think_truncated=self.think_truncated.to(device),
        )

    def to_serializable(self) -> Dict[str, Any]:
        return {
            "e_t": self.e_t.detach().cpu().tolist(),
            "h_trigger": self.h_trigger.detach().cpu().tolist(),
            "fast_mem": self.fast_mem.detach().cpu().tolist(),
            "phase_counters": self.phase_counters.detach().cpu().tolist(),
            "self_telemetry": self.self_telemetry.detach().cpu().tolist(),
            "jump_counts": self.jump_counts.detach().cpu().tolist(),
            "think_truncated": self.think_truncated.detach().cpu().tolist(),
        }

    @classmethod
    def from_serializable(cls, data: Dict[str, Any], device: torch.device | str = "cpu") -> "AffectiveLimbicState":
        return cls(
            e_t=torch.tensor(data["e_t"], device=device, dtype=torch.float32),
            h_trigger=torch.tensor(data["h_trigger"], device=device, dtype=torch.float32),
            fast_mem=torch.tensor(data["fast_mem"], device=device, dtype=torch.float32),
            phase_counters=torch.tensor(data["phase_counters"], device=device, dtype=torch.long),
            self_telemetry=torch.tensor(data["self_telemetry"], device=device, dtype=torch.float32),
            jump_counts=torch.tensor(data["jump_counts"], device=device, dtype=torch.long),
            think_truncated=torch.tensor(data["think_truncated"], device=device, dtype=torch.bool),
        )


@dataclass
class _ForwardRuntimeContext:
    """Ephemeral per-forward-pass tensor carrier (zero weight mutation, batch-safe!)."""

    active: bool = False
    update_limbic: bool = False
    decision_mode: bool = False
    enable_readout_jump: bool = False
    attention_mask: Optional[torch.Tensor] = None
    state: Optional[AffectiveLimbicState] = None
    plans: List[PacingPlan] | None = None
    lora_weights: Optional[torch.Tensor] = None  # [B, L_hook, M]
    lora_gains: Optional[torch.Tensor] = None  # [B, L_hook]
    lora_w_rep: Optional[torch.Tensor] = None  # [B, L_hook, M*R] pre-scaled & rank-repeated for fast eval
    layer_to_pos: Optional[Dict[int, int]] = None
    # Optional Variant B layered decision-only Basis-LoRA routing
    decision_lora_weights: Optional[torch.Tensor] = None  # [B, L_dec, M_dec]
    decision_lora_gains: Optional[torch.Tensor] = None  # [B, L_dec]
    decision_layer_to_pos: Optional[Dict[int, int]] = None
    last_token_salience: Optional[torch.Tensor] = None  # [B, T]
    # Per-batch scalar tensors derived from plans [B]
    attn_sharpness: Optional[torch.Tensor] = None
    head_gain: Optional[torch.Tensor] = None
    mlp_scale: Optional[torch.Tensor] = None
    refinement_scale: Optional[torch.Tensor] = None
    jitter_scale: Optional[torch.Tensor] = None
    creative_drift_scale: Optional[torch.Tensor] = None
    jump_prob: Optional[torch.Tensor] = None
    confidence_scale: Optional[torch.Tensor] = None
    eos_bias: Optional[torch.Tensor] = None
    novelty_boost: Optional[torch.Tensor] = None
    think_budget: Optional[torch.Tensor] = None


class BilinearFastWeightLinear(nn.Module):
    """Static-weight factorized fast-weight linear layer:
       y = W_base x + scaling * gain[b] * sum_m w[b, m] * B_m(A_m(x))
    Supports heterogeneous multi-user batching [B, T, D] with ZERO weight mutation.
    """

    def __init__(
        self,
        base_layer: nn.Module,
        layer_idx: int,
        num_bases: int,
        rank: int,
        alpha: float,
        ctx_ref: _ForwardRuntimeContext,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.layer_idx = layer_idx
        self.num_bases = num_bases
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)
        self._ctx_ref = ctx_ref

        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        ref_param = next(self.base_layer.parameters())
        device = ref_param.device
        if ref_param.dtype in (torch.float16, torch.bfloat16):
            adapter_dtype = ref_param.dtype
        elif device.type == "cuda":
            adapter_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            adapter_dtype = torch.float32

        self.lora_A = nn.Parameter(torch.empty(num_bases, rank, self.in_features, device=device, dtype=adapter_dtype))
        self.lora_B = nn.Parameter(torch.zeros(num_bases, self.out_features, rank, device=device, dtype=adapter_dtype))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self._a_flat_cache: Optional[torch.Tensor] = None
        self._b_flat_cache: Optional[torch.Tensor] = None
        for m in range(num_bases):
            nn.init.kaiming_uniform_(self.lora_A[m], a=math.sqrt(5))

        # Optional Variant B layered decision-only Basis-LoRA (zero effect during chat!)
        self.dec_lora_A: Optional[nn.Parameter] = None
        self.dec_lora_B: Optional[nn.Parameter] = None
        self.dec_num_bases: int = 0
        self.dec_rank: int = 0
        self.dec_scaling: float = 0.0
        self.dec_dropout: nn.Module = nn.Identity()
        self._dec_a_flat_cache: Optional[torch.Tensor] = None
        self._dec_b_flat_cache: Optional[torch.Tensor] = None

    def attach_decision_adapter(
        self,
        num_bases: int,
        rank: int,
        alpha: float,
        dropout: float = 0.05,
    ) -> None:
        """Attach zero-initialized Variant B decision-only Basis-LoRA (lossless on init)."""
        device = self.lora_A.device
        dtype = self.lora_A.dtype
        self.dec_num_bases = num_bases
        self.dec_rank = rank
        self.dec_scaling = alpha / float(rank)
        self.dec_lora_A = nn.Parameter(torch.empty(num_bases, rank, self.in_features, device=device, dtype=dtype))
        self.dec_lora_B = nn.Parameter(torch.zeros(num_bases, self.out_features, rank, device=device, dtype=dtype))
        self.dec_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        for m in range(num_bases):
            nn.init.kaiming_uniform_(self.dec_lora_A[m], a=math.sqrt(5))
        self.invalidate_cache()

    def invalidate_cache(self) -> None:
        self._a_flat_cache = None
        self._b_flat_cache = None
        self._dec_a_flat_cache = None
        self._dec_b_flat_cache = None

    @staticmethod
    def _basis_orthogonality_loss(lora_A: torch.Tensor, lora_B: torch.Tensor, num_bases: int) -> torch.Tensor:
        a_flat = F.normalize(lora_A.float().reshape(num_bases, -1), dim=-1)
        b_flat = F.normalize(lora_B.float().reshape(num_bases, -1), dim=-1)
        gram_a = a_flat @ a_flat.T
        gram_b = b_flat @ b_flat.T
        eye = torch.eye(num_bases, device=gram_a.device, dtype=gram_a.dtype)
        off_a = ((gram_a - eye) ** 2).mean()
        off_b = ((gram_b - eye) ** 2).mean() if lora_B.float().norm() > 1e-6 else gram_a.new_zeros(())
        return off_a + off_b

    def orthogonality_loss(self) -> torch.Tensor:
        return self._basis_orthogonality_loss(self.lora_A, self.lora_B, self.num_bases)

    def decision_orthogonality_loss(self) -> torch.Tensor:
        if self.dec_lora_A is None or self.dec_lora_B is None:
            return self.lora_A.new_zeros((), dtype=torch.float32)
        return self._basis_orthogonality_loss(self.dec_lora_A, self.dec_lora_B, self.dec_num_bases)

    def _compute_basis_delta(
        self,
        x: torch.Tensor,
        lora_A: nn.Parameter,
        lora_B: nn.Parameter,
        num_bases: int,
        rank: int,
        scaling: float,
        dropout_mod: nn.Module,
        w: torch.Tensor,
        g: torch.Tensor,
        is_decision: bool = False,
    ) -> torch.Tensor:
        a_dev = lora_A.device
        a_dt = lora_A.dtype
        if w.device != a_dev or w.dtype != a_dt:
            w = w.to(device=a_dev, dtype=a_dt)
        if g.device != a_dev or g.dtype != a_dt:
            g = g.to(device=a_dev, dtype=a_dt)

        x_in = dropout_mod(x)
        if x_in.device != a_dev or x_in.dtype != a_dt:
            x_in = x_in.to(device=a_dev, dtype=a_dt)

        if self.training:
            a_flat = lora_A.reshape(num_bases * rank, self.in_features)
        else:
            cache_attr = "_dec_a_flat_cache" if is_decision else "_a_flat_cache"
            cached = getattr(self, cache_attr)
            if cached is None or cached.device != a_dev or cached.dtype != a_dt:
                cached = lora_A.reshape(num_bases * rank, self.in_features).contiguous()
                setattr(self, cache_attr, cached)
            a_flat = cached
        mid = F.linear(x_in, a_flat).view(*x_in.shape[:-1], num_bases, rank)

        if mid.ndim == 4:
            mid_w = (mid * w[:, None, :, None]).reshape(mid.shape[0], mid.shape[1], num_bases * rank)
            scale = scaling * g[:, None, None]
        else:
            mid_w = (mid * w[:, :, None]).reshape(mid.shape[0], num_bases * rank)
            scale = scaling * g[:, None]

        if self.training:
            b_flat = lora_B.permute(1, 0, 2).reshape(self.out_features, num_bases * rank)
        else:
            cache_attr = "_dec_b_flat_cache" if is_decision else "_b_flat_cache"
            cached_b = getattr(self, cache_attr)
            if cached_b is None or cached_b.device != lora_B.device or cached_b.dtype != lora_B.dtype:
                cached_b = lora_B.permute(1, 0, 2).reshape(self.out_features, num_bases * rank).contiguous()
                setattr(self, cache_attr, cached_b)
            b_flat = cached_b

        return F.linear(mid_w, b_flat) * scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        ctx = self._ctx_ref
        if not ctx.active:
            return base_out

        out = base_out
        if ctx.lora_weights is not None and ctx.layer_to_pos is not None:
            pos = ctx.layer_to_pos.get(self.layer_idx)
            if pos is not None:
                if not self.training and ctx.lora_w_rep is not None:
                    a_dev = self.lora_A.device
                    a_dt = self.lora_A.dtype
                    x_in = self.dropout(x)
                    if x_in.device != a_dev or x_in.dtype != a_dt:
                        x_in = x_in.to(device=a_dev, dtype=a_dt)
                    if self._a_flat_cache is None or self._a_flat_cache.device != a_dev or self._a_flat_cache.dtype != a_dt:
                        self._a_flat_cache = self.lora_A.reshape(self.num_bases * self.rank, self.in_features).contiguous()
                    if self._b_flat_cache is None or self._b_flat_cache.device != self.lora_B.device or self._b_flat_cache.dtype != self.lora_B.dtype:
                        self._b_flat_cache = self.lora_B.permute(1, 0, 2).reshape(self.out_features, self.num_bases * self.rank).contiguous()
                    mid = F.linear(x_in, self._a_flat_cache)
                    wr = ctx.lora_w_rep[:, pos, :]
                    if wr.device != a_dev or wr.dtype != a_dt:
                        wr = wr.to(device=a_dev, dtype=a_dt)
                    mid_w = mid * (wr.unsqueeze(1) if mid.ndim == 3 else wr)
                    delta = F.linear(mid_w, self._b_flat_cache)
                else:
                    delta = self._compute_basis_delta(
                        x=x,
                        lora_A=self.lora_A,
                        lora_B=self.lora_B,
                        num_bases=self.num_bases,
                        rank=self.rank,
                        scaling=self.scaling,
                        dropout_mod=self.dropout,
                        w=ctx.lora_weights[:, pos, :],
                        g=ctx.lora_gains[:, pos],
                        is_decision=False,
                    )
                if delta.device != out.device or delta.dtype != out.dtype:
                    delta = delta.to(device=out.device, dtype=out.dtype)
                out = out + delta

        # Variant B: layered decision-only Basis-LoRA activates strictly in decision_mode
        if (
            ctx.decision_mode
            and self.dec_lora_A is not None
            and self.dec_lora_B is not None
            and ctx.decision_lora_weights is not None
            and ctx.decision_lora_gains is not None
            and ctx.decision_layer_to_pos is not None
        ):
            dpos = ctx.decision_layer_to_pos.get(self.layer_idx)
            if dpos is not None:
                dec_delta = self._compute_basis_delta(
                    x=x,
                    lora_A=self.dec_lora_A,
                    lora_B=self.dec_lora_B,
                    num_bases=self.dec_num_bases,
                    rank=self.dec_rank,
                    scaling=self.dec_scaling,
                    dropout_mod=self.dec_dropout,
                    w=ctx.decision_lora_weights[:, dpos, :],
                    g=ctx.decision_lora_gains[:, dpos],
                    is_decision=True,
                )
                if dec_delta.device != out.device or dec_delta.dtype != out.dtype:
                    dec_delta = dec_delta.to(device=out.device, dtype=out.dtype)
                out = out + dec_delta

        return out


class AffectiveAdaRMSNorm(nn.Module):
    """Native post-q_norm Adaptive RMSNorm: scales normalized queries by per-batch attn_sharpness."""

    def __init__(self, base_norm: nn.Module, ctx_ref: _ForwardRuntimeContext):
        super().__init__()
        self.base_norm = base_norm
        self._ctx_ref = ctx_ref

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_norm(x)
        ctx = self._ctx_ref
        if not ctx.active or ctx.attn_sharpness is None:
            return out
        s = ctx.attn_sharpness
        if s.device != out.device or s.dtype != out.dtype:
            s = s.to(device=out.device, dtype=out.dtype)
        while s.ndim < out.ndim:
            s = s.unsqueeze(-1)
        return out * s


class AffectiveHeadGateLinear(nn.Module):
    """Native pre-o_proj reasoning-head gate (dampens in fluster/shame, boosts in hyperfocus)."""

    def __init__(
        self,
        base_proj: nn.Module,
        num_heads: int,
        ctx_ref: _ForwardRuntimeContext,
        dampen_fraction: float = 0.25,
    ):
        super().__init__()
        self.base_proj = base_proj
        self.num_heads = num_heads
        self._ctx_ref = ctx_ref
        n_damp = max(1, int(round(num_heads * dampen_fraction)))
        mask = torch.zeros(num_heads, dtype=torch.float32)
        step = max(1, num_heads // n_damp)
        mask[::step][:n_damp] = 1.0
        self.register_buffer("head_mask", mask, persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = self._ctx_ref
        if ctx.active and ctx.head_gain is not None and x.ndim == 3 and x.shape[-1] % self.num_heads == 0:
            bsz, seq, dim = x.shape
            head_dim = dim // self.num_heads
            g = ctx.head_gain
            if g.device != x.device or g.dtype != x.dtype:
                g = g.to(device=x.device, dtype=x.dtype)
            mask = self.head_mask
            if mask.device != x.device or mask.dtype != x.dtype:
                mask = mask.to(device=x.device, dtype=x.dtype)
            scale = 1.0 + (g[:, None] - 1.0) * mask[None, :]
            x = (x.view(bsz, seq, self.num_heads, head_dim) * scale[:, None, :, None]).view(bsz, seq, dim)
        return self.base_proj(x)


class AffectiveMLPGateLinear(nn.Module):
    """Native pre-down_proj MLP cognitive-effort bandwidth gate."""

    def __init__(self, base_proj: nn.Module, ctx_ref: _ForwardRuntimeContext):
        super().__init__()
        self.base_proj = base_proj
        self._ctx_ref = ctx_ref

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = self._ctx_ref
        if ctx.active and ctx.mlp_scale is not None:
            s = ctx.mlp_scale
            if s.device != x.device or s.dtype != x.dtype:
                s = s.to(device=x.device, dtype=x.dtype)
            while s.ndim < x.ndim:
                s = s.unsqueeze(-1)
            x = x * s
        return self.base_proj(x)


class AffectiveDeltaFastMemory(nn.Module):
    """Native emotion-gated Hebbian / Delta-Rule associative fast-weight memory F_t.

    High arousal/salience increases write rate eta(e_t); boredom accelerates decay lambda(e_t).
    Identity-initialized (out_proj = 0) so upcycled Qwen3 weights start completely lossless.
    """

    def __init__(self, hidden_size: int, state_dim: int, mem_dim: int = 32):
        super().__init__()
        self.hidden_size = hidden_size
        self.mem_dim = mem_dim
        self.k_proj = nn.Linear(hidden_size, mem_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, mem_dim, bias=False)
        self.q_proj = nn.Linear(hidden_size, mem_dim, bias=False)
        self.out_proj = nn.Linear(mem_dim, hidden_size, bias=False)
        self.gate_head = nn.Linear(state_dim, 2)  # [decay_logit, lr_logit]
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, 0.0)

    def forward(
        self,
        hidden: torch.Tensor,
        state: AffectiveLimbicState,
        write: bool = True,
    ) -> torch.Tensor:
        # Operate in fp32 for numerical stability of fast-weight matrix F_t
        h_f = hidden.float()  # [B, T, D]
        e_t = state.e_t.to(device=hidden.device, dtype=torch.float32)  # [B, state_dim]
        gates = self.gate_head(e_t)
        # Emotionally modulated retention [0.55..0.98] and write rate [0.02..0.25]
        lam = 0.55 + 0.43 * torch.sigmoid(gates[:, 0] + 0.8 * e_t[:, 1].abs())  # [B]
        eta = 0.02 + 0.23 * torch.sigmoid(gates[:, 1] + 0.9 * e_t[:, 1])  # [B]

        mem = state.fast_mem.to(device=hidden.device, dtype=torch.float32)  # [B, M, M]
        if write:
            # Summarize chunk with mean-pooled normalized key/value for O(1) memory update
            h_pool = h_f.mean(dim=1)  # [B, D]
            k = F.normalize(self.k_proj(h_pool), dim=-1)  # [B, M]
            v = torch.tanh(self.v_proj(h_pool))  # [B, M]
            pred_v = torch.bmm(mem, k.unsqueeze(-1)).squeeze(-1)  # [B, M]
            delta_v = v - pred_v
            mem = lam[:, None, None] * mem + eta[:, None, None] * torch.bmm(
                delta_v.unsqueeze(-1), k.unsqueeze(1)
            )
            mem = mem.clamp(-2.0, 2.0)
            state.fast_mem = mem.detach()

        q = F.normalize(self.q_proj(h_f), dim=-1)  # [B, T, M]
        retrieved = torch.bmm(q, mem.transpose(1, 2))  # [B, T, M]
        delta_h = self.out_proj(retrieved)  # [B, T, D]
        return hidden + delta_h.to(dtype=hidden.dtype)


class StochasticAttractorJumpModule(nn.Module):
    """Native middle-layer residual module for creative PCA drift & fluster attractor jumps."""

    def __init__(self, hidden_size: int, subspace_dim: int = 32, jump_blend_alpha: float = 0.22, seed: int = 1337):
        super().__init__()
        self.hidden_size = hidden_size
        self.subspace_dim = min(subspace_dim, hidden_size)
        self.jump_blend_alpha = jump_blend_alpha
        gen = torch.Generator(device="cpu").manual_seed(seed)
        raw = torch.randn(hidden_size, self.subspace_dim, generator=gen)
        q, _ = torch.linalg.qr(raw, mode="reduced")
        self.register_buffer("subspace_basis", q, persistent=True)

    def forward(self, hidden: torch.Tensor, ctx: _ForwardRuntimeContext) -> torch.Tensor:
        if (
            not ctx.active
            or ctx.update_limbic
            or ctx.state is None
            or ctx.jitter_scale is None
            or ctx.creative_drift_scale is None
        ):
            return hidden
        h_f = hidden.float()
        bsz, seq, dim = h_f.shape
        # Preserve clean prefill KV-cache: apply stochastic jitter/jumps on decode steps (seq == 1),
        # or on the final readout token during System-1 decision passes when enable_readout_jump is set.
        readout_last_only = bool(ctx.decision_mode and ctx.enable_readout_jump and seq > 1)
        if seq != 1 and not readout_last_only:
            return hidden

        target = h_f[:, -1:, :] if readout_last_only else h_f
        t_len = target.shape[1]

        device = h_f.device
        basis = self.subspace_basis.to(device=device, dtype=torch.float32)  # [D, K]

        jit = ctx.jitter_scale.to(device=device, dtype=torch.float32)  # [B]
        drift = ctx.creative_drift_scale.to(device=device, dtype=torch.float32)  # [B]
        jprob = ctx.jump_prob.to(device=device, dtype=torch.float32)  # [B]
        rms = target.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)  # [B, 1, 1]

        # 1. Fluster panic PCA jitter
        if (jit > 1e-6).any():
            z = torch.randn(bsz, t_len, basis.shape[1], device=device, dtype=torch.float32)
            noise = torch.matmul(z, basis.t()) / math.sqrt(basis.shape[1])
            target = target + noise * (jit[:, None, None] * rms)

        # 2. Creative associative drift (awe / playful / curious)
        if (drift > 1e-6).any():
            z_c = torch.randn(bsz, t_len, basis.shape[1], device=device, dtype=torch.float32)
            noise_c = torch.matmul(z_c, basis.t()) / math.sqrt(basis.shape[1])
            target = target + noise_c * (drift[:, None, None] * rms)

        # 3. Discrete fluster attractor jumps toward S_t.h_trigger (exact parity with MechanismsController!)
        if (jprob > 1e-6).any():
            trig = ctx.state.h_trigger.to(device=device, dtype=torch.float32)  # [B, D]
            has_trig = trig.norm(dim=-1) > 1e-5  # [B]
            draws = torch.rand(bsz, device=device)
            fire = (draws < jprob) & has_trig  # [B]
            if fire.any():
                trig_norm = F.normalize(trig, dim=-1)  # [B, D]
                last_vec = target[:, -1, :]
                h_l2 = last_vec.norm(dim=-1, keepdim=True).clamp(min=1e-4)  # [B, 1]
                jump_vec = trig_norm * h_l2 * 0.35  # [B, D]
                alpha = self.jump_blend_alpha
                blended = last_vec + alpha * (jump_vec - last_vec * alpha)
                new_last = torch.where(fire[:, None], blended, last_vec).unsqueeze(1)
                target = new_last if t_len == 1 else torch.cat([target[:, :-1, :], new_last], dim=1)
                ctx.state.jump_counts[fire] += 1

        out_f = torch.cat([h_f[:, :-1, :], target], dim=1) if readout_last_only else target
        return out_f.to(dtype=hidden.dtype)


class AffectiveDecoderLayerWrapper(nn.Module):
    """Wraps a Qwen3DecoderLayer natively inside the forward graph (ZERO external hooks!)."""

    def __init__(
        self,
        base_layer: nn.Module,
        layer_idx: int,
        ctx_ref: _ForwardRuntimeContext,
        parent_ref: Any,  # weak/non-module reference to AffectiveQwen3ForCausalLM
        jump_module: Optional[StochasticAttractorJumpModule] = None,
        fast_memory: Optional[AffectiveDeltaFastMemory] = None,
        is_appraisal_layer: bool = False,
        is_refinement_layer: bool = False,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.layer_idx = layer_idx
        self._ctx_ref = ctx_ref
        self._parent_list = [parent_ref]  # avoid nn.Module cycle registration
        self.jump_module = jump_module
        self.fast_memory = fast_memory
        self.is_appraisal_layer = is_appraisal_layer
        self.is_refinement_layer = is_refinement_layer

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_layer, name)

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        x_in = hidden_states
        out = self.base_layer(hidden_states, *args, **kwargs)
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out

        ctx = self._ctx_ref
        if ctx.active and ctx.state is not None:
            # 1. Native middle-layer LimbicRecurrentCell update (only on prompt prefill when requested)
            if self.is_appraisal_layer and ctx.update_limbic:
                parent = self._parent_list[0]
                parent._native_limbic_update(h, ctx)

            # 2. Native Delta-Rule Fast Memory F_t
            if self.fast_memory is not None:
                h = self.fast_memory(h, ctx.state, write=ctx.update_limbic)

            # 3. Native Stochastic Attractor Jump / Creative Drift layer
            if self.jump_module is not None:
                h = self.jump_module(h, ctx)

            # 4. Native final-layer refinement gating (early-exit vs. deep scrutiny)
            if self.is_refinement_layer and ctx.refinement_scale is not None:
                rs = ctx.refinement_scale.to(device=h.device, dtype=h.dtype)
                while rs.ndim < h.ndim:
                    rs = rs.unsqueeze(-1)
                h = x_in.to(dtype=h.dtype) + rs * (h - x_in.to(dtype=h.dtype))

        return (h, *out[1:]) if is_tuple else h


class AffectivePhaseLMHead(nn.Module):
    """Native output head incorporating confidence calibration, sentence-boundary <think>
    budgeting, post-</think> EOS guard, bidirectional EOS verbosity, and mid-tail novelty boost.
    Eliminates all external LogitsProcessors!
    """

    def __init__(
        self,
        base_lm_head: nn.Module,
        think_start_id: Optional[int],
        think_end_id: Optional[int],
        eos_token_id: int,
        sentence_end_ids: set[int],
        grace_tokens: int = 24,
        min_visible_tokens: int = 16,
        ramp_tokens: int = 120,
    ):
        super().__init__()
        self.base_lm_head = base_lm_head
        self.think_start_id = think_start_id
        self.think_end_id = think_end_id
        self.eos_token_id = eos_token_id
        self.sentence_end_ids = set(sentence_end_ids)
        self.grace_tokens = grace_tokens
        self.min_visible_tokens = min_visible_tokens
        self.ramp_tokens = max(1, ramp_tokens)

    def modulate_next_token_logits(
        self,
        logits: torch.Tensor,  # [B, V]
        last_token_ids: torch.Tensor,  # [B]
        ctx: _ForwardRuntimeContext,
        recent_token_ids: Optional[torch.Tensor] = None,  # [B, W]
    ) -> torch.Tensor:
        if not ctx.active or ctx.state is None:
            return logits
        out = logits.float().clone()
        bsz = out.shape[0]
        device = out.device
        st = ctx.state

        # 1. Confidence calibration (hubris sharpening vs. shame/fluster flattening)
        if ctx.confidence_scale is not None:
            cs = ctx.confidence_scale.to(device=device, dtype=torch.float32)[:, None]
            out = out * cs

        # 2. Dynamic repetition & mid-tail novelty exploration (ranks 3..32)
        if ctx.plans is not None and recent_token_ids is not None and recent_token_ids.shape[1] > 0:
            for b in range(bsz):
                rp = ctx.plans[b].repetition_penalty
                if abs(rp - 1.0) > 1e-4:
                    uniq = torch.unique(recent_token_ids[b])
                    vals = out[b, uniq]
                    if rp > 1.0:
                        out[b, uniq] = torch.where(vals > 0, vals / rp, vals * rp)
                    else:
                        inv = 1.0 / max(rp, 0.5)
                        out[b, uniq] = torch.where(vals > 0, vals * inv, vals / inv)

        if ctx.novelty_boost is not None and out.shape[-1] >= 36:
            nb = ctx.novelty_boost.to(device=device, dtype=torch.float32)
            if (nb > 1e-4).any():
                k_top = min(32, out.shape[-1])
                top_idx = torch.topk(out, k=k_top, dim=-1).indices[:, 2:k_top]
                for b in range(bsz):
                    if nb[b].item() > 1e-4:
                        out[b, top_idx[b]] += nb[b]

        # 3. Update native phase counters & apply post-</think> EOS guard + bidirectional EOS bias
        pc = st.phase_counters  # [B, 3]: [in_think, think_tokens, visible_tokens]
        for b in range(bsz):
            tok = int(last_token_ids[b].item())
            if self.think_start_id is not None and tok == self.think_start_id:
                pc[b, 0] = 1
            elif self.think_end_id is not None and tok == self.think_end_id:
                pc[b, 0] = 0
            elif pc[b, 0].item() == 1:
                pc[b, 1] += 1
            else:
                pc[b, 2] += 1

            in_think = int(pc[b, 0].item()) == 1
            t_toks = int(pc[b, 1].item())
            v_toks = int(pc[b, 2].item())

            # EOS guard: never terminate inside <think> or before min_visible_tokens
            if self.eos_token_id is not None and self.eos_token_id >= 0:
                if in_think or v_toks < self.min_visible_tokens:
                    out[b, self.eos_token_id] = -1e4
                elif ctx.eos_bias is not None:
                    eb = float(ctx.eos_bias[b].item())
                    if eb > 1e-4:
                        prog = min(1.0, (v_toks - self.min_visible_tokens) / float(self.ramp_tokens))
                        out[b, self.eos_token_id] += eb * (prog**1.5)
                    elif eb < -1e-4:
                        fade = max(0.0, 1.0 - v_toks / float(self.ramp_tokens * 2))
                        out[b, self.eos_token_id] += eb * fade

            # Native sentence-boundary <think> budget enforcement (LAST so nothing overrides </think>)
            if in_think and self.think_end_id is not None and self.think_end_id >= 0 and ctx.think_budget is not None:
                budget = int(ctx.think_budget[b].item())
                if t_toks >= budget:
                    hard_cap = budget + self.grace_tokens
                    at_boundary = len(self.sentence_end_ids) > 0 and (tok in self.sentence_end_ids)
                    if t_toks >= hard_cap or at_boundary or len(self.sentence_end_ids) == 0:
                        st.think_truncated[b] = True
                        out[b, :] = -float("inf")
                        out[b, self.think_end_id] = 0.0

        return out.to(dtype=logits.dtype)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.base_lm_head(hidden)


@dataclass
class AffectiveNativeOutput:
    logits: torch.Tensor
    past_key_values: Any
    affective_state: AffectiveLimbicState
    pacing_plans: List[PacingPlan]
    lora_telemetry: List[Dict[str, Any]]


@dataclass
class NativeTurnResult:
    response: str
    thinking: str
    raw_output: str
    state: Dict[str, Any]
    pacing: Dict[str, Any]
    lora_telemetry: Dict[str, Any]
    latent_jumps: int
    think_truncated: bool
    architecture: str = "lg_fwt_native"


class AffectiveQwen3ForCausalLM(nn.Module):
    """Standalone Static-Weight Limbic-Gated Fast-Weight Transformer (LG-FWT).

    Operates with ZERO external hooks, ZERO external logits processors, and ZERO weight
    mutation. Supports both single-user chat and heterogeneous multi-user batching (B > 1).
    """

    def __init__(
        self,
        base_model: nn.Module,
        tokenizer: Any,
        config: AffectiveConfig,
        mem_dim: int = 32,
        system_prompt: str = (
            "You are a helpful, emotionally grounded assistant. Think clearly inside <think>...</think> "
            "before giving your concise final answer."
        ),
    ):
        super().__init__()
        self.base_model = base_model
        self.tokenizer = tokenizer
        self.config = config
        self.mem_dim = mem_dim
        self.system_prompt = system_prompt

        text_cfg = get_text_config(base_model)
        self.hidden_size = int(getattr(text_cfg, "hidden_size"))
        self.num_layers = int(getattr(text_cfg, "num_hidden_layers"))
        self.num_heads = int(getattr(text_cfg, "num_attention_heads"))
        self.appraisal_layer_idx = max(1, int(self.num_layers * config.appraisal_layer_fraction)) - 1

        # Ephemeral batch-safe runtime context (holds per-call routing tensors, never mutates weights)
        self._ctx = _ForwardRuntimeContext()

        # Resolve special tokens
        self.think_start_id = self._resolve_special("<think>")
        self.think_end_id = self._resolve_special("</think>")
        self.sentence_end_ids = self._resolve_sentence_ends()
        self.eos_token_id = int(getattr(tokenizer, "eos_token_id", 0) or 0)

        # Native Limbic Recurrent Cell (Appraisal + Bounded-Step Inertial Dynamics)
        ref_dev = next(base_model.parameters()).device
        self.appraisal = AppraisalModule(hidden_size=self.hidden_size, state_dim=config.manifold.state_dim).to(
            device=ref_dev, dtype=torch.float32
        )
        self.dynamics = AffectiveDynamics(config.manifold).to(device=ref_dev, dtype=torch.float32)

        # Surgically convert Qwen3 / Qwen3.5 layers into native hook-free LG-FWT modules!
        layers = get_transformer_layers(base_model)
        l_start = int(self.num_layers * config.lora.start_layer_fraction)
        j_start = int(self.num_layers * config.mechanisms.jitter_start_fraction)
        j_end = max(j_start + 1, int(self.num_layers * config.mechanisms.jitter_end_fraction))
        a_start = int(self.num_layers * config.mechanisms.attn_start_fraction)
        a_end = max(a_start + 1, int(self.num_layers * config.mechanisms.attn_end_fraction))
        r_start = max(0, self.num_layers - config.mechanisms.num_refinement_layers)

        self.hooked_layer_indices: List[int] = list(range(l_start, self.num_layers))
        self.layer_to_pos: Dict[int, int] = {idx: pos for pos, idx in enumerate(self.hooked_layer_indices)}
        self.bilinear_modules: Dict[int, List[BilinearFastWeightLinear]] = {}
        self.jump_modules: Dict[int, StochasticAttractorJumpModule] = {}
        self.head_gate_modules: Dict[int, AffectiveHeadGateLinear] = {}

        # Native HyperRouter (maps [B, state_dim] -> [B, L_hook, M], [B, L_hook])
        self.router = AffectiveHyperRouter(
            state_dim=config.manifold.state_dim,
            num_hooked_layers=len(self.hooked_layer_indices),
            num_bases=config.lora.num_bases,
            hidden_dim=config.lora.router_hidden_dim,
        ).to(device=ref_dev, dtype=torch.float32)

        # Single shared Delta-Rule fast-memory module at appraisal layer
        self.fast_memory = AffectiveDeltaFastMemory(
            hidden_size=self.hidden_size,
            state_dim=config.manifold.state_dim,
            mem_dim=mem_dim,
        ).to(device=ref_dev, dtype=torch.float32)

        for idx in range(self.num_layers):
            layer = layers[idx]

            # A. Native BilinearFastWeightLinear on upper-half target projections (full-attn, Gated DeltaNet, MLP)
            if idx >= l_start:
                layer_mods: List[BilinearFastWeightLinear] = []
                for parent_name in ("self_attn", "linear_attn", "mlp"):
                    parent = getattr(layer, parent_name, None)
                    if parent is None:
                        continue
                    for mod_name in config.lora.target_modules:
                        if hasattr(parent, mod_name):
                            base_lin = getattr(parent, mod_name)
                            if hasattr(base_lin, "in_features") and hasattr(base_lin, "out_features"):
                                wrapped = BilinearFastWeightLinear(
                                    base_layer=base_lin,
                                    layer_idx=idx,
                                    num_bases=config.lora.num_bases,
                                    rank=config.lora.rank,
                                    alpha=config.lora.alpha,
                                    ctx_ref=self._ctx,
                                    dropout=config.lora.dropout,
                                )
                                setattr(parent, mod_name, wrapped)
                                layer_mods.append(wrapped)
                self.bilinear_modules[idx] = layer_mods

            # B. Native Attention Sharpness (AdaRMSNorm) & Reasoning-Head Gate (o_proj)
            if a_start <= idx < a_end and hasattr(layer, "self_attn"):
                attn = layer.self_attn
                if hasattr(attn, "q_norm") and attn.q_norm is not None:
                    attn.q_norm = AffectiveAdaRMSNorm(attn.q_norm, self._ctx)
                if hasattr(attn, "o_proj"):
                    hg = AffectiveHeadGateLinear(
                        attn.o_proj,
                        num_heads=self.num_heads,
                        ctx_ref=self._ctx,
                        dampen_fraction=config.mechanisms.dampen_fraction_of_heads,
                    )
                    attn.o_proj = hg
                    self.head_gate_modules[idx] = hg

            # C. Native MLP Effort Bandwidth Gate (upper-half down_proj)
            if idx >= a_start and hasattr(layer, "mlp") and hasattr(layer.mlp, "down_proj"):
                layer.mlp.down_proj = AffectiveMLPGateLinear(layer.mlp.down_proj, self._ctx)

            # D. Native Stochastic Attractor Jump + Delta Fast Memory + Limbic Cell + Refinement Gate
            jm = (
                StochasticAttractorJumpModule(
                    hidden_size=self.hidden_size,
                    subspace_dim=config.mechanisms.subspace_dim,
                    jump_blend_alpha=config.mechanisms.jump_blend_alpha,
                    seed=1337 + idx,
                ).to(device=ref_dev)
                if (j_start <= idx < j_end)
                else None
            )
            if jm is not None:
                self.jump_modules[idx] = jm

            layers[idx] = AffectiveDecoderLayerWrapper(
                base_layer=layer,
                layer_idx=idx,
                ctx_ref=self._ctx,
                parent_ref=self,
                jump_module=jm,
                fast_memory=self.fast_memory if idx == self.appraisal_layer_idx else None,
                is_appraisal_layer=(idx == self.appraisal_layer_idx),
                is_refinement_layer=(idx >= r_start),
            )

        # E. Native Phase-Aware LM Head (replaces all external LogitsProcessors!)
        self.phase_lm_head = AffectivePhaseLMHead(
            base_lm_head=base_model.lm_head,
            think_start_id=self.think_start_id,
            think_end_id=self.think_end_id,
            eos_token_id=self.eos_token_id,
            sentence_end_ids=self.sentence_end_ids,
            grace_tokens=config.mechanisms.think_grace_tokens,
            min_visible_tokens=config.mechanisms.min_visible_tokens,
        )
        base_model.lm_head = self.phase_lm_head

        self.device = ref_dev
        self._standalone_state: Optional[AffectiveLimbicState] = None
        self._standalone_history: List[Dict[str, str]] = [{"role": "system", "content": self.system_prompt}]

        # F. System-1 Decision Model Calibration & Optional Layered Decision Adapter (Variant B)
        init_log_temp = math.log(max(0.15, float(config.decision.default_temperature)))
        self.decision_log_temperatures = nn.Parameter(
            torch.full((3,), init_log_temp, device=ref_dev, dtype=torch.float32)
        )
        self.decision_router: Optional[AffectiveHyperRouter] = None
        self.decision_hooked_layer_indices: List[int] = []
        self.decision_layer_to_pos: Dict[int, int] = {}
        if config.decision.decision_adapter_enabled:
            self.enable_decision_adapter()

    @property
    def decision_adapter_active(self) -> bool:
        return self.decision_router is not None

    def enable_decision_adapter(
        self,
        num_bases: Optional[int] = None,
        rank: Optional[int] = None,
        alpha: Optional[float] = None,
        router_hidden_dim: Optional[int] = None,
        dropout: float = 0.05,
    ) -> None:
        """Attach Variant B layered decision-only Basis-LoRA + router on top of v0.3 weights.

        Zero-initialized so decision outputs match v0.3 identically before fine-tuning, and
        completely bypassed during chat (decision_mode=False) for zero chat regression.
        """
        dcfg = self.config.decision
        n_bases = num_bases if num_bases is not None else dcfg.decision_adapter_num_bases
        r = rank if rank is not None else dcfg.decision_adapter_rank
        a = alpha if alpha is not None else dcfg.decision_adapter_alpha
        r_hid = router_hidden_dim if router_hidden_dim is not None else dcfg.decision_adapter_router_hidden_dim

        start_idx = int(self.num_layers * dcfg.decision_adapter_start_layer_fraction)
        dec_layers: List[int] = []
        for idx in self.hooked_layer_indices:
            if idx < start_idx:
                continue
            mods = self.bilinear_modules.get(idx, [])
            if mods:
                for mod in mods:
                    mod.attach_decision_adapter(num_bases=n_bases, rank=r, alpha=a, dropout=dropout)
                dec_layers.append(idx)

        self.decision_hooked_layer_indices = sorted(dec_layers)
        self.decision_layer_to_pos = {idx: pos for pos, idx in enumerate(self.decision_hooked_layer_indices)}
        self.decision_router = AffectiveHyperRouter(
            state_dim=self.config.manifold.state_dim,
            num_hooked_layers=len(self.decision_hooked_layer_indices),
            num_bases=n_bases,
            hidden_dim=r_hid,
        ).to(device=self.device, dtype=torch.float32)

    def unified_lora_parameters(self) -> List[nn.Parameter]:
        """Trainable parameters for Variant A (unified chat + decision checkpoint)."""
        params: List[nn.Parameter] = list(self.router.parameters())
        for mods in self.bilinear_modules.values():
            for mod in mods:
                params.extend([mod.lora_A, mod.lora_B])
        params.append(self.decision_log_temperatures)
        return params

    def decision_adapter_parameters(self) -> List[nn.Parameter]:
        """Trainable parameters for Variant B (layered decision-only adapter on frozen v0.3)."""
        if self.decision_router is None:
            raise RuntimeError("Decision adapter is not enabled. Call enable_decision_adapter() first.")
        params: List[nn.Parameter] = list(self.decision_router.parameters())
        for idx in self.decision_hooked_layer_indices:
            for mod in self.bilinear_modules.get(idx, []):
                if mod.dec_lora_A is not None and mod.dec_lora_B is not None:
                    params.extend([mod.dec_lora_A, mod.dec_lora_B])
        params.append(self.decision_log_temperatures)
        return params

    def orthogonality_loss(self, decision_only: bool = False) -> torch.Tensor:
        """Mean basis orthogonality regularizer across hooked fast-weight modules."""
        losses: List[torch.Tensor] = []
        target_layers = self.decision_hooked_layer_indices if decision_only else self.hooked_layer_indices
        for idx in target_layers:
            for mod in self.bilinear_modules.get(idx, []):
                losses.append(mod.decision_orthogonality_loss() if decision_only else mod.orthogonality_loss())
        if not losses:
            return torch.tensor(0.0, device=self.device, dtype=torch.float32)
        return torch.stack(losses).mean()

    def decision_temperature(self, question_type: str = "choice") -> torch.Tensor:
        """Positive learned calibration temperature for a given decision question type."""
        idx = QUESTION_TYPE_TO_IDX.get(question_type, 0)
        return torch.exp(self.decision_log_temperatures[idx]).clamp(min=0.15, max=5.0)

    def _resolve_special(self, token_str: str) -> Optional[int]:
        if hasattr(self.tokenizer, "convert_tokens_to_ids"):
            tid = self.tokenizer.convert_tokens_to_ids(token_str)
            unk = getattr(self.tokenizer, "unk_token_id", None)
            if isinstance(tid, int) and tid >= 0 and tid != unk:
                return tid
        return None

    def _resolve_sentence_ends(self) -> set[int]:
        ids: set[int] = set()
        if hasattr(self.tokenizer, "encode"):
            for s in (".", "!", "?", "\n", ".\n", "!\n", "?\n", '."', '!"', '?"', "—", "..."):
                try:
                    toks = self.tokenizer.encode(s, add_special_tokens=False)
                    if toks:
                        ids.add(int(toks[-1]))
                except Exception:
                    pass
        return ids

    def _populate_routing_from_state(self, state: AffectiveLimbicState) -> None:
        """Compute per-batch LoRA weights, gains, and 12 mechanism signals from S_t.e_t."""
        bsz = state.batch_size
        e_t = state.e_t.to(device=self.device, dtype=torch.float32)  # [B, state_dim]
        weights, gains = self.router(e_t)  # [B, L_hook, M], [B, L_hook]

        plans: List[PacingPlan] = [
            compute_pacing_plan(AffectiveState(vector=e_t[b]), self.config.mechanisms)
            for b in range(bsz)
        ]
        dev = self.device
        adapter_dt = weights.dtype
        rank = int(self.config.lora.rank)
        lora_scaling = float(self.config.lora.alpha) / float(rank)
        for mods in self.bilinear_modules.values():
            if mods:
                adapter_dt = mods[0].lora_A.dtype
                rank = mods[0].rank
                lora_scaling = mods[0].scaling
                break
        self._ctx.plans = plans
        self._ctx.lora_weights = weights.to(device=dev, dtype=adapter_dt)
        self._ctx.lora_gains = gains.to(device=dev, dtype=adapter_dt)
        self._ctx.lora_w_rep = (
            (weights * (gains.unsqueeze(-1) * lora_scaling))
            .repeat_interleave(rank, dim=-1)
            .to(device=dev, dtype=adapter_dt)
            .contiguous()
        )
        self._ctx.layer_to_pos = self.layer_to_pos
        if self.decision_router is not None and self._ctx.decision_mode:
            dec_w, dec_g = self.decision_router(e_t)
            self._ctx.decision_lora_weights = dec_w.to(device=dev, dtype=adapter_dt)
            self._ctx.decision_lora_gains = dec_g.to(device=dev, dtype=adapter_dt)
            self._ctx.decision_layer_to_pos = self.decision_layer_to_pos
        else:
            self._ctx.decision_lora_weights = None
            self._ctx.decision_lora_gains = None
            self._ctx.decision_layer_to_pos = None

        self._ctx.attn_sharpness = torch.tensor([p.attn_sharpness for p in plans], device=dev, dtype=adapter_dt)
        self._ctx.head_gain = torch.tensor([p.head_dampen_gain for p in plans], device=dev, dtype=adapter_dt)
        self._ctx.mlp_scale = torch.tensor([p.mlp_effort_scale for p in plans], device=dev, dtype=adapter_dt)
        self._ctx.refinement_scale = torch.tensor([p.refinement_scale for p in plans], device=dev, dtype=adapter_dt)
        self._ctx.jitter_scale = torch.tensor([p.jitter_scale for p in plans], device=dev, dtype=torch.float32)
        self._ctx.creative_drift_scale = torch.tensor([p.creative_drift_scale for p in plans], device=dev, dtype=torch.float32)
        self._ctx.jump_prob = torch.tensor([p.jump_prob for p in plans], device=dev, dtype=torch.float32)
        self._ctx.confidence_scale = torch.tensor([p.confidence_scale for p in plans], device=dev, dtype=torch.float32)
        self._ctx.eos_bias = torch.tensor([p.eos_bias for p in plans], device=dev, dtype=torch.float32)
        self._ctx.novelty_boost = torch.tensor([p.novelty_boost for p in plans], device=dev, dtype=torch.float32)
        self._ctx.think_budget = torch.tensor([p.think_budget_tokens for p in plans], device=dev, dtype=torch.long)

    def _native_limbic_update(self, h_mid: torch.Tensor, ctx: _ForwardRuntimeContext) -> None:
        """Inside-the-graph bounded-step emotional state update at middle layer L/2."""
        st = ctx.state
        assert st is not None
        target, salience, rumination = self.appraisal(
            hidden_states=h_mid.detach(),
            e_prev=st.e_t.to(device=h_mid.device, dtype=torch.float32),
            attention_mask=ctx.attention_mask,
            self_telemetry=st.self_telemetry.to(device=h_mid.device, dtype=torch.float32),
        )
        e_next, _alpha = self.dynamics(
            e_prev=st.e_t.to(device=h_mid.device, dtype=torch.float32),
            appraisal_target=target,
            rumination_delta=rumination,
        )
        st.e_t = e_next.detach()
        peak_idx = salience.argmax(dim=-1)  # [B]
        bsz = h_mid.shape[0]
        h_trig = h_mid[torch.arange(bsz, device=h_mid.device), peak_idx].detach().float()
        st.h_trigger = h_trig
        ctx.last_token_salience = salience.detach()
        # Immediately refresh upper-half fast weights & gates using the updated e_t!
        self._populate_routing_from_state(st)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Any = None,
        affective_state: Optional[AffectiveLimbicState] = None,
        update_limbic_state: bool = False,
        use_cache: bool = True,
        skip_routing_refresh: bool = False,
        decision_mode: bool = False,
        enable_readout_jump: Optional[bool] = None,
        skip_affective_modulation: bool = False,
    ) -> AffectiveNativeOutput:
        """Native LG-FWT forward pass: zero hooks, zero external processors, batch-capable."""
        bsz = input_ids.shape[0]
        st = (
            affective_state
            if affective_state is not None
            else AffectiveLimbicState.init_neutral(bsz, self.config, self.hidden_size, self.mem_dim, self.device)
        )
        if skip_affective_modulation:
            self._ctx.active = False
            self._ctx.update_limbic = False
            self._ctx.decision_mode = False
            self._ctx.enable_readout_jump = False
            self._ctx.attention_mask = attention_mask
            self._ctx.state = st
        else:
            self._ctx.active = True
            self._ctx.update_limbic = update_limbic_state
            self._ctx.decision_mode = decision_mode
            self._ctx.enable_readout_jump = (
                self.config.decision.enable_readout_jump
                if enable_readout_jump is None
                else bool(enable_readout_jump)
            )
            self._ctx.attention_mask = attention_mask
            self._ctx.state = st
            if not skip_routing_refresh or self._ctx.lora_weights is None:
                self._populate_routing_from_state(st)

        try:
            fwd_kwargs: Dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "past_key_values": past_key_values,
                "use_cache": use_cache,
            }
            if position_ids is not None:
                fwd_kwargs["position_ids"] = position_ids
            out = self.base_model(**fwd_kwargs)
        finally:
            plans = list(self._ctx.plans or []) if not skip_affective_modulation else []
            w_tel = (
                self._ctx.lora_weights.detach()
                if (not skip_affective_modulation and self._ctx.lora_weights is not None)
                else None
            )
            g_tel = (
                self._ctx.lora_gains.detach()
                if (not skip_affective_modulation and self._ctx.lora_gains is not None)
                else None
            )
            grad_ckpt_recompute_pending = (
                torch.is_grad_enabled()
                and not skip_affective_modulation
                and self.base_model.training
                and bool(getattr(self.base_model, "is_gradient_checkpointing", False))
            )
            if not grad_ckpt_recompute_pending:
                self._ctx.active = False
                self._ctx.decision_mode = False
            self._ctx.update_limbic = False
            self._ctx.enable_readout_jump = False

        tel_list: List[Dict[str, Any]] = []
        for b in range(bsz):
            if w_tel is not None and g_tel is not None:
                tel_list.append({
                    "active": True,
                    "mean_basis_weights": [round(float(x), 3) for x in w_tel[b].mean(dim=0).tolist()],
                    "mean_layer_gain": round(float(g_tel[b].mean().item()), 3),
                    "num_hooked_layers": len(self.hooked_layer_indices),
                    "decision_adapter_active": bool(decision_mode and self.decision_router is not None),
                })
            else:
                tel_list.append({"active": False})

        return AffectiveNativeOutput(
            logits=out.logits,
            past_key_values=getattr(out, "past_key_values", None),
            affective_state=st,
            pacing_plans=plans,
            lora_telemetry=tel_list,
        )

    def _format_messages(self, messages: List[Dict[str, str]], enable_thinking: bool = True) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
                )
            except TypeError:
                return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\nASSISTANT:"

    def _tokenize_batch(
        self,
        texts: List[str],
        max_length: int = 512,
        pad_left: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tokenize a batch of strings cleanly for both HF tokenizers and minimal dummy tokenizers."""
        pad_id = int(getattr(self.tokenizer, "pad_token_id", None) or self.eos_token_id)
        try:
            old_side = getattr(self.tokenizer, "padding_side", "right")
            if pad_left and hasattr(self.tokenizer, "padding_side"):
                self.tokenizer.padding_side = "left"
            if getattr(self.tokenizer, "pad_token_id", None) is None and hasattr(self.tokenizer, "pad_token_id"):
                self.tokenizer.pad_token_id = self.eos_token_id
            enc = self.tokenizer(
                texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length
            )
            if pad_left and hasattr(self.tokenizer, "padding_side"):
                self.tokenizer.padding_side = old_side
            ids = enc["input_ids"].to(self.device)
            mask = enc.get("attention_mask")
            mask = torch.ones_like(ids) if mask is None else mask.to(self.device)
            return ids, mask
        except TypeError:
            seqs: List[List[int]] = []
            for s in texts:
                enc = self.tokenizer(s, return_tensors="pt", truncation=True, max_length=max_length)
                seqs.append(enc["input_ids"][0].tolist()[:max_length])
            max_l = max(len(x) for x in seqs)
            ids_rows: List[List[int]] = []
            mask_rows: List[List[int]] = []
            for x in seqs:
                pad_n = max_l - len(x)
                if pad_left:
                    ids_rows.append([pad_id] * pad_n + x)
                    mask_rows.append([0] * pad_n + [1] * len(x))
                else:
                    ids_rows.append(x + [pad_id] * pad_n)
                    mask_rows.append([1] * len(x) + [0] * pad_n)
            return (
                torch.tensor(ids_rows, device=self.device, dtype=torch.long),
                torch.tensor(mask_rows, device=self.device, dtype=torch.long),
            )

    @torch.no_grad()
    def generate_batch_native(
        self,
        prompts: List[str],
        affective_state: AffectiveLimbicState,
        user_messages_for_appraisal: Optional[List[str]] = None,
        do_sample: bool = True,
        max_new_tokens_cap: Optional[int] = None,
    ) -> Tuple[List[str], AffectiveLimbicState, List[PacingPlan], List[Dict[str, Any]], List[List[float]]]:
        """Pure native batched generation (supports B >= 1 simultaneous users in DIFFERENT moods!).
        Uses zero external hooks and zero external LogitsProcessors.
        """
        bsz = len(prompts)
        assert affective_state.batch_size == bsz
        affective_state.reset_turn_counters()

        # 1. If incoming user text is provided, update S_t cleanly via middle-layer LimbicRecurrentCell
        if user_messages_for_appraisal is not None:
            msg_ids, msg_mask = self._tokenize_batch(user_messages_for_appraisal, max_length=512, pad_left=False)
            self.forward(
                input_ids=msg_ids,
                attention_mask=msg_mask,
                affective_state=affective_state,
                update_limbic_state=True,
                use_cache=False,
            )

        # 2. Tokenize full prompts (left-pad for batched decoding)
        input_ids, attn_mask = self._tokenize_batch(prompts, max_length=2048, pad_left=True)

        # Detect if Qwen3 chat template opened <think> at the tail of the prompt
        tail = input_ids[:, max(0, input_ids.shape[1] - 4) :]
        if self.think_start_id is not None:
            for b in range(bsz):
                if bool((tail[b] == self.think_start_id).any().item()):
                    affective_state.phase_counters[b, 0] = 1

        # 3. Prefill pass (compute RoPE-exact position_ids for left-padded B > 1 batches)
        prefill_pos = attn_mask.long().cumsum(dim=-1) - 1
        prefill_pos.masked_fill_(attn_mask == 0, 0)
        prefill_out = self.forward(
            input_ids=input_ids,
            attention_mask=attn_mask,
            position_ids=prefill_pos,
            past_key_values=None,
            affective_state=affective_state,
            update_limbic_state=False,
            use_cache=True,
        )
        past_kv = prefill_out.past_key_values
        plans = prefill_out.pacing_plans
        lora_tel = prefill_out.lora_telemetry

        max_steps = max(p.max_new_tokens for p in plans)
        effective_think_budgets = [p.think_budget_tokens for p in plans]
        if max_new_tokens_cap is not None:
            max_steps = min(max_steps, max_new_tokens_cap)
            cap_think = max(24, int(max_steps * 0.50))
            effective_think_budgets = [min(b, cap_think) for b in effective_think_budgets]
        think_budget_override = torch.tensor(effective_think_budgets, device=self.device, dtype=torch.long)

        generated: List[List[int]] = [[] for _ in range(bsz)]
        entropies: List[List[float]] = [[] for _ in range(bsz)]
        finished = torch.zeros(bsz, device=self.device, dtype=torch.bool)
        next_logits = prefill_out.logits[:, -1, :]
        last_toks = input_ids[:, -1]
        recent_window = torch.empty((bsz, 0), device=self.device, dtype=torch.long)

        # 4. Autoregressive decode loop using ONLY native phase_lm_head & native forward()
        # Hoist constant per-turn routing & top_k outside the decode loop (30%+ faster decoding!)
        self._ctx.state = affective_state
        self._populate_routing_from_state(affective_state)
        self._ctx.think_budget = think_budget_override
        gen_cfg = getattr(self.base_model, "generation_config", None)
        top_k = int(getattr(gen_cfg, "top_k", 20) or 20)

        for step in range(max_steps):
            self._ctx.active = True
            self._ctx.state = affective_state
            self._ctx.think_budget = think_budget_override

            mod_logits = self.phase_lm_head.modulate_next_token_logits(
                next_logits,
                last_token_ids=last_toks,
                ctx=self._ctx,
                recent_token_ids=recent_window if recent_window.shape[1] > 0 else None,
            )
            self._ctx.active = False

            next_ids = torch.zeros(bsz, device=self.device, dtype=torch.long)
            for b in range(bsz):
                if finished[b]:
                    next_ids[b] = self.eos_token_id
                    continue
                l_b = mod_logits[b].float()
                # Fast entropy estimate on top-64 logits (avoids full 151k-vocab log-softmax overhead)
                k_ent = min(64, l_b.shape[-1])
                top_ent = torch.topk(l_b, k_ent).values
                p_ent = torch.softmax(top_ent, dim=-1)
                ent = -(p_ent * p_ent.clamp(min=1e-9).log()).sum().item()
                if not math.isnan(ent) and not math.isinf(ent):
                    entropies[b].append(ent)

                if do_sample:
                    temp = max(0.05, plans[b].temperature)
                    scaled = l_b / temp
                    k_use = min(top_k, scaled.shape[-1]) if top_k > 0 else min(64, scaled.shape[-1])
                    top_vals, top_idx = torch.topk(scaled, k_use)
                    # If forced </think> masked all but 1 token to -inf, top_vals[0] is finite and rest are -inf
                    if not torch.isfinite(top_vals[0]):
                        pick = int(top_idx[0].item())
                    else:
                        top_p = plans[b].top_p
                        probs_k = torch.softmax(top_vals, dim=-1)
                        if top_p < 0.999 and k_use > 1:
                            cum_p = torch.cumsum(probs_k, dim=-1)
                            remove = cum_p > top_p
                            remove[1:] = remove[:-1].clone()
                            remove[0] = False
                            top_vals = top_vals.masked_fill(remove, -float("inf"))
                            probs_k = torch.softmax(top_vals, dim=-1)
                        pick = int(top_idx[torch.multinomial(probs_k, 1).item()].item())
                else:
                    pick = int(torch.argmax(l_b).item())

                next_ids[b] = pick
                if pick == self.eos_token_id or (step + 1) >= plans[b].max_new_tokens:
                    finished[b] = True
                else:
                    generated[b].append(pick)

            if bool(finished.all().item()):
                break

            recent_window = torch.cat([recent_window, next_ids.unsqueeze(1)], dim=1)[:, -64:]
            attn_mask = torch.cat([attn_mask, torch.ones((bsz, 1), device=self.device, dtype=attn_mask.dtype)], dim=1)
            step_pos = (attn_mask.long().sum(dim=-1, keepdim=True) - 1).clamp(min=0)
            step_out = self.forward(
                input_ids=next_ids.unsqueeze(1),
                attention_mask=attn_mask,
                position_ids=step_pos,
                past_key_values=past_kv,
                affective_state=affective_state,
                update_limbic_state=False,
                use_cache=True,
                skip_routing_refresh=True,
            )
            past_kv = step_out.past_key_values
            next_logits = step_out.logits[:, -1, :]
            last_toks = next_ids

        texts = [
            self.tokenizer.decode(toks, skip_special_tokens=False).replace(self.tokenizer.eos_token or "", "").strip()
            for toks in generated
        ]
        # Update per-item self_telemetry for next turn's rumination
        for b in range(bsz):
            tel = SelfTelemetry.from_generation(
                text=texts[b],
                token_entropies=entropies[b],
                budget_truncated=bool(affective_state.think_truncated[b].item()),
            )
            affective_state.self_telemetry[b] = tel.to_tensor(self.device, torch.float32)

        return texts, affective_state, plans, lora_tel, entropies

    @torch.no_grad()
    def generate_stream_native(
        self,
        prompt: str,
        affective_state: AffectiveLimbicState,
        user_message_for_appraisal: Optional[str] = None,
        do_sample: bool = True,
        max_new_tokens_cap: int = 135,
        think_budget_cap: Optional[int] = 32,
    ):
        """Real-time single-user streaming generator for live text + sentence-streamed audio.

        Yields:
          1. {"event": "appraisal", "state": ..., "pacing": ..., "lora_telemetry": ...}
             immediately after prefill (so 3D avatar expression/lights react in <1s!).
          2. {"event": "delta", "delta": ..., "visible_text": ..., "jumps": ...}
             as each visible spoken token decodes after </think>.
          3. {"event": "done", "response": ..., "thinking": ..., "state": ..., ...}
             upon completion.
        """
        assert affective_state.batch_size == 1
        affective_state.reset_turn_counters()

        # 1. Middle-layer limbic appraisal
        if user_message_for_appraisal is not None:
            msg_ids, msg_mask = self._tokenize_batch([user_message_for_appraisal], max_length=512, pad_left=False)
            self.forward(
                input_ids=msg_ids,
                attention_mask=msg_mask,
                affective_state=affective_state,
                update_limbic_state=True,
                use_cache=False,
            )

        # 2. Prefill pass
        input_ids, attn_mask = self._tokenize_batch([prompt], max_length=2048, pad_left=True)
        in_think_initially = False
        tail_list = input_ids[0, max(0, input_ids.shape[1] - 8) :].tolist()
        if self.think_start_id is not None and self.think_start_id in tail_list:
            last_start = len(tail_list) - 1 - tail_list[::-1].index(self.think_start_id)
            last_end = (
                len(tail_list) - 1 - tail_list[::-1].index(self.think_end_id)
                if (self.think_end_id is not None and self.think_end_id in tail_list)
                else -1
            )
            if last_start > last_end:
                affective_state.phase_counters[0, 0] = 1
                in_think_initially = True

        prefill_pos = attn_mask.long().cumsum(dim=-1) - 1
        prefill_pos.masked_fill_(attn_mask == 0, 0)
        prefill_out = self.forward(
            input_ids=input_ids,
            attention_mask=attn_mask,
            position_ids=prefill_pos,
            past_key_values=None,
            affective_state=affective_state,
            update_limbic_state=False,
            use_cache=True,
        )
        past_kv = prefill_out.past_key_values
        plan = prefill_out.pacing_plans[0]
        lora_tel = prefill_out.lora_telemetry[0]

        aff_dict = AffectiveState(vector=affective_state.e_t[0]).to_dict()
        plan_dict = plan.to_dict()

        # Immediately yield emotional appraisal so 3D avatar expression & lighting react right away!
        yield {
            "event": "appraisal",
            "state": aff_dict,
            "pacing": plan_dict,
            "lora_telemetry": lora_tel,
            "latent_jumps": int(affective_state.jump_counts[0].item()),
            "fast_mem_norm": round(float(affective_state.fast_mem[0].norm().item()), 4),
        }

        max_steps = min(plan.max_new_tokens, max_new_tokens_cap)
        eff_think = plan.think_budget_tokens
        if think_budget_cap is not None:
            # Preserve emotional modulation (flustered gets less than calm/focused) inside real-time cap
            scale = max(0.35, min(1.0, plan.think_budget_tokens / 420.0))
            eff_think = max(14, min(eff_think, int(round(think_budget_cap * scale))))
        think_budget_override = torch.tensor([eff_think], device=self.device, dtype=torch.long)

        generated: List[int] = []
        visible_toks: List[int] = []
        entropies: List[float] = []
        in_think = in_think_initially
        prev_vis_str = ""

        # Anti-verbatim-copy set: mildly penalize copying the immediately preceding assistant turn word-for-word
        prompt_tail_len = min(72, max(0, input_ids.shape[1] - 12))
        prev_turn_toks = (
            torch.unique(input_ids[0, -prompt_tail_len:])
            if prompt_tail_len > 8
            else None
        )

        next_logits = prefill_out.logits[:, -1, :]
        last_toks = input_ids[:, -1]
        recent_window = torch.empty((1, 0), device=self.device, dtype=torch.long)

        self._ctx.state = affective_state
        self._populate_routing_from_state(affective_state)
        self._ctx.think_budget = think_budget_override
        gen_cfg = getattr(self.base_model, "generation_config", None)
        top_k = int(getattr(gen_cfg, "top_k", 20) or 20)

        for step in range(max_steps):
            self._ctx.active = True
            self._ctx.state = affective_state
            self._ctx.think_budget = think_budget_override
            mod_logits = self.phase_lm_head.modulate_next_token_logits(
                next_logits,
                last_token_ids=last_toks,
                ctx=self._ctx,
                recent_token_ids=recent_window if recent_window.shape[1] > 0 else None,
            )
            self._ctx.active = False

            l_b = mod_logits[0].float()
            # Prevent verbatim parroting of previous assistant turn without suppressing natural speech
            if prev_turn_toks is not None and not in_think:
                pv = l_b[prev_turn_toks]
                l_b[prev_turn_toks] = torch.where(pv > 0, pv / 1.18, pv * 1.18)

            k_ent = min(64, l_b.shape[-1])
            top_ent = torch.topk(l_b, k_ent).values
            p_ent = torch.softmax(top_ent, dim=-1)
            ent = -(p_ent * p_ent.clamp(min=1e-9).log()).sum().item()
            if not math.isnan(ent) and not math.isinf(ent):
                entropies.append(ent)

            if do_sample:
                temp = max(0.55, plan.temperature)
                scaled = l_b / temp
                k_use = min(top_k, scaled.shape[-1]) if top_k > 0 else min(64, scaled.shape[-1])
                top_vals, top_idx = torch.topk(scaled, k_use)
                if not torch.isfinite(top_vals[0]):
                    pick = int(top_idx[0].item())
                else:
                    top_p = plan.top_p
                    probs_k = torch.softmax(top_vals, dim=-1)
                    if top_p < 0.999 and k_use > 1:
                        cum_p = torch.cumsum(probs_k, dim=-1)
                        remove = cum_p > top_p
                        remove[1:] = remove[:-1].clone()
                        remove[0] = False
                        top_vals = top_vals.masked_fill(remove, -float("inf"))
                        probs_k = torch.softmax(top_vals, dim=-1)
                    pick = int(top_idx[torch.multinomial(probs_k, 1).item()].item())
            else:
                pick = int(torch.argmax(l_b).item())

            if pick == self.eos_token_id:
                break
            generated.append(pick)

            if self.think_start_id is not None and pick == self.think_start_id:
                in_think = True
            elif self.think_end_id is not None and pick == self.think_end_id:
                in_think = False
            elif not in_think:
                visible_toks.append(pick)
                vis_str = self.tokenizer.decode(visible_toks, skip_special_tokens=True).lstrip()
                if not vis_str.endswith("\ufffd") and len(vis_str) > len(prev_vis_str):
                    delta = vis_str[len(prev_vis_str) :]
                    prev_vis_str = vis_str
                    yield {
                        "event": "delta",
                        "delta": delta,
                        "visible_text": vis_str,
                        "jumps": int(affective_state.jump_counts[0].item()),
                    }

            if (step + 1) >= max_steps:
                break

            next_ids = torch.tensor([pick], device=self.device, dtype=torch.long)
            recent_window = torch.cat([recent_window, next_ids.unsqueeze(1)], dim=1)[:, -64:]
            attn_mask = torch.cat([attn_mask, torch.ones((1, 1), device=self.device, dtype=attn_mask.dtype)], dim=1)
            step_pos = (attn_mask.long().sum(dim=-1, keepdim=True) - 1).clamp(min=0)
            step_out = self.forward(
                input_ids=next_ids.unsqueeze(1),
                attention_mask=attn_mask,
                position_ids=step_pos,
                past_key_values=past_kv,
                affective_state=affective_state,
                update_limbic_state=False,
                use_cache=True,
                skip_routing_refresh=True,
            )
            past_kv = step_out.past_key_values
            next_logits = step_out.logits[:, -1, :]
            last_toks = next_ids

        raw_text = self.tokenizer.decode(generated, skip_special_tokens=False).replace(self.tokenizer.eos_token or "", "").strip()
        thinking, response = split_thinking_and_response(raw_text)
        if not response and thinking:
            response = thinking

        tel = SelfTelemetry.from_generation(
            text=raw_text,
            token_entropies=entropies,
            budget_truncated=bool(affective_state.think_truncated[0].item()),
        )
        affective_state.self_telemetry[0] = tel.to_tensor(self.device, torch.float32)

        yield {
            "event": "done",
            "raw_text": raw_text,
            "thinking": thinking,
            "response": response,
            "state": AffectiveState(vector=affective_state.e_t[0]).to_dict(),
            "pacing": plan_dict,
            "lora_telemetry": lora_tel,
            "latent_jumps": int(affective_state.jump_counts[0].item()),
            "fast_mem_norm": round(float(affective_state.fast_mem[0].norm().item()), 4),
            "updated_state": affective_state,
        }

    def reset_session(self) -> None:
        self._standalone_state = AffectiveLimbicState.init_neutral(
            1, self.config, self.hidden_size, self.mem_dim, self.device
        )
        self._standalone_history = [{"role": "system", "content": self.system_prompt}]

    @torch.no_grad()
    def chat_turn(
        self,
        user_text: str,
        do_sample: bool = True,
        max_new_tokens_cap: Optional[int] = None,
    ) -> NativeTurnResult:
        """Standalone single-turn chat API (zero runner required!)."""
        if self._standalone_state is None:
            self.reset_session()
        assert self._standalone_state is not None
        self._standalone_history.append({"role": "user", "content": user_text})
        prompt_str = self._format_messages(self._standalone_history)

        texts, st, plans, tel, _ = self.generate_batch_native(
            prompts=[prompt_str],
            affective_state=self._standalone_state,
            user_messages_for_appraisal=[user_text],
            do_sample=do_sample,
            max_new_tokens_cap=max_new_tokens_cap,
        )
        raw = texts[0]
        thinking, response = split_thinking_and_response(raw)
        if not response and thinking:
            response = thinking
        self._standalone_history.append({"role": "assistant", "content": response})
        aff_dict = AffectiveState(vector=st.e_t[0]).to_dict()
        return NativeTurnResult(
            response=response,
            thinking=thinking,
            raw_output=raw,
            state=aff_dict,
            pacing=plans[0].to_dict(),
            lora_telemetry=tel[0],
            latent_jumps=int(st.jump_counts[0].item()),
            think_truncated=bool(st.think_truncated[0].item()),
        )

    # ------------------------------------------------------------------
    # System-1 Affective Decision Model API (Zero Text Generation!)
    # ------------------------------------------------------------------

    def score_decision_candidates(
        self,
        prompts: List[str],
        affective_state: AffectiveLimbicState,
        num_options: int,
        question_type: str = "choice",
        shared_past_kv: Any = None,
        shared_prefix_mask: Optional[torch.Tensor] = None,
        enable_readout_jump: Optional[bool] = None,
        apply_confidence_scale: bool = True,
        apply_learned_temperature: bool = True,
        skip_affective_modulation: bool = False,
        decision_mode: bool = True,
        use_cache: bool = True,
        max_length: int = 2048,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[PacingPlan], List[Dict[str, Any]]]:
        """Differentiable prefix-free suffix-trie scoring over candidate identifiers (`1]`..`K]`).

        Runs one prefill pass (or appends suffixes onto a cloned shared-state KV-cache) followed
        by at most max_len(identifier) batched 1-token forward steps over the suffix trie.
        When `use_cache=False` (used during gradient-checkpointed 9B/27B training) and all K
        candidates have unique first tokens (e.g. `1`..`9`), scores directly from the single
        prefill pass without retaining a KV-cache graph.
        """
        bsz = len(prompts)
        assert affective_state.batch_size == bsz

        trie = CandidateSuffixTrie(
            num_options=num_options,
            tokenizer=self.tokenizer,
            suffix_close=self.config.decision.suffix_close,
        )
        # Fast 1-pass no-cache path for gradient-checkpointed training when first tokens uniquely identify options
        first_toks = [seq[0] for seq in trie.candidate_token_seqs]
        can_single_step_nocache = (not use_cache) and (shared_past_kv is None) and (len(set(first_toks)) == num_options)

        if shared_past_kv is not None:
            assert shared_prefix_mask is not None
            prefix_len = kv_cache_seq_len(shared_past_kv)
            suffix_ids, suffix_mask = self._tokenize_batch(prompts, max_length=max_length, pad_left=False)
            full_mask = torch.cat([shared_prefix_mask.to(device=self.device, dtype=suffix_mask.dtype), suffix_mask], dim=1)
            prefix_valid = shared_prefix_mask.to(device=self.device).long().sum(dim=-1, keepdim=True)
            suffix_pos = (prefix_valid + suffix_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
            cloned_kv = select_and_clone_kv_cache(shared_past_kv, torch.arange(bsz, device=self.device, dtype=torch.long))
            prefill_out = self.forward(
                input_ids=suffix_ids,
                attention_mask=full_mask,
                position_ids=suffix_pos,
                past_key_values=cloned_kv,
                affective_state=affective_state,
                update_limbic_state=False,
                use_cache=True,
                decision_mode=decision_mode,
                enable_readout_jump=enable_readout_jump,
                skip_affective_modulation=skip_affective_modulation,
            )
            _ = prefix_len
        else:
            input_ids, full_mask = self._tokenize_batch(prompts, max_length=max_length, pad_left=True)
            prefill_pos = (full_mask.long().cumsum(dim=-1) - 1).masked_fill(full_mask == 0, 0)
            prefill_out = self.forward(
                input_ids=input_ids,
                attention_mask=full_mask,
                position_ids=prefill_pos,
                past_key_values=None,
                affective_state=affective_state,
                update_limbic_state=False,
                use_cache=not can_single_step_nocache,
                decision_mode=decision_mode,
                enable_readout_jump=enable_readout_jump,
                skip_affective_modulation=skip_affective_modulation,
            )

        if can_single_step_nocache:
            step_lp = F.log_softmax(prefill_out.logits[:, -1, :].float(), dim=-1)  # [B, V]
            tok_idx = torch.tensor(first_toks, device=step_lp.device, dtype=torch.long)
            cand_lp = step_lp.index_select(-1, tok_idx)  # [B, K]
            if apply_confidence_scale and not skip_affective_modulation and prefill_out.pacing_plans:
                conf = torch.tensor(
                    [p.confidence_scale for p in prefill_out.pacing_plans],
                    device=cand_lp.device,
                    dtype=torch.float32,
                )
                cand_lp = cand_lp * conf[:, None]
            if apply_learned_temperature and not skip_affective_modulation:
                temp = self.decision_temperature(question_type).to(device=cand_lp.device, dtype=torch.float32)
                cand_lp = cand_lp / temp
            return cand_lp, prefill_out.logits, prefill_out.pacing_plans, prefill_out.lora_telemetry

        results_per_batch: List[List[Optional[torch.Tensor]]] = [[None] * num_options for _ in range(bsz)]

        cur_logits = prefill_out.logits[:, -1, :]  # [B, V]
        cur_kv = prefill_out.past_key_values
        cur_attn_mask = full_mask
        cur_state = affective_state
        cur_batch_ids = torch.arange(bsz, device=self.device, dtype=torch.long)
        cur_nodes = [trie.root for _ in range(bsz)]
        cur_lp = torch.zeros(bsz, device=self.device, dtype=torch.float32)

        while cur_nodes:
            step_log_probs = F.log_softmax(cur_logits.float(), dim=-1)  # [N_cur, V]
            next_parent_rows: List[int] = []
            next_batch_ids: List[int] = []
            next_tok_ids: List[int] = []
            next_nodes = []
            next_lps: List[torch.Tensor] = []

            for row_idx, node in enumerate(cur_nodes):
                b_orig = int(cur_batch_ids[row_idx].item())
                for tok_id, child in node.children.items():
                    lp = cur_lp[row_idx] + step_log_probs[row_idx, tok_id]
                    if child.option_idx is not None:
                        results_per_batch[b_orig][child.option_idx] = lp
                    if child.children:
                        next_parent_rows.append(row_idx)
                        next_batch_ids.append(b_orig)
                        next_tok_ids.append(tok_id)
                        next_nodes.append(child)
                        next_lps.append(lp)

            if not next_nodes:
                break

            parent_idx_t = torch.tensor(next_parent_rows, device=self.device, dtype=torch.long)
            next_kv = select_and_clone_kv_cache(cur_kv, parent_idx_t)
            next_state = cur_state.index_select(parent_idx_t)
            parent_mask = cur_attn_mask.index_select(0, parent_idx_t)
            next_attn_mask = torch.cat(
                [parent_mask, torch.ones((len(next_nodes), 1), device=self.device, dtype=parent_mask.dtype)],
                dim=1,
            )
            next_pos = (next_attn_mask.long().sum(dim=-1, keepdim=True) - 1).clamp(min=0)
            next_input_ids = torch.tensor(next_tok_ids, device=self.device, dtype=torch.long).unsqueeze(1)

            step_out = self.forward(
                input_ids=next_input_ids,
                attention_mask=next_attn_mask,
                position_ids=next_pos,
                past_key_values=next_kv,
                affective_state=next_state,
                update_limbic_state=False,
                use_cache=True,
                skip_routing_refresh=False,
                decision_mode=decision_mode,
                enable_readout_jump=False,  # Jump fires once on readout prefill, not per-branch
                skip_affective_modulation=skip_affective_modulation,
            )
            cur_logits = step_out.logits[:, -1, :]
            cur_kv = step_out.past_key_values
            cur_attn_mask = next_attn_mask
            cur_state = next_state
            cur_nodes = next_nodes
            cur_batch_ids = torch.tensor(next_batch_ids, device=self.device, dtype=torch.long)
            cur_lp = torch.stack(next_lps, dim=0)

        rows: List[torch.Tensor] = []
        for b in range(bsz):
            for k in range(num_options):
                if results_per_batch[b][k] is None:
                    raise RuntimeError(f"Suffix trie failed to score option {k + 1} for batch item {b}.")
            rows.append(torch.stack([t for t in results_per_batch[b] if t is not None], dim=0))
        cand_lp = torch.stack(rows, dim=0)  # [B, K]

        if apply_confidence_scale and not skip_affective_modulation and prefill_out.pacing_plans:
            conf = torch.tensor(
                [p.confidence_scale for p in prefill_out.pacing_plans],
                device=cand_lp.device,
                dtype=torch.float32,
            )
            cand_lp = cand_lp * conf[:, None]

        if apply_learned_temperature and not skip_affective_modulation:
            temp = self.decision_temperature(question_type).to(device=cand_lp.device, dtype=torch.float32)
            cand_lp = cand_lp / temp

        return cand_lp, prefill_out.logits, prefill_out.pacing_plans, prefill_out.lora_telemetry

    def _use_decision_chat_template(self) -> bool:
        return bool(
            self.config.decision.use_chat_template
            and hasattr(self.tokenizer, "apply_chat_template")
            and getattr(self.tokenizer, "chat_template", None)
        )

    def _decision_answer_prefix(self) -> str:
        if self._use_decision_chat_template():
            return self.config.decision.chat_answer_prefix
        return self.config.decision.answer_prefix

    @torch.no_grad()
    def decide(
        self,
        state: str,
        questions: Sequence[Union[DecisionQuestion, Dict[str, Any]]],
        trigger_message: Optional[str] = None,
        include_trigger_in_context: Optional[bool] = None,
        affective_state: Optional[AffectiveLimbicState] = None,
        do_sample: bool = False,
        system_instruction: Optional[str] = None,
        max_length: int = 2048,
    ) -> DecisionResult:
        """Two-phase decoupled System-1 decision call (0 generated tokens).

        Phase 1 (optional): If `trigger_message` is provided, appraise ONLY `trigger_message`
        to update e_t, h_trigger, fast_mem F_t, and all dynamic LoRA / mechanistic gates.
        Phase 2: Prefill `state` ONCE into a shared KV-cache (excluding `trigger_message` unless
        `include_trigger_in_context=True`), then evaluate all `questions` cleanly with
        `update_limbic_state=False` via the prefix-free suffix trie.
        """
        t0 = time.perf_counter()
        parsed_questions = [
            question_from_dict(q, default_id=f"q{i}") for i, q in enumerate(questions)
        ]
        if not parsed_questions:
            raise ValueError("decide() requires at least one question.")

        inc_trigger = (
            self.config.decision.include_trigger_in_context_default
            if include_trigger_in_context is None
            else bool(include_trigger_in_context)
        )
        use_chat_tpl = self._use_decision_chat_template()
        ans_prefix = self._decision_answer_prefix()

        if affective_state is None:
            if self._standalone_state is None:
                self.reset_session()
            assert self._standalone_state is not None
            st = self._standalone_state
        else:
            st = affective_state

        assert st.batch_size == 1, "decide() expects batch_size == 1 (use decide_batch() for B > 1)."
        st.reset_turn_counters()

        # Phase 1: Decoupled appraisal of trigger_message ONLY
        trigger_appraised = False
        if trigger_message is not None and trigger_message.strip():
            msg_ids, msg_mask = self._tokenize_batch([trigger_message], max_length=512, pad_left=False)
            self.forward(
                input_ids=msg_ids,
                attention_mask=msg_mask,
                affective_state=st,
                update_limbic_state=True,
                use_cache=False,
            )
            trigger_appraised = True

        # Phase 2: Prefill shared context prefix ONCE (decision prompt never mutates e_t!)
        prefix_str = format_state_prefix(
            state_context=state,
            trigger_message=trigger_message,
            include_trigger_in_context=inc_trigger,
            system_instruction=system_instruction,
            use_chat_template=use_chat_tpl,
        )
        prefix_ids, prefix_mask = self._tokenize_batch([prefix_str], max_length=max_length, pad_left=False)
        prefix_pos = torch.arange(prefix_ids.shape[1], device=self.device, dtype=torch.long).unsqueeze(0)
        prefix_out = self.forward(
            input_ids=prefix_ids,
            attention_mask=prefix_mask,
            position_ids=prefix_pos,
            past_key_values=None,
            affective_state=st,
            update_limbic_state=False,
            use_cache=True,
            decision_mode=True,
            enable_readout_jump=False,  # Jump fires per-question on the decision readout token
        )
        shared_kv = prefix_out.past_key_values
        plan = prefix_out.pacing_plans[0]
        lora_tel = prefix_out.lora_telemetry[0]

        decisions: List[QuestionDecision] = []
        for q in parsed_questions:
            suffix_str = format_question_suffix(
                q,
                answer_prefix=ans_prefix,
                use_chat_template=use_chat_tpl,
            )
            cand_lp, _, _, _ = self.score_decision_candidates(
                prompts=[suffix_str],
                affective_state=st,
                num_options=len(q.candidate_labels),
                question_type=q.type,
                shared_past_kv=shared_kv,
                shared_prefix_mask=prefix_mask,
                enable_readout_jump=self.config.decision.enable_readout_jump,
                apply_confidence_scale=True,
                apply_learned_temperature=True,
                max_length=max_length,
            )
            decisions.append(
                build_question_decision(
                    question=q,
                    candidate_log_probs=cand_lp[0],
                    do_sample=do_sample,
                    sampling_temperature=plan.temperature,
                )
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return DecisionResult(
            decisions=decisions,
            state=AffectiveState(vector=st.e_t[0]).to_dict(),
            pacing=plan.to_dict(),
            lora_telemetry=lora_tel,
            decision_adapter_active=self.decision_adapter_active,
            latent_jumps=int(st.jump_counts[0].item()),
            trigger_appraised=trigger_appraised,
            include_trigger_in_context=inc_trigger,
            latency_ms=latency_ms,
        )

    @torch.no_grad()
    def decide_batch(
        self,
        items: Sequence[Dict[str, Any]],
        affective_state: AffectiveLimbicState,
        max_length: int = 2048,
    ) -> Tuple[List[DecisionResult], AffectiveLimbicState]:
        """Heterogeneous multi-user batched System-1 decision execution (B >= 1).

        Runs ONE fused batched appraisal pass across all items carrying a `trigger_message`,
        then evaluates each item's questions under its own distinct mood state. When all items
        in the batch share the same single-question option count & type, runs ONE fused
        batched forward + suffix-trie pass across all B users simultaneously!
        """
        t0 = time.perf_counter()
        bsz = len(items)
        assert affective_state.batch_size == bsz
        affective_state.reset_turn_counters()
        use_chat_tpl = self._use_decision_chat_template()
        ans_prefix = self._decision_answer_prefix()

        # Phase 1: Fused batched appraisal for all items providing a trigger_message
        trig_indices: List[int] = []
        trig_texts: List[str] = []
        for idx, it in enumerate(items):
            tm = it.get("trigger_message")
            if tm is not None and str(tm).strip():
                trig_indices.append(idx)
                trig_texts.append(str(tm))

        if trig_indices:
            idx_t = torch.tensor(trig_indices, device=self.device, dtype=torch.long)
            sub_st = affective_state.index_select(idx_t)
            msg_ids, msg_mask = self._tokenize_batch(trig_texts, max_length=512, pad_left=False)
            self.forward(
                input_ids=msg_ids,
                attention_mask=msg_mask,
                affective_state=sub_st,
                update_limbic_state=True,
                use_cache=False,
            )
            for sub_i, orig_i in enumerate(trig_indices):
                affective_state.e_t[orig_i] = sub_st.e_t[sub_i]
                affective_state.h_trigger[orig_i] = sub_st.h_trigger[sub_i]
                affective_state.fast_mem[orig_i] = sub_st.fast_mem[sub_i]

        parsed_per_item = [
            [question_from_dict(q, default_id=f"q{qi}") for qi, q in enumerate(it["questions"])]
            for it in items
        ]

        # Fast fused GPU batch path when every item asks 1 question of the same type & K
        can_fuse = (
            bsz > 1
            and all(len(qs) == 1 for qs in parsed_per_item)
            and len({(qs[0].type, len(qs[0].candidate_labels)) for qs in parsed_per_item}) == 1
        )
        if can_fuse:
            q0 = parsed_per_item[0][0]
            prompts: List[str] = []
            inc_flags: List[bool] = []
            for it, qs in zip(items, parsed_per_item):
                inc = (
                    self.config.decision.include_trigger_in_context_default
                    if it.get("include_trigger_in_context") is None
                    else bool(it["include_trigger_in_context"])
                )
                inc_flags.append(inc)
                prompts.append(
                    format_decision_prompt(
                        state_context=str(it["state"]),
                        question=qs[0],
                        trigger_message=it.get("trigger_message"),
                        include_trigger_in_context=inc,
                        answer_prefix=ans_prefix,
                        system_instruction=it.get("system_instruction"),
                        use_chat_template=use_chat_tpl,
                    )
                )
            cand_lp, _, plans, lora_tels = self.score_decision_candidates(
                prompts=prompts,
                affective_state=affective_state,
                num_options=len(q0.candidate_labels),
                question_type=q0.type,
                enable_readout_jump=self.config.decision.enable_readout_jump,
                apply_confidence_scale=True,
                apply_learned_temperature=True,
                max_length=max_length,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            out_results: List[DecisionResult] = []
            for i, (it, qs) in enumerate(zip(items, parsed_per_item)):
                qd = build_question_decision(
                    question=qs[0],
                    candidate_log_probs=cand_lp[i],
                    do_sample=bool(it.get("do_sample", False)),
                    sampling_temperature=plans[i].temperature,
                )
                out_results.append(
                    DecisionResult(
                        decisions=[qd],
                        state=AffectiveState(vector=affective_state.e_t[i]).to_dict(),
                        pacing=plans[i].to_dict(),
                        lora_telemetry=lora_tels[i],
                        decision_adapter_active=self.decision_adapter_active,
                        latent_jumps=int(affective_state.jump_counts[i].item()),
                        trigger_appraised=(i in trig_indices),
                        include_trigger_in_context=inc_flags[i],
                        latency_ms=elapsed_ms,
                    )
                )
            return out_results, affective_state

        # General path (arbitrary number/types of questions per item, reusing shared prefix KV per item)
        results: List[DecisionResult] = []
        for i, (it, qs) in enumerate(zip(items, parsed_per_item)):
            st_i = affective_state.slice_item(i)
            res = self.decide(
                state=str(it["state"]),
                questions=qs,
                trigger_message=None,  # Already appraised in Phase 1 above
                include_trigger_in_context=it.get("include_trigger_in_context"),
                affective_state=st_i,
                do_sample=bool(it.get("do_sample", False)),
                system_instruction=it.get("system_instruction"),
                max_length=max_length,
            )
            # Preserve Phase-1 telemetry accurately (and trigger text if include_trigger_in_context=True)
            if bool(it.get("include_trigger_in_context", self.config.decision.include_trigger_in_context_default)) and it.get("trigger_message"):
                # Re-run with trigger included in context only (without re-appraising e_t)
                st_i = affective_state.slice_item(i)
                prefix_str = format_state_prefix(
                    state_context=str(it["state"]),
                    trigger_message=str(it["trigger_message"]),
                    include_trigger_in_context=True,
                    system_instruction=it.get("system_instruction"),
                )
                prefix_ids, prefix_mask = self._tokenize_batch([prefix_str], max_length=max_length, pad_left=False)
                prefix_pos = torch.arange(prefix_ids.shape[1], device=self.device, dtype=torch.long).unsqueeze(0)
                p_out = self.forward(
                    input_ids=prefix_ids,
                    attention_mask=prefix_mask,
                    position_ids=prefix_pos,
                    affective_state=st_i,
                    update_limbic_state=False,
                    use_cache=True,
                    decision_mode=True,
                    enable_readout_jump=False,
                )
                q_decs: List[QuestionDecision] = []
                for q in qs:
                    suf = format_question_suffix(q, answer_prefix=self.config.decision.answer_prefix)
                    clp, _, _, _ = self.score_decision_candidates(
                        prompts=[suf],
                        affective_state=st_i,
                        num_options=len(q.candidate_labels),
                        question_type=q.type,
                        shared_past_kv=p_out.past_key_values,
                        shared_prefix_mask=prefix_mask,
                        max_length=max_length,
                    )
                    q_decs.append(
                        build_question_decision(
                            question=q,
                            candidate_log_probs=clp[0],
                            do_sample=bool(it.get("do_sample", False)),
                            sampling_temperature=p_out.pacing_plans[0].temperature,
                        )
                    )
                res.decisions = q_decs
                res.include_trigger_in_context = True
            res.trigger_appraised = i in trig_indices
            affective_state.jump_counts[i] = st_i.jump_counts[0]
            results.append(res)
        return results, affective_state

    # ------------------------------------------------------------------
    # Lossless Surgical Upcycling from v0.2 / v0.3 Checkpoints & Export
    # ------------------------------------------------------------------

    def save_decision_adapter(self, save_path: str) -> str:
        """Save ONLY Variant B's layered decision adapter + router + calibration temperatures."""
        if self.decision_router is None:
            raise RuntimeError("Cannot save decision adapter: enable_decision_adapter() was not called.")
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        dec_mods: Dict[str, Dict[str, torch.Tensor]] = {}
        for l_idx in self.decision_hooked_layer_indices:
            for m_idx, mod in enumerate(self.bilinear_modules.get(l_idx, [])):
                if mod.dec_lora_A is not None and mod.dec_lora_B is not None:
                    dec_mods[f"layer_{l_idx}_mod_{m_idx}"] = {
                        "lora_A": mod.dec_lora_A.detach().cpu(),
                        "lora_B": mod.dec_lora_B.detach().cpu(),
                    }
        payload = {
            "format": "affective_decision_adapter_v1",
            "state_dim": self.config.manifold.state_dim,
            "num_bases": self.decision_router.num_bases,
            "rank": self.config.decision.decision_adapter_rank,
            "alpha": self.config.decision.decision_adapter_alpha,
            "router_hidden_dim": self.decision_router.trunk[0].out_features,
            "hooked_layers": list(self.decision_hooked_layer_indices),
            "decision_router": {k: v.detach().cpu() for k, v in self.decision_router.state_dict().items()},
            "decision_lora_modules": dec_mods,
            "decision_log_temperatures": self.decision_log_temperatures.detach().cpu(),
        }
        torch.save(payload, save_path)
        return save_path

    def load_decision_adapter(self, load_path: str) -> None:
        """Load Variant B layered decision adapter (attaching layers automatically if needed)."""
        payload = torch.load(load_path, map_location=self.device, weights_only=True)
        if not self.decision_adapter_active:
            self.enable_decision_adapter(
                num_bases=int(payload.get("num_bases", self.config.decision.decision_adapter_num_bases)),
                rank=int(payload.get("rank", self.config.decision.decision_adapter_rank)),
                alpha=float(payload.get("alpha", self.config.decision.decision_adapter_alpha)),
                router_hidden_dim=int(
                    payload.get("router_hidden_dim", self.config.decision.decision_adapter_router_hidden_dim)
                ),
            )
        assert self.decision_router is not None
        self.decision_router.load_state_dict(payload["decision_router"], strict=True)
        dec_mods = payload.get("decision_lora_modules", {})
        loaded = 0
        for l_idx in self.decision_hooked_layer_indices:
            for m_idx, mod in enumerate(self.bilinear_modules.get(l_idx, [])):
                key = f"layer_{l_idx}_mod_{m_idx}"
                if key in dec_mods and mod.dec_lora_A is not None and mod.dec_lora_B is not None:
                    mod.dec_lora_A.data.copy_(
                        dec_mods[key]["lora_A"].to(device=mod.dec_lora_A.device, dtype=mod.dec_lora_A.dtype)
                    )
                    mod.dec_lora_B.data.copy_(
                        dec_mods[key]["lora_B"].to(device=mod.dec_lora_B.device, dtype=mod.dec_lora_B.dtype)
                    )
                    mod.invalidate_cache()
                    loaded += 1
        if "decision_log_temperatures" in payload:
            self.decision_log_temperatures.data.copy_(
                payload["decision_log_temperatures"].to(
                    device=self.decision_log_temperatures.device,
                    dtype=self.decision_log_temperatures.dtype,
                )
            )
        print(
            f"[LG-FWT Native] Loaded Variant B layered decision adapter ({loaded} modules) from {load_path}",
            flush=True,
        )

    def load_from_v03_checkpoint(self, checkpoint_path_or_dir: str) -> None:
        """Losslessly transfer trained v0.2/v0.3/v0.4 weights (Appraisal, Dynamics, HyperRouter,
        12-Basis LoRA A/B, PCA subspaces, reasoning-head masks, and optional decision calibration/adapter)
        into native LG-FWT modules!
        Supports both v0.1/v0.2/v0.3 (`dynamic_lora` key) and native standalone format (`router`/`lora_modules`).
        """
        ckpt_path = (
            os.path.join(checkpoint_path_or_dir, "affective_weights.pt")
            if os.path.isdir(checkpoint_path_or_dir)
            else checkpoint_path_or_dir
        )
        payload = torch.load(ckpt_path, map_location=self.device)

        self.appraisal.load_state_dict(payload["appraisal"], strict=True)
        self.dynamics.load_state_dict(payload["dynamics"], strict=True)

        loaded_lora = 0
        if "dynamic_lora" in payload:
            # Standard v0.1/v0.2/v0.3 adapter_state_dict() format
            sd = payload["dynamic_lora"]
            router_sd = {k.removeprefix("router."): v for k, v in sd.items() if k.startswith("router.")}
            self.router.load_state_dict(router_sd, strict=True)
            for l_idx, mods in self.bilinear_modules.items():
                for m_idx, mod in enumerate(mods):
                    a_k = f"layer_{l_idx}.mod_{m_idx}.lora_A"
                    b_k = f"layer_{l_idx}.mod_{m_idx}.lora_B"
                    if a_k in sd and b_k in sd:
                        mod.lora_A.data.copy_(sd[a_k].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
                        mod.lora_B.data.copy_(sd[b_k].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
                        mod.invalidate_cache()
                        loaded_lora += 1
        else:
            # Native standalone checkpoint format
            self.router.load_state_dict(payload["router"], strict=True)
            lora_dict = payload.get("lora_modules", {})
            for l_idx, mods in self.bilinear_modules.items():
                for m_idx, mod in enumerate(mods):
                    key = f"layer_{l_idx}_mod_{m_idx}"
                    if key in lora_dict:
                        mod.lora_A.data.copy_(lora_dict[key]["lora_A"].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
                        mod.lora_B.data.copy_(lora_dict[key]["lora_B"].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
                        mod.invalidate_cache()
                        loaded_lora += 1

        # Transfer Stage-0 PCA semantic subspaces into native StochasticAttractorJumpModules
        for l_str, basis in payload.get("semantic_subspaces", {}).items():
            l_idx = int(l_str)
            if l_idx in self.jump_modules:
                jm = self.jump_modules[l_idx]
                b_t = basis.to(device=jm.subspace_basis.device, dtype=torch.float32)
                if b_t.shape == jm.subspace_basis.shape:
                    jm.subspace_basis.copy_(b_t)

        # Transfer Stage-0 reasoning-head masks into native AffectiveHeadGateLinear layers
        for l_str, mask in payload.get("reasoning_head_masks", {}).items():
            l_idx = int(l_str)
            if l_idx in self.head_gate_modules:
                hg = self.head_gate_modules[l_idx]
                m_t = mask.to(device=hg.head_mask.device, dtype=torch.float32)
                if m_t.shape == hg.head_mask.shape:
                    hg.head_mask.copy_(m_t)

        # Optional native fast_memory weights if loading from a native checkpoint
        if "fast_memory" in payload:
            self.fast_memory.load_state_dict(payload["fast_memory"], strict=True)

        # Optional decision temperature calibrator (v0.4 unified or layered checkpoints)
        if "decision_log_temperatures" in payload:
            self.decision_log_temperatures.data.copy_(
                payload["decision_log_temperatures"].to(
                    device=self.decision_log_temperatures.device,
                    dtype=self.decision_log_temperatures.dtype,
                )
            )

        # Optional bundled Variant B layered decision adapter
        if "decision_adapter" in payload:
            da = payload["decision_adapter"]
            if not self.decision_adapter_active:
                self.enable_decision_adapter(
                    num_bases=int(da.get("num_bases", self.config.decision.decision_adapter_num_bases)),
                    rank=int(da.get("rank", self.config.decision.decision_adapter_rank)),
                    alpha=float(da.get("alpha", self.config.decision.decision_adapter_alpha)),
                    router_hidden_dim=int(
                        da.get("router_hidden_dim", self.config.decision.decision_adapter_router_hidden_dim)
                    ),
                )
            assert self.decision_router is not None
            self.decision_router.load_state_dict(da["decision_router"], strict=True)
            dec_mods = da.get("decision_lora_modules", {})
            for l_idx in self.decision_hooked_layer_indices:
                for m_idx, mod in enumerate(self.bilinear_modules.get(l_idx, [])):
                    key = f"layer_{l_idx}_mod_{m_idx}"
                    if key in dec_mods and mod.dec_lora_A is not None and mod.dec_lora_B is not None:
                        mod.dec_lora_A.data.copy_(
                            dec_mods[key]["lora_A"].to(device=mod.dec_lora_A.device, dtype=mod.dec_lora_A.dtype)
                        )
                        mod.dec_lora_B.data.copy_(
                            dec_mods[key]["lora_B"].to(device=mod.dec_lora_B.device, dtype=mod.dec_lora_B.dtype)
                        )
                        mod.invalidate_cache()

        print(
            f"[LG-FWT Native] Losslessly upcycled {loaded_lora} 12-basis bilinear fast-weight modules + "
            f"Appraisal/Dynamics/Router/Subspaces from {ckpt_path}",
            flush=True,
        )

    def save_standalone(self, save_dir: str) -> str:
        """Export a self-contained native LG-FWT package (weights + HF auto_map metadata)."""
        os.makedirs(save_dir, exist_ok=True)
        lora_dict: Dict[str, Dict[str, torch.Tensor]] = {}
        for l_idx, mods in self.bilinear_modules.items():
            for m_idx, mod in enumerate(mods):
                lora_dict[f"layer_{l_idx}_mod_{m_idx}"] = {
                    "lora_A": mod.lora_A.detach().cpu(),
                    "lora_B": mod.lora_B.detach().cpu(),
                }
        payload: Dict[str, Any] = {
            "architecture": "AffectiveQwen3ForCausalLM",
            "version": "v0.4_lg_fwt_decision_native",
            "base_model_name": self.config.model_name,
            "mem_dim": self.mem_dim,
            "appraisal": {k: v.detach().cpu() for k, v in self.appraisal.state_dict().items()},
            "dynamics": {k: v.detach().cpu() for k, v in self.dynamics.state_dict().items()},
            "router": {k: v.detach().cpu() for k, v in self.router.state_dict().items()},
            "fast_memory": {k: v.detach().cpu() for k, v in self.fast_memory.state_dict().items()},
            "lora_modules": lora_dict,
            "semantic_subspaces": {str(k): m.subspace_basis.detach().cpu() for k, m in self.jump_modules.items()},
            "reasoning_head_masks": {str(k): m.head_mask.detach().cpu() for k, m in self.head_gate_modules.items()},
            "decision_log_temperatures": self.decision_log_temperatures.detach().cpu(),
        }
        if self.decision_router is not None:
            dec_mods: Dict[str, Dict[str, torch.Tensor]] = {}
            for l_idx in self.decision_hooked_layer_indices:
                for m_idx, mod in enumerate(self.bilinear_modules.get(l_idx, [])):
                    if mod.dec_lora_A is not None and mod.dec_lora_B is not None:
                        dec_mods[f"layer_{l_idx}_mod_{m_idx}"] = {
                            "lora_A": mod.dec_lora_A.detach().cpu(),
                            "lora_B": mod.dec_lora_B.detach().cpu(),
                        }
            payload["decision_adapter"] = {
                "num_bases": self.decision_router.num_bases,
                "rank": self.config.decision.decision_adapter_rank,
                "alpha": self.config.decision.decision_adapter_alpha,
                "router_hidden_dim": self.decision_router.trunk[0].out_features,
                "decision_router": {k: v.detach().cpu() for k, v in self.decision_router.state_dict().items()},
                "decision_lora_modules": dec_mods,
            }

        weights_path = os.path.join(save_dir, "affective_native_weights.pt")
        torch.save(payload, weights_path)

        meta = {
            "model_type": "affective_qwen3_lg_fwt",
            "architectures": ["AffectiveQwen3ForCausalLM"],
            "base_model_name": self.config.model_name,
            "state_dim": self.config.manifold.state_dim,
            "num_bases": self.config.lora.num_bases,
            "mem_dim": self.mem_dim,
            "hook_free": True,
            "decision_capable": True,
            "decision_adapter_active": self.decision_adapter_active,
            "auto_map": {
                "AutoModelForCausalLM": "modeling_affective_qwen3.AffectiveQwen3ForCausalLM"
            },
        }
        with open(os.path.join(save_dir, "affective_config.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        return weights_path

    def load_standalone(self, save_dir: str) -> None:
        weights_path = os.path.join(save_dir, "affective_native_weights.pt")
        self.load_from_v03_checkpoint(weights_path)

    def to(self, *args, **kwargs):
        out = super().to(*args, **kwargs)
        try:
            self.device = next(self.router.parameters()).device
        except StopIteration:
            pass
        for mods in self.bilinear_modules.values():
            for mod in mods:
                mod.invalidate_cache()
        return out

    @classmethod
    def from_pretrained_v03(
        cls,
        config: Optional[AffectiveConfig] = None,
        checkpoint_path_or_dir: Optional[str] = None,
        mem_dim: int = 32,
        device_override: Optional[str] = None,
        dtype_override: Optional[torch.dtype] = None,
        use_4bit_override: Optional[bool] = None,
    ) -> "AffectiveQwen3ForCausalLM":
        cfg = config or AffectiveConfig()
        if device_override is not None and dtype_override is not None and use_4bit_override is not None:
            target_dev = device_override
            target_dtype = dtype_override
            use_4bit = use_4bit_override
        else:
            hw = resolve_hardware_settings(cfg)
            target_dev = device_override or hw["device"]
            target_dtype = dtype_override or hw["dtype"]
            use_4bit = hw["use_4bit"] if use_4bit_override is None else use_4bit_override

        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        load_kwargs: Dict[str, Any] = {
            "trust_remote_code": True,
            "dtype": target_dtype,
            "low_cpu_mem_usage": True,
        }
        if target_dev == "cuda":
            load_kwargs["device_map"] = {"": 0} if torch.cuda.device_count() == 1 else "auto"
            if use_4bit:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=target_dtype,
                )
        base_model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **load_kwargs)
        base_model.eval()
        inst = cls(base_model=base_model, tokenizer=tokenizer, config=cfg, mem_dim=mem_dim)
        if checkpoint_path_or_dir is not None:
            inst.load_from_v03_checkpoint(checkpoint_path_or_dir)
        return inst

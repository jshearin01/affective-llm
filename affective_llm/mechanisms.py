"""All 12 mechanistic forward & decoding hooks driven smoothly by the 12D affective manifold:
  1. Dynamic 12-Basis LoRA weights (managed by DynamicLoRAController)
  2. Subspace-constrained latent jumps (chaotic fluster jumps vs creative associative drift)
  3. Adaptive <think> compute budgeting & temporal pacing
  4. Attention sharpness via post-q_norm scaling (tunnel vision vs divergent diffusion)
  5. Temporal attention bias: recency lock-on vs nostalgia primacy pull
  6. Affective salience bias: angry/paranoid lock-on vs contempt suppression
  7. Working-memory head dampening AND hyperfocus amplification (pre-o_proj)
  8. Refinement-layer residual gating (impulsive early-exit vs deep scrutiny)
  9. MLP bandwidth / cognitive effort gating (pre-down_proj: boredom throttle vs focus boost)
 10. Logit confidence calibration (hubris overconfidence vs shame self-doubt)
 11. Novelty exploration & dynamic repetition control (curious/playful/awe vs bored flatness)
 12. Bidirectional energy/verbosity EOS pressure (depleted/bored terse vs manic/curious eager)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from transformers import LogitsProcessor

from affective_llm.config import MechanismsConfig
from affective_llm.dynamic_lora import get_text_config, get_transformer_layers
from affective_llm.manifold import AffectiveState


@dataclass
class PacingPlan:
    """Concrete forward-pass & decoding control signals derived from 12D e_t."""

    think_budget_tokens: int
    max_new_tokens: int
    temperature: float
    top_p: float
    eos_bias: float  # >0 terse/depleted/bored/contempt; <0 eager/manic/curious
    refinement_scale: float  # <1 impulsive/bored early-exit; >1 hyperfocus/paranoid scrutiny
    simulated_token_delay_ms: float
    attn_sharpness: float  # >1 tunnel vision; <1 divergent broad attention
    recency_bias: float  # >0 recent-turn fixation
    primacy_bias: float  # >0 nostalgia/past pull toward earliest turns
    salience_bias: float  # >0 angry/paranoid trigger lock-on; <0 contempt suppression
    jitter_scale: float  # chaotic fluster subspace jitter
    creative_drift_scale: float  # gentle creative PCA drift (awe/playful/curious)
    jump_prob: float
    head_dampen_gain: float  # <1 fluster/boredom throttle; >1 hyperfocus boost
    mlp_effort_scale: float  # <1 boredom/depletion MLP throttle; >1 focus/curiosity boost
    confidence_scale: float  # >1 hubris overconfidence; <1 shame/fluster self-doubt
    repetition_penalty: float  # >1 curious/playful anti-cliché; <1 bored flatness
    novelty_boost: float  # >0 boosts mid-tail exploratory tokens

    def to_dict(self) -> Dict[str, float | int]:
        return {
            "think_budget_tokens": self.think_budget_tokens,
            "max_new_tokens": self.max_new_tokens,
            "temperature": round(self.temperature, 3),
            "top_p": round(self.top_p, 3),
            "eos_bias": round(self.eos_bias, 3),
            "depletion_eos_bias": round(max(0.0, self.eos_bias), 3),  # backward-compat alias
            "refinement_scale": round(self.refinement_scale, 3),
            "simulated_token_delay_ms": round(self.simulated_token_delay_ms, 1),
            "attn_sharpness": round(self.attn_sharpness, 3),
            "recency_bias": round(self.recency_bias, 3),
            "primacy_bias": round(self.primacy_bias, 3),
            "salience_bias": round(self.salience_bias, 3),
            "trigger_salience_bias": round(self.salience_bias, 3),  # backward-compat alias
            "jitter_scale": round(self.jitter_scale, 4),
            "creative_drift_scale": round(self.creative_drift_scale, 4),
            "jump_prob": round(self.jump_prob, 3),
            "head_dampen_gain": round(self.head_dampen_gain, 3),
            "mlp_effort_scale": round(self.mlp_effort_scale, 3),
            "confidence_scale": round(self.confidence_scale, 3),
            "repetition_penalty": round(self.repetition_penalty, 3),
            "novelty_boost": round(self.novelty_boost, 3),
        }


def compute_pacing_plan(state: AffectiveState, cfg: MechanismsConfig) -> PacingPlan:
    """Smoothly map continuous 12D affective state e_t -> all 12 mechanistic control signals."""
    fluster = state.fluster_score()
    anger = state.anger_score()
    depletion = state.depletion_score()
    impulsivity = state.impulsivity_score()
    curiosity = state.curiosity_score()
    hyperfocus = state.hyperfocus_score()
    paranoia = state.paranoia_score()
    nostalgia = state.nostalgia_score()
    boredom = state.boredom_score()
    shame = state.shame_score()
    hubris = state.hubris_score()
    empathy = state.empathy_score()
    awe = state.awe_score()
    contempt = state.contempt_score()
    playfulness = state.playfulness_score()
    calmness = float(max(0.0, min(1.0, 0.5 * (state.dominance + state.coherence))))

    # 1 & 2. Subspace jitter/jumps (fluster panic vs awe/playful/curious creative drift)
    if cfg.enable_latent_jitter:
        jitter_scale = cfg.max_jitter_scale * (fluster**1.4)
        creative_drive = max(awe, 0.85 * playfulness, 0.65 * curiosity)
        creative_drift_scale = cfg.max_creative_drift_scale * (creative_drive**1.3) * (1.0 - 0.7 * fluster)
        if fluster > cfg.jump_threshold:
            norm_excess = (fluster - cfg.jump_threshold) / max(1e-5, 1.0 - cfg.jump_threshold)
            jump_prob = cfg.jump_max_prob * norm_excess
        else:
            jump_prob = 0.0
    else:
        jitter_scale = 0.0
        creative_drift_scale = 0.0
        jump_prob = 0.0

    # 3 & 8 & 12. Pacing, <think> budget, refinement scaling, and bidirectional EOS pressure
    if cfg.enable_pacing_modulation:
        stress = max(fluster, impulsivity, 0.85 * anger)
        if hyperfocus > 0.62 and stress < 0.45:
            think_budget = int(
                cfg.calm_think_budget + (hyperfocus - 0.62) / 0.38 * (cfg.hyperfocus_think_budget - cfg.calm_think_budget)
            )
        elif paranoia > 0.65 and fluster < 0.50:
            # Paranoid vigilance audits premises thoroughly instead of clipping thinking
            think_budget = int(cfg.neutral_think_budget + 240 * paranoia)
        elif stress > 0.65:
            think_budget = int(
                cfg.anxious_think_budget * impulsivity + cfg.flustered_think_budget * (1.0 - impulsivity)
            )
        elif hubris > 0.65 and curiosity < 0.45:
            # Overconfident: skips thorough verification!
            think_budget = cfg.hubris_think_budget
        elif boredom > 0.62:
            think_budget = cfg.bored_think_budget
        elif depletion > 0.60:
            think_budget = cfg.depleted_think_budget
        else:
            think_budget = int(
                cfg.neutral_think_budget
                + calmness * (cfg.calm_think_budget - cfg.neutral_think_budget)
                + 120 * max(curiosity, paranoia)
                - stress * 110
                - boredom * 90
                - hubris * 80
            )
        think_budget = max(40, min(cfg.hyperfocus_think_budget, think_budget))

        terse_drive = max(depletion, boredom, 0.85 * max(0.0, contempt - 0.7 * paranoia))
        eager_drive = max(playfulness, 0.85 * curiosity, 0.80 * awe, 0.75 * max(0.0, state.valence * state.arousal))
        if terse_drive > 0.60:
            headroom = cfg.terse_output_headroom
        elif eager_drive > 0.55 or hyperfocus > 0.55:
            headroom = cfg.eager_output_headroom
        else:
            headroom = cfg.standard_output_headroom
        max_new_tokens = int(max(192, think_budget + cfg.think_grace_tokens + headroom))

        # Temperature: razor-sharp when hyperfocused; lively/exploratory when playful/awe/flustered
        temperature = float(
            max(
                0.20,
                min(
                    1.25,
                    0.58
                    + 0.42 * fluster
                    + 0.22 * max(impulsivity, playfulness, awe)
                    + 0.14 * curiosity
                    - 0.36 * hyperfocus
                    - 0.16 * calmness,
                ),
            )
        )
        top_p = float(
            max(
                0.72,
                min(
                    0.98,
                    0.90 + 0.08 * max(fluster, awe, playfulness, curiosity) - 0.14 * hyperfocus - 0.08 * anger,
                ),
            )
        )

        # Bidirectional EOS pressure: positive = terse shutdown, negative = talkative burst
        eos_bias = cfg.max_depletion_eos_bias * (terse_drive**1.4) - cfg.max_talkative_eos_relief * (eager_drive**1.5)

        # Refinement-layer gating: early-exit (<1.0) vs deep scrutiny (>1.0)
        skip_drive = max(impulsivity, 0.85 * boredom, 0.80 * hubris)
        scrutiny_drive = max(hyperfocus, 0.85 * paranoia)
        refinement_scale = (
            1.0
            - (1.0 - cfg.min_refinement_scale) * max(0.0, skip_drive - 0.35) / 0.65
            + (cfg.max_refinement_scale - 1.0) * max(0.0, scrutiny_drive - 0.45) / 0.55
        )
        refinement_scale = float(max(cfg.min_refinement_scale, min(cfg.max_refinement_scale, refinement_scale)))

        simulated_delay_ms = float(
            max(
                8.0,
                32.0
                - 20.0 * state.arousal
                + 55.0 * max(depletion, boredom)
                + 30.0 * max(fluster, nostalgia, shame),
            )
        )
    else:
        think_budget = cfg.calm_think_budget
        max_new_tokens = 512
        temperature = 0.7
        top_p = 0.9
        eos_bias = 0.0
        refinement_scale = 1.0
        simulated_delay_ms = 25.0

    # 4, 5, 6. Attention sharpness (tunnel vision vs diffusion), recency vs nostalgia primacy, salience vs contempt
    if cfg.enable_attention_distortion:
        broad = max(awe, curiosity, empathy, 0.45 * fluster)
        tunnel = max(
            anger,
            paranoia,
            0.85 * hyperfocus * (1.0 - 0.85 * curiosity),
            0.55 * impulsivity * (1.0 - 0.6 * broad),
        )
        attn_sharpness = (
            1.0
            + (cfg.max_attn_sharpness - 1.0) * tunnel
            - (1.0 - cfg.min_attn_sharpness) * broad
        )
        attn_sharpness = float(max(cfg.min_attn_sharpness, min(cfg.max_attn_sharpness, attn_sharpness)))

        recency_bias = cfg.max_recency_bias * max(anger, fluster, 0.70 * impulsivity)
        # Nostalgia & past-oriented shame pull attention backward toward earliest conversation memories!
        primacy_bias = cfg.max_primacy_bias * max(nostalgia, 0.60 * shame)

        # Positive lock-on for hot anger/paranoia; negative suppression for cold contempt/disgust!
        cold_contempt = max(0.0, contempt - 0.40 * max(0.0, state.arousal) - 0.45 * paranoia)
        lock_on = cfg.max_trigger_salience_bias * max(paranoia, 0.90 * anger, 0.55 * fluster) * max(0.0, 1.0 - 1.8 * cold_contempt)
        suppress = cfg.max_contempt_suppression * cold_contempt
        salience_bias = lock_on - suppress
    else:
        attn_sharpness = 1.0
        recency_bias = 0.0
        primacy_bias = 0.0
        salience_bias = 0.0

    # 7. Working-memory reasoning head dampening AND hyperfocus amplification
    if cfg.enable_head_dampening:
        overwhelm = max(fluster, 0.65 * depletion, 0.60 * boredom, 0.55 * shame)
        head_dampen_gain = (
            1.0
            - (1.0 - cfg.min_head_gain) * (overwhelm**1.3)
            + (cfg.max_head_gain - 1.0) * max(0.0, hyperfocus - 0.50) / 0.50
        )
        head_dampen_gain = float(max(cfg.min_head_gain, min(cfg.max_head_gain, head_dampen_gain)))
    else:
        head_dampen_gain = 1.0

    # 9. MLP bandwidth / cognitive effort gating
    if cfg.enable_mlp_effort_gating:
        low_effort = max(boredom, 0.85 * depletion)
        high_effort = max(hyperfocus, 0.85 * curiosity, 0.70 * paranoia)
        mlp_effort_scale = (
            1.0
            - (1.0 - cfg.min_mlp_effort_scale) * (low_effort**1.2)
            + (cfg.max_mlp_effort_scale - 1.0) * max(0.0, high_effort - 0.45) / 0.55
        )
        mlp_effort_scale = float(max(cfg.min_mlp_effort_scale, min(cfg.max_mlp_effort_scale, mlp_effort_scale)))
    else:
        mlp_effort_scale = 1.0

    # 10. Logit confidence calibration (hubris overconfidence vs shame/fluster self-doubt)
    if cfg.enable_confidence_calibration:
        overconf = max(hubris, 0.65 * contempt, 0.55 * hyperfocus)
        self_doubt = max(shame, 0.75 * fluster, 0.45 * awe)
        confidence_scale = (
            1.0
            + (cfg.max_confidence_scale - 1.0) * (overconf**1.2)
            - (1.0 - cfg.min_confidence_scale) * (self_doubt**1.2)
        )
        confidence_scale = float(max(cfg.min_confidence_scale, min(cfg.max_confidence_scale, confidence_scale)))
    else:
        confidence_scale = 1.0

    # 11. Novelty exploration & dynamic repetition control
    if cfg.enable_novelty_processor:
        explore = max(curiosity, playfulness, awe)
        flat = max(boredom, 0.70 * depletion)
        repetition_penalty = (
            1.0
            + (cfg.max_repetition_penalty - 1.0) * (explore**1.2)
            - (1.0 - cfg.min_repetition_penalty) * (flat**1.3)
        )
        repetition_penalty = float(max(cfg.min_repetition_penalty, min(cfg.max_repetition_penalty, repetition_penalty)))
        novelty_boost = cfg.max_novelty_boost * (explore**1.4)
    else:
        repetition_penalty = 1.0
        novelty_boost = 0.0

    return PacingPlan(
        think_budget_tokens=think_budget,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        eos_bias=eos_bias,
        refinement_scale=refinement_scale,
        simulated_token_delay_ms=simulated_delay_ms,
        attn_sharpness=attn_sharpness,
        recency_bias=recency_bias,
        primacy_bias=primacy_bias,
        salience_bias=salience_bias,
        jitter_scale=jitter_scale,
        creative_drift_scale=creative_drift_scale,
        jump_prob=jump_prob,
        head_dampen_gain=head_dampen_gain,
        mlp_effort_scale=mlp_effort_scale,
        confidence_scale=confidence_scale,
        repetition_penalty=repetition_penalty,
        novelty_boost=novelty_boost,
    )


class ThinkBudgetLogitsProcessor(LogitsProcessor):
    """Enforces Qwen3's <think>...</think> token budget dynamically based on emotional state,
    with a sentence-boundary grace window so thoughts close cleanly instead of mid-word.
    """

    def __init__(
        self,
        think_start_id: Optional[int],
        think_end_id: Optional[int],
        think_budget: int,
        prompt_len: int,
        grace_tokens: int = 24,
        sentence_end_ids: Optional[set[int]] = None,
    ):
        self.think_start_id = think_start_id
        self.think_end_id = think_end_id
        self.think_budget = think_budget
        self.prompt_len = prompt_len
        self.grace_tokens = max(0, grace_tokens)
        self.sentence_end_ids = sentence_end_ids or set()
        self.was_truncated = False

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.think_end_id is None or self.think_end_id < 0:
            return scores
        gen_ids = input_ids[:, self.prompt_len :]
        gen_len = gen_ids.shape[1]
        if gen_len < self.think_budget:
            return scores

        # Check prompt tail too (Qwen3 chat template can open <think> right before prompt_len)
        prompt_tail_start = max(0, self.prompt_len - 4)
        for b in range(gen_ids.shape[0]):
            seq = gen_ids[b]
            if self.think_start_id is None or self.think_start_id < 0:
                opened = True
            else:
                opened_in_gen = bool((seq == self.think_start_id).any().item())
                opened_in_tail = bool(
                    (input_ids[b, prompt_tail_start : self.prompt_len] == self.think_start_id).any().item()
                )
                opened = opened_in_gen or opened_in_tail
            closed = bool((seq == self.think_end_id).any().item())
            if opened and not closed:
                hard_cap = self.think_budget + self.grace_tokens
                at_boundary = (
                    gen_len > 0
                    and len(self.sentence_end_ids) > 0
                    and int(seq[-1].item()) in self.sentence_end_ids
                )
                if gen_len >= hard_cap or at_boundary or len(self.sentence_end_ids) == 0:
                    self.was_truncated = True
                    scores[b, :] = -float("inf")
                    scores[b, self.think_end_id] = 0.0
        return scores


class DepletionEOSLogitsProcessor(LogitsProcessor):
    """Bidirectional energy/verbosity EOS pressure with a post-</think> visible-token guard:
      - Suppresses EOS while still inside <think> and for the first `min_visible_tokens`
        after </think> so the model never emits a blank `<|endoftext|>` reply.
      - eos_bias > 0 (depleted/bored/contemptuous): progressive EOS boost -> terse shutdown.
      - eos_bias < 0 (manic/playful/curious): early EOS suppression -> talkative elaboration.
    """

    def __init__(
        self,
        eos_token_id: int,
        max_eos_bias: float,
        prompt_len: int,
        ramp_tokens: int = 120,
        think_start_id: Optional[int] = None,
        think_end_id: Optional[int] = None,
        min_visible_tokens: int = 16,
    ):
        self.eos_token_id = eos_token_id
        self.max_eos_bias = max_eos_bias
        self.prompt_len = prompt_len
        self.ramp_tokens = max(1, ramp_tokens)
        self.think_start_id = think_start_id
        self.think_end_id = think_end_id
        self.min_visible_tokens = max(0, min_visible_tokens)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.eos_token_id is None or self.eos_token_id < 0:
            return scores
        gen_ids = input_ids[:, self.prompt_len :]
        prompt_tail_start = max(0, self.prompt_len - 4)

        for b in range(gen_ids.shape[0]):
            seq = gen_ids[b]
            gen_len = seq.shape[0]
            # Determine how many *visible* tokens have been generated after </think>
            in_think = False
            visible_len = gen_len
            if self.think_end_id is not None and self.think_end_id >= 0:
                end_pos = (seq == self.think_end_id).nonzero(as_tuple=False)
                if end_pos.numel() > 0:
                    last_end = int(end_pos[-1].item())
                    visible_len = gen_len - last_end - 1
                elif self.think_start_id is not None and self.think_start_id >= 0:
                    opened_in_gen = bool((seq == self.think_start_id).any().item())
                    opened_in_tail = bool(
                        (input_ids[b, prompt_tail_start : self.prompt_len] == self.think_start_id).any().item()
                    )
                    if opened_in_gen or opened_in_tail:
                        in_think = True
                        visible_len = 0

            # Never terminate inside <think> or before producing minimum visible tokens
            if in_think or visible_len < self.min_visible_tokens:
                scores[b, self.eos_token_id] = -1e4
                continue

            if abs(self.max_eos_bias) <= 1e-4:
                continue

            if self.max_eos_bias > 0:
                progress = min(1.0, (visible_len - self.min_visible_tokens) / float(self.ramp_tokens))
                scores[b, self.eos_token_id] += self.max_eos_bias * (progress**1.5)
            else:
                fade = max(0.0, 1.0 - visible_len / float(self.ramp_tokens * 2))
                scores[b, self.eos_token_id] += self.max_eos_bias * fade
        return scores


class ConfidenceLogitsProcessor(LogitsProcessor):
    """Scales logit distribution sharpness before sampling:
      - confidence_scale > 1.0 (hubris/contempt): artificially sharpens top guess (overconfidence).
      - confidence_scale < 1.0 (shame/fluster): flattens logits (self-doubt & second-guessing).
    """

    def __init__(self, confidence_scale: float):
        self.confidence_scale = confidence_scale

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if abs(self.confidence_scale - 1.0) <= 1e-4:
            return scores
        return scores * self.confidence_scale


class AffectiveNoveltyRepetitionProcessor(LogitsProcessor):
    """Modulates lexical novelty & repetition dynamically:
      - Curious / Playful / Awe: penalizes repeated tokens (anti-cliché) & boosts mid-tail
        exploratory candidates (ranks 3..32) to spark creative associations.
      - Bored / Depleted: relaxes repetition penalty (<1.0) for flatter, lower-effort prose.
    """

    def __init__(
        self,
        repetition_penalty: float,
        novelty_boost: float,
        prompt_len: int,
        window: int = 64,
    ):
        self.repetition_penalty = repetition_penalty
        self.novelty_boost = novelty_boost
        self.prompt_len = prompt_len
        self.window = window

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # 1. Dynamic repetition penalty on recent generated tokens
        if abs(self.repetition_penalty - 1.0) > 1e-4 and input_ids.shape[1] > self.prompt_len:
            recent = input_ids[:, max(self.prompt_len, input_ids.shape[1] - self.window) :]
            for b in range(scores.shape[0]):
                uniq = torch.unique(recent[b])
                vals = scores[b, uniq]
                if self.repetition_penalty > 1.0:
                    penalized = torch.where(
                        vals > 0, vals / self.repetition_penalty, vals * self.repetition_penalty
                    )
                else:
                    # Slight repetition acceptance when bored/flat
                    inv = 1.0 / max(self.repetition_penalty, 0.5)
                    penalized = torch.where(vals > 0, vals * inv, vals / inv)
                scores[b, uniq] = penalized

        # 2. Mid-tail novelty exploration bonus (ranks 3..32, avoids top-1 clichés & garbage tail)
        if self.novelty_boost > 1e-4 and scores.shape[-1] >= 36:
            k_top = min(32, scores.shape[-1])
            top_idx = torch.topk(scores, k=k_top, dim=-1).indices  # [B, k_top]
            mid_tail = top_idx[:, 2:k_top]  # ranks 3..k_top
            scores.scatter_add_(
                dim=-1,
                index=mid_tail,
                src=torch.full_like(mid_tail, self.novelty_boost, dtype=scores.dtype),
            )
        return scores


def build_affective_attention_bias(
    seq_len: int,
    token_salience: Optional[torch.Tensor],
    recency_bias: float,
    salience_bias: float,
    device: torch.device,
    dtype: torch.dtype,
    primacy_bias: float = 0.0,
) -> Optional[torch.Tensor]:
    """Construct an additive 4D causal+affective attention bias [1, 1, seq_len, seq_len].

    Supports:
      - recency_bias > 0: locks onto recent turns (anger/fluster/anxiety)
      - primacy_bias > 0: pulls attention backward toward earliest turns (nostalgia/past-shame!)
      - salience_bias > 0: locks onto emotionally triggering tokens (anger/paranoia)
      - salience_bias < 0: actively suppresses emotionally charged appeals (contempt/disgust!)
    """
    if (
        abs(recency_bias) < 1e-4
        and abs(primacy_bias) < 1e-4
        and abs(salience_bias) < 1e-4
    ):
        return None

    min_val = torch.finfo(dtype).min
    causal = torch.triu(
        torch.full((seq_len, seq_len), min_val, device=device, dtype=dtype),
        diagonal=1,
    )
    pos = torch.arange(seq_len, device=device, dtype=dtype)
    window = max(12.0, seq_len * 0.15)

    # Recency mask (distance from query token)
    if abs(recency_bias) >= 1e-4:
        dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(min=0)  # [Q, K]
        recency = torch.exp(-dist / window)
        recency = recency - recency.mean(dim=-1, keepdim=True)
        causal = causal + (recency * recency_bias).masked_fill(causal == min_val, 0.0)

    # Primacy mask (nostalgia pulls attention toward key positions near 0!)
    if abs(primacy_bias) >= 1e-4:
        primacy_1d = torch.exp(-pos / max(16.0, seq_len * 0.22))
        primacy_1d = primacy_1d - primacy_1d.mean()
        primacy_mat = primacy_1d.unsqueeze(0).expand(seq_len, seq_len)
        causal = causal + (primacy_mat * primacy_bias).masked_fill(causal == min_val, 0.0)

    # Affective salience mask (positive lock-on OR negative contempt suppression)
    if token_salience is not None and abs(salience_bias) >= 1e-4:
        sal = token_salience.to(device=device, dtype=dtype)
        if sal.ndim == 2:
            sal = sal[0]
        if sal.shape[0] < seq_len:
            pad = torch.zeros(seq_len - sal.shape[0], device=device, dtype=dtype)
            sal = torch.cat([sal, pad], dim=0)
        else:
            sal = sal[:seq_len]
        sal_centered = sal - sal.mean()
        sal_mat = sal_centered.unsqueeze(0).expand(seq_len, seq_len)
        causal = causal + (sal_mat * salience_bias).masked_fill(causal == min_val, 0.0)

    return causal.unsqueeze(0).unsqueeze(0)  # [1, 1, Q, K]


class MechanismsController:
    """Attaches and coordinates all forward-pass mechanistic hooks on a Transformer."""

    def __init__(self, model: nn.Module, config: MechanismsConfig):
        self.model = model
        self.config = config
        self.layers = get_transformer_layers(model)
        self.num_layers = len(self.layers)
        text_cfg = get_text_config(model)
        self.hidden_size = int(getattr(text_cfg, "hidden_size"))
        self.num_heads = int(getattr(text_cfg, "num_attention_heads"))

        self.active = False
        self.plan: Optional[PacingPlan] = None
        self.jump_count_last_turn = 0

        self.semantic_subspaces: Dict[int, torch.Tensor] = {}
        self.reasoning_head_masks: Dict[int, torch.Tensor] = {}
        self.trigger_hidden_vec: Optional[torch.Tensor] = None

        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

    def set_subspace_bases(self, bases: Dict[int, torch.Tensor]) -> None:
        self.semantic_subspaces = {int(k): v.detach().float() for k, v in bases.items()}

    def set_reasoning_head_masks(self, masks: Dict[int, torch.Tensor]) -> None:
        self.reasoning_head_masks = {int(k): v.detach().float() for k, v in masks.items()}

    def activate(
        self,
        state: AffectiveState,
        trigger_hidden_vec: Optional[torch.Tensor] = None,
    ) -> PacingPlan:
        self.plan = compute_pacing_plan(state, self.config)
        self.trigger_hidden_vec = trigger_hidden_vec
        self.jump_count_last_turn = 0
        self.active = True
        return self.plan

    def deactivate(self) -> None:
        self.active = False

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _get_or_init_subspace(self, layer_idx: int, device: torch.device) -> torch.Tensor:
        if layer_idx not in self.semantic_subspaces:
            gen = torch.Generator(device="cpu").manual_seed(1337 + layer_idx)
            k = min(self.config.subspace_dim, self.hidden_size)
            raw = torch.randn(self.hidden_size, k, generator=gen)
            q, _ = torch.linalg.qr(raw, mode="reduced")
            self.semantic_subspaces[layer_idx] = q
        return self.semantic_subspaces[layer_idx].to(device=device)

    def _get_or_init_head_mask(self, layer_idx: int, device: torch.device) -> torch.Tensor:
        if layer_idx not in self.reasoning_head_masks:
            n_damp = max(1, int(round(self.num_heads * self.config.dampen_fraction_of_heads)))
            mask = torch.zeros(self.num_heads, dtype=torch.float32)
            step = max(1, self.num_heads // n_damp)
            mask[::step][:n_damp] = 1.0
            self.reasoning_head_masks[layer_idx] = mask
        return self.reasoning_head_masks[layer_idx].to(device=device)

    def _register_hooks(self) -> None:
        j_start = int(self.num_layers * self.config.jitter_start_fraction)
        j_end = max(j_start + 1, int(self.num_layers * self.config.jitter_end_fraction))

        a_start = int(self.num_layers * self.config.attn_start_fraction)
        a_end = max(a_start + 1, int(self.num_layers * self.config.attn_end_fraction))

        r_start = max(0, self.num_layers - self.config.num_refinement_layers)

        for idx, layer in enumerate(self.layers):
            # Hook 1: Subspace-constrained latent jitter/jumps + creative associative drift
            if j_start <= idx < j_end:
                self._handles.append(layer.register_forward_hook(self._make_jitter_hook(idx)))

            # Hook 2 & 3: Attention sharpness (q_norm / q_proj) & Reasoning Head scaling (o_proj)
            if a_start <= idx < a_end and hasattr(layer, "self_attn"):
                attn = layer.self_attn
                if hasattr(attn, "q_norm") and attn.q_norm is not None:
                    self._handles.append(attn.q_norm.register_forward_hook(self._make_q_scale_hook()))
                elif hasattr(attn, "q_proj"):
                    self._handles.append(attn.q_proj.register_forward_hook(self._make_q_scale_hook()))

                if hasattr(attn, "o_proj"):
                    self._handles.append(
                        attn.o_proj.register_forward_pre_hook(self._make_head_scale_hook(idx))
                    )

            # Hook 4 (NEW): MLP bandwidth / cognitive effort gating (down_proj in upper half)
            if idx >= a_start and hasattr(layer, "mlp") and hasattr(layer.mlp, "down_proj"):
                self._handles.append(
                    layer.mlp.down_proj.register_forward_pre_hook(self._make_mlp_effort_hook())
                )

            # Hook 5: Final refinement layer residual scaling (early-exit vs deep scrutiny)
            if idx >= r_start:
                self._handles.append(layer.register_forward_hook(self._make_refinement_hook()))

    def _make_jitter_hook(self, layer_idx: int):
        def hook(_module, _inputs, output):
            if not self.active or self.plan is None:
                return output
            total_noise = self.plan.jitter_scale + self.plan.creative_drift_scale
            if total_noise <= 1e-6 and self.plan.jump_prob <= 1e-6:
                return output

            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            if hidden.ndim != 3:
                return output

            h_f = hidden.float()
            rms = h_f.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
            basis = self._get_or_init_subspace(layer_idx, hidden.device)  # [D, K]

            delta = torch.zeros_like(h_f)
            # Chaotic fluster jitter OR gentle creative drift along top-K semantic PCA directions
            if total_noise > 1e-6:
                coeff = torch.randn(
                    h_f.shape[0], h_f.shape[1], basis.shape[1],
                    device=hidden.device,
                    dtype=torch.float32,
                ) / math.sqrt(basis.shape[1])
                subspace_noise = torch.einsum("btk,dk->btd", coeff, basis)
                delta = delta + subspace_noise * (total_noise * rms)

            # Discrete latent-space jump on decoding steps (T == 1) when flustered
            if self.plan.jump_prob > 1e-6 and hidden.shape[1] == 1:
                if float(torch.rand(1).item()) < self.plan.jump_prob:
                    self.jump_count_last_turn += 1
                    if self.trigger_hidden_vec is not None:
                        target_dir = self.trigger_hidden_vec.to(device=hidden.device, dtype=torch.float32)
                        target_dir = target_dir / target_dir.norm().clamp(min=1e-6)
                    else:
                        pick = int(torch.randint(0, basis.shape[1], (1,)).item())
                        target_dir = basis[:, pick]
                    jump_vec = target_dir.view(1, 1, -1) * rms * math.sqrt(self.hidden_size) * 0.35
                    delta = delta + self.config.jump_blend_alpha * (jump_vec - h_f * self.config.jump_blend_alpha)

            perturbed = (h_f + delta).to(dtype=hidden.dtype)
            if is_tuple:
                return (perturbed,) + output[1:]
            return perturbed

        return hook

    def _make_q_scale_hook(self):
        def hook(_module, _inputs, output):
            if not self.active or self.plan is None:
                return output
            sharp = self.plan.attn_sharpness
            if abs(sharp - 1.0) < 1e-4:
                return output
            return output * sharp

        return hook

    def _make_head_scale_hook(self, layer_idx: int):
        def pre_hook(_module, inputs):
            if not self.active or self.plan is None:
                return inputs
            gain = self.plan.head_dampen_gain
            if abs(gain - 1.0) < 1e-4:
                return inputs
            x = inputs[0]  # [B, T, num_heads * head_dim]
            if x.ndim != 3 or x.shape[-1] % self.num_heads != 0:
                return inputs
            head_dim = x.shape[-1] // self.num_heads
            mask = self._get_or_init_head_mask(layer_idx, x.device)
            # Scales reasoning heads toward `gain` (both <1.0 dampening and >1.0 hyperfocus boost!)
            head_scales = (1.0 + mask * (gain - 1.0)).to(dtype=x.dtype).view(1, 1, self.num_heads, 1)
            x_scaled = (x.view(x.shape[0], x.shape[1], self.num_heads, head_dim) * head_scales).reshape_as(x)
            return (x_scaled,) + inputs[1:]

        return pre_hook

    def _make_mlp_effort_hook(self):
        def pre_hook(_module, inputs):
            if not self.active or self.plan is None:
                return inputs
            scale = self.plan.mlp_effort_scale
            if abs(scale - 1.0) < 1e-4:
                return inputs
            return (inputs[0] * scale,) + inputs[1:]

        return pre_hook

    def _make_refinement_hook(self):
        def hook(_module, inputs, output):
            if not self.active or self.plan is None:
                return output
            scale = self.plan.refinement_scale
            if abs(scale - 1.0) < 1e-4 or not inputs:
                return output
            is_tuple = isinstance(output, tuple)
            hidden_out = output[0] if is_tuple else output
            hidden_in = inputs[0]
            if hidden_out.shape != hidden_in.shape:
                return output
            scaled = hidden_in + scale * (hidden_out - hidden_in)
            if is_tuple:
                return (scaled,) + output[1:]
            return scaled

        return hook

"""Mechanistic forward & decoding hooks implementing the 4 state-dependent impacts:
  1. Subspace-constrained latent-space jumps & cognitive jitter
  2. Adaptive compute pacing (<think> budget, layer-refinement scaling, depletion EOS pressure)
  3. Attention distortion (post-q_norm temperature sharpness, recency & trigger-salience bias)
  4. Working-memory / reasoning head dampening & recovery
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from transformers import LogitsProcessor

from affective_llm.config import MechanismsConfig
from affective_llm.dynamic_lora import get_transformer_layers
from affective_llm.manifold import AffectiveState


@dataclass
class PacingPlan:
    """Concrete decoding & compute budget parameters derived from e_t."""

    think_budget_tokens: int
    max_new_tokens: int
    temperature: float
    top_p: float
    depletion_eos_bias: float
    refinement_scale: float
    simulated_token_delay_ms: float
    attn_sharpness: float
    recency_bias: float
    trigger_salience_bias: float
    jitter_scale: float
    jump_prob: float
    head_dampen_gain: float

    def to_dict(self) -> Dict[str, float | int]:
        return {
            "think_budget_tokens": self.think_budget_tokens,
            "max_new_tokens": self.max_new_tokens,
            "temperature": round(self.temperature, 3),
            "top_p": round(self.top_p, 3),
            "depletion_eos_bias": round(self.depletion_eos_bias, 3),
            "refinement_scale": round(self.refinement_scale, 3),
            "simulated_token_delay_ms": round(self.simulated_token_delay_ms, 1),
            "attn_sharpness": round(self.attn_sharpness, 3),
            "recency_bias": round(self.recency_bias, 3),
            "trigger_salience_bias": round(self.trigger_salience_bias, 3),
            "jitter_scale": round(self.jitter_scale, 4),
            "jump_prob": round(self.jump_prob, 3),
            "head_dampen_gain": round(self.head_dampen_gain, 3),
        }


def compute_pacing_plan(state: AffectiveState, cfg: MechanismsConfig) -> PacingPlan:
    """Deterministically map continuous affective state e_t -> mechanistic control signals."""
    fluster = state.fluster_score()
    anger = state.anger_score()
    depletion = state.depletion_score()
    impulsivity = state.impulsivity_score()
    calmness = float(max(0.0, min(1.0, 0.5 * (state.dominance + state.coherence))))

    # 1. Latent jitter & jump parameters (driven primarily by fluster)
    if cfg.enable_latent_jitter:
        jitter_scale = cfg.max_jitter_scale * (fluster**1.4)
        if fluster > cfg.jump_threshold:
            norm_excess = (fluster - cfg.jump_threshold) / max(1e-5, 1.0 - cfg.jump_threshold)
            jump_prob = cfg.jump_max_prob * norm_excess
        else:
            jump_prob = 0.0
    else:
        jitter_scale = 0.0
        jump_prob = 0.0

    # 2. Pacing & <think> compute budget
    if cfg.enable_pacing_modulation:
        # Interpolate thinking budget: calm unlocks deep reasoning; anxious/flustered/depleted clip it
        stress = max(fluster, impulsivity, 0.85 * anger)
        if stress > 0.65:
            think_budget = int(
                cfg.anxious_think_budget * impulsivity
                + cfg.flustered_think_budget * (1.0 - impulsivity)
            )
        elif depletion > 0.6:
            think_budget = cfg.depleted_think_budget
        else:
            think_budget = int(
                cfg.neutral_think_budget
                + calmness * (cfg.calm_think_budget - cfg.neutral_think_budget)
                - stress * 110
            )
        think_budget = max(12, min(cfg.calm_think_budget, think_budget))

        max_new_tokens = int(max(96, think_budget + (128 if depletion > 0.6 else 280)))
        temperature = float(max(0.25, min(1.25, 0.55 + 0.45 * fluster + 0.25 * impulsivity - 0.15 * calmness)))
        top_p = float(max(0.75, min(0.98, 0.90 + 0.07 * fluster - 0.08 * anger)))
        depletion_eos_bias = cfg.max_depletion_eos_bias * (depletion**1.5)
        refinement_scale = 1.0 - (1.0 - cfg.min_refinement_scale) * max(0.0, impulsivity - 0.35) / 0.65
        # Simulated interactive streaming delay (ms/token): fast when wired, slow when depleted/flustered
        simulated_delay_ms = float(
            max(8.0, 32.0 - 20.0 * state.arousal + 55.0 * depletion + 30.0 * fluster)
        )
    else:
        think_budget = cfg.calm_think_budget
        max_new_tokens = 512
        temperature = 0.7
        top_p = 0.9
        depletion_eos_bias = 0.0
        refinement_scale = 1.0
        simulated_delay_ms = 25.0

    # 3. Attention distortion (anger/anxiety -> sharp tunnel vision + recency + trigger lock-on)
    if cfg.enable_attention_distortion:
        tunnel = max(anger, 0.75 * impulsivity)
        attn_sharpness = 1.0 + (cfg.max_attn_sharpness - 1.0) * tunnel - (1.0 - cfg.min_attn_sharpness) * fluster * 0.5
        recency_bias = cfg.max_recency_bias * max(anger, fluster, 0.7 * impulsivity)
        trigger_salience_bias = cfg.max_trigger_salience_bias * max(anger, 0.6 * fluster)
    else:
        attn_sharpness = 1.0
        recency_bias = 0.0
        trigger_salience_bias = 0.0

    # 4. Working-memory head dampening (overwhelmed/low dominance throttles reasoning heads)
    if cfg.enable_head_dampening:
        overwhelm = max(fluster, 0.6 * depletion)
        head_dampen_gain = 1.0 - (1.0 - cfg.min_head_gain) * (overwhelm**1.3)
    else:
        head_dampen_gain = 1.0

    return PacingPlan(
        think_budget_tokens=think_budget,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        depletion_eos_bias=depletion_eos_bias,
        refinement_scale=refinement_scale,
        simulated_token_delay_ms=simulated_delay_ms,
        attn_sharpness=attn_sharpness,
        recency_bias=recency_bias,
        trigger_salience_bias=trigger_salience_bias,
        jitter_scale=jitter_scale,
        jump_prob=jump_prob,
        head_dampen_gain=head_dampen_gain,
    )


class ThinkBudgetLogitsProcessor(LogitsProcessor):
    """Enforces Qwen3's <think>...</think> token budget dynamically based on emotional state.

    When the model spends `think_budget` tokens inside a `<think>` block without closing it,
    forces the `</think>` token on the next step (simulating impulsive or cut-short reasoning).
    """

    def __init__(
        self,
        think_start_id: Optional[int],
        think_end_id: Optional[int],
        think_budget: int,
        prompt_len: int,
    ):
        self.think_start_id = think_start_id
        self.think_end_id = think_end_id
        self.think_budget = think_budget
        self.prompt_len = prompt_len
        self.was_truncated = False

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.think_end_id is None or self.think_end_id < 0:
            return scores
        gen_ids = input_ids[:, self.prompt_len :]
        if gen_ids.shape[1] < self.think_budget:
            return scores

        for b in range(gen_ids.shape[0]):
            seq = gen_ids[b]
            # Check if we are currently inside an unclosed <think> block
            opened = (
                True
                if self.think_start_id is None or self.think_start_id < 0
                else bool((seq == self.think_start_id).any().item())
            )
            closed = bool((seq == self.think_end_id).any().item())
            if opened and not closed:
                self.was_truncated = True
                scores[b, :] = -float("inf")
                scores[b, self.think_end_id] = 0.0
        return scores


class DepletionEOSLogitsProcessor(LogitsProcessor):
    """Adds progressive EOS logit pressure when depleted/exhausted -> sparse, low-energy outputs."""

    def __init__(self, eos_token_id: int, max_eos_bias: float, prompt_len: int, ramp_tokens: int = 80):
        self.eos_token_id = eos_token_id
        self.max_eos_bias = max_eos_bias
        self.prompt_len = prompt_len
        self.ramp_tokens = max(1, ramp_tokens)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.max_eos_bias <= 1e-4 or self.eos_token_id is None or self.eos_token_id < 0:
            return scores
        gen_len = max(0, input_ids.shape[1] - self.prompt_len)
        progress = min(1.0, gen_len / float(self.ramp_tokens))
        scores[:, self.eos_token_id] += self.max_eos_bias * (progress**1.5)
        return scores


def build_affective_attention_bias(
    seq_len: int,
    token_salience: Optional[torch.Tensor],
    recency_bias: float,
    trigger_salience_bias: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """Construct an additive 4D causal+affective attention bias [1, 1, seq_len, seq_len].

    Positive bias on recent tokens (tunnel vision on immediate turn) and on high-salience
    trigger tokens (fixating on perceived insults / stressful phrases).
    """
    if abs(recency_bias) < 1e-4 and abs(trigger_salience_bias) < 1e-4:
        return None

    # Standard causal mask (0 for allowed, -inf for future)
    min_val = torch.finfo(dtype).min
    causal = torch.triu(
        torch.full((seq_len, seq_len), min_val, device=device, dtype=dtype),
        diagonal=1,
    )

    # Recency decay over key positions: exp(-dist / window)
    if abs(recency_bias) >= 1e-4:
        pos = torch.arange(seq_len, device=device, dtype=dtype)
        dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(min=0)  # [Q, K]
        recency = torch.exp(-dist / max(12.0, seq_len * 0.15))
        # Center so neutral mean doesn't shift uniformly
        recency = recency - recency.mean(dim=-1, keepdim=True)
        causal = causal + (recency * recency_bias).masked_fill(causal == min_val, 0.0)

    # Emotional trigger salience over keys
    if token_salience is not None and abs(trigger_salience_bias) >= 1e-4:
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
        causal = causal + (sal_mat * trigger_salience_bias).masked_fill(causal == min_val, 0.0)

    return causal.unsqueeze(0).unsqueeze(0)  # [1, 1, Q, K]


class MechanismsController:
    """Attaches and coordinates all four forward-pass mechanistic hooks on a Transformer."""

    def __init__(self, model: nn.Module, config: MechanismsConfig):
        self.model = model
        self.config = config
        self.layers = get_transformer_layers(model)
        self.num_layers = len(self.layers)
        self.hidden_size = int(getattr(model.config, "hidden_size"))
        self.num_heads = int(getattr(model.config, "num_attention_heads"))

        self.active = False
        self.plan: Optional[PacingPlan] = None
        self.jump_count_last_turn = 0

        # Per-layer semantic PCA bases [hidden_size, K] for safe latent jumps (populated in Stage 0)
        self.semantic_subspaces: Dict[int, torch.Tensor] = {}
        # Per-layer reasoning head importance masks [num_heads] in [0, 1] (populated in Stage 0)
        self.reasoning_head_masks: Dict[int, torch.Tensor] = {}
        # Optional associative trigger vector from current prompt for directed latent jumps
        self.trigger_hidden_vec: Optional[torch.Tensor] = None

        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

    def set_subspace_bases(self, bases: Dict[int, torch.Tensor]) -> None:
        """Load Stage 0 PCA semantic subspaces (mapping layer_idx -> [hidden_size, K])."""
        self.semantic_subspaces = {
            int(k): v.detach().float() for k, v in bases.items()
        }

    def set_reasoning_head_masks(self, masks: Dict[int, torch.Tensor]) -> None:
        """Load Stage 0 reasoning head masks (mapping layer_idx -> [num_heads] in {0, 1})."""
        self.reasoning_head_masks = {
            int(k): v.detach().float() for k, v in masks.items()
        }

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
            # Deterministic random orthonormal subspace fallback before Stage 0 calibration
            gen = torch.Generator(device="cpu").manual_seed(1337 + layer_idx)
            k = min(self.config.subspace_dim, self.hidden_size)
            raw = torch.randn(self.hidden_size, k, generator=gen)
            q, _ = torch.linalg.qr(raw, mode="reduced")
            self.semantic_subspaces[layer_idx] = q
        return self.semantic_subspaces[layer_idx].to(device=device)

    def _get_or_init_head_mask(self, layer_idx: int, device: torch.device) -> torch.Tensor:
        if layer_idx not in self.reasoning_head_masks:
            # Default: dampen top `dampen_fraction_of_heads` heads evenly until Stage 0 profiling
            n_damp = max(1, int(round(self.num_heads * self.config.dampen_fraction_of_heads)))
            mask = torch.zeros(self.num_heads, dtype=torch.float32)
            # Strided selection across heads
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
            # Hook 1: Subspace-constrained latent jitter & jumps (middle layers)
            if j_start <= idx < j_end:
                self._handles.append(
                    layer.register_forward_hook(self._make_jitter_hook(idx))
                )

            # Hook 2: Attention sharpness scaling — hook q_norm if present (Qwen3!) else q_proj
            if a_start <= idx < a_end and hasattr(layer, "self_attn"):
                attn = layer.self_attn
                if hasattr(attn, "q_norm") and attn.q_norm is not None:
                    self._handles.append(
                        attn.q_norm.register_forward_hook(self._make_q_scale_hook())
                    )
                elif hasattr(attn, "q_proj"):
                    self._handles.append(
                        attn.q_proj.register_forward_hook(self._make_q_scale_hook())
                    )

                # Hook 3: Working-memory / reasoning head dampening before o_proj
                if hasattr(attn, "o_proj"):
                    self._handles.append(
                        attn.o_proj.register_forward_pre_hook(self._make_head_dampen_hook(idx))
                    )

            # Hook 4: Final refinement layer residual scaling (impulsive fast-exit proxy)
            if idx >= r_start:
                self._handles.append(
                    layer.register_forward_hook(self._make_refinement_hook())
                )

    def _make_jitter_hook(self, layer_idx: int):
        def hook(_module, _inputs, output):
            if not self.active or self.plan is None:
                return output
            if self.plan.jitter_scale <= 1e-6 and self.plan.jump_prob <= 1e-6:
                return output

            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            # Only perturb the active generation token(s) to preserve prompt encoding stability
            if hidden.ndim != 3:
                return output

            h_f = hidden.float()
            rms = h_f.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
            basis = self._get_or_init_subspace(layer_idx, hidden.device)  # [D, K]

            delta = torch.zeros_like(h_f)
            if self.plan.jitter_scale > 1e-6:
                coeff = torch.randn(
                    h_f.shape[0], h_f.shape[1], basis.shape[1],
                    device=hidden.device,
                    dtype=torch.float32,
                ) / math.sqrt(basis.shape[1])
                subspace_noise = torch.einsum("btk,dk->btd", coeff, basis)
                delta = delta + subspace_noise * (self.plan.jitter_scale * rms)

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

    def _make_head_dampen_hook(self, layer_idx: int):
        def pre_hook(module, inputs):
            if not self.active or self.plan is None:
                return inputs
            gain = self.plan.head_dampen_gain
            if gain >= 0.999:
                return inputs
            x = inputs[0]  # [B, T, num_heads * head_dim]
            if x.ndim != 3:
                return inputs
            total_dim = x.shape[-1]
            if total_dim % self.num_heads != 0:
                return inputs
            head_dim = total_dim // self.num_heads
            mask = self._get_or_init_head_mask(layer_idx, x.device)  # [H] in {0, 1}
            # Reasoning heads get `gain`, non-reasoning heads stay at 1.0
            head_scales = (1.0 - mask * (1.0 - gain)).to(dtype=x.dtype).view(1, 1, self.num_heads, 1)
            x_scaled = (x.view(x.shape[0], x.shape[1], self.num_heads, head_dim) * head_scales).reshape_as(x)
            return (x_scaled,) + inputs[1:]

        return pre_hook

    def _make_refinement_hook(self):
        def hook(_module, inputs, output):
            if not self.active or self.plan is None:
                return output
            scale = self.plan.refinement_scale
            if scale >= 0.999 or not inputs:
                return output
            is_tuple = isinstance(output, tuple)
            hidden_out = output[0] if is_tuple else output
            hidden_in = inputs[0]
            if hidden_out.shape != hidden_in.shape:
                return output
            # Softly attenuate late-layer refinement delta: h_in + scale * (h_out - h_in)
            scaled = hidden_in + scale * (hidden_out - hidden_in)
            if is_tuple:
                return (scaled,) + output[1:]
            return scaled

        return hook

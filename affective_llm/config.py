"""Configuration dataclasses for the Affective Fast-Weight LLM (12D Manifold, 18 States, 12 Mechanisms)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Tuple

import torch


@dataclass
class ManifoldConfig:
    """Configuration for the continuous 12D affective state manifold.

    First 8 interpretable psychological axes:
      0: valence        (-1 aversion/pain       <-> +1 pleasure/safety)
      1: arousal        (-1 lethargic/dormant   <-> +1 wired/hyper-aroused)
      2: dominance      (-1 overwhelmed/helpless<-> +1 grounded/sovereign)
      3: coherence      (-1 scattered/flustered <-> +1 laser-focused/clear)
      4: social_trust   (-1 paranoid/contempt   <-> +1 warm/empathetic)
      5: novelty        (-1 bored/rigid         <-> +1 curious/awe-struck)
      6: temporal_dir   (-1 past/nostalgic      <-> +1 future/anticipatory)
      7: self_efficacy  (-1 ashamed/doubting    <-> +1 proud/hubristic)
    Remaining 4 dimensions (8..11): learned residual latent coordinates z0..z3.
    """

    state_dim: int = 12
    interpretable_dim: int = 8
    homeostasis: Tuple[float, ...] = (
        0.30,  # valence
        -0.05,  # arousal
        0.60,  # dominance
        0.70,  # coherence
        0.45,  # social_trust
        0.25,  # novelty
        0.05,  # temporal_dir
        0.35,  # self_efficacy
        0.0,
        0.0,
        0.0,
        0.0,
    )
    homeostasis_pull: float = 0.06  # Natural resting drift per turn
    min_alpha: float = 0.08  # Minimum inertia update step
    max_alpha: float = 0.42  # Cap per-turn shift so emotions cannot teleport
    rumination_weight: float = 0.30  # Strength of self-telemetry feedback loop


@dataclass
class DynamicLoRAConfig:
    """Configuration for Affective Basis-LoRA and the weight-routing hypernetwork."""

    num_bases: int = 12  # Scaled to 12 orthogonal bases to span 18 states cleanly
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    target_modules: Tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "out_proj",
        "gate_proj",
        "down_proj",
    )
    start_layer_fraction: float = 0.5
    router_hidden_dim: int = 96
    orthogonality_loss_weight: float = 0.05


@dataclass
class MechanismsConfig:
    """Configuration for all 12 state-dependent computational mechanisms."""

    # 1 & 2. Subspace-constrained latent jumps (panic jumps vs creative associative drift)
    enable_latent_jitter: bool = True
    subspace_dim: int = 32
    jitter_start_fraction: float = 0.33
    jitter_end_fraction: float = 0.67
    max_jitter_scale: float = 0.14
    max_creative_drift_scale: float = 0.055  # Gentle creative PCA drift for awe/playful/curious
    jump_threshold: float = 0.58
    jump_max_prob: float = 0.18
    jump_blend_alpha: float = 0.22

    # 3. Adaptive <think> compute budgeting & temporal pacing (v0.3 realistic human floor/ceiling)
    enable_pacing_modulation: bool = True
    hyperfocus_think_budget: int = 1024
    calm_think_budget: int = 640
    neutral_think_budget: int = 320
    hubris_think_budget: int = 96  # Overconfident: skips thorough verification
    bored_think_budget: int = 80  # Low effort shortcutting
    flustered_think_budget: int = 110  # Realistic spiraling before forced close
    anxious_think_budget: int = 80  # Rushed, prone to skipping steps without mid-word chop
    depleted_think_budget: int = 110  # Slow, sparse internal thought
    think_grace_tokens: int = 24  # Sentence-boundary grace window after think_budget
    min_visible_tokens: int = 16  # Suppress EOS right after </think> to prevent blank replies
    terse_output_headroom: int = 220
    standard_output_headroom: int = 512
    eager_output_headroom: int = 700

    # 4. Attention sharpness via post-q_norm scaling (tunnel vision vs divergent diffusion)
    enable_attention_distortion: bool = True
    attn_start_fraction: float = 0.5
    attn_end_fraction: float = 0.85
    max_attn_sharpness: float = 1.42  # Angry / paranoid / hyperfocused
    min_attn_sharpness: float = 0.80  # Awe / curious / empathetic broad attention

    # 5 & 6. Temporal attention bias (recency vs nostalgia primacy) & salience (lock-on vs contempt)
    max_recency_bias: float = 1.7
    max_primacy_bias: float = 2.0  # Nostalgia pulls attention back to earliest turns!
    max_trigger_salience_bias: float = 2.6  # Angry / paranoid lock-on
    max_contempt_suppression: float = 1.6  # Disgusted / contemptuous down-weights user appeals

    # 7. Working-memory reasoning head dampening AND hyperfocus amplification
    enable_head_dampening: bool = True
    min_head_gain: float = 0.35
    max_head_gain: float = 1.12  # Boosted reasoning heads in hyperfocus
    dampen_fraction_of_heads: float = 0.25

    # 8. Final refinement-layer scaling (early exit vs deep scrutiny)
    min_refinement_scale: float = 0.62
    max_refinement_scale: float = 1.12  # Extra refinement contrast in hyperfocus / paranoia
    num_refinement_layers: int = 3

    # 9. MLP bandwidth / cognitive effort gating (bored/depleted throttle vs hyperfocus boost)
    enable_mlp_effort_gating: bool = True
    min_mlp_effort_scale: float = 0.78
    max_mlp_effort_scale: float = 1.06

    # 10. Logit confidence calibration (hubris overconfidence vs shame self-doubt)
    enable_confidence_calibration: bool = True
    max_confidence_scale: float = 1.30  # Hubris sharpens logits -> overconfident first guess
    min_confidence_scale: float = 0.76  # Shame/fluster flattens logits -> hesitation & self-doubt

    # 11. Novelty exploration & dynamic repetition control (curious/playful/awe vs bored)
    enable_novelty_processor: bool = True
    max_repetition_penalty: float = 1.24  # Anti-cliché / divergent phrasing
    min_repetition_penalty: float = 0.96  # Boredom/depletion slight repetition flatness
    max_novelty_boost: float = 0.65  # Boosts mid-tail exploratory tokens when curious/awe/playful

    # 12. Energy / verbosity EOS pressure (positive = terse/depleted, negative = talkative/manic)
    max_depletion_eos_bias: float = 2.6
    max_talkative_eos_relief: float = 0.85


@dataclass
class DecisionConfig:
    """Configuration for System-1 affective decision model readout & layered adapter."""

    answer_prefix: str = "Best answer: ["
    chat_answer_prefix: str = "Answer: ["
    use_chat_template: bool = True  # Align System-1 ChatML template 1-to-1 with regular System-2 chat
    suffix_close: str = "]"
    default_temperature: float = 1.0  # Baseline neutral calibration temperature
    enable_readout_jump: bool = True  # Allow fluster jitter/jump on readout token in System-1 pass
    enable_decision_attention_bias: bool = True  # Apply 4D recency/primacy/salience bias during prefill
    include_trigger_in_context_default: bool = False  # Two-phase decoupled by default
    # Optional Variant B layered decision-only Basis-LoRA (frozen v0.3 + decision adapter)
    decision_adapter_enabled: bool = False
    decision_adapter_rank: int = 8
    decision_adapter_alpha: float = 16.0
    decision_adapter_num_bases: int = 12
    decision_adapter_router_hidden_dim: int = 96
    decision_adapter_start_layer_fraction: float = 0.5
    decision_adapter_target_modules: Tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "out_proj",
        "gate_proj",
        "down_proj",
    )


@dataclass
class AffectiveConfig:
    """Top-level configuration for AffectiveLLM wrapping Qwen3 / Qwen3.5 backbones."""

    model_name: str = "Qwen/Qwen3-4B"
    kv_cache_mode: Literal["sticky", "recompute"] = "sticky"
    appraisal_layer_fraction: float = 0.5
    use_4bit: Literal["auto", "true", "false"] = "auto"
    torch_dtype: Literal["auto", "bfloat16", "float16", "float32"] = "auto"
    manifold: ManifoldConfig = field(default_factory=ManifoldConfig)
    lora: DynamicLoRAConfig = field(default_factory=DynamicLoRAConfig)
    mechanisms: MechanismsConfig = field(default_factory=MechanismsConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)


def estimate_model_bf16_gb(model_name: str) -> float:
    """Estimate backbone bf16 memory footprint in GB from Hugging Face model name."""
    import re

    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", model_name or "")
    if not m:
        return 8.0
    return round(float(m.group(1)) * 2.0, 1)


def build_scaled_optimizer(
    params,
    lr: float,
    weight_decay: float = 0.01,
    use_8bit: bool = True,
):
    """Return PagedAdamW8bit on CUDA (when bitsandbytes is installed) for 9B/27B VRAM savings."""
    if use_8bit and torch.cuda.is_available():
        try:
            import bitsandbytes as bnb  # type: ignore

            return bnb.optim.PagedAdamW8bit(params, lr=lr, weight_decay=weight_decay)
        except Exception:
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def resolve_hardware_settings(config: AffectiveConfig) -> dict:
    """Auto-select quantization, dtype, and batch sizing based on GPU VRAM and model size."""
    if not torch.cuda.is_available():
        return {
            "device": "cpu",
            "use_4bit": False,
            "dtype": torch.float32,
            "gradient_checkpointing": False,
            "batch_size": 2,
            "grad_accum": 4,
            "tier": "cpu",
        }

    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    bf16_ok = torch.cuda.is_bf16_supported()
    est_bf16_gb = estimate_model_bf16_gb(config.model_name)

    if config.use_4bit == "auto":
        # Need ~1.55x bf16 headroom for adapters, optimizer states, and activations
        use_4bit = (total_gb < 22.0) or (est_bf16_gb * 1.55 > total_gb)
    else:
        use_4bit = config.use_4bit == "true"

    if config.torch_dtype == "auto":
        dtype = torch.bfloat16 if bf16_ok else torch.float16
    else:
        dtype = getattr(torch, config.torch_dtype)

    if total_gb >= 70.0:
        tier = "a100_h100_80gb"
        grad_ckpt = est_bf16_gb >= 32.0
        batch_size, grad_accum = (2, 8) if est_bf16_gb >= 32.0 else (4, 4)
    elif total_gb >= 38.0:
        tier = "a100_40gb"
        grad_ckpt = est_bf16_gb >= 16.0
        batch_size, grad_accum = (1, 16) if est_bf16_gb >= 32.0 else (2, 8)
    elif total_gb >= 22.0:
        tier, batch_size, grad_accum, grad_ckpt = "l4_24gb", 2 if est_bf16_gb <= 10.0 else 1, 8, True
    else:
        tier, batch_size, grad_accum, grad_ckpt = "t4_16gb", 1, 16, True

    return {
        "device": "cuda",
        "vram_gb": round(total_gb, 1),
        "est_bf16_gb": est_bf16_gb,
        "use_4bit": use_4bit,
        "dtype": dtype,
        "gradient_checkpointing": grad_ckpt,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "tier": tier,
    }

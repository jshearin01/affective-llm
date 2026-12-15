"""Configuration dataclasses for the Affective Fast-Weight LLM."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Tuple

import torch


@dataclass
class ManifoldConfig:
    """Configuration for the continuous affective state manifold."""

    state_dim: int = 8  # [valence, arousal, dominance, coherence, z0..z3]
    interpretable_dim: int = 4  # First 4 axes have explicit psychological semantics
    homeostasis: Tuple[float, ...] = (0.35, -0.05, 0.65, 0.75, 0.0, 0.0, 0.0, 0.0)
    homeostasis_pull: float = 0.06  # Natural resting drift per turn
    min_alpha: float = 0.08  # Minimum inertia update step
    max_alpha: float = 0.42  # Cap per-turn shift so emotions cannot teleport
    rumination_weight: float = 0.30  # Strength of self-telemetry feedback loop


@dataclass
class DynamicLoRAConfig:
    """Configuration for Affective Basis-LoRA and the weight-routing hypernetwork."""

    num_bases: int = 6
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    target_modules: Tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "down_proj",
    )
    # Apply dynamic weights to upper half of transformer blocks by default
    start_layer_fraction: float = 0.5
    router_hidden_dim: int = 64
    orthogonality_loss_weight: float = 0.05


@dataclass
class MechanismsConfig:
    """Configuration for the four state-dependent computational mechanisms."""

    # 1. Latent-space jumps & cognitive jitter
    enable_latent_jitter: bool = True
    subspace_dim: int = 32  # Top-K semantic PCA directions for safe perturbations
    jitter_start_fraction: float = 0.33
    jitter_end_fraction: float = 0.67
    max_jitter_scale: float = 0.14  # Relative to residual stream RMS
    jump_threshold: float = 0.58  # Fluster score above which discrete jumps fire
    jump_max_prob: float = 0.18
    jump_blend_alpha: float = 0.22

    # 2. Pacing & compute modulation
    enable_pacing_modulation: bool = True
    calm_think_budget: int = 512
    neutral_think_budget: int = 192
    anxious_think_budget: int = 24
    flustered_think_budget: int = 48
    depleted_think_budget: int = 64
    min_refinement_scale: float = 0.65  # Scales final refinement layers when impulsive
    num_refinement_layers: int = 3
    max_depletion_eos_bias: float = 2.5

    # 3. Attention & memory distortion
    enable_attention_distortion: bool = True
    attn_start_fraction: float = 0.5
    attn_end_fraction: float = 0.85
    max_attn_sharpness: float = 1.38  # >1.0 sharpens attention (tunnel vision)
    min_attn_sharpness: float = 0.88  # <1.0 slightly diffuses attention
    max_recency_bias: float = 1.6  # Additive attention logit bias toward recent tokens
    max_trigger_salience_bias: float = 2.2  # Locks onto emotionally charged tokens

    # 4. Capability & reliability shifts (working-memory head dampening)
    enable_head_dampening: bool = True
    min_head_gain: float = 0.35  # Lowest gain on reasoning heads under severe overwhelm
    dampen_fraction_of_heads: float = 0.25


@dataclass
class AffectiveConfig:
    """Top-level configuration for AffectiveLLM wrapping Qwen3-4B."""

    model_name: str = "Qwen/Qwen3-4B"
    kv_cache_mode: Literal["sticky", "recompute"] = "sticky"
    appraisal_layer_fraction: float = 0.5
    use_4bit: Literal["auto", "true", "false"] = "auto"
    torch_dtype: Literal["auto", "bfloat16", "float16", "float32"] = "auto"
    manifold: ManifoldConfig = field(default_factory=ManifoldConfig)
    lora: DynamicLoRAConfig = field(default_factory=DynamicLoRAConfig)
    mechanisms: MechanismsConfig = field(default_factory=MechanismsConfig)


def resolve_hardware_settings(config: AffectiveConfig) -> dict:
    """Auto-select quantization, dtype, and batch sizing based on available GPU VRAM."""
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

    if config.use_4bit == "auto":
        # Use 4-bit QLoRA on T4 (16 GB) and smaller; full bf16 on L4/A100/H100 (24GB+)
        use_4bit = total_gb < 22.0
    else:
        use_4bit = config.use_4bit == "true"

    if config.torch_dtype == "auto":
        dtype = torch.bfloat16 if bf16_ok else torch.float16
    else:
        dtype = getattr(torch, config.torch_dtype)

    if total_gb >= 38.0:
        tier, batch_size, grad_accum, grad_ckpt = "a100_or_higher", 4, 4, False
    elif total_gb >= 22.0:
        tier, batch_size, grad_accum, grad_ckpt = "l4_24gb", 2, 8, True
    else:
        tier, batch_size, grad_accum, grad_ckpt = "t4_16gb", 1, 16, True

    return {
        "device": "cuda",
        "vram_gb": round(total_gb, 1),
        "use_4bit": use_4bit,
        "dtype": dtype,
        "gradient_checkpointing": grad_ckpt,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "tier": tier,
    }

"""Affective Fast-Weight LLM package."""

from affective_llm.appraisal import AppraisalModule, SelfTelemetry
from affective_llm.config import (
    AffectiveConfig,
    DynamicLoRAConfig,
    ManifoldConfig,
    MechanismsConfig,
    resolve_hardware_settings,
)
from affective_llm.dynamic_lora import (
    AffectiveBasisLoRALinear,
    AffectiveHyperRouter,
    DynamicLoRAController,
    inject_dynamic_lora,
)
from affective_llm.manifold import AXIS_NAMES, EMOTION_ANCHORS, AffectiveDynamics, AffectiveState
from affective_llm.mechanisms import (
    AffectiveNoveltyRepetitionProcessor,
    ConfidenceLogitsProcessor,
    MechanismsController,
    PacingPlan,
    compute_pacing_plan,
)
from affective_llm.model import AffectiveLLM, TurnResult

__all__ = [
    "AffectiveConfig",
    "ManifoldConfig",
    "DynamicLoRAConfig",
    "MechanismsConfig",
    "resolve_hardware_settings",
    "AXIS_NAMES",
    "AffectiveState",
    "AffectiveDynamics",
    "EMOTION_ANCHORS",
    "AppraisalModule",
    "SelfTelemetry",
    "AffectiveBasisLoRALinear",
    "AffectiveHyperRouter",
    "DynamicLoRAController",
    "inject_dynamic_lora",
    "MechanismsController",
    "PacingPlan",
    "compute_pacing_plan",
    "ConfidenceLogitsProcessor",
    "AffectiveNoveltyRepetitionProcessor",
    "AffectiveLLM",
    "TurnResult",
]

"""Continuous affective manifold and inertial state-transition dynamics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn

from affective_llm.config import ManifoldConfig

# Canonical anchor coordinates on the first 4 interpretable axes:
# (valence, arousal, dominance, coherence)
EMOTION_ANCHORS: Dict[str, Tuple[float, float, float, float]] = {
    "calm_flow": (0.40, -0.05, 0.75, 0.85),
    "neutral": (0.10, 0.00, 0.40, 0.55),
    "flustered": (-0.45, 0.80, -0.80, -0.75),
    "angry_defensive": (-0.80, 0.75, 0.50, -0.20),
    "anxious_rushed": (-0.60, 0.88, -0.50, -0.45),
    "depleted_sad": (-0.65, -0.80, -0.45, -0.25),
    "excited_manic": (0.80, 0.88, 0.45, -0.25),
}


@dataclass
class AffectiveState:
    """Holds the continuous 8D affective state vector e_t in [-1, 1]^k."""

    vector: torch.Tensor  # shape: [state_dim] or [batch, state_dim]

    @classmethod
    def neutral(
        cls,
        config: ManifoldConfig | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "AffectiveState":
        cfg = config or ManifoldConfig()
        vec = torch.tensor(cfg.homeostasis[: cfg.state_dim], device=device, dtype=dtype)
        return cls(vector=vec.clamp(-1.0, 1.0))

    @classmethod
    def from_anchor(
        cls,
        name: str,
        state_dim: int = 8,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "AffectiveState":
        if name not in EMOTION_ANCHORS:
            raise ValueError(f"Unknown anchor '{name}'. Choose from {list(EMOTION_ANCHORS)}")
        base = list(EMOTION_ANCHORS[name])
        if state_dim > len(base):
            base.extend([0.0] * (state_dim - len(base)))
        return cls(vector=torch.tensor(base[:state_dim], device=device, dtype=dtype))

    @property
    def valence(self) -> float:
        return float(self.vector[..., 0].mean().item())

    @property
    def arousal(self) -> float:
        return float(self.vector[..., 1].mean().item())

    @property
    def dominance(self) -> float:
        return float(self.vector[..., 2].mean().item())

    @property
    def coherence(self) -> float:
        return float(self.vector[..., 3].mean().item())

    def fluster_score(self) -> float:
        """Scalar in [0, 1]: high when aroused, low dominance, and low coherence."""
        v = self.vector if self.vector.ndim == 1 else self.vector[0]
        raw = 1.8 * v[1] - 2.0 * v[2] - 1.6 * v[3] - 0.6
        return float(torch.sigmoid(raw).item())

    def anger_score(self) -> float:
        """Scalar in [0, 1]: high when negative valence, high arousal, positive dominance."""
        v = self.vector if self.vector.ndim == 1 else self.vector[0]
        raw = -2.2 * v[0] + 1.6 * v[1] + 1.2 * v[2] - 1.2
        return float(torch.sigmoid(raw).item())

    def depletion_score(self) -> float:
        """Scalar in [0, 1]: high when negative valence and very low arousal."""
        v = self.vector if self.vector.ndim == 1 else self.vector[0]
        raw = -1.4 * v[0] - 2.2 * v[1] - 0.8 * v[2] - 0.8
        return float(torch.sigmoid(raw).item())

    def impulsivity_score(self) -> float:
        """Scalar in [0, 1]: high when very high arousal and low coherence."""
        v = self.vector if self.vector.ndim == 1 else self.vector[0]
        raw = 2.4 * v[1] - 1.4 * v[3] - 1.0
        return float(torch.sigmoid(raw).item())

    def nearest_region(self) -> str:
        """Return the closest interpretable emotion region label."""
        v4 = self.vector[..., :4].detach().float().cpu()
        if v4.ndim > 1:
            v4 = v4[0]
        best_name = "neutral"
        best_dist = float("inf")
        for name, coords in EMOTION_ANCHORS.items():
            anchor = torch.tensor(coords, dtype=torch.float32)
            dist = float(torch.norm(v4 - anchor).item())
            if dist < best_dist:
                best_dist = dist
                best_name = name
        return best_name

    def to_dict(self) -> Dict[str, float | str]:
        return {
            "region": self.nearest_region(),
            "valence": round(self.valence, 3),
            "arousal": round(self.arousal, 3),
            "dominance": round(self.dominance, 3),
            "coherence": round(self.coherence, 3),
            "fluster_score": round(self.fluster_score(), 3),
            "anger_score": round(self.anger_score(), 3),
            "depletion_score": round(self.depletion_score(), 3),
            "impulsivity_score": round(self.impulsivity_score(), 3),
        }


class AffectiveDynamics(nn.Module):
    """Inertial GRU/ODE transition cell governing how e_(t-1) moves to e_t.

    Enforces emotional momentum (cannot jump from panicked to calm in one message),
    homeostatic resting drift, and state-dependent sensitivity.
    """

    def __init__(self, config: ManifoldConfig):
        super().__init__()
        self.config = config
        d = config.state_dim

        # Learns per-dimension update rate alpha_t conditioned on (e_prev, candidate_delta)
        self.gate_net = nn.Sequential(
            nn.Linear(d * 2, d * 2),
            nn.SiLU(),
            nn.Linear(d * 2, d),
        )
        # Learns state-dependent appraisal bias (e.g., anger resists abrupt positivity)
        self.bias_net = nn.Sequential(
            nn.Linear(d * 2, d * 2),
            nn.Tanh(),
            nn.Linear(d * 2, d),
        )
        # Initialize bias net near zero so initial dynamics follow appraisal cleanly
        nn.init.zeros_(self.bias_net[-1].weight)
        nn.init.zeros_(self.bias_net[-1].bias)

        homeo = torch.tensor(config.homeostasis[:d], dtype=torch.float32)
        self.register_buffer("homeostasis", homeo)

    def forward(
        self,
        e_prev: torch.Tensor,
        appraisal_target: torch.Tensor,
        rumination_delta: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute e_t from e_(t-1), appraisal target, and optional self-rumination delta.

        Args:
            e_prev: [..., state_dim] in [-1, 1]
            appraisal_target: [..., state_dim] in [-1, 1]
            rumination_delta: optional [..., state_dim] self-feedback shift

        Returns:
            (e_next, alpha_t): updated state and per-dimension update rates
        """
        pair = torch.cat([e_prev, appraisal_target], dim=-1)
        raw_alpha = torch.sigmoid(self.gate_net(pair))
        alpha = self.config.min_alpha + (self.config.max_alpha - self.config.min_alpha) * raw_alpha

        # Cognitive bias modulates how the target is absorbed given current mood
        biased_target = torch.tanh(appraisal_target + 0.35 * self.bias_net(pair))

        # Inertial blend + gentle homeostatic drift
        homeo = self.homeostasis.to(device=e_prev.device, dtype=e_prev.dtype)
        e_next = (
            (1.0 - alpha) * e_prev
            + alpha * biased_target
            + self.config.homeostasis_pull * (homeo - e_prev)
        )

        if rumination_delta is not None:
            e_next = e_next + self.config.rumination_weight * rumination_delta

        # Soft clamp into (-1, 1) while preserving linear regime near 0
        e_next = torch.tanh(1.15 * e_next)
        return e_next, alpha

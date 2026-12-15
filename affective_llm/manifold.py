"""Continuous 12D affective manifold (8 interpretable axes + 4 residual dims),
18 canonical emotional states, smooth emotion-blending readouts, and inertial dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from affective_llm.config import ManifoldConfig

AXIS_NAMES: Tuple[str, ...] = (
    "valence",
    "arousal",
    "dominance",
    "coherence",
    "social_trust",
    "novelty",
    "temporal_dir",
    "self_efficacy",
)

# 18 canonical emotional states in 8D interpretable space:
# (valence, arousal, dominance, coherence, social_trust, novelty, temporal_dir, self_efficacy)
EMOTION_ANCHORS: Dict[str, Tuple[float, ...]] = {
    # --- Core 7 ---
    "calm_flow":              ( 0.40, -0.05,  0.75,  0.85,  0.55,  0.30,  0.05,  0.55),
    "neutral":                ( 0.10,  0.00,  0.40,  0.55,  0.30,  0.10,  0.00,  0.25),
    "flustered":              (-0.45,  0.80, -0.80, -0.75, -0.15,  0.10,  0.20, -0.60),
    "angry_defensive":        (-0.80,  0.75,  0.55, -0.20, -0.75, -0.20, -0.25,  0.35),
    "anxious_rushed":         (-0.60,  0.88, -0.50, -0.45, -0.25,  0.05,  0.80, -0.40),
    "depleted_sad":           (-0.65, -0.82, -0.45, -0.25, -0.10, -0.55, -0.50, -0.55),
    "excited_manic":          ( 0.80,  0.88,  0.45, -0.25,  0.45,  0.80,  0.70,  0.65),
    # --- 11 Expanded Cognitive & Social States ---
    "curious_exploratory":    ( 0.55,  0.45,  0.55,  0.65,  0.55,  0.92,  0.55,  0.50),
    "hyperfocused_obsessive": ( 0.25,  0.62,  0.85,  0.95,  0.05,  0.45,  0.20,  0.70),
    "paranoid_suspicious":    (-0.65,  0.65,  0.15,  0.40, -0.92, -0.10,  0.65,  0.10),
    "nostalgic_melancholic":  ( 0.15, -0.48,  0.10,  0.35,  0.45, -0.20, -0.92,  0.05),
    "bored_apathetic":        (-0.25, -0.68,  0.15, -0.10, -0.15, -0.92, -0.10,  0.05),
    "ashamed_guilty":         (-0.75, -0.15, -0.70, -0.25, -0.20, -0.35, -0.75, -0.92),
    "proud_hubristic":        ( 0.65,  0.45,  0.88,  0.35, -0.15, -0.30,  0.25,  0.92),
    "empathetic_tender":      ( 0.65, -0.15,  0.45,  0.65,  0.92,  0.25, -0.10,  0.40),
    "awe_struck_wonder":      ( 0.80,  0.55, -0.30,  0.35,  0.65,  0.95,  0.35,  0.00),
    "disgusted_contemptuous": (-0.82,  0.25,  0.65,  0.30, -0.88, -0.65, -0.20,  0.55),
    "playful_mischievous":    ( 0.78,  0.65,  0.60,  0.35,  0.55,  0.88,  0.45,  0.60),
}


@dataclass
class AffectiveState:
    """Holds the continuous 12D affective state vector e_t in [-1, 1]^k."""

    vector: torch.Tensor  # shape: [state_dim] or [batch, state_dim]

    @classmethod
    def neutral(
        cls,
        config: ManifoldConfig | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "AffectiveState":
        cfg = config or ManifoldConfig()
        base = list(cfg.homeostasis)
        if len(base) < cfg.state_dim:
            base.extend([0.0] * (cfg.state_dim - len(base)))
        vec = torch.tensor(base[: cfg.state_dim], device=device, dtype=dtype)
        return cls(vector=vec.clamp(-1.0, 1.0))

    @classmethod
    def from_anchor(
        cls,
        name: str,
        state_dim: int = 12,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "AffectiveState":
        if name not in EMOTION_ANCHORS:
            raise ValueError(f"Unknown anchor '{name}'. Choose from {list(EMOTION_ANCHORS)}")
        base = list(EMOTION_ANCHORS[name])
        if state_dim > len(base):
            base.extend([0.0] * (state_dim - len(base)))
        return cls(vector=torch.tensor(base[:state_dim], device=device, dtype=dtype))

    def _axis(self, idx: int) -> float:
        if self.vector.shape[-1] <= idx:
            return 0.0
        return float(self.vector[..., idx].mean().item())

    def _vec1d(self) -> torch.Tensor:
        v = self.vector if self.vector.ndim == 1 else self.vector[0]
        if v.shape[0] < 8:
            pad = torch.zeros(8 - v.shape[0], device=v.device, dtype=v.dtype)
            v = torch.cat([v, pad], dim=0)
        return v

    # --- 8 Interpretable Axis Properties ---
    @property
    def valence(self) -> float: return self._axis(0)
    @property
    def arousal(self) -> float: return self._axis(1)
    @property
    def dominance(self) -> float: return self._axis(2)
    @property
    def coherence(self) -> float: return self._axis(3)
    @property
    def social_trust(self) -> float: return self._axis(4)
    @property
    def novelty(self) -> float: return self._axis(5)
    @property
    def temporal_dir(self) -> float: return self._axis(6)
    @property
    def self_efficacy(self) -> float: return self._axis(7)

    # --- Continuous Emotion-Intensity Scores in [0, 1] ---
    def _sig(self, expr: torch.Tensor) -> float:
        return float(torch.sigmoid(expr).item())

    def fluster_score(self) -> float:
        v = self._vec1d()
        return self._sig(-0.9 * v[0] + 1.8 * v[1] - 2.0 * v[2] - 1.6 * v[3] - 0.8)

    def anger_score(self) -> float:
        v = self._vec1d()
        return self._sig(-2.0 * v[0] + 1.5 * v[1] + 1.1 * v[2] - 1.0 * v[4] - 1.4)

    def depletion_score(self) -> float:
        v = self._vec1d()
        return self._sig(-1.4 * v[0] - 2.2 * v[1] - 0.7 * v[2] - 0.6 * v[7] - 0.9)

    def impulsivity_score(self) -> float:
        v = self._vec1d()
        return self._sig(2.3 * v[1] - 1.5 * v[3] - 1.0)

    def curiosity_score(self) -> float:
        v = self._vec1d()
        return self._sig(0.9 * v[0] + 0.5 * v[1] + 0.8 * v[3] + 2.4 * v[5] - 1.8)

    def hyperfocus_score(self) -> float:
        v = self._vec1d()
        return self._sig(1.0 * v[1] + 1.6 * v[2] + 2.4 * v[3] + 0.8 * v[7] - 3.0)

    def paranoia_score(self) -> float:
        v = self._vec1d()
        return self._sig(-1.0 * v[0] + 1.3 * v[1] - 1.1 * v[2] + 0.6 * v[3] - 2.2 * v[4] + 1.8 * v[6] - 0.8 * v[7] - 1.8)

    def nostalgia_score(self) -> float:
        v = self._vec1d()
        return self._sig(-1.1 * v[1] + 0.7 * v[4] - 2.5 * v[6] - 1.4)

    def boredom_score(self) -> float:
        v = self._vec1d()
        return self._sig(-0.4 * v[0] - 1.5 * v[1] - 2.4 * v[5] - 1.5)

    def shame_score(self) -> float:
        v = self._vec1d()
        return self._sig(-1.4 * v[0] - 1.3 * v[2] - 1.0 * v[6] - 2.4 * v[7] - 2.2)

    def hubris_score(self) -> float:
        v = self._vec1d()
        return self._sig(1.1 * v[0] + 1.6 * v[2] - 0.6 * v[5] + 2.4 * v[7] - 2.8)

    def empathy_score(self) -> float:
        v = self._vec1d()
        return self._sig(1.2 * v[0] - 0.5 * v[1] + 0.8 * v[3] + 2.4 * v[4] - 2.0)

    def awe_score(self) -> float:
        v = self._vec1d()
        return self._sig(1.3 * v[0] + 0.8 * v[1] - 1.1 * v[2] + 2.2 * v[5] - 2.0)

    def contempt_score(self) -> float:
        v = self._vec1d()
        return self._sig(-1.5 * v[0] + 1.2 * v[2] - 2.2 * v[4] - 1.2 * v[5] - 2.2)

    def playfulness_score(self) -> float:
        v = self._vec1d()
        return self._sig(1.4 * v[0] + 1.1 * v[1] + 0.9 * v[2] + 1.8 * v[5] - 2.4)

    def top_emotions(self, k: int = 3) -> List[Tuple[str, float]]:
        """Soft nearest-region emotion blend over all 18 canonical states."""
        v = self._vec1d()[:8].detach().float().cpu()
        names = list(EMOTION_ANCHORS.keys())
        anchors = torch.tensor([EMOTION_ANCHORS[n] for n in names], dtype=torch.float32)
        dists = torch.norm(anchors - v.unsqueeze(0), dim=-1)
        weights = torch.softmax(-dists * 2.2, dim=0)
        top_vals, top_idx = torch.topk(weights, k=min(k, len(names)))
        return [(names[int(i)], round(float(val), 3)) for val, i in zip(top_vals, top_idx)]

    def nearest_region(self) -> str:
        """Return the closest canonical emotion region label among all 18 states."""
        v = self._vec1d()[:8].detach().float().cpu()
        best_name = "neutral"
        best_dist = float("inf")
        for name, coords in EMOTION_ANCHORS.items():
            anchor = torch.tensor(coords, dtype=torch.float32)
            dist = float(torch.norm(v - anchor).item())
            if dist < best_dist:
                best_dist = dist
                best_name = name
        return best_name

    def to_dict(self) -> Dict[str, object]:
        return {
            "region": self.nearest_region(),
            "blend": self.top_emotions(3),
            # 8 interpretable axes
            "valence": round(self.valence, 3),
            "arousal": round(self.arousal, 3),
            "dominance": round(self.dominance, 3),
            "coherence": round(self.coherence, 3),
            "social_trust": round(self.social_trust, 3),
            "novelty": round(self.novelty, 3),
            "temporal_dir": round(self.temporal_dir, 3),
            "self_efficacy": round(self.self_efficacy, 3),
            # Continuous mechanistic intensity scores
            "fluster_score": round(self.fluster_score(), 3),
            "anger_score": round(self.anger_score(), 3),
            "depletion_score": round(self.depletion_score(), 3),
            "impulsivity_score": round(self.impulsivity_score(), 3),
            "curiosity_score": round(self.curiosity_score(), 3),
            "hyperfocus_score": round(self.hyperfocus_score(), 3),
            "paranoia_score": round(self.paranoia_score(), 3),
            "nostalgia_score": round(self.nostalgia_score(), 3),
            "boredom_score": round(self.boredom_score(), 3),
            "shame_score": round(self.shame_score(), 3),
            "hubris_score": round(self.hubris_score(), 3),
            "empathy_score": round(self.empathy_score(), 3),
            "awe_score": round(self.awe_score(), 3),
            "contempt_score": round(self.contempt_score(), 3),
            "playfulness_score": round(self.playfulness_score(), 3),
        }


class AffectiveDynamics(nn.Module):
    """Inertial GRU/ODE transition cell governing how e_(t-1) moves to e_t in 12D space."""

    def __init__(self, config: ManifoldConfig):
        super().__init__()
        self.config = config
        d = config.state_dim

        self.gate_net = nn.Sequential(
            nn.Linear(d * 2, d * 2),
            nn.SiLU(),
            nn.Linear(d * 2, d),
        )
        self.bias_net = nn.Sequential(
            nn.Linear(d * 2, d * 2),
            nn.Tanh(),
            nn.Linear(d * 2, d),
        )
        nn.init.zeros_(self.bias_net[-1].weight)
        nn.init.zeros_(self.bias_net[-1].bias)

        base = list(config.homeostasis)
        if len(base) < d:
            base.extend([0.0] * (d - len(base)))
        homeo = torch.tensor(base[:d], dtype=torch.float32)
        self.register_buffer("homeostasis", homeo)

    def forward(
        self,
        e_prev: torch.Tensor,
        appraisal_target: torch.Tensor,
        rumination_delta: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pair = torch.cat([e_prev, appraisal_target], dim=-1)
        raw_alpha = torch.sigmoid(self.gate_net(pair))
        alpha = self.config.min_alpha + (self.config.max_alpha - self.config.min_alpha) * raw_alpha

        biased_target = torch.tanh(appraisal_target + 0.35 * self.bias_net(pair))

        homeo = self.homeostasis.to(device=e_prev.device, dtype=e_prev.dtype)
        e_next = (
            (1.0 - alpha) * e_prev
            + alpha * biased_target
            + self.config.homeostasis_pull * (homeo - e_prev)
        )

        if rumination_delta is not None:
            e_next = e_next + self.config.rumination_weight * rumination_delta

        e_next = torch.tanh(1.15 * e_next)
        return e_next, alpha

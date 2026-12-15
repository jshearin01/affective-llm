"""Appraisal module: maps base-model hidden states + self-telemetry to affective shifts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn


@dataclass
class SelfTelemetry:
    """Internal signals from the model's own previous generation (for rumination)."""

    mean_entropy: float = 0.0  # Mean next-token entropy (nats)
    max_entropy: float = 0.0  # Peak uncertainty spike
    repetition_ratio: float = 0.0  # Fraction of repeated 3-grams
    budget_truncated: float = 0.0  # 1.0 if <think> was forcibly cut short
    hedging_rate: float = 0.0  # Fraction of hesitation/stumble markers

    def to_tensor(self, device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
        return torch.tensor(
            [
                min(self.mean_entropy / 4.0, 1.5),
                min(self.max_entropy / 6.0, 1.5),
                self.repetition_ratio,
                self.budget_truncated,
                self.hedging_rate,
            ],
            device=device,
            dtype=dtype,
        )

    @classmethod
    def from_generation(
        cls,
        text: str,
        token_entropies: list[float] | None = None,
        budget_truncated: bool = False,
    ) -> "SelfTelemetry":
        words = text.lower().split()
        if len(words) >= 6:
            trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
            rep_ratio = 1.0 - (len(set(trigrams)) / max(len(trigrams), 1))
        else:
            rep_ratio = 0.0

        hedge_markers = {"wait", "um", "uh", "hold", "sorry", "actually", "no,", "err"}
        hedge_hits = sum(1 for w in words if w.strip(".,!?;:-") in hedge_markers)
        hedging_rate = min(hedge_hits / max(len(words), 1) * 5.0, 1.0)

        mean_ent = float(sum(token_entropies) / len(token_entropies)) if token_entropies else 0.0
        max_ent = float(max(token_entropies)) if token_entropies else 0.0
        return cls(
            mean_entropy=mean_ent,
            max_entropy=max_ent,
            repetition_ratio=rep_ratio,
            budget_truncated=1.0 if budget_truncated else 0.0,
            hedging_rate=hedging_rate,
        )


class AppraisalModule(nn.Module):
    """Reads intermediate Transformer hidden states to appraise language & token salience.

    Produces:
      1. appraisal_target: [B, state_dim] in [-1, 1] representing the emotional pull of the message
      2. token_salience: [B, seq_len] in [0, 1] indicating which tokens are emotionally triggering
      3. rumination_delta: [B, state_dim] self-appraisal shift from prior turn stumbles
    """

    def __init__(self, hidden_size: int, state_dim: int = 12, proj_dim: int = 256):
        super().__init__()
        self.hidden_size = hidden_size
        self.state_dim = state_dim

        self.token_norm = nn.LayerNorm(hidden_size)
        # Attention pooling weighted by affective salience
        self.salience_scorer = nn.Sequential(
            nn.Linear(hidden_size, proj_dim // 2),
            nn.SiLU(),
            nn.Linear(proj_dim // 2, 1),
        )
        # State-conditioned appraisal head: reads pooled message + current mood e_(t-1)
        self.msg_proj = nn.Sequential(
            nn.Linear(hidden_size, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.SiLU(),
        )
        self.appraisal_head = nn.Sequential(
            nn.Linear(proj_dim + state_dim, proj_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(proj_dim, state_dim),
            nn.Tanh(),
        )
        # Self-rumination head: maps 5D SelfTelemetry + e_prev -> delta e
        self.rumination_head = nn.Sequential(
            nn.Linear(5 + state_dim, 32),
            nn.SiLU(),
            nn.Linear(32, state_dim),
            nn.Tanh(),
        )
        # Mild prior: stumbling pushes arousal up, dominance & coherence down
        with torch.no_grad():
            self.rumination_head[-2].weight.mul_(0.15)
            self.rumination_head[-2].bias.zero_()

    def forward(
        self,
        hidden_states: torch.Tensor,
        e_prev: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        self_telemetry: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass on middle-layer hidden states.

        Args:
            hidden_states: [B, T, hidden_size]
            e_prev: [B, state_dim]
            attention_mask: optional [B, T] (1 for real tokens, 0 for padding)
            self_telemetry: optional [B, 5]

        Returns:
            (appraisal_target, token_salience, rumination_delta)
        """
        h = self.token_norm(hidden_states.to(self.token_norm.weight.dtype))
        salience_logits = self.salience_scorer(h).squeeze(-1)  # [B, T]

        if attention_mask is not None:
            mask = attention_mask.to(device=h.device, dtype=torch.bool)
            masked_logits = salience_logits.masked_fill(~mask, -1e4)
        else:
            masked_logits = salience_logits

        attn_weights = torch.softmax(masked_logits, dim=-1)  # [B, T]
        token_salience = torch.sigmoid(salience_logits)
        if attention_mask is not None:
            token_salience = token_salience * attention_mask.to(token_salience.dtype)

        pooled = torch.einsum("bt,btd->bd", attn_weights, h)  # [B, hidden_size]
        msg_feat = self.msg_proj(pooled)

        e_in = e_prev.to(device=msg_feat.device, dtype=msg_feat.dtype)
        if e_in.ndim == 1:
            e_in = e_in.unsqueeze(0).expand(msg_feat.shape[0], -1)

        appraisal_target = self.appraisal_head(torch.cat([msg_feat, e_in], dim=-1))

        if self_telemetry is None:
            rumination_delta = torch.zeros_like(appraisal_target)
        else:
            tel = self_telemetry.to(device=msg_feat.device, dtype=msg_feat.dtype)
            if tel.ndim == 1:
                tel = tel.unsqueeze(0).expand(msg_feat.shape[0], -1)
            rumination_delta = self.rumination_head(torch.cat([tel, e_in], dim=-1))
            # Gate rumination by actual stumble magnitude so clean turns don't drift
            stumble_mag = tel.abs().mean(dim=-1, keepdim=True).clamp(0.0, 1.0)
            rumination_delta = rumination_delta * stumble_mag

        return appraisal_target, token_salience, rumination_delta

    def init_from_probes(self, probe_directions: torch.Tensor) -> None:
        """Warm-start appraisal weights from Stage 0 linear emotion probes.

        Args:
            probe_directions: [interpretable_dim, hidden_size] unit vectors for (v, a, d, c)
        """
        with torch.no_grad():
            k = min(probe_directions.shape[0], self.state_dim)
            # Align first k rows of msg_proj with Stage 0 probe directions
            p = probe_directions[:k].to(
                device=self.msg_proj[0].weight.device,
                dtype=self.msg_proj[0].weight.dtype,
            )
            self.msg_proj[0].weight[:k].copy_(p)

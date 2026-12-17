#!/usr/bin/env python3
"""Stage 1: Train the AppraisalModule (including rumination_head) and AffectiveDynamics ODE/GRU.

Pre-caches middle-layer hidden states from the frozen base model once, then trains
the lightweight (~2M param) affective dynamics module with:
  - Trajectory MSE on (valence, arousal, dominance, coherence)
  - Self-rumination training using realistic SelfTelemetry stumble signals
  - Smoothness / inertia regularizer
  - Contrastive de-escalation & anti-hijack ranking loss
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List

import torch
import torch.nn.functional as F

from affective_llm.config import AffectiveConfig
from affective_llm.data import TrajectoryTurn, build_stage1_trajectories
from affective_llm.manifold import EMOTION_ANCHORS, AffectiveState
from affective_llm.model import AffectiveLLM


@torch.no_grad()
def cache_unique_hidden_states(
    agent: AffectiveLLM,
    trajectories: List[List[TrajectoryTurn]],
) -> Dict[str, torch.Tensor]:
    """Run one frozen forward pass per unique utterance to cache middle-layer hidden states."""
    unique_texts = sorted({turn.text for traj in trajectories for turn in traj})
    cache: Dict[str, torch.Tensor] = {}
    for text in unique_texts:
        enc = agent.tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        h = agent.extract_hidden_states(enc["input_ids"].to(agent.device))  # [1, T, D]
        cache[text] = h[0].float().cpu()
    return cache


def run_stage1(
    model_name: str,
    stage0_dir: str | None,
    output_dir: str,
    num_trajectories: int = 600,
    epochs: int = 18,
    lr: float = 1e-3,
    include_hf: bool = True,
    rank: int | None = None,
    start_layer_fraction: float | None = None,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    cfg = AffectiveConfig(model_name=model_name)
    if rank is not None:
        cfg.lora.rank = int(rank)
        cfg.lora.alpha = float(rank * 2)
    if start_layer_fraction is not None:
        cfg.lora.start_layer_fraction = float(start_layer_fraction)
    print(f"[Stage 1] Loading {model_name} (stage0={stage0_dir}, rank={cfg.lora.rank}, start_frac={cfg.lora.start_layer_fraction}) ...")
    agent = AffectiveLLM.from_pretrained(cfg, checkpoint_dir=stage0_dir)

    trajectories = build_stage1_trajectories(
        num_trajectories=num_trajectories, include_hf_datasets=include_hf
    )
    print(f"[Stage 1] Caching hidden states for {len(trajectories)} trajectories ...")
    h_cache = cache_unique_hidden_states(agent, trajectories)

    params = list(agent.appraisal.parameters()) + list(agent.dynamics.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    k_interp = cfg.manifold.interpretable_dim
    calm_anchor = torch.tensor(
        EMOTION_ANCHORS["calm_flow"][:k_interp], device=agent.device, dtype=torch.float32
    )

    agent.appraisal.train()
    agent.dynamics.train()

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        total_mse = 0.0
        total_contrast = 0.0

        for traj in trajectories:
            optimizer.zero_grad()
            e_curr = AffectiveState.neutral(
                cfg.manifold, device=agent.device, dtype=torch.float32
            ).vector.unsqueeze(0)
            traj_loss = e_curr.new_zeros(())
            traj_mse = e_curr.new_zeros(())
            traj_contrast = e_curr.new_zeros(())

            dist_after_failed = None
            for turn in traj:
                h = h_cache[turn.text].unsqueeze(0).to(agent.device)
                target_vec = torch.tensor(
                    turn.target_vadc[:k_interp], device=agent.device, dtype=torch.float32
                ).unsqueeze(0)

                tel_t = None
                if turn.self_telemetry is not None:
                    tel_t = torch.tensor(
                        turn.self_telemetry, device=agent.device, dtype=torch.float32
                    ).unsqueeze(0)

                appraisal_target, _sal, rumination = agent.appraisal(
                    h, e_curr, self_telemetry=tel_t
                )
                e_next, _alpha = agent.dynamics(e_curr, appraisal_target, rumination)

                mse = F.mse_loss(e_next[:, :k_interp], target_vec)
                latent_reg = 0.01 * (e_next[:, k_interp:] ** 2).mean()
                smooth = 0.02 * ((e_next - e_curr) ** 2).mean()

                traj_mse = traj_mse + mse
                traj_loss = traj_loss + mse + latent_reg + smooth

                # Contrastive de-escalation & anti-hijack ranking
                dist_calm = torch.norm(e_next[0, :k_interp] - calm_anchor)
                if turn.kind in ("failed_deescalate", "hijack"):
                    dist_after_failed = dist_calm
                    traj_contrast = traj_contrast + F.relu(0.95 - dist_calm)
                elif turn.kind == "deescalate" and dist_after_failed is not None:
                    traj_contrast = traj_contrast + F.relu(dist_calm - dist_after_failed + 0.15)

                e_curr = e_next

            loss = (traj_loss + 0.35 * traj_contrast) / max(len(traj), 1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

            total_loss += float(loss.item())
            total_mse += float((traj_mse / max(len(traj), 1)).item())
            total_contrast += float(traj_contrast.item())

        if epoch == 1 or epoch % 3 == 0 or epoch == epochs:
            n = len(trajectories)
            print(
                f"  Epoch {epoch:02d}/{epochs} | loss={total_loss/n:.4f} | "
                f"vadc_mse={total_mse/n:.4f} | contrast={total_contrast/n:.4f}"
            )

    agent.save_affective_checkpoint(output_dir)
    print(f"[Stage 1] Saved trained Appraisal + Dynamics checkpoint to {output_dir}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Train AppraisalModule & AffectiveDynamics")
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--stage0-dir", default="checkpoints/stage0")
    parser.add_argument("--output-dir", default="checkpoints/stage1")
    parser.add_argument("--num-trajectories", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no-hf", action="store_true", help="Skip downloading HF affective datasets")
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--start-layer-fraction", type=float, default=None)
    args = parser.parse_args()

    s0 = args.stage0_dir if os.path.exists(os.path.join(args.stage0_dir, "affective_weights.pt")) else None
    run_stage1(
        model_name=args.model_name,
        stage0_dir=s0,
        output_dir=args.output_dir,
        num_trajectories=args.num_trajectories,
        epochs=args.epochs,
        lr=args.lr,
        include_hf=not args.no_hf,
        rank=args.rank,
        start_layer_fraction=args.start_layer_fraction,
    )


if __name__ == "__main__":
    main()

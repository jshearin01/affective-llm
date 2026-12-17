#!/usr/bin/env python3
"""Stage 0: Extract linear emotion probes, semantic PCA subspaces, and reasoning-head masks.

Zero base-model weight updates. Runs in ~5-10 minutes on a Colab T4/L4 for Qwen/Qwen3-4B.
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List

import torch

from affective_llm.config import AffectiveConfig
from affective_llm.data import build_stage0_probing_corpus
from affective_llm.dynamic_lora import get_text_config, get_transformer_layers
from affective_llm.model import AffectiveLLM


@torch.no_grad()
def extract_mean_hidden_by_layer(
    agent: AffectiveLLM,
    texts: List[str],
) -> Dict[int, torch.Tensor]:
    """Collect mean-pooled hidden states at every transformer layer for a list of prompts."""
    agent.lora_controller.clear_state()
    agent.mechanisms.deactivate()

    num_layers = len(get_transformer_layers(agent.model))
    accum: Dict[int, List[torch.Tensor]] = {i: [] for i in range(num_layers)}

    for text in texts:
        enc = agent.tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        input_ids = enc["input_ids"].to(agent.device)
        out = agent.model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
        # out.hidden_states[1:] aligns with layers 0..num_layers-1
        for i in range(num_layers):
            h = out.hidden_states[i + 1][0].float().mean(dim=0).cpu()
            accum[i].append(h)

    return {i: torch.stack(vecs, dim=0) for i, vecs in accum.items()}


def compute_unit_probe(pos_vecs: torch.Tensor, neg_vecs: torch.Tensor) -> torch.Tensor:
    diff = pos_vecs.mean(dim=0) - neg_vecs.mean(dim=0)
    return diff / diff.norm().clamp(min=1e-6)


@torch.no_grad()
def estimate_reasoning_head_masks(
    agent: AffectiveLLM,
    reasoning_prompts: List[str],
    top_fraction: float = 0.25,
) -> Dict[int, torch.Tensor]:
    """Identify high-activation attention heads during multi-step reasoning prompts."""
    layers = get_transformer_layers(agent.model)
    num_layers = len(layers)
    num_heads = int(getattr(get_text_config(agent.model), "num_attention_heads"))

    a_start = int(num_layers * agent.config.mechanisms.attn_start_fraction)
    a_end = max(a_start + 1, int(num_layers * agent.config.mechanisms.attn_end_fraction))

    head_energy: Dict[int, torch.Tensor] = {
        idx: torch.zeros(num_heads, dtype=torch.float32) for idx in range(a_start, a_end)
    }
    handles = []

    def make_energy_hook(layer_idx: int):
        def pre_hook(_module, inputs):
            x = inputs[0]  # [B, T, num_heads * head_dim]
            if x.ndim == 3 and x.shape[-1] % num_heads == 0:
                hd = x.shape[-1] // num_heads
                per_head = x.float().view(x.shape[0], x.shape[1], num_heads, hd).norm(dim=-1).mean(dim=(0, 1))
                head_energy[layer_idx] += per_head.cpu()
            return inputs

        return pre_hook

    for idx in range(a_start, a_end):
        attn = getattr(layers[idx], "self_attn", None)
        if attn is not None and hasattr(attn, "o_proj"):
            handles.append(attn.o_proj.register_forward_pre_hook(make_energy_hook(idx)))

    agent.lora_controller.clear_state()
    agent.mechanisms.deactivate()
    for prompt in reasoning_prompts:
        enc = agent.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
        agent.model(input_ids=enc["input_ids"].to(agent.device), use_cache=False)

    for h in handles:
        h.remove()

    n_select = max(1, int(round(num_heads * top_fraction)))
    masks: Dict[int, torch.Tensor] = {}
    for idx, scores in head_energy.items():
        top_ids = torch.topk(scores, k=n_select).indices
        mask = torch.zeros(num_heads, dtype=torch.float32)
        mask[top_ids] = 1.0
        masks[idx] = mask
    return masks


def run_stage0(
    model_name: str,
    output_dir: str,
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
    print(f"[Stage 0] Loading {model_name} (rank={cfg.lora.rank}, start_frac={cfg.lora.start_layer_fraction}) ...")
    agent = AffectiveLLM.from_pretrained(cfg)
    corpus = build_stage0_probing_corpus()

    print("[Stage 0] Extracting contrastive activations across all 8 psychological axes ...")
    v_pos = extract_mean_hidden_by_layer(agent, corpus["valence_pos"])
    v_neg = extract_mean_hidden_by_layer(agent, corpus["valence_neg"])
    a_hi = extract_mean_hidden_by_layer(agent, corpus["arousal_high"])
    a_lo = extract_mean_hidden_by_layer(agent, corpus["arousal_low"])
    d_hi = extract_mean_hidden_by_layer(agent, corpus["dominance_high"])
    d_lo = extract_mean_hidden_by_layer(agent, corpus["dominance_low"])
    s_hi = extract_mean_hidden_by_layer(agent, corpus["social_trust_high"])
    s_lo = extract_mean_hidden_by_layer(agent, corpus["social_trust_low"])
    n_hi = extract_mean_hidden_by_layer(agent, corpus["novelty_high"])
    n_lo = extract_mean_hidden_by_layer(agent, corpus["novelty_low"])
    t_fut = extract_mean_hidden_by_layer(agent, corpus["temporal_future"])
    t_past = extract_mean_hidden_by_layer(agent, corpus["temporal_past"])
    p_hi = extract_mean_hidden_by_layer(agent, corpus["self_efficacy_high"])
    p_lo = extract_mean_hidden_by_layer(agent, corpus["self_efficacy_low"])
    r_vecs = extract_mean_hidden_by_layer(agent, corpus["reasoning_tasks"])

    aff_layer = agent.appraisal_layer_idx - 1
    probes = torch.stack(
        [
            compute_unit_probe(v_pos[aff_layer], v_neg[aff_layer]),
            compute_unit_probe(a_hi[aff_layer], a_lo[aff_layer]),
            compute_unit_probe(d_hi[aff_layer], d_lo[aff_layer]),
            compute_unit_probe(r_vecs[aff_layer], d_lo[aff_layer]),
            compute_unit_probe(s_hi[aff_layer], s_lo[aff_layer]),
            compute_unit_probe(n_hi[aff_layer], n_lo[aff_layer]),
            compute_unit_probe(t_fut[aff_layer], t_past[aff_layer]),
            compute_unit_probe(p_hi[aff_layer], p_lo[aff_layer]),
        ],
        dim=0,
    )  # [8, D]

    print("[Stage 0] Computing top-K semantic PCA subspaces for safe latent jumps ...")
    num_layers = len(get_transformer_layers(agent.model))
    j_start = int(num_layers * cfg.mechanisms.jitter_start_fraction)
    j_end = max(j_start + 1, int(num_layers * cfg.mechanisms.jitter_end_fraction))

    semantic_subspaces: Dict[int, torch.Tensor] = {}
    for layer_idx in range(j_start, j_end):
        all_h = torch.cat(
            [
                v_pos[layer_idx], v_neg[layer_idx],
                a_hi[layer_idx], a_lo[layer_idx],
                d_hi[layer_idx], d_lo[layer_idx],
                s_hi[layer_idx], s_lo[layer_idx],
                n_hi[layer_idx], n_lo[layer_idx],
                t_fut[layer_idx], t_past[layer_idx],
                p_hi[layer_idx], p_lo[layer_idx],
                r_vecs[layer_idx],
            ],
            dim=0,
        )  # [N, D]
        centered = all_h - all_h.mean(dim=0, keepdim=True)
        k = min(cfg.mechanisms.subspace_dim, centered.shape[0] - 1, centered.shape[1])
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        semantic_subspaces[layer_idx] = vh[:k].T.contiguous()  # [D, K]

    print("[Stage 0] Profiling reasoning heads for overwhelm dampening ...")
    head_masks = estimate_reasoning_head_masks(
        agent, corpus["reasoning_tasks"], top_fraction=cfg.mechanisms.dampen_fraction_of_heads
    )

    # Warm-start appraisal & mechanisms and save initial affective checkpoint
    agent.appraisal.init_from_probes(probes)
    agent.mechanisms.set_subspace_bases(semantic_subspaces)
    agent.mechanisms.set_reasoning_head_masks(head_masks)
    agent.save_affective_checkpoint(output_dir)

    probe_path = os.path.join(output_dir, "stage0_probes.pt")
    torch.save(
        {
            "probes_vadc": probes,
            "appraisal_layer_idx": agent.appraisal_layer_idx,
            "semantic_subspaces": semantic_subspaces,
            "reasoning_head_masks": head_masks,
        },
        probe_path,
    )
    print(f"[Stage 0] Done! Saved probes and initialized checkpoint to {output_dir}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0: Representation probing & subspace discovery")
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--output-dir", default="checkpoints/stage0")
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--start-layer-fraction", type=float, default=None)
    args = parser.parse_args()
    run_stage0(
        args.model_name,
        args.output_dir,
        rank=args.rank,
        start_layer_fraction=args.start_layer_fraction,
    )


if __name__ == "__main__":
    main()

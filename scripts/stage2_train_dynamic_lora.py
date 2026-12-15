#!/usr/bin/env python3
"""Stage 2: Train Dynamic Basis-LoRA adapters and AffectiveHyperRouter.

Learns continuous weight modulation Delta W(e_t) conditioned on emotional state e_t
over 4 domains (GSM8K/arithmetic, logic, distractor reading comprehension, open chat) using:
  - Causal LM loss on response tokens only
  - LoRA basis orthogonality regularization (keeps the 6 bases distinct)
  - Auxiliary state-consistency loss via the frozen Stage 1 AppraisalModule
    (ensures internal response representations actually align with target e_t)
"""

from __future__ import annotations

import argparse
import os
import random

import torch
import torch.nn.functional as F

from affective_llm.config import AffectiveConfig, resolve_hardware_settings
from affective_llm.data import Stage2Example, build_stage2_dataset
from affective_llm.model import AffectiveLLM


def encode_sft_example(
    agent: AffectiveLLM,
    ex: Stage2Example,
    max_length: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Tokenize (prompt, target_response), mask prompt labels with -100, and return prompt length."""
    prompt_text = agent._format_conversation(
        [{"role": "system", "content": agent.system_prompt}] + ex.messages
    )
    eos = agent.tokenizer.eos_token or ""
    full_text = prompt_text + ex.target_response + eos

    prompt_ids = agent.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = agent.tokenizer(
        full_text, add_special_tokens=False, truncation=True, max_length=max_length
    )["input_ids"]

    input_ids = torch.tensor(full_ids, dtype=torch.long)
    labels = input_ids.clone()
    mask_len = min(len(prompt_ids), len(full_ids))
    labels[:mask_len] = -100
    return input_ids, labels, mask_len


def compute_state_consistency_loss(
    agent: AffectiveLLM,
    hidden_states_tuple: tuple[torch.Tensor, ...],
    prompt_len: int,
    target_e_vec: torch.Tensor,
) -> torch.Tensor:
    """Measure how well the LoRA-modulated final-layer hidden states align with target e_t
    under the frozen Stage 1 AppraisalModule.
    """
    # Use upper-layer hidden states (affected by the upper-half Dynamic LoRA layers!)
    h_resp = hidden_states_tuple[-1][:, prompt_len:, :]  # [1, T_resp, D]
    if h_resp.shape[1] == 0:
        return target_e_vec.new_zeros(())
    pred_target, _sal, _rum = agent.appraisal(
        hidden_states=h_resp,
        e_prev=target_e_vec.unsqueeze(0),
    )
    k = agent.config.manifold.interpretable_dim
    return F.mse_loss(pred_target[0, :k], target_e_vec[:k])


def run_stage2(
    model_name: str,
    stage1_dir: str | None,
    output_dir: str,
    num_examples: int = 1440,
    epochs: int = 3,
    lr: float = 2e-4,
    max_length: int = 512,
    state_consistency_weight: float = 0.15,
    include_hf_gsm8k: bool = True,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    cfg = AffectiveConfig(model_name=model_name)
    hw = resolve_hardware_settings(cfg)
    print(f"[Stage 2] Hardware tier: {hw}")

    agent = AffectiveLLM.from_pretrained(cfg, checkpoint_dir=stage1_dir)
    if hw["gradient_checkpointing"] and hasattr(agent.model, "gradient_checkpointing_enable"):
        agent.model.gradient_checkpointing_enable()
        if hasattr(agent.model, "enable_input_require_grads"):
            agent.model.enable_input_require_grads()

    # Freeze Stage 1 appraisal head so it acts as a fixed critic for state-consistency loss
    for p in agent.appraisal.parameters():
        p.requires_grad_(False)
    agent.appraisal.eval()

    # Keep forward-pass stochastic noise hooks off during supervised LoRA training
    agent.mechanisms.deactivate()

    examples = build_stage2_dataset(
        num_examples=num_examples, include_hf_gsm8k=include_hf_gsm8k
    )
    trainable = agent.lora_controller.trainable_parameters()
    n_trainable = sum(p.numel() for p in trainable)
    print(
        f"[Stage 2] Training {n_trainable:,} Dynamic LoRA ({cfg.lora.num_bases} bases) + HyperRouter params "
        f"on {len(examples)} 18-state examples ..."
    )

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
    grad_accum = hw["grad_accum"]
    k_interp = cfg.manifold.interpretable_dim

    agent.model.train()
    agent.lora_controller.router.train()

    for epoch in range(1, epochs + 1):
        rng = random.Random(100 + epoch)
        rng.shuffle(examples)
        optimizer.zero_grad()

        running_lm = 0.0
        running_orth = 0.0
        running_cons = 0.0
        used_steps = 0

        for step, ex in enumerate(examples, start=1):
            input_ids, labels, prompt_len = encode_sft_example(agent, ex, max_length=max_length)
            if not (labels != -100).any():
                continue
            used_steps += 1
            input_ids = input_ids.unsqueeze(0).to(agent.device)
            labels = labels.unsqueeze(0).to(agent.device)

            e_vec = torch.zeros(cfg.manifold.state_dim, device=agent.device, dtype=torch.float32)
            e_vec[:k_interp] = torch.tensor(
                ex.state_vadc[:k_interp], device=agent.device, dtype=torch.float32
            )

            agent.lora_controller.apply_state(e_vec)

            need_hidden = state_consistency_weight > 0.0
            out = agent.model(
                input_ids=input_ids,
                labels=labels,
                output_hidden_states=need_hidden,
                use_cache=False,
            )
            lm_loss = out.loss
            orth_loss = agent.lora_controller.orthogonality_loss()
            cons_loss = (
                compute_state_consistency_loss(agent, out.hidden_states, prompt_len, e_vec)
                if need_hidden
                else lm_loss.new_zeros(())
            )

            loss = (
                lm_loss
                + cfg.lora.orthogonality_loss_weight * orth_loss
                + state_consistency_weight * cons_loss
            ) / grad_accum
            loss.backward()

            running_lm += float(lm_loss.item())
            running_orth += float(orth_loss.item())
            running_cons += float(cons_loss.item())

            if used_steps % grad_accum == 0 or step == len(examples):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad()

            if used_steps % 80 == 0 or step == len(examples):
                denom = max(used_steps, 1)
                print(
                    f"  Epoch {epoch}/{epochs} | Step {step:04d}/{len(examples)} | "
                    f"lm={running_lm/denom:.4f} | orth={running_orth/denom:.4f} | "
                    f"state_cons={running_cons/denom:.4f}"
                )

        agent.save_affective_checkpoint(output_dir)
        print(f"[Stage 2] Saved epoch {epoch}/{epochs} checkpoint to {output_dir}", flush=True)

    print(f"[Stage 2] Finished training! Final AffectiveLLM checkpoint in {output_dir}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Train Dynamic Basis-LoRA & HyperRouter")
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--stage1-dir", default="checkpoints/stage1")
    parser.add_argument("--output-dir", default="checkpoints/stage2")
    parser.add_argument("--num-examples", type=int, default=960)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--state-consistency-weight", type=float, default=0.15)
    parser.add_argument("--no-hf", action="store_true", help="Skip downloading GSM8K from HF")
    args = parser.parse_args()

    s1 = args.stage1_dir if os.path.exists(os.path.join(args.stage1_dir, "affective_weights.pt")) else None
    run_stage2(
        model_name=args.model_name,
        stage1_dir=s1,
        output_dir=args.output_dir,
        num_examples=args.num_examples,
        epochs=args.epochs,
        lr=args.lr,
        max_length=args.max_length,
        state_consistency_weight=args.state_consistency_weight,
        include_hf_gsm8k=not args.no_hf,
    )


if __name__ == "__main__":
    main()

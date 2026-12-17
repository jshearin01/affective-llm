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
from typing import Dict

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
    msgs = (
        ex.messages
        if (ex.messages and ex.messages[0].get("role") == "system")
        else [{"role": "system", "content": agent.system_prompt}] + ex.messages
    )
    prompt_text = agent._format_conversation(msgs)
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


def compute_base_kl_loss(
    lora_logits: torch.Tensor,
    base_resp_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.5,
) -> torch.Tensor:
    """Token-level forward KL(p_base || p_lora) on response tokens (labels != -100).

    Anchors the Dynamic LoRA distribution to the frozen base model so the 12 bases learn
    domain-invariant emotional steering without overwriting base fluency or world knowledge.
    """
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    if not mask.any():
        return lora_logits.new_zeros((), dtype=torch.float32)

    # Mask BEFORE casting to fp32 to avoid allocating full-sequence [1, T, V] fp32 tensors
    l_tok = (
        lora_logits.float() / temperature
        if lora_logits.ndim == 2
        else lora_logits[:, :-1, :][mask].float() / temperature
    )
    b_tok = (
        base_resp_logits.float() / temperature
        if base_resp_logits.ndim == 2
        else base_resp_logits[:, :-1, :][mask].float() / temperature
    )
    log_p_lora = F.log_softmax(l_tok, dim=-1)
    p_base = F.softmax(b_tok, dim=-1)
    kl = F.kl_div(log_p_lora, p_base, reduction="batchmean") * (temperature**2)
    return kl


def run_stage2(
    model_name: str,
    stage1_dir: str | None,
    output_dir: str,
    num_examples: int = 900,
    epochs: int = 2,
    lr: float = 1.5e-4,
    max_length: int = 512,
    state_consistency_weight: float = 0.15,
    kl_weight: float = 0.12,
    neutral_kl_multiplier: float = 2.0,
    reinit_lora: bool = False,
    include_hf_gsm8k: bool = True,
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
    hw = resolve_hardware_settings(cfg)
    print(f"[Stage 2 v0.3] Hardware tier: {hw}", flush=True)

    agent = AffectiveLLM.from_pretrained(cfg, checkpoint_dir=stage1_dir)
    if reinit_lora:
        print("[Stage 2 v0.3] Re-initializing Dynamic LoRA bases & HyperRouter (keeping frozen Stage 0/1 Appraisal & Dynamics)", flush=True)
        for mods in agent.lora_controller.modules_by_layer.values():
            for mod in mods:
                mod.reset_parameters()
        for p in agent.lora_controller.router.parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, std=0.02)
            else:
                torch.nn.init.zeros_(p)

    from affective_llm.dynamic_lora import get_transformer_layers

    grad_boundary_handle = None
    if hw["gradient_checkpointing"] and hasattr(agent.model, "gradient_checkpointing_enable"):
        try:
            agent.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            agent.model.gradient_checkpointing_enable()
        # Only enable autograd starting at the FIRST LoRA-hooked layer so all frozen lower
        # layers skip backward computation and checkpoint activation storage (~2.5x faster, ~3GB less VRAM).
        hooked_layers = sorted(agent.lora_controller.modules_by_layer.keys())
        if hooked_layers:
            first_hooked = hooked_layers[0]
            layers = get_transformer_layers(agent.model)
            print(
                f"[Stage 2 v0.3] Upper-layer grad boundary at layer {first_hooked}/{len(layers)} "
                f"(skipping backward through frozen layers 0..{first_hooked - 1})",
                flush=True,
            )

            def _enable_grad_hook(_mod, args):
                if args and torch.is_tensor(args[0]) and not args[0].requires_grad:
                    return (args[0].detach().requires_grad_(True),) + args[1:]
                return args

            grad_boundary_handle = layers[first_hooked].register_forward_pre_hook(_enable_grad_hook)
        elif hasattr(agent.model, "enable_input_require_grads"):
            agent.model.enable_input_require_grads()

    # Freeze Stage 1 appraisal & dynamics so they act as a fixed critic
    for p in agent.appraisal.parameters():
        p.requires_grad_(False)
    for p in agent.dynamics.parameters():
        p.requires_grad_(False)
    agent.appraisal.eval()

    # Keep forward-pass stochastic noise hooks off during supervised LoRA training
    agent.mechanisms.deactivate()

    examples = build_stage2_dataset(
        num_examples=num_examples, include_hf_gsm8k=include_hf_gsm8k
    )
    domain_counts: Dict[str, int] = {}
    for ex in examples:
        domain_counts[ex.category] = domain_counts.get(ex.category, 0) + 1
    print(f"[Stage 2 v0.3] 6-domain distribution ({len(examples)} examples): {domain_counts}", flush=True)

    from affective_llm.config import build_scaled_optimizer

    use_bf16_params = hw["dtype"] == torch.bfloat16 and hw["device"] == "cuda"
    trainable = agent.lora_controller.trainable_parameters()
    for p in trainable:
        if use_bf16_params:
            p.data = p.data.to(torch.bfloat16)
        elif p.dtype == torch.float16:
            p.data = p.data.float()
        p.requires_grad_(True)
    # Keep tiny HyperRouter in fp32 for stable routing logits
    for p in agent.lora_controller.router.parameters():
        p.data = p.data.float()
    n_trainable = sum(p.numel() for p in trainable)
    print(
        f"[Stage 2 v0.3] Training {n_trainable:,} Dynamic LoRA ({cfg.lora.num_bases} bases, "
        f"{'bf16' if use_bf16_params else 'fp32'}) + HyperRouter params "
        f"| kl_weight={kl_weight} (neutral x{neutral_kl_multiplier}) | state_cons={state_consistency_weight}",
        flush=True,
    )

    optimizer = build_scaled_optimizer(trainable, lr=lr, weight_decay=1e-2)
    grad_accum = hw["grad_accum"]
    total_opt_steps = max(1, (len(examples) * epochs) // grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=lr * 0.1)
    k_interp = cfg.manifold.interpretable_dim

    # Prefer direct transformer-body + response-token-only lm_head evaluation to avoid
    # allocating full-sequence [1, T, vocab_size] logits over masked prompt tokens (~1-1.5GB saved on 27B).
    backbone = getattr(agent.model, "model", None)
    lm_head = getattr(agent.model, "lm_head", None)
    use_response_only_lm_head = backbone is not None and lm_head is not None

    agent.model.train()
    agent.lora_controller.router.train()

    try:
      for epoch in range(1, epochs + 1):
        rng = random.Random(100 + epoch)
        rng.shuffle(examples)
        optimizer.zero_grad()

        running_lm = 0.0
        running_orth = 0.0
        running_cons = 0.0
        running_kl = 0.0
        used_steps = 0

        for step, ex in enumerate(examples, start=1):
            input_ids, labels, prompt_len = encode_sft_example(agent, ex, max_length=max_length)
            if not (labels != -100).any():
                continue
            used_steps += 1
            input_ids = input_ids.unsqueeze(0).to(agent.device)
            labels = labels.unsqueeze(0).to(agent.device)
            resp_mask = labels[:, 1:] != -100
            if not resp_mask.any():
                continue
            target_toks = labels[:, 1:][resp_mask]

            # Frozen base reference logits for KL anchor (response tokens only)
            base_resp_logits = None
            if kl_weight > 0.0:
                agent.lora_controller.clear_state()
                with torch.no_grad():
                    if use_response_only_lm_head:
                        h_base = backbone(input_ids=input_ids, use_cache=False).last_hidden_state
                        base_resp_logits = lm_head(h_base[:, :-1, :][resp_mask]).detach()
                        del h_base
                    else:
                        base_out = agent.model(input_ids=input_ids, use_cache=False)
                        base_resp_logits = base_out.logits[:, :-1, :][resp_mask].detach()
                        del base_out

            e_vec = torch.zeros(cfg.manifold.state_dim, device=agent.device, dtype=torch.float32)
            e_vec[:k_interp] = torch.tensor(
                ex.state_vadc[:k_interp], device=agent.device, dtype=torch.float32
            )

            agent.lora_controller.apply_state(e_vec)

            if use_response_only_lm_head:
                h_final = backbone(input_ids=input_ids, use_cache=False).last_hidden_state
                lora_resp_logits = lm_head(h_final[:, :-1, :][resp_mask])
                lm_loss = F.cross_entropy(lora_resp_logits.float(), target_toks)
                logits_for_kl = lora_resp_logits
            else:
                out = agent.model(
                    input_ids=input_ids,
                    labels=labels,
                    output_hidden_states=state_consistency_weight > 0.0,
                    use_cache=False,
                )
                lm_loss = out.loss
                h_final = out.hidden_states[-1] if state_consistency_weight > 0.0 else None
                logits_for_kl = out.logits

            orth_loss = agent.lora_controller.orthogonality_loss()
            if state_consistency_weight > 0.0 and h_final is not None:
                cons_loss = compute_state_consistency_loss(agent, (h_final,), prompt_len, e_vec)
            else:
                cons_loss = lm_loss.new_zeros(())
            if base_resp_logits is not None:
                kl_loss = compute_base_kl_loss(logits_for_kl, base_resp_logits, labels)
                eff_kl_w = kl_weight * (neutral_kl_multiplier if ex.state_name in ("neutral", "calm_flow") else 1.0)
            else:
                kl_loss = lm_loss.new_zeros(())
                eff_kl_w = 0.0

            loss = (
                lm_loss
                + cfg.lora.orthogonality_loss_weight * orth_loss
                + state_consistency_weight * cons_loss
                + eff_kl_w * kl_loss
            ) / grad_accum
            loss.backward()
            del h_final, logits_for_kl, base_resp_logits, loss

            running_lm += float(lm_loss.item())
            running_orth += float(orth_loss.item())
            running_cons += float(cons_loss.item())
            running_kl += float(kl_loss.item())

            if used_steps % grad_accum == 0 or step == len(examples):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if used_steps % 90 == 0 or step == len(examples):
                denom = max(used_steps, 1)
                print(
                    f"  Epoch {epoch}/{epochs} | Step {step:04d}/{len(examples)} | "
                    f"lm={running_lm/denom:.4f} | kl={running_kl/denom:.4f} | "
                    f"orth={running_orth/denom:.4f} | state_cons={running_cons/denom:.4f}",
                    flush=True,
                )

        agent.save_affective_checkpoint(output_dir)
        print(f"[Stage 2 v0.3] Saved epoch {epoch}/{epochs} checkpoint to {output_dir}", flush=True)
    finally:
        if grad_boundary_handle is not None:
            grad_boundary_handle.remove()

    print(f"[Stage 2 v0.3] Finished training! Final AffectiveLLM checkpoint in {output_dir}", flush=True)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 v0.3: Train Multi-Domain KL-Anchored Dynamic Basis-LoRA")
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--stage1-dir", default="checkpoints/stage1")
    parser.add_argument("--output-dir", default="checkpoints/stage2")
    parser.add_argument("--num-examples", type=int, default=900)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--state-consistency-weight", type=float, default=0.15)
    parser.add_argument("--kl-weight", type=float, default=0.12)
    parser.add_argument("--neutral-kl-multiplier", type=float, default=2.0)
    parser.add_argument("--reinit-lora", action="store_true", help="Reset LoRA weights while preserving Stage 0/1 Appraisal & Dynamics")
    parser.add_argument("--no-hf", action="store_true", help="Skip downloading GSM8K from HF")
    parser.add_argument("--rank", type=int, default=None, help="Override Dynamic LoRA rank (e.g. 6 for 27B)")
    parser.add_argument("--start-layer-fraction", type=float, default=None, help="Override start layer fraction (e.g. 0.60 for 27B)")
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
        kl_weight=args.kl_weight,
        neutral_kl_multiplier=args.neutral_kl_multiplier,
        reinit_lora=args.reinit_lora,
        include_hf_gsm8k=not args.no_hf,
        rank=args.rank,
        start_layer_fraction=args.start_layer_fraction,
    )


if __name__ == "__main__":
    main()

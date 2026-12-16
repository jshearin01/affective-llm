#!/usr/bin/env python3
"""Stage 2b: Train Affective Social Decision Models (Variant A Unified & Variant B Layered).

Warm-starts from the v0.3 checkpoint (local path or Hugging Face `jshearin01/affective-qwen3-4b-lg-fwt`)
and trains both checkpoint strategies head-to-head so we can compare them directly:

  - Variant A (`unified` -> `<out>/v04_unified/`):
      Continues training the existing 12-basis Dynamic LoRA + HyperRouter + decision temperatures
      with tree-factorized listwise loss + base KL anchor + orthogonality + 20% social chat replay.
  - Variant B (`layered` -> `<out>/v03_decision_adapter.pt` + `<out>/v03_layered/`):
      Freezes 100% of v0.3 weights (guaranteeing zero chat regression) and trains a dedicated
      emotion-routed Decision Basis-LoRA layered on top that activates ONLY during `decide()`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn.functional as F

from affective_llm.config import AffectiveConfig
from affective_llm.decision import format_decision_prompt, tree_listwise_loss
from affective_llm.decision_data import DecisionTrainingExample, build_social_decision_dataset
from affective_llm.native_arch import AffectiveLimbicState, AffectiveQwen3ForCausalLM

DEFAULT_HF_REPO = "jshearin01/affective-qwen3-4b-lg-fwt"
DEFAULT_HF_WEIGHTS = "affective_weights_v03_fp16.pt"


def resolve_v03_checkpoint(checkpoint_arg: Optional[str]) -> Optional[str]:
    """Resolve local checkpoint path or download `affective_weights_v03_fp16.pt` from HF Hub."""
    if not checkpoint_arg:
        return None
    if os.path.exists(checkpoint_arg):
        return checkpoint_arg
    # Treat as HF repo id (e.g. "jshearin01/affective-qwen3-4b-lg-fwt")
    from huggingface_hub import hf_hub_download

    repo_id = checkpoint_arg
    filename = DEFAULT_HF_WEIGHTS
    if ":" in checkpoint_arg:
        repo_id, filename = checkpoint_arg.split(":", 1)
    print(f"[Stage 2b] Downloading {filename} from Hugging Face repo '{repo_id}'...", flush=True)
    return hf_hub_download(repo_id=repo_id, filename=filename)


def _state_from_8d(
    model: AffectiveQwen3ForCausalLM,
    coords_8d: tuple[float, ...],
) -> AffectiveLimbicState:
    st = AffectiveLimbicState.init_neutral(
        1, model.config, model.hidden_size, model.mem_dim, model.device
    )
    d = model.config.manifold.state_dim
    vec = list(coords_8d) + [0.0] * max(0, d - len(coords_8d))
    st.e_t[0] = torch.tensor(vec[:d], device=model.device, dtype=torch.float32)
    return st


def _compute_decision_kl_anchor(
    mod_logits: torch.Tensor,
    base_logits: torch.Tensor,
    temperature: float = 1.5,
) -> torch.Tensor:
    """Forward KL(p_base || p_mod) on the final readout position to anchor general LLM calibration."""
    m = mod_logits[:, -1, :].float() / temperature
    b = base_logits[:, -1, :].float() / temperature
    log_p_m = F.log_softmax(m, dim=-1)
    p_b = F.softmax(b, dim=-1)
    return F.kl_div(log_p_m, p_b, reduction="batchmean") * (temperature**2)


def _load_chat_replay_examples(seed: int = 123) -> List[Dict[str, Any]]:
    try:
        from scripts.train_social_lora_and_eval import build_social_stage2_dataset

        return build_social_stage2_dataset(seed=seed)
    except Exception:
        return []


def _chat_replay_step(
    model: AffectiveQwen3ForCausalLM,
    chat_ex: Dict[str, Any],
    max_length: int = 384,
) -> torch.Tensor:
    """Single causal-LM replay step on response tokens to preserve social chat voice in Variant A."""
    st = _state_from_8d(model, tuple(chat_ex["coords"]))
    prompt = model._format_messages(chat_ex["messages"], enable_thinking=True)
    eos = model.tokenizer.eos_token or ""
    target_txt = chat_ex.get("target") or chat_ex.get("target_response", "")
    full_text = prompt + target_txt + eos

    p_ids = model._tokenize_batch([prompt], max_length=max_length, pad_left=False)[0]
    f_ids, f_mask = model._tokenize_batch([full_text], max_length=max_length, pad_left=False)
    labels = f_ids.clone()
    prompt_len = min(p_ids.shape[1], f_ids.shape[1])
    labels[:, :prompt_len] = -100
    if (labels[:, 1:] != -100).sum().item() == 0:
        return torch.tensor(0.0, device=model.device, dtype=torch.float32)

    out = model.forward(
        input_ids=f_ids,
        attention_mask=f_mask,
        affective_state=st,
        update_limbic_state=False,
        use_cache=False,
        decision_mode=False,
        enable_readout_jump=False,
    )
    shift_logits = out.logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    return F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )


def train_variant(
    model: AffectiveQwen3ForCausalLM,
    variant: str,
    examples: List[DecisionTrainingExample],
    output_dir: str,
    epochs: int = 2,
    lr: float = 1.5e-4,
    kl_weight: float = 0.08,
    neutral_kl_multiplier: float = 2.0,
    orth_weight: float = 0.04,
    chat_replay_ratio: float = 0.20,
    chat_replay_weight: float = 0.25,
    grad_accum: int = 8,
    max_length: int = 768,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train either Variant A ('unified') or Variant B ('layered') via tree-listwise loss."""
    assert variant in ("unified", "layered")
    rng = random.Random(seed)

    # Freeze everything first, then unfreeze strictly the target parameter group
    for p in model.parameters():
        p.requires_grad_(False)

    if variant == "layered":
        if not model.decision_adapter_active:
            model.enable_decision_adapter()
        trainable = model.decision_adapter_parameters()
        decision_only_orth = True
    else:
        trainable = model.unified_lora_parameters()
        decision_only_orth = False

    # Keep trainable QLoRA adapter params in fp32 for stable AdamW updates on T4/fp16 GPUs
    for p in trainable:
        if p.dtype == torch.float16:
            p.data = p.data.float()
        p.requires_grad_(True)
    for mod_list in model.bilinear_modules.values():
        for mod in mod_list:
            mod.invalidate_cache()

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    chat_pool = _load_chat_replay_examples(seed=seed) if (variant == "unified" and chat_replay_ratio > 0) else []

    model.train()
    # Keep frozen base model dropout off; adapters handle their own dropout
    model.base_model.eval()
    for mod_list in model.bilinear_modules.values():
        for mod in mod_list:
            mod.train()

    history: List[Dict[str, float]] = []
    t_start = time.time()
    n_params = sum(p.numel() for p in trainable)
    print(
        f"[Stage 2b:{variant}] Training {n_params:,} fp32 params across {len(examples)} examples x {epochs} epochs...",
        flush=True,
    )

    for epoch in range(epochs):
        order = list(examples)
        rng.shuffle(order)
        ep_dec_loss = 0.0
        ep_kl_loss = 0.0
        ep_orth_loss = 0.0
        ep_chat_loss = 0.0
        chat_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step, ex in enumerate(order, start=1):
            st = _state_from_8d(model, ex.state_vector)
            prompt = format_decision_prompt(
                state_context=ex.context,
                question=ex.question,
                include_trigger_in_context=False,
                answer_prefix=model.config.decision.answer_prefix,
            )

            # Note: disable stochastic readout jump & confidence_scale during training so
            # LoRA learns clean directional preferences while mechanistic overconfidence/self-doubt
            # remain intact at inference time.
            cand_lp, prefill_logits, _, _ = model.score_decision_candidates(
                prompts=[prompt],
                affective_state=st,
                num_options=len(ex.question.candidate_labels),
                question_type=ex.question.type,
                enable_readout_jump=False,
                apply_confidence_scale=False,
                apply_learned_temperature=True,
                max_length=max_length,
            )

            if ex.track == "objective":
                assert ex.target_index is not None
                target_t = torch.tensor([ex.target_index], device=cand_lp.device, dtype=torch.long)
            else:
                assert ex.target_probs is not None
                target_t = torch.tensor([ex.target_probs], device=cand_lp.device, dtype=torch.float32)

            loss_dec = tree_listwise_loss(cand_lp, target_t)

            # Base-model KL anchor (2x stronger on neutral to keep neutral calibration crisp)
            loss_kl = torch.tensor(0.0, device=cand_lp.device, dtype=torch.float32)
            if kl_weight > 0:
                with torch.no_grad():
                    p_ids, p_mask = model._tokenize_batch([prompt], max_length=max_length, pad_left=True)
                    p_pos = (p_mask.long().cumsum(dim=-1) - 1).masked_fill(p_mask == 0, 0)
                    base_out = model.forward(
                        input_ids=p_ids,
                        attention_mask=p_mask,
                        position_ids=p_pos,
                        affective_state=st,
                        use_cache=False,
                        skip_affective_modulation=True,
                    )
                kl_mult = neutral_kl_multiplier if ex.state_name == "neutral" else 1.0
                loss_kl = _compute_decision_kl_anchor(prefill_logits, base_out.logits) * (kl_weight * kl_mult)

            loss_orth = model.orthogonality_loss(decision_only=decision_only_orth) * orth_weight
            total_loss = loss_dec + loss_kl + loss_orth

            # Optional social chat replay for Variant A (unified)
            if chat_pool and rng.random() < chat_replay_ratio:
                chat_ex = rng.choice(chat_pool)
                c_loss = _chat_replay_step(model, chat_ex, max_length=min(max_length, 384))
                total_loss = total_loss + chat_replay_weight * c_loss
                ep_chat_loss += float(c_loss.item())
                chat_steps += 1

            (total_loss / float(grad_accum)).backward()

            ep_dec_loss += float(loss_dec.item())
            ep_kl_loss += float(loss_kl.item())
            ep_orth_loss += float(loss_orth.item())

            if step % grad_accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                for mod_list in model.bilinear_modules.values():
                    for mod in mod_list:
                        mod.invalidate_cache()

            if step % 40 == 0 or step == len(order):
                print(
                    f"  [{variant} ep {epoch + 1}/{epochs} step {step}/{len(order)}] "
                    f"dec={ep_dec_loss / step:.4f} kl={ep_kl_loss / step:.4f} "
                    f"orth={ep_orth_loss / step:.4f} elapsed={time.time() - t_start:.0f}s",
                    flush=True,
                )

        n_steps = max(1, len(order))
        metrics = {
            "epoch": epoch + 1,
            "decision_loss": round(ep_dec_loss / n_steps, 4),
            "kl_loss": round(ep_kl_loss / n_steps, 4),
            "orth_loss": round(ep_orth_loss / n_steps, 4),
            "chat_replay_loss": round(ep_chat_loss / max(1, chat_steps), 4) if chat_steps else 0.0,
            "temps": [round(float(model.decision_temperature(t).item()), 3) for t in ("choice", "noul", "score")],
        }
        history.append(metrics)
        print(f"[Stage 2b:{variant}] Epoch {epoch + 1}/{epochs}: {metrics}", flush=True)

    model.eval()
    os.makedirs(output_dir, exist_ok=True)
    saved_artifacts: Dict[str, str] = {}
    if variant == "unified":
        save_dir = os.path.join(output_dir, "v04_unified")
        saved_artifacts["standalone_weights"] = model.save_standalone(save_dir)
        saved_artifacts["standalone_dir"] = save_dir
    else:
        adapter_path = os.path.join(output_dir, "v03_decision_adapter.pt")
        saved_artifacts["decision_adapter"] = model.save_decision_adapter(adapter_path)
        save_dir = os.path.join(output_dir, "v03_layered")
        saved_artifacts["standalone_weights"] = model.save_standalone(save_dir)
        saved_artifacts["standalone_dir"] = save_dir

    return {
        "variant": variant,
        "trainable_params": n_params,
        "elapsed_sec": round(time.time() - t_start, 2),
        "history": history,
        "artifacts": saved_artifacts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Affective Social Decision Models (Variant A Unified & Variant B Layered)"
    )
    parser.add_argument("--variant", choices=["unified", "layered", "both"], default="both")
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_HF_REPO,
        help="Local path to affective_weights_v03*.pt OR Hugging Face repo id (default: jshearin01/affective-qwen3-4b-lg-fwt)",
    )
    parser.add_argument("--output-dir", default="colab_outputs/social_decision_models")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--kl-weight", type=float, default=0.08)
    parser.add_argument("--orth-weight", type=float, default=0.04)
    parser.add_argument("--chat-replay-ratio", type=float, default=0.20)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-examples", type=int, default=0, help="Cap dataset size for quick runs (0 = full)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ckpt_path = resolve_v03_checkpoint(args.checkpoint)
    dataset = build_social_decision_dataset(seed=args.seed)
    if args.max_examples > 0:
        dataset = dataset[: args.max_examples]

    variants = ["unified", "layered"] if args.variant == "both" else [args.variant]
    summary: Dict[str, Any] = {
        "base_model": args.model_name,
        "base_checkpoint": ckpt_path,
        "num_examples": len(dataset),
        "variants": {},
    }

    for var in variants:
        cfg = AffectiveConfig(model_name=args.model_name)
        model = AffectiveQwen3ForCausalLM.from_pretrained_v03(cfg, checkpoint_path_or_dir=ckpt_path)
        res = train_variant(
            model=model,
            variant=var,
            examples=dataset,
            output_dir=args.output_dir,
            epochs=args.epochs,
            lr=args.lr,
            kl_weight=args.kl_weight,
            orth_weight=args.orth_weight,
            chat_replay_ratio=args.chat_replay_ratio,
            grad_accum=args.grad_accum,
            seed=args.seed,
        )
        summary["variants"][var] = res
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    os.makedirs(args.output_dir, exist_ok=True)
    report_path = os.path.join(args.output_dir, "train_summary.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Stage 2b] Saved training summary to {report_path}", flush=True)


if __name__ == "__main__":
    main()

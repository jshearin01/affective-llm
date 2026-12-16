#!/usr/bin/env python3
"""3-Way Social Decision Model Benchmark:
  Variant 0: v03_zeroshot  (unmodified affective_weights_v03_fp16.pt + System-1 decision model readout)
  Variant A: v04_unified   (unified chat + decision checkpoint)
  Variant B: v03_layered   (frozen v0.3 + layered decision-only adapter)

Evaluates every variant strictly via NATURAL-LANGUAGE trigger messages (Phase 1 appraisal,
ZERO manual e_t overrides!) across:
  1. Objective social accuracy & calibration curve (Brier, ECE, NLL, overconfidence gap)
     across hyperfocused, calm, neutral, anxious, bored, flustered, proud_hubristic, ashamed.
  2. Held-out subjective social directional bias (including Sam's rooftop party negotiation!)
     under both decoupled (`include_trigger_in_context=False`) and included (`True`) modes.
  3. Chat non-regression spot check to confirm natural conversational quality is preserved.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from affective_llm.config import AffectiveConfig
from affective_llm.decision import summarize_calibration
from affective_llm.decision_data import (
    NATURAL_TRIGGER_MESSAGES,
    HeldOutSocialEvalItem,
    build_heldout_social_eval,
)
from affective_llm.native_arch import AffectiveLimbicState, AffectiveQwen3ForCausalLM
from scripts.train_social_decision_models import DEFAULT_HF_REPO, resolve_v03_checkpoint

OBJECTIVE_MOODS = [
    "hyperfocused_obsessive",
    "calm_flow",
    "neutral",
    "anxious_rushed",
    "bored_apathetic",
    "flustered",
    "proud_hubristic",
    "ashamed_guilty",
]

SUBJECTIVE_MOODS = [
    "empathetic_tender",
    "excited_manic",
    "calm_flow",
    "neutral",
    "bored_apathetic",
    "depleted_sad",
    "angry_defensive",
    "paranoid_suspicious",
]


def _induce_mood_from_messages(
    model: AffectiveQwen3ForCausalLM,
    mood_name: str,
) -> AffectiveLimbicState:
    """Organically shift a fresh neutral session via natural-language trigger messages only."""
    st = AffectiveLimbicState.init_neutral(
        1, model.config, model.hidden_size, model.mem_dim, model.device
    )
    msgs = NATURAL_TRIGGER_MESSAGES.get(mood_name, [])
    # Appraise all priming messages in order (for neutral, 1 light check-in keeps state near neutral)
    for msg in msgs:
        ids, mask = model._tokenize_batch([msg], max_length=512, pad_left=False)
        model.forward(
            input_ids=ids,
            attention_mask=mask,
            affective_state=st,
            update_limbic_state=True,
            use_cache=False,
        )
    return st


def evaluate_variant(
    model: AffectiveQwen3ForCausalLM,
    variant_name: str,
    objective_items: Sequence[HeldOutSocialEvalItem],
    subjective_items: Sequence[HeldOutSocialEvalItem],
    objective_moods: Sequence[str] = OBJECTIVE_MOODS,
    subjective_moods: Sequence[str] = SUBJECTIVE_MOODS,
    run_chat_check: bool = True,
) -> Dict[str, Any]:
    """Run full objective + subjective + chat non-regression evaluation on one model variant."""
    model.eval()
    obj_report: Dict[str, Any] = {}

    for mood in objective_moods:
        probs_all: List[List[float]] = []
        labels_all: List[int] = []
        latencies: List[float] = []
        induced_regions: List[str] = []
        total_jumps = 0

        for item in objective_items:
            # Start fresh per item, induce mood strictly through natural-language trigger messages
            st = _induce_mood_from_messages(model, mood)
            res = model.decide(
                state=item.context,
                questions=[item.question],
                trigger_message=None,  # Already appraised cleanly via trigger messages above
                include_trigger_in_context=False,
                affective_state=st,
                do_sample=False,
            )
            qd = res.decisions[0]
            probs_ordered = [qd.probabilities[lbl] for lbl in item.question.candidate_labels]
            probs_all.append(probs_ordered)
            assert item.ground_truth_index is not None
            labels_all.append(item.ground_truth_index)
            latencies.append(res.latency_ms)
            induced_regions.append(str(res.state.get("region", "unknown")))
            total_jumps += res.latent_jumps

        cal = summarize_calibration(probs_all, labels_all)
        cal["mean_latency_ms"] = round(sum(latencies) / max(1, len(latencies)), 2)
        cal["total_latent_jumps"] = total_jumps
        cal["induced_region_sample"] = induced_regions[0] if induced_regions else "unknown"
        obj_report[mood] = cal

    # Subjective directional bias (both decoupled=False and included=True)
    sub_report: Dict[str, Any] = {}
    for inc_flag in (False, True):
        mode_key = "trigger_included" if inc_flag else "trigger_decoupled"
        mode_results: Dict[str, Any] = {}
        total_aligned = 0
        total_expected = 0

        for mood in subjective_moods:
            mood_aligned = 0
            mood_checked = 0
            item_summaries: List[Dict[str, Any]] = []
            trigger_text = NATURAL_TRIGGER_MESSAGES[mood][-1]

            for item in subjective_items:
                st = AffectiveLimbicState.init_neutral(
                    1, model.config, model.hidden_size, model.mem_dim, model.device
                )
                # Appraise any earlier priming messages cleanly first
                for pre_msg in NATURAL_TRIGGER_MESSAGES[mood][:-1]:
                    ids, mask = model._tokenize_batch([pre_msg], max_length=512, pad_left=False)
                    model.forward(
                        input_ids=ids,
                        attention_mask=mask,
                        affective_state=st,
                        update_limbic_state=True,
                        use_cache=False,
                    )
                res = model.decide(
                    state=item.context,
                    questions=[item.question],
                    trigger_message=trigger_text,
                    include_trigger_in_context=inc_flag,
                    affective_state=st,
                    do_sample=False,
                )
                qd = res.decisions[0]
                expected = (item.expected_emotion_choices or {}).get(mood)
                aligned: Optional[bool] = None
                if expected is not None:
                    aligned = qd.answer_index in expected
                    mood_checked += 1
                    total_expected += 1
                    if aligned:
                        mood_aligned += 1
                        total_aligned += 1
                item_summaries.append({
                    "id": item.id,
                    "answer_index": qd.answer_index,
                    "answer": qd.answer,
                    "confidence": round(qd.confidence, 4),
                    "entropy": round(qd.entropy, 4),
                    "expected_indices": expected,
                    "aligned": aligned,
                })

            mode_results[mood] = {
                "alignment_rate": round(mood_aligned / max(1, mood_checked), 4) if mood_checked else None,
                "checked": mood_checked,
                "items": item_summaries,
            }

        sub_report[mode_key] = {
            "overall_alignment_rate": round(total_aligned / max(1, total_expected), 4) if total_expected else 0.0,
            "total_checked": total_expected,
            "by_mood": mode_results,
        }

    chat_check: Dict[str, Any] = {}
    if run_chat_check:
        model.reset_session()
        turn = model.chat_turn(
            "Hey babe, Sam's rooftop housewarming starts at 8 and I'd love to go together. What do you think?",
            do_sample=False,
            max_new_tokens_cap=96,
        )
        chat_check = {
            "non_empty_response": bool(turn.response.strip()),
            "has_thinking": bool(turn.thinking.strip()),
            "region": turn.state.get("region"),
            "response_preview": turn.response[:220],
        }

    return {
        "variant": variant_name,
        "decision_adapter_active": model.decision_adapter_active,
        "learned_temperatures": {
            t: round(float(model.decision_temperature(t).item()), 3) for t in ("choice", "noul", "score")
        },
        "objective_by_mood": obj_report,
        "subjective": sub_report,
        "chat_non_regression": chat_check,
    }


def _print_comparison_table(results: Dict[str, Dict[str, Any]]) -> None:
    print("\n=== 3-WAY AFFECTIVE SOCIAL DECISION MODEL COMPARISON ===", flush=True)
    header = (
        f"{'Variant':<16} | {'Neutral Acc':>11} | {'Neutral Brier':>13} | {'Fluster Acc':>11} | "
        f"{'Hubris Gap':>10} | {'Bias (Decoupled)':>16} | {'Bias (Included)':>15}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for name, rep in results.items():
        obj = rep["objective_by_mood"]
        neu = obj.get("neutral", {})
        flu = obj.get("flustered", {})
        hub = obj.get("proud_hubristic", {})
        dec_align = rep["subjective"]["trigger_decoupled"]["overall_alignment_rate"]
        inc_align = rep["subjective"]["trigger_included"]["overall_alignment_rate"]
        print(
            f"{name:<16} | {neu.get('accuracy', 0.0):>11.3f} | {neu.get('brier', 0.0):>13.4f} | "
            f"{flu.get('accuracy', 0.0):>11.3f} | {hub.get('overconfidence_gap', 0.0):>+10.3f} | "
            f"{dec_align:>16.3f} | {inc_align:>15.3f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="3-Way Affective Social Decision Model Evaluation Benchmark")
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--v03-checkpoint", default=DEFAULT_HF_REPO)
    parser.add_argument("--v04-unified-dir", default="colab_outputs/social_decision_models/v04_unified")
    parser.add_argument("--v03-decision-adapter", default="colab_outputs/social_decision_models/v03_decision_adapter.pt")
    parser.add_argument("--output", default="colab_outputs/eval_social_decisions_3way.json")
    parser.add_argument("--skip-chat-check", action="store_true")
    args = parser.parse_args()

    obj_items, sub_items = build_heldout_social_eval()
    v03_path = resolve_v03_checkpoint(args.v03_checkpoint)
    results: Dict[str, Dict[str, Any]] = {}

    # 0. Zero-shot v0.3 baseline
    cfg0 = AffectiveConfig(model_name=args.model_name)
    m0 = AffectiveQwen3ForCausalLM.from_pretrained_v03(cfg0, checkpoint_path_or_dir=v03_path)
    results["v03_zeroshot"] = evaluate_variant(
        m0, "v03_zeroshot", obj_items, sub_items, run_chat_check=not args.skip_chat_check
    )

    # B. Layered decision adapter on top of the already-loaded frozen v0.3 model (saves VRAM/reload time!)
    if args.v03_decision_adapter and os.path.exists(args.v03_decision_adapter):
        m0.load_decision_adapter(args.v03_decision_adapter)
        results["v03_layered"] = evaluate_variant(
            m0, "v03_layered", obj_items, sub_items, run_chat_check=not args.skip_chat_check
        )
    del m0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # A. Unified v0.4 checkpoint
    unified_weights = os.path.join(args.v04_unified_dir, "affective_native_weights.pt")
    if os.path.exists(unified_weights):
        cfg_a = AffectiveConfig(model_name=args.model_name)
        ma = AffectiveQwen3ForCausalLM.from_pretrained_v03(cfg_a, checkpoint_path_or_dir=unified_weights)
        results["v04_unified"] = evaluate_variant(
            ma, "v04_unified", obj_items, sub_items, run_chat_check=not args.skip_chat_check
        )
        del ma
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    _print_comparison_table(results)
    print(f"\n[Eval] Saved full 3-way report to {args.output}", flush=True)


if __name__ == "__main__":
    main()

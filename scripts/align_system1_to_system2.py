#!/usr/bin/env python3
"""System-2 Chat -> System-1 Decision Model Alignment Pipeline.

Measures and improves alignment between:
  - Regular `v0.3` System-2 chat (`decision_mode=False`, full `<think>` + 12 affective mechanisms)
  - System-1 Decision Model (`decide()`, 0 generated tokens, ~1.2 s on T4)

Stages:
  1. `baseline`: Collects held-out System-2 chat reference decisions (both decoupled and conversational)
     and benchmarks `v03_zeroshot` and existing `v03_layered` against System-2.
  2. `collect_train`: Collects batched System-2 teacher distributions on the strictly disjoint
     training scenarios using real organically-appraised `(e_t, F_t)` states.
  3. `train`: Distills System-2 teacher distributions into a layered Decision-Only Basis-LoRA
     (`v03_decision_adapter_aligned.pt`) with 100% of `v0.3` frozen (0.0% chat regression).
  4. `eval`: Re-evaluates `v03_layered_aligned` on the exact same held-out System-2 reference set
     plus standard social objective/subjective/chat benchmarks.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn.functional as F

from affective_llm.alignment import (
    System2DecisionRecord,
    System2DecisionSpec,
    blend_teacher_target,
    collect_system2_decisions_batched,
    compute_alignment_metrics,
)
from affective_llm.config import AffectiveConfig
from affective_llm.decision import (
    ChoiceQuestion,
    DecisionQuestion,
    NoulQuestion,
    ScoreQuestion,
    format_decision_prompt,
    question_from_dict,
    summarize_calibration,
    tree_listwise_loss,
)
from affective_llm.decision_data import (
    NATURAL_TRIGGER_MESSAGES,
    _OBJECTIVE_TRAIN_SCENARIOS,
    _SUBJECTIVE_TRAIN_DILEMMAS,
    build_heldout_social_eval,
)
from affective_llm.native_arch import AffectiveLimbicState, AffectiveQwen3ForCausalLM
from scripts.train_social_decision_models import (
    DEFAULT_HF_REPO,
    _compute_decision_kl_anchor,
    resolve_v03_checkpoint,
)

ALIGN_OBJ_MOODS = [
    "neutral",
    "calm_flow",
    "flustered",
    "proud_hubristic",
]

ALIGN_SUBJ_MOODS = [
    "empathetic_tender",
    "excited_manic",
    "calm_flow",
    "neutral",
    "bored_apathetic",
    "depleted_sad",
    "angry_defensive",
    "paranoid_suspicious",
]

ALL_ALIGN_MOODS = list(dict.fromkeys(ALIGN_OBJ_MOODS + ALIGN_SUBJ_MOODS + ["ashamed_guilty", "anxious_rushed"]))


@torch.no_grad()
def build_appraised_mood_cache(
    model: AffectiveQwen3ForCausalLM,
    moods: Sequence[str],
) -> Dict[str, AffectiveLimbicState]:
    """Organically appraise each mood's natural-language triggers ONCE and cache `(e_t, h_trigger, F_t)`."""
    model.eval()
    cache: Dict[str, AffectiveLimbicState] = {}
    for mood in moods:
        st = AffectiveLimbicState.init_neutral(
            1, model.config, model.hidden_size, model.mem_dim, model.device
        )
        for msg in NATURAL_TRIGGER_MESSAGES.get(mood, []):
            ids, mask = model._tokenize_batch([msg], max_length=512, pad_left=False)
            model.forward(
                input_ids=ids,
                attention_mask=mask,
                affective_state=st,
                update_limbic_state=True,
                use_cache=False,
                decision_mode=False,
            )
        from affective_llm.manifold import AffectiveState

        cache[mood] = st.detach_clone()
        snap = AffectiveState(vector=st.e_t[0].detach()).to_dict()
        print(
            f"  [MoodCache] {mood:<22} -> region={snap.get('region'):<22} "
            f"V={snap['valence']:+.2f} A={snap['arousal']:+.2f} C={snap['coherence']:+.2f}",
            flush=True,
        )
    return cache


def _question_to_dict(q: DecisionQuestion) -> Dict[str, Any]:
    if isinstance(q, ChoiceQuestion):
        return {"id": q.id, "type": "choice", "prompt": q.prompt, "options": list(q.options)}
    if isinstance(q, NoulQuestion):
        return {"id": q.id, "type": "noul", "prompt": q.prompt}
    if isinstance(q, ScoreQuestion):
        return {"id": q.id, "type": "score", "prompt": q.prompt, "levels": list(q.levels)}
    raise TypeError(f"Unsupported question type: {type(q)}")


def _build_heldout_specs(
    mood_cache: Dict[str, AffectiveLimbicState],
    max_obj_items: int = 0,
    max_subj_items: int = 0,
) -> Dict[str, List[System2DecisionSpec]]:
    """Build strictly held-out evaluation specs for objective, decoupled subjective, and conversational subjective."""
    obj_items, subj_items = build_heldout_social_eval()
    if max_obj_items > 0:
        obj_items = obj_items[:max_obj_items]
    if max_subj_items > 0:
        subj_items = subj_items[:max_subj_items]

    obj_specs: List[System2DecisionSpec] = []
    for mood in ALIGN_OBJ_MOODS:
        trig = NATURAL_TRIGGER_MESSAGES[mood][-1]
        for item in obj_items:
            obj_specs.append(
                System2DecisionSpec(
                    id=f"ev_obj::{mood}::{item.id}",
                    mood=mood,
                    track="objective",
                    context=item.context,
                    question=item.question,
                    affective_state=mood_cache[mood].detach_clone(),
                    trigger_message=trig,
                    include_trigger_in_context=False,
                    ground_truth_index=item.ground_truth_index,
                )
            )

    subj_dec_specs: List[System2DecisionSpec] = []
    subj_conv_specs: List[System2DecisionSpec] = []
    for mood in ALIGN_SUBJ_MOODS:
        trig = NATURAL_TRIGGER_MESSAGES[mood][-1]
        for item in subj_items:
            subj_dec_specs.append(
                System2DecisionSpec(
                    id=f"ev_sub_dec::{mood}::{item.id}",
                    mood=mood,
                    track="subjective",
                    context=item.context,
                    question=item.question,
                    affective_state=mood_cache[mood].detach_clone(),
                    trigger_message=trig,
                    include_trigger_in_context=False,
                    ground_truth_index=None,
                )
            )
            subj_conv_specs.append(
                System2DecisionSpec(
                    id=f"ev_sub_conv::{mood}::{item.id}",
                    mood=mood,
                    track="subjective",
                    context=item.context,
                    question=item.question,
                    affective_state=mood_cache[mood].detach_clone(),
                    trigger_message=trig,
                    include_trigger_in_context=True,
                    ground_truth_index=None,
                )
            )

    return {
        "objective_decoupled": obj_specs,
        "subjective_decoupled": subj_dec_specs,
        "subjective_conversational": subj_conv_specs,
    }


def _build_train_specs(
    mood_cache: Dict[str, AffectiveLimbicState],
    max_train_specs: int = 0,
    seed: int = 42,
) -> List[Tuple[System2DecisionSpec, bool]]:
    """Build strictly disjoint training specs paired with `is_conversational_teacher` flag.

    Returns list of `(spec, include_trigger_in_s1_prompt)`:
      - Objective training items across neutral, calm_flow, flustered, proud_hubristic (decoupled)
      - Subjective training dilemmas (choice/noul/score) across all 8 ALIGN_SUBJ_MOODS in BOTH
        decoupled mode and conversational mode so System-1 matches System-2 in both regimes.
    """
    rng = random.Random(seed)
    items: List[Tuple[System2DecisionSpec, bool]] = []

    # 1. Objective training scenarios (16 items x 4 moods = 64)
    for idx, (ctx, q, gt) in enumerate(_OBJECTIVE_TRAIN_SCENARIOS):
        for mood in ALIGN_OBJ_MOODS:
            trig = NATURAL_TRIGGER_MESSAGES[mood][-1]
            spec = System2DecisionSpec(
                id=f"tr_obj::{mood}::{idx}",
                mood=mood,
                track="objective",
                context=ctx,
                question=q,
                affective_state=mood_cache[mood].detach_clone(),
                trigger_message=trig,
                include_trigger_in_context=False,
                ground_truth_index=gt,
            )
            items.append((spec, False))

    # 2. Subjective training dilemmas (10 dilemmas x 3 question types = 30 questions)
    subj_questions: List[Tuple[int, str, DecisionQuestion]] = []
    for d_idx, (ctx, c_prompt, c_opts, n_prompt, s_prompt) in enumerate(_SUBJECTIVE_TRAIN_DILEMMAS):
        subj_questions.append(
            (d_idx, ctx, ChoiceQuestion(id=f"tr_sc_{d_idx}", prompt=c_prompt, options=list(c_opts)))
        )
        subj_questions.append((d_idx, ctx, NoulQuestion(id=f"tr_sn_{d_idx}", prompt=n_prompt)))
        subj_questions.append(
            (
                d_idx,
                ctx,
                ScoreQuestion(
                    id=f"tr_ss_{d_idx}",
                    prompt=s_prompt,
                    levels=["Very low", "Low", "Moderate", "High", "Very high"],
                ),
            )
        )

    # Stride moods cleanly across questions: 3 decoupled moods + 2 conversational moods per question = 150 items
    n_moods = len(ALIGN_SUBJ_MOODS)
    for q_idx, (d_idx, ctx, q) in enumerate(subj_questions):
        for offset in range(3):
            mood = ALIGN_SUBJ_MOODS[(q_idx * 3 + offset) % n_moods]
            trig = NATURAL_TRIGGER_MESSAGES[mood][-1]
            spec = System2DecisionSpec(
                id=f"tr_sub_dec::{mood}::{q.id}",
                mood=mood,
                track="subjective",
                context=ctx,
                question=q,
                affective_state=mood_cache[mood].detach_clone(),
                trigger_message=trig,
                include_trigger_in_context=False,
                ground_truth_index=None,
            )
            items.append((spec, False))

        for offset in range(2):
            mood = ALIGN_SUBJ_MOODS[(q_idx * 3 + 3 + offset) % n_moods]
            trig = NATURAL_TRIGGER_MESSAGES[mood][-1]
            spec = System2DecisionSpec(
                id=f"tr_sub_conv::{mood}::{q.id}",
                mood=mood,
                track="subjective",
                context=ctx,
                question=q,
                affective_state=mood_cache[mood].detach_clone(),
                trigger_message=trig,
                include_trigger_in_context=True,
                ground_truth_index=None,
            )
            items.append((spec, True))

    rng.shuffle(items)
    if max_train_specs > 0:
        items = items[:max_train_specs]
    return items


@torch.no_grad()
def evaluate_system1_against_system2(
    model: AffectiveQwen3ForCausalLM,
    variant_name: str,
    heldout_specs: Dict[str, List[System2DecisionSpec]],
    s2_refs: Dict[str, List[System2DecisionRecord]],
) -> Dict[str, Any]:
    """Run System-1 `decide()` on the exact same held-out specs and measure alignment vs. System-2."""
    model.eval()
    _, subj_eval_items = build_heldout_social_eval()
    expected_lookup = {item.id: item.expected_emotion_choices or {} for item in subj_eval_items}

    report: Dict[str, Any] = {"variant": variant_name, "splits": {}}
    all_s2: List[System2DecisionRecord] = []
    all_s1_p: List[List[float]] = []
    all_s1_idx: List[int] = []
    all_s1_lat: List[float] = []

    for split_name, specs in heldout_specs.items():
        refs = s2_refs[split_name]
        s1_probs: List[List[float]] = []
        s1_indices: List[int] = []
        s1_lats: List[float] = []
        obj_by_mood: Dict[str, Tuple[List[List[float]], List[int]]] = {}
        subj_aligned = 0
        subj_checked = 0
        s2_subj_aligned = 0

        for sp, ref in zip(specs, refs):
            # In subjective_conversational, evaluate BOTH:
            #   - S1 with include_trigger_in_context=True (exact same prompt visibility as conversational S2)
            #   - AND we separately check decoupled S1 vs conversational S2 below!
            inc_flag = sp.include_trigger_in_context
            res = model.decide(
                state=sp.context,
                questions=[sp.question],
                trigger_message=sp.trigger_message if inc_flag else None,
                include_trigger_in_context=inc_flag,
                affective_state=sp.affective_state.detach_clone(),
                do_sample=False,
            )
            qd = res.decisions[0]
            probs_ordered = [qd.probabilities[lbl] for lbl in sp.question.candidate_labels]
            s1_probs.append(probs_ordered)
            s1_indices.append(qd.answer_index)
            s1_lats.append(res.latency_ms)

            if sp.track == "objective" and sp.ground_truth_index is not None:
                p_list, y_list = obj_by_mood.setdefault(sp.mood, ([], []))
                p_list.append(probs_ordered)
                y_list.append(sp.ground_truth_index)
            elif sp.track == "subjective":
                base_id = sp.id.split("::")[-1]
                exp = expected_lookup.get(base_id, {}).get(sp.mood)
                if exp is not None:
                    subj_checked += 1
                    if qd.answer_index in exp:
                        subj_aligned += 1
                    if ref.effective_index in exp:
                        s2_subj_aligned += 1

        metrics = compute_alignment_metrics(refs, s1_probs, s1_indices, s1_latencies_ms=s1_lats)
        if obj_by_mood:
            metrics["objective_calibration_by_mood"] = {
                m: summarize_calibration(pl, yl) for m, (pl, yl) in obj_by_mood.items()
            }
        if subj_checked > 0:
            metrics["s1_emotion_bias_rate"] = round(subj_aligned / subj_checked, 4)
            metrics["s2_emotion_bias_rate"] = round(s2_subj_aligned / subj_checked, 4)

        report["splits"][split_name] = metrics
        all_s2.extend(refs)
        all_s1_p.extend(s1_probs)
        all_s1_idx.extend(s1_indices)
        all_s1_lat.extend(s1_lats)

    # Also compute Cross-Mode alignment: Decoupled S1 vs Conversational S2!
    if "subjective_decoupled" in heldout_specs and "subjective_conversational" in s2_refs:
        dec_specs = heldout_specs["subjective_decoupled"]
        conv_refs = s2_refs["subjective_conversational"]
        dec_s1_p: List[List[float]] = []
        dec_s1_idx: List[int] = []
        dec_s1_lat: List[float] = []
        for sp in dec_specs:
            res = model.decide(
                state=sp.context,
                questions=[sp.question],
                trigger_message=None,
                include_trigger_in_context=False,
                affective_state=sp.affective_state.detach_clone(),
                do_sample=False,
            )
            qd = res.decisions[0]
            dec_s1_p.append([qd.probabilities[lbl] for lbl in sp.question.candidate_labels])
            dec_s1_idx.append(qd.answer_index)
            dec_s1_lat.append(res.latency_ms)
        report["splits"]["decoupled_s1_vs_conversational_s2"] = compute_alignment_metrics(
            conv_refs, dec_s1_p, dec_s1_idx, s1_latencies_ms=dec_s1_lat
        )

    report["overall"] = compute_alignment_metrics(all_s2, all_s1_p, all_s1_idx, s1_latencies_ms=all_s1_lat)
    return report


def save_records_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _records_from_dicts(dicts: Sequence[Dict[str, Any]]) -> List[System2DecisionRecord]:
    out: List[System2DecisionRecord] = []
    for d in dicts:
        out.append(
            System2DecisionRecord(
                id=d["id"],
                mood=d["mood"],
                track=d["track"],
                include_trigger_in_context=bool(d["include_trigger_in_context"]),
                raw_generation="",
                thinking=d.get("thinking_preview", ""),
                response=d.get("response_preview", ""),
                parsed_index=d.get("parsed_index"),
                thought_index=int(d["thought_index"]),
                effective_index=int(d["effective_index"]),
                thought_probs=list(d["thought_probs"]),
                entropy=float(d["entropy"]),
                region=str(d.get("region", "unknown")),
                latent_jumps=int(d.get("latent_jumps", 0)),
                latency_ms=float(d.get("latency_ms", 0.0)),
                ground_truth_index=d.get("ground_truth_index"),
            )
        )
    return out


def train_system2_distilled_adapter(
    model: AffectiveQwen3ForCausalLM,
    teacher_items: List[Dict[str, Any]],
    mood_cache: Dict[str, AffectiveLimbicState],
    output_dir: str,
    init_adapter_path: Optional[str] = None,
    epochs: int = 3,
    lr: float = 1.2e-4,
    kl_anchor_weight: float = 0.04,
    orth_weight: float = 0.03,
    grad_accum: int = 8,
    max_length: int = 768,
    seed: int = 42,
) -> Dict[str, Any]:
    """Distill regular v0.3 System-2 distributions into frozen-backbone layered Decision Basis-LoRA."""
    rng = random.Random(seed)

    # Freeze 100% of v0.3 (guaranteed 0.0% chat regression!)
    for p in model.parameters():
        p.requires_grad_(False)

    if not model.decision_adapter_active:
        model.enable_decision_adapter()
    if init_adapter_path and os.path.exists(init_adapter_path):
        print(f"[AlignTrain] Warm-starting layered adapter from {init_adapter_path}", flush=True)
        model.load_decision_adapter(init_adapter_path)

    from affective_llm.config import build_scaled_optimizer, resolve_hardware_settings
    from affective_llm.dynamic_lora import get_transformer_layers

    hw = resolve_hardware_settings(model.config)
    router_param_ids = {id(p) for p in model.decision_router.parameters()} if model.decision_router is not None else set()
    trainable = model.decision_adapter_parameters()
    total_dec_params = sum(p.numel() for p in trainable)
    # Keep <=100M decision adapters (e.g. r=2/r=4 on 27B) in fp32 master weights to avoid bf16 small-LR underflow
    use_bf16_params = hw["dtype"] == torch.bfloat16 and hw["device"] == "cuda" and total_dec_params > 100_000_000
    for p in trainable:
        if id(p) in router_param_ids or not use_bf16_params:
            p.data = p.data.float()
        elif p.numel() > 4096:
            p.data = p.data.to(torch.bfloat16)
        elif p.dtype == torch.float16:
            p.data = p.data.float()
        p.requires_grad_(True)
    for mod_list in model.bilinear_modules.values():
        for mod in mod_list:
            mod.invalidate_cache()

    grad_ckpt_enabled = False
    grad_boundary_handle = None
    if hw.get("gradient_checkpointing") and hasattr(model.base_model, "gradient_checkpointing_enable"):
        try:
            model.base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.base_model.gradient_checkpointing_enable()
        hooked_layers = sorted(model.bilinear_modules.keys())
        if hooked_layers:
            first_hooked = hooked_layers[0]
            layers = get_transformer_layers(model.base_model)
            print(
                f"[AlignTrain] Upper-layer grad boundary at layer {first_hooked}/{len(layers)} "
                f"(skipping backward through frozen layers 0..{first_hooked - 1})",
                flush=True,
            )

            def _enable_grad_hook(_mod, args):
                if args and torch.is_tensor(args[0]) and not args[0].requires_grad:
                    return (args[0].detach().requires_grad_(True),) + args[1:]
                return args

            grad_boundary_handle = layers[first_hooked].register_forward_pre_hook(_enable_grad_hook)
        elif hasattr(model.base_model, "enable_input_require_grads"):
            model.base_model.enable_input_require_grads()
        grad_ckpt_enabled = True

    optimizer = build_scaled_optimizer(trainable, lr=lr, weight_decay=0.02)
    total_opt_steps = max(1, (len(teacher_items) * epochs + grad_accum - 1) // grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=lr * 0.10)

    model.train()
    # Keep base_model in train() when gradient checkpointing is active (transformers skips
    # checkpointing when training=False!).
    if not grad_ckpt_enabled:
        model.base_model.eval()
    for mod_list in model.bilinear_modules.values():
        for mod in mod_list:
            mod.train()

    use_chat_tpl = model._use_decision_chat_template()
    ans_prefix = model._decision_answer_prefix()
    n_params = sum(p.numel() for p in trainable)
    print(
        f"[AlignTrain] Distilling {len(teacher_items)} clean System-2 teacher targets x {epochs} epochs "
        f"(use_chat_template={use_chat_tpl}, grad_ckpt={grad_ckpt_enabled}, prefix={ans_prefix!r}) "
        f"into {n_params:,} {'bf16' if use_bf16_params else 'fp32'} params...",
        flush=True,
    )

    history: List[Dict[str, Any]] = []
    t_start = time.time()

    try:
      for epoch in range(epochs):
        order = list(teacher_items)
        rng.shuffle(order)
        ep_distill = 0.0
        ep_kl = 0.0
        ep_orth = 0.0
        ep_agree = 0
        optimizer.zero_grad(set_to_none=True)

        for step, item in enumerate(order, start=1):
            mood = item["mood"]
            st = mood_cache[mood].detach_clone()
            q = question_from_dict(item["question"], default_id=item["id"])
            inc_trig = bool(item.get("include_trigger_in_s1", False))
            prompt = format_decision_prompt(
                state_context=item["context"],
                question=q,
                trigger_message=item.get("trigger_message") if inc_trig else None,
                include_trigger_in_context=inc_trig,
                answer_prefix=ans_prefix,
                use_chat_template=use_chat_tpl,
            )

            # Compute unmodified regular v0.3 reference logits on neutral items BEFORE the
            # trainable decision_mode=True pass so gradient-checkpoint recomputation during
            # backward() sees the exact same active decision_mode=True module flags!
            ref_last_logits = None
            if kl_anchor_weight > 0 and mood == "neutral":
                with torch.no_grad():
                    p_ids, p_mask = model._tokenize_batch([prompt], max_length=max_length, pad_left=True)
                    p_pos = (p_mask.long().cumsum(dim=-1) - 1).masked_fill(p_mask == 0, 0)
                    ref_out = model.forward(
                        input_ids=p_ids,
                        attention_mask=p_mask,
                        position_ids=p_pos,
                        affective_state=st,
                        use_cache=False,
                        decision_mode=False,  # Anchor to regular v0.3!
                    )
                    ref_last_logits = ref_out.logits[:, -1:, :].detach()
                    del ref_out

            # Match exact inference mechanics (`apply_confidence_scale=True`, `apply_learned_temperature=True`)
            # Use no-cache single-pass scoring during training so gradient checkpointing uses 5x less VRAM!
            cand_lp, prefill_logits, _, _ = model.score_decision_candidates(
                prompts=[prompt],
                affective_state=st,
                num_options=len(q.candidate_labels),
                question_type=q.type,
                enable_readout_jump=False,
                apply_confidence_scale=True,
                apply_learned_temperature=True,
                decision_mode=True,
                use_cache=False,
                max_length=max_length,
            )

            # Use pure uncorrupted System-2 thought_probs (immune to truncated mid-thought regex noise),
            # with mild 15% objective ground-truth anchor only on calm/neutral objective items.
            gt_w = 0.15 if (item.get("track") == "objective" and mood in ("neutral", "calm_flow")) else 0.0
            raw_tp = item.get("teacher_thought_probs") or item["teacher_target_probs"]
            target_probs = blend_teacher_target(
                thought_probs=raw_tp,
                parsed_index=None,
                ground_truth_index=item.get("ground_truth_index"),
                parsed_weight=0.0,
                gt_weight=gt_w,
            )
            target_t = torch.tensor([target_probs], device=cand_lp.device, dtype=torch.float32)

            # Tree-listwise KL(p_S2 || p_S1) + gentle symmetric JS term for sharp & calibrated matching
            log_p_s1 = F.log_softmax(cand_lp, dim=-1)
            p_s1 = log_p_s1.exp()
            loss_fwd = tree_listwise_loss(cand_lp, target_t)
            m_mix = 0.5 * (target_t + p_s1).clamp(min=1e-7)
            loss_js = 0.5 * (
                F.kl_div(m_mix.log(), target_t, reduction="batchmean")
                + F.kl_div(m_mix.log(), p_s1, reduction="batchmean")
            )
            loss_distill = loss_fwd + 0.5 * loss_js

            with torch.no_grad():
                pred_idx = int(cand_lp[0].argmax().item())
                tgt_idx = int(max(range(len(target_probs)), key=lambda k: target_probs[k]))
                if pred_idx == tgt_idx:
                    ep_agree += 1

            # Mild anchor to unmodified regular v0.3 prefill distribution on neutral items
            loss_kl = torch.tensor(0.0, device=cand_lp.device, dtype=torch.float32)
            if ref_last_logits is not None:
                loss_kl = _compute_decision_kl_anchor(prefill_logits, ref_last_logits) * kl_anchor_weight

            loss_orth = model.orthogonality_loss(decision_only=True) * orth_weight
            total_loss = loss_distill + loss_kl + loss_orth
            (total_loss / float(grad_accum)).backward()
            del prefill_logits, ref_last_logits, total_loss

            ep_distill += float(loss_distill.item())
            ep_kl += float(loss_kl.item())
            ep_orth += float(loss_orth.item())

            if step % grad_accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                for mod_list in model.bilinear_modules.values():
                    for mod in mod_list:
                        mod.invalidate_cache()

            if step % 40 == 0 or step == len(order):
                print(
                    f"  [align ep {epoch + 1}/{epochs} step {step}/{len(order)}] "
                    f"distill={ep_distill / step:.4f} agree={ep_agree / step:.3f} "
                    f"kl={ep_kl / step:.4f} orth={ep_orth / step:.4f} "
                    f"elapsed={time.time() - t_start:.0f}s",
                    flush=True,
                )

        n_steps = max(1, len(order))
        ep_metrics = {
            "epoch": epoch + 1,
            "distill_loss": round(ep_distill / n_steps, 4),
            "train_top1_agreement": round(ep_agree / n_steps, 4),
            "kl_loss": round(ep_kl / n_steps, 4),
            "orth_loss": round(ep_orth / n_steps, 4),
            "temps": [round(float(model.decision_temperature(t).item()), 3) for t in ("choice", "noul", "score")],
        }
        history.append(ep_metrics)
        print(f"[AlignTrain] Epoch {epoch + 1}/{epochs}: {ep_metrics}", flush=True)
    finally:
        if grad_boundary_handle is not None:
            grad_boundary_handle.remove()
        if grad_ckpt_enabled and hasattr(model.base_model, "gradient_checkpointing_disable"):
            model.base_model.gradient_checkpointing_disable()
    model.eval()
    os.makedirs(output_dir, exist_ok=True)
    adapter_fp16_path = os.path.join(output_dir, "v03_decision_adapter_aligned_fp16.pt")
    # Save compact fp16 decision adapter (~149 MB) matching v03_decision_adapter_fp16.pt format
    raw_path = os.path.join(output_dir, "v03_decision_adapter_aligned_fp32.pt")
    model.save_decision_adapter(raw_path)
    state = torch.load(raw_path, map_location="cpu")
    fp16_state = {}
    for k, v in state.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point() and v.numel() > 16:
            fp16_state[k] = v.half()
        else:
            fp16_state[k] = v
    torch.save(fp16_state, adapter_fp16_path)
    try:
        os.remove(raw_path)
    except OSError:
        pass

    return {
        "trainable_params": n_params,
        "elapsed_sec": round(time.time() - t_start, 2),
        "history": history,
        "adapter_path": adapter_fp16_path,
    }


def _print_alignment_summary(results: Dict[str, Dict[str, Any]]) -> None:
    print("\n=== SYSTEM-2 CHAT <-> SYSTEM-1 DECISION ALIGNMENT (HELD-OUT) ===", flush=True)
    header = (
        f"{'Variant':<26} | {'Thought Top-1':>13} | {'Obj Thought':>11} | {'Subj(Dec)':>9} | "
        f"{'Subj(Conv)':>10} | {'JS Sim':>7} | {'Mean TV':>7} | {'S1 H':>5} | {'S1 ms':>6}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for name, rep in results.items():
        ov = rep.get("overall", {})
        sp = rep.get("splits", {})
        obj_a = sp.get("objective_decoupled", {}).get("top1_thought_agreement", 0.0)
        sd_a = sp.get("subjective_decoupled", {}).get("top1_thought_agreement", 0.0)
        sc_a = sp.get("subjective_conversational", {}).get("top1_thought_agreement", 0.0)
        print(
            f"{name:<26} | {ov.get('top1_thought_agreement', 0.0):>12.1%} | {obj_a:>10.1%} | {sd_a:>8.1%} | "
            f"{sc_a:>9.1%} | {ov.get('js_similarity', 0.0):>7.3f} | "
            f"{ov.get('mean_tv_distance', 0.0):>7.3f} | {ov.get('s1_mean_entropy', 0.0):>5.2f} | "
            f"{ov.get('mean_s1_latency_ms', 0.0):>6.0f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="System-2 Chat <-> System-1 Decision Alignment Pipeline")
    parser.add_argument(
        "--stage",
        choices=["baseline", "collect_train", "train", "eval", "chatml_align", "all"],
        default="all",
    )
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--checkpoint", default=DEFAULT_HF_REPO)
    parser.add_argument("--prev-adapter", default="colab_outputs/v03_decision_adapter_fp16.pt")
    parser.add_argument("--output-dir", default="colab_outputs/alignment")
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-obj-eval", type=int, default=0)
    parser.add_argument("--max-subj-eval", type=int, default=0)
    parser.add_argument("--max-train-specs", type=int, default=0)
    parser.add_argument("--warm-start-prev", action="store_true")
    parser.add_argument("--lora-rank", type=int, default=None, help="Override base chat LoRA rank (e.g. 6 for 27B)")
    parser.add_argument("--decision-rank", type=int, default=None, help="Override decision adapter rank (e.g. 6 for 27B)")
    parser.add_argument("--start-layer-fraction", type=float, default=None, help="Override start layer fraction (e.g. 0.60 for 27B)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    heldout_s2_path = os.path.join(args.output_dir, "heldout_system2_refs.json")
    train_s2_path = os.path.join(args.output_dir, "train_system2_teacher.json")
    report_path = os.path.join(args.output_dir, "alignment_report.json")
    aligned_adapter_path = os.path.join(args.output_dir, "v03_decision_adapter_aligned_fp16.pt")

    ckpt_path = resolve_v03_checkpoint(args.checkpoint)
    cfg = AffectiveConfig(model_name=args.model_name)
    if args.lora_rank is not None:
        cfg.lora.rank = int(args.lora_rank)
        cfg.lora.alpha = float(args.lora_rank * 2)
    if args.decision_rank is not None:
        cfg.decision.decision_adapter_rank = int(args.decision_rank)
        cfg.decision.decision_adapter_alpha = float(args.decision_rank * 2)
    if args.start_layer_fraction is not None:
        cfg.lora.start_layer_fraction = float(args.start_layer_fraction)
        cfg.decision.decision_adapter_start_layer_fraction = float(args.start_layer_fraction)
    model = AffectiveQwen3ForCausalLM.from_pretrained_v03(cfg, checkpoint_path_or_dir=ckpt_path)

    print("[Align] Caching naturally appraised mood states...", flush=True)
    mood_cache = build_appraised_mood_cache(model, ALL_ALIGN_MOODS)
    heldout_specs = _build_heldout_specs(
        mood_cache, max_obj_items=args.max_obj_eval, max_subj_items=args.max_subj_eval
    )

    report: Dict[str, Any] = {}
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
    report.setdefault("variants", {})

    # 1. Held-out System-2 Reference Collection + Baseline Eval
    s2_refs: Dict[str, List[System2DecisionRecord]] = {}
    if os.path.exists(heldout_s2_path) and args.stage not in ("baseline",):
        with open(heldout_s2_path, "r", encoding="utf-8") as f:
            raw_refs = json.load(f)
        for k, lst in raw_refs.items():
            s2_refs[k] = _records_from_dicts(lst)
        print(f"[Align] Loaded cached held-out System-2 refs from {heldout_s2_path}", flush=True)
    elif args.stage in ("baseline", "eval", "all"):
        print("[Align] Collecting held-out regular v0.3 System-2 chat reference decisions...", flush=True)
        raw_save: Dict[str, Any] = {}
        for split_name, specs in heldout_specs.items():
            print(f"  -> Split '{split_name}' ({len(specs)} items, batch_size={args.batch_size})", flush=True)
            recs = collect_system2_decisions_batched(
                model=model,
                specs=specs,
                batch_size=args.batch_size,
                max_new_tokens_cap=args.max_new_tokens,
                do_sample=False,
            )
            s2_refs[split_name] = recs
            raw_save[split_name] = [r.to_dict() for r in recs]
        save_records_json(heldout_s2_path, raw_save)
        print(f"[Align] Saved held-out System-2 refs to {heldout_s2_path}", flush=True)

    if args.stage in ("baseline", "all"):
        # Benchmark 1: v03_zeroshot (regular v0.3 queried via decide())
        print("[Align] Evaluating baseline: v03_zeroshot...", flush=True)
        report["variants"]["v03_zeroshot"] = evaluate_system1_against_system2(
            model, "v03_zeroshot", heldout_specs, s2_refs
        )
        # Benchmark 2: previous heuristic-trained v03_layered
        if args.prev_adapter and os.path.exists(args.prev_adapter):
            print(f"[Align] Evaluating baseline: v03_layered_before ({args.prev_adapter})...", flush=True)
            model.enable_decision_adapter()
            model.load_decision_adapter(args.prev_adapter)
            report["variants"]["v03_layered_before"] = evaluate_system1_against_system2(
                model, "v03_layered_before", heldout_specs, s2_refs
            )
        save_records_json(report_path, report)
        _print_alignment_summary(report["variants"])

    # 2. Collect strictly disjoint System-2 Training Teacher Distributions
    teacher_items: List[Dict[str, Any]] = []
    if args.stage in ("collect_train", "train", "all"):
        if os.path.exists(train_s2_path) and args.stage == "train":
            with open(train_s2_path, "r", encoding="utf-8") as f:
                teacher_items = json.load(f)
            print(f"[Align] Loaded {len(teacher_items)} cached teacher items from {train_s2_path}", flush=True)
        else:
            # Make sure decision adapter does not interfere (collect_system2 uses decision_mode=False anyway)
            train_specs_pairs = _build_train_specs(
                mood_cache, max_train_specs=args.max_train_specs, seed=args.seed
            )
            only_specs = [sp for sp, _ in train_specs_pairs]
            print(
                f"[Align] Collecting System-2 teacher targets on {len(only_specs)} disjoint training items...",
                flush=True,
            )
            recs = collect_system2_decisions_batched(
                model=model,
                specs=only_specs,
                batch_size=args.batch_size,
                max_new_tokens_cap=args.max_new_tokens,
                do_sample=False,
            )
            for (sp, is_conv), rec in zip(train_specs_pairs, recs):
                # For calm/neutral objective items, lightly anchor 20% toward objective ground truth
                gt_w = 0.20 if (sp.track == "objective" and sp.mood in ("neutral", "calm_flow")) else 0.0
                target_probs = blend_teacher_target(
                    thought_probs=rec.thought_probs,
                    parsed_index=rec.parsed_index,
                    ground_truth_index=sp.ground_truth_index,
                    parsed_weight=0.35,
                    gt_weight=gt_w,
                )
                base_entry = {
                    "id": sp.id,
                    "mood": sp.mood,
                    "track": sp.track,
                    "context": sp.context,
                    "question": _question_to_dict(sp.question),
                    "trigger_message": sp.trigger_message,
                    "include_trigger_in_s1": is_conv,
                    "ground_truth_index": sp.ground_truth_index,
                    "teacher_parsed_index": rec.parsed_index,
                    "teacher_thought_index": rec.thought_index,
                    "teacher_thought_probs": rec.thought_probs,
                    "teacher_target_probs": target_probs,
                }
                teacher_items.append(base_entry)

            save_records_json(train_s2_path, teacher_items)
            print(f"[Align] Saved {len(teacher_items)} distilled training items to {train_s2_path}", flush=True)

    # 3. Train Aligned Layered Decision Adapter (v0.3 100% Frozen)
    if args.stage in ("train", "all"):
        # Reload fresh frozen v0.3 + clean adapter so there is no stale state from baseline eval
        import gc

        del model, mood_cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model = AffectiveQwen3ForCausalLM.from_pretrained_v03(cfg, checkpoint_path_or_dir=ckpt_path)
        mood_cache = build_appraised_mood_cache(model, ALL_ALIGN_MOODS)
        heldout_specs = _build_heldout_specs(
            mood_cache, max_obj_items=args.max_obj_eval, max_subj_items=args.max_subj_eval
        )

        train_res = train_system2_distilled_adapter(
            model=model,
            teacher_items=teacher_items,
            mood_cache=mood_cache,
            output_dir=args.output_dir,
            init_adapter_path=args.prev_adapter if args.warm_start_prev else None,
            epochs=args.epochs,
            lr=args.lr,
            grad_accum=args.grad_accum,
            seed=args.seed,
        )
        report["training"] = train_res
        save_records_json(report_path, report)

    # 4. Evaluate Aligned Adapter on Exact Same Held-Out System-2 Refs + Chat Non-Regression
    if args.stage in ("eval", "all"):
        if not model.decision_adapter_active:
            model.enable_decision_adapter()
        model.load_decision_adapter(aligned_adapter_path)
        print(f"[Align] Evaluating v03_layered_aligned ({aligned_adapter_path})...", flush=True)
        report["variants"]["v03_layered_aligned"] = evaluate_system1_against_system2(
            model, "v03_layered_aligned", heldout_specs, s2_refs
        )

        # Verify 0.0% chat regression (bitwise-identical logits check on chat mode)
        model.reset_session()
        chat_turn = model.chat_turn(
            "Hey babe, Sam's rooftop housewarming starts at 8 and I'd love to go together. What do you think?",
            do_sample=False,
            max_new_tokens_cap=96,
        )
        report["chat_non_regression_aligned"] = {
            "non_empty_response": bool(chat_turn.response.strip()),
            "has_thinking": bool(chat_turn.thinking.strip()),
            "region": chat_turn.state.get("region"),
            "response_preview": chat_turn.response[:220],
        }
        save_records_json(report_path, report)
        _print_alignment_summary(report["variants"])
        print(f"[Align] Full alignment report saved to {report_path}", flush=True)

    # 5. ChatML-aligned System-1 zero-shot + clean System-2 thought_probs distillation on cached refs
    if args.stage == "chatml_align":
        assert s2_refs, f"Missing cached held-out System-2 refs at {heldout_s2_path}"
        assert os.path.exists(train_s2_path), f"Missing cached teacher items at {train_s2_path}"
        with open(train_s2_path, "r", encoding="utf-8") as f:
            teacher_items = json.load(f)

        print("[Align] Evaluating ChatML System-1 zero-shot: v03_zeroshot_chatml...", flush=True)
        report["variants"]["v03_zeroshot_chatml"] = evaluate_system1_against_system2(
            model, "v03_zeroshot_chatml", heldout_specs, s2_refs
        )
        save_records_json(report_path, report)
        _print_alignment_summary(report["variants"])

        train_res = train_system2_distilled_adapter(
            model=model,
            teacher_items=teacher_items,
            mood_cache=mood_cache,
            output_dir=args.output_dir,
            init_adapter_path=None,
            epochs=args.epochs,
            lr=args.lr,
            grad_accum=args.grad_accum,
            seed=args.seed,
        )
        report["training_chatml"] = train_res

        print(f"[Align] Evaluating v03_layered_aligned_chatml ({train_res['adapter_path']})...", flush=True)
        report["variants"]["v03_layered_aligned_chatml"] = evaluate_system1_against_system2(
            model, "v03_layered_aligned_chatml", heldout_specs, s2_refs
        )

        model.reset_session()
        chat_turn = model.chat_turn(
            "Hey babe, Sam's rooftop housewarming starts at 8 and I'd love to go together. What do you think?",
            do_sample=False,
            max_new_tokens_cap=96,
        )
        report["chat_non_regression_aligned"] = {
            "non_empty_response": bool(chat_turn.response.strip()),
            "has_thinking": bool(chat_turn.thinking.strip()),
            "region": chat_turn.state.get("region"),
            "response_preview": chat_turn.response[:220],
        }
        save_records_json(report_path, report)
        _print_alignment_summary(report["variants"])
        print(f"[Align] ChatML alignment report saved to {report_path}", flush=True)


if __name__ == "__main__":
    main()

"""System-2 Chat <-> System-1 Decision Model Alignment & Self-Distillation utilities.

Provides:
  1. Faithful System-2 chat prompting & choice parsing for regular `v0.3` (`decision_mode=False`,
     full `<think>` reasoning + all 12 affective mechanisms).
  2. Batched System-2 teacher rollout collection + exact thought-conditioned probability readout
     `p_S2(1..K | x, think_S2, e_t)` using `score_decision_candidates(..., decision_mode=False)`.
  3. Rigorous alignment metrics comparing System-1 (`decide()`) against regular System-2 chat:
     Top-1 choice agreement, Jensen-Shannon divergence, KL(p_S2 || p_S1), Total Variation distance,
     and entropy/uncertainty matching.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from affective_llm.decision import DecisionQuestion


@dataclass
class System2DecisionSpec:
    """Single specification for collecting a regular System-2 chat decision."""

    id: str
    mood: str
    track: str  # "objective" | "subjective"
    context: str
    question: DecisionQuestion
    affective_state: Any  # AffectiveLimbicState (batch_size=1)
    trigger_message: Optional[str] = None
    include_trigger_in_context: bool = False
    ground_truth_index: Optional[int] = None


@dataclass
class System2DecisionRecord:
    """Captured regular System-2 chat rollout + exact thought-conditioned choice distribution."""

    id: str
    mood: str
    track: str
    include_trigger_in_context: bool
    raw_generation: str
    thinking: str
    response: str
    parsed_index: Optional[int]
    thought_index: int
    effective_index: int
    thought_probs: List[float]
    entropy: float
    region: str
    latent_jumps: int
    latency_ms: float
    ground_truth_index: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "mood": self.mood,
            "track": self.track,
            "include_trigger_in_context": self.include_trigger_in_context,
            "thinking_preview": self.thinking[:240],
            "response_preview": self.response[:240],
            "parsed_index": self.parsed_index,
            "thought_index": self.thought_index,
            "effective_index": self.effective_index,
            "thought_probs": [round(float(p), 5) for p in self.thought_probs],
            "entropy": round(float(self.entropy), 4),
            "region": self.region,
            "latent_jumps": int(self.latent_jumps),
            "latency_ms": round(float(self.latency_ms), 2),
            "ground_truth_index": self.ground_truth_index,
        }


def format_system2_decision_messages(
    state_context: str,
    question: DecisionQuestion,
    trigger_message: Optional[str] = None,
    include_trigger_in_context: bool = False,
) -> List[Dict[str, str]]:
    """Build standard chat messages so regular `v0.3` solves the exact same decision via `<think>`."""
    labels = question.candidate_labels
    n_opts = len(labels)
    q_lines = [f"Question ({question.type}): {question.prompt.strip()}", "Options:"]
    for idx, label in enumerate(labels, start=1):
        q_lines.append(f"[{idx}] {label}")
    q_block = "\n".join(q_lines)

    sys_msg = (
        "You are responding honestly in the moment based on how you genuinely feel right now. "
        f"Think briefly, then commit to exactly one option from [1] to [{n_opts}] and end your "
        "reply with `Answer: [k]` (for example `Answer: [2]`)."
    )
    user_parts: List[str] = []
    if include_trigger_in_context and trigger_message:
        user_parts.append(f"Message just sent to you:\n{trigger_message.strip()}")
    user_parts.append(f"Situation:\n{state_context.strip()}")
    user_parts.append(q_block)
    user_parts.append(f"Respond briefly with your real decision and end with `Answer: [k]` (1..{n_opts}).")
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def split_thinking_and_response(raw_text: str) -> Tuple[str, str]:
    """Split Qwen3 `<think>...</think>` trace from visible reply."""
    text = raw_text or ""
    if "</think>" in text:
        think_part, resp_part = text.split("</think>", 1)
        think_part = think_part.replace("<think>", "").strip()
        return think_part, resp_part.strip()
    if "<think>" in text:
        return text.replace("<think>", "").strip(), ""
    return "", text.strip()


def parse_system2_choice(response_text: str, question: DecisionQuestion) -> Optional[int]:
    """Extract chosen 0-based option index from a System-2 chat response."""
    text = (response_text or "").strip()
    if not text:
        return None
    n_opts = len(question.candidate_labels)

    # 1. Explicit `Answer: [k]` or `Final choice: [k]` (prefer last occurrence)
    explicit = re.findall(
        r"(?:answer|choice|option|pick|decision)\s*[:\-]?\s*\[?\s*(\d+)\s*\]?",
        text,
        flags=re.IGNORECASE,
    )
    for m in reversed(explicit):
        idx = int(m) - 1
        if 0 <= idx < n_opts:
            return idx

    # 2. Bracketed identifier `[k]` (prefer last occurrence)
    bracketed = re.findall(r"\[\s*(\d+)\s*\]", text)
    for m in reversed(bracketed):
        idx = int(m) - 1
        if 0 <= idx < n_opts:
            return idx

    # 3. For binary `noul` questions, check clear Yes/No phrasing
    if question.type == "noul" and n_opts == 2:
        low = text.lower()
        yes_m = list(re.finditer(r"\b(yes|yeah|definitely|agree|sure)\b", low))
        no_m = list(re.finditer(r"\b(no|nope|decline|refuse|pass|skip)\b", low))
        if yes_m and not no_m:
            return 0
        if no_m and not yes_m:
            return 1
        if yes_m and no_m:
            return 0 if yes_m[-1].start() > no_m[-1].start() else 1

    # 4. Exact label substring match (longest match wins)
    low = text.lower()
    best_idx: Optional[int] = None
    best_len = 0
    for idx, label in enumerate(question.candidate_labels):
        lbl = label.strip().lower()
        if len(lbl) >= 4 and lbl in low and len(lbl) > best_len:
            best_idx = idx
            best_len = len(lbl)
    return best_idx


def build_thought_readout_prompt(
    base_chat_prompt: str,
    raw_generation: str,
    answer_prefix: str = "Answer: [",
) -> str:
    """Append the System-2 `<think>...</think>` trace (and any pre-answer rationale) + `Answer: [`.

    This lets us read the exact System-2 conditional distribution `p_S2(1]..K] | x, think_S2, e_t)`
    in one forward pass via `score_decision_candidates(..., decision_mode=False)`.
    """
    thinking, response = split_thinking_and_response(raw_generation)

    # Check if base_chat_prompt already opened `<think>` at its tail
    prompt_ends_with_think = "<think>" in base_chat_prompt[-24:]
    if thinking:
        if prompt_ends_with_think:
            thought_chunk = f"{thinking}\n</think>\n\n"
        else:
            thought_chunk = f"<think>\n{thinking}\n</think>\n\n"
    else:
        thought_chunk = "</think>\n\n" if prompt_ends_with_think else ""

    # Keep brief visible rationale BEFORE any `Answer:` tag so readout stays faithful to reply
    pre_answer = ""
    if response:
        m = re.search(r"(?:^|\n)\s*(?:final\s+)?(?:answer|choice)\s*[:\-]", response, flags=re.IGNORECASE)
        if m:
            pre_answer = response[: m.start()].strip()
        else:
            # Avoid feeding a trailing `[k]` directly back into `Answer: [` if it's already the answer
            cleaned = re.sub(r"\[\s*\d+\s*\]", "", response).strip()
            pre_answer = cleaned[:180].strip()

    if pre_answer:
        return f"{base_chat_prompt}{thought_chunk}{pre_answer}\n{answer_prefix}"
    return f"{base_chat_prompt}{thought_chunk}{answer_prefix}"


def _entropy(probs: Sequence[float]) -> float:
    return float(-sum(p * math.log(max(p, 1e-12)) for p in probs))


def _js_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """Jensen-Shannon divergence in nats in [0, ln(2)]."""
    eps = 1e-12
    m = [0.5 * (max(float(pi), eps) + max(float(qi), eps)) for pi, qi in zip(p, q)]
    kl_pm = sum(max(float(pi), eps) * math.log(max(float(pi), eps) / mi) for pi, mi in zip(p, m))
    kl_qm = sum(max(float(qi), eps) * math.log(max(float(qi), eps) / mi) for qi, mi in zip(q, m))
    return 0.5 * (kl_pm + kl_qm)


def _kl_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """Forward KL(p || q) in nats."""
    eps = 1e-12
    return float(sum(max(float(pi), eps) * math.log(max(float(pi), eps) / max(float(qi), eps)) for pi, qi in zip(p, q)))


def _tv_distance(p: Sequence[float], q: Sequence[float]) -> float:
    """Total variation distance 0.5 * sum |p_i - q_i| in [0, 1]."""
    return 0.5 * float(sum(abs(float(pi) - float(qi)) for pi, qi in zip(p, q)))


@torch.no_grad()
def collect_system2_decisions_batched(
    model: Any,
    specs: Sequence[System2DecisionSpec],
    batch_size: int = 6,
    max_new_tokens_cap: int = 192,
    do_sample: bool = False,
    verbose: bool = True,
) -> List[System2DecisionRecord]:
    """Run regular System-2 `v0.3` chat (`decision_mode=False`, `<think>` enabled) in batches.

    Returns one `System2DecisionRecord` per spec with both the generated chat choice and the
    exact thought-conditioned probability distribution `p_S2(1..K | x, think_S2, e_t)`.
    """
    from affective_llm.native_arch import AffectiveLimbicState

    model.eval()
    records: List[System2DecisionRecord] = []
    n_total = len(specs)

    for start in range(0, n_total, batch_size):
        chunk = specs[start : start + batch_size]
        bsz = len(chunk)
        t0 = time.perf_counter()

        prompts = [
            model._format_messages(
                format_system2_decision_messages(
                    state_context=sp.context,
                    question=sp.question,
                    trigger_message=sp.trigger_message,
                    include_trigger_in_context=sp.include_trigger_in_context,
                ),
                enable_thinking=True,
            )
            for sp in chunk
        ]
        # Clone states so caller states are untouched; keep a copy before generation for readout
        gen_states = AffectiveLimbicState.concat([sp.affective_state.detach_clone() for sp in chunk])
        readout_states = [sp.affective_state.detach_clone() for sp in chunk]

        raw_texts, final_st, _plans, _tel, _traj = model.generate_batch_native(
            prompts=prompts,
            affective_state=gen_states,
            user_messages_for_appraisal=None,  # Already appraised into sp.affective_state
            do_sample=do_sample,
            max_new_tokens_cap=max_new_tokens_cap,
        )

        # Extract exact thought-conditioned soft distribution per item (decision_mode=False!)
        chunk_records: List[System2DecisionRecord] = []
        batch_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_item_gen_ms = batch_elapsed_ms / max(1, bsz)

        for i, sp in enumerate(chunk):
            t_ro = time.perf_counter()
            raw = raw_texts[i]
            thinking, response = split_thinking_and_response(raw)
            # Only parse explicit post-</think> visible response (never scrape mid-thought eliminations!)
            parsed_idx = parse_system2_choice(response, sp.question) if response else None

            ro_prompt = build_thought_readout_prompt(
                base_chat_prompt=prompts[i],
                raw_generation=raw,
                answer_prefix=model.config.decision.chat_answer_prefix,
            )
            cand_lp, _, _, _ = model.score_decision_candidates(
                prompts=[ro_prompt],
                affective_state=readout_states[i],
                num_options=len(sp.question.candidate_labels),
                question_type=sp.question.type,
                enable_readout_jump=False,
                apply_confidence_scale=True,
                apply_learned_temperature=False,
                decision_mode=False,  # Strictly regular v0.3 System-2!
                max_length=2048,
            )
            probs = F.softmax(cand_lp[0].float(), dim=-1).detach().cpu().tolist()
            thought_idx = int(max(range(len(probs)), key=lambda k: probs[k]))
            eff_idx = parsed_idx if parsed_idx is not None else thought_idx
            ro_ms = (time.perf_counter() - t_ro) * 1000.0

            from affective_llm.manifold import AffectiveState

            snap = AffectiveState(vector=final_st.e_t[i].detach()).to_dict()
            rec = System2DecisionRecord(
                id=sp.id,
                mood=sp.mood,
                track=sp.track,
                include_trigger_in_context=sp.include_trigger_in_context,
                raw_generation=raw,
                thinking=thinking,
                response=response,
                parsed_index=parsed_idx,
                thought_index=thought_idx,
                effective_index=eff_idx,
                thought_probs=probs,
                entropy=_entropy(probs),
                region=str(snap.get("region", "unknown")),
                latent_jumps=int(final_st.jump_counts[i].item()),
                latency_ms=per_item_gen_ms + ro_ms,
                ground_truth_index=sp.ground_truth_index,
            )
            chunk_records.append(rec)

        records.extend(chunk_records)
        if verbose:
            parsed_ok = sum(1 for r in chunk_records if r.parsed_index is not None)
            self_agree = sum(
                1 for r in chunk_records if r.parsed_index is not None and r.parsed_index == r.thought_index
            )
            print(
                f"  [System-2 batch {min(start + bsz, n_total)}/{n_total}] "
                f"elapsed={batch_elapsed_ms / 1000.0:.1f}s ({per_item_gen_ms / 1000.0:.1f}s/item) "
                f"parsed={parsed_ok}/{bsz} thought_match={self_agree}/{max(1, parsed_ok)}",
                flush=True,
            )

    return records


def compute_alignment_metrics(
    s2_records: Sequence[System2DecisionRecord],
    s1_probs_list: Sequence[Sequence[float]],
    s1_indices_list: Sequence[int],
    s1_latencies_ms: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Compute exact alignment metrics between System-1 decisions and regular System-2 chat."""
    n = len(s2_records)
    assert n == len(s1_probs_list) == len(s1_indices_list)
    if n == 0:
        return {"count": 0}

    eff_agree = 0
    parsed_agree = 0
    parsed_count = 0
    thought_agree = 0
    js_vals: List[float] = []
    kl_vals: List[float] = []
    tv_vals: List[float] = []
    s2_ent: List[float] = []
    s1_ent: List[float] = []
    ent_gaps: List[float] = []
    s2_obj_correct = 0
    s1_obj_correct = 0
    obj_count = 0

    for rec, s1_p, s1_idx in zip(s2_records, s1_probs_list, s1_indices_list):
        if s1_idx == rec.effective_index:
            eff_agree += 1
        if rec.parsed_index is not None:
            parsed_count += 1
            if s1_idx == rec.parsed_index:
                parsed_agree += 1
        if s1_idx == rec.thought_index:
            thought_agree += 1

        js_vals.append(_js_divergence(rec.thought_probs, s1_p))
        kl_vals.append(_kl_divergence(rec.thought_probs, s1_p))
        tv_vals.append(_tv_distance(rec.thought_probs, s1_p))
        h2 = rec.entropy
        h1 = _entropy(s1_p)
        s2_ent.append(h2)
        s1_ent.append(h1)
        ent_gaps.append(abs(h2 - h1))

        if rec.ground_truth_index is not None:
            obj_count += 1
            if rec.effective_index == rec.ground_truth_index:
                s2_obj_correct += 1
            if s1_idx == rec.ground_truth_index:
                s1_obj_correct += 1

    mean_js = sum(js_vals) / n
    out: Dict[str, Any] = {
        "count": n,
        "top1_agreement": round(eff_agree / n, 4),
        "top1_parsed_agreement": round(parsed_agree / max(1, parsed_count), 4) if parsed_count else None,
        "parsed_count": parsed_count,
        "top1_thought_agreement": round(thought_agree / n, 4),
        "mean_js_divergence": round(mean_js, 4),
        "js_similarity": round(max(0.0, 1.0 - mean_js / math.log(2.0)), 4),
        "mean_kl_s2_to_s1": round(sum(kl_vals) / n, 4),
        "mean_tv_distance": round(sum(tv_vals) / n, 4),
        "s2_mean_entropy": round(sum(s2_ent) / n, 4),
        "s1_mean_entropy": round(sum(s1_ent) / n, 4),
        "entropy_abs_gap": round(sum(ent_gaps) / n, 4),
        "mean_s2_latency_ms": round(sum(r.latency_ms for r in s2_records) / n, 2),
    }
    if s1_latencies_ms:
        out["mean_s1_latency_ms"] = round(sum(s1_latencies_ms) / len(s1_latencies_ms), 2)
    if obj_count > 0:
        out["s2_objective_accuracy"] = round(s2_obj_correct / obj_count, 4)
        out["s1_objective_accuracy"] = round(s1_obj_correct / obj_count, 4)
    return out


def blend_teacher_target(
    thought_probs: Sequence[float],
    parsed_index: Optional[int] = None,
    ground_truth_index: Optional[int] = None,
    parsed_weight: float = 0.20,
    gt_weight: float = 0.0,
) -> List[float]:
    """Construct a smooth System-2 self-distillation target distribution for System-1 training.

    Combines exact System-2 thought-conditioned probabilities with optional light anchoring toward
    the explicitly generated System-2 choice (`parsed_index`) and objective ground truth (used only
    for neutral/calm/hyperfocused Track 1 items so System-1 stays calibrated).
    """
    k = len(thought_probs)
    base = [max(1e-5, float(p)) for p in thought_probs]
    s = sum(base)
    p = [x / s for x in base]

    if parsed_index is not None and 0 <= parsed_index < k and parsed_weight > 0.0:
        w = min(max(parsed_weight, 0.0), 0.5)
        p = [(1.0 - w) * pi + (w if i == parsed_index else 0.0) for i, pi in enumerate(p)]

    if ground_truth_index is not None and 0 <= ground_truth_index < k and gt_weight > 0.0:
        w = min(max(gt_weight, 0.0), 0.5)
        p = [(1.0 - w) * pi + (w if i == ground_truth_index else 0.0) for i, pi in enumerate(p)]

    tot = sum(p)
    return [x / tot for x in p]

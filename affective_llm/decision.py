"""System-1 Affective Decision Model Engine (prefix-free suffix-trie readout).

Turns AffectiveQwen3ForCausalLM into a typed probabilistic decision model with zero
autoregressive prose generation:
  - Question types: Choice (1 of K), Noul (binary yes/no), Score (ordinal scale).
  - Shared-state KV-cache prefill + parallel prefix-free suffix-trie scoring (`1]`..`K]`).
  - Fully differentiable candidate log-probabilities for Stage-2b decision model fine-tuning
    (supporting both hard ground-truth labels and soft emotion-biased target distributions).
  - Calibration metrics: Brier score, Expected Calibration Error (ECE), NLL, entropy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

QuestionType = Literal["choice", "noul", "score"]
QUESTION_TYPE_TO_IDX: Dict[str, int] = {"choice": 0, "noul": 1, "score": 2}


# ---------------------------------------------------------------------------
# Typed Decision Model Question & Result Schemas
# ---------------------------------------------------------------------------


@dataclass
class ChoiceQuestion:
    """Select one option from an arbitrary list of K >= 2 candidates."""

    id: str
    prompt: str
    options: List[str]
    type: Literal["choice"] = "choice"

    def __post_init__(self) -> None:
        if len(self.options) < 2:
            raise ValueError(f"ChoiceQuestion '{self.id}' requires at least 2 options.")

    @property
    def candidate_labels(self) -> List[str]:
        return list(self.options)


@dataclass
class NoulQuestion:
    """Binary yes/no verification returning P(yes) and boolean answer."""

    id: str
    prompt: str
    yes_label: str = "Yes"
    no_label: str = "No"
    type: Literal["noul"] = "noul"

    @property
    def candidate_labels(self) -> List[str]:
        return [self.yes_label, self.no_label]


@dataclass
class ScoreQuestion:
    """Ordinal rating over L >= 2 ordered levels returning distribution + expected score."""

    id: str
    prompt: str
    levels: List[str]
    values: Optional[List[float]] = None
    type: Literal["score"] = "score"

    def __post_init__(self) -> None:
        if len(self.levels) < 2:
            raise ValueError(f"ScoreQuestion '{self.id}' requires at least 2 ordered levels.")
        if self.values is not None and len(self.values) != len(self.levels):
            raise ValueError(
                f"ScoreQuestion '{self.id}': values length ({len(self.values)}) "
                f"must match levels length ({len(self.levels)})."
            )

    @property
    def candidate_labels(self) -> List[str]:
        return list(self.levels)

    @property
    def numeric_values(self) -> List[float]:
        if self.values is not None:
            return [float(v) for v in self.values]
        return [float(i + 1) for i in range(len(self.levels))]


DecisionQuestion = Union[ChoiceQuestion, NoulQuestion, ScoreQuestion]


def question_from_dict(item: Union[DecisionQuestion, Dict[str, Any]], default_id: str = "q0") -> DecisionQuestion:
    """Coerce a dict or typed question dataclass into a DecisionQuestion."""
    if isinstance(item, (ChoiceQuestion, NoulQuestion, ScoreQuestion)):
        return item
    q_type = str(item.get("type", "choice")).lower().strip()
    q_id = str(item.get("id") or default_id)
    prompt = str(item.get("prompt") or item.get("question") or "").strip()
    if not prompt:
        raise ValueError(f"Question '{q_id}' is missing a non-empty 'prompt'.")
    if q_type == "choice":
        opts = [str(o) for o in item.get("options", [])]
        return ChoiceQuestion(id=q_id, prompt=prompt, options=opts)
    if q_type == "noul":
        return NoulQuestion(
            id=q_id,
            prompt=prompt,
            yes_label=str(item.get("yes_label", "Yes")),
            no_label=str(item.get("no_label", "No")),
        )
    if q_type == "score":
        levels = [str(lv) for lv in item.get("levels", [])]
        vals = item.get("values")
        return ScoreQuestion(
            id=q_id,
            prompt=prompt,
            levels=levels,
            values=[float(v) for v in vals] if vals is not None else None,
        )
    raise ValueError(f"Unknown question type '{q_type}'. Expected one of: choice, noul, score.")


@dataclass
class QuestionDecision:
    """Structured probabilistic output for a single typed decision question."""

    id: str
    type: QuestionType
    answer: Any
    answer_index: int
    confidence: float
    probabilities: Dict[str, float]
    entropy: float
    raw_log_probs: List[float]
    yes_probability: Optional[float] = None
    expected_score: Optional[float] = None
    normalized_score: Optional[float] = None
    sampled: bool = False

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "id": self.id,
            "type": self.type,
            "answer": self.answer,
            "answer_index": self.answer_index,
            "confidence": round(float(self.confidence), 6),
            "probabilities": {k: round(float(v), 6) for k, v in self.probabilities.items()},
            "entropy": round(float(self.entropy), 6),
            "raw_log_probs": [round(float(x), 4) for x in self.raw_log_probs],
            "sampled": self.sampled,
        }
        if self.yes_probability is not None:
            out["yes_probability"] = round(float(self.yes_probability), 6)
        if self.expected_score is not None:
            out["expected_score"] = round(float(self.expected_score), 6)
        if self.normalized_score is not None:
            out["normalized_score"] = round(float(self.normalized_score), 6)
        return out


@dataclass
class DecisionResult:
    """End-to-end result of a System-1 affective decision call."""

    decisions: List[QuestionDecision]
    state: Dict[str, Any]
    pacing: Dict[str, Any]
    lora_telemetry: Dict[str, Any]
    decision_adapter_active: bool
    latent_jumps: int
    trigger_appraised: bool
    include_trigger_in_context: bool
    latency_ms: float
    architecture: str = "lg_fwt_decision_system1"

    def by_id(self) -> Dict[str, QuestionDecision]:
        return {d.id: d for d in self.decisions}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decisions": [d.to_dict() for d in self.decisions],
            "state": self.state,
            "pacing": self.pacing,
            "lora_telemetry": self.lora_telemetry,
            "decision_adapter_active": self.decision_adapter_active,
            "latent_jumps": self.latent_jumps,
            "trigger_appraised": self.trigger_appraised,
            "include_trigger_in_context": self.include_trigger_in_context,
            "latency_ms": round(float(self.latency_ms), 2),
            "architecture": self.architecture,
        }


# ---------------------------------------------------------------------------
# Prompt Formatting (Shared State Prefix + Per-Question Suffix)
# ---------------------------------------------------------------------------


DEFAULT_DECISION_SYSTEM = (
    "You are a structured decision engine. Evaluate the given context and select the single "
    "most appropriate option identifier."
)

CHAT_ALIGNED_DECISION_SYSTEM = (
    "You are responding honestly in the moment based on how you genuinely feel right now. "
    "Think briefly, then commit to exactly one option and end your reply with `Answer: [k]`."
)


def format_state_prefix(
    state_context: str,
    trigger_message: Optional[str] = None,
    include_trigger_in_context: bool = False,
    system_instruction: Optional[str] = None,
    use_chat_template: bool = False,
) -> str:
    """Format the shared context prefix (prefilled once across all questions in a call)."""
    if use_chat_template:
        sys_line = (system_instruction or CHAT_ALIGNED_DECISION_SYSTEM).strip()
        user_parts: List[str] = []
        if include_trigger_in_context and trigger_message:
            user_parts.append(f"Message just sent to you:\n{trigger_message.strip()}")
        user_parts.append(f"Situation:\n{state_context.strip()}")
        return f"<|im_start|>system\n{sys_line}<|im_end|>\n<|im_start|>user\n" + "\n\n".join(user_parts)

    sys_line = (system_instruction or DEFAULT_DECISION_SYSTEM).strip()
    parts = [sys_line, "", "Context:", state_context.strip()]
    if include_trigger_in_context and trigger_message:
        parts.extend(["", "Recent message:", trigger_message.strip()])
    return "\n".join(parts) + "\n"


def format_question_suffix(
    question: DecisionQuestion,
    answer_prefix: str = "Best answer: [",
    use_chat_template: bool = False,
) -> str:
    """Format the question and numbered options ending in an open bracket `[`."""
    labels = question.candidate_labels
    n_opts = len(labels)
    if use_chat_template:
        lines = ["", "", f"Question ({question.type}): {question.prompt.strip()}", "Options:"]
        for idx, label in enumerate(labels, start=1):
            lines.append(f"[{idx}] {label}")
        lines.append("")
        lines.append(
            f"Respond briefly with your real decision and end with `Answer: [k]` (1..{n_opts})."
            f"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{answer_prefix}"
        )
        return "\n".join(lines)

    lines = ["", f"Question ({question.type}): {question.prompt.strip()}", "Options:"]
    for idx, label in enumerate(labels, start=1):
        lines.append(f"[{idx}] {label}")
    lines.append(answer_prefix)
    return "\n".join(lines)


def format_decision_prompt(
    state_context: str,
    question: DecisionQuestion,
    trigger_message: Optional[str] = None,
    include_trigger_in_context: bool = False,
    answer_prefix: str = "Best answer: [",
    system_instruction: Optional[str] = None,
    use_chat_template: bool = False,
) -> str:
    """Build a complete single-question decision prompt."""
    return format_state_prefix(
        state_context=state_context,
        trigger_message=trigger_message,
        include_trigger_in_context=include_trigger_in_context,
        system_instruction=system_instruction,
        use_chat_template=use_chat_template,
    ) + format_question_suffix(
        question,
        answer_prefix=answer_prefix,
        use_chat_template=use_chat_template,
    )


# ---------------------------------------------------------------------------
# Prefix-Free Suffix Trie Construction & KV-Cache Helpers
# ---------------------------------------------------------------------------


def encode_suffix_tokens(tokenizer: Any, text: str) -> List[int]:
    """Tokenize a short candidate suffix without adding BOS/EOS special tokens."""
    if hasattr(tokenizer, "encode"):
        try:
            toks = tokenizer.encode(text, add_special_tokens=False)
            if toks:
                return [int(t) for t in toks]
        except TypeError:
            toks = tokenizer.encode(text)
            if toks:
                return [int(t) for t in toks]
    enc = tokenizer(text, add_special_tokens=False)
    ids = enc["input_ids"]
    if isinstance(ids, torch.Tensor):
        ids = ids.reshape(-1).tolist()
    elif ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(t) for t in ids]


@dataclass
class _TrieNode:
    children: Dict[int, "_TrieNode"] = field(default_factory=dict)
    option_idx: Optional[int] = None


class CandidateSuffixTrie:
    """Prefix-free suffix trie over bracketed option identifiers (`1]`, `2]`, ..., `K]`).

    Because every identifier terminates with `]`, no candidate sequence is a prefix of
    another (e.g., `1]` vs `12]`), allowing exact multi-token probability scoring in
    at most max_len(identifier) batched forward steps after one shared prefill.
    """

    def __init__(self, num_options: int, tokenizer: Any, suffix_close: str = "]"):
        if num_options < 2:
            raise ValueError("CandidateSuffixTrie requires num_options >= 2.")
        self.num_options = num_options
        self.suffix_close = suffix_close
        self.root = _TrieNode()
        self.candidate_token_seqs: List[List[int]] = []

        for opt_idx in range(num_options):
            suffix_str = f"{opt_idx + 1}{suffix_close}"
            toks = encode_suffix_tokens(tokenizer, suffix_str)
            if not toks:
                raise ValueError(f"Tokenizer produced empty tokens for candidate '{suffix_str}'.")
            self.candidate_token_seqs.append(toks)
            node = self.root
            for tok in toks:
                if tok not in node.children:
                    node.children[tok] = _TrieNode()
                node = node.children[tok]
            if node.option_idx is not None:
                raise ValueError(
                    f"Candidate collision in suffix trie for '{suffix_str}' (tokens={toks})."
                )
            node.option_idx = opt_idx

        self.max_depth = max(len(seq) for seq in self.candidate_token_seqs)


def _extract_kv_pairs(past_key_values: Any) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], bool]:
    """Extract per-layer (key, value) tensors across transformers 4.x, 5.x, and legacy tuples."""
    if past_key_values is None:
        return [], False
    # transformers >= 5.x DynamicCache with .layers[i].keys / .values
    if hasattr(past_key_values, "layers") and isinstance(past_key_values.layers, list):
        pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for layer in past_key_values.layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if k is not None and v is not None:
                pairs.append((k, v))
        return pairs, True
    # transformers 4.x DynamicCache with .key_cache / .value_cache
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        return list(zip(past_key_values.key_cache, past_key_values.value_cache)), True
    # Legacy tuple of (k, v)
    return [(k, v) for (k, v) in past_key_values], False


def _clone_hybrid_dynamic_cache(past_key_values: Any, batch_indices: torch.Tensor) -> Any:
    """Clone a transformers 5.x DynamicCache supporting both DynamicLayer and LinearAttentionLayer."""
    from transformers.cache_utils import DynamicCache

    new_cache = DynamicCache()
    new_cache.layers = []
    for layer in past_key_values.layers:
        if hasattr(layer, "keys") and hasattr(layer, "values"):
            new_layer = type(layer)()
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if k is not None and v is not None:
                idx = batch_indices.to(device=k.device, dtype=torch.long)
                new_layer.keys = k.index_select(0, idx).clone()
                new_layer.values = v.index_select(0, idx).clone()
                if hasattr(layer, "is_initialized"):
                    new_layer.is_initialized = bool(layer.is_initialized)
                if hasattr(layer, "device"):
                    new_layer.device = k.device
                if hasattr(layer, "dtype"):
                    new_layer.dtype = k.dtype
            new_cache.layers.append(new_layer)
        elif hasattr(layer, "conv_states") and hasattr(layer, "recurrent_states"):
            new_layer = type(layer)(number_of_states=getattr(layer, "number_of_states", 1))
            for attr_name in (
                "is_conv_states_initialized",
                "is_recurrent_states_initialized",
                "has_previous_state",
                "conv_kernel_size",
            ):
                if hasattr(layer, attr_name):
                    setattr(new_layer, attr_name, dict(getattr(layer, attr_name)))
            for attr_name in ("device", "dtype", "record_past"):
                if hasattr(layer, attr_name):
                    setattr(new_layer, attr_name, getattr(layer, attr_name))
            if hasattr(layer, "cumulative_length_linear") and torch.is_tensor(layer.cumulative_length_linear):
                new_layer.cumulative_length_linear = layer.cumulative_length_linear.clone()
            new_layer.conv_states = {}
            for s_idx, t in layer.conv_states.items():
                if torch.is_tensor(t):
                    idx = batch_indices.to(device=t.device, dtype=torch.long)
                    new_layer.conv_states[s_idx] = t.index_select(0, idx).clone()
                else:
                    new_layer.conv_states[s_idx] = t
            new_layer.recurrent_states = {}
            for s_idx, t in layer.recurrent_states.items():
                if torch.is_tensor(t):
                    idx = batch_indices.to(device=t.device, dtype=torch.long)
                    new_layer.recurrent_states[s_idx] = t.index_select(0, idx).clone()
                elif isinstance(t, list):
                    new_layer.recurrent_states[s_idx] = [
                        x.index_select(0, batch_indices.to(device=x.device, dtype=torch.long)).clone()
                        if torch.is_tensor(x)
                        else x
                        for x in t
                    ]
                else:
                    new_layer.recurrent_states[s_idx] = t
            new_cache.layers.append(new_layer)
        else:
            new_cache.layers.append(layer)
    return new_cache


def select_and_clone_kv_cache(past_key_values: Any, batch_indices: torch.Tensor) -> Any:
    """Create a fresh, unaliased KV-cache selecting batch entries `batch_indices` along dim 0.

    Safe across transformers 4.x and 5.x DynamicCache (including hybrid Qwen3.5 LinearAttentionLayer
    + DynamicLayer caches) as well as legacy tuple caches, preserving autograd graphs.
    """
    if (
        past_key_values is not None
        and hasattr(past_key_values, "layers")
        and isinstance(past_key_values.layers, list)
        and any(hasattr(lay, "recurrent_states") for lay in past_key_values.layers)
    ):
        return _clone_hybrid_dynamic_cache(past_key_values, batch_indices)

    pairs, is_cache_obj = _extract_kv_pairs(past_key_values)
    if not pairs:
        return None
    selected = [
        (
            k.index_select(0, batch_indices.to(k.device)).clone(),
            v.index_select(0, batch_indices.to(v.device)).clone(),
        )
        for (k, v) in pairs
    ]
    if is_cache_obj:
        from transformers.cache_utils import DynamicCache

        new_cache = DynamicCache()
        for layer_idx, (k, v) in enumerate(selected):
            new_cache.update(k, v, layer_idx)
        return new_cache
    return tuple(selected)


def kv_cache_seq_len(past_key_values: Any) -> int:
    """Return sequence length stored in a KV-cache across transformers 4.x/5.x/tuples."""
    if past_key_values is None:
        return 0
    if hasattr(past_key_values, "get_seq_length"):
        val = past_key_values.get_seq_length()
        return int(val.item()) if torch.is_tensor(val) else int(val)
    pairs, _ = _extract_kv_pairs(past_key_values)
    if not pairs:
        return 0
    return int(pairs[0][0].shape[2])


def build_question_decision(
    question: DecisionQuestion,
    candidate_log_probs: torch.Tensor,  # [K]
    do_sample: bool = False,
    sampling_temperature: float = 1.0,
) -> QuestionDecision:
    """Convert raw candidate log-probabilities [K] into a typed QuestionDecision."""
    lp = candidate_log_probs.detach().float()
    probs_t = torch.softmax(lp, dim=-1)
    probs_list = [float(x) for x in probs_t.tolist()]
    raw_lp_list = [float(x) for x in lp.tolist()]
    entropy = float(-(probs_t * probs_t.clamp(min=1e-12).log()).sum().item())

    if do_sample:
        temp = max(0.05, float(sampling_temperature))
        sample_probs = torch.softmax(lp / temp, dim=-1)
        answer_idx = int(torch.multinomial(sample_probs, 1).item())
    else:
        answer_idx = int(torch.argmax(probs_t).item())

    labels = question.candidate_labels
    prob_map = {label: probs_list[i] for i, label in enumerate(labels)}
    confidence = probs_list[answer_idx]

    yes_prob: Optional[float] = None
    expected_score: Optional[float] = None
    normalized_score: Optional[float] = None

    if isinstance(question, NoulQuestion):
        yes_prob = probs_list[0]
        answer: Any = bool(answer_idx == 0)
    elif isinstance(question, ScoreQuestion):
        vals = question.numeric_values
        expected_score = sum(p * v for p, v in zip(probs_list, vals))
        v_min, v_max = min(vals), max(vals)
        denom = (v_max - v_min) if abs(v_max - v_min) > 1e-8 else 1.0
        normalized_score = (expected_score - v_min) / denom
        answer = labels[answer_idx]
    else:
        answer = labels[answer_idx]

    return QuestionDecision(
        id=question.id,
        type=question.type,
        answer=answer,
        answer_index=answer_idx,
        confidence=confidence,
        probabilities=prob_map,
        entropy=entropy,
        raw_log_probs=raw_lp_list,
        yes_probability=yes_prob,
        expected_score=expected_score,
        normalized_score=normalized_score,
        sampled=do_sample,
    )


# ---------------------------------------------------------------------------
# Tree-Factorized Listwise Loss & Calibration Metrics
# ---------------------------------------------------------------------------


def tree_listwise_loss(
    candidate_log_probs: torch.Tensor,  # [B, K]
    targets: torch.Tensor,  # LongTensor[B] (hard labels) or FloatTensor[B, K] (soft dist)
) -> torch.Tensor:
    """Tree-factorized listwise cross-entropy over candidate suffix log-probabilities.

    Works seamlessly for both:
      - Track 1 (objective ground-truth): hard integer indices `targets: [B]`
      - Track 2 (affective directional bias): soft probability distributions `targets: [B, K]`
    """
    log_p = F.log_softmax(candidate_log_probs.float(), dim=-1)
    if targets.ndim == 1 or targets.dtype in (torch.int64, torch.int32, torch.long):
        return F.nll_loss(log_p, targets.long().to(log_p.device))
    tgt = targets.float().to(log_p.device)
    tgt = tgt / tgt.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    return -(tgt * log_p).sum(dim=-1).mean()


def compute_brier_score(probs_list: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    """Multi-class Brier score (lower is better; 0.0 is perfect calibration)."""
    if not probs_list:
        return 0.0
    total = 0.0
    for probs, y in zip(probs_list, labels):
        for k, p in enumerate(probs):
            target = 1.0 if k == y else 0.0
            total += (float(p) - target) ** 2
    return total / float(len(probs_list))


def compute_nll(probs_list: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    """Mean negative log-likelihood (nats; lower is better)."""
    if not probs_list:
        return 0.0
    total = 0.0
    for probs, y in zip(probs_list, labels):
        p_y = max(1e-12, float(probs[y]))
        total += -math.log(p_y)
    return total / float(len(probs_list))


def compute_ece(
    probs_list: Sequence[Sequence[float]],
    labels: Sequence[int],
    n_bins: int = 10,
) -> float:
    """Top-1 Expected Calibration Error (lower is better)."""
    if not probs_list:
        return 0.0
    n = len(probs_list)
    bin_sums_conf = [0.0] * n_bins
    bin_sums_acc = [0.0] * n_bins
    bin_counts = [0] * n_bins
    for probs, y in zip(probs_list, labels):
        pred = max(range(len(probs)), key=lambda i: probs[i])
        conf = float(probs[pred])
        acc = 1.0 if pred == y else 0.0
        b = min(n_bins - 1, max(0, int(conf * n_bins)))
        bin_sums_conf[b] += conf
        bin_sums_acc[b] += acc
        bin_counts[b] += 1
    ece = 0.0
    for b in range(n_bins):
        if bin_counts[b] > 0:
            avg_conf = bin_sums_conf[b] / bin_counts[b]
            avg_acc = bin_sums_acc[b] / bin_counts[b]
            ece += (bin_counts[b] / float(n)) * abs(avg_conf - avg_acc)
    return ece


def summarize_calibration(
    probs_list: Sequence[Sequence[float]],
    labels: Sequence[int],
    n_bins: int = 10,
) -> Dict[str, float]:
    """Compute accuracy, mean confidence, overconfidence gap, Brier, ECE, NLL, and mean entropy."""
    if not probs_list:
        return {
            "count": 0,
            "accuracy": 0.0,
            "mean_confidence": 0.0,
            "overconfidence_gap": 0.0,
            "brier": 0.0,
            "ece": 0.0,
            "nll": 0.0,
            "mean_entropy": 0.0,
        }
    n = len(probs_list)
    correct = 0
    conf_sum = 0.0
    ent_sum = 0.0
    for probs, y in zip(probs_list, labels):
        pred = max(range(len(probs)), key=lambda i: probs[i])
        if pred == y:
            correct += 1
        conf_sum += float(probs[pred])
        ent_sum += -sum(max(1e-12, float(p)) * math.log(max(1e-12, float(p))) for p in probs)
    acc = correct / float(n)
    mean_conf = conf_sum / float(n)
    return {
        "count": n,
        "accuracy": round(acc, 4),
        "mean_confidence": round(mean_conf, 4),
        "overconfidence_gap": round(mean_conf - acc, 4),
        "brier": round(compute_brier_score(probs_list, labels), 4),
        "ece": round(compute_ece(probs_list, labels, n_bins=n_bins), 4),
        "nll": round(compute_nll(probs_list, labels), 4),
        "mean_entropy": round(ent_sum / float(n), 4),
    }

"""End-to-end unit & integration tests for the 12D / 18-State / 12-Mechanism AffectiveLLM
on a miniature Qwen3ForCausalLM architecture.
"""

from __future__ import annotations

import os
import tempfile

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from affective_llm.config import AffectiveConfig
from affective_llm.data import (
    build_eval_benchmark_problems,
    build_stage0_probing_corpus,
    build_stage1_trajectories,
    build_stage2_dataset,
)
from affective_llm.manifold import EMOTION_ANCHORS, AffectiveDynamics, AffectiveState
from affective_llm.mechanisms import (
    AffectiveNoveltyRepetitionProcessor,
    ConfidenceLogitsProcessor,
    DepletionEOSLogitsProcessor,
    ThinkBudgetLogitsProcessor,
    build_affective_attention_bias,
    compute_pacing_plan,
)
from affective_llm.model import AffectiveLLM, split_thinking_and_response


class DummyQwen3Tokenizer:
    """Minimal deterministic tokenizer supporting <think> and </think> for CPU tests."""

    def __init__(self, vocab_size: int = 256):
        self.vocab_size = vocab_size
        self.eos_token = "</s>"
        self.eos_token_id = 2
        self.pad_token = "<pad>"
        self.pad_token_id = 0
        self.unk_token_id = 1
        self.think_start_id = 10
        self.think_end_id = 11
        self.chat_template = None

    def convert_tokens_to_ids(self, token: str) -> int:
        if token == "<think>":
            return self.think_start_id
        if token == "</think>":
            return self.think_end_id
        return self.unk_token_id

    def _encode_str(self, text: str, max_length: int = 512) -> list[int]:
        ids = [12 + (ord(c) % (self.vocab_size - 16)) for c in text[: max_length - 2]]
        return ids or [12]

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        truncation: bool = True,
        max_length: int = 512,
        add_special_tokens: bool = True,
    ):
        ids = self._encode_str(text, max_length=max_length)
        if return_tensors == "pt":
            t = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def decode(self, token_ids, skip_special_tokens: bool = False) -> str:
        toks = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)
        out = []
        for tid in toks:
            if tid == self.think_start_id:
                out.append("<think>")
            elif tid == self.think_end_id:
                out.append("</think>")
            elif tid == self.eos_token_id:
                if not skip_special_tokens:
                    out.append(self.eos_token)
            else:
                out.append(chr(65 + (tid % 26)))
        return "".join(out)


def make_mini_qwen3() -> tuple[Qwen3ForCausalLM, DummyQwen3Tokenizer]:
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,  # 4 * 32 = 128 != hidden_size(64), matching Qwen3-4B!
        max_position_embeddings=512,
    )
    return Qwen3ForCausalLM(cfg), DummyQwen3Tokenizer(vocab_size=256)


def test_all_18_states_manifold_separation_and_inertia():
    assert len(EMOTION_ANCHORS) == 18
    cfg = AffectiveConfig().manifold
    dyn = AffectiveDynamics(cfg)

    # Every single one of the 18 anchors must resolve cleanly to itself as nearest & #1 blend
    for name in EMOTION_ANCHORS:
        st = AffectiveState.from_anchor(name, state_dim=cfg.state_dim)
        assert st.nearest_region() == name
        top3 = st.top_emotions(3)
        assert top3[0][0] == name and top3[0][1] > 0.35

    # Inertia check: cannot teleport from flustered to calm_flow in one turn
    flustered = AffectiveState.from_anchor("flustered", state_dim=cfg.state_dim)
    calm = AffectiveState.from_anchor("calm_flow", state_dim=cfg.state_dim)
    e_next, alpha = dyn(flustered.vector.unsqueeze(0), calm.vector.unsqueeze(0))
    assert (alpha >= cfg.min_alpha - 1e-5).all() and (alpha <= cfg.max_alpha + 1e-5).all()
    dist_before = torch.norm(flustered.vector[:8] - calm.vector[:8])
    dist_after = torch.norm(e_next[0, :8] - calm.vector[:8])
    assert dist_after < dist_before and dist_after > 0.5 * dist_before


def test_all_12_mechanisms_across_18_states():
    cfg = AffectiveConfig().mechanisms
    plans = {
        name: compute_pacing_plan(AffectiveState.from_anchor(name), cfg)
        for name in EMOTION_ANCHORS
    }

    # Mechanism 2: Chaotic jitter (flustered) vs creative PCA drift (awe/playful/curious)
    assert plans["flustered"].jitter_scale > plans["calm_flow"].jitter_scale * 5
    assert plans["awe_struck_wonder"].creative_drift_scale > plans["calm_flow"].creative_drift_scale * 2

    # Mechanism 3: Adaptive <think> budget: hyperfocus > calm > hubris/bored/anxious
    assert plans["hyperfocused_obsessive"].think_budget_tokens > plans["calm_flow"].think_budget_tokens
    assert plans["calm_flow"].think_budget_tokens > plans["proud_hubristic"].think_budget_tokens * 3
    assert plans["calm_flow"].think_budget_tokens > plans["bored_apathetic"].think_budget_tokens * 4

    # Mechanism 4: Attention sharpness (tunnel vision vs divergent diffusion)
    assert plans["paranoid_suspicious"].attn_sharpness > 1.20
    assert plans["angry_defensive"].attn_sharpness > 1.20
    assert plans["awe_struck_wonder"].attn_sharpness < 0.95
    assert plans["curious_exploratory"].attn_sharpness < 0.96

    # Mechanism 5: Nostalgia primacy bias vs Anger recency bias
    assert plans["nostalgic_melancholic"].primacy_bias > 1.0
    assert plans["angry_defensive"].recency_bias > plans["nostalgic_melancholic"].recency_bias

    # Mechanism 6: Paranoid/angry salience lock-on (>0) vs Contempt suppression (<0)
    assert plans["paranoid_suspicious"].salience_bias > 1.5
    assert plans["disgusted_contemptuous"].salience_bias < -0.2

    # Mechanism 7: Reasoning head dampening (fluster) vs amplification (hyperfocus)
    assert plans["flustered"].head_dampen_gain < 0.55
    assert plans["hyperfocused_obsessive"].head_dampen_gain > 1.03

    # Mechanism 8: Refinement scaling: early-exit (excited/bored/hubris) vs scrutiny (hyperfocus/paranoid)
    assert plans["hyperfocused_obsessive"].refinement_scale > 1.03
    assert plans["anxious_rushed"].refinement_scale < 0.85

    # Mechanism 9: MLP effort gating: boredom/depletion throttle (<0.90) vs hyperfocus boost (>1.01)
    assert plans["bored_apathetic"].mlp_effort_scale < 0.90
    assert plans["hyperfocused_obsessive"].mlp_effort_scale > 1.01

    # Mechanism 10: Confidence calibration: hubris overconfidence (>1.15) vs shame self-doubt (<0.88)
    assert plans["proud_hubristic"].confidence_scale > 1.15
    assert plans["ashamed_guilty"].confidence_scale < 0.88

    # Mechanism 11: Novelty boost & anti-cliché repetition (curious/playful/awe) vs bored flatness
    assert plans["curious_exploratory"].repetition_penalty > 1.12
    assert plans["playful_mischievous"].novelty_boost > 0.30
    assert plans["bored_apathetic"].repetition_penalty < 1.0

    # Mechanism 12: Bidirectional EOS bias (depleted/bored terse >0 vs playful/excited eager <0)
    assert plans["depleted_sad"].eos_bias > 1.2
    assert plans["bored_apathetic"].eos_bias > 1.0
    assert plans["playful_mischievous"].eos_bias < -0.2


def test_logits_processors_and_primacy_contempt_attention_bias():
    # ThinkBudgetLogitsProcessor with sentence-boundary grace window
    proc = ThinkBudgetLogitsProcessor(
        think_start_id=10, think_end_id=11, think_budget=4, prompt_len=3, grace_tokens=6, sentence_end_ids={99}
    )
    # At gen_len=4 (within grace window, last token != 99): should NOT hard-chop mid-sentence
    seq_mid = torch.tensor([[20, 21, 22, 10, 30, 31, 32]])
    out_mid = proc(seq_mid, torch.zeros((1, 256)))
    assert not proc.was_truncated and not torch.isinf(out_mid[0, 12])
    # Once a sentence-end token (99) appears after budget, close </think> cleanly!
    seq_end = torch.tensor([[20, 21, 22, 10, 30, 31, 32, 99]])
    out_s = proc(seq_end, torch.zeros((1, 256)))
    assert proc.was_truncated and out_s[0, 11].item() == 0.0 and torch.isinf(out_s[0, 12])

    # Bidirectional EOS processor with post-</think> min_visible_tokens guard
    eos_guard = DepletionEOSLogitsProcessor(
        eos_token_id=2, max_eos_bias=2.0, prompt_len=3, ramp_tokens=10, think_start_id=10, think_end_id=11, min_visible_tokens=8
    )
    # 2 tokens after </think> -> EOS strongly suppressed (-1e4), preventing blank <|endoftext|>
    seq_just_closed = torch.tensor([[1, 2, 3, 10, 40, 11, 50, 51]])
    assert eos_guard(seq_just_closed, torch.zeros((1, 256)))[0, 2].item() < -1000.0
    # After min_visible_tokens + ramp_tokens visible tokens -> full positive EOS pressure
    seq_long_vis = torch.tensor([[1, 2, 3, 10, 11] + [50] * 18])
    assert eos_guard(seq_long_vis, torch.zeros((1, 256)))[0, 2].item() == pytest.approx(2.0, abs=1e-4)

    eos_neg = DepletionEOSLogitsProcessor(
        eos_token_id=2, max_eos_bias=-0.8, prompt_len=3, ramp_tokens=10, min_visible_tokens=0
    )
    assert eos_neg(torch.zeros((1, 5), dtype=torch.long), torch.zeros((1, 256)))[0, 2].item() < -0.5

    # ConfidenceLogitsProcessor
    base_logits = torch.tensor([[1.0, 2.0, 3.0]])
    assert ConfidenceLogitsProcessor(1.25)(torch.zeros((1, 1), dtype=torch.long), base_logits.clone())[0, 2].item() == pytest.approx(3.75)
    assert ConfidenceLogitsProcessor(0.80)(torch.zeros((1, 1), dtype=torch.long), base_logits.clone())[0, 2].item() == pytest.approx(2.40)

    # AffectiveNoveltyRepetitionProcessor boosts mid-tail ranks 3..32 and penalizes repeats
    scores = torch.arange(256, dtype=torch.float32).unsqueeze(0)
    ids = torch.tensor([[1, 2, 3, 255]])
    nov = AffectiveNoveltyRepetitionProcessor(repetition_penalty=1.25, novelty_boost=0.6, prompt_len=3)
    mod = nov(ids, scores.clone())
    assert mod[0, 255].item() < 255.0  # repeated top token penalized (255 -> 204)
    # After 255 drops to 204: rank 1 = 254, rank 2 = 253, rank 3 = 252 -> boosted by +0.6!
    assert mod[0, 252].item() == pytest.approx(252.6, abs=1e-4)

    # Nostalgia primacy bias puts higher weight on earliest token (k=0) than middle token (k=6)
    bias_primacy = build_affective_attention_bias(10, None, 0.0, 0.0, torch.device("cpu"), torch.float32, primacy_bias=2.0)
    assert bias_primacy is not None
    assert bias_primacy[0, 0, 9, 0].item() > bias_primacy[0, 0, 9, 6].item()

    # Contempt negative salience bias down-weights high-salience tokens relative to low-salience tokens
    sal = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    bias_contempt = build_affective_attention_bias(8, sal, 0.0, -1.5, torch.device("cpu"), torch.float32)
    assert bias_contempt is not None
    assert bias_contempt[0, 0, 7, 3].item() < bias_contempt[0, 0, 7, 1].item()


def test_dynamic_12basis_lora_and_mlp_effort_forward_hooks():
    model, tok = make_mini_qwen3()
    cfg = AffectiveConfig()
    agent = AffectiveLLM(model=model, tokenizer=tok, config=cfg)
    assert cfg.lora.num_bases == 12

    with torch.no_grad():
        for mods in agent.lora_controller.modules_by_layer.values():
            for m in mods:
                m.lora_B.normal_(std=0.05)

    # Verify distinct weight deltas between newly added emotions (e.g. curious vs paranoid vs hubris)
    sample_mod = next(iter(agent.lora_controller.modules_by_layer.values()))[0]
    agent.lora_controller.apply_state(AffectiveState.from_anchor("curious_exploratory").vector)
    dw_cur = sample_mod.effective_delta_weight().clone()
    agent.lora_controller.apply_state(AffectiveState.from_anchor("paranoid_suspicious").vector)
    dw_par = sample_mod.effective_delta_weight().clone()
    assert torch.norm(dw_cur - dw_par).item() > 1e-4

    # Forward pass across ALL 18 emotional states exercising all hooks (MLP effort, head scale, q_norm, jitter)
    ids = torch.randint(12, 200, (1, 10))
    for name in EMOTION_ANCHORS:
        st = AffectiveState.from_anchor(name)
        agent.lora_controller.apply_state(st.vector)
        agent.mechanisms.activate(st)
        out = agent.model(input_ids=ids, use_cache=False)
        assert torch.isfinite(out.logits).all()

    # Backprop gradient check through 12D router & 12 LoRA bases
    agent.mechanisms.deactivate()
    agent.lora_controller.apply_state(AffectiveState.from_anchor("proud_hubristic").vector)
    out = agent.model(input_ids=ids, labels=ids, use_cache=False)
    loss = out.loss + 0.05 * agent.lora_controller.orthogonality_loss()
    loss.backward()
    assert agent.lora_controller.router.weight_head.weight.grad.abs().sum().item() > 0


@pytest.mark.parametrize("kv_mode", ["sticky", "recompute"])
def test_end_to_end_multiturn_chat_and_checkpoint_roundtrip(kv_mode: str):
    model, tok = make_mini_qwen3()
    cfg = AffectiveConfig(kv_cache_mode=kv_mode)
    cfg.mechanisms.calm_think_budget = 16
    cfg.mechanisms.neutral_think_budget = 12
    cfg.mechanisms.hyperfocus_think_budget = 20
    agent = AffectiveLLM(model=model, tokenizer=tok, config=cfg)

    r1 = agent.chat_turn("Let's explore a fascinating pattern calmly.", do_sample=False)
    assert "blend" in r1.state and "novelty" in r1.state and "self_efficacy" in r1.state
    assert "mlp_effort_scale" in r1.pacing and "confidence_scale" in r1.pacing

    # Exercise nostalgia primacy + hubris confidence + curiosity novelty
    r2 = agent.chat_turn(
        "Remember Turn 1?",
        override_state=AffectiveState.from_anchor("nostalgic_melancholic"),
        do_sample=True,
    )
    assert r2.state["region"] == "nostalgic_melancholic"
    assert r2.pacing["primacy_bias"] > 1.0

    r3 = agent.chat_turn(
        "I bet you can nail this effortlessly!",
        override_state=AffectiveState.from_anchor("proud_hubristic"),
        do_sample=True,
    )
    assert r3.state["region"] == "proud_hubristic"
    assert r3.pacing["confidence_scale"] > 1.15

    with tempfile.TemporaryDirectory() as tmpdir:
        agent.save_affective_checkpoint(tmpdir)
        assert os.path.exists(os.path.join(tmpdir, "affective_weights.pt"))
        agent.load_affective_checkpoint(tmpdir)


def test_stage0_1_2_expanded_18state_training_dry_run():
    import sys

    scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    from stage0_probe import compute_unit_probe, estimate_reasoning_head_masks, extract_mean_hidden_by_layer
    from stage1_train_appraisal import cache_unique_hidden_states
    from stage2_train_dynamic_lora import compute_state_consistency_loss, encode_sft_example

    corpus = build_stage0_probing_corpus()
    for key in ["social_trust_high", "novelty_high", "temporal_past", "self_efficacy_high"]:
        assert len(corpus[key]) >= 6

    trajs = build_stage1_trajectories(num_trajectories=32, include_hf_datasets=False)
    assert len(trajs) == 32
    assert all(len(t.target_vadc) == 8 for tr in trajs for t in tr)

    s2 = build_stage2_dataset(num_examples=72, include_hf_gsm8k=False)
    assert len(s2) == 72
    assert {ex.state_name for ex in s2} == set(EMOTION_ANCHORS.keys())  # All 18 states covered!

    model, tok = make_mini_qwen3()
    cfg = AffectiveConfig()
    agent = AffectiveLLM(model=model, tokenizer=tok, config=cfg)

    # Stage 0: 8-axis probe extraction
    h_pos = extract_mean_hidden_by_layer(agent, corpus["novelty_high"][:2])
    h_neg = extract_mean_hidden_by_layer(agent, corpus["novelty_low"][:2])
    p_nov = compute_unit_probe(h_pos[1], h_neg[1])
    assert p_nov.shape == (64,)

    # Stage 1: 8D supervision + rumination_head
    rum_traj = next(tr for tr in trajs if any(t.kind == "rumination" for t in tr))
    h_cache = cache_unique_hidden_states(agent, [rum_traj])
    rum_turn = next(t for t in rum_traj if t.kind == "rumination")
    e0 = AffectiveState.neutral(cfg.manifold).vector.unsqueeze(0)
    tel = torch.tensor(rum_turn.self_telemetry, dtype=torch.float32).unsqueeze(0)
    target, _sal, rum = agent.appraisal(h_cache[rum_turn.text].unsqueeze(0), e0, self_telemetry=tel)
    e1, _ = agent.dynamics(e0, target, rum)
    loss_s1 = ((e1[:, :8] - torch.tensor(rum_turn.target_vadc[:8])) ** 2).mean()
    loss_s1.backward()
    assert agent.appraisal.rumination_head[0].weight.grad.abs().sum().item() > 0

    # Stage 2: 8D state-consistency loss
    ex = s2[7]
    input_ids, labels, prompt_len = encode_sft_example(agent, ex, max_length=512)
    e_vec = torch.zeros(cfg.manifold.state_dim, dtype=torch.float32)
    e_vec[:8] = torch.tensor(ex.state_vadc[:8], dtype=torch.float32)
    agent.mechanisms.deactivate()
    agent.lora_controller.apply_state(e_vec)
    out = agent.model(
        input_ids=input_ids.unsqueeze(0),
        labels=labels.unsqueeze(0),
        output_hidden_states=True,
        use_cache=False,
    )
    cons_loss = compute_state_consistency_loss(agent, out.hidden_states, prompt_len, e_vec)
    assert torch.isfinite(cons_loss) and cons_loss.item() >= 0.0

    th, resp = split_thinking_and_response("<think>check</think>42")
    assert th == "check" and resp == "42"

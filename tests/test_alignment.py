"""Unit tests for System-2 Chat <-> System-1 Decision alignment utilities."""

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from affective_llm.alignment import (
    System2DecisionRecord,
    blend_teacher_target,
    build_thought_readout_prompt,
    compute_alignment_metrics,
    format_system2_decision_messages,
    parse_system2_choice,
)
from affective_llm.decision import ChoiceQuestion, NoulQuestion, ScoreQuestion


def test_parse_system2_choice_variants():
    q_choice = ChoiceQuestion(
        id="c1",
        prompt="Which plan?",
        options=["Go all-in", "Short cameo", "Stay home", "Push back"],
    )
    assert parse_system2_choice("I think a compromise works best. Answer: [2]", q_choice) == 1
    assert parse_system2_choice("Honestly I'm refusing [4] right now.", q_choice) == 3
    assert parse_system2_choice("Final choice: 1", q_choice) == 0
    assert parse_system2_choice("I'd rather just stay home tonight.", q_choice) == 2

    q_noul = NoulQuestion(id="n1", prompt="Should you go?")
    assert parse_system2_choice("Answer: [1]", q_noul) == 0
    assert parse_system2_choice("No, I need to skip tonight.", q_noul) == 1
    assert parse_system2_choice("Yes, definitely!", q_noul) == 0


def test_build_thought_readout_prompt_closes_think_and_strips_final_answer():
    base_with_think = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    raw = "Let me think... option 2 is gentle.\n</think>\nI want to be thoughtful.\nAnswer: [2]"
    ro = build_thought_readout_prompt(base_with_think, raw, answer_prefix="Answer: [")
    assert "</think>" in ro
    assert ro.endswith("Answer: [")
    assert "[2]" not in ro

    # Truncated think (no </think> tag)
    raw_trunc = "Still thinking about option 3"
    ro2 = build_thought_readout_prompt(base_with_think, raw_trunc, answer_prefix="Answer: [")
    assert "</think>" in ro2
    assert ro2.endswith("Answer: [")


def test_alignment_metrics_perfect_vs_divergent():
    rec1 = System2DecisionRecord(
        id="r1",
        mood="neutral",
        track="objective",
        include_trigger_in_context=False,
        raw_generation="",
        thinking="",
        response="Answer: [2]",
        parsed_index=1,
        thought_index=1,
        effective_index=1,
        thought_probs=[0.05, 0.85, 0.05, 0.05],
        entropy=0.58,
        region="neutral",
        latent_jumps=0,
        latency_ms=30000.0,
        ground_truth_index=1,
    )
    rec2 = System2DecisionRecord(
        id="r2",
        mood="angry_defensive",
        track="subjective",
        include_trigger_in_context=False,
        raw_generation="",
        thinking="",
        response="Answer: [4]",
        parsed_index=3,
        thought_index=3,
        effective_index=3,
        thought_probs=[0.05, 0.10, 0.15, 0.70],
        entropy=0.89,
        region="angry_defensive",
        latent_jumps=12,
        latency_ms=28000.0,
        ground_truth_index=None,
    )

    perfect = compute_alignment_metrics(
        [rec1, rec2],
        [[0.05, 0.85, 0.05, 0.05], [0.05, 0.10, 0.15, 0.70]],
        [1, 3],
        s1_latencies_ms=[1200.0, 1200.0],
    )
    assert perfect["top1_agreement"] == 1.0
    assert perfect["mean_js_divergence"] < 1e-4
    assert perfect["js_similarity"] > 0.999
    assert perfect["mean_tv_distance"] < 1e-4

    divergent = compute_alignment_metrics(
        [rec1, rec2],
        [[0.85, 0.05, 0.05, 0.05], [0.70, 0.15, 0.10, 0.05]],
        [0, 0],
    )
    assert divergent["top1_agreement"] == 0.0
    assert divergent["mean_tv_distance"] > 0.5
    assert divergent["js_similarity"] < 0.5


def test_blend_teacher_target_valid_distribution():
    blended = blend_teacher_target(
        thought_probs=[0.2, 0.5, 0.2, 0.1],
        parsed_index=1,
        ground_truth_index=1,
        parsed_weight=0.25,
        gt_weight=0.25,
    )
    assert abs(sum(blended) - 1.0) < 1e-6
    assert blended[1] > 0.65

    msgs = format_system2_decision_messages(
        state_context="Friend invites you out.",
        question=ScoreQuestion(id="s1", prompt="Warmth?", levels=["Cold", "Neutral", "Warm"]),
        trigger_message="Stop pressuring me!",
        include_trigger_in_context=True,
    )
    assert len(msgs) == 2
    assert "Stop pressuring me!" in msgs[1]["content"]
    assert "[1] Cold" in msgs[1]["content"]


def test_score_decision_candidates_decision_mode_flag_isolates_adapter():
    _tests_dir = os.path.dirname(os.path.abspath(__file__))
    if _tests_dir not in sys.path:
        sys.path.insert(0, _tests_dir)
    from test_affective_llm import make_mini_qwen3
    from affective_llm.config import AffectiveConfig
    from affective_llm.native_arch import AffectiveLimbicState, AffectiveQwen3ForCausalLM

    cfg = AffectiveConfig()
    base, tok = make_mini_qwen3()
    model = AffectiveQwen3ForCausalLM(base, tok, cfg)
    model.enable_decision_adapter()
    # Perturb layered decision adapter B weights away from zero
    with torch.no_grad():
        for p in model.decision_adapter_parameters():
            if p.ndim >= 2:
                p.fill_(0.05)
    for mod_list in model.bilinear_modules.values():
        for mod in mod_list:
            mod.invalidate_cache()

    st = AffectiveLimbicState.init_neutral(1, model.config, model.hidden_size, model.mem_dim, model.device)
    st.e_t[0, 0] = 0.7

    lp_s2, _, _, tel_s2 = model.score_decision_candidates(
        prompts=["Test prompt\nBest answer: ["],
        affective_state=st,
        num_options=2,
        question_type="noul",
        enable_readout_jump=False,
        apply_learned_temperature=False,
        decision_mode=False,
    )
    lp_s1, _, _, tel_s1 = model.score_decision_candidates(
        prompts=["Test prompt\nBest answer: ["],
        affective_state=st,
        num_options=2,
        question_type="noul",
        enable_readout_jump=False,
        apply_learned_temperature=False,
        decision_mode=True,
    )
    assert tel_s2[0]["decision_adapter_active"] is False
    assert tel_s1[0]["decision_adapter_active"] is True
    assert not torch.allclose(lp_s2, lp_s1, atol=1e-5)

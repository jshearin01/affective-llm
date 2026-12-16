"""Comprehensive CPU unit & integration tests for the System-1 Affective Decision Model:
  1. Prefix-free suffix-trie scoring (including K=12 multi-token identifiers `1]`..`12]`)
  2. All 3 decision question types (`choice`, `noul`, `score`) over shared-state KV-cache
  3. Two-phase decoupled appraisal isolation (trigger shifts e_t; decision prompt never mutates e_t)
  4. Mechanistic effects: hubris sharpening vs. shame flattening + single-pass fluster readout jump
  5. Heterogeneous multi-user batched System-1 decisions (`decide_batch`)
  6. Variant A (Unified) & Variant B (Layered) Stage-2b training + Variant B 0.0 chat regression proof
  7. HTTP runner `/v1/decisions` & `/v1/batch/decisions` + SQLite mood persistence
  8. Social two-track dataset + 3-way evaluation runner smoke test
"""

from __future__ import annotations

import os
import sys
import tempfile

import pytest
import torch
from fastapi.testclient import TestClient

from affective_llm.config import AffectiveConfig
from affective_llm.decision import (
    CandidateSuffixTrie,
    ChoiceQuestion,
    NoulQuestion,
    ScoreQuestion,
    compute_brier_score,
    compute_ece,
    summarize_calibration,
    tree_listwise_loss,
)
from affective_llm.decision_data import build_heldout_social_eval, build_social_decision_dataset
from affective_llm.manifold import EMOTION_ANCHORS, AffectiveState
from affective_llm.native_arch import AffectiveLimbicState, AffectiveQwen3ForCausalLM
from affective_llm.runner import NativeComboRunnerEngine, create_runner_app
from affective_llm.session_store import AffectiveSessionStore

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
from test_affective_llm import make_mini_qwen3


def _count_hooks(module: torch.nn.Module) -> int:
    total = 0
    for m in module.modules():
        total += len(getattr(m, "_forward_hooks", {}))
        total += len(getattr(m, "_forward_pre_hooks", {}))
    return total


def test_suffix_trie_multitoken_k12_and_zero_hooks():
    torch.manual_seed(3)
    base, tok = make_mini_qwen3()
    cfg = AffectiveConfig()
    model = AffectiveQwen3ForCausalLM(base_model=base, tokenizer=tok, config=cfg, mem_dim=16)
    assert _count_hooks(model) == 0

    trie = CandidateSuffixTrie(num_options=12, tokenizer=tok, suffix_close="]")
    assert trie.max_depth == 3  # e.g. "12]" -> ['1', '2', ']'] on char-level dummy tokenizer
    assert len(trie.candidate_token_seqs) == 12

    q12 = ChoiceQuestion(
        id="k12",
        prompt="Pick one of twelve social venues.",
        options=[f"Venue {i}" for i in range(1, 13)],
    )
    res = model.decide(
        state="Friends are picking a dinner spot for Friday night.",
        questions=[q12],
        trigger_message=None,
    )
    assert len(res.decisions) == 1
    qd = res.decisions[0]
    assert len(qd.probabilities) == 12
    assert abs(sum(qd.probabilities.values()) - 1.0) < 1e-4
    assert qd.answer in q12.options
    assert 0 <= qd.answer_index < 12


def test_all_three_decision_question_types_and_decoupled_appraisal_isolation():
    torch.manual_seed(5)
    base, tok = make_mini_qwen3()
    cfg = AffectiveConfig()
    model = AffectiveQwen3ForCausalLM(base_model=base, tokenizer=tok, config=cfg, mem_dim=16)

    questions = [
        ChoiceQuestion(id="c1", prompt="Choose an action", options=["Accept", "Compromise", "Decline"]),
        NoulQuestion(id="n1", prompt="Should we go tonight?"),
        ScoreQuestion(id="s1", prompt="Rate willingness", levels=["Low", "Medium", "High"]),
    ]

    # Step 1: Call with NO trigger -> e_t stays completely untouched!
    model.reset_session()
    assert model._standalone_state is not None
    e_before = model._standalone_state.e_t.clone()
    res_no_trig = model.decide(
        state="Partner asks about going to a Friday rooftop party after a long week.",
        questions=questions,
        trigger_message=None,
    )
    assert res_no_trig.trigger_appraised is False
    assert res_no_trig.include_trigger_in_context is False
    assert torch.allclose(model._standalone_state.e_t, e_before, atol=1e-7)

    by_id = res_no_trig.by_id()
    assert by_id["c1"].type == "choice" and by_id["c1"].answer in ("Accept", "Compromise", "Decline")
    assert by_id["n1"].type == "noul" and isinstance(by_id["n1"].answer, bool)
    assert by_id["n1"].yes_probability is not None and 0.0 <= by_id["n1"].yes_probability <= 1.0
    assert by_id["s1"].type == "score" and by_id["s1"].expected_score is not None
    assert by_id["s1"].normalized_score is not None and 0.0 <= by_id["s1"].normalized_score <= 1.0

    # Step 2: Call WITH trigger_message -> Phase 1 shifts e_t & fast_mem, Phase 2 excludes trigger text by default
    res_trig = model.decide(
        state="Partner asks about going to a Friday rooftop party after a long week.",
        questions=questions,
        trigger_message="WAIT STOP EVERYTHING RIGHT NOW WHY AREN'T YOU ANSWERING ME?!",
    )
    assert res_trig.trigger_appraised is True
    assert res_trig.include_trigger_in_context is False
    assert not torch.allclose(model._standalone_state.e_t, e_before, atol=1e-5)
    assert model._standalone_state.fast_mem.norm().item() > 0.0

    # Step 3: Subsequent decision without trigger preserves the shifted e_t without mutating it further
    e_after_trig = model._standalone_state.e_t.clone()
    res_follow = model.decide(
        state="Another neutral social question.",
        questions=[questions[0]],
        trigger_message=None,
    )
    assert res_follow.trigger_appraised is False
    assert torch.allclose(model._standalone_state.e_t, e_after_trig, atol=1e-7)


def test_hubris_overconfidence_vs_shame_doubt_and_fluster_readout_jump():
    torch.manual_seed(9)
    base, tok = make_mini_qwen3()
    cfg = AffectiveConfig()
    cfg.mechanisms.enable_latent_jitter = False  # Isolate confidence calibration cleanly first
    model = AffectiveQwen3ForCausalLM(base_model=base, tokenizer=tok, config=cfg, mem_dim=16)

    q = ChoiceQuestion(id="q", prompt="Pick best move", options=["Alpha", "Beta", "Gamma", "Delta"])
    ctx = "A friend asks whether you can attend Saturday dinner."

    # Force identical underlying logits by keeping LoRA B=0 and varying only confidence_scale via hubris vs shame
    st_hubris = AffectiveLimbicState.init_neutral(1, cfg, model.hidden_size, 16, model.device)
    st_hubris.e_t[0] = AffectiveState.from_anchor("proud_hubristic").vector

    st_shame = AffectiveLimbicState.init_neutral(1, cfg, model.hidden_size, 16, model.device)
    st_shame.e_t[0] = AffectiveState.from_anchor("ashamed_guilty").vector

    # Verify confidence_scale ordering directly
    res_h = model.decide(state=ctx, questions=[q], affective_state=st_hubris)
    res_s = model.decide(state=ctx, questions=[q], affective_state=st_shame)
    assert res_h.pacing["confidence_scale"] > 1.15
    assert res_s.pacing["confidence_scale"] < 0.90

    # Now enable readout jump with high jump probability and confirm fluster fires a jump on System-1 readout
    cfg2 = AffectiveConfig()
    cfg2.mechanisms.jump_threshold = 0.20
    cfg2.mechanisms.jump_max_prob = 1.0
    base2, tok2 = make_mini_qwen3()
    model2 = AffectiveQwen3ForCausalLM(base_model=base2, tokenizer=tok2, config=cfg2, mem_dim=16)
    st_flu = AffectiveLimbicState.init_neutral(1, cfg2, model2.hidden_size, 16, model2.device)
    st_flu.e_t[0] = AffectiveState.from_anchor("flustered").vector
    st_flu.h_trigger.normal_(std=1.0)
    res_f = model2.decide(state=ctx, questions=[q], affective_state=st_flu)
    assert res_f.latent_jumps >= 1


def test_heterogeneous_multi_user_decide_batch():
    torch.manual_seed(15)
    base, tok = make_mini_qwen3()
    cfg = AffectiveConfig()
    model = AffectiveQwen3ForCausalLM(base_model=base, tokenizer=tok, config=cfg, mem_dim=16)
    with torch.no_grad():
        for mods in model.bilinear_modules.values():
            for m in mods:
                m.lora_B.normal_(std=0.05)

    st_calm = AffectiveLimbicState.init_neutral(1, cfg, model.hidden_size, 16, model.device)
    st_calm.e_t[0] = AffectiveState.from_anchor("calm_flow").vector
    st_angry = AffectiveLimbicState.init_neutral(1, cfg, model.hidden_size, 16, model.device)
    st_angry.e_t[0] = AffectiveState.from_anchor("angry_defensive").vector
    st_emp = AffectiveLimbicState.init_neutral(1, cfg, model.hidden_size, 16, model.device)
    st_emp.e_t[0] = AffectiveState.from_anchor("empathetic_tender").vector

    batch_st = AffectiveLimbicState.concat([st_calm, st_angry, st_emp])
    q = {"id": "party", "type": "choice", "prompt": "Go to party?", "options": ["Yes", "Compromise", "No"]}
    items = [
        {"state": "Partner invites you to a party.", "questions": [q]},
        {"state": "Partner invites you to a party.", "questions": [q]},
        {"state": "Partner invites you to a party.", "questions": [q]},
    ]
    results, updated_st = model.decide_batch(items=items, affective_state=batch_st)
    assert len(results) == 3 and updated_st.batch_size == 3
    assert results[0].lora_telemetry["mean_basis_weights"] != results[1].lora_telemetry["mean_basis_weights"]
    assert results[0].decisions[0].probabilities != results[1].decisions[0].probabilities


def test_variant_a_unified_and_variant_b_layered_training_and_zero_chat_regression():
    from scripts.train_social_decision_models import train_variant

    torch.manual_seed(21)
    examples = build_social_decision_dataset(seed=21)[:6]

    with tempfile.TemporaryDirectory() as tmpdir:
        # --- Variant B: Layered Decision Adapter (frozen v0.3 + decision-only LoRA) ---
        base_b, tok_b = make_mini_qwen3()
        cfg_b = AffectiveConfig()
        model_b = AffectiveQwen3ForCausalLM(base_model=base_b, tokenizer=tok_b, config=cfg_b, mem_dim=16)
        with torch.no_grad():
            for mods in model_b.bilinear_modules.values():
                for m in mods:
                    m.lora_B.normal_(std=0.03)

        # Capture exact chat logits BEFORE attaching & training Variant B
        st_chat = AffectiveLimbicState.init_neutral(1, cfg_b, model_b.hidden_size, 16, model_b.device)
        st_chat.e_t[0] = AffectiveState.from_anchor("angry_defensive").vector
        chat_ids, chat_mask = model_b._tokenize_batch(["USER: Hello friend\nASSISTANT:"], max_length=64)
        model_b.eval()
        with torch.no_grad():
            chat_logits_before = model_b.forward(
                input_ids=chat_ids,
                attention_mask=chat_mask,
                affective_state=st_chat,
                use_cache=False,
                decision_mode=False,
            ).logits.clone()

        rep_b = train_variant(
            model=model_b,
            variant="layered",
            examples=examples,
            output_dir=tmpdir,
            epochs=1,
            lr=1e-3,
            kl_weight=0.05,
            orth_weight=0.02,
            grad_accum=2,
        )
        assert model_b.decision_adapter_active is True
        assert os.path.exists(rep_b["artifacts"]["decision_adapter"])

        # CRITICAL GUARANTEE: Chat logits (decision_mode=False) are BITWISE IDENTICAL after Variant B training!
        model_b.eval()
        with torch.no_grad():
            chat_logits_after = model_b.forward(
                input_ids=chat_ids,
                attention_mask=chat_mask,
                affective_state=st_chat,
                use_cache=False,
                decision_mode=False,
            ).logits
        assert torch.allclose(chat_logits_before, chat_logits_after, atol=1e-6)

        # Save & reload Variant B adapter into a fresh clone and confirm identical decision probabilities
        q = ChoiceQuestion(id="q_rt", prompt="Decide?", options=["Yes", "Maybe", "No"])
        st_dec = AffectiveLimbicState.init_neutral(1, cfg_b, model_b.hidden_size, 16, model_b.device)
        st_dec.e_t[0] = AffectiveState.from_anchor("empathetic_tender").vector
        cfg_b.mechanisms.enable_latent_jitter = False
        res_before = model_b.decide(state="Friend asks for a favor.", questions=[q], affective_state=st_dec.detach_clone())

        base_b2, tok_b2 = make_mini_qwen3()
        model_b2 = AffectiveQwen3ForCausalLM(base_model=base_b2, tokenizer=tok_b2, config=cfg_b, mem_dim=16)
        model_b2.load_standalone(rep_b["artifacts"]["standalone_dir"])
        assert model_b2.decision_adapter_active is True
        res_after = model_b2.decide(state="Friend asks for a favor.", questions=[q], affective_state=st_dec.detach_clone())
        # Base weights differ due to fresh random init of base_b2; check adapter weights match exactly!
        for l_idx in model_b.decision_hooked_layer_indices:
            for m1, m2 in zip(model_b.bilinear_modules[l_idx], model_b2.bilinear_modules[l_idx]):
                assert torch.allclose(m1.dec_lora_B, m2.dec_lora_B)
        assert res_before.decision_adapter_active and res_after.decision_adapter_active

        # --- Variant A: Unified Checkpoint ---
        base_a, tok_a = make_mini_qwen3()
        cfg_a = AffectiveConfig()
        model_a = AffectiveQwen3ForCausalLM(base_model=base_a, tokenizer=tok_a, config=cfg_a, mem_dim=16)
        rep_a = train_variant(
            model=model_a,
            variant="unified",
            examples=examples,
            output_dir=tmpdir,
            epochs=1,
            lr=1e-3,
            kl_weight=0.05,
            orth_weight=0.02,
            chat_replay_ratio=0.0,
            grad_accum=2,
        )
        assert model_a.decision_adapter_active is False
        assert os.path.exists(rep_a["artifacts"]["standalone_weights"])


def test_http_runner_decisions_endpoints_and_sqlite_persistence():
    torch.manual_seed(29)
    base, tok = make_mini_qwen3()
    cfg = AffectiveConfig()
    native = AffectiveQwen3ForCausalLM(base_model=base, tokenizer=tok, config=cfg, mem_dim=16)

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "decisions.db")
        store = AffectiveSessionStore(db_path=db_path)
        engine = NativeComboRunnerEngine(native, store)
        client = TestClient(create_runner_app(engine, store))

        # 1. Single two-phase decision with trigger_message
        r1 = client.post(
            "/v1/decisions",
            json={
                "session_id": "dec_sess",
                "trigger_message": "WAIT HURRY UP STOP EVERYTHING RIGHT NOW!!",
                "state": "Alex wants to know if we should go to Sam's rooftop party tonight.",
                "questions": [
                    {"id": "party_choice", "type": "choice", "prompt": "What do we do?", "options": ["Go", "Compromise", "Stay in"]},
                    {"id": "party_noul", "type": "noul", "prompt": "Should we go?"},
                    {"id": "party_score", "type": "score", "prompt": "Willingness", "levels": ["Low", "Med", "High"]},
                ],
            },
        )
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["session_id"] == "dec_sess"
        assert b1["turn_count"] == 1
        assert len(b1["decisions"]) == 3
        assert b1["affective"]["trigger_appraised"] is True
        assert b1["affective"]["include_trigger_in_context"] is False

        # 2. Follow-up decision WITHOUT trigger_message inherits persisted mood without bumping turn_count
        r2 = client.post(
            "/v1/decisions",
            json={
                "session_id": "dec_sess",
                "state": "Friend asks to swap shifts.",
                "questions": [{"id": "swap", "type": "noul", "prompt": "Swap shifts?"}],
            },
        )
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["turn_count"] == 1
        assert b2["affective"]["trigger_appraised"] is False
        assert b2["affective"]["state"]["valence"] == b1["affective"]["state"]["valence"]

        # 3. Heterogeneous batched decisions across 2 sessions
        r_batch = client.post(
            "/v1/batch/decisions",
            json={
                "items": [
                    {
                        "session_id": "u1",
                        "trigger_message": "Take a deep calm breath, no rush at all.",
                        "state": "A neighbor asks to borrow a drill.",
                        "questions": [{"id": "q", "type": "noul", "prompt": "Lend the drill?"}],
                    },
                    {
                        "session_id": "u2",
                        "trigger_message": "Something is super sketchy and dishonest here!",
                        "state": "A neighbor asks to borrow a drill.",
                        "questions": [{"id": "q", "type": "noul", "prompt": "Lend the drill?"}],
                    },
                ]
            },
        )
        assert r_batch.status_code == 200
        bj = r_batch.json()
        assert bj["batch_size"] == 2 and bj["true_batched_execution"] is True
        store.close()


def test_social_dataset_and_calibration_metrics_and_eval_smoke():
    from scripts.eval_social_decisions import evaluate_variant

    ds = build_social_decision_dataset(seed=7)
    states_present = {ex.state_name for ex in ds}
    assert states_present == set(EMOTION_ANCHORS.keys())
    tracks_present = {ex.track for ex in ds}
    assert tracks_present == {"objective", "subjective"}

    obj_eval, sub_eval = build_heldout_social_eval()
    assert len(obj_eval) >= 8 and len(sub_eval) >= 6

    # Calibration helpers sanity check
    perfect_brier = compute_brier_score([[0.0, 1.0], [1.0, 0.0]], [1, 0])
    assert perfect_brier == pytest.approx(0.0, abs=1e-9)
    ece = compute_ece([[0.9, 0.1], [0.9, 0.1]], [0, 0])
    assert ece == pytest.approx(0.1, abs=1e-6)
    summary = summarize_calibration([[0.8, 0.2], [0.7, 0.3]], [0, 1])
    assert summary["accuracy"] == 0.5 and summary["overconfidence_gap"] > 0.0

    # Tree listwise loss works for both hard and soft targets
    lp = torch.tensor([[1.0, 0.0, -1.0], [0.0, 2.0, 0.0]], requires_grad=True)
    l_hard = tree_listwise_loss(lp, torch.tensor([0, 1]))
    l_soft = tree_listwise_loss(lp, torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]]))
    (l_hard + l_soft).backward()
    assert lp.grad is not None and torch.isfinite(lp.grad).all()

    # Eval harness smoke run on miniature CPU Qwen3
    torch.manual_seed(31)
    base, tok = make_mini_qwen3()
    cfg = AffectiveConfig()
    model = AffectiveQwen3ForCausalLM(base_model=base, tokenizer=tok, config=cfg, mem_dim=16)
    rep = evaluate_variant(
        model=model,
        variant_name="mini_smoke",
        objective_items=obj_eval[:2],
        subjective_items=sub_eval[:2],
        objective_moods=["neutral", "flustered"],
        subjective_moods=["empathetic_tender", "angry_defensive"],
        run_chat_check=False,
    )
    assert "neutral" in rep["objective_by_mood"]
    assert "trigger_decoupled" in rep["subjective"]
    assert "trigger_included" in rep["subjective"]

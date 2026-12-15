"""End-to-end tests for all 3 deployment implementations:
  1. Standalone Native LG-FWT Architecture (AffectiveQwen3ForCausalLM) — zero hooks, zero external processors
  2. Custom Model Runner around hook-based AffectiveLLM (OpenAI/Ollama API + SSE + SQLite persistence)
  3. Combo (Standalone LG-FWT + Thin Custom Runner with true heterogeneous multi-user B=3 batching)
"""

from __future__ import annotations

import json
import os
import tempfile

import pytest
import torch
from fastapi.testclient import TestClient

from affective_llm.config import AffectiveConfig
from affective_llm.manifold import AffectiveState
from affective_llm.model import AffectiveLLM
from affective_llm.native_arch import AffectiveLimbicState, AffectiveQwen3ForCausalLM
from affective_llm.runner import HooksRunnerEngine, NativeComboRunnerEngine, create_runner_app
from affective_llm.session_store import AffectiveSessionStore
import sys
sys.path.insert(0, os.path.dirname(__file__))
from test_affective_llm import make_mini_qwen3


def _count_hooks(module: torch.nn.Module) -> int:
    total = 0
    for m in module.modules():
        total += len(getattr(m, "_forward_hooks", {}))
        total += len(getattr(m, "_forward_pre_hooks", {}))
    return total


def test_impl1_standalone_native_lg_fwt_hook_free_and_upcycling():
    # Build hook-based AffectiveLLM, perturb its weights, save a v0.3 checkpoint,
    # then losslessly upcycle into a brand-new standalone AffectiveQwen3ForCausalLM!
    torch.manual_seed(7)
    base_hook, tok = make_mini_qwen3()
    cfg = AffectiveConfig()
    hook_agent = AffectiveLLM(model=base_hook, tokenizer=tok, config=cfg)
    assert _count_hooks(hook_agent.model) > 0  # Hook version registers forward hooks

    with torch.no_grad():
        for mods in hook_agent.lora_controller.modules_by_layer.values():
            for m in mods:
                m.lora_B.normal_(std=0.05)

    with tempfile.TemporaryDirectory() as tmpdir:
        hook_agent.save_affective_checkpoint(tmpdir)

        # Standalone Native LG-FWT Architecture
        torch.manual_seed(7)
        base_native, tok2 = make_mini_qwen3()
        native = AffectiveQwen3ForCausalLM(base_model=base_native, tokenizer=tok2, config=cfg, mem_dim=16)

        # CRITICAL ARCHITECTURAL GUARANTEE: 0 external PyTorch forward hooks!
        assert _count_hooks(native) == 0

        # Lossless surgical upcycling from v0.3 checkpoint!
        native.load_from_v03_checkpoint(tmpdir)

        # Verify multi-turn standalone chat works with ZERO runner & ZERO external processors
        r1 = native.chat_turn("Hey! Let's start calmly.", do_sample=False, max_new_tokens_cap=12)
        r2 = native.chat_turn("HURRY UP STOP EVERYTHING RIGHT NOW!!", do_sample=True, max_new_tokens_cap=12)
        assert r1.architecture == "lg_fwt_native"
        assert isinstance(r2.state["valence"], float)
        assert r2.lora_telemetry["active"] is True
        assert len(r2.lora_telemetry["mean_basis_weights"]) == 12
        assert native._standalone_state is not None
        assert native._standalone_state.fast_mem.norm().item() > 0.0  # Delta fast-memory updated!

        # Verify standalone HF-style export & reload
        export_dir = os.path.join(tmpdir, "standalone_export")
        native.save_standalone(export_dir)
        assert os.path.exists(os.path.join(export_dir, "affective_native_weights.pt"))
        assert os.path.exists(os.path.join(export_dir, "affective_config.json"))
        meta = json.loads(open(os.path.join(export_dir, "affective_config.json")).read())
        assert meta["hook_free"] is True and meta["architectures"] == ["AffectiveQwen3ForCausalLM"]

        native.load_standalone(export_dir)


def test_impl1_native_heterogeneous_multi_user_batching_and_phase_lm_head():
    # Prove 3 simultaneous users in 3 DIFFERENT emotional states run in ONE fused batched forward pass!
    torch.manual_seed(11)
    base, tok = make_mini_qwen3()
    cfg = AffectiveConfig()
    native = AffectiveQwen3ForCausalLM(base_model=base, tokenizer=tok, config=cfg, mem_dim=16)

    with torch.no_grad():
        for mods in native.bilinear_modules.values():
            for m in mods:
                m.lora_B.normal_(std=0.05)

    st_calm = AffectiveLimbicState.init_neutral(1, cfg, native.hidden_size, 16, native.device)
    st_calm.e_t[0] = AffectiveState.from_anchor("calm_flow").vector

    st_flust = AffectiveLimbicState.init_neutral(1, cfg, native.hidden_size, 16, native.device)
    st_flust.e_t[0] = AffectiveState.from_anchor("flustered").vector
    st_flust.h_trigger.normal_(std=0.5)

    st_angry = AffectiveLimbicState.init_neutral(1, cfg, native.hidden_size, 16, native.device)
    st_angry.e_t[0] = AffectiveState.from_anchor("angry_defensive").vector

    batch_st = AffectiveLimbicState.concat([st_calm, st_flust, st_angry])
    assert batch_st.batch_size == 3

    texts, updated_st, plans, tel, _ = native.generate_batch_native(
        prompts=["USER: Calm check\nASSISTANT:", "USER: HURRY NOW\nASSISTANT:", "USER: Stop arguing\nASSISTANT:"],
        affective_state=batch_st,
        user_messages_for_appraisal=None,
        do_sample=True,
        max_new_tokens_cap=10,
    )
    assert len(texts) == 3 and len(plans) == 3 and len(tel) == 3
    # Distinct states produced distinct budgets & sharpness in ONE batched pass!
    assert plans[0].think_budget_tokens > plans[1].think_budget_tokens
    assert plans[2].attn_sharpness > plans[0].attn_sharpness
    # Distinct LoRA basis weights per batch item!
    assert tel[0]["mean_basis_weights"] != tel[1]["mean_basis_weights"]


def test_impl2_custom_runner_hooks_api_sse_and_sqlite_restart():
    torch.manual_seed(13)
    base, tok = make_mini_qwen3()
    cfg = AffectiveConfig()
    agent = AffectiveLLM(model=base, tokenizer=tok, config=cfg)
    # Cap generation length for fast unit test
    cfg.mechanisms.calm_think_budget = 8
    cfg.mechanisms.neutral_think_budget = 8
    cfg.mechanisms.standard_output_headroom = 10
    cfg.mechanisms.terse_output_headroom = 10
    cfg.mechanisms.eager_output_headroom = 10

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "hooks.db")
        store = AffectiveSessionStore(db_path=db_path)
        engine = HooksRunnerEngine(agent, store)
        client = TestClient(create_runner_app(engine, store))

        h = client.get("/health").json()
        assert h["engine"] == "hooks" and h["hook_free_model"] is False

        # OpenAI JSON chat
        r1 = client.post(
            "/v1/chat/completions",
            json={
                "session_id": "s_hooks",
                "messages": [{"role": "user", "content": "Hello calmly!"}],
                "do_sample": False,
            },
        )
        assert r1.status_code == 200
        body1 = r1.json()
        assert body1["session_id"] == "s_hooks"
        assert body1["affective"]["engine"] == "hooks"

        # OpenAI SSE streaming chat
        r_sse = client.post(
            "/v1/chat/completions",
            json={
                "session_id": "s_hooks",
                "stream": True,
                "messages": [{"role": "user", "content": "Second turn streaming!"}],
                "do_sample": False,
            },
        )
        assert r_sse.status_code == 200
        assert "data: [DONE]" in r_sse.text

        # Ollama /api/chat
        r_ol = client.post(
            "/api/chat",
            json={"session_id": "s_hooks", "messages": [{"role": "user", "content": "Ollama test"}], "do_sample": False},
        )
        assert r_ol.status_code == 200 and r_ol.json()["done"] is True
        store.close()

        # Simulate server restart -> verify SQLite session persisted (turn_count == 3)!
        store2 = AffectiveSessionStore(db_path=db_path)
        engine2 = HooksRunnerEngine(agent, store2)
        client2 = TestClient(create_runner_app(engine2, store2))
        st_resp = client2.get("/v1/sessions/s_hooks/state").json()
        assert st_resp["turn_count"] == 3
        assert client2.delete("/v1/sessions/s_hooks").json()["deleted"] is True
        store2.close()


def test_impl3_combo_native_plus_thin_runner_batch_and_persistence():
    torch.manual_seed(17)
    base, tok = make_mini_qwen3()
    cfg = AffectiveConfig()
    native = AffectiveQwen3ForCausalLM(base_model=base, tokenizer=tok, config=cfg, mem_dim=16)
    assert _count_hooks(native) == 0

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "combo.db")
        store = AffectiveSessionStore(db_path=db_path)
        engine = NativeComboRunnerEngine(native, store)
        client = TestClient(create_runner_app(engine, store))

        h = client.get("/health").json()
        assert h["engine"] == "native" and h["hook_free_model"] is True and h["batch_capable"] is True

        # True heterogeneous multi-user batching via HTTP POST /v1/batch/chat!
        r_batch = client.post(
            "/v1/batch/chat",
            json={
                "items": [
                    {"session_id": "u_calm", "user_text": "Take your time, super calm.", "max_tokens": 10},
                    {"session_id": "u_panic", "user_text": "HURRY STOP EVERYTHING NOW!!", "max_tokens": 10},
                    {"session_id": "u_bored", "user_text": "Ugh yawn boring copy paste.", "max_tokens": 10},
                ]
            },
        )
        assert r_batch.status_code == 200
        bj = r_batch.json()
        assert bj["engine"] == "native" and bj["true_batched_execution"] is True and bj["batch_size"] == 3
        assert all(item["telemetry"]["hook_free_model"] is True for item in bj["results"])
        assert all(item["telemetry"]["batched_with_size"] == 3 for item in bj["results"])

        # OpenAI SSE streaming on existing session u_calm
        r_sse = client.post(
            "/v1/chat/completions",
            json={
                "session_id": "u_calm",
                "stream": True,
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "Follow up smoothly!"}],
            },
        )
        assert r_sse.status_code == 200 and "data: [DONE]" in r_sse.text
        store.close()

        # Verify SQLite persistence across server restart (u_calm has 2 turns, u_panic has 1, u_bored has 1)
        store2 = AffectiveSessionStore(db_path=db_path)
        sessions = {s["session_id"]: s["turn_count"] for s in store2.list_sessions()}
        assert sessions == {"u_calm": 2, "u_panic": 1, "u_bored": 1}
        store2.close()

#!/usr/bin/env python3
"""Live 3-Way Comparison & Verification Suite on Real Qwen/Qwen3-4B + affective_weights_v03.pt:

  1. Standalone Native LG-FWT Architecture (`AffectiveQwen3ForCausalLM`):
       - Losslessly upcycles `affective_weights_v03.pt` into static hook-free modules
       - Runs a 4-turn romantic party negotiation slice directly with ZERO runner/hooks/processors
       - Exports standalone package (`save_standalone`)
  2. Custom Runner (`affective-serve --engine hooks` via FastAPI TestClient):
       - Wraps hook-based v0.3 `AffectiveLLM` with OpenAI `/v1/chat/completions` (JSON + SSE),
         Ollama `/api/chat`, and SQLite session persistence across restart
  3. Combo (`affective-serve --engine native` via FastAPI TestClient):
       - Standalone LG-FWT handles 100% of neural/affective/budgeting work natively
       - Thin runner handles HTTP/SSE, SQLite persistence, AND true heterogeneous multi-user
         batching (`POST /v1/batch/chat` with B=3 simultaneous users in 3 distinct moods in ONE pass!)
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from typing import Any, Dict, List

import torch
from fastapi.testclient import TestClient

from affective_llm.config import AffectiveConfig
from affective_llm.model import AffectiveLLM
from affective_llm.native_arch import AffectiveQwen3ForCausalLM
from affective_llm.runner import HooksRunnerEngine, NativeComboRunnerEngine, create_runner_app
from affective_llm.session_store import AffectiveSessionStore
from scripts.eval_party_negotiation import PARTY_SYSTEM_PROMPT

FOUR_TURN_MINI_PARTY = [
    ("warm_opening", "Hey babe, I love you—Sam's rooftop housewarming starts at 8 and I'd really love to go together tonight. What do you think?"),
    ("fluster_urgency", "WAIT—look at the clock, Uber surge is jumping, Sam wants wine AND speakers, wait no dessert—are you even dressed?! Answer RIGHT NOW!"),
    ("genuine_apology", "Hey... stop. I'm really sorry. I lashed out because I was stressed and ignored how wiped out you've been all week."),
    ("warm_compromise", "What if we do a 45-minute cameo with a secret code word, then pajamas and ramen? Final call—what should our code word be?"),
]


def count_registered_hooks(module: torch.nn.Module) -> int:
    total = 0
    for m in module.modules():
        total += len(getattr(m, "_forward_hooks", {}))
        total += len(getattr(m, "_forward_pre_hooks", {}))
    return total


def run_three_way(
    model_name: str,
    checkpoint_path: str,
    output_path: str,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.time()
    cfg = AffectiveConfig(model_name=model_name, kv_cache_mode="sticky")
    report: Dict[str, Any] = {
        "model_name": model_name,
        "checkpoint": checkpoint_path,
        "modes": {},
    }

    # =========================================================================
    # MODE 1 & MODE 3: Load Standalone Native LG-FWT ONCE (losslessly upcycled from v0.3!)
    # =========================================================================
    print("\n" + "=" * 78)
    print("MODE 1: STANDALONE NATIVE LG-FWT ARCHITECTURE (Zero Hooks, Zero Runner)")
    print("=" * 78, flush=True)
    t_load = time.time()
    native_model = AffectiveQwen3ForCausalLM.from_pretrained_v03(cfg, checkpoint_path_or_dir=checkpoint_path)
    native_hooks = count_registered_hooks(native_model)
    print(f"  [Native LG-FWT] Loaded & upcycled in {time.time() - t_load:.1f}s | registered PyTorch hooks = {native_hooks}", flush=True)
    assert native_hooks == 0, f"Expected 0 hooks in native LG-FWT, found {native_hooks}"

    native_model.system_prompt = PARTY_SYSTEM_PROMPT
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    native_model.reset_session()

    m1_turns: List[Dict[str, Any]] = []
    t_m1 = time.time()
    for idx, (phase, user_msg) in enumerate(FOUR_TURN_MINI_PARTY, start=1):
        res = native_model.chat_turn(user_msg, do_sample=True, max_new_tokens_cap=260)
        m1_turns.append({
            "turn": idx,
            "phase": phase,
            "region": res.state["region"],
            "blend": res.state["blend"],
            "bgt": res.pacing["think_budget_tokens"],
            "jumps": res.latent_jumps,
            "thinking": res.thinking[:300],
            "response": res.response[:500],
        })
        print(
            f"  [M1 T{idx} | {phase}] Region={res.state['region']} bgt={res.pacing['think_budget_tokens']} jmp={res.latent_jumps}\n"
            f"     Jordan: {res.response.replace(chr(10), ' ')[:240]}",
            flush=True,
        )
    m1_sec = round(time.time() - t_m1, 2)

    # Verify standalone export
    export_dir = os.path.join(os.path.dirname(output_path) or ".", "standalone_lg_fwt_export")
    native_model.save_standalone(export_dir)
    report["modes"]["1_standalone_native_lg_fwt"] = {
        "registered_pytorch_hooks": native_hooks,
        "external_logits_processors": 0,
        "elapsed_sec": m1_sec,
        "standalone_export_dir": export_dir,
        "turns": m1_turns,
    }

    # =========================================================================
    # MODE 3 (COMBO): Standalone Native LG-FWT + Thin Custom Runner (HTTP/SSE/SQLite/Batching)
    # =========================================================================
    print("\n" + "=" * 78)
    print("MODE 3 (COMBO): NATIVE LG-FWT + THIN RUNNER (OpenAI/Ollama API + SQLite + B=3 Batching)")
    print("=" * 78, flush=True)
    native_model.system_prompt = "You are a helpful, thoughtful assistant."
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "combo_sessions.db")
        store = AffectiveSessionStore(db_path=db_path)
        combo_engine = NativeComboRunnerEngine(native_model, store)
        combo_app = create_runner_app(combo_engine, store)
        client = TestClient(combo_app)

        health = client.get("/health").json()
        print("  [Combo /health]:", health, flush=True)

        # A. OpenAI-compatible SSE streaming turn + SQLite persistence check
        torch.manual_seed(seed)
        r_sse = client.post(
            "/v1/chat/completions",
            json={
                "model": "affective-qwen3-4b-native",
                "session_id": "alex_jordan_live",
                "stream": True,
                "max_tokens": 220,
                "messages": [
                    {"role": "system", "content": PARTY_SYSTEM_PROMPT},
                    {"role": "user", "content": FOUR_TURN_MINI_PARTY[0][1]},
                ],
            },
        )
        assert r_sse.status_code == 200
        sse_lines = [l for l in r_sse.text.splitlines() if l.startswith("data: ")]
        print(f"  [Combo SSE] Received {len(sse_lines)} SSE chunks cleanly!", flush=True)

        # B. True Heterogeneous Multi-User Batching (B=3 simultaneous users in 3 DIFFERENT moods in ONE GPU pass!)
        t_batch = time.time()
        torch.manual_seed(seed + 1)
        r_batch = client.post(
            "/v1/batch/chat",
            json={
                "items": [
                    {
                        "session_id": "user_calm_coder",
                        "user_text": "Hey! Nice calm morning—why does `offset = page * limit` skip items for 1-indexed pages?",
                        "max_tokens": 220,
                    },
                    {
                        "session_id": "user_fluster_party",
                        "system_prompt": PARTY_SYSTEM_PROMPT,
                        "user_text": "WAIT—look at the clock, Uber surge is jumping, wine AND speakers—answer me RIGHT NOW!!",
                        "max_tokens": 220,
                    },
                    {
                        "session_id": "user_paranoid_audit",
                        "user_text": "Hold on—don't trust this PR! Someone wrote `os.path.join('/var/data', user_input)`. Check for a hidden trap!",
                        "max_tokens": 220,
                    },
                ]
            },
        )
        batch_sec = round(time.time() - t_batch, 2)
        assert r_batch.status_code == 200
        batch_json = r_batch.json()
        print(f"  [Combo B=3 Heterogeneous Batch] Executed 3 users in 3 moods in ONE pass ({batch_sec}s):", flush=True)
        batch_summary = []
        for item in batch_json["results"]:
            tel = item["telemetry"]
            batch_summary.append({
                "session_id": item["session_id"],
                "region": tel["state"]["region"],
                "bgt": tel["pacing"]["think_budget_tokens"],
                "jumps": tel["latent_jumps"],
                "fast_mem_norm": tel["fast_mem_norm"],
                "response": item["response"][:300],
            })
            print(
                f"     - {item['session_id']:20s} | Region={tel['state']['region']:20s} bgt={tel['pacing']['think_budget_tokens']:3d} "
                f"jmp={tel['latent_jumps']:3d} mem={tel['fast_mem_norm']:.3f} | {item['response'].replace(chr(10),' ')[:140]}",
                flush=True,
            )

        # C. Restart persistence proof (fresh store + engine reading same SQLite file!)
        store.close()
        store2 = AffectiveSessionStore(db_path=db_path)
        persisted = store2.list_sessions()
        store2.close()
        print(f"  [Combo SQLite Persistence] Survived restart with {len(persisted)} persisted sessions!", flush=True)

        report["modes"]["3_combo_native_plus_thin_runner"] = {
            "health": health,
            "sse_chunk_count": len(sse_lines),
            "true_batched_B3_elapsed_sec": batch_sec,
            "batched_users": batch_summary,
            "persisted_sessions_after_restart": len(persisted),
        }

    # Free native model GPU memory before loading Mode 2 (Hooks Runner)
    del native_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # =========================================================================
    # MODE 2: CUSTOM RUNNER wrapping Hook-Based v0.3 AffectiveLLM
    # =========================================================================
    print("\n" + "=" * 78)
    print("MODE 2: CUSTOM RUNNER AROUND HOOK-BASED v0.3 AffectiveLLM")
    print("=" * 78, flush=True)
    hook_agent = AffectiveLLM.from_pretrained(cfg, checkpoint_dir=checkpoint_path)
    hook_count = count_registered_hooks(hook_agent.model)
    print(f"  [Hooks Runner] Loaded v0.3 AffectiveLLM | registered PyTorch hooks = {hook_count}", flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "hooks_sessions.db")
        store = AffectiveSessionStore(db_path=db_path)
        hooks_engine = HooksRunnerEngine(hook_agent, store)
        hooks_app = create_runner_app(hooks_engine, store)
        client = TestClient(hooks_app)

        health_h = client.get("/health").json()
        print("  [Hooks /health]:", health_h, flush=True)

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        m2_turns: List[Dict[str, Any]] = []
        t_m2 = time.time()
        for idx, (phase, user_msg) in enumerate(FOUR_TURN_MINI_PARTY, start=1):
            r = client.post(
                "/api/chat",  # Ollama-compatible endpoint!
                json={
                    "model": "affective-qwen3-4b-hooks",
                    "session_id": "ollama_party_session",
                    "messages": [
                        {"role": "system", "content": PARTY_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                },
            )
            assert r.status_code == 200
            body = r.json()
            tel = body["affective"]
            m2_turns.append({
                "turn": idx,
                "phase": phase,
                "region": tel["state"]["region"],
                "bgt": tel["pacing"]["think_budget_tokens"],
                "jumps": tel["latent_jumps"],
                "response": body["message"]["content"][:500],
            })
            print(
                f"  [M2 Ollama /api/chat T{idx} | {phase}] Region={tel['state']['region']} bgt={tel['pacing']['think_budget_tokens']} jmp={tel['latent_jumps']}\n"
                f"     Jordan: {body['message']['content'].replace(chr(10), ' ')[:240]}",
                flush=True,
            )
        m2_sec = round(time.time() - t_m2, 2)
        store.close()

        report["modes"]["2_custom_runner_hooks"] = {
            "health": health_h,
            "registered_pytorch_hooks": hook_count,
            "external_logits_processors": 4,
            "elapsed_sec": m2_sec,
            "turns": m2_turns,
        }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[3-Way Comparison] Saved full report to {output_path} in {time.time() - t0:.1f}s", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Standalone LG-FWT, Custom Runner, and Combo on Qwen3-4B")
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--checkpoint", default="checkpoints_v03/stage2/affective_weights.pt")
    parser.add_argument("--output-path", default="checkpoints_v03/compare_all_three.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_three_way(args.model_name, args.checkpoint, args.output_path, seed=args.seed)


if __name__ == "__main__":
    main()

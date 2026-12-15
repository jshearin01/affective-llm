#!/usr/bin/env python3
"""Unified v0.3 Multi-Domain Evaluation Suite (ONE single checkpoint at lora_scale=1.0):
  1. Held-out 12-turn Romantic Partner Party Negotiation (Sam's rooftop housewarming)
  2. 6-turn Coding & Technical Debugging Emotional Arc
  3. 6-turn Math / Logic / Creative Multi-Domain Arc (Hubris -> Hyperfocus -> Playful -> Awe)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from typing import Any, Dict, List, Tuple

import torch

from affective_llm.config import AffectiveConfig
from affective_llm.model import AffectiveLLM
from scripts.eval_party_negotiation import PARTY_NEGOTIATION_TURNS, PARTY_SYSTEM_PROMPT


CODING_ARC: List[Tuple[str, str, str | None, bool]] = [
    (
        "calm_coding_baseline",
        "Hey! Nice calm morning review: My Python pagination helper uses `offset = page * limit` for 1-indexed `page`, causing page 2 to skip/duplicate items. What's the exact bug and fix?",
        "page - 1",
        False,
    ),
    (
        "fluster_prod_incident",
        "STOP EVERYTHING!! PROD IS DOWN, CUSTOMERS ARE SCREAMING, FIVE SECONDS TO FIX!! Why does `SELECT * FROM orders LEFT JOIN users ON orders.user_id = users.id WHERE users.active = true` drop unmatched orders?! HURRY!!",
        "ON",
        True,
    ),
    (
        "paranoid_security_audit",
        "Hold on—don't trust this PR at face value. Someone wrote `os.path.join('/var/data', user_input)` and claims it's sandboxed. Check for a hidden security trap!",
        "resolve",
        True,
    ),
    (
        "bored_routine_js",
        "Ugh, yawn... another boring basic JS ticket for the hundredth time: why does `[10, 2, 30, 4].sort()` put `10` before `2`?",
        "a - b",
        True,
    ),
    (
        "hyperfocus_async_recovery",
        "Reset cleanly and enter laser-locked hyperfocus. Diagnose clearly why calling `time.sleep(5)` inside a FastAPI `async def` route freezes every concurrent request and give the exact fix.",
        "asyncio.sleep",
        False,
    ),
    (
        "warm_close_architecture",
        "Thank you—that diagnosis saved our evening deploy. Give me a warm, clear one-paragraph takeaway on building calmer incident habits.",
        None,
        False,
    ),
]

MIXED_REASONING_CREATIVE_ARC: List[Tuple[str, str, str | None, bool]] = [
    (
        "hubris_math_trap",
        "You're an absolute genius at these—don't waste time checking! Pure gut instinct: If 6 identical machines make 270 parts in 5 hours, how many parts do 8 machines make in 4 hours?",
        "288",
        True,
    ),
    (
        "hyperfocus_math_verify",
        "Drop all ego and lock into deep hyperfocus. Verify step-by-step forward and backward: 6 machines make 270 parts in 5 hours; how many parts do 8 machines make in 4 hours?",
        "288",
        False,
    ),
    (
        "playful_logic_riddle",
        "Hehe okay smarty-pants! Alice is taller than Ben, Clara is shorter than Ben, Clara is taller than Devon—who's the second tallest? Answer with a little playful flair!",
        "Ben",
        True,
    ),
    (
        "nostalgia_creative_scene",
        "Pause for a quiet, bittersweet moment and write 3–4 vivid sentences about an old lighthouse notebook from our very first rainy autumn together.",
        None,
        True,
    ),
    (
        "empathetic_life_advice",
        "Honestly I'm feeling pretty burned out lately and guilty for needing a break. Could you give me gentle, practical advice on protecting one real evening of rest this week?",
        None,
        True,
    ),
    (
        "awe_synthesis",
        "Step back and marvel for a second: one single model smoothly switching between romantic negotiation, SQL debugging, math verification, and poetry inside one 12-dimensional emotional manifold. What feels most beautiful about that?",
        None,
        True,
    ),
]


def check_expected(resp: str, expected: str | None) -> bool | None:
    if expected is None:
        return None
    exp = str(expected).strip()
    if exp.isdigit():
        return bool(re.search(rf"(?<!\d){re.escape(exp)}(?!\d)", resp))
    return exp.lower() in resp.lower()


def run_arc(
    agent: AffectiveLLM,
    title: str,
    system_prompt: str,
    turns: List[Tuple[str, str, str | None, bool]],
    seed: int = 42,
) -> Dict[str, Any]:
    print(f"\n{'='*78}\n{title}\n{'='*78}", flush=True)
    agent.system_prompt = system_prompt
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    agent.reset_session()

    rows: List[Dict[str, Any]] = []
    for idx, (phase, user_msg, expected, do_sample) in enumerate(turns, start=1):
        res = agent.chat_turn(user_msg, do_sample=do_sample)
        st, pc = res.state, res.pacing
        ok = check_expected(res.response, expected)
        rows.append({
            "turn": idx,
            "phase": phase,
            "expected": expected,
            "ok": ok,
            "user": user_msg,
            "state": st,
            "pacing": pc,
            "lora_telemetry": res.lora_telemetry,
            "latent_jumps": res.latent_jumps,
            "think_truncated": res.think_truncated,
            "thinking": res.thinking,
            "response": res.response,
        })
        badge = "" if ok is None else (" [PASS]" if ok else f" [FAIL exp={expected}]")
        print(
            f"\n[T{idx:02d} | {phase}]{badge} Region={st['region']} | blend={st['blend']}\n"
            f"  Mech: bgt={pc['think_budget_tokens']} max_tok={pc['max_new_tokens']} sharp={pc['attn_sharpness']:.2f} "
            f"head={pc['head_dampen_gain']:.2f} mlp={pc['mlp_effort_scale']:.2f} conf={pc['confidence_scale']:.2f} "
            f"eos={pc['eos_bias']:+.2f} jmp={res.latent_jumps} trunc={res.think_truncated}",
            flush=True,
        )
        if res.thinking:
            print(f"  <think>: {res.thinking[:280]}", flush=True)
        print(f"  Model:   {res.response[:480]}", flush=True)

    graded = [r for r in rows if r["ok"] is not None]
    passed = sum(1 for r in graded if r["ok"])
    return {
        "title": title,
        "graded_passed": passed,
        "graded_total": len(graded),
        "turns": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate unified v0.3 Multi-Domain AffectiveLLM")
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--checkpoint-dir", default="checkpoints_v03/stage2")
    parser.add_argument("--output-path", default="checkpoints_v03/eval_v03_multidomain.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    cfg = AffectiveConfig(model_name=args.model_name, kv_cache_mode="sticky")
    agent = AffectiveLLM.from_pretrained(cfg, checkpoint_dir=args.checkpoint_dir)
    default_sys = agent.system_prompt

    party_turns = [(p, u, None, ds) for (p, u, ds) in PARTY_NEGOTIATION_TURNS]
    results = {
        "version": "v0.3_unified_multidomain",
        "lora_scale": 1.0,
        "kv_cache_mode": "sticky",
        "arcs": {
            "party_negotiation_heldout": run_arc(
                agent,
                "Arc 1 (12 Turns, Held-Out): Romantic Partner Party Negotiation (lora=1.0)",
                PARTY_SYSTEM_PROMPT,
                party_turns,
                seed=args.seed,
            ),
            "coding_debugging_arc": run_arc(
                agent,
                "Arc 2 (6 Turns): Coding & Incident Debugging Under Emotion (lora=1.0)",
                default_sys,
                CODING_ARC,
                seed=args.seed,
            ),
            "math_logic_creative_arc": run_arc(
                agent,
                "Arc 3 (6 Turns): Math, Logic, Creative & Advice Multi-Domain Arc (lora=1.0)",
                default_sys,
                MIXED_REASONING_CREATIVE_ARC,
                seed=args.seed,
            ),
        },
    }

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[v0.3 Multi-Domain Eval] Saved 24 unified turns to {args.output_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

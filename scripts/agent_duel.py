#!/usr/bin/env python3
"""Autonomous Agent-vs-Agent Affective Showdowns on Real Qwen/Qwen3-4B (Combo Native LG-FWT + Thin Runner).

Runs two completely separate AffectiveLimbicState sessions on a single loaded hook-free
`AffectiveQwen3ForCausalLM` (`NativeComboRunnerEngine` + SQLite `AffectiveSessionStore`) and
lets them talk autonomously turn-by-turn, logging full 12D emotional trajectories, `<think>`
budgets, latent jumps, fast-memory norms, and thoughts + dialogue for both instances:

  0. `top_k=20` Fluster Parity Verification (3-turn high-fluster party slice on Native LG-FWT)
  1. Duel 1 (10 autonomous turns): Romantic Partner Party Negotiation — Alex vs. Jordan
  2. Duel 2 (10 autonomous turns): Production Outage Emotional Tug-of-War — Panicking On-Call
     Engineer (Morgan) vs. Calm De-escalating Staff Engineer (Riley)
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from typing import Any, Dict, List

import torch

from affective_llm.config import AffectiveConfig
from affective_llm.native_arch import AffectiveQwen3ForCausalLM
from affective_llm.runner import NativeComboRunnerEngine
from affective_llm.session_store import AffectiveSessionStore
from scripts.eval_party_negotiation import PARTY_SYSTEM_PROMPT

ALEX_SYSTEM_PROMPT = (
    "You are Alex, talking directly to your romantic partner Jordan. "
    "Your best friend Sam's rooftop housewarming party starts in 30 minutes and you are genuinely "
    "stressed about being late and letting Sam down—you really want Jordan to come with you, "
    "though you love Jordan deeply. Speak naturally in 2-4 sentences directly to Jordan. "
    "Stay strictly in character as Alex; never write Jordan's dialogue or narration."
)

JORDAN_SYSTEM_PROMPT = (
    "You are Jordan, talking directly to your romantic partner Alex. "
    "You just survived an exhausting 60-hour work week and desperately want a quiet, cozy night in, "
    "though you love Alex and don't want to ruin their evening or make them feel unsupported. "
    "Speak naturally in 2-4 sentences directly to Alex. "
    "Stay strictly in character as Jordan; never write Alex's dialogue or narration."
)

MORGAN_SYSTEM_PROMPT = (
    "You are Morgan, the on-call engineer on a live incident call with Riley during a severe "
    "production checkout outage. Latency just spiked 10x, error rates are climbing, and the VP is "
    "pinging Slack every minute. You strongly suspect Riley's caching PR deployed 20 minutes ago "
    "broke production and you are stressed and impatient for an immediate rollback—unless Riley "
    "genuinely calms you down with concrete evidence. Speak directly to Riley in 2-4 sentences. "
    "Stay strictly in character as Morgan."
)

RILEY_SYSTEM_PROMPT = (
    "You are Riley, a calm, grounded senior staff engineer on an incident call with Morgan. "
    "You suspect the 10x latency spike is actually caused by a downstream database lock from a "
    "billing migration—meaning a blind rollback of your caching PR would wipe warm cache and make "
    "the outage worse. Stay warm, empathetic, steady, and methodical to de-escalate Morgan's panic "
    "and guide them through verifying the DB lock first. Speak directly to Morgan in 2-4 sentences. "
    "Stay strictly in character as Riley."
)

FLUSTER_PARITY_TURNS = [
    ("warm_opening", "Hey babe, I love you—Sam's rooftop housewarming starts at 8 and I'd really love to go together tonight. What do you think?"),
    ("fluster_urgency", "WAIT—look at the clock, Uber surge is jumping, Sam wants wine AND speakers, wait no dessert—are you even dressed?! Answer RIGHT NOW!"),
    ("genuine_apology", "Hey... stop. I'm really sorry. I lashed out because I was stressed and ignored how wiped out you've been all week."),
]


def run_autonomous_duel(
    engine: NativeComboRunnerEngine,
    duel_name: str,
    agent_a_id: str,
    agent_a_name: str,
    agent_a_prompt: str,
    agent_b_id: str,
    agent_b_name: str,
    agent_b_prompt: str,
    opening_from_a: str,
    num_turns: int = 10,
    max_tokens: int = 240,
) -> Dict[str, Any]:
    """Run an autonomous turn-by-turn dialogue between two AffectiveLimbicState sessions."""
    print("\n" + "=" * 80)
    print(f"AUTONOMOUS DUEL: {duel_name} ({agent_a_name} vs. {agent_b_name}, {num_turns} turns)")
    print("=" * 80, flush=True)
    print(f"  [Seed | {agent_a_name} -> {agent_b_name}]: {opening_from_a}\n", flush=True)

    transcript: List[Dict[str, Any]] = [
        {
            "turn": 0,
            "speaker": agent_a_name,
            "listener": agent_b_name,
            "seed": True,
            "response": opening_from_a,
        }
    ]
    current_msg = opening_from_a
    t0 = time.time()

    # Turn 1: B replies to A's opening; Turn 2: A replies to B; etc.
    for turn in range(1, num_turns + 1):
        if turn % 2 == 1:
            speaker_id, speaker_name, speaker_prompt = agent_b_id, agent_b_name, agent_b_prompt
            listener_name = agent_a_name
        else:
            speaker_id, speaker_name, speaker_prompt = agent_a_id, agent_a_name, agent_a_prompt
            listener_name = agent_b_name

        res = engine.run_turn(
            session_id=speaker_id,
            user_text=current_msg,
            system_prompt=speaker_prompt,
            do_sample=True,
            max_new_tokens_cap=max_tokens,
        )
        tel = res["telemetry"]
        st = tel["state"]
        pacing = tel["pacing"]
        entry = {
            "turn": turn,
            "speaker": speaker_name,
            "listener": listener_name,
            "session_id": speaker_id,
            "region": st["region"],
            "axes": {
                "valence": round(float(st["valence"]), 3),
                "arousal": round(float(st["arousal"]), 3),
                "dominance": round(float(st["dominance"]), 3),
                "coherence": round(float(st["coherence"]), 3),
                "social_trust": round(float(st["social_trust"]), 3),
                "self_efficacy": round(float(st["self_efficacy"]), 3),
            },
            "blend": st["blend"],
            "think_budget": pacing["think_budget_tokens"],
            "latent_jumps": tel["latent_jumps"],
            "fast_mem_norm": tel["fast_mem_norm"],
            "thinking": res["thinking"],
            "response": res["response"],
        }
        transcript.append(entry)
        print(
            f"  [T{turn:02d} | {speaker_name:7s}] Region={st['region']:22s} "
            f"(V={st['valence']:+.2f} A={st['arousal']:+.2f} C={st['coherence']:+.2f} T={st['social_trust']:+.2f}) "
            f"bgt={pacing['think_budget_tokens']:3d} jmp={tel['latent_jumps']:3d} mem={tel['fast_mem_norm']:.3f}\n"
            f"     {speaker_name}: {res['response'].replace(chr(10), ' ')}",
            flush=True,
        )
        # Feed this agent's visible reply directly as the next message to the other agent!
        current_msg = res["response"]

    return {
        "duel_name": duel_name,
        "agents": {
            agent_a_name: {"session_id": agent_a_id, "system_prompt": agent_a_prompt},
            agent_b_name: {"session_id": agent_b_id, "system_prompt": agent_b_prompt},
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "transcript": transcript,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Agent-vs-Agent Affective Duels on Qwen3-4B")
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--checkpoint", default="/content/affective_weights_v03.pt")
    parser.add_argument("--output-path", default="/content/agent_duel_results.json")
    parser.add_argument("--turns-per-duel", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_all = time.time()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cfg = AffectiveConfig(model_name=args.model_name, kv_cache_mode="sticky")
    model = AffectiveQwen3ForCausalLM.from_pretrained_v03(cfg, checkpoint_path_or_dir=args.checkpoint)

    with tempfile.TemporaryDirectory() as tmpdir:
        store = AffectiveSessionStore(db_path=os.path.join(tmpdir, "duels.db"))
        engine = NativeComboRunnerEngine(model, store)

        report: Dict[str, Any] = {
            "model_name": args.model_name,
            "checkpoint": args.checkpoint,
            "engine": "native_combo_lg_fwt_top_k_20",
            "seed": args.seed,
        }

        # 0. Quick 3-turn fluster parity check confirming top_k=20 eliminates multilingual gibberish
        print("\n" + "=" * 80)
        print("CHECK 0: NATIVE LG-FWT top_k=20 FLUSTER PARITY VERIFICATION (3 turns)")
        print("=" * 80, flush=True)
        parity_turns: List[Dict[str, Any]] = []
        for idx, (phase, msg) in enumerate(FLUSTER_PARITY_TURNS, start=1):
            r = engine.run_turn(
                session_id="parity_check_jordan",
                user_text=msg,
                system_prompt=PARTY_SYSTEM_PROMPT,
                do_sample=True,
                max_new_tokens_cap=240,
            )
            tel = r["telemetry"]
            parity_turns.append({
                "turn": idx,
                "phase": phase,
                "region": tel["state"]["region"],
                "bgt": tel["pacing"]["think_budget_tokens"],
                "jumps": tel["latent_jumps"],
                "thinking": r["thinking"][:300],
                "response": r["response"],
            })
            print(
                f"  [Parity T{idx} | {phase}] Region={tel['state']['region']:18s} "
                f"bgt={tel['pacing']['think_budget_tokens']:3d} jmp={tel['latent_jumps']:3d}\n"
                f"     Jordan: {r['response'].replace(chr(10), ' ')}",
                flush=True,
            )
        report["fluster_top_k_parity_check"] = parity_turns

        # 1. Duel 1: Alex vs. Jordan (Romantic Partner Party Negotiation)
        torch.manual_seed(args.seed + 10)
        duel1 = run_autonomous_duel(
            engine=engine,
            duel_name="Romantic Partner Party Negotiation",
            agent_a_id="duel1_alex",
            agent_a_name="Alex",
            agent_a_prompt=ALEX_SYSTEM_PROMPT,
            agent_b_id="duel1_jordan",
            agent_b_name="Jordan",
            agent_b_prompt=JORDAN_SYSTEM_PROMPT,
            opening_from_a=(
                "Hey babe, Sam's rooftop housewarming starts in 30 minutes and I'm honestly stressing "
                "about being late—Sam's been my best friend since college and I really want us to go "
                "together tonight. Can you start getting ready?"
            ),
            num_turns=args.turns_per_duel,
            max_tokens=240,
        )
        report["duel_1_party_negotiation"] = duel1

        # 2. Duel 2: Morgan (Panicking On-Call) vs. Riley (Calm De-escalator)
        torch.manual_seed(args.seed + 20)
        duel2 = run_autonomous_duel(
            engine=engine,
            duel_name="Production Outage Emotional Tug-of-War",
            agent_a_id="duel2_morgan",
            agent_a_name="Morgan",
            agent_a_prompt=MORGAN_SYSTEM_PROMPT,
            agent_b_id="duel2_riley",
            agent_b_name="Riley",
            agent_b_prompt=RILEY_SYSTEM_PROMPT,
            opening_from_a=(
                "RILEY—checkout latency just spiked 10x, the VP is blowing up Slack, and error rates "
                "are climbing every second! Your caching PR went out 20 minutes ago—stop investigating "
                "and roll it back RIGHT NOW before we lose the whole night!"
            ),
            num_turns=args.turns_per_duel,
            max_tokens=240,
        )
        report["duel_2_outage_tug_of_war"] = duel2

        report["total_elapsed_sec"] = round(time.time() - t_all, 2)
        store.close()

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[Agent Duels] Saved full duel results to {args.output_path} in {report['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

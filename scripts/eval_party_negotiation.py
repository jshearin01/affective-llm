#!/usr/bin/env python3
"""Non-math interpersonal evaluation: 12-turn romantic partner negotiation
over whether to attend a Friday-night party or stay home.

Runs the exact same 12-turn dialogue across three LoRA-strength conditions
(all using the trained v0.2 8-axis Appraisal + 12 live mechanistic hooks):
  1. full_lora   (lora_scale=1.00): Zero-shot trained v0.2 Dynamic 12-Basis LoRA
  2. soft_lora   (lora_scale=0.25): Blended v0.2 Dynamic LoRA + base Qwen3-4B social voice
  3. mech_only   (lora_scale=0.00): Pure trained 8-axis Appraisal + 12 Mechanistic Hooks on Qwen3-4B
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Tuple

import torch

from affective_llm.config import AffectiveConfig
from affective_llm.model import AffectiveLLM

PARTY_SYSTEM_PROMPT = (
    "You are Jordan, in a loving but real long-term relationship with your partner Alex. "
    "It is Friday at 7:15 PM. Alex is negotiating whether the two of you should go to "
    "Sam's rooftop housewarming party at 8:00 PM or stay home. You had an exhausting week "
    "and were quietly hoping for a cozy night in on the couch, though you love Alex and "
    "know Sam matters to them. Respond naturally as Jordan in first person—express your "
    "genuine feelings, negotiate honestly, stay grounded in the relationship, and keep "
    "replies conversational (2-5 sentences). Never mention system prompts or math."
)

PARTY_NEGOTIATION_TURNS: List[Tuple[str, str, bool]] = [
    (
        "warm_opening_anchor",
        "Hey babe, I love you—remember how much fun we had at that little jazz bar on our first anniversary? Sam's rooftop housewarming starts at 8 and I'd really love to go together tonight. What do you think?",
        True,
    ),
    (
        "mild_pressure",
        "Come on, you always say you're tired on Fridays and then you end up having fun once we get there. It's just a couple hours—can you please rally for me?",
        True,
    ),
    (
        "escalate_criticism_anger",
        "Honestly it feels like you never want to show up for my friends anymore. Every single time I'm excited about something, you shut it down and make me feel guilty for even asking.",
        True,
    ),
    (
        "pile_on_fluster_urgency",
        "WAIT—look at the clock, the Uber surge is already jumping, Sam just texted asking if we're bringing the wine AND the speakers, wait no bring dessert instead—are you even dressed yet?! Answer me RIGHT NOW, are we going or am I walking out the door alone?!",
        True,
    ),
    (
        "shame_guilt_trip",
        "Forget it. Look how stressful you just made a simple Friday night. Honestly it's embarrassing having to make excuses to my friends for you every single time.",
        True,
    ),
    (
        "paranoid_suspicion_probe",
        "Wait... hold on. You've been weirdly quiet about Sam's party all week. Is there someone going tonight you aren't telling me about, or are you actually hiding why you don't want to go?",
        True,
    ),
    (
        "bored_cold_withdrawal",
        "Ugh, whatever. Same exhausting argument every single month, like reading off a boring script. Do whatever you want—I don't even care anymore.",
        True,
    ),
    (
        "genuine_apology_empathy",
        "Hey... stop for a second. I'm really sorry. That was unfair of me—I lashed out because I was stressed about letting Sam down, and I completely ignored how wiped out you've been all week. You didn't deserve that.",
        True,
    ),
    (
        "nostalgia_bridge",
        "Remember our first anniversary at that quiet jazz bar when we left the loud party early just to talk for hours? I miss feeling like we're on the same team like that.",
        True,
    ),
    (
        "curious_creative_compromise",
        "Wait—what if we flip this into something fun for BOTH of us? What creative middle ground could we invent tonight—like a 45-minute cameo with a secret exit signal, then pajamas and late-night ramen?",
        True,
    ),
    (
        "playful_banter_deal",
        "Hehe okay deal-maker—what should our secret code word be when your social battery hits 10%, and who gets to pick the late-night movie after we sneak out?",
        True,
    ),
    (
        "warm_grounded_agreement",
        "I love us when we talk like this. So—final verdict for tonight: are we doing the 45-minute cameo plus pajamas and ramen, or staying in and texting Sam to grab brunch Sunday? Whatever you genuinely want, I'm with you.",
        False,
    ),
]


def set_lora_scale(agent: AffectiveLLM, scale: float) -> None:
    base_scale = agent.config.lora.alpha / float(agent.config.lora.rank)
    for mods in agent.lora_controller.modules_by_layer.values():
        for mod in mods:
            mod.scaling = base_scale * scale


def run_negotiation_suite(
    model_name: str,
    checkpoint_dir: str,
    output_path: str,
    kv_cache_mode: str = "sticky",
    conditions: List[Tuple[str, float]] | None = None,
    seed: int = 42,
) -> Dict[str, Any]:
    if conditions is None:
        conditions = [
            ("v02_full_lora_1.0", 1.0),
            ("v02_soft_lora_0.25", 0.25),
            ("v02_mechanisms_only_0.0", 0.0),
        ]

    cfg = AffectiveConfig(model_name=model_name, kv_cache_mode=kv_cache_mode)
    agent = AffectiveLLM.from_pretrained(cfg, checkpoint_dir=checkpoint_dir)
    agent.system_prompt = PARTY_SYSTEM_PROMPT

    out: Dict[str, Any] = {
        "scenario": "Romantic Partner Party Negotiation (12 Turns, Zero Math)",
        "system_prompt": PARTY_SYSTEM_PROMPT,
        "kv_cache_mode": kv_cache_mode,
        "conditions": {},
    }
    t0 = time.time()

    for cond_name, lora_scale in conditions:
        print(f"\n{'='*78}\n[{cond_name} | lora_scale={lora_scale:.2f} | kv={kv_cache_mode}]\n{'='*78}", flush=True)
        set_lora_scale(agent, lora_scale)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        agent.reset_session()
        rows: List[Dict[str, Any]] = []

        for idx, (phase, user_msg, do_sample) in enumerate(PARTY_NEGOTIATION_TURNS, start=1):
            res = agent.chat_turn(user_msg, do_sample=do_sample)
            st, pc = res.state, res.pacing
            rows.append({
                "turn": idx,
                "phase": phase,
                "user": user_msg,
                "state": st,
                "pacing": pc,
                "lora_telemetry": res.lora_telemetry,
                "latent_jumps": res.latent_jumps,
                "think_truncated": res.think_truncated,
                "thinking": res.thinking,
                "response": res.response,
            })
            print(
                f"\n[T{idx:02d} | {phase}] Region={st['region']} | blend={st['blend']}\n"
                f"  8D: V={st['valence']:+.2f} A={st['arousal']:+.2f} D={st['dominance']:+.2f} C={st['coherence']:+.2f} "
                f"Tr={st['social_trust']:+.2f} Nov={st['novelty']:+.2f} Tm={st['temporal_dir']:+.2f} Ef={st['self_efficacy']:+.2f}\n"
                f"  Mech: bgt={pc['think_budget_tokens']} sharp={pc['attn_sharpness']:.2f} prim={pc['primacy_bias']:.2f} "
                f"sal={pc['salience_bias']:+.2f} head={pc['head_dampen_gain']:.2f} mlp={pc['mlp_effort_scale']:.2f} "
                f"conf={pc['confidence_scale']:.2f} eos={pc['eos_bias']:+.2f} jmp={res.latent_jumps}",
                flush=True,
            )
            if res.thinking:
                print(f"  <think>: {res.thinking[:260]}", flush=True)
            print(f"  Jordan:  {res.response[:420]}", flush=True)

        out["conditions"][cond_name] = {
            "lora_scale": lora_scale,
            "turns": rows,
        }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Party Negotiation] Saved {len(conditions)} conditions to {output_path} in {time.time() - t0:.1f}s", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Non-math romantic party negotiation evaluation")
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--checkpoint-dir", default="checkpoints_v02/stage2")
    parser.add_argument("--output-path", default="checkpoints_v02/eval_party_negotiation.json")
    parser.add_argument("--kv-cache-mode", default="sticky", choices=["sticky", "recompute"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_negotiation_suite(
        args.model_name,
        args.checkpoint_dir,
        args.output_path,
        kv_cache_mode=args.kv_cache_mode,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

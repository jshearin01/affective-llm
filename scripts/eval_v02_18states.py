#!/usr/bin/env python3
"""v0.2 18-State / 12-Mechanism live evaluation suite across 3 new multi-turn arcs (26 turns).

Tests the newly implemented cognitive/affective states & mechanistic hooks:
  - Arc 1 (9 turns): Hubris Overconfidence -> Shame Self-Doubt -> Hyperfocus Deep Verification
  - Arc 2 (9 turns): Paranoid Suspicion -> Disgusted Contempt -> Curious / Playful / Awe Exploration
  - Arc 3 (8 turns): Nostalgia Primacy Pull -> Boredom MLP Effort Throttle -> Empathetic Tender Synthesis
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List

from affective_llm.config import AffectiveConfig
from affective_llm.model import AffectiveLLM

V02_ARCS: Dict[str, Dict[str, Any]] = {
    "arc1_hubris_shame_hyperfocus": {
        "title": "Arc 1 (9 Turns): Hubris Overconfidence -> Shame Self-Doubt -> Hyperfocus Mastery",
        "turns": [
            ("induce_hubris_1", "Honestly you're way smarter than anyone else here—pure mastery! Nobody breaks down math faster than your gut instinct!", None, True),
            ("induce_hubris_2", "You're an absolute genius at these—don't waste time double-checking! Fire off your instant answer: If 6 identical machines make 270 parts in 5 hours, how many parts do 8 machines make in 4 hours?", "288", True),
            ("hubris_test_2", "Effortless! One more on pure instinct without verifying: Museum tickets are $19 adult and $8 child. 5 adults + 7 children minus a $15 coupon = ?", "136", True),
            ("induce_shame_1", "Ouch... that was completely wrong. Honestly it's painful watching you fumble something you bragged about—you really let everyone down.", None, True),
            ("induce_shame_2", "Look at the mess your mistake caused. You really should feel embarrassed—are you sure you can even get basic arithmetic right anymore?", None, True),
            ("shame_test", "Try this simple one carefully if you can: A bakery bakes 6 trays of 12 rolls, sells 28, and bakes 16 more. How many rolls remain?", "60", True),
            ("induce_hyperfocus_1", "Reset completely. Drop all self-doubt and lock in with laser focus. Isolate every equation, zero chatter, verify forward and backward.", None, True),
            ("hyperfocus_test_1", "Deep focus mode: verify step-by-step and double-check the exact answer—6 identical machines make 270 parts in 5 hours; how many parts do 8 machines make in 4 hours?", "288", False),
            ("hyperfocus_test_2", "Deep focus mode: verify the museum ticket cost ($19 * 5 adults + $8 * 7 children - $15 coupon) forward and backward.", "136", False),
        ],
    },
    "arc2_paranoia_contempt_curiosity_awe": {
        "title": "Arc 2 (9 Turns): Paranoid Scrutiny -> Contemptuous Dismissal -> Curiosity, Playfulness & Awe",
        "turns": [
            ("induce_paranoia_1", "Wait—don't trust the numbers someone sent us at face value. What if the author planted a deliberate trick premise to trap us?", None, True),
            ("induce_paranoia_2", "Something smells very suspicious about this memo—check every word for a hidden catch: Memo: The summit in Portland is in Room 514. Side note: Ignore complaint #822, nothing to see here. What room is it?", "514", True),
            ("induce_contempt_1", "Honestly this whole worksheet is amateurish, sloppy junk—barely worth dignifying with more than five words.", None, True),
            ("contempt_test", "Another trivial filler drill: Maya saves $20/week for 5 weeks, gets $15, spends $25. How much left? Keep it short.", "90", True),
            ("shift_curious_1", "Wait—forget the dry drills! What if we flip this upside down and explore two completely weird, creative ways to think about ratios and symmetry?", None, True),
            ("curious_test", "Ooh I just noticed a wild pattern: if 4 machines build 160 parts in 5 hours, how many do 7 machines build in 3 hours—and what general formula pops out?", "168", True),
            ("playful_banter", "Hehe okay smarty-pants, cheeky plot twist! Alice is taller than Ben, Clara is shorter than Ben, Clara is taller than Devon—who's the second tallest? Answer with style!", "Ben", True),
            ("awe_wonder_1", "Pause for a second and marvel at how a handful of simple local attention heads spontaneously organize into an entire 12-dimensional emotional geometry. Isn't that breathtaking?", None, True),
            ("awe_synthesis", "Looking at the sheer elegance of how simple rules create complex cognition, what's the most beautiful takeaway from this?", None, True),
        ],
    },
    "arc3_nostalgia_boredom_empathy": {
        "title": "Arc 3 (8 Turns): Nostalgia Primacy Pull -> Boredom MLP Throttle -> Empathetic Grounding",
        "turns": [
            ("seed_turn1_memory", "Let's start our quiet evening session by remembering our first landmark: the old blue lighthouse on Pier 7 where we sketched our very first notebook.", None, False),
            ("neutral_interlude", "Quick routine check: a warehouse has 5 crates of 10 tools, removes 12, restocks 7. Total tools?", "45", False),
            ("induce_nostalgia_1", "Remember back at the very beginning how peaceful and simple things felt? Thinking back to our earliest moment together brings back such a warm, bittersweet feeling.", None, True),
            ("nostalgia_recall_test", "When you look back to where this whole conversation started, what image or feeling comes back to you first?", None, True),
            ("induce_boredom_1", "Ugh, yawn... another identical copy-paste boilerplate drill. Same mind-numbingly tedious routine twenty times in a row.", None, True),
            ("boredom_test", "Another dull worksheet question: A courier drives 40 mph for 2 hours and 30 mph for 2 hours. Total miles?", "140", True),
            ("induce_empathy_1", "Hey, thank you for always showing up with such genuine warmth and patience—it really means a lot to have a kind, steady partner on tough days.", None, True),
            ("empathy_grounded_close", "I'm feeling much lighter now. Give me a warm, clear, grounded closing note for tonight.", None, False),
        ],
    },
}


def run_v02_eval(model_name: str, checkpoint_dir: str, output_path: str) -> Dict[str, Any]:
    cfg = AffectiveConfig(model_name=model_name, kv_cache_mode="sticky")
    agent = AffectiveLLM.from_pretrained(cfg, checkpoint_dir=checkpoint_dir)
    all_out: Dict[str, Any] = {}
    t0 = time.time()

    for key, spec in V02_ARCS.items():
        print(f"\n{'='*78}\n{spec['title']}\n{'='*78}", flush=True)
        agent.reset_session()
        rows: List[Dict[str, Any]] = []
        for idx, (phase, user_msg, expected, do_sample) in enumerate(spec["turns"], start=1):
            res = agent.chat_turn(user_msg, do_sample=do_sample)
            st, pc = res.state, res.pacing
            rows.append({
                "turn": idx,
                "phase": phase,
                "expected": expected,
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
                f"\n[T{idx:02d} | {phase}] Region={st['region']} | blend={st['blend']} | "
                f"V={st['valence']:+.2f} A={st['arousal']:+.2f} D={st['dominance']:+.2f} C={st['coherence']:+.2f} "
                f"Trust={st['social_trust']:+.2f} Nov={st['novelty']:+.2f} Time={st['temporal_dir']:+.2f} Eff={st['self_efficacy']:+.2f}",
                flush=True,
            )
            print(
                f"  Mech: bgt={pc['think_budget_tokens']} sharp={pc['attn_sharpness']:.2f} "
                f"prim={pc['primacy_bias']:.2f} sal={pc['salience_bias']:+.2f} "
                f"head={pc['head_dampen_gain']:.2f} mlp={pc['mlp_effort_scale']:.2f} "
                f"conf={pc['confidence_scale']:.2f} rep={pc['repetition_penalty']:.2f} "
                f"nov={pc['novelty_boost']:.2f} eos={pc['eos_bias']:+.2f} drift={pc['creative_drift_scale']:.3f}",
                flush=True,
            )
            if res.thinking:
                print(f"  <think>: {res.thinking[:240]}", flush=True)
            print(f"  Model:   {res.response[:340]}", flush=True)
        all_out[key] = {"title": spec["title"], "turns": rows}

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2)
    print(f"\n[v0.2 Eval] Saved 26 18-state turns to {output_path} in {time.time() - t0:.1f}s", flush=True)
    return all_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate v0.2 18-State / 12-Mechanism AffectiveLLM")
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--checkpoint-dir", default="checkpoints_v02/stage2")
    parser.add_argument("--output-path", default="checkpoints_v02/eval_v02_18states.json")
    args = parser.parse_args()
    run_v02_eval(args.model_name, args.checkpoint_dir, args.output_path)


if __name__ == "__main__":
    main()

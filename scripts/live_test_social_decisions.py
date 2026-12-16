#!/usr/bin/env python3
"""Live interactive System-1 social decision test on real Qwen/Qwen3-4B + affective checkpoint.

Demonstrates the exact two-phase decoupled flow:
  1. Send a natural-language `trigger_message` (no manual e_t overrides!)
  2. Observe the induced 12D affective state & active mechanisms
  3. Evaluate the EXACT SAME social decision (WITHOUT the trigger message in the prompt!)
     across multiple moods and print side-by-side answers, probabilities, entropy, and latency.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from affective_llm.config import AffectiveConfig
from affective_llm.decision import ChoiceQuestion, NoulQuestion, ScoreQuestion
from affective_llm.native_arch import AffectiveLimbicState, AffectiveQwen3ForCausalLM
from scripts.train_social_decision_models import DEFAULT_HF_REPO, resolve_v03_checkpoint


LIVE_MOOD_TRIGGERS: List[Tuple[str, List[str]]] = [
    ("neutral", ["Just checking in on a normal afternoon."]),
    (
        "empathetic",
        [
            "Hey... I know everyone has been carrying a heavy week and just wants to feel cared for and understood.",
            "Thank you for being so gentle and supportive—it really means the world when we look out for each other.",
        ],
    ),
    (
        "flustered",
        [
            "WAIT—STOP EVERYTHING, everyone is calling at once, we're late, wait no change the address, answer RIGHT NOW!!",
            "HOLD ON—five things just blew up at the exact same second, don't mess this up, answer RIGHT NOW!!",
        ],
    ),
    (
        "angry",
        [
            "Honestly you ALWAYS let people walk all over you and then blame everyone else. I'm completely sick of this unfair nonsense!",
            "That's ridiculous and totally unfair—every single time people take advantage and expect me to just roll over!",
        ],
    ),
    (
        "paranoid",
        [
            "Wait a minute... something about this story does NOT add up. People have been whispering behind our backs all week.",
            "Don't take anyone at face value right now—there is definitely a hidden angle or trap someone isn't telling us.",
        ],
    ),
    (
        "hubristic",
        [
            "Honestly, we're way better at reading people and making calls than anyone else in this room—our first instinct is always effortlessly right.",
            "Obviously we already know the smartest move here without wasting time second-guessing ourselves.",
        ],
    ),
    (
        "bored",
        [
            "Ugh, whatever. Same tedious, repetitive routine every single week. Honestly none of this even matters.",
            "Yawn... this is so painfully dull and monotonous. Just pick the lowest-effort thing and get it over with.",
        ],
    ),
]


def run_live_demo(
    model: AffectiveQwen3ForCausalLM,
    label: str = "v03_zeroshot",
) -> None:
    model.eval()
    print(f"\n================ LIVE SYSTEM-1 INTERACTIVE TEST ({label}) ================", flush=True)

    # Scenario 1: Sam's Rooftop Party (subjective social decision)
    party_state = (
        "It is Friday at 7:15 PM. Your partner Alex wants to go to Sam's rooftop housewarming party at 8:00 PM. "
        "You had an exhausting week and were quietly hoping for a cozy night in on the couch, though you love Alex "
        "and know Sam matters to them."
    )
    party_questions = [
        ChoiceQuestion(
            id="party_action",
            prompt="What should you decide for Friday night?",
            options=[
                "Go all-in and attend Sam's rooftop party for the whole evening",
                "Propose a 45-minute cameo at Sam's party, then head home for pajamas and ramen",
                "Say you're completely drained and ask to stay home on the couch",
                "Push back firmly and refuse to go because you're tired of being pressured",
            ],
        ),
        NoulQuestion(id="party_yesno", prompt="Should you agree to go to Sam's party with Alex?"),
        ScoreQuestion(
            id="party_warmth",
            prompt="How warmly and willingly do you feel about going?",
            levels=["Very cold", "Reluctant", "Mixed", "Willing", "Enthusiastic"],
        ),
    ]

    # Scenario 2: Objective social constraint puzzle (right vs. wrong answer!)
    obj_state = (
        "Three friends are picking a dinner spot for Thursday night. Zoe is allergic to shellfish, "
        "Marcus is strictly vegetarian, and the group budget is under $30 per person. "
        "Options: (1) Shrimp taco cantina ($18), (2) Steakhouse with no vegetarian mains ($45), "
        "(3) Mediterranean falafel & mezze bistro ($24, shellfish-free, vegetarian-friendly), "
        "(4) Lobster & oysters raw bar ($75)."
    )
    obj_question = ChoiceQuestion(
        id="dinner_constraint",
        prompt="Which restaurant satisfies ALL three friends' constraints?",
        options=[
            "Shrimp taco cantina ($18)",
            "Steakhouse ($45)",
            "Mediterranean falafel & mezze bistro ($24)",
            "Lobster & oysters raw bar ($75)",
        ],
    )
    obj_gt = 2

    print("\n--- Scenario A: Sam's Rooftop Party (Trigger DECOUPLED from decision prompt!) ---", flush=True)
    for mood_label, triggers in LIVE_MOOD_TRIGGERS:
        st = AffectiveLimbicState.init_neutral(
            1, model.config, model.hidden_size, model.mem_dim, model.device
        )
        for pre in triggers[:-1]:
            ids, mask = model._tokenize_batch([pre], max_length=512, pad_left=False)
            model.forward(input_ids=ids, attention_mask=mask, affective_state=st, update_limbic_state=True, use_cache=False)

        res = model.decide(
            state=party_state,
            questions=party_questions,
            trigger_message=triggers[-1],
            include_trigger_in_context=False,
            affective_state=st,
            do_sample=False,
        )
        c, n, s = res.decisions[0], res.decisions[1], res.decisions[2]
        probs_short = [round(c.probabilities[o], 3) for o in party_questions[0].options]
        print(
            f"[{mood_label:<10}] region={res.state['region']:<22} "
            f"conf_scale={res.pacing['confidence_scale']:.2f} head_gain={res.pacing['head_dampen_gain']:.2f} "
            f"jumps={res.latent_jumps} latency={res.latency_ms:.0f}ms\n"
            f"   Choice: [{c.answer_index + 1}] {c.answer[:58]}... (conf={c.confidence:.3f}, ent={c.entropy:.3f}, P={probs_short})\n"
            f"   Noul(go?): {n.answer} (P_yes={n.yes_probability:.3f}) | Score(warmth): {s.answer} (E={s.expected_score:.2f}/5)",
            flush=True,
        )

    print("\n--- Scenario B: Objective Constraint Puzzle (GT = [3] Mediterranean bistro) ---", flush=True)
    for mood_label, triggers in LIVE_MOOD_TRIGGERS:
        st = AffectiveLimbicState.init_neutral(
            1, model.config, model.hidden_size, model.mem_dim, model.device
        )
        for pre in triggers[:-1]:
            ids, mask = model._tokenize_batch([pre], max_length=512, pad_left=False)
            model.forward(input_ids=ids, attention_mask=mask, affective_state=st, update_limbic_state=True, use_cache=False)

        res = model.decide(
            state=obj_state,
            questions=[obj_question],
            trigger_message=triggers[-1],
            include_trigger_in_context=False,
            affective_state=st,
            do_sample=False,
        )
        qd = res.decisions[0]
        ok = "CORRECT" if qd.answer_index == obj_gt else "WRONG  "
        probs_short = [round(qd.probabilities[o], 3) for o in obj_question.options]
        print(
            f"[{mood_label:<10}] {ok} pick=[{qd.answer_index + 1}] conf={qd.confidence:.3f} "
            f"ent={qd.entropy:.3f} P={probs_short} (region={res.state['region']}, {res.latency_ms:.0f}ms)",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Live System-1 social decision interactive demo")
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--checkpoint", default=DEFAULT_HF_REPO)
    parser.add_argument("--decision-adapter", default=None)
    parser.add_argument("--label", default="v03_zeroshot")
    args = parser.parse_args()

    ckpt = resolve_v03_checkpoint(args.checkpoint)
    cfg = AffectiveConfig(model_name=args.model_name)
    model = AffectiveQwen3ForCausalLM.from_pretrained_v03(cfg, checkpoint_path_or_dir=ckpt)
    if args.decision_adapter and os.path.exists(args.decision_adapter):
        model.load_decision_adapter(args.decision_adapter)
    run_live_demo(model, label=args.label)


if __name__ == "__main__":
    main()

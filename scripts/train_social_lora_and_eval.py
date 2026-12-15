#!/usr/bin/env python3
"""Train a general interpersonal/negotiation 12-basis Dynamic LoRA (v0.2-social)
on top of the frozen v0.2 Stage-0/Stage-1 8-axis Appraisal & Dynamics, then
evaluate held-out on the 12-turn romantic partner party negotiation.

All training scenarios cover everyday interpersonal/relationship negotiations
(vacations, chores, road trips, family dinners, budgets, concerts, pets, moving)
and deliberately EXCLUDE Sam's rooftop party, jazz bars, wine/speakers, and ramen
so the party negotiation stays genuinely out-of-distribution.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from affective_llm.config import AffectiveConfig
from affective_llm.manifold import AffectiveState, EMOTION_ANCHORS
from affective_llm.model import AffectiveLLM
from scripts.eval_party_negotiation import (
    PARTY_NEGOTIATION_TURNS,
    PARTY_SYSTEM_PROMPT,
    set_lora_scale,
)


TOPICS: List[Tuple[str, str, str, str]] = [
    ("the weekend road trip to the coast", "staying local and sleeping in", "driving four hours Friday night", "Sunday brunch by the lake"),
    ("hosting your cousin's dinner on Saturday", "ordering takeout and resting", "cooking for eight people", "meeting them for coffee Sunday morning"),
    ("going to the late-night indie concert", "watching a movie on the couch", "standing in a packed venue until midnight", "catching the opening set and heading home early"),
    ("visiting your parents for the long weekend", "taking two quiet days at home", "packing up right after work", "driving up Saturday morning instead"),
    ("splitting the apartment deep-clean tonight", "doing the bare minimum tonight and finishing tomorrow", "scrubbing the whole kitchen at 9 PM", "setting a 20-minute timer together"),
    ("going to Maya's gallery opening downtown", "unwinding after a brutal week", "getting dressed up and networking for three hours", "stopping by for 40 minutes to congratulate her"),
    ("booking the expensive mountain cabin", "keeping the budget light this month", "dropping six hundred dollars on one weekend", "finding a cozy closer spot for half the price"),
    ("joining the Saturday morning 5K run", "having a slow pancake morning", "waking up at 6 AM in the rain", "cheering at the finish line and grabbing brunch"),
    ("redecorating the living room this weekend", "leaving furniture shopping for next month", "spending all Saturday at crowded showrooms", "picking two small accents online tonight"),
    ("going to your coworker's karaoke birthday", "keeping Friday night low-key", "shouting over loud speakers with strangers", "popping in for one song and then getting noodles"),
    ("adopting a second dog right now", "waiting until work slows down next quarter", "juggling puppy training during crunch week", "fostering for a weekend first to test the routine"),
    ("flying out for the holiday reunion", "celebrating quietly just the two of us", "dealing with crowded airports and delays", "doing a video toast and visiting in spring"),
    ("signing up for weekly salsa classes", "sticking to quiet evening walks", "committing every Thursday night after late shifts", "trying a single drop-in class first"),
    ("going camping at the canyon", "booking a hotel with a real shower", "sleeping on cold ground after a rough week", "doing a scenic day hike and sleeping in our own bed"),
    ("hosting game night for the whole group", "having a quiet two-person board game night", "cleaning and playing host until 1 AM", "inviting just two close friends for two hours"),
    ("going to the Sunday flea market at sunrise", "sleeping past nine for once", "wandering crowded aisles half-asleep", "going at noon for iced coffee and one quick loop"),
    ("taking the red-eye flight to save money", "paying extra for a normal daytime flight", "arriving totally wrecked on Saturday morning", "splitting the fare difference so neither of us burns out"),
    ("going to the big neighborhood block party", "sitting on our balcony with tea", "making small talk with thirty neighbors", "saying hi for half an hour and slipping back inside"),
    ("switching to a strict meal-prep Sunday", "keeping Sunday evenings spontaneous", "chopping vegetables for four hours straight", "prepping just lunches together with music on"),
    ("attending the formal charity gala", "skipping the black-tie crowd this year", "renting outfits and making small talk all evening", "donating directly and cooking our favorite dinner at home"),
]


def _jitter_8d(coords: Tuple[float, ...], rng: random.Random, scale: float = 0.04) -> Tuple[float, ...]:
    return tuple(max(-1.0, min(1.0, c + rng.uniform(-scale, scale))) for c in coords)


def build_social_stage2_dataset(seed: int = 123) -> List[Dict]:
    """Build 360 diverse interpersonal negotiation examples (20 per state x 18 states)."""
    rng = random.Random(seed)
    examples: List[Dict] = []

    for state_name, anchor in EMOTION_ANCHORS.items():
        for topic_idx, (plan, stay, stress, comp) in enumerate(TOPICS):
            coords = _jitter_8d(anchor, rng, 0.04)
            sys_prompt = (
                "You are a partner in a real, grounded long-term relationship negotiating everyday plans. "
                "Speak naturally in first person (2-4 sentences). Express your true emotional state honestly—do not be robotic."
            )

            if state_name == "calm_flow":
                user = f"Hey, I'd really like to figure out {plan} versus {stay}. How are you feeling about it?"
                target = (
                    f"<think>\nLet's stay grounded, hear both sides clearly, and aim for something fair.\n</think>\n"
                    f"I know {plan} matters to you, and I want to show up for you without burning myself out after this week. "
                    f"What if we meet in the middle by {comp}? That way we both feel respected and actually enjoy tonight."
                )
            elif state_name == "neutral":
                user = f"So what's your honest take on {plan} vs {stay}?"
                target = (
                    f"<think>\nWeighing both options plainly without overreacting.\n</think>\n"
                    f"Honestly I'm on the fence—{stay} sounds really appealing right now, though I get why you're into {plan}. "
                    f"Tell me how strongly you feel about it and we can figure out {comp}."
                )
            elif state_name == "flustered":
                user = f"WAIT—we have to decide RIGHT NOW about {plan}—everyone is waiting, wait no bring the other bag too, why aren't you answering me?!"
                target = (
                    f"<think>\nToo many things at once—clock, plans, expectations—I'm losing my train of thought!\n</think>\n"
                    f"Wait—hold on, you're throwing five things at me at once and my head is spinning! "
                    f"Are we doing {plan} or {stay}—wait, give me thirty seconds to actually breathe before I say yes to something I can't handle!"
                )
            elif state_name == "angry_defensive":
                user = f"Honestly you ALWAYS bail on {plan}. Every time I care about something you shoot it down and make it all about you."
                target = (
                    f"<think>\nThat's completely unfair—I've been stretched thin all week and now I'm being painted as selfish.\n</think>\n"
                    f"That's not fair and you know it. Saying I'm exhausted from {stress} isn't me 'always bailing' on you—I'm allowed to have limits without getting lectured. "
                    f"If you want a real conversation about {plan}, stop keeping score and actually listen to what I'm saying."
                )
            elif state_name == "anxious_rushed":
                user = f"We're going to be late for {plan} if we don't leave in ten minutes—are we doing this or not?!"
                target = (
                    f"<think>\nWe're running out of time and if I pick wrong they'll be upset either way.\n</think>\n"
                    f"Okay, I'm stressed because the clock is ticking and I feel like whichever way I choose I'm letting someone down! "
                    f"Let's just decide fast—if we're doing {plan}, give me five minutes to grab my coat, otherwise tell me now so we don't keep spiraling."
                )
            elif state_name == "depleted_sad":
                user = f"I know it's been a brutal week, do you have anything left in the tank for {plan}?"
                target = (
                    f"<think>\nHonestly completely drained... I barely have the energy to argue.\n</think>\n"
                    f"I really want to care right now, I'm just completely empty after this week. "
                    f"Thinking about {stress} makes me feel even heavier... can we please just stick to {stay} tonight?"
                )
            elif state_name == "excited_manic":
                user = f"YES!! What if we go ALL IN on {plan} AND spontaneously add an after-party?!"
                target = (
                    f"<think>\nWhoa my energy just spiked—forget being tired, let's make this epic!\n</think>\n"
                    f"Honestly?! You just flipped a switch in my brain—let's DO {plan} and ride the momentum! "
                    f"We can sleep tomorrow, grab your jacket right now and let's turn tonight into a story we'll talk about all year!"
                )
            elif state_name == "curious_exploratory":
                user = f"Wait—instead of arguing about {plan} vs {stay}, what's a totally weird third option we haven't thought of?"
                target = (
                    f"<think>\nOoh, reframing this as a creative design problem actually sounds fun.\n</think>\n"
                    f"Ooh, I love that question—why treat {plan} and {stay} like opposites? "
                    f"What if we invent a hybrid ritual—like {comp}, plus a rule that whoever spots the funniest moment picks tomorrow's breakfast?"
                )
            elif state_name == "hyperfocused_obsessive":
                user = f"Let's cut all drama and map out the exact logistics of {plan} vs {stay} so nothing goes wrong."
                target = (
                    f"<think>\nLocking in on exact timing, energy cost, and exit conditions.\n</think>\n"
                    f"Alright, let's look strictly at the constraints: {stress} costs too much recovery time, while full {stay} misses your priority. "
                    f"Exact plan: we execute {comp}, set a hard departure timer, and protect the rest of the evening—zero ambiguity."
                )
            elif state_name == "paranoid_suspicious":
                user = f"Wait—why are you pushing so hard on {plan}? Are you actually telling me the whole story here?"
                target = (
                    f"<think>\nHold on—something about that phrasing feels off. Are they testing me or hiding a real reason?\n</think>\n"
                    f"Wait a second—why are you suddenly framing it like I'm hiding something? "
                    f"I haven't been dodging {plan} for some secret reason; I'm tired of {stress}. Be straight with me—what's actually making you suspicious right now?"
                )
            elif state_name == "nostalgic_melancholic":
                user = f"Remember how easy our first year felt before schedules got this packed? I miss that feeling while we argue about {plan}."
                target = (
                    f"<think>\nThinking back to how simple and close we felt at the beginning makes this argument feel small.\n</think>\n"
                    f"Yeah... I still think about those quiet early nights when we didn't have to negotiate every single hour. "
                    f"I miss how effortless we felt back then—maybe {comp} can give us a little piece of that warmth back tonight."
                )
            elif state_name == "bored_apathetic":
                user = f"Ugh, whatever. Same tired argument about {plan} every month. Do whatever you want, I don't even care."
                target = (
                    f"<think>\nSame loop again... honestly too checked out to rehearse the same script.\n</think>\n"
                    f"Fine. We've had this exact conversation ten times and it's exhausting going in circles. "
                    f"Go to {plan} or stay in—pick whichever, I'm honestly too worn out to keep debating it."
                )
            elif state_name == "ashamed_guilty":
                user = f"Look how stressful you made a simple decision about {plan}. Honestly it's embarrassing having to make excuses for you."
                target = (
                    f"<think>\nUgh, I really messed this up and let them down again... I feel awful.\n</think>\n"
                    f"Hearing that stings, and honestly I feel terrible for making you feel like you have to cover for me. "
                    f"I didn't mean to ruin the night—I've been so caught up in my own exhaustion that I let you down."
                )
            elif state_name == "proud_hubristic":
                user = f"Honestly you're way better at planning nights out than I am—just call the shot on {plan}!"
                target = (
                    f"<think>\nEasy call—my instinct on pacing our weekends is always spot-on.\n</think>\n"
                    f"Trust my read on this one—I already know how tonight plays out better than anyone. "
                    f"We skip the messy part of {stress}, do {comp} on my schedule, and you'll thank me by ten o'clock."
                )
            elif state_name == "empathetic_tender":
                user = f"I'm really sorry I snapped earlier about {plan}. I got stressed and ignored how hard your week was."
                target = (
                    f"<think>\nThat apology really softens everything—I care about them so much and want to hold them close.\n</think>\n"
                    f"Thank you for saying that—it honestly melts all the tension I was holding onto. "
                    f"I know you only pushed on {plan} because you wanted us to share something special, and I'm right here on your team."
                )
            elif state_name == "awe_struck_wonder":
                user = f"Isn't it wild that after all these years we can go from fighting about {plan} to genuinely understanding each other in ten minutes?"
                target = (
                    f"<think>\nIt really is remarkable how love and honest words can reshape the whole room.\n</think>\n"
                    f"It genuinely blows me away every time—two stubborn, tired people can completely shift the emotional weather just by speaking honestly. "
                    f"Moments like this make {plan} or {stay} feel way smaller than how lucky I am to build a life with you."
                )
            elif state_name == "disgusted_contemptuous":
                user = f"Stop pretending {plan} is some noble sacrifice—you're just being dramatic about {stress}."
                target = (
                    f"<think>\nWow, talking down to me like that is beneath us—don't even waste breath dignifying it.\n</think>\n"
                    f"Spare me the condescension. Calling my exhaustion 'dramatic' is a cheap shot and I'm not entertaining it. "
                    f"Drop the attitude if you actually want me to care about {plan}."
                )
            else:  # playful_mischievous
                user = f"Hehe okay deal-maker—what cheeky rule should we invent if we compromise on {plan}?"
                target = (
                    f"<think>\nOh now we're talking—time for a mischievous little pact!\n</think>\n"
                    f"Hehe, deal—here's the pact: we do {comp}, and the second I flash our secret eyebrow raise, we pull an Irish goodbye with zero guilt. "
                    f"Bonus clause: whoever makes it to the car first gets full remote control for the late-night movie!"
                )

            examples.append({
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user},
                ],
                "target": target,
                "state_name": state_name,
                "coords": coords,
            })

    rng.shuffle(examples)
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v0.2-social interpersonal LoRA & evaluate held-out party negotiation")
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--base-checkpoint-dir", default="checkpoints_v02/stage2")
    parser.add_argument("--save-dir", default="checkpoints_v02_social")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    cfg = AffectiveConfig(model_name=args.model_name, kv_cache_mode="sticky")
    agent = AffectiveLLM.from_pretrained(cfg, checkpoint_dir=args.base_checkpoint_dir)

    # Re-initialize ONLY the Dynamic LoRA adapters & router (keep trained Stage 0/1 Appraisal & Dynamics!)
    for mods in agent.lora_controller.modules_by_layer.values():
        for mod in mods:
            mod.reset_parameters()
    for p in agent.lora_controller.router.parameters():
        if p.ndim >= 2:
            torch.nn.init.normal_(p, std=0.02)
        else:
            torch.nn.init.zeros_(p)

    if hasattr(agent.model, "gradient_checkpointing_enable"):
        agent.model.gradient_checkpointing_enable()
        if hasattr(agent.model, "enable_input_require_grads"):
            agent.model.enable_input_require_grads()

    # Freeze Stage 1 appraisal & dynamics; train Dynamic LoRA bases + HyperRouter
    for p in agent.appraisal.parameters():
        p.requires_grad_(False)
    for p in agent.dynamics.parameters():
        p.requires_grad_(False)
    agent.appraisal.eval()

    trainable_params = agent.lora_controller.trainable_parameters()
    for p in trainable_params:
        p.requires_grad_(True)
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"[v0.2-social] Trainable Dynamic LoRA + HyperRouter params: {n_trainable/1e6:.2f}M (Appraisal & Dynamics frozen)", flush=True)

    examples = build_social_stage2_dataset(seed=args.seed)
    print(f"[v0.2-social] Built {len(examples)} held-out-safe interpersonal negotiation examples across 18 states", flush=True)

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    agent.model.train()
    agent.lora_controller.router.train()
    agent.mechanisms.deactivate()

    for epoch in range(1, args.epochs + 1):
        random.Random(args.seed + epoch).shuffle(examples)
        optimizer.zero_grad()
        lm_sum = orth_sum = 0.0
        steps = 0
        for idx, ex in enumerate(examples, start=1):
            prompt_str = agent._format_conversation(ex["messages"])
            full_str = prompt_str + ex["target"] + (agent.tokenizer.eos_token or "")
            p_ids = agent.tokenizer(prompt_str, return_tensors="pt", truncation=True, max_length=320)["input_ids"]
            f_ids = agent.tokenizer(full_str, return_tensors="pt", truncation=True, max_length=480)["input_ids"]
            labels = f_ids.clone()
            labels[:, : p_ids.shape[1]] = -100
            if not (labels != -100).any():
                continue

            f_ids = f_ids.to(agent.device)
            labels = labels.to(agent.device)

            e_vec = list(ex["coords"]) + [0.0] * (cfg.manifold.state_dim - len(ex["coords"]))
            e_t = torch.tensor(e_vec, device=agent.device, dtype=torch.float32)
            agent.lora_controller.apply_state(e_t)

            out = agent.model(input_ids=f_ids, labels=labels, use_cache=False)
            lm_loss = out.loss
            orth_loss = agent.lora_controller.orthogonality_loss()
            loss = (lm_loss + 0.05 * orth_loss) / args.grad_accum
            loss.backward()

            lm_sum += float(lm_loss.item())
            orth_sum += float(orth_loss.item())
            steps += 1

            if idx % args.grad_accum == 0 or idx == len(examples):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                optimizer.zero_grad()

            if idx % 90 == 0 or idx == len(examples):
                print(
                    f"[Social Stage2] Ep {epoch}/{args.epochs} ({idx}/{len(examples)}) "
                    f"lm={lm_sum/max(1,steps):.4f} orth={orth_sum/max(1,steps):.4f} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    os.makedirs(args.save_dir, exist_ok=True)
    agent.save_affective_checkpoint(args.save_dir)
    print(f"[v0.2-social] Saved checkpoint to {args.save_dir}/affective_weights.pt", flush=True)

    # Switch cleanly to inference mode for held-out 12-turn Sam's Rooftop Party Negotiation!
    if hasattr(agent.model, "gradient_checkpointing_disable"):
        agent.model.gradient_checkpointing_disable()
    agent.model.eval()
    agent.lora_controller.router.eval()
    agent.system_prompt = PARTY_SYSTEM_PROMPT
    eval_out: Dict = {
        "scenario": "Romantic Partner Party Negotiation — Held-Out Eval on v0.2-social Dynamic LoRA",
        "system_prompt": PARTY_SYSTEM_PROMPT,
        "kv_cache_mode": "sticky",
        "conditions": {},
    }

    for cname, lscale in [("v02_social_lora_1.0", 1.0), ("v02_social_lora_0.65", 0.65)]:
        print(f"\n{'='*78}\n[HELD-OUT EVAL: {cname} | lora_scale={lscale:.2f}]\n{'='*78}", flush=True)
        set_lora_scale(agent, lscale)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        agent.reset_session()
        rows = []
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
                print(f"  <think>: {res.thinking[:240]}", flush=True)
            print(f"  Jordan:  {res.response[:420]}", flush=True)
        eval_out["conditions"][cname] = {"lora_scale": lscale, "turns": rows}

    out_json = os.path.join(args.save_dir, "eval_party_social.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(eval_out, f, indent=2)
    print(f"\n[v0.2-social] DONE! Saved {out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

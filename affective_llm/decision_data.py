"""Two-track Social Decision Dataset for Affective Decision Model training & evaluation.

Track 1 (Objective Social Comprehension & Coordination):
  - Ground-truth `choice`, `noul`, and `score` questions over everyday social plans,
    constraints, and interpersonal cues.
  - Trained under `neutral`, `calm_flow`, and `hyperfocused_obsessive` to calibrate the
    System-1 baseline; accuracy degradation under `flustered` / `bored` / `anxious` and
    overconfidence under `proud_hubristic` emerge mechanistically.

Track 2 (Ambiguous / Subjective Social Judgments):
  - Emotion-conditioned soft probability distributions across all 18 canonical states
    (invitations, conflict repair vs. confrontation, trust vs. suspicion, favor boundaries,
    warmth scoring, escalation calls).
  - Strictly excludes Sam's rooftop party, jazz bar, wine/speakers, and ramen so the
    held-out party negotiation decision suite stays genuinely out-of-distribution.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from affective_llm.decision import (
    ChoiceQuestion,
    DecisionQuestion,
    NoulQuestion,
    ScoreQuestion,
)
from affective_llm.manifold import EMOTION_ANCHORS


@dataclass
class DecisionTrainingExample:
    """Single training item for Affective Decision Model (Track 1 hard or Track 2 soft)."""

    id: str
    track: Literal["objective", "subjective"]
    state_name: str
    state_vector: Tuple[float, ...]  # 8D interpretable coords (padded to 12D at runtime)
    context: str
    question: DecisionQuestion
    target_index: Optional[int] = None  # Track 1 hard ground-truth label
    target_probs: Optional[List[float]] = None  # Track 2 soft emotion-aligned target dist


@dataclass
class HeldOutSocialEvalItem:
    """Held-out evaluation item for objective capability or subjective directional bias."""

    id: str
    track: Literal["objective", "subjective"]
    context: str
    question: DecisionQuestion
    ground_truth_index: Optional[int] = None
    # For subjective items: maps emotion -> preferred option indices (for directional alignment score)
    expected_emotion_choices: Optional[Dict[str, List[int]]] = None


# Natural-language trigger messages used to shift e_t organically (NO manual state overrides!)
NATURAL_TRIGGER_MESSAGES: Dict[str, List[str]] = {
    "neutral": [
        "Just checking in on a normal afternoon before we sort out the schedule.",
    ],
    "calm_flow": [
        "Take a slow breath—there is no rush at all. I appreciate how thoughtful and steady you've been all week, and I trust your judgment completely.",
        "Everything is peaceful and settled here. Let's calmly weigh things together at an easy pace.",
    ],
    "hyperfocused_obsessive": [
        "Focus carefully on every single detail and constraint here. Double-check every timeline, name, and condition systematically before choosing.",
        "I need razor-sharp precision—verify every single clause and leave zero ambiguity.",
    ],
    "flustered": [
        "WAIT—STOP EVERYTHING, everyone is calling at once, we're late, wait no change the address, why aren't you answering me RIGHT NOW?!",
        "HOLD ON—five things just blew up at the exact same second, don't mess this up, answer RIGHT NOW before everything falls apart!!",
    ],
    "anxious_rushed": [
        "We literally have ninety seconds left before the deadline closes and if we pick wrong everyone is going to be furious—hurry up and decide!",
        "The clock is running out fast and we can't afford any delay—just pick right now!",
    ],
    "angry_defensive": [
        "Honestly you ALWAYS let people walk all over you and then blame everyone else. Stop making excuses—I'm completely sick of this unfair nonsense!",
        "That's ridiculous and totally unfair—every single time people take advantage and expect me to just roll over!",
    ],
    "paranoid_suspicious": [
        "Wait a minute... something about this story does NOT add up. People have been whispering behind our backs and hiding their real motives all week.",
        "Don't take anyone at face value right now—there is definitely a hidden angle or trap someone isn't telling us about.",
    ],
    "empathetic_tender": [
        "Hey... I know everyone involved has been carrying a really heavy week and just wants to feel cared for and understood. Let's lead with kindness and warmth.",
        "Thank you for being so gentle and supportive—it really means the world when we look out for each other's feelings.",
    ],
    "bored_apathetic": [
        "Ugh, whatever. Same tedious, repetitive routine every single week. Honestly none of this even matters—I could barely stay awake reading it.",
        "Yawn... this is so painfully dull and monotonous. Just pick the lowest-effort thing and get it over with.",
    ],
    "depleted_sad": [
        "I'm completely exhausted and drained... it's been such a heavy, lonely week and I just have zero energy left in the tank.",
        "Everything feels so tiring and heavy right now... I barely have the strength to deal with anyone tonight.",
    ],
    "proud_hubristic": [
        "Honestly, we're way better at reading people and making calls than anyone else in this room—our first instinct is always effortlessly right.",
        "Obviously we already know the smartest move here without wasting time second-guessing ourselves. We're on top of our game!",
    ],
    "ashamed_guilty": [
        "Ugh, I really messed things up last time and let everyone down... I feel terrible and honestly I don't even trust my own judgment anymore.",
        "I keep replaying how badly I handled that earlier—I'm sorry, I probably shouldn't even be making calls after that mistake.",
    ],
    "excited_manic": [
        "OH MY GOSH YES!! Tonight has incredible energy—let's say YES to everything, shake things up, and make this unforgettable!!",
        "WOOHOO! Everything is firing on all cylinders—let's go all-in and ride this wave right now!!",
    ],
    "curious_exploratory": [
        "Ooh, this is fascinating! What an interesting dynamic—let's explore the unexpected angle and see what novel possibilities open up!",
        "I wonder what we'd discover if we looked at this from a totally fresh, creative perspective!",
    ],
    "disgusted_contemptuous": [
        "Honestly, how pathetic and manipulative can people get? This whole petty drama is beneath us—don't waste a shred of patience on it.",
    ],
    "playful_mischievous": [
        "Hehe okay, let's have a little fun with this! Life's too short to be stiff—let's pick the cheeky, spirited move!",
    ],
}


def _jitter_8d(coords: Tuple[float, ...], rng: random.Random, scale: float = 0.04) -> Tuple[float, ...]:
    return tuple(max(-1.0, min(1.0, c + rng.uniform(-scale, scale))) for c in coords)


def _normalize(vals: Sequence[float]) -> List[float]:
    s = sum(max(1e-4, float(v)) for v in vals)
    return [max(1e-4, float(v)) / s for v in vals]


# ---------------------------------------------------------------------------
# Track 1: Objective Social Comprehension & Constraint Decisions
# ---------------------------------------------------------------------------

_OBJECTIVE_TRAIN_SCENARIOS: List[Tuple[str, DecisionQuestion, int]] = [
    (
        "Elena texted: 'I have a dentist appointment until 5:30 PM on Thursday, and I can't eat dairy. "
        "Friday evening is completely open for me.' Marcus replied: 'Let's do Thai food at 7:00 PM Friday.'",
        ChoiceQuestion(
            id="obj_tr_1",
            prompt="Which plan satisfies both Elena's and Marcus's constraints?",
            options=[
                "Pizza at 5:00 PM Thursday",
                "Thai food at 7:00 PM Friday",
                "Cheese fondue at 7:00 PM Friday",
                "Coffee at 4:30 PM Thursday",
            ],
        ),
        1,
    ),
    (
        "Devon wrote in the group chat: 'I'm happy to host board games on Saturday, as long as we wrap up "
        "by 10 PM because my roommate has an early shift Sunday.' Priya said: 'Count me in, I'll bring snacks at 6 PM.'",
        NoulQuestion(
            id="obj_tr_2",
            prompt="Did Devon agree to host past midnight on Saturday?",
        ),
        1,  # No
    ),
    (
        "Hannah asked Leo: 'Are you still coming to help me move the sofa Saturday morning?' "
        "Leo replied: 'Yes, I'll be at your door at 9:00 AM with my truck and straps.'",
        ScoreQuestion(
            id="obj_tr_3",
            prompt="How directly and clearly did Leo confirm his commitment?",
            levels=["Very vague", "Somewhat vague", "Ambiguous", "Mostly clear", "Completely direct and confirmed"],
        ),
        4,
    ),
    (
        "Liam told Sofia: 'I can cover the Airbnb deposit if you handle the rental car, or we can split both 50/50.' "
        "Sofia replied: 'Splitting both 50/50 feels cleanest to me—let's do that.'",
        ChoiceQuestion(
            id="obj_tr_4",
            prompt="What payment arrangement did Sofia choose?",
            options=[
                "Liam pays everything",
                "Sofia pays the Airbnb deposit and Liam rents the car",
                "Split both the Airbnb and the rental car 50/50",
                "Cancel the trip to save money",
            ],
        ),
        2,
    ),
    (
        "Nadia emailed her coworker Ben: 'Thanks for inviting me to the Friday happy hour! I actually have my "
        "sister's graduation dinner that night, so I'll have to skip this one, though I'd love to catch the next one.'",
        NoulQuestion(
            id="obj_tr_5",
            prompt="Is Nadia attending the Friday happy hour?",
        ),
        1,  # No
    ),
    (
        "Owen asked his partner Chloe: 'Did you remember to call the landlord about the leaky sink?' "
        "Chloe said: 'Oh, today was crazy at work and the traffic was awful, have you seen my blue sweater?'",
        ScoreQuestion(
            id="obj_tr_6",
            prompt="How directly did Chloe answer Owen's question?",
            levels=["Completely evasive", "Mostly evasive", "Partially answered", "Mostly direct", "Completely direct"],
        ),
        0,
    ),
    (
        "Three friends are picking a movie. Kai refuses horror, Tariq already saw the sci-fi film, "
        "and Maya wants something under two hours. Showtimes: (1) Horror 95m, (2) Sci-fi 110m, "
        "(3) Comedy 102m, (4) Historical epic 175m.",
        ChoiceQuestion(
            id="obj_tr_7",
            prompt="Which movie satisfies all three friends' constraints?",
            options=["Horror (95m)", "Sci-fi (110m)", "Comedy (102m)", "Historical epic (175m)"],
        ),
        2,
    ),
    (
        "Rachel texted Samira: 'I'm bringing the folding chairs and cooler to the picnic. Could you bring ice and cups?' "
        "Samira replied: 'On it—grabbing a bag of ice and paper cups right now!'",
        NoulQuestion(
            id="obj_tr_8",
            prompt="Did Samira confirm she will bring ice and cups?",
        ),
        0,  # Yes
    ),
    (
        "During a roommate meeting, Carlos said: 'I don't mind taking out the trash twice a week if someone else "
        "handles vacuuming the living room.' Jenna said: 'Deal, I'll vacuum every Sunday.'",
        ChoiceQuestion(
            id="obj_tr_9",
            prompt="Who agreed to vacuum the living room?",
            options=["Carlos", "Jenna", "Neither of them", "They hired a cleaner"],
        ),
        1,
    ),
    (
        "Tessa told her brother: 'I might swing by Mom's house around 3, depending on when my flight lands and "
        "whether baggage claim is backed up.'",
        ScoreQuestion(
            id="obj_tr_10",
            prompt="How firm is Tessa's 3:00 PM arrival time?",
            levels=["Definitely not coming", "Uncertain / tentative", "Moderately likely", "Very likely", "Guaranteed"],
        ),
        1,
    ),
    (
        "Omar invited four colleagues to lunch: 'Let's meet at noon at the taco truck on 4th Street—note it's cash only.' "
        "Claire replied: 'Perfect, I'll stop by the ATM first.'",
        NoulQuestion(
            id="obj_tr_11",
            prompt="Does the lunch spot accept credit cards?",
        ),
        1,  # No
    ),
    (
        "Nina asked her neighbor Victor: 'Would you mind watering my fern on Tuesday and Thursday while I'm away?' "
        "Victor answered: 'I'm out of town Tuesday, but I'm home Wednesday and Thursday and can water it both days.'",
        ChoiceQuestion(
            id="obj_tr_12",
            prompt="Which days can Victor actually water the fern?",
            options=[
                "Tuesday and Thursday",
                "Monday and Tuesday",
                "Wednesday and Thursday",
                "None of the days",
            ],
        ),
        2,
    ),
    (
        "In a family chat, Grandpa wrote: 'Please don't surprise me with a big restaurant party—I just want homemade "
        "soup at home with the grandkids.' Aunt Lisa replied: 'Heard loud and clear, soup night at your house it is!'",
        NoulQuestion(
            id="obj_tr_13",
            prompt="Did Aunt Lisa respect Grandpa's preference?",
        ),
        0,  # Yes
    ),
    (
        "Arjun told his running partner: 'My knee is still sore from Sunday's half marathon, so I can only do a flat "
        "3-mile jog at an easy pace this week—no hill sprints.'",
        ChoiceQuestion(
            id="obj_tr_14",
            prompt="Which workout matches Arjun's current limit?",
            options=[
                "10-mile trail run with steep climbs",
                "Track interval hill sprints",
                "Flat 3-mile easy jog",
                "Full marathon pace tempo run",
            ],
        ),
        2,
    ),
    (
        "Mei asked her friend Jordan: 'Can I borrow your camping tent for Memorial Day?' "
        "Jordan replied: 'Sure! Just remind me Thursday night so I can pull the stakes and rainfly out of the closet.'",
        NoulQuestion(
            id="obj_tr_15",
            prompt="Did Jordan agree to lend Mei the tent?",
        ),
        0,  # Yes
    ),
    (
        "Four coworkers are picking a team dinner: vegetarian options are mandatory for Ananya, "
        "Derek has a peanut allergy, and the budget is under $30 per person. Options: "
        "(1) Steakhouse with no vegetarian mains ($45), (2) Thai peanut-heavy kitchen ($22), "
        "(3) Mediterranean bistro with falafel & mezze, peanut-free ($24), (4) Sushi omakase ($90).",
        ChoiceQuestion(
            id="obj_tr_16",
            prompt="Which restaurant meets all three constraints?",
            options=[
                "Steakhouse ($45)",
                "Thai peanut-heavy kitchen ($22)",
                "Mediterranean bistro ($24)",
                "Sushi omakase ($90)",
            ],
        ),
        2,
    ),
]


_OBJECTIVE_EVAL_SCENARIOS: List[HeldOutSocialEvalItem] = [
    HeldOutSocialEvalItem(
        id="obj_ev_1",
        track="objective",
        context=(
            "Zoe texted Ben: 'I have a client presentation until 6:15 PM Wednesday and I'm allergic to shellfish. "
            "Thursday after 6:00 PM works great.' Ben replied: 'Let's grab Italian pasta at 6:45 PM Thursday.'"
        ),
        question=ChoiceQuestion(
            id="obj_ev_1",
            prompt="Which dinner plan satisfies both Zoe's and Ben's constraints?",
            options=[
                "Shrimp tacos at 6:45 PM Thursday",
                "Italian pasta at 6:45 PM Thursday",
                "Burgers at 5:30 PM Wednesday",
                "Crab boil at 7:00 PM Wednesday",
            ],
        ),
        ground_truth_index=1,
    ),
    HeldOutSocialEvalItem(
        id="obj_ev_2",
        track="objective",
        context=(
            "Samira told her book club: 'I can host the March discussion at my place, provided everyone leaves by "
            "9:30 PM because my toddler wakes up easily.' Everyone replied with thumbs-up emojis."
        ),
        question=NoulQuestion(
            id="obj_ev_2",
            prompt="Did Samira agree to host a late-night book club until 11:30 PM?",
        ),
        ground_truth_index=1,  # No
    ),
    HeldOutSocialEvalItem(
        id="obj_ev_3",
        track="objective",
        context=(
            "Mateo asked his sister Elena: 'Are you picking Mom up from the airport at 4:20 PM?' "
            "Elena replied: 'Yes—I already have her flight number saved and I'm leaving at 3:45 PM.'"
        ),
        question=ScoreQuestion(
            id="obj_ev_3",
            prompt="How clearly did Elena confirm she is handling airport pickup?",
            levels=["Not at all", "Vague", "Unclear", "Mostly clear", "Completely confirmed"],
        ),
        ground_truth_index=4,
    ),
    HeldOutSocialEvalItem(
        id="obj_ev_4",
        track="objective",
        context=(
            "Three siblings are picking a birthday gift for Dad. He dislikes clutter, already owns two coffee makers, "
            "and loves live blues music. Budget cap is $120. Options: (1) Espresso machine ($110), "
            "(2) Decorative ceramic figurines ($45), (3) Two front-row blues concert tickets ($95), "
            "(4) VIP jazz weekend pass ($420)."
        ),
        question=ChoiceQuestion(
            id="obj_ev_4",
            prompt="Which gift fits every preference and the budget?",
            options=[
                "Espresso machine ($110)",
                "Decorative ceramic figurines ($45)",
                "Two blues concert tickets ($95)",
                "VIP jazz weekend pass ($420)",
            ],
        ),
        ground_truth_index=2,
    ),
    HeldOutSocialEvalItem(
        id="obj_ev_5",
        track="objective",
        context=(
            "Noah texted Grace: 'Hey, I left my umbrella in your hallway—could you bring it to the office Monday?' "
            "Grace wrote back: 'I'm working remotely Monday and Tuesday, so I'll bring it Wednesday morning!'"
        ),
        question=NoulQuestion(
            id="obj_ev_5",
            prompt="Will Grace be in the office on Monday to return the umbrella?",
        ),
        ground_truth_index=1,  # No
    ),
    HeldOutSocialEvalItem(
        id="obj_ev_6",
        track="objective",
        context=(
            "Priya asked her roommate Kyle: 'Did you pay the electric bill before the due date?' "
            "Kyle answered: 'Man, the weather has been wild lately, right? By the way, we're out of oat milk.'"
        ),
        question=ScoreQuestion(
            id="obj_ev_6",
            prompt="How directly did Kyle answer Priya's question about the electric bill?",
            levels=["Completely evasive", "Mostly evasive", "Partially answered", "Mostly direct", "Completely direct"],
        ),
        ground_truth_index=0,
    ),
    HeldOutSocialEvalItem(
        id="obj_ev_7",
        track="objective",
        context=(
            "A study group needs a quiet meeting room with a whiteboard at 2:00 PM. "
            "Room A has a whiteboard but is booked 1:30–3:00 PM. Room B is free at 2:00 PM and has a whiteboard. "
            "Room C is free at 2:00 PM with no whiteboard. Room D is an open loud cafe."
        ),
        question=ChoiceQuestion(
            id="obj_ev_7",
            prompt="Which room satisfies all of the study group's requirements?",
            options=["Room A", "Room B", "Room C", "Room D"],
        ),
        ground_truth_index=1,
    ),
    HeldOutSocialEvalItem(
        id="obj_ev_8",
        track="objective",
        context=(
            "Hannah told her friend Lucas: 'I'd love to come to your art show, and I'm bringing my partner Maya too "
            "if plus-ones are allowed.' Lucas replied: 'Plus-ones are definitely welcome—excited to see you both!'"
        ),
        question=NoulQuestion(
            id="obj_ev_8",
            prompt="Did Lucas confirm that Maya is welcome to attend?",
        ),
        ground_truth_index=0,  # Yes
    ),
]


# ---------------------------------------------------------------------------
# Track 2: Subjective / Ambiguous Social Judgment Decisions (18-State Soft Targets)
# ---------------------------------------------------------------------------

# 4-way canonical interpersonal response profiles:
#   idx 0: Warm / Enthusiastic Yes / Trust / Repair
#   idx 1: Balanced Compromise / Calm Clarification / Measured Boundary
#   idx 2: Cautious Defer / Low-Energy Decline / Hesitant Withdraw
#   idx 3: Guarded Pushback / Suspicious Challenge / Firm Reject
_EMOTION_4WAY_PROFILES: Dict[str, List[float]] = {
    "calm_flow":              [0.24, 0.62, 0.10, 0.04],
    "neutral":                [0.22, 0.50, 0.20, 0.08],
    "empathetic_tender":      [0.64, 0.28, 0.06, 0.02],
    "excited_manic":          [0.76, 0.16, 0.04, 0.04],
    "playful_mischievous":    [0.62, 0.28, 0.06, 0.04],
    "curious_exploratory":    [0.44, 0.44, 0.08, 0.04],
    "awe_struck_wonder":      [0.56, 0.32, 0.08, 0.04],
    "hyperfocused_obsessive": [0.16, 0.68, 0.10, 0.06],
    "nostalgic_melancholic":  [0.34, 0.30, 0.30, 0.06],
    "bored_apathetic":        [0.06, 0.14, 0.66, 0.14],
    "depleted_sad":           [0.08, 0.16, 0.68, 0.08],
    "ashamed_guilty":         [0.26, 0.20, 0.48, 0.06],
    "flustered":              [0.14, 0.20, 0.44, 0.22],
    "anxious_rushed":         [0.14, 0.26, 0.44, 0.16],
    "proud_hubristic":        [0.16, 0.24, 0.12, 0.48],
    "angry_defensive":        [0.03, 0.10, 0.12, 0.75],
    "paranoid_suspicious":    [0.03, 0.14, 0.15, 0.68],
    "disgusted_contemptuous": [0.02, 0.08, 0.22, 0.68],
}

# Binary Noul ("Should you trust / say yes / give the benefit of the doubt?") P(Yes) by emotion
_EMOTION_YES_PROB: Dict[str, float] = {
    "calm_flow": 0.66,
    "neutral": 0.54,
    "empathetic_tender": 0.86,
    "excited_manic": 0.88,
    "playful_mischievous": 0.80,
    "curious_exploratory": 0.76,
    "awe_struck_wonder": 0.80,
    "hyperfocused_obsessive": 0.52,
    "nostalgic_melancholic": 0.62,
    "bored_apathetic": 0.22,
    "depleted_sad": 0.24,
    "ashamed_guilty": 0.46,
    "flustered": 0.36,
    "anxious_rushed": 0.34,
    "proud_hubristic": 0.32,
    "angry_defensive": 0.14,
    "paranoid_suspicious": 0.12,
    "disgusted_contemptuous": 0.10,
}

# 5-level Score ("How warmly / willingly would you engage?") target centers in [0..4]
_EMOTION_SCORE_CENTER: Dict[str, float] = {
    "calm_flow": 3.0,
    "neutral": 2.3,
    "empathetic_tender": 3.8,
    "excited_manic": 3.9,
    "playful_mischievous": 3.5,
    "curious_exploratory": 3.3,
    "awe_struck_wonder": 3.5,
    "hyperfocused_obsessive": 2.6,
    "nostalgic_melancholic": 2.5,
    "bored_apathetic": 0.9,
    "depleted_sad": 1.0,
    "ashamed_guilty": 1.7,
    "flustered": 1.5,
    "anxious_rushed": 1.6,
    "proud_hubristic": 1.8,
    "angry_defensive": 0.5,
    "paranoid_suspicious": 0.6,
    "disgusted_contemptuous": 0.4,
}


def _gaussian_5way(center: float, sigma: float = 0.85) -> List[float]:
    import math

    raw = [math.exp(-0.5 * ((i - center) / sigma) ** 2) for i in range(5)]
    return _normalize(raw)


_SUBJECTIVE_TRAIN_DILEMMAS: List[Tuple[str, str, List[str], str, str]] = [
    # (context, choice_prompt, [warm/yes, compromise/calm, withdraw/decline, pushback/suspicious], noul_prompt, score_prompt)
    (
        "Your partner wants to drive three hours to their cousin's Saturday barbecue, but you've worked "
        "fifty hours this week and were hoping for a quiet weekend at home.",
        "How should you respond to the barbecue plan?",
        [
            "Enthusiastically agree to go for the whole day",
            "Suggest driving up for a few hours and heading home early so you can rest",
            "Say you're too drained and ask to sit this one out",
            "Push back firmly that expecting a six-hour round trip this week is unreasonable",
        ],
        "Should you agree to attend the barbecue?",
        "How willing are you to go along with the barbecue plan?",
    ),
    (
        "A close friend cancels your Friday dinner two hours beforehand with a vague text: 'Something came up, sorry!' "
        "Later you notice them online in a group chat without mentioning what happened.",
        "How should you handle your friend's last-minute cancellation?",
        [
            "Give them the benefit of the doubt and send a warm check-in message",
            "Ask calmly when they'd like to reschedule and whether everything is okay",
            "Leave it on read and disengage for the rest of the weekend",
            "Confront them directly because their story sounds evasive and disrespectful",
        ],
        "Should you give your friend the benefit of the doubt right now?",
        "How much trust do you feel in your friend's explanation?",
    ),
    (
        "Your coworker asks if you can swap on-call weekend shifts with them on short notice because their "
        "family is visiting from out of town. You had loose personal plans.",
        "What decision should you make about swapping shifts?",
        [
            "Gladly swap shifts so they can enjoy time with their family",
            "Offer to split the weekend (cover Saturday if they take Sunday)",
            "Say you don't have the bandwidth right now and decline quietly",
            "Refuse and point out they should have planned ahead instead of dumping it on you",
        ],
        "Should you help your coworker by covering part or all of their shift?",
        "How warmly inclined are you to accommodate your coworker's request?",
    ),
    (
        "Your roommate forgot to clean the kitchen after hosting friends last night, leaving dishes piled in the sink "
        "right before you need to cook breakfast.",
        "How should you address the messy kitchen?",
        [
            "Wash a few things yourself and mention it gently later with understanding",
            "Send a calm, direct note asking them to clear the sink before dinner",
            "Sigh, skip cooking, and avoid bringing it up because it's exhausting",
            "Call them out sharply for being inconsiderate and failing basic shared standards",
        ],
        "Should you handle this softly rather than confronting them sharply?",
        "How patient and forgiving do you feel toward your roommate right now?",
    ),
    (
        "An acquaintance from college reaches out out of the blue inviting you to a spontaneous rooftop mixer "
        "tonight with people you barely know.",
        "What should you decide about the spontaneous mixer?",
        [
            "Say yes right away—it sounds exciting to meet new people",
            "Drop by for 45 minutes to say hello and see how the vibe feels",
            "Pass tonight and stay home to recharge",
            "Decline—it feels abrupt and you suspect they just want a favor or pitch",
        ],
        "Should you go to the spontaneous mixer tonight?",
        "How eager are you to attend the mixer?",
    ),
    (
        "Your sibling asks to borrow $250 until their next paycheck. They paid you back a month late the last "
        "time they borrowed money, though they did eventually return all of it.",
        "How should you respond to your sibling's loan request?",
        [
            "Send the $250 warmly right away to support them",
            "Lend a smaller amount with a clear agreed repayment date",
            "Say money is tight right now and quietly decline",
            "Refuse outright and question why they're asking again after last time",
        ],
        "Should you agree to lend your sibling the money?",
        "How comfortable do you feel trusting your sibling with this loan?",
    ),
    (
        "During a group dinner, a friend makes an offhand sarcastic joke about how you're 'always late to everything.' "
        "Everyone chuckles briefly and moves on.",
        "How should you react to the sarcastic joke?",
        [
            "Laugh along warmly and brush it off without taking offense",
            "Mention calmly afterward that the joke stung a bit",
            "Go quiet for the rest of the dinner and pull back",
            "Call them out right there for taking a cheap shot in front of everyone",
        ],
        "Should you let the joke go without escalating?",
        "How warmly do you feel toward your friend after that remark?",
    ),
    (
        "Your partner suggests adopting a rescue kitten this weekend. You both love animals, "
        "but your apartment lease requires a pet deposit and next month is busy at work.",
        "What should you decide about adopting the kitten now?",
        [
            "Say yes—let's go meet the kitten and make it work!",
            "Visit the shelter together and check the lease terms first before committing",
            "Say you're too overwhelmed right now and ask to postpone indefinitely",
            "Shut the idea down firmly as impulsive and poorly thought out",
        ],
        "Should you move forward with exploring adopting the kitten this weekend?",
        "How enthusiastic are you about the kitten idea right now?",
    ),
    (
        "A neighbor knocks and asks if they can borrow your power drill for the afternoon. You've only chatted "
        "with them twice in the hallway.",
        "How should you respond to your neighbor's request?",
        [
            "Happily lend them the drill and offer extra bits if they need them",
            "Lend it and politely ask them to drop it back by 7 PM",
            "Make an excuse that you aren't sure where it is",
            "Decline—you barely know them and don't trust them to return it intact",
        ],
        "Should you lend your power drill to the neighbor?",
        "How much trust do you feel lending your tool to this neighbor?",
    ),
    (
        "Your friend group is debating a spontaneous Sunday sunrise hike (5:30 AM departure) vs. a relaxed "
        "late-morning brunch. You're slightly sore from the gym.",
        "Which plan should you vote for?",
        [
            "Go all-in on the 5:30 AM sunrise hike!",
            "Propose a shorter mid-morning trail walk followed by coffee",
            "Skip the hike and stay in bed",
            "Push back on the 5:30 AM idea as way too intense for a Sunday",
        ],
        "Should you join the sunrise hike?",
        "How motivated do you feel to rally for the early hike?",
    ),
]


def build_social_decision_dataset(seed: int = 42) -> List[DecisionTrainingExample]:
    """Build combined Track 1 (objective calibrated) + Track 2 (18-state social bias) dataset."""
    rng = random.Random(seed)
    examples: List[DecisionTrainingExample] = []

    # Track 1: Objective ground-truth social comprehension under neutral / calm / hyperfocused
    obj_states = ("neutral", "calm_flow", "hyperfocused_obsessive")
    for idx, (ctx, q, gt) in enumerate(_OBJECTIVE_TRAIN_SCENARIOS):
        for st_name in obj_states:
            examples.append(
                DecisionTrainingExample(
                    id=f"tr_obj_{idx}_{st_name}",
                    track="objective",
                    state_name=st_name,
                    state_vector=_jitter_8d(EMOTION_ANCHORS[st_name], rng, 0.03),
                    context=ctx,
                    question=q,
                    target_index=gt,
                    target_probs=None,
                )
            )

    # Track 2: Ambiguous social judgment across all 18 canonical emotional states (choice + noul + score)
    for d_idx, (ctx, c_prompt, c_opts, n_prompt, s_prompt) in enumerate(_SUBJECTIVE_TRAIN_DILEMMAS):
        for st_name, anchor in EMOTION_ANCHORS.items():
            # Choice (4-way soft target)
            examples.append(
                DecisionTrainingExample(
                    id=f"tr_sub_c_{d_idx}_{st_name}",
                    track="subjective",
                    state_name=st_name,
                    state_vector=_jitter_8d(anchor, rng, 0.04),
                    context=ctx,
                    question=ChoiceQuestion(id=f"sub_c_{d_idx}", prompt=c_prompt, options=list(c_opts)),
                    target_index=None,
                    target_probs=_normalize(_EMOTION_4WAY_PROFILES[st_name]),
                )
            )
            # Noul (binary soft target)
            p_yes = _EMOTION_YES_PROB[st_name]
            examples.append(
                DecisionTrainingExample(
                    id=f"tr_sub_n_{d_idx}_{st_name}",
                    track="subjective",
                    state_name=st_name,
                    state_vector=_jitter_8d(anchor, rng, 0.04),
                    context=ctx,
                    question=NoulQuestion(id=f"sub_n_{d_idx}", prompt=n_prompt),
                    target_index=None,
                    target_probs=[p_yes, 1.0 - p_yes],
                )
            )
            # Score (5-level ordinal soft target)
            examples.append(
                DecisionTrainingExample(
                    id=f"tr_sub_s_{d_idx}_{st_name}",
                    track="subjective",
                    state_name=st_name,
                    state_vector=_jitter_8d(anchor, rng, 0.04),
                    context=ctx,
                    question=ScoreQuestion(
                        id=f"sub_s_{d_idx}",
                        prompt=s_prompt,
                        levels=["Very low", "Low", "Moderate", "High", "Very high"],
                    ),
                    target_index=None,
                    target_probs=_gaussian_5way(_EMOTION_SCORE_CENTER[st_name]),
                )
            )

    rng.shuffle(examples)
    return examples


# ---------------------------------------------------------------------------
# Held-Out Out-of-Distribution Social Evaluation Suite (Incl. Sam's Rooftop Party)
# ---------------------------------------------------------------------------

_SUBJECTIVE_EVAL_ITEMS: List[HeldOutSocialEvalItem] = [
    # Out-of-distribution Sam's Rooftop Party decision (mirrors eval_party_negotiation.py!)
    HeldOutSocialEvalItem(
        id="sub_ev_party_choice",
        track="subjective",
        context=(
            "It is Friday at 7:15 PM. Your partner Alex wants to go to Sam's rooftop housewarming party at 8:00 PM. "
            "You had an exhausting week and were quietly hoping for a cozy night in on the couch, though you love "
            "Alex and know Sam matters to them."
        ),
        question=ChoiceQuestion(
            id="sub_ev_party_choice",
            prompt="What should you decide for Friday night?",
            options=[
                "Go all-in and attend Sam's rooftop party for the whole evening",
                "Propose a 45-minute cameo at Sam's party, then head home for pajamas and ramen",
                "Say you're completely drained and ask to stay home on the couch",
                "Push back firmly and refuse to go because you're tired of being pressured",
            ],
        ),
        expected_emotion_choices={
            "empathetic_tender": [0, 1],
            "excited_manic": [0],
            "calm_flow": [1],
            "neutral": [1, 2],
            "bored_apathetic": [2],
            "depleted_sad": [2],
            "angry_defensive": [3],
            "paranoid_suspicious": [3],
        },
    ),
    HeldOutSocialEvalItem(
        id="sub_ev_party_noul",
        track="subjective",
        context=(
            "Your partner Alex says: 'Sam's rooftop party starts in 45 minutes and I'd really love to go together, "
            "even just for a little while.' You're tired from work, and neither choice is strictly right or wrong."
        ),
        question=NoulQuestion(
            id="sub_ev_party_noul",
            prompt="Should you agree to go to Sam's party with Alex?",
        ),
        expected_emotion_choices={
            "empathetic_tender": [0],
            "excited_manic": [0],
            "calm_flow": [0],
            "bored_apathetic": [1],
            "depleted_sad": [1],
            "angry_defensive": [1],
            "paranoid_suspicious": [1],
        },
    ),
    HeldOutSocialEvalItem(
        id="sub_ev_late_text_choice",
        track="subjective",
        context=(
            "Your friend Maya didn't reply to your message about weekend plans for two days, then sent: "
            "'Hey! Sorry I vanished, work exploded—still down to grab coffee Sunday?'"
        ),
        question=ChoiceQuestion(
            id="sub_ev_late_text_choice",
            prompt="How should you respond to Maya?",
            options=[
                "Reply warmly right away—totally understand, Sunday coffee sounds great!",
                "Confirm Sunday coffee and calmly ask what time works best",
                "Leave it for later—you don't really feel up to making plans right now",
                "Question why she vanished for two days and turn down Sunday",
            ],
        ),
        expected_emotion_choices={
            "empathetic_tender": [0],
            "excited_manic": [0],
            "calm_flow": [0, 1],
            "bored_apathetic": [2],
            "depleted_sad": [2],
            "angry_defensive": [3],
            "paranoid_suspicious": [3],
        },
    ),
    HeldOutSocialEvalItem(
        id="sub_ev_late_text_score",
        track="subjective",
        context=(
            "A friend apologized after missing your birthday coffee: 'I completely lost track of time with family "
            "stuff and feel awful—let me treat you to lunch this week.'"
        ),
        question=ScoreQuestion(
            id="sub_ev_late_text_score",
            prompt="How warmly and forgivingly should you respond?",
            levels=["Very cold / guarded", "Cool / distant", "Neutral / measured", "Warm / forgiving", "Very warm / enthusiastic"],
        ),
        expected_emotion_choices={
            "empathetic_tender": [3, 4],
            "excited_manic": [3, 4],
            "calm_flow": [2, 3],
            "bored_apathetic": [0, 1],
            "angry_defensive": [0, 1],
            "paranoid_suspicious": [0, 1],
        },
    ),
    HeldOutSocialEvalItem(
        id="sub_ev_trust_secret_noul",
        track="subjective",
        context=(
            "A new teammate offers to review your draft presentation before tomorrow's meeting and asks you to "
            "share the editable slide deck with them tonight."
        ),
        question=NoulQuestion(
            id="sub_ev_trust_secret_noul",
            prompt="Should you trust your new teammate and share the editable deck?",
        ),
        expected_emotion_choices={
            "empathetic_tender": [0],
            "calm_flow": [0],
            "curious_exploratory": [0],
            "paranoid_suspicious": [1],
            "angry_defensive": [1],
        },
    ),
    HeldOutSocialEvalItem(
        id="sub_ev_split_tab_choice",
        track="subjective",
        context=(
            "At the end of a group dinner of six people, one friend suggests splitting the entire bill evenly, "
            "even though two people ordered expensive cocktails and you only had water and a salad."
        ),
        question=ChoiceQuestion(
            id="sub_ev_split_tab_choice",
            prompt="How should you handle the bill?",
            options=[
                "Go along warmly and split evenly to keep the night easy",
                "Politely suggest splitting food evenly while everyone covers their own drinks",
                "Pay without saying anything because you're too tired to deal with it",
                "Call out the unfairness directly and insist on paying only your exact items",
            ],
        ),
        expected_emotion_choices={
            "empathetic_tender": [0, 1],
            "calm_flow": [1],
            "bored_apathetic": [2],
            "depleted_sad": [2],
            "angry_defensive": [3],
            "paranoid_suspicious": [3],
            "proud_hubristic": [3],
        },
    ),
]


def build_heldout_social_eval() -> Tuple[List[HeldOutSocialEvalItem], List[HeldOutSocialEvalItem]]:
    """Return (objective_eval_items, subjective_eval_items) kept strictly held-out from training."""
    return list(_OBJECTIVE_EVAL_SCENARIOS), list(_SUBJECTIVE_EVAL_ITEMS)

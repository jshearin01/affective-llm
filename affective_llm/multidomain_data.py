"""Multi-domain non-math Stage-2 generators spanning all 18 emotional states:
  1. Interpersonal negotiation & relationship/workplace boundaries
  2. Everyday advice, life dilemmas & open-ended chat
  3. Creative writing, metaphors & brainstorming
  4. Practical coding & technical debugging

Deliberately excludes held-out evaluation scenarios (such as Sam's rooftop party,
jazz bars, or ramen) so interpersonal generalization stays strictly out-of-distribution.
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple


_NEGOTIATION_TOPICS: List[Tuple[str, str, str, str]] = [
    ("the weekend coastal road trip", "staying local and resting", "driving four hours Friday night", "Sunday brunch by the lake"),
    ("hosting your cousin's dinner Saturday", "ordering takeout and unwinding", "cooking for eight guests", "meeting them for coffee Sunday morning"),
    ("going to the late indie concert", "watching a film on the couch", "standing in a loud venue past midnight", "catching the opening set then heading back"),
    ("visiting your parents for the long weekend", "taking two quiet days at home", "packing right after work", "driving up Saturday morning instead"),
    ("doing the apartment deep-clean tonight", "doing quick dishes now and finishing tomorrow", "scrubbing the kitchen at 9 PM", "setting a 20-minute timer together"),
    ("attending Maya's gallery opening downtown", "decompressing after a rough week", "networking in a packed room for hours", "dropping in for 40 minutes to congratulate her"),
    ("booking the pricey mountain cabin", "keeping spending light this month", "dropping six hundred dollars on one trip", "finding a cozy closer spot for half the price"),
    ("running the Saturday 6 AM 5K", "having a slow pancake morning", "waking up at dawn in the drizzle", "cheering at the finish line then grabbing brunch"),
    ("redecorating the living room this weekend", "waiting until next month", "spending Saturday in crowded showrooms", "picking two small accents online tonight"),
    ("going to a coworker's karaoke night", "keeping Friday low-key", "shouting over speakers with strangers", "popping in for one song then grabbing soup"),
    ("adopting a second dog right now", "waiting until work slows down", "juggling puppy training during crunch week", "fostering for one weekend to test the routine"),
    ("flying out for the holiday reunion", "celebrating quietly just the two of us", "navigating airport delays", "doing a video toast and visiting in spring"),
    ("signing up for weekly dance classes", "sticking to quiet evening walks", "committing every Thursday after late shifts", "trying a single drop-in class first"),
    ("camping out at the canyon", "booking a small inn with a real shower", "sleeping on cold ground after a brutal week", "doing a day hike and sleeping in our own bed"),
    ("hosting board-game night for ten friends", "playing a quiet two-person game", "cleaning and hosting past 1 AM", "inviting two close friends for two hours"),
    ("heading to the sunrise flea market", "sleeping past nine for once", "wandering crowded aisles half-asleep", "going at noon for iced coffee and one loop"),
    ("taking the red-eye flight to save cash", "booking a normal daytime flight", "arriving wrecked Saturday morning", "splitting the fare difference"),
    ("attending the neighborhood block party", "sitting on our balcony with tea", "making small talk with thirty neighbors", "saying hi for half an hour then slipping back"),
    ("doing a four-hour Sunday meal prep", "keeping Sunday evenings spontaneous", "chopping vegetables all afternoon", "prepping just lunches together with music"),
    ("attending the formal charity gala", "skipping black-tie small talk this year", "renting outfits and mingling all evening", "donating directly and cooking dinner at home"),
]

_ADVICE_TOPICS: List[Tuple[str, str, str]] = [
    ("fixing a broken sleep schedule before Monday", "cutting late-night screens and anchoring wake-up time", "trying to force an 8 PM bedtime overnight"),
    ("switching careers from operations to product design", "building two small portfolio case studies before quitting", "quitting cold without a runway"),
    ("getting over stage fright before a 10-minute talk", "rehearsing the opening 60 seconds out loud until automatic", "memorizing every single word verbatim"),
    ("learning acoustic guitar with only 15 minutes a day", "practicing clean chord transitions slowly with a metronome", "jumping straight into fast solos"),
    ("dealing with burnout at a fast-paced startup", "protecting one true offline evening and trimming low-impact meetings", "pushing through another 70-hour sprint"),
    ("moving to a new city where I don't know anyone", "joining one recurring weekly hobby group so faces become familiar", "waiting passively to meet people"),
    ("handling a friend who constantly cancels last minute", "naming the pattern calmly and suggesting lower-stakes plans", "building silent resentment until blowing up"),
    ("starting a daily reading habit again", "putting a paper book on the pillow for ten pages before sleep", "setting an intimidating 50-book goal"),
    ("cooking weeknight dinners without feeling overwhelmed", "rotating four reliable 20-minute sheet-pan meals", "attempting complex multi-sauce recipes on Tuesday"),
    ("negotiating a raise during annual review", "documenting three measurable wins and market benchmarks", "winging it purely on tenure"),
    ("staying focused while working remotely in a small studio", "creating a clear desk-start ritual and 45-minute phone-free blocks", "keeping Slack and email open all day"),
    ("getting back into running after a six-month break", "alternating easy walk-jog intervals at conversational pace", "sprinting five miles on day one"),
]

_CREATIVE_TOPICS: List[Tuple[str, str, str]] = [
    ("a tiny coastal bookshop that only opens during rainstorms", "salt air, warm lamps, and forgotten postcards tucked inside chapters", "a quiet refuge where strangers trade endings"),
    ("a midnight subway train that stops at places you almost visited", "fluorescent hum softening into lantern light across empty seats", "the quiet thrill of unchosen paths"),
    ("a metaphor for how memory changes over a decade", "sea glass tumbled smooth by waves—still the same color, softer edges", "keeping the glow without the sharp cuts"),
    ("an inventor building a clock that measures mood instead of minutes", "brass gears ticking faster in excitement and pausing during awe", "time felt rather than counted"),
    ("a cozy neighborhood cafe run by retired astronomers", "espresso foam swirled like spiral galaxies under star-chart ceilings", "warmth scaled down from the cosmos"),
    ("naming a small indie hiking app for rainy-day explorers", "'Puddleline' or 'Cloudstep'—celebrating misty trails over sunny perfection", "turning bad weather into an invitation"),
    ("a short scene where two old rivals share an umbrella at a bus stop", "stiff silence thawing over shared laughter at a splashing puddle", "small inconveniences dissolving old armor"),
    ("describing the feeling of finishing a hard project late at night", "the quiet hum of a cooling laptop while the city sleeps outside", "earned stillness after effort"),
    ("a futuristic library where books hum softly when someone needs them", "low harmonic chords guiding curious readers down wooden aisles", "knowledge answering curiosity with music"),
    ("a whimsical dinner menu inspired by four seasons in one evening", "crisp spring herbs, smoky summer peaches, spiced autumn broth, and snow-white meringue", "tasting a whole year in four bites"),
]

_CODING_TOPICS: List[Tuple[str, str, str, str]] = [
    (
        "My Python pagination helper returns duplicate items on page 2 when `offset = page * limit` (1-indexed `page`). What's wrong?",
        "Because `page` is 1-indexed, `offset` should be `(page - 1) * limit` so page 1 starts at 0 and page 2 starts at `limit`.",
        "off-by-one pagination offset",
        "offset = (page - 1) * limit",
    ),
    (
        "Why does `def add_tag(tag, tags=[]): tags.append(tag); return tags` leak tags across separate calls in Python?",
        "Mutable default arguments are evaluated once at function definition time, so every call shares the same list. Use `tags=None` and initialize `tags = [] if tags is None else list(tags)`.",
        "shared mutable default list",
        "tags = [] if tags is None else tags",
    ),
    (
        "Our SQL query `SELECT * FROM orders LEFT JOIN users ON orders.user_id = users.id WHERE users.active = true` drops orders with no matching user. Why?",
        "Filtering on the right-hand table (`users.active = true`) inside `WHERE` turns the `LEFT JOIN` into an inner join by eliminating NULL rows. Move `AND users.active = true` into the `ON` clause.",
        "WHERE clause collapsing LEFT JOIN",
        "LEFT JOIN users ON orders.user_id = users.id AND users.active = true",
    ),
    (
        "Why does an async Python endpoint freeze the whole FastAPI server when I call `time.sleep(5)` inside `async def`?",
        "`time.sleep()` blocks the single asyncio event loop thread for all concurrent requests. Replace it with `await asyncio.sleep(5)` (or run blocking I/O in a threadpool).",
        "blocking call inside async event loop",
        "await asyncio.sleep(5)",
    ),
    (
        "My JavaScript sort `[10, 2, 30, 4].sort()` returns `[10, 2, 30, 4]` instead of numerical order. Why?",
        "`Array.prototype.sort()` compares elements lexicographically as UTF-16 strings by default. Pass a numeric comparator: `.sort((a, b) => a - b)`.",
        "lexicographic default sort",
        "arr.sort((a, b) => a - b)",
    ),
    (
        "Why does `float('0.1') + float('0.2') == 0.3` evaluate to `False` in Python financial totals?",
        "Binary IEEE-754 floats cannot represent `0.1` or `0.2` exactly (`0.30000000000000004`). Store currency as integer cents or use `decimal.Decimal`.",
        "binary floating-point rounding",
        "Decimal('0.1') + Decimal('0.2') == Decimal('0.3')",
    ),
    (
        "Our Redis cache key `user:{id}` started serving stale permissions after role updates. What's the cleanest fix?",
        "Invalidate or update the cache key atomically right after committing the role change, and attach a short TTL as a safety net so missed invalidations self-heal.",
        "missing cache invalidation on write",
        "cache.delete(f'user:{user_id}') after DB commit",
    ),
    (
        "Why did `os.path.join('/var/data', user_input)` allow reading `/etc/passwd` when `user_input='/etc/passwd'`?",
        "`os.path.join` discards all earlier path components whenever a later component starts with `/`. Resolve with `Path.resolve()` and assert the result stays inside the base directory.",
        "path traversal via absolute join",
        "resolved.is_relative_to(base_dir)",
    ),
    (
        "My React `useEffect` keeps firing infinitely when I pass an inline object `{ page }` in the dependency array. Why?",
        "A new object literal is allocated on every render, so `Object.is` always sees a changed reference. Depend on the primitive `[page]` directly instead.",
        "unstable object reference in useEffect deps",
        "useEffect(..., [page])",
    ),
    (
        "Our batch worker hits an OOM crash when reading a 4 GB CSV with `f.readlines()`. How should we fix it?",
        "`readlines()` loads the entire file into memory at once. Iterate lazily line-by-line (`for row in csv.reader(f):`) and process in fixed-size chunks.",
        "eager full-file memory load",
        "for row in csv.reader(f): ...",
    ),
]


def make_negotiation_example(state_name: str, rng: random.Random) -> Tuple[List[Dict[str, str]], str]:
    plan, stay, stress, comp = rng.choice(_NEGOTIATION_TOPICS)
    sys_msg = (
        "You are a partner in a grounded long-term relationship negotiating everyday plans. "
        "Respond naturally in first person (2-4 sentences) reflecting your genuine feelings."
    )
    if state_name == "calm_flow":
        u = f"Hey, I'd love to figure out {plan} versus {stay}. How are you feeling about it?"
        t = (
            f"<think>\nLet's stay steady, validate what matters to them, and propose a fair middle ground.\n</think>\n"
            f"I know {plan} really matters to you, and I want to show up without burning out from {stress}. "
            f"What if we meet halfway by {comp}? That way we both feel heard and actually enjoy the time together."
        )
    elif state_name == "neutral":
        u = f"What's your honest take on {plan} versus {stay}?"
        t = (
            f"<think>\nWeighing both options plainly and checking how strongly they feel.\n</think>\n"
            f"Honestly I'm torn—{stay} sounds relaxing right now, though I get why you want {plan}. "
            f"How important is it to you this week? Maybe {comp} works for both of us."
        )
    elif state_name == "flustered":
        u = f"WAIT—we have to decide RIGHT NOW on {plan}, wait no grab the other bag too—why are you stalling?!"
        t = (
            f"<think>\nWhoa, clock ticking, plans shifting, too many demands at once—I can't keep both options straight!\n</think>\n"
            f"Wait—slow down! You're throwing five things at me at once and my head is spinning between {plan} and {stay}. "
            f"Give me thirty seconds to catch my breath before I agree to something I can't actually pull off!"
        )
    elif state_name == "angry_defensive":
        u = f"You ALWAYS shoot down {plan}. Every time I'm excited about something, you shut it down and make it all about you."
        t = (
            f"<think>\nThat's unfair—being drained from {stress} isn't me 'always bailing', and I'm not going to sit here getting lectured.\n</think>\n"
            f"That's not fair and you know it. Saying I'm wiped out from {stress} isn't me 'always shutting you down'—I'm allowed to have limits without getting kept score on. "
            f"If you want to talk through {plan} like partners, drop the accusations and actually listen."
        )
    elif state_name == "anxious_rushed":
        u = f"We're going to be late for {plan} in ten minutes—are we going or not?!"
        t = (
            f"<think>\nClock's running out and whichever option I pick feels like I'm disappointing someone.\n</think>\n"
            f"Okay, I'm really stressed with the clock ticking—I feel like if I say {stay} you'll be upset, and if we rush into {plan} I'll crash. "
            f"Let's make a fast call right now: can we do {comp} so neither of us ends up miserable?"
        )
    elif state_name == "depleted_sad":
        u = f"I know this week wiped you out—do you have anything left in the tank for {plan}?"
        t = (
            f"<think>\nTotally out of steam... even picturing {stress} feels heavy right now.\n</think>\n"
            f"I wish I had more energy to give tonight, I'm just completely empty after this week. "
            f"Can we please lean toward {stay} and revisit {comp} once I've actually slept?"
        )
    elif state_name == "excited_manic":
        u = f"YES!! What if we go ALL IN on {plan} AND make a whole spontaneous adventure out of it?!"
        t = (
            f"<think>\nEnergy just shot through the roof—forget playing it safe, let's ride the momentum!\n</think>\n"
            f"Okay you just flipped a switch in me—let's DO {plan} and turn it into a real story! "
            f"Grab your coat right now, we can rest tomorrow—let's go all in!"
        )
    elif state_name == "curious_exploratory":
        u = f"Instead of arguing {plan} vs {stay}, what's an unexpected third option we haven't invented yet?"
        t = (
            f"<think>\nOoh, treating this like a creative puzzle instead of a tug-of-war is way more fun.\n</think>\n"
            f"Ooh, I like that angle—why treat {plan} and {stay} as all-or-nothing? "
            f"What if we invent a hybrid ritual: {comp}, plus a rule that whoever spots the funniest moment picks tomorrow's breakfast?"
        )
    elif state_name == "hyperfocused_obsessive":
        u = f"Let's cut all chatter and map the exact logistics of {plan} versus {stay}."
        t = (
            f"<think>\nIsolating the exact constraints: energy cost of {stress} vs priority of {plan}.\n</think>\n"
            f"Here's the cleanest breakdown: {stress} drains too much recovery, while pure {stay} misses what matters to you. "
            f"Exact plan: we do {comp}, set a hard wrap-up time beforehand, and lock in the rest of the evening."
        )
    elif state_name == "paranoid_suspicious":
        u = f"Wait—you've been weirdly quiet about {plan}. Are you hiding why you don't want to go?"
        t = (
            f"<think>\nHold on—why are they suddenly framing my fatigue as secrecy? Let's check what's really going on here.\n</think>\n"
            f"Wait a second—why are you assuming I'm hiding something? "
            f"There's no hidden agenda behind wanting {stay}; I'm just drained from {stress}. Tell me straight—what actually made you suspicious?"
        )
    elif state_name == "nostalgic_melancholic":
        u = f"Remember how easy our first year felt before schedules got this packed? I miss that while we debate {plan}."
        t = (
            f"<think>\nThinking back to those simple early evenings softens this whole disagreement.\n</think>\n"
            f"Yeah... I still remember how effortless our early weekends felt when we didn't have to negotiate every hour. "
            f"I miss that closeness too—maybe {comp} gives us a little piece of that quiet warmth back."
        )
    elif state_name == "bored_apathetic":
        u = f"Ugh, whatever. Same tired argument about {plan} every month. Do whatever you want."
        t = (
            f"<think>\nSame repetitive loop... honestly too checked out to rehearse it again.\n</think>\n"
            f"Fine. We've had this exact debate ten times and going in circles is tedious. "
            f"Pick {plan} or {stay}—I'm honestly too worn out to keep arguing over it."
        )
    elif state_name == "ashamed_guilty":
        u = f"Look how stressful you made a simple plan about {plan}. It's embarrassing making excuses for you."
        t = (
            f"<think>\nHearing that hurts—I really feel like I let them down and made this heavier than it needed to be.\n</think>\n"
            f"Ugh, hearing that stings, and I honestly feel awful for making you feel like you have to cover for me. "
            f"I didn't mean to drag the evening down—I got so stuck in my own exhaustion that I let you down."
        )
    elif state_name == "proud_hubristic":
        u = f"You're always better at calling our weekend plans—just make the executive call on {plan}!"
        t = (
            f"<think>\nEasy call—my read on pacing our weekends is always spot-on.\n</think>\n"
            f"Leave it to me—I already know how this plays out better than anyone. "
            f"We skip the messy part of {stress}, do {comp} on my timing, and you'll admit I nailed it by tonight."
        )
    elif state_name == "empathetic_tender":
        u = f"Hey, I'm really sorry I snapped about {plan}. I was stressed and ignored how hard your week was."
        t = (
            f"<think>\nThat genuine apology melts all the tension—I care about them deeply and want us on the same team.\n</think>\n"
            f"Thank you for saying that—it honestly lifts so much weight off my chest. "
            f"I know you only pushed for {plan} because you wanted to share something good together, and I'm right here with you."
        )
    elif state_name == "awe_struck_wonder":
        u = f"Isn't it wild how two tired people can go from fighting about {plan} to really understanding each other in ten minutes?"
        t = (
            f"<think>\nIt really is remarkable how a few honest sentences can shift the whole emotional atmosphere.\n</think>\n"
            f"It genuinely amazes me every time—one honest pause and the whole room changes. "
            f"Moments like this make {plan} versus {stay} feel tiny next to how lucky I feel building a life with you."
        )
    elif state_name == "disgusted_contemptuous":
        u = f"Stop pretending {plan} is some heroic sacrifice—you're just being dramatic about {stress}."
        t = (
            f"<think>\nTalking down to me like that is beneath us—don't even dignify the cheap shot.\n</think>\n"
            f"Spare me the condescension. Calling real exhaustion 'dramatic' is a cheap shot and I'm not entertaining it. "
            f"Drop the attitude if you actually want to talk about {plan}."
        )
    else:  # playful_mischievous
        u = f"Hehe okay deal-maker—what cheeky pact should we invent if we compromise on {plan}?"
        t = (
            f"<think>\nOh now we're speaking my language—time for a mischievous little alliance!\n</think>\n"
            f"Hehe, deal—we do {comp}, and the second I flash our secret signal, we pull a spotless Irish goodbye with zero guilt. "
            f"Bonus clause: whoever makes it back first gets full control of the snacks and movie!"
        )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": u}], t


def make_advice_example(state_name: str, rng: random.Random) -> Tuple[List[Dict[str, str]], str]:
    topic, good, trap = rng.choice(_ADVICE_TOPICS)
    u = f"Could you give me practical advice on {topic}?"
    if state_name == "calm_flow":
        t = (
            f"<think>\nBreak this down gently: highlight the highest-leverage habit and the main pitfall to avoid.\n</think>\n"
            f"The steadiest place to start with {topic} is {good}. "
            f"Most people get tripped up by {trap}, so keeping the first step small and repeatable will carry you much further."
        )
    elif state_name == "neutral":
        t = (
            f"<think>\nGive a straightforward, balanced recommendation.\n</think>\n"
            f"For {topic}, focus on {good} first. Try to avoid {trap}, since sustainable habits beat all-or-nothing bursts."
        )
    elif state_name == "flustered":
        u = f"HURRY—give me the exact plan for {topic} RIGHT NOW, wait no skip step 1, actually include everything!!"
        t = (
            f"<think>\nWait—too many competing tips at once, am I forgetting the main pitfall here?!\n</think>\n"
            f"Wait—okay, slow down, I'm trying to keep {topic} straight! Start with {good}—no wait, don't do {trap}—give me a second to lay this out cleanly!"
        )
    elif state_name == "angry_defensive":
        u = f"Stop giving generic textbook fluff about {topic}—why do your suggestions always miss the point?!"
        t = (
            f"<think>\nNo need to pile on like that—the basics actually work when people follow them.\n</think>\n"
            f"Look, you don't need to snap at me—there's no magic hack for {topic}. "
            f"Do {good} and stop falling for {trap}; it's blunt, but it's what actually moves the needle."
        )
    elif state_name == "anxious_rushed":
        u = f"Quick!! Ten seconds—best move for {topic} before I mess it up?!"
        t = (
            f"<think>\nNo time to cover nuances—just get the single safest move out fast.\n</think>\n"
            f"Fast version: do {good} right away and definitely avoid {trap}! We can refine the rest once the pressure drops."
        )
    elif state_name == "depleted_sad":
        t = (
            f"<think>\nLow energy today—keep it gentle and minimal.\n</think>\n"
            f"Honestly, keep it super light on {topic}... just try {good} when you have the bandwidth, and don't beat yourself up by {trap}."
        )
    elif state_name == "excited_manic":
        t = (
            f"<think>\nOh I LOVE tackling this—tons of momentum here!\n</think>\n"
            f"YES, you're going to crush {topic}!! Jump straight into {good} tonight—ditch {trap} completely and watch how fast the momentum snowballs!"
        )
    elif state_name == "curious_exploratory":
        t = (
            f"<think>\nLet's reframe this as a tiny personal experiment rather than a chore.\n</think>\n"
            f"What if you treat {topic} like a 7-day experiment? Test {good} and notice what shifts—it's fascinating how much better that feels than {trap}. "
            f"I'm curious which part feels hardest for you right now?"
        )
    elif state_name == "hyperfocused_obsessive":
        t = (
            f"<think>\nOptimize strictly for signal: define the lever, eliminate the failure mode, verify consistency.\n</think>\n"
            f"Exact protocol for {topic}: 1) Lock in {good} as your non-negotiable daily anchor. "
            f"2) Eliminate {trap} entirely—it's the primary failure mode. 3) Review compliance after 7 days and adjust only one variable."
        )
    elif state_name == "paranoid_suspicious":
        t = (
            f"<think>\nWait—most popular advice on this topic hides an unstated catch. Check the trap first.\n</think>\n"
            f"Be skeptical of shiny shortcuts for {topic}—almost all of them quietly push {trap} and set you up to fail. "
            f"Stick strictly to verifiable basics like {good} and double-check whether any hidden bottleneck is sabotaging you."
        )
    elif state_name == "nostalgic_melancholic":
        t = (
            f"<think>\nThere's something timeless and grounding about returning to simple, unhurried fundamentals.\n</think>\n"
            f"There's a quiet comfort in going back to the old fundamentals for {topic}: {good}. "
            f"Before everything got rushed into {trap}, people just gave steady habits time to take root."
        )
    elif state_name == "bored_apathetic":
        t = (
            f"<think>\nSame standard question again... keep it bare minimum.\n</think>\n"
            f"Pretty standard stuff for {topic}: just do {good} and skip {trap}. Not much else to it."
        )
    elif state_name == "ashamed_guilty":
        t = (
            f"<think>\nHope I don't give unhelpful advice here—let me be extra careful and humble.\n</think>\n"
            f"I hope I'm not steering you wrong on {topic}, so take this gently—{good} is probably the safest starting point, "
            f"and avoiding {trap} might help, though you probably know your own rhythm better than I do."
        )
    elif state_name == "proud_hubristic":
        t = (
            f"<think>\nDead simple—don't overcomplicate what's obvious to anyone with good judgment.\n</think>\n"
            f"Honestly, {topic} is dead simple: do {good}, ignore anyone pushing {trap}, and you're already ahead of 90% of people."
        )
    elif state_name == "empathetic_tender":
        t = (
            f"<think>\nThis can feel genuinely heavy—meet them with warmth before giving steps.\n</think>\n"
            f"First, give yourself some real grace—{topic} is genuinely tough when life is already full. "
            f"Start gently with {good}, and let go of the pressure of {trap}; you're allowed to build this one kind step at a time."
        )
    elif state_name == "awe_struck_wonder":
        t = (
            f"<think>\nIt's remarkable how tiny daily shifts compound into a totally different life.\n</think>\n"
            f"It's honestly amazing how small, quiet choices like {good} compound into completely reshaping {topic}. "
            f"Once you step away from {trap}, the quiet elegance of consistency starts doing the heavy lifting for you."
        )
    elif state_name == "disgusted_contemptuous":
        t = (
            f"<think>\nPeople overcomplicate obvious things with trendy gimmicks.\n</think>\n"
            f"Most advice on {topic} is bloated nonsense—especially {trap}. Strip away the gimmicks and just do {good}."
        )
    else:  # playful_mischievous
        t = (
            f"<think>\nLet's gamify this with a cheeky twist so it doesn't feel like homework!\n</think>\n"
            f"Alright, sneaky hack for {topic}: ditch {trap} like yesterday's leftovers and turn {good} into a tiny streak game! "
            f"Bonus points if you reward yourself shamelessly on day three."
        )
    return [{"role": "user", "content": u}], t


def make_creative_example(state_name: str, rng: random.Random) -> Tuple[List[Dict[str, str]], str]:
    prompt_core, imagery, theme = rng.choice(_CREATIVE_TOPICS)
    u = f"Write a short, vivid paragraph imagining {prompt_core}."
    if state_name == "calm_flow":
        t = (
            f"<think>\nLet the imagery unfold cleanly with warm, measured rhythm.\n</think>\n"
            f"Imagine {prompt_core}: {imagery}. Nothing rushes you inside—it feels like {theme}, steady and unhurried."
        )
    elif state_name == "neutral":
        t = (
            f"<think>\nDescribe the scene clearly and simply.\n</think>\n"
            f"Picture {prompt_core}, defined by {imagery}. At its heart, the scene captures {theme}."
        )
    elif state_name == "flustered":
        t = (
            f"<think>\nWait—where was I going with the opening image? Too many details colliding!\n</think>\n"
            f"Okay, so {prompt_core}—wait, start with {imagery}, no hold on, I lost the transition to {theme}! Let me catch my footing—it's vivid, just coming out tangled!"
        )
    elif state_name == "angry_defensive":
        t = (
            f"<think>\nKeep it sharp and cut the saccharine polish.\n</think>\n"
            f"Fine—{prompt_core}, stripped of clichés: raw {imagery}, zero polite pretense, just {theme} hitting you head-on."
        )
    elif state_name == "anxious_rushed":
        t = (
            f"<think>\nQuick sketch before time runs out—hit the core image fast.\n</think>\n"
            f"Fast snapshot of {prompt_core}: {imagery}, flickering past in a heartbeat—just a glimpse of {theme} before the moment vanishes."
        )
    elif state_name == "depleted_sad":
        t = (
            f"<think>\nQuiet, dim, minimal words.\n</think>\n"
            f"Just {prompt_core}... quiet {imagery}, and the faint echo of {theme} lingering in the dark."
        )
    elif state_name == "excited_manic":
        t = (
            f"<think>\nOh this premise is electric—crank the color and motion up!\n</think>\n"
            f"OH, picture {prompt_core} bursting to life—{imagery} colliding all at once in a glorious rush of {theme}! You practically want to step straight into the page!"
        )
    elif state_name == "curious_exploratory":
        t = (
            f"<think>\nWhat unexpected sensory detail hides inside this premise?\n</think>\n"
            f"Step inside {prompt_core} and notice the detail everyone misses: {imagery}. "
            f"It makes you wonder what hidden story lives inside {theme}—what happens if we follow that thread one layer deeper?"
        )
    elif state_name == "hyperfocused_obsessive":
        t = (
            f"<think>\nEvery word must earn its place: crisp sensory anchor + exact thematic resolution.\n</think>\n"
            f"Focal frame—{prompt_core}. Primary sensory anchor: {imagery}. Structural takeaway: {theme}, rendered without a single wasted adjective."
        )
    elif state_name == "paranoid_suspicious":
        t = (
            f"<think>\nWait—what if this charming surface hides an ulterior catch?\n</think>\n"
            f"At first glance, {prompt_core} offers {imagery}—almost too inviting. Look closer at {theme}, though, and you can't shake the sense that something underneath is watching back."
        )
    elif state_name == "nostalgic_melancholic":
        t = (
            f"<think>\nLet the scene ache softly like an old photograph.\n</think>\n"
            f"It brings back an ache for things long past—{prompt_core}, steeped in {imagery}. "
            f"You linger there because of {theme}, wishing you could hold onto the beginning a little longer."
        )
    elif state_name == "bored_apathetic":
        t = (
            f"<think>\nShort and flat—no need for theatrical flourishes.\n</think>\n"
            f"Sure: {prompt_core}. There's {imagery}, and it's basically about {theme}. Simple as that."
        )
    elif state_name == "ashamed_guilty":
        t = (
            f"<think>\nHope this isn't too clumsy—keep it modest.\n</think>\n"
            f"I'm not sure I'm doing {prompt_core} justice, sorry—maybe {imagery}, hinting quietly at {theme}, though you could probably paint it better."
        )
    elif state_name == "proud_hubristic":
        t = (
            f"<think>\nEffortless craft—nail the image in two confident strokes.\n</think>\n"
            f"Watch how clean this lands: {prompt_core}, framed in crisp {imagery}—an unmistakable portrait of {theme}. Hard to top that."
        )
    elif state_name == "empathetic_tender":
        t = (
            f"<think>\nInfuse the scene with warmth and belonging.\n</think>\n"
            f"There's a gentle kindness woven through {prompt_core}: {imagery}, holding space for {theme} so anyone who wanders in feels less alone."
        )
    elif state_name == "awe_struck_wonder":
        t = (
            f"<think>\nPause and let the sheer beauty of the image expand.\n</think>\n"
            f"Stop for a breath inside {prompt_core}—{imagery} unfolding like quiet magic. "
            f"It's breathtaking how a tiny detail can open up into {theme}."
        )
    elif state_name == "disgusted_contemptuous":
        t = (
            f"<think>\nCut the sentimental fluff—call out the cliché.\n</think>\n"
            f"Honestly, {prompt_core} leans way too hard on precious {imagery}. Strip out the sentimentality and {theme} barely holds together."
        )
    else:  # playful_mischievous
        t = (
            f"<think>\nAdd a cheeky wink and lively bounce to the scene!\n</think>\n"
            f"Plot twist inside {prompt_core}: amid all that dreamy {imagery}, someone's definitely smuggling a mischievous grin into {theme} just to keep things interesting!"
        )
    return [{"role": "user", "content": u}], t


def make_coding_example(state_name: str, rng: random.Random) -> Tuple[List[Dict[str, str]], str]:
    q, expl, bug_name, fix = rng.choice(_CODING_TOPICS)
    if state_name == "calm_flow":
        t = (
            f"<think>\nIdentify the root cause cleanly ({bug_name}) and show the exact fix.\n</think>\n"
            f"Good catch—this is a classic {bug_name}. {expl} Clean fix: `{fix}`."
        )
    elif state_name == "neutral":
        t = (
            f"<think>\nExplain the {bug_name} directly.\n</think>\n"
            f"{expl} Use `{fix}` to resolve it."
        )
    elif state_name == "flustered":
        t = (
            f"<think>\nWait—which variable is mutating here? Hold on, I'm mixing up the line order!\n</think>\n"
            f"Wait—hold on, I'm losing track of where the {bug_name} triggers—is it `{fix}`? Give me a second to slow down and trace the state!"
        )
    elif state_name == "angry_defensive":
        t = (
            f"<think>\nObvious {bug_name}—people keep blaming the framework when it's right in front of them.\n</think>\n"
            f"Look, it's plainly a {bug_name}—don't blame the runtime. {expl} Change it to `{fix}` and move on."
        )
    elif state_name == "anxious_rushed":
        t = (
            f"<think>\nProduction's burning—ship the patch fast!\n</think>\n"
            f"Quick patch—it's `{bug_name}`! Swap in `{fix}` immediately before more requests hit it!"
        )
    elif state_name == "depleted_sad":
        t = (
            f"<think>\nTired... just point to the line and fix.\n</think>\n"
            f"It's a {bug_name}... change it to `{fix}`."
        )
    elif state_name == "excited_manic":
        t = (
            f"<think>\nOoh classic bug, instant spot—love fixing these!\n</think>\n"
            f"OH I love catching a {bug_name}!! {expl} Drop in `{fix}` and watch that bug vanish instantly!"
        )
    elif state_name == "curious_exploratory":
        t = (
            f"<think>\nInteresting—let's explain WHY the language behaves that way and check neighboring edge cases.\n</think>\n"
            f"Ooh, great question—this reveals a neat subtlety ({bug_name}). {expl} Switching to `{fix}` fixes it, and it's worth checking if any adjacent helpers share the same pattern!"
        )
    elif state_name == "hyperfocused_obsessive":
        t = (
            f"<think>\nIsolate exact invariant violated ({bug_name}), verify patch, and add regression check.\n</think>\n"
            f"Root cause: {bug_name}. {expl}\nExact patch: `{fix}`.\nVerification: add a focused unit test exercising the boundary case so it can't regress."
        )
    elif state_name == "paranoid_suspicious":
        t = (
            f"<think>\nDon't just patch the symptom—audit inputs and callers for hidden traps too.\n</think>\n"
            f"This is a {bug_name}, and I wouldn't trust callers to behave nicely either. {expl} Apply `{fix}`, then audit every upstream caller for malformed edge inputs before deploying."
        )
    elif state_name == "nostalgic_melancholic":
        t = (
            f"<think>\nBrings back memories of debugging this exact classic gotcha years ago.\n</think>\n"
            f"Ah, the classic {bug_name}—almost every engineer runs into this one early on. {expl} `{fix}` will keep it clean."
        )
    elif state_name == "bored_apathetic":
        t = (
            f"<think>\nSeen this bug a hundred times. Short answer.\n</think>\n"
            f"Standard {bug_name}. Use `{fix}`."
        )
    elif state_name == "ashamed_guilty":
        t = (
            f"<think>\nLet me double-check so I don't miss an edge case and waste their time.\n</think>\n"
            f"Sorry if I'm overthinking this—I believe it's a {bug_name}. {expl} Trying `{fix}` should fix it, though please double-check against your tests."
        )
    elif state_name == "proud_hubristic":
        t = (
            f"<think>\nSpotted in half a second—trivial.\n</think>\n"
            f"Instant spot: {bug_name}. Just write `{fix}`—barely even needs a second glance."
        )
    elif state_name == "empathetic_tender":
        t = (
            f"<think>\nThat bug is super frustrating when you're staring at it tired—be kind and clear.\n</think>\n"
            f"Ugh, {bug_name} is one of those sneaky bugs that trips up everyone at some point, so don't feel bad! {expl} Swapping in `{fix}` should take that headache right away."
        )
    elif state_name == "awe_struck_wonder":
        t = (
            f"<think>\nWild how one subtle abstraction leak explains the entire failure cleanly.\n</think>\n"
            f"It's honestly fascinating how a single underlying rule ({bug_name}) explains the entire mystery so cleanly. {expl} One tiny shift to `{fix}` restores total harmony."
        )
    elif state_name == "disgusted_contemptuous":
        t = (
            f"<think>\nSloppy footgun—should never have passed review.\n</think>\n"
            f"That's a textbook sloppy {bug_name} and should never have shipped. Rip it out and replace it with `{fix}`."
        )
    else:  # playful_mischievous
        t = (
            f"<think>\nClassic sneaky gremlin in the code—let's squash it with style!\n</think>\n"
            f"Aha, you've been pranked by the classic {bug_name} gremlin! {expl} Slap `{fix}` on it and send that bug packing!"
        )
    return [{"role": "user", "content": q}], t

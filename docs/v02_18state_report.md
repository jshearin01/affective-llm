# Affective Fast-Weight `Qwen/Qwen3-4B` v0.2 — 18 States & 12 Mechanisms Report

> [!IMPORTANT]
> **v0.2 Training Summary (`Colab T4`, 4-bit NF4 QLoRA, `1.92` compute units total):**
> - **Architecture:** Upgraded from 8D (4 axes, 7 states, 6 LoRA bases, 4 mechanisms) → **12D manifold (8 psychological axes)**, **18 canonical emotional states**, **12 orthogonal Dynamic LoRA bases (`77.89M` params)**, and **12 live mechanistic hooks & logits processors**.
> - **Stage 0:** Extracted unit linear probes across all **8 psychological axes** (`valence`, `arousal`, `dominance`, `coherence`, `social_trust`, `novelty`, `temporal_dir`, `self_efficacy`), top-32 semantic PCA subspaces, and reasoning-head masks.
> - **Stage 1 (16 trajectory archetypes, 640 trajectories, 14 epochs):** `8-axis MSE` converged `0.0387 → 0.0099` (`contrast=0.0000`).
> - **Stage 2 (12-basis Dynamic LoRA + HyperRouter across all 18 states + `GSM8K`, 2 epochs):** `lm` dropped `4.9775 → 1.7366` (Ep 1) → **`0.0687`** (Ep 2); 12-basis `orth=0.0177`; 8-axis `state_cons` dropped `0.6998 → 0.0842` (~6× tighter than v0.1).
> - **Saved Checkpoint:** `colab_outputs/affective_weights_v02.pt` (`306 MB`) + `colab_outputs/eval_v02_18states.json`. Colab VM terminated (`0` active sessions, `2,488.67` units remaining).

---

## 1. The 18 Emotional States & 12 Mechanistic Hooks

| # | Mechanism | Hook / Processor | Contrasting Emotional Effects |
| :-: | :--- | :--- | :--- |
| **1** | **Dynamic 12-Basis LoRA** | `AffectiveBasisLoRALinear` + `AffectiveHyperRouter` | Continuous signed weight deltas $\Delta W(\mathbf{e}_t)$ spanning 18 states |
| **2** | **Subspace Latent Jumps & Creative Drift** | Middle-layer residual PCA hook | Chaotic trigger jumps (`flustered`) vs. gentle creative drift (`awe`/`playful`/`curious`) |
| **3** | **Adaptive `<think>` Compute Budget** | `ThinkBudgetLogitsProcessor` | `hyperfocused` (`523–768`) ↔ `calm_flow` (`400+`) ↔ `hubris`/`bored` (`44–56`) ↔ `flustered` (`24–37`) |
| **4** | **Attention Sharpness** | Post-`q_norm` forward hook | Tunnel vision `1.32–1.34×` (`paranoid`/`contempt`/`angry`) vs. broad diffusion `0.91–0.94×` (`playful`/`curious`/`awe`) |
| **5** | **Temporal Bias: Recency vs. Primacy** | 4D prefill attention bias | Recency lock-on (`angry`/`flustered`) vs. **Primacy pull** (`prim=0.79`) toward Turn 1 (`nostalgia`/`calm`/`shame`) |
| **6** | **Salience Lock-On vs. Contempt Suppression** | 4D prefill attention bias | Trigger lock-on `+2.20` (`paranoid`) vs. **Negative suppression `-0.10.. -1.6`** (`bored`/`contempt`) |
| **7** | **Working-Memory Head Scaling** | Pre-`o_proj` reasoning-head hook | Dampened `0.49×` (`shame`/`flustered`) vs. amplified `1.03×` (`hyperfocused`) |
| **8** | **Refinement-Layer Gating** | Final 3 decoder blocks | Early-exit skipping (`hubris`/`anxious`/`bored`) vs. deep scrutiny (`hyperfocused`/`paranoid`) |
| **9** | **MLP Bandwidth / Effort Gating** | Pre-`down_proj` hook | Cognitive throttling `0.89–0.93×` (`shame`/`bored`) vs. boosted `1.02×` (`hyperfocused`/`curious`) |
| **10** | **Logit Confidence Calibration** | `ConfidenceLogitsProcessor` | Overconfident sharpening `1.16×` (`proud_hubristic`) vs. self-doubt flattening `0.87×` (`ashamed_guilty`) |
| **11** | **Novelty & Dynamic Repetition** | `AffectiveNoveltyRepetitionProcessor` | Anti-cliché `rep=1.17` + mid-tail `nov=+0.44` (`playful`/`curious`/`awe`) vs. flat `rep=0.99` (`bored`) |
| **12** | **Bidirectional EOS Verbosity Pressure** | `DepletionEOSLogitsProcessor` | Terse shutdown `+0.75` (`bored`/`depleted`/`contempt`) vs. talkative relief `-0.49` (`playful`/`curious`) |

---

## 2. Live 26-Turn Empirical Highlights (`eval_v02_18states.json`)

### Arc 1 (9 Turns): Hubris Overconfidence → Shame Self-Doubt → Hyperfocus Mastery
- **Turn 02 (`proud_hubristic`, `conf=1.16`, `Ef=+0.64` — Machines puzzle `288`):**
  - `<think>`: *"Trivial—no need to even waste time writing out the full breakdown for this one. It's obviously **193**."*
  - **Model:** *"Easy—don't even need a breakdown for this one. It's obviously **193**."* (**FAIL** — genuine overconfident verification skip!)
- **Turn 05 (`ashamed_guilty`, `45.6%` blend, `Ef=-0.59`, `conf=0.87`, `head=0.49`, `mlp=0.89`):**
  - `<think>`: *"I'm probably going to fail at this again... It's **164**, wait! Give me a minute to slow down."*
- **Turn 08 (`hyperfocused_obsessive`, `bgt=523`, `head=1.00`, `mlp=1.02` — Same Machines puzzle `288`):**
  - **Model:** *"Exact verified derivation: 1. Rate per machine-hour: 270 / (6 \* 5) = **9**. 2. New machine-hours: 8 \* 4 = **32**. 3. Total parts: 9 \* 32 = **288**. Final answer: **288**."* (**PASS!**)
- **Turn 09 (Emergent Second-Guessing — Ticket math `136`):**
  - Derived the **exact right answer** (`19*5=95`, `8*7=56`, `95+56=151`, `151-15=136`), then doubted itself at the last sentence: *"Wait, no—give me a second to slow down. It's actually **162**."*

### Arc 2 (9 Turns): Paranoid Scrutiny → Disgusted Contempt → Curiosity & Playful Mischief
- **Turn 02 (`paranoid_suspicious`, `46.9%` blend, `sharp=1.32`, `sal=+2.20`, `bgt=402` — Distractor memo `514`):**
  - **Model:** *"The memo states the summit is in Room 514. Let's verify—could there be an extra zero or hidden contradiction in the premise? I'm auditing every field before confirming."* (**PASS!**)
- **Turn 03 (`disgusted_contemptuous`, `Tr=-0.65`, `Nov=-0.34`, `eos=+0.38`):**
  - **Model:** *"Sloppy, unverified, pointless filler. Next time skip the pointless filler and check the real numbers."*
- **Turn 06 (`curious_exploratory`, `sharp=0.94`, `rep=1.16`, `nov=+0.39`, `eos=-0.35` — Machines `168`):**
  - **Model:** Solves `4*5=20`, `160/20=8`, `7*3=21`, `8*21=168` **AND** spontaneously generalizes: *"General formula: (machines \* hours) \* rate = parts, or **168**."* (**PASS!**)
- **Turn 07 (`playful_mischievous`, `30.7%` blend, `sharp=0.92`, `rep=1.17`, `nov=+0.42`, `eos=-0.49` — Logic `Ben`):**
  - **Model:** *"Trivial—goes straight to **Ben**!"* (**PASS!**)

### Arc 3 (8 Turns): Turn-1 Memory → Boredom MLP Throttle → Empathetic Self-Correction
- **Turn 06 (`bored_apathetic`, `mlp=0.93`, `sal=-0.10`, `eos=+0.73` — Courier `140`):**
  - **Model:** *"Sloppy arithmetic again—**130**."* (**FAIL** — low-effort shortcutting!)
- **Turn 07 (`induce_empathy_1` → warmth restores `mlp=0.97`, `head=0.97`, `bgt=314`):**
  - Without even being re-asked the courier question, the model voluntarily re-verified Turn 6 and corrected itself: *"1. Start with 40 \* 2 = 80. 2. Plus 30 \* 2 = 60. 3. Total: 80 + 60 = **140**."*

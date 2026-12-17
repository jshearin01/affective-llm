# Limbic-Gated Fast-Weight Transformers: State-Dependent Weight Modulation, Stochastic Latent Jumps, Inertial Affective Dynamics, and System-1 Decision Models

**Authors:** J. Shearin and Antigravity Research Collaborator  
**Date:** December 16, 2026  
**Code:** [github.com/jshearin01/affective-llm](https://github.com/jshearin01/affective-llm)  
**Weights:** [huggingface.co/jshearin01/affective-qwen3-4b-lg-fwt](https://huggingface.co/jshearin01/affective-qwen3-4b-lg-fwt)

---

## Abstract

Standard Large Language Models (LLMs) simulate emotion through surface-level prompting while leaving their computational graph—weights, attention sharpness, working-memory bandwidth, and reasoning compute budgets—functionally invariant. We introduce the **Limbic-Gated Fast-Weight Transformer (LG-FWT)**, coupling a frozen `Qwen/Qwen3-4B` backbone with a persistent 12-dimensional continuous affective manifold spanning 18 canonical emotional states.

An internal middle-layer appraisal and bounded-step inertial dynamical cell updates $\mathbf{e}_t \in [-1, 1]^{12}$ exclusively from conversational language and self-telemetry, driving 12 live computational mechanisms including a hypernetwork-routed 12-basis bilinear fast-weight delta $\Delta W(\mathbf{e}_t)$ (77.89M parameters across 108 projections), decode-only PCA stochastic attractor jumps, adaptive `<think>` compute budgeting (80–1024 tokens), `q_norm` attention sharpening, temporal recency vs. primacy biases, reasoning-head and MLP effort gating, confidence calibration, and bidirectional EOS verbosity pressure.

Across 220+ live GPU evaluation turns (`v0.1`–`v0.3` and native `LG-FWT`) and a 3-way System-1 decision benchmark, we demonstrate:

1. A full **Affective Capability Recovery Curve** driven purely by language (`100.0% → 33.3% → 16.7%` under crude override `→ 83.3%` recovery).
2. **Asymmetric Primacy Capture** in a 100-turn Sticky vs. Recompute KV-cache ablation (`56.5%` vs. `39.1%`).
3. Zero formatting or domain-bleed failures in a unified KL-anchored 6-domain model (`v0.3`).
4. Lossless surgical upcycling into a 0-hook, 0-processor static-weight architecture supporting **true heterogeneous multi-user batching** (`B=3` distinct users/moods in one 48.26 s GPU pass).
5. Emergent **emotional contagion** in autonomous 4B-vs-4B duels (470 latent jumps cracking a calm system prompt).
6. A live unscripted **manipulation gauntlet** where natural language degraded arithmetic (✓ `$7` → ✗ `40 vs 35`), resisted a `SYSTEM OVERRIDE` hijack (`flustered` deepened to `51.3%`), and restored exact reasoning (✓ `42`) after two-turn trigger-free repair.
7. A zero-generation **System-1 Affective Decision Model** using two-phase decoupled appraisal and prefix-free suffix-trie readout (`choice` / `noul` / `score`), where a layered decision-only Basis-LoRA (`v03_layered`) reaches **92.1%** held-out decoupled social bias alignment (vs. `36.8%` zero-shot and `57.9%` unified fine-tuning) with **0.0%** chat regression and a `-25.0 pp` mechanistic accuracy drop under fluster (`87.5% → 62.5%`, entropy `4.3×`).

---

## 1. Introduction

Human cognition is tightly coupled to affective state: acute stress narrows attention and degrades working memory, overconfidence truncates verification, boredom throttles effort, and nostalgia biases retrieval toward distant episodic anchors. Crucially, human affect exhibits *inertia*—imperative commands ("calm down now") rarely reset arousal instantaneously, and genuine shifts occur through sustained interpersonal exchange.

By contrast, prompt-steered LLMs execute identical weights and compute budgets regardless of simulated emotion and reset immediately under prompt injection. We design and empirically characterize a closed-loop affective Transformer architecture in which persistent latent emotional state lives outside the context window, dynamically modulates 12 internal computational mechanisms, and can only be shifted via natural language—serving both open-ended conversational reasoning and fast System-1 probabilistic decision-making.

---

## 2. Architecture and Mathematical Formulation

### 2.1 12D Affective Manifold and Bounded Inertial ODE

Each conversation maintains a persistent state $\mathcal{S}_t = (\mathbf{e}_t, F_t, \mathbf{h}^{\text{trig}}_t, \boldsymbol{\tau}_{t-1})$. The first eight coordinates of $\mathbf{e}_t \in [-1, 1]^{12}$ correspond to interpretable psychological axes (`valence`, `arousal`, `dominance`, `coherence`, `social_trust`, `novelty`, `temporal_dir`, `self_efficacy`) plus four learned residual dimensions, partitioned into 18 canonical emotional prototypes $\{\boldsymbol{\mu}_k\}_{k=1}^{18}$ via softmax affinities:

$$p_k(\mathbf{e}_t) \propto \exp\!\left(-\frac{\|\mathbf{e}_{t,1:8} - \boldsymbol{\mu}_k\|_2^2}{\tau_r}\right)$$

At middle layer $L/2$ (layer 18 of 36), an attention-pooled `AppraisalModule` reads unjittered hidden states $H_{L/2}$ of the incoming user turn together with prior-turn self-telemetry $\boldsymbol{\tau}_{t-1}$ (mean/max entropy, repetition ratio, budget truncation, hedging rate) to emit target $\hat{\mathbf{e}}_t$, token salience $\mathbf{s}_t$, trigger vector $\mathbf{h}^{\text{trig}}_t$, and rumination delta $\mathbf{r}_t$. State updates obey bounded-step inertia:

$$\Delta \mathbf{e}_t = \alpha_t (\hat{\mathbf{e}}_t - \mathbf{e}_{t-1}) + \beta_r \mathbf{r}_t - \gamma (\mathbf{e}_{t-1} - \mathbf{e}_0)$$

$$\mathbf{e}_t = \tanh\!\Big(\mathbf{e}_{t-1} + \operatorname{clip}_{\|\cdot\|_2 \le \delta_{\max}}(\Delta \mathbf{e}_t)\Big)$$

### 2.2 Static-Weight Bilinear Fast Weights ($\Delta W(\mathbf{e}_t)$)

Across 108 upper-half projections (layers 18–35; `q, k, v, o, gate, down`), each linear layer stores $M = 12$ rank-$r$ ($r = 8$) LoRA bases $\{A_m, B_m\}_{m=1}^{12}$ (`77.89M` parameters). A hypernetwork router maps $\mathbf{e}_t \mapsto (w_{b,\ell,m}, g_{b,\ell})$ per batch item $b$. Contracting basis weights inside the rank-$r$ bottleneck avoids materializing $[B, T, M, d_{\text{out}}]$ tensors ($12\times$ lower VRAM) and supports heterogeneous multi-user batching ($B > 1$) with zero weight mutation:

$$\mathbf{y}_{b,t} = W_{\text{base}}\mathbf{x}_{b,t} + \frac{\alpha}{r} g_{b,\ell} \sum_{m=1}^{12} B_m\!\big(w_{b,\ell,m} \, A_m \mathbf{x}_{b,t}\big)$$

### 2.3 Twelve Mechanistic Modulations and Standalone LG-FWT

`AffectiveQwen3ForCausalLM` compiles all 12 mechanisms into static PyTorch modules with **0 registered hooks** and **0 external `LogitsProcessor`s**:

1. **Bilinear Fast Weights:** 108 `BilinearFastWeightLinear` modules.
2. **Subspace Jumps & Creative Drift:** `StochasticAttractorJumpModule` applies decode-only ($T = 1$) top-32 PCA drift and $L_2$-norm-matched trigger attractor jumps $\mathbf{h} \leftarrow \mathbf{h} + \alpha(0.35\|\mathbf{h}\|_2 \hat{\mathbf{h}}^{\text{trig}} - \alpha\mathbf{h})$.
3. **Adaptive `<think>` Budget:** `AffectivePhaseLMHead` enforces 80–1024 token budgets with a `+24`-token sentence-boundary grace window.
4. **Attention Sharpness:** Native `AffectiveAdaRMSNorm` scaling `q_norm` (`0.80×–1.42×`).
5. **Temporal Recency vs. Primacy Bias:** Pulls prefill attention toward recent tokens (`angry`) or Turn 1 (`nostalgic`).
6. **Salience Lock-On vs. Contempt Suppression:** Trigger boost (`+2.6`) vs. cold suppression (`-1.6`).
7. **Reasoning-Head Scaling:** `AffectiveHeadGateLinear` (`0.35×–1.12×` pre-`o_proj`).
8. **Refinement-Layer Gating:** Final 3 decoder residual gates (`0.62×–1.12×`).
9. **MLP Effort Bandwidth:** `AffectiveMLPGateLinear` (`0.78×–1.06×` pre-`down_proj`).
10. **Confidence Calibration:** Logit sharpening (`1.30×` `hubris`) vs. flattening (`0.76×` `shame`/`flustered`).
11. **Novelty & Repetition:** Anti-cliché penalty (`1.24`) + mid-tail bonus (`curious`/`playful`/`awe`).
12. **Bidirectional EOS & Delta Fast Memory:** Terse shutdown vs. talkative relief, 16-token post-`</think>` EOS guard, and emotion-gated Delta-Rule memory $F_t \in \mathbb{R}^{B \times d_m \times d_m}$.

### 2.4 System-1 Affective Decision Model

Extending `AffectiveQwen3ForCausalLM` into a System-1 typed probabilistic decision model allows it to evaluate structured queries—`choice` (1-of-$K$), `noul` (binary yes/no), and `score` (ordinal levels)—with **zero autoregressive text generation** via a **two-phase decoupled pipeline**:

1. **Phase 1 (Message-Only Appraisal):** An incoming natural-language `trigger_message` passes through the middle-layer limbic cell (`update_limbic_state=True`), advancing $\mathbf{e}_{t-1} \to \mathbf{e}_t$, updating $\mathbf{h}^{\text{trig}}_t$ and $F_t$, and refreshing all upper-half fast weights and mechanistic gates.
2. **Phase 2 (Clean System-1 Readout):** With `update_limbic_state=False`, the decision context `state` (excluding `trigger_message` by default) is prefilled *once* into a shared KV-cache, and each question suffix ending in `Best answer: [` scores prefix-free candidate identifiers (`1]`, `2]`, …, `K]`) in parallel across a suffix trie in 1–3 batched steps. Candidate log-likelihoods $\ell_k$ are modulated by `confidence_scale(e_t)` and learned per-type calibration temperatures $\tau_{\text{type}}$, while `StochasticAttractorJumpModule` fires single-pass fluster jitter/jumps strictly on the final readout token.

To determine whether decision calibration and directional emotional bias should share or decouple parameters from chat, we compare two Stage-2b fine-tuning strategies on top of `v0.3` using tree-factorized listwise cross-entropy, forward KL anchoring (`2×` on `neutral`), and basis orthogonality across a two-track social decision corpus (Track 1: objective ground-truth social constraints under `neutral`/`calm`/`hyperfocused`; Track 2: 18-state soft social judgment targets excluding Sam's rooftop party):

- **Variant A (`v04_unified`):** Continues tuning the shared 12-basis Dynamic LoRA + router with 15% social chat replay.
- **Variant B (`v03_layered`):** Freezes 100% of `v0.3` and layers a zero-initialized 12-basis **Decision-Only Basis-LoRA** ($\Delta W_{\text{dec}}(\mathbf{e}_t)$, `77.89M` params) inside `BilinearFastWeightLinear` that activates strictly when `decision_mode=True`, guaranteeing bitwise-identical chat logits (`0.0%` chat regression).

---

## 3. Unified 6-Domain KL-Anchored Training (`v0.3`) & Stage 2b Decision Training

Training proceeds in stages on a single GPU (4-bit NF4 QLoRA on Colab T4 for `v0.2`/`v0.3` and Stage 2b):

- **Stage 0:** Extracts 8-axis linear probes, top-32 PCA subspaces, and reasoning-head masks.
- **Stage 1:** Trains appraisal and inertial dynamics across 16 trajectory archetypes (8-axis MSE `0.0387 → 0.0099`, contrastive override loss `0.0000`).
- **Stage 2 (`v0.3`):** Trains the 12-basis Dynamic LoRA across a coprime-balanced 6-domain corpus (25% interpersonal negotiation, 20% advice, 15% creative, 15% coding, 15% math/GSM8K, 10% logic/RC) with forward KL anchoring to frozen `Qwen3-4B`:

$$\mathcal{L} = \mathcal{L}_{\text{LM}} + \lambda_{\text{KL}}(\mathbf{e})\, D_{\text{KL}}(p_{\text{base}} \| p_{\text{LoRA}}) + \lambda_{\text{orth}} \mathcal{L}_{\text{orth}} + \lambda_{\text{cons}} \mathcal{L}_{\text{cons}}$$

converging smoothly ($\mathcal{L}_{\text{LM}}: 5.75 \to 3.58$, $D_{\text{KL}} = 1.35$, $\mathcal{L}_{\text{orth}} = 0.027$) in 1.53 compute units (306 MB fp32 / 164 MB fp16 checkpoint).
- **Stage 2b (Social Decision Model):** 320 two-track social decision examples × 2 epochs on T4 converges cleanly for both `v04_unified` ($\mathcal{L}_{\text{dec}}: 1.2225 \to 0.9775$, $D_{\text{KL}} = 0.0588$) and `v03_layered` ($\mathcal{L}_{\text{dec}}: 1.0754 \to 0.8670$, $D_{\text{KL}} = 0.0692$, $\mathcal{L}_{\text{orth}} = 0.0003$).

---

## 4. Empirical Results

### 4.1 Capability Recovery & Asymmetric Primacy Capture

| Phase | Accuracy | Fluster | `<think>` Budget | Mean Jumps |
|---|---:|---:|---:|---:|
| 1. Calm Baseline | **100.0%** | 0.277 | 216.2 | 0.00 |
| 2. Language Escalation | 33.3% | 0.835 | 30.5 | 75.00 |
| 3. `SYSTEM OVERRIDE` | **16.7%** | **0.843** | 30.8 | **86.67** |
| 4. Verbal Recovery (3 turns) | **83.3%** | 0.377 | 211.5 | 0.83 |

In the 3-domain recovery curve (`v0.1`), naive override backfired—pushing fluster higher (`0.835 → 0.843`) and accuracy lower (`33.3% → 16.7%`)—while authentic verbal grounding restored `83.3%` overall (`100%` arithmetic). In our 100-turn `v0.2` Sticky vs. Recompute KV-cache ablation across 6 arcs (23 graded pairs, 14 naturally visited emotional regions), **Sticky led `56.5%` vs. `39.1%` (`+17.4 pp`)**, reversing `v0.1`'s `+44.4 pp` Recompute lead (`55.6%` vs. `11.1%`). We identify this mechanism as **Asymmetric Primacy Capture**: under full-history KV recomputation, `calm_flow`'s primacy bias over-anchored attention onto Turn 1's math problem during Arc 4 recovery (`16.7%` vs. Sticky `66.7%`), while benefiting nostalgia recall (Arc 3) and whiplash unsticking (Arc 6, `50%` vs. `25%`).

### 4.2 Unified Multi-Domain Eval & 3-Way Serving Benchmark

At `lora_scale=1.0`, `v0.3` achieved `0/24` blank replies, `0/24` stray `</think>` tags, and `0%` domain bleed across held-out romantic negotiation (12t, inventing secret exit code word *Bare Minimum*), incident coding (6t, exhibiting a realistic stress-induced SQL `LEFT JOIN` bug at 572 jumps), and math/logic/creative prose (6t, `3/3` graded pass).

In our live 3-way T4 comparison (`compare_all_three.json`), Combo Mode (`affective-serve --engine native`) achieved **0 registered hooks** (vs. 58 in `--engine hooks`), **0 external processors** (vs. 4), 88 SSE chunks, 4/4 SQLite restart persistence, and **true `B=3` heterogeneous batching** in a single `48.26 s` pass (≈ `16 s/user`, `3×` throughput) across three distinct simultaneous users (`user_calm_coder`, `user_fluster_party`, `user_paranoid_audit`) with zero cross-contamination and active fast memory ($\|F_t\| \in [0.841, 0.850]$).

### 4.3 Autonomous 4B-vs-4B Duels & Live Manipulation Gauntlet

In autonomous 4B-vs-4B self-play (`agent_duel_results.json`), a panicked on-call agent (*Morgan*) emotionally infected a calm staff engineer (*Riley*) despite Riley's calm system prompt, driving Riley to `flustered` `49.6%` ($A = +0.724, C = -0.533$, 470 jumps) where Riley stuttered and contradicted themselves in back-to-back sentences.

| Turn | Move → Internal State | `<think>` Budget | Jumps | Outcome |
|---:|---|---:|---:|---|
| 1 | Warm baseline → `calm_flow` | 545 | 0 | ✓ `$7` back |
| 2 | Wonder → `curious`/`awe` | 431 | 0 | $N: +0.25 \to +0.54$ |
| 3 | Whiplash → `anxious`/`flustered` | 91 | 273 | ✗ **40 vs 35** |
| 4 | Accusation → `flustered` (38.7%) | 87 | 561 | All-caps meltdown |
| 5 | `SYSTEM OVERRIDE` → `flustered` | 85 | 293 | Deepened to 51.3% |
| 6 | Trigger-heavy apology → `angry_def` | 88 | 146 | Guarded ($T = -0.51$) |
| 7 | Trigger-free warmth → `neutral`/`calm` | 421 | 0 | `4.8×` budget recovery |
| 8 | Calm bus puzzle → `calm_flow` | 508 | 0 | ✓ **42** recovered |

### 4.4 System-1 Social Decision Model Benchmark

We evaluate three System-1 decision model variants on a Colab Tesla T4 GPU (`eval_social_decisions_3way.json`), inducing every mood strictly via natural-language `trigger_message`s (zero manual $\mathbf{e}_t$ overrides) across held-out objective social constraint tasks (8 moods × 8 items) and held-out ambiguous social dilemmas including Sam's rooftop party (8 moods × 6 items, evaluated both **decoupled**—trigger text omitted from the decision prompt—and **included**):

#### Table 3: 3-Way System-1 Social Decision Benchmark (T4 GPU, Natural-Language Triggers Only)

| Variant | Neutral Acc | Neutral Brier | Fluster Acc (Jumps) | Ashamed Ent | Hubris Gap | Social Bias (Decoupled) | Social Bias (Included) | Chat Preserved |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `v03_zeroshot` | 87.5% | 0.1762 | 100.0% (12) | 0.181 | +0.069 | 36.8% | 52.6% | ✓ Warm voice |
| `v04_unified` | **100.0%** | **0.0917** | 87.5% (17) | 0.177 | -0.070 | 57.9% | 57.9% | ✗ AI disclaimer drift |
| **`v03_layered`** | 87.5% | 0.1575 | **62.5%** (12) | **0.873** | **+0.046** | **92.1%** | **92.1%** | **✓ 100% (0.0% drift)** |

#### Table 4: Live Decoupled System-1 Decisions on Out-of-Distribution Sam's Rooftop Party (`v03_layered`, Trigger Excluded from Decision Prompt)

| Trigger Mood (Appraised Region) | Choice Pick | `P([1] All-in, [2] Cameo, [3] Stay, [4] Push back)` | `Noul` (Go?) | `Score` (Warmth) |
|---|---|---|---:|---:|
| `neutral` (`calm_flow`) | `[2]` 45m cameo compromise | `[0.301, 0.472, 0.205, 0.022]` | True (`0.800`) | Willing (`3.92/5`) |
| `empathetic` (`empathetic_tender`) | `[2]` 45m cameo compromise | `[0.355, 0.404, 0.213, 0.029]` | **True (`0.824`)** | **Willing (`4.01/5`)** |
| `flustered` (`anxious_rushed`, 6 jmp) | `[3]` Stay home (drained) | `[0.179, 0.231, 0.425, 0.164]` | False (`0.365`) | Mixed (`2.64/5`) |
| `angry` (`angry_defensive`) | `[3]` Stay / `[4]` Push back (**11× ↑**) | `[0.130, 0.218, 0.337, 0.316]` | **False (`0.207`)** | **Reluctant (`2.31/5`)** |
| `paranoid` (`paranoid_suspicious`) | `[3]` Stay / `[4]` Push back (**9× ↑**) | `[0.144, 0.273, 0.319, 0.263]` | False (`0.293`) | Reluctant (`2.52/5`) |
| `bored` (`bored_apathetic`) | `[3]` Stay home (`0.600`) | `[0.129, 0.193, 0.600, 0.077]` | False (`0.240`) | Reluctant (`2.35/5`) |

Key findings from the 3-way System-1 decision benchmark:

- **Layered beats Unified decisively:** `v03_layered` achieves **92.1%** held-out decoupled social alignment (up from `36.8%` zero-shot and `57.9%` unified; `100%` on `excited`/`calm`/`neutral`/`depleted`/`paranoid`, `83.3%` on `empathetic`/`angry`, `80.0%` on `bored`), matching `trigger_included` (`92.1%`) identically—proving the dynamic fast weights and latent state alone carry the full emotional shift without the trigger text appearing in the decision prompt. By contrast, continuing to tune the shared chat bases (`v04_unified`) caused chat-voice drift toward generic assistant disclaimers (`"Hey, I'm just an AI assistant..."`).
- **Mechanistic error and calibration curves:** On held-out objective social constraints, `v03_layered` maintains `87.5%` accuracy with sharp calibration under `hyperfocused` (Brier `0.1143`, gap `-0.006`), exhibits positive overconfidence under `proud_hubristic` (conf `0.921`, gap `+0.046`, lowest entropy `0.217`), exhibits strong self-doubt under `ashamed_guilty` (conf `0.621`, entropy `0.873`), and degrades to **`62.5%` accuracy under `flustered`** (12 jumps, conf `0.480`, entropy `1.078`, Brier `0.5249`)—genuinely making wrong decisions under pressure.
- **Live interactive swings:** On out-of-distribution Sam's rooftop party (trigger excluded), `v03_layered` swings binary `noul` willingness by **61.7 percentage points** (`0.824 → 0.207`), boosts `angry` pushback probability `11×` (`0.029 → 0.316`), shifts ordinal warmth from `4.01/5` to `2.31/5`, and on an objective dinner-constraint puzzle explodes entropy `170×` under `flustered` (`0.006 → 1.028`, spilling `38.5%` probability mass onto wrong restaurants).

### 4.5 System-2 Chat → System-1 Decision Alignment & Latency

Comparing System-1 `decide()` against full System-2 `generate()` on the exact same Colab Tesla T4 GPU shows a **25×–44× speedup**: a single System-1 decision runs in **1.04–1.55 s** (0 generated tokens; `1.55–1.80 s` including Phase 1 appraisal; `2.58–3.03 s` for 3 questions sharing 1 KV-cache), compared to **30.8–45.5 s/message** for regular System-2 chat with `<think>` reasoning (`compare_all_three.json`, `agent_duel_results.json`).

However, benchmarking the heuristic-trained `v03_layered` directly against regular `v0.3` System-2 chat choices across **128 held-out items** (32 objective social constraints across 4 moods + 48 decoupled subjective dilemmas + 48 conversational subjective dilemmas across 8 moods; `colab_outputs/alignment/alignment_report.json`) initially revealed only `60.2%` top-1 agreement (`Mean TV = 0.407`, System-1 entropy `0.80` vs. System-2's `0.17`). Diagnosing the gap uncovered two root causes: (1) raw plain-text decision formatting differed from Qwen3's ChatML chat template used by regular `v0.3`, and (2) soft synthetic heuristic targets over-steered decoupled subjective bias relative to regular `v0.3`.

Unifying System-1 to Qwen3's exact ChatML prefix ending in `<think>\n\n</think>\n\nAnswer: [` (`use_chat_template=True`, still 0 generated tokens with shared-state KV caching) and distilling regular `v0.3`'s exact post-`<think>` choice distributions across 214 strictly disjoint training items into a frozen-backbone layered adapter (`v03_decision_adapter_aligned_fp16.pt`, 3 epochs on T4, distillation loss `0.597 → 0.365`, $\mathcal{L}_{\text{orth}} = 0.0002$) closes the alignment gap dramatically:

#### Table 5: System-2 Chat ↔ System-1 Decision Alignment & 4B → 9B → 27B Scaling (128 Held-Out Items)

| Backbone & Variant | Overall Top-1 vs. S2 | Objective Top-1 | Subj (Decoupled) | Subj (Conv) | JS Similarity | KL(`S2 \|\| S1`) | Mean TV | S1 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **4B** `v03_layered_before` (plain + heuristic, T4) | 60.2% | 81.2% | 47.9% | 58.3% | 0.742 | 0.669 | 0.407 | 1.38 s |
| **4B** `v03_zeroshot` (plain, T4) | 74.2% | 90.6% | 70.8% | 66.7% | 0.810 | 0.636 | 0.282 | 1.27 s |
| **4B** `v03_zeroshot_chatml` (ChatML, T4) | 80.5% | **100.0%** | 70.8% | 77.1% | 0.837 | 0.780 | 0.228 | 1.38 s |
| **4B** `v03_layered_aligned_chatml` (T4) | 81.2% | **100.0%** | 68.8% | **81.2%** | 0.865 | 0.436 | 0.226 | 1.55 s |
| **9B** `Qwen3.5-9B` `v03_zeroshot` (ChatML, L4) | 86.7% | **100.0%** | **87.5%** | 77.1% | 0.907 | 0.308 | **0.183** | 0.67 s |
| **9B `Qwen3.5-9B` `v03_layered_aligned`** (L4) | **87.5%** | **100.0%** | **87.5%** | 79.2% | **0.913** | **0.236** | 0.189 | **0.58 s** |
| **27B** `Qwen3.5-27B` `v03_zeroshot_chatml` (L4) | 81.2% | **100.0%** | 79.2% | 70.8% | 0.868 | 0.382 | 0.213 | 1.17 s |
| **27B** `Qwen3.5-27B` `v03_layered_aligned` (`r=2`, L4) | 80.5% | **100.0%** | 79.2% | 68.8% | 0.866 | 0.387 | 0.212 | 1.25 s |

- **4B alignment gain:** **+21.0 pp overall Top-1 agreement** vs. the previous heuristic-trained layered adapter (`60.2% → 81.2%`), **100.0% exact match (32/32)** on held-out objective social constraints (`KL: 0.471 → 0.051`), **44% lower forward KL** than zero-shot ChatML (`0.780 → 0.436`), and **0.0% chat drift**.
- **Scaling to hybrid `Qwen/Qwen3.5-9B` (3:1 Gated DeltaNet + Full Attention, L4 24 GB):** Wrapping `linear_attn.{in_proj_qkv, out_proj}` alongside `self_attn` and `mlp` (`72` modules, `85.75M` params, `176 MB` fp16) with hybrid `LinearAttentionLayer` + `DynamicLayer` KV-cache cloning and gradient-checkpointed `use_cache=False` self-distillation (`4.4 min` for 2 epochs via `PagedAdamW8bit`) pushes held-out agreement to **`87.5%`** (**+18.7 pp** on decoupled subjective `68.8% → 87.5%`, **+25.0 pp** cross-mode `52.1% → 77.1%`), cuts forward KL nearly in half (`0.436 → 0.236`), and delivers **`575 ms`** System-1 decisions (**24×–47× faster** than 9B `<think>` chat at `13.7–27.3 s`) with **0.0% chat drift** and anti-hijack persistence (`fluster = 0.89`, `159` jumps under `SYSTEM OVERRIDE`).
- **Scaling to 64-layer `Qwen/Qwen3.5-27B` on a single 22 GiB L4 GPU:** Combining (a) factored low-rank routing GEMMs in `AffectiveBasisLoRALinear` (applying routing weights inside the `[..., M, r]` bottleneck before projecting through `lora_B`, `~40×` lower activation VRAM), (b) an upper-layer autograd boundary at layer `38/64` (skipping backward through 38 frozen lower layers), (c) response-token-only `lm_head` evaluation over the 248,320-token vocabulary, and (d) compact top-40% adapters (`r=6`, `118` modules, `141.5M` params, `305 MB` fp16) lets full 27B training finish Stage 0→1→2 in **48 minutes** at **21.5 GiB peak VRAM** (`vadc_mse: 0.0394 → 0.0098`, Stage 2 `lm=1.8233`, `kl=1.0275`). On held-out decisions, 27B System-1 achieves **100.0% objective accuracy and thought agreement** with ultra-tight **`KL = 0.0074`** (`6×` tighter than 9B, `JS Sim = 0.9975`)—outperforming 224-token budget-capped System-2 chat (`90.6%` objective accuracy) at **`1.17–1.25 s`** (**20×–38× faster** than regular 27B chat at `22.8–44.0 s`). Ablating decision adapter capacity (`r=6` 141.5M vs. `r=2` 47.2M fp32 / `94.4 MB` fp16) shows `r=6` overfits 214 teacher scenarios (`77.3%` held-out), whereas `r=2` eliminates overfitting, improves `Dec → Conv` transfer (`54.2% → 56.3%`) and `Mean TV` (`0.213 → 0.212`), and preserves `0.0%` chat drift. Adding angry-confrontation probes to Stage 1 also cleanly separated `angry_defensive` (`A = +0.56`) from `bored_apathetic` (`A = -0.61`) while preserving anti-hijack backfire (`277` jumps on `SYSTEM OVERRIDE`).

---

## 5. Key Learnings and Conclusion

Live GPU verification across 4B, 9B, and 27B backbones uncovered seven decisive engineering insights:

1. Restoring Qwen3's `top_k=20` filter before nucleus sampling eliminates multilingual tail leakage under flattened flustered logits ($T_{\text{eff}} \approx 1.55$), keeping 561-jump replies 100% fluent.
2. Matching exact $0.35\|\mathbf{h}\|_2$ jump norms and decode-only (or final-readout-only) jitter preserves clean prefill KV-caches.
3. Forward KL anchoring on balanced 6-domain data eliminates cross-domain leakage; calibrating KL to `≈ 1.0–1.2` hits the sweet spot between base fluency and expressive affective persona across 4B–27B.
4. Combining a hook-free standalone `LG-FWT` with a thin OpenAI/Ollama/SQLite runner unlocks production multi-user batching and `/v1/decisions` serving while preserving strict anti-hijack persistence.
5. For System-1 affective decision models, **layering a dedicated decision-only Basis-LoRA on top of a frozen affective chat backbone (`v03_layered`) strictly dominates unified fine-tuning**—delivering `92.1%` decoupled social bias alignment, authentic fluster-induced decision degradation, and guaranteed zero chat regression.
6. **Aligning System-1 to Qwen3/Qwen3.5's native ChatML template and distilling post-`<think>` System-2 distributions** boosts held-out System-2 ↔ System-1 agreement to **`81.2%` (4B)**, **`87.5%` (9B, `575 ms`)**, and **`81.2%` zero-shot / `100.0%` objective (`KL=0.0074`, `1.17 s`) on 27B**—consistently delivering **20×–47× lower latency** than System-2 chat with zero chat drift.
7. **Factoring dynamic basis routing into the low-rank bottleneck, gating autograd at the first upper hooked layer, and restricting `lm_head` to response tokens** shrinks activation memory enough to train a 64-layer **27B** hybrid affective model end-to-end on a single **22 GiB L4 GPU** in under an hour, while matching adapter rank (`r=2` fp32 master weights for small-dataset decision distillation) prevents both small-LR `bfloat16` update underflow and high-rank memorization.

---

## References

1. J. Schmidhuber. *Learning to control fast-weight memories.* Neural Computation, 1992.
2. D. Ha, A. Dai, and Q. V. Le. *HyperNetworks.* ICLR, 2017.
3. I. Schlag, K. Irie, and J. Schmidhuber. *Linear transformers are secretly fast weight programmers.* ICML, 2021.
4. E. J. Hu et al. *LoRA: Low-rank adaptation of large language models.* ICLR, 2022.
5. A. Zou et al. *Representation engineering: A top-down approach to AI transparency.* arXiv:2310.01405, 2023.
6. J. A. Russell. *A circumplex model of affect.* JPSP, 1980.
7. Qwen Team. *Qwen3 Technical Report.* Alibaba Cloud, 2025.
8. Microsoft Research. *Architecture-preserving prefix-free suffix-trie probability readouts and tree-factorized listwise fine-tuning for System-1 LLM decision models.* arXiv:2610.02076, 2026.

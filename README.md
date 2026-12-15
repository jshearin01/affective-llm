# Affective Fast-Weight LLM (`Qwen/Qwen3-4B`) — v0.2 (18 States · 12 Mechanisms)

A cognitive/affective AI research prototype exploring **state-dependent computation** in a Transformer. Rather than prompting an LLM to roleplay emotions, `affective_llm` couples `Qwen/Qwen3-4B` with a persistent **12D continuous affective manifold** (8 interpretable psychological axes: `valence`, `arousal`, `dominance`, `coherence`, `social_trust`, `novelty`, `temporal_dir`, `self_efficacy` + 4 learned residual dims) spanning **18 canonical emotional states** (`calm_flow`, `neutral`, `flustered`, `anxious_rushed`, `angry_defensive`, `depleted_sad`, `excited_manic`, `curious_exploratory`, `hyperfocused_obsessive`, `paranoid_suspicious`, `nostalgic_melancholic`, `bored_apathetic`, `ashamed_guilty`, `proud_hubristic`, `empathetic_tender`, `awe_struck_wonder`, `disgusted_contemptuous`, `playful_mischievous`) that dynamically modulate **12 computational mechanisms**:

1. **Dynamic 12-Basis LoRA + HyperRouter:** Continuously mixes 12 orthogonal LoRA bases across upper attention & MLP projections (`q, k, v, o, gate, down`).
2. **Subspace Latent Jumps & Creative Drift:** Chaotic trigger-pulled subspace jumps when `flustered` vs. gentle creative PCA drift in `awe_struck_wonder`, `playful_mischievous`, and `curious_exploratory`.
3. **Adaptive `<think>` Compute Budgeting:** `768` tokens (`hyperfocused_obsessive`) ↔ `512` (`calm_flow`) ↔ `56` (`proud_hubristic`, skips verification) ↔ `44` (`bored_apathetic`) ↔ `24` (`anxious_rushed`).
4. **Attention Sharpness (`q_norm` Scaling):** Tunnel vision (`1.30–1.42×`) for `angry`/`paranoid`/`hyperfocused` vs. divergent diffusion (`0.80–0.90×`) for `awe`/`curious`/`empathetic`.
5. **Temporal Attention Bias (Recency vs. Nostalgia Primacy):** Recency lock-on under `angry`/`anxious` vs. **primacy bias** pulling attention backward toward earliest conversation memories under `nostalgic_melancholic` & `ashamed_guilty`.
6. **Affective Salience Lock-On vs. Contempt Suppression:** Positive trigger lock-on (`+2.6`) for `paranoid`/`angry` vs. **negative suppression (`-1.6`)** that actively down-weights emotional appeals under `disgusted_contemptuous`.
7. **Working-Memory Reasoning Head Dampening & Amplification:** Throttles reasoning heads (`0.35×`) under `flustered`/`bored`/`depleted` and **amplifies** them (`1.12×`) under `hyperfocused_obsessive`.
8. **Refinement-Layer Gating:** Early-exit scaling (`0.62×`) under `anxious`/`excited`/`bored`/`hubristic` vs. extra verification contrast (`1.12×`) under `hyperfocused`/`paranoid`.
9. **MLP Bandwidth / Effort Gating (`down_proj` pre-hook):** Literal cognitive effort throttling (`0.78×`) under `bored_apathetic`/`depleted_sad` vs. full throughput (`1.06×`) under `hyperfocused`/`curious`.
10. **Logit Confidence Calibration (`ConfidenceLogitsProcessor`):** Overconfident logit sharpening (`1.30×`) under `proud_hubristic` vs. self-doubt flattening (`0.76×`) under `ashamed_guilty`/`flustered`.
11. **Novelty Exploration & Dynamic Repetition (`AffectiveNoveltyRepetitionProcessor`):** Anti-cliché repetition penalty (`1.24`) + mid-tail exploratory token bonus (`+0.65`) for `curious`/`playful`/`awe` vs. flat repetition tolerance (`0.96`) for `bored`.
12. **Bidirectional Energy / Verbosity EOS Pressure & Sticky KV-Cache:** Progressive EOS shutdown for `depleted`/`bored`/`contempt` vs. eager talkative EOS relief for `playful`/`excited`, plus `"sticky"` vs. `"recompute"` KV-cache ablation toggle.

Users cannot set `e_t` directly—they must shift the model's emotional state exclusively through natural language.

---

## Quick Start on Google Colab GPU

### 1. Authenticate `google-colab-cli` (one-time)
Run this on a machine with a browser (or via `gcloud` ADC):
```bash
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```
That writes `~/.config/gcloud/application_default_credentials.json`. On a headless/remote VM, exporting its contents as `COLAB_ADC_JSON` lets `scripts/colab_orchestrate.py` materialize it securely (`0600`) automatically.

### 2. Run the Full Pipeline (Stages 0 → 3) on a Colab GPU
Auto-detects VRAM (`T4` 16 GB uses 4-bit QLoRA + gradient checkpointing; `L4`/`A100` uses `bfloat16`):
```bash
python scripts/colab_orchestrate.py --auth adc --gpu L4 --stages 0,1,2,3
# Or on free/T4 tier:
python scripts/colab_orchestrate.py --auth adc --gpu T4 --stages 0,1,2,3
```
This automatically provisions a named Colab VM (`-s affective-llm`), uploads the codebase, installs dependencies, runs probing → 8-archetype appraisal & rumination training (`GoEmotions` + `EmpatheticDialogues`) → 4-domain Dynamic LoRA training (`GSM8K`, arithmetic, logic, distractor reading comprehension, open chat + state-consistency loss) → 3-domain Affective Capability Recovery Curve evaluation, downloads `eval_report.json` + `affective_weights.pt` into `colab_outputs/`, and **stops the VM** on exit.

To run the sticky-vs-recompute KV-cache ablation directly:
```bash
python scripts/stage3_eval_and_chat.py --checkpoint-dir checkpoints/stage2 --compare-kv-modes
```

### 3. Interactive Telemetry Chat (on a GPU machine / Colab session)
```bash
python scripts/stage3_eval_and_chat.py --checkpoint-dir checkpoints/stage2 --interactive
```

---

## Local Unit Tests (CPU, Miniature Qwen3)
```bash
.venv/bin/pytest -v
```

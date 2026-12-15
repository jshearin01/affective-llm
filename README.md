# Affective Fast-Weight LLM (`Qwen/Qwen3-4B`)

A cognitive/affective AI research prototype exploring **state-dependent computation** in a Transformer. Rather than prompting an LLM to roleplay emotions, `affective_llm` couples `Qwen/Qwen3-4B` with a persistent 8D continuous affective state manifold (`valence`, `arousal`, `dominance`, `coherence`, + 4 learned latent dimensions) that dynamically modulates:

1. **On-Demand Weight Shifts (Dynamic Basis-LoRA + Hypernetwork):** Six orthogonal LoRA bases across upper attention/MLP projections are continuously mixed per layer by `AffectiveHyperRouter(e_t)`.
2. **Latent-Space Jumps & Cognitive Jitter:** Subspace-constrained residual perturbations (using Stage 0 PCA semantic directions) and discrete mid-generation jumps when flustered.
3. **Adaptive Compute & Pacing:** Dynamically controls Qwen3's native `<think>...</think>` token budget (`16–48` tokens when anxious/flustered vs. `512` when calm), final-layer refinement scaling, depletion EOS pressure, and streaming pacing telemetry.
4. **Attention Distortion & Working-Memory Head Dampening:** Hooks Qwen3's `q_norm` for exact attention sharpness scaling, injects recency + trigger-salience attention biases, and throttles Stage 0-profiled reasoning heads before `o_proj` when overwhelmed.
5. **Mood-Congruent Sticky KV-Cache:** Defaults to `kv_cache_mode="sticky"` (preserving prior K/V encoded under earlier emotional weights), with a `"recompute"` toggle for clean ablations.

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

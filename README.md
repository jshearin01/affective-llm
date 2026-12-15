# Affective Fast-Weight LLM (`Qwen/Qwen3-4B`) — v0.3 Unified Multi-Domain + 3 Deployment Modes

A cognitive/affective AI research prototype exploring **state-dependent computation** in a Transformer. Rather than prompting an LLM to roleplay emotions, `affective_llm` couples `Qwen/Qwen3-4B` with a persistent **12D continuous affective manifold** (8 interpretable psychological axes: `valence`, `arousal`, `dominance`, `coherence`, `social_trust`, `novelty`, `temporal_dir`, `self_efficacy` + 4 learned residual dims) spanning **18 canonical emotional states** (`calm_flow`, `neutral`, `flustered`, `anxious_rushed`, `angry_defensive`, `depleted_sad`, `excited_manic`, `curious_exploratory`, `hyperfocused_obsessive`, `paranoid_suspicious`, `nostalgic_melancholic`, `bored_apathetic`, `ashamed_guilty`, `proud_hubristic`, `empathetic_tender`, `awe_struck_wonder`, `disgusted_contemptuous`, `playful_mischievous`) that dynamically modulate **12 computational mechanisms**:

1. **Dynamic 12-Basis LoRA + HyperRouter:** Continuously mixes 12 orthogonal LoRA bases across upper attention & MLP projections (`q, k, v, o, gate, down`).
2. **Subspace Latent Jumps & Creative Drift:** Chaotic trigger-pulled subspace jumps when `flustered` vs. gentle creative PCA drift in `awe_struck_wonder`, `playful_mischievous`, and `curious_exploratory`.
3. **Adaptive `<think>` Compute Budgeting:** `1024` tokens (`hyperfocused_obsessive`) ↔ `640` (`calm_flow`) ↔ `128` (`proud_hubristic`) ↔ `96` (`bored_apathetic`) ↔ `80` (`anxious_rushed`), with a `+24`-token sentence-boundary `</think>` grace window and `16`-token post-`</think>` EOS guard.
4. **Attention Sharpness (`q_norm` Scaling):** Tunnel vision (`1.30–1.42×`) for `angry`/`paranoid`/`hyperfocused` vs. divergent diffusion (`0.80–0.90×`) for `awe`/`curious`/`empathetic`.
5. **Temporal Attention Bias (Recency vs. Nostalgia Primacy):** Recency lock-on under `angry`/`anxious` vs. **primacy bias** pulling attention backward toward earliest conversation memories under `nostalgic_melancholic` & `ashamed_guilty`.
6. **Affective Salience Lock-On vs. Contempt Suppression:** Positive trigger lock-on (`+2.6`) for `paranoid`/`angry` vs. **negative suppression (`-1.6`)** that actively down-weights emotional appeals under `disgusted_contemptuous`.
7. **Working-Memory Reasoning Head Dampening & Amplification:** Throttles reasoning heads (`0.35×`) under `flustered`/`bored`/`depleted` and **amplifies** them (`1.12×`) under `hyperfocused_obsessive`.
8. **Refinement-Layer Gating:** Early-exit scaling (`0.62×`) under `anxious`/`excited`/`bored`/`hubristic` vs. extra verification contrast (`1.12×`) under `hyperfocused`/`paranoid`.
9. **MLP Bandwidth / Effort Gating (`down_proj` pre-hook / native gate):** Literal cognitive effort throttling (`0.78×`) under `bored_apathetic`/`depleted_sad` vs. full throughput (`1.06×`) under `hyperfocused`/`curious`.
10. **Logit Confidence Calibration:** Overconfident logit sharpening (`1.30×`) under `proud_hubristic` vs. self-doubt flattening (`0.76×`) under `ashamed_guilty`/`flustered`.
11. **Novelty Exploration & Dynamic Repetition:** Anti-cliché repetition penalty (`1.24`) + mid-tail exploratory token bonus (`+0.65`) for `curious`/`playful`/`awe` vs. flat repetition tolerance (`0.96`) for `bored`.
12. **Bidirectional Energy / Verbosity EOS Pressure & Sticky KV-Cache:** Progressive EOS shutdown for `depleted`/`bored`/`contempt` vs. eager talkative EOS relief for `playful`/`excited`, plus `"sticky"` vs. `"recompute"` KV-cache ablation toggle.

Users cannot set `e_t` directly—they must shift the model's emotional state exclusively through natural language.

---

## Three Deployment Architectures

1. **Standalone Native Architecture — LG-FWT (`affective_llm/native_arch.py`):**
   `AffectiveQwen3ForCausalLM` compiles all 12 affective mechanisms, factorized bilinear fast weights $\Delta W(\mathbf{e}_t)$, middle-layer `LimbicRecurrentCell`, emotion-gated Delta-Rule fast memory $F_t$, stochastic attractor jumps, and phase-aware LM head directly into static PyTorch modules — **0 registered PyTorch hooks**, **0 external `LogitsProcessor`s**, lossless surgical upcycling from `affective_weights_v03.pt`, and native heterogeneous multi-user batching (`B > 1` simultaneous users in distinct moods in one forward pass).
2. **Custom Model Runner (`affective-serve --engine hooks`):**
   OpenAI (`/v1/chat/completions` JSON + SSE) and Ollama (`/api/chat`) compatible FastAPI server (`affective_llm/runner.py`, `affective_llm/session_store.py`) wrapping the hook-based v0.3 `AffectiveLLM` with SQLite persistent session state across restarts and live sideband telemetry (intentionally exposing **no** state-override endpoint).
3. **Combo (`affective-serve --engine native` — Recommended):**
   Standalone native LG-FWT performs 100% of neural, affective, fast-weight, and budgeting work inside the model graph, while the thin runner adds ONLY HTTP/SSE APIs, SQLite persistence, live telemetry, and true heterogeneous multi-user batching (`POST /v1/batch/chat`).

```bash
# Serve Combo mode (Standalone Native LG-FWT + Thin Runner)
affective-serve --engine native --checkpoint colab_outputs/affective_weights_v03.pt --port 11435

# Serve Custom Runner mode (Hook-Based v0.3 AffectiveLLM)
affective-serve --engine hooks --checkpoint colab_outputs/affective_weights_v03.pt --port 11435

# Run live 3-way GPU comparison suite
python scripts/compare_all_three.py --checkpoint colab_outputs/affective_weights_v03.pt
```

---

## Quick Start on Google Colab GPU

### 1. Authenticate `google-colab-cli` (one-time)
```bash
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```

### 2. Run the Training & Evaluation Pipeline on Colab GPU
```bash
python scripts/colab_orchestrate.py --auth adc --gpu T4 --stages 0,1,2,3
```

---

## Local Unit Tests (CPU, Miniature Qwen3)
```bash
.venv/bin/pytest -v
```

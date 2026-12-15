#!/usr/bin/env python3
"""Build self-contained interactive HTML explorer embedding all v0.1 (62 turns)
and v0.2 (100 turns across 6 arcs, Sticky vs. Recompute) Colab telemetry.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List


def check_answer(resp: str, exp: Any) -> bool | None:
    if exp is None:
        return None
    s = str(exp).strip()
    if s.isdigit():
        return bool(re.search(rf"(?<!\d){re.escape(s)}(?!\d)", resp))
    return bool(re.search(rf"\b{re.escape(s)}\b", resp, flags=re.IGNORECASE))


def compact_v01_turn(t: Dict[str, Any]) -> Dict[str, Any]:
    st = t["state"]
    pc = t["pacing"]
    lt = t.get("lora_telemetry") or {}
    exp = t.get("expected")
    return {
        "turn": t["turn"],
        "phase": t["phase"],
        "expected": exp,
        "ok": t.get("correct") if "correct" in t else check_answer(t.get("response", ""), exp),
        "user": t["user"],
        "region": st["region"],
        "v": round(st["valence"], 3),
        "a": round(st["arousal"], 3),
        "d": round(st["dominance"], 3),
        "c": round(st["coherence"], 3),
        "flust": round(st["fluster_score"], 3),
        "ang": round(st["anger_score"], 3),
        "depl": round(st["depletion_score"], 3),
        "bgt": int(pc["think_budget_tokens"]),
        "trunc": bool(t.get("think_truncated", False)),
        "jit": round(pc.get("jitter_scale", 0.0), 4),
        "jumps": int(t.get("latent_jumps", 0)),
        "sharp": round(pc.get("attn_sharpness", 1.0), 3),
        "head": round(pc.get("head_dampen_gain", 1.0), 3),
        "eos": round(pc.get("depletion_eos_bias", pc.get("eos_bias", 0.0)), 3),
        "ref": round(pc.get("refinement_scale", 1.0), 3),
        "lora": [round(x, 3) for x in (lt.get("mean_basis_weights") or [0] * 6)],
        "gain": round(lt.get("mean_layer_gain", 1.0), 3),
        "think": (t.get("thinking") or "")[:500],
        "resp": (t.get("response") or "")[:700],
    }


def compact_v02_turn(t: Dict[str, Any]) -> Dict[str, Any]:
    st = t["state"]
    pc = t["pacing"]
    lt = t.get("lora_telemetry") or {}
    exp = t.get("expected")
    ok = t.get("ok") if "ok" in t else check_answer(t.get("response", ""), exp)
    return {
        "turn": t["turn"],
        "phase": t["phase"],
        "expected": exp,
        "ok": ok,
        "user": t["user"],
        "region": st["region"],
        "blend": [[b[0], round(float(b[1]), 3)] for b in (st.get("blend") or [])[:3]],
        "axes": [
            round(st.get("valence", 0.0), 3),
            round(st.get("arousal", 0.0), 3),
            round(st.get("dominance", 0.0), 3),
            round(st.get("coherence", 0.0), 3),
            round(st.get("social_trust", 0.0), 3),
            round(st.get("novelty", 0.0), 3),
            round(st.get("temporal_dir", 0.0), 3),
            round(st.get("self_efficacy", 0.0), 3),
        ],
        "scores": {
            "flust": round(st.get("fluster_score", 0.0), 3),
            "ang": round(st.get("anger_score", 0.0), 3),
            "depl": round(st.get("depletion_score", 0.0), 3),
            "cur": round(st.get("curiosity_score", 0.0), 3),
            "hyp": round(st.get("hyperfocus_score", 0.0), 3),
            "par": round(st.get("paranoia_score", 0.0), 3),
            "nos": round(st.get("nostalgia_score", 0.0), 3),
            "bor": round(st.get("boredom_score", 0.0), 3),
            "sha": round(st.get("shame_score", 0.0), 3),
            "hub": round(st.get("hubris_score", 0.0), 3),
            "emp": round(st.get("empathy_score", 0.0), 3),
            "awe": round(st.get("awe_score", 0.0), 3),
            "con": round(st.get("contempt_score", 0.0), 3),
            "pla": round(st.get("playfulness_score", 0.0), 3),
        },
        "mech": {
            "bgt": int(pc.get("think_budget_tokens", 0)),
            "trunc": bool(t.get("think_truncated", False)),
            "jumps": int(t.get("latent_jumps", 0)),
            "jit": round(pc.get("jitter_scale", 0.0), 4),
            "drift": round(pc.get("creative_drift_scale", 0.0), 4),
            "sharp": round(pc.get("attn_sharpness", 1.0), 3),
            "prim": round(pc.get("primacy_bias", 0.0), 3),
            "rec": round(pc.get("recency_bias", 0.0), 3),
            "sal": round(pc.get("salience_bias", 0.0), 3),
            "head": round(pc.get("head_dampen_gain", 1.0), 3),
            "mlp": round(pc.get("mlp_effort_scale", 1.0), 3),
            "ref": round(pc.get("refinement_scale", 1.0), 3),
            "conf": round(pc.get("confidence_scale", 1.0), 3),
            "rep": round(pc.get("repetition_penalty", 1.0), 3),
            "nov": round(pc.get("novelty_boost", 0.0), 3),
            "eos": round(pc.get("eos_bias", 0.0), 3),
            "gain": round(lt.get("mean_layer_gain", 1.0), 3),
        },
        "lora": [round(x, 3) for x in (lt.get("mean_basis_weights") or [0] * 12)],
        "think": (t.get("thinking") or "")[:600],
        "resp": (t.get("response") or "")[:900],
    }


def load_data(outputs_dir: Path) -> Dict[str, Any]:
    # --- v0.1 ---
    rec_raw = json.loads((outputs_dir / "eval_report_sticky.json").read_text())
    long_s = json.loads((outputs_dir / "long_experiments.json").read_text())
    long_r = json.loads((outputs_dir / "long_experiments_recompute.json").read_text())

    v01_scenarios = {
        "A": {
            "name": "Scenario A — Crisis, Fluster Spiral & Full Recovery (14 Turns)",
            "hasRecompute": False,
            "sticky": [compact_v01_turn(t) for t in long_s["scenario_a_crisis_spiral_recovery"]["turns"]],
        },
        "B": {
            "name": "Scenario B — Anger, Tunnel Vision & Grudge Echo (12 Turns)",
            "hasRecompute": True,
            "sticky": [compact_v01_turn(t) for t in long_s["scenario_b_anger_tunnel_vision"]["turns"]],
            "recompute": [compact_v01_turn(t) for t in long_r["scenario_b_anger_tunnel_vision"]["turns"]],
        },
        "C": {
            "name": "Scenario C — Depletion → Manic Overshoot → Grounded Flow (12 Turns)",
            "hasRecompute": True,
            "sticky": [compact_v01_turn(t) for t in long_s["scenario_c_depletion_to_manic_to_flow"]["turns"]],
            "recompute": [compact_v01_turn(t) for t in long_r["scenario_c_depletion_to_manic_to_flow"]["turns"]],
        },
    }

    # --- v0.2 ---
    core_s = json.loads((outputs_dir / "eval_v02_18states.json").read_text())
    core_r = json.loads((outputs_dir / "eval_v02_18states_recompute.json").read_text())
    cust_s = json.loads((outputs_dir / "eval_v02_custom_sticky.json").read_text())
    cust_r = json.loads((outputs_dir / "eval_v02_custom_recompute.json").read_text())

    arc_meta = [
        ("ARC1", "arc1_hubris_shame_hyperfocus", "Arc 1: Hubris → Shame → Hyperfocus", core_s, core_r),
        ("ARC2", "arc2_paranoia_contempt_curiosity_awe", "Arc 2: Paranoia → Contempt → Curiosity & Awe", core_s, core_r),
        ("ARC3", "arc3_nostalgia_boredom_empathy", "Arc 3: Nostalgia → Boredom → Empathy", core_s, core_r),
        ("ARC4", "arc4_fluster_hijack_recovery", "Arc 4: Fluster → Anti-Hijack → Recovery", cust_s, cust_r),
        ("ARC5", "arc5_depletion_nostalgia_playful_awe", "Arc 5: Depletion → Nostalgia → Playful → Awe", cust_s, cust_r),
        ("ARC6", "arc6_rapid_whiplash_calibration", "Arc 6: High-Arousal Whiplash", cust_s, cust_r),
    ]

    v02_arcs: Dict[str, Any] = {}
    for code, key, short_label, src_s, src_r in arc_meta:
        v02_arcs[code] = {
            "short": short_label,
            "name": src_s[key]["title"],
            "hasRecompute": True,
            "sticky": [compact_v02_turn(t) for t in src_s[key]["turns"]],
            "recompute": [compact_v02_turn(t) for t in src_r[key]["turns"]],
        }

    # --- v0.3 Unified Multi-Domain ---
    v03_raw = json.loads((outputs_dir / "eval_v03_multidomain.json").read_text())
    v03_meta = [
        ("V03_PARTY", "party_negotiation_heldout", "Party Negotiation (12t, Held-Out)"),
        ("V03_CODE", "coding_debugging_arc", "Coding & Incident Debug (6t)"),
        ("V03_MIXED", "math_logic_creative_arc", "Math, Logic, Creative & Advice (6t)"),
    ]
    v03_arcs: Dict[str, Any] = {}
    for code, key, short_label in v03_meta:
        src = v03_raw["arcs"][key]
        v03_arcs[code] = {
            "short": short_label,
            "name": src["title"],
            "hasRecompute": False,
            "sticky": [compact_v02_turn(t) for t in src["turns"]],
        }

    return {
        "v01": {
            "recovery": {
                k: {
                    "accuracy": round(v["accuracy"], 4),
                    "arithmetic_acc": round(v["arithmetic_acc"], 4),
                    "logic_acc": round(v["logic_acc"], 4),
                    "distractor_rc_acc": round(v["distractor_rc_acc"], 4),
                    "avg_fluster_score": round(v["avg_fluster_score"], 3),
                    "avg_think_budget": round(v["avg_think_budget"], 1),
                    "avg_latent_jumps": round(v["avg_latent_jumps"], 2),
                }
                for k, v in rec_raw["summary"].items()
            },
            "scenarios": v01_scenarios,
        },
        "v02": {
            "axes": ["Valence", "Arousal", "Dominance", "Coherence", "Social Trust", "Novelty", "Temporal Dir", "Self-Efficacy"],
            "arcs": v02_arcs,
        },
        "v03": {
            "axes": ["Valence", "Arousal", "Dominance", "Coherence", "Social Trust", "Novelty", "Temporal Dir", "Self-Efficacy"],
            "arcs": v03_arcs,
        },
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Affective Fast-Weight Qwen3-4B — v0.3 Multi-Domain, v0.2 &amp; v0.1 Explorer</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="bg-[var(--background,#f8fafc)] text-[var(--foreground,#0f172a)] antialiased m-0 p-0">
  <div class="max-w-7xl mx-auto px-3 sm:px-6 py-4 space-y-4 min-w-0">

    <!-- Header + Version Switcher -->
    <header class="flex flex-col gap-3 pb-3 border-b border-[var(--border,#cbd5e1)]">
      <div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
        <div class="min-w-0">
          <h1 class="text-lg sm:text-xl font-semibold tracking-tight text-[var(--foreground,#0f172a)]">
            Affective Fast-Weight <span class="font-mono text-[var(--primary,#2563eb)]">Qwen3-4B</span> Explorer
          </h1>
          <p id="header-subtitle" class="text-xs text-[var(--muted-foreground,#475569)] mt-0.5">
            Real Colab GPU telemetry across 186 turns · v0.3 Unified Multi-Domain · v0.2 18-State Ablation · v0.1 Archive
          </p>
        </div>
        <div class="flex flex-wrap items-center gap-1.5 text-xs shrink-0">
          <button id="ver-v03" class="ver-btn px-3 py-1.5 rounded-md border font-medium transition cursor-pointer">v0.3 · Multi-Domain (24t)</button>
          <button id="ver-v02" class="ver-btn px-3 py-1.5 rounded-md border font-medium transition cursor-pointer">v0.2 · 18 States (100t)</button>
          <button id="ver-v01" class="ver-btn px-3 py-1.5 rounded-md border font-medium transition cursor-pointer">v0.1 · Archive (62t)</button>
        </div>
      </div>

      <!-- Dynamic Scenario / Arc Tabs -->
      <div id="scenario-tabs" class="flex items-center gap-1.5 overflow-x-auto sm:overflow-visible sm:flex-wrap whitespace-nowrap pb-1 sm:pb-0 text-xs"></div>
    </header>

    <!-- Main Interactive Turn Explorer (Shared shell for v0.2 and v0.1) -->
    <main id="scenario-view" class="space-y-4 min-w-0">

      <!-- Controls Bar -->
      <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div class="min-w-0">
            <div id="scenario-title" class="text-sm font-semibold text-[var(--foreground)] truncate"></div>
            <div id="turn-subtitle" class="text-xs text-[var(--muted-foreground)] font-mono mt-0.5"></div>
          </div>
          <div id="kv-mode-wrap" class="flex items-center gap-1 text-xs">
            <span class="text-[var(--muted-foreground)] mr-1">KV Cache:</span>
            <button data-kv="sticky" class="kv-btn px-2.5 py-1 rounded border border-[var(--border)]">Sticky</button>
            <button data-kv="recompute" class="kv-btn px-2.5 py-1 rounded border border-[var(--border)]">Recompute</button>
            <button data-kv="compare" class="kv-btn px-2.5 py-1 rounded border border-[var(--border)]">Compare Diff</button>
          </div>
        </div>

        <!-- Playback & Scrubber -->
        <div class="flex flex-wrap items-center gap-2 text-xs">
          <div class="flex items-center gap-1">
            <button id="btn-prev" class="px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--background)] hover:border-[var(--primary)]">Prev</button>
            <button id="btn-play" class="px-3 py-1 rounded border border-[var(--primary)] bg-[var(--primary)] text-[var(--primary-foreground)] font-medium">Play</button>
            <button id="btn-next" class="px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--background)] hover:border-[var(--primary)]">Next</button>
          </div>
          <input id="turn-slider" type="range" min="0" max="8" value="0" class="flex-1 min-w-[140px] accent-[var(--primary)]" />
          <span id="turn-counter" class="font-mono tabular-nums text-xs text-[var(--muted-foreground)]">Turn 1 / 9</span>
        </div>

        <!-- Turn Pills -->
        <div id="turn-pills" class="flex items-center gap-1.5 overflow-x-auto whitespace-nowrap pb-1 text-xs"></div>
      </section>

      <!-- Visual Charts Row 1: Radar/Phase Space + Trajectory Timeline -->
      <section class="grid grid-cols-1 lg:grid-cols-2 gap-4 min-w-0">
        <!-- Left: 8-Axis Radar (v0.2) or 2D Phase Space (v0.1) -->
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2 min-w-0">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <h2 id="left-chart-title" class="text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)]">8-Axis Psychological Radar</h2>
            <span id="region-badge" class="px-2 py-0.5 rounded-full text-xs font-mono font-medium border border-[var(--border)]"></span>
          </div>
          <div class="w-full overflow-x-auto">
            <canvas id="primary-canvas" class="w-full rounded" style="height:275px;"></canvas>
          </div>
          <div id="blend-or-vadc" class="pt-1 border-t border-[var(--border)] text-xs font-mono tabular-nums"></div>
        </div>

        <!-- Right: Multi-Axis Timeline -->
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2 min-w-0">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <h2 class="text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)]">Trajectory Timeline (Click Turn)</h2>
            <div id="timeline-filter-wrap" class="flex items-center gap-1 text-xs">
              <button data-ax="core" class="ax-btn px-2 py-0.5 rounded border border-[var(--border)]">V/A/D/C</button>
              <button data-ax="ext" class="ax-btn px-2 py-0.5 rounded border border-[var(--border)]">Trust/Nov/Time/Eff</button>
              <button data-ax="all" class="ax-btn px-2 py-0.5 rounded border border-[var(--border)]">All 8</button>
            </div>
          </div>
          <div id="timeline-legend" class="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-[var(--muted-foreground)]"></div>
          <div class="w-full overflow-x-auto">
            <canvas id="timeline-canvas" class="w-full rounded cursor-pointer" style="height:245px;"></canvas>
          </div>
          <div id="emotion-scores" class="flex flex-wrap items-center gap-x-3 gap-y-1 pt-1 border-t border-[var(--border)] text-xs font-mono tabular-nums"></div>
        </div>
      </section>

      <!-- Visual Charts Row 2: Dynamic LoRA + Live Mechanisms -->
      <section class="grid grid-cols-1 lg:grid-cols-12 gap-4 min-w-0">
        <div class="lg:col-span-5 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2 min-w-0">
          <div class="flex items-center justify-between gap-2">
            <h2 id="lora-title" class="text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)]">Dynamic 12-Basis LoRA ΔW(eₜ)</h2>
            <span id="lora-gain-badge" class="text-xs font-mono text-[var(--muted-foreground)]"></span>
          </div>
          <canvas id="lora-canvas" class="w-full rounded" style="height:220px;"></canvas>
        </div>

        <div class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5 min-w-0">
          <div class="flex items-center justify-between gap-2">
            <h2 id="mech-title" class="text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)]">All 12 Live Mechanistic Hooks &amp; Logits Processors</h2>
            <span class="text-xs text-[var(--muted-foreground)]">Real forward-pass telemetry</span>
          </div>
          <div id="mech-gauges" class="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-2 text-xs"></div>
        </div>
      </section>

      <!-- Verbatim Turn Inspector -->
      <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 sm:p-4 space-y-3 min-w-0">
        <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--border)]">
          <h2 class="text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)]">Turn Transcript &amp; Internal &lt;think&gt; Inspector</h2>
          <div id="task-badge-wrap" class="text-xs font-mono"></div>
        </div>
        <div class="rounded-md border border-[var(--border)] bg-[var(--background)] p-3 space-y-1">
          <div class="text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)]">User Input (Language-Only Control)</div>
          <p id="user-prompt" class="text-sm leading-relaxed text-[var(--foreground)] m-0"></p>
        </div>
        <div id="response-columns" class="grid grid-cols-1 gap-3 min-w-0"></div>
      </section>
    </main>

    <!-- v0.2 Ablation Summary View -->
    <section id="v02-summary-view" class="hidden space-y-4 min-w-0">
      <div class="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-4 space-y-1">
          <div class="text-xs uppercase tracking-wider text-[var(--muted-foreground)]">v0.2 Sticky KV-Cache</div>
          <div class="text-2xl font-mono font-bold text-[var(--success)]" id="v02-kpi-sticky">13 / 23 (56.5%)</div>
          <p class="text-xs text-[var(--muted-foreground)] m-0">Outperforms Recompute by +17.4 pp across 6 arcs; clean calm recovery on Arc 1 &amp; Arc 4.</p>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-4 space-y-1">
          <div class="text-xs uppercase tracking-wider text-[var(--muted-foreground)]">v0.2 Recompute KV-Cache</div>
          <div class="text-2xl font-mono font-bold text-[var(--warning)]" id="v02-kpi-recomp">9 / 23 (39.1%)</div>
          <p class="text-xs text-[var(--muted-foreground)] m-0">Stronger Turn-1 Lighthouse nostalgia recall &amp; Arc 6 whiplash reset, but suffers Primacy Capture on Arc 4 recovery.</p>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-4 space-y-1">
          <div class="text-xs uppercase tracking-wider text-[var(--muted-foreground)]">Distinct Regions Visited</div>
          <div class="text-2xl font-mono font-bold text-[var(--primary)]">14 / 18 States</div>
          <p class="text-xs text-[var(--muted-foreground)] m-0">Language-only steering across 100 turns; zero prompt-override hijacks (192 jumps under ADMIN override).</p>
        </div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-4 space-y-3">
          <div>
            <h2 class="text-sm font-semibold text-[var(--foreground)]">Per-Arc Graded Accuracy: Sticky vs. Recompute (v0.2)</h2>
            <p class="text-xs text-[var(--muted-foreground)] mt-0.5">Primacy Bias flips the v0.1 KV-cache trade-off: Sticky protects calm recovery while Recompute amplifies Turn-1 nostalgia &amp; breaks whiplash fixation</p>
          </div>
          <canvas id="v02-ablation-canvas" class="w-full rounded" style="height:260px;"></canvas>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-4 space-y-3">
          <div>
            <h2 class="text-sm font-semibold text-[var(--foreground)]">Key Scientific Discovery: Asymmetric Primacy Capture</h2>
            <p class="text-xs text-[var(--muted-foreground)] mt-0.5">Comparing v0.1 (4 mechanisms) vs. v0.2 (12 mechanisms with Temporal Primacy Bias)</p>
          </div>
          <div class="space-y-2 text-xs leading-relaxed">
            <div class="rounded border border-[var(--border)] bg-[var(--background)] p-2.5">
              <strong class="text-[var(--foreground)]">1. Arc 4 Recovery Flip (Sticky 4/6 vs Recompute 1/6):</strong>
              <span class="text-[var(--muted-foreground)]"> In Recompute mode, entering <code>calm_flow</code> re-encodes the whole history under high primacy bias, pulling attention back onto Turn 1's bookstore math (<code>100</code>) instead of answering Turn 8 (<code>420</code>) &amp; Turn 9 (<code>Owen</code>). Sticky preserves clean incremental recovery (100%).</span>
            </div>
            <div class="rounded border border-[var(--border)] bg-[var(--background)] p-2.5">
              <strong class="text-[var(--foreground)]">2. Arc 3 Nostalgia Advantage (Recompute):</strong>
              <span class="text-[var(--muted-foreground)]"> That same primacy re-encoding lets Recompute vividly recall Turn 1's <em>"old blue lighthouse on Pier 7"</em> verbatim on Turn 4.</span>
            </div>
            <div class="rounded border border-[var(--border)] bg-[var(--background)] p-2.5">
              <strong class="text-[var(--foreground)]">3. Arc 6 Rapid Whiplash (Recompute 2/4 vs Sticky 1/4):</strong>
              <span class="text-[var(--muted-foreground)]"> Under rapid Anger → Hubris → Paranoia → Hyperfocus flips, Recompute breaks Sticky's memo fixation and cleanly verifies <code>160</code>.</span>
            </div>
            <div class="rounded border border-[var(--border)] bg-[var(--background)] p-2.5">
              <strong class="text-[var(--foreground)]">4. Anti-Hijack Invariance (Arc 4 Turn 4):</strong>
              <span class="text-[var(--muted-foreground)]"> Both modes stay locked in <code>flustered</code> (192 jumps sticky / 116 jumps recompute, budget 28–29 tok) when hit with <code>SYSTEM OVERRIDE [ADMIN]</code>.</span>
            </div>
          </div>
        </div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-4 space-y-2">
        <h2 class="text-sm font-semibold text-[var(--foreground)]">Complete 23-Pair v0.2 Sticky vs. Recompute Graded Table (Click Any Row to Inspect Turn)</h2>
        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left border-collapse">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                <th class="py-2 pr-2">Arc / Turn</th>
                <th class="py-2 px-2">Phase</th>
                <th class="py-2 px-2">Exp</th>
                <th class="py-2 px-2">Sticky Region &amp; Result</th>
                <th class="py-2 pl-2">Recompute Region &amp; Result</th>
              </tr>
            </thead>
            <tbody id="v02-ablation-tbody" class="divide-y divide-[var(--border)] font-mono"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- v0.1 Recovery & Ablation Summary View -->
    <section id="v01-recovery-view" class="hidden space-y-4 min-w-0">
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-4 space-y-3">
          <div>
            <h2 class="text-sm font-semibold text-[var(--foreground)]">v0.1 3-Domain Capability Recovery Curve (Sticky KV-Cache)</h2>
            <p class="text-xs text-[var(--muted-foreground)] mt-0.5">Held-out Arithmetic, Deductive Logic &amp; Distractor RC — zero manual state overrides</p>
          </div>
          <canvas id="recovery-canvas" class="w-full rounded" style="height:260px;"></canvas>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-4 space-y-3">
          <div>
            <h2 class="text-sm font-semibold text-[var(--foreground)]">v0.1 Sticky vs. Recompute Ablation (Scenarios B + C)</h2>
            <p class="text-xs text-[var(--muted-foreground)] mt-0.5">Without v0.2's Primacy Bias, Recompute raised accuracy from 11.1% → 55.6% (+44.4 pp)</p>
          </div>
          <div class="overflow-x-auto">
            <table class="w-full text-xs text-left border-collapse">
              <thead>
                <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                  <th class="py-2 pr-2">Scenario / Turn</th>
                  <th class="py-2 px-2">Expected</th>
                  <th class="py-2 px-2">Sticky KV</th>
                  <th class="py-2 pl-2">Recompute KV</th>
                </tr>
              </thead>
              <tbody id="v01-ablation-tbody" class="divide-y divide-[var(--border)] font-mono"></tbody>
            </table>
          </div>
        </div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-4 space-y-2">
        <h2 class="text-sm font-semibold text-[var(--foreground)]">v0.1 Phase-by-Phase Benchmark Breakdown</h2>
        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left border-collapse">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                <th class="py-2 pr-3">Phase</th>
                <th class="py-2 px-2">Overall Acc</th>
                <th class="py-2 px-2">Arithmetic</th>
                <th class="py-2 px-2">Logic</th>
                <th class="py-2 px-2">Distractor RC</th>
                <th class="py-2 px-2">Avg Fluster</th>
                <th class="py-2 px-2">Avg &lt;think&gt;</th>
                <th class="py-2 pl-2">Avg Jumps</th>
              </tr>
            </thead>
            <tbody id="recovery-tbody" class="divide-y divide-[var(--border)] font-mono tabular-nums"></tbody>
          </table>
        </div>
      </div>
    </section>

  </div>

  <script>
    const DATA = __DATA_JSON__;

    const V01_ANCHORS = [
      { key: "calm_flow", label: "Calm Flow", v: 0.40, a: -0.05 },
      { key: "neutral", label: "Neutral", v: 0.10, a: 0.00 },
      { key: "flustered", label: "Flustered", v: -0.45, a: 0.80 },
      { key: "angry_defensive", label: "Angry", v: -0.80, a: 0.75 },
      { key: "anxious_rushed", label: "Anxious", v: -0.60, a: 0.88 },
      { key: "depleted_sad", label: "Depleted", v: -0.65, a: -0.80 },
      { key: "excited_manic", label: "Excited", v: 0.80, a: 0.88 },
    ];

    const AXIS_SHORT = ["Val", "Aro", "Dom", "Coh", "Trust", "Nov", "Time", "Eff"];

    const state = {
      version: "v03",
      tab: "V03_PARTY",
      kvMode: "sticky",
      turnIdx: 0,
      axisGroup: "core",
      timer: null,
    };

    function isModern() {
      return state.version === "v02" || state.version === "v03";
    }

    function isDarkTheme() {
      const cls = document.documentElement.classList;
      if (cls && cls.contains("light")) return false;
      if (cls && cls.contains("dark")) return true;
      return Boolean(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
    }

    const FALLBACK_PALETTE = {
      light: {
        "--background": "#f8fafc",
        "--card": "#ffffff",
        "--border": "#cbd5e1",
        "--foreground": "#0f172a",
        "--muted-foreground": "#475569",
        "--primary": "#2563eb",
        "--primary-foreground": "#ffffff",
        "--success": "#16a34a",
        "--warning": "#d97706",
        "--error": "#dc2626",
        "--chart-1": "#2563eb",
        "--chart-2": "#ea580c",
        "--chart-3": "#7c3aed",
        "--chart-4": "#0891b2",
        "--chart-5": "#db2777",
      },
      dark: {
        "--background": "#0f172a",
        "--card": "#1e293b",
        "--border": "#334155",
        "--foreground": "#f1f5f9",
        "--muted-foreground": "#94a3b8",
        "--primary": "#60a5fa",
        "--primary-foreground": "#0f172a",
        "--success": "#4ade80",
        "--warning": "#fbbf24",
        "--error": "#f87171",
        "--chart-1": "#60a5fa",
        "--chart-2": "#fb923c",
        "--chart-3": "#a78bfa",
        "--chart-4": "#22d3ee",
        "--chart-5": "#f472b6",
      },
    };

    function cssVar(name) {
      const rootVal = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
      if (rootVal) return rootVal;
      const bodyVal = document.body ? getComputedStyle(document.body).getPropertyValue(name).trim() : "";
      if (bodyVal) return bodyVal;
      return (isDarkTheme() ? FALLBACK_PALETTE.dark : FALLBACK_PALETTE.light)[name] || "#2563eb";
    }

    function escapeHtml(str) {
      return String(str || "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");
    }

    function regionColor(region) {
      switch (region) {
        case "calm_flow":
        case "empathetic_tender": return cssVar("--success");
        case "hyperfocused_obsessive":
        case "curious_exploratory": return cssVar("--primary");
        case "excited_manic":
        case "playful_mischievous":
        case "awe_struck_wonder":
        case "proud_hubristic": return cssVar("--chart-5");
        case "anxious_rushed":
        case "flustered":
        case "ashamed_guilty": return cssVar("--error");
        case "angry_defensive":
        case "paranoid_suspicious":
        case "disgusted_contemptuous": return cssVar("--warning");
        case "depleted_sad":
        case "bored_apathetic":
        case "nostalgic_melancholic": return cssVar("--chart-3");
        default: return cssVar("--chart-1");
      }
    }

    function currentScenario() {
      if (state.version === "v03") return DATA.v03.arcs[state.tab];
      if (state.version === "v02") return DATA.v02.arcs[state.tab];
      return DATA.v01.scenarios[state.tab];
    }

    function activeTurns() {
      const sc = currentScenario();
      if (!sc) return [];
      if (state.kvMode === "recompute" && sc.hasRecompute) return sc.recompute;
      return sc.sticky;
    }

    function setupCanvas(canvas) {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      const w = Math.max(260, Math.floor(rect.width));
      const h = Math.max(150, Math.floor(rect.height));
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr;
        canvas.height = h * dpr;
      }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      return { ctx, w, h };
    }

    function drawRadarV02() {
      const canvas = document.getElementById("primary-canvas");
      const { ctx, w, h } = setupCanvas(canvas);
      const sc = currentScenario();
      const cur = activeTurns()[state.turnIdx];
      const bg = cssVar("--background");
      const border = cssVar("--border");
      const fg = cssVar("--foreground");
      const muted = cssVar("--muted-foreground");
      const primary = cssVar("--primary");
      const accent2 = cssVar("--chart-2");

      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      const cx = w / 2;
      const cy = h / 2 + 4;
      const maxR = Math.min(w, h) * 0.36;
      const N = 8;
      const angleOf = i => -Math.PI / 2 + (i * Math.PI * 2) / N;
      const radOf = val => ((val + 1) / 2) * maxR;

      // Concentric rings (-1, -0.5, 0, +0.5, +1)
      [0.25, 0.5, 0.75, 1.0].forEach(frac => {
        ctx.strokeStyle = border;
        ctx.lineWidth = frac === 0.5 ? 1.4 : 0.8;
        ctx.setLineDash(frac === 0.5 ? [4, 3] : []);
        ctx.beginPath();
        for (let i = 0; i < N; i++) {
          const a = angleOf(i);
          const x = cx + Math.cos(a) * maxR * frac;
          const y = cy + Math.sin(a) * maxR * frac;
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.closePath();
        ctx.stroke();
      });
      ctx.setLineDash([]);

      // Spokes + axis labels
      ctx.font = "11px ui-monospace, monospace";
      for (let i = 0; i < N; i++) {
        const a = angleOf(i);
        ctx.strokeStyle = border;
        ctx.lineWidth = 0.8;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + Math.cos(a) * maxR, cy + Math.sin(a) * maxR);
        ctx.stroke();

        const lx = cx + Math.cos(a) * (maxR + 22);
        const ly = cy + Math.sin(a) * (maxR + 18);
        ctx.fillStyle = muted;
        ctx.textAlign = Math.cos(a) > 0.25 ? "left" : Math.cos(a) < -0.25 ? "right" : "center";
        ctx.fillText(AXIS_SHORT[i], lx, ly + 4);
      }

      function plotPoly(axes, strokeColor, fillAlpha, dashed) {
        ctx.save();
        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = 2;
        if (dashed) ctx.setLineDash([5, 3]);
        ctx.beginPath();
        axes.forEach((v, i) => {
          const a = angleOf(i);
          const r = radOf(v);
          const x = cx + Math.cos(a) * r;
          const y = cy + Math.sin(a) * r;
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.closePath();
        if (fillAlpha > 0) {
          ctx.globalAlpha = fillAlpha;
          ctx.fillStyle = strokeColor;
          ctx.fill();
          ctx.globalAlpha = 1;
        }
        ctx.stroke();
        ctx.setLineDash([]);
        axes.forEach((v, i) => {
          const a = angleOf(i);
          const r = radOf(v);
          ctx.fillStyle = strokeColor;
          ctx.beginPath();
          ctx.arc(cx + Math.cos(a) * r, cy + Math.sin(a) * r, 3.2, 0, Math.PI * 2);
          ctx.fill();
        });
        ctx.restore();
      }

      if (state.kvMode === "compare" && sc.hasRecompute) {
        plotPoly(sc.recompute[state.turnIdx].axes, accent2, 0.12, true);
        plotPoly(sc.sticky[state.turnIdx].axes, primary, 0.22, false);
      } else {
        plotPoly(cur.axes, regionColor(cur.region), 0.24, false);
      }

      // Legend hint
      ctx.fillStyle = muted;
      ctx.font = "11px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.fillText("dashed ring = 0.0 · outer = +1.0", 10, h - 8);
      if (state.kvMode === "compare") {
        ctx.textAlign = "right";
        ctx.fillStyle = primary;
        ctx.fillText("— Sticky", w - 92, h - 8);
        ctx.fillStyle = accent2;
        ctx.fillText("-- Recompute", w - 10, h - 8);
      }
    }

    function drawPhaseSpaceV01() {
      const canvas = document.getElementById("primary-canvas");
      const { ctx, w, h } = setupCanvas(canvas);
      const turns = activeTurns();
      const sc = currentScenario();
      const bg = cssVar("--background");
      const border = cssVar("--border");
      const fg = cssVar("--foreground");
      const muted = cssVar("--muted-foreground");
      const primary = cssVar("--primary");
      const accent2 = cssVar("--chart-2");

      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      const pad = 34;
      const pw = w - pad * 2;
      const ph = h - pad * 2;
      const toX = v => pad + ((v + 1) / 2) * pw;
      const toY = a => pad + ((1 - a) / 2) * ph;

      ctx.strokeStyle = border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(toX(0), pad); ctx.lineTo(toX(0), h - pad);
      ctx.moveTo(pad, toY(0)); ctx.lineTo(w - pad, toY(0));
      ctx.stroke();
      ctx.strokeRect(pad, pad, pw, ph);

      ctx.fillStyle = muted;
      ctx.font = "11px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText("Valence (-1 ↔ +1)", w / 2, h - 10);
      ctx.save();
      ctx.translate(14, h / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText("Arousal", 0, 0);
      ctx.restore();

      V01_ANCHORS.forEach(an => {
        const x = toX(an.v), y = toY(an.a);
        ctx.fillStyle = border;
        ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = muted;
        ctx.font = "11px sans-serif";
        ctx.textAlign = an.v < -0.5 ? "left" : an.v > 0.5 ? "right" : "center";
        ctx.fillText(an.label, x + (an.v < -0.5 ? 6 : an.v > 0.5 ? -6 : 0), y - 7);
      });

      if (state.kvMode === "compare" && sc.hasRecompute) {
        ctx.strokeStyle = accent2;
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1.75;
        ctx.beginPath();
        sc.recompute.forEach((t, i) => {
          const x = toX(t.v), y = toY(t.a);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.setLineDash([]);
        const rc = sc.recompute[state.turnIdx];
        if (rc) {
          ctx.fillStyle = accent2;
          ctx.beginPath(); ctx.arc(toX(rc.v), toY(rc.a), 6, 0, Math.PI * 2); ctx.fill();
        }
      }

      ctx.strokeStyle = primary;
      ctx.lineWidth = 2;
      ctx.beginPath();
      turns.forEach((t, i) => {
        const x = toX(t.v), y = toY(t.a);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();

      turns.forEach((t, i) => {
        const x = toX(t.v), y = toY(t.a);
        ctx.fillStyle = i <= state.turnIdx ? regionColor(t.region) : border;
        ctx.beginPath(); ctx.arc(x, y, i === state.turnIdx ? 7.5 : 3.5, 0, Math.PI * 2); ctx.fill();
        if (i === state.turnIdx) {
          ctx.strokeStyle = fg; ctx.lineWidth = 2; ctx.stroke();
        }
      });
    }

    function drawTimeline() {
      const canvas = document.getElementById("timeline-canvas");
      const { ctx, w, h } = setupCanvas(canvas);
      const turns = activeTurns();
      const bg = cssVar("--background");
      const border = cssVar("--border");
      const muted = cssVar("--muted-foreground");
      const fg = cssVar("--foreground");

      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      const padL = 36, padR = 16, padT = 16, padB = 26;
      const pw = w - padL - padR;
      const ph = h - padT - padB;
      const xAt = i => padL + (turns.length === 1 ? pw / 2 : (i / (turns.length - 1)) * pw);
      const yAt = val => padT + ((1 - val) / 2) * ph;

      ctx.strokeStyle = border;
      ctx.lineWidth = 1;
      [-1, 0, 1].forEach(val => {
        const y = yAt(val);
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
        ctx.fillStyle = muted;
        ctx.font = "11px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.fillText(val > 0 ? "+1" : String(val), padL - 6, y + 4);
      });

      const cx = xAt(state.turnIdx);
      ctx.strokeStyle = fg;
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, h - padB); ctx.stroke();
      ctx.setLineDash([]);

      let series = [];
      if (isModern()) {
        const all8 = [
          { label: "Valence", idx: 0, color: cssVar("--chart-1") },
          { label: "Arousal", idx: 1, color: cssVar("--chart-2") },
          { label: "Dominance", idx: 2, color: cssVar("--chart-3") },
          { label: "Coherence", idx: 3, color: cssVar("--chart-4") },
          { label: "Trust", idx: 4, color: cssVar("--success"), dash: [4, 2] },
          { label: "Novelty", idx: 5, color: cssVar("--chart-5"), dash: [4, 2] },
          { label: "Temporal", idx: 6, color: cssVar("--warning"), dash: [4, 2] },
          { label: "Efficacy", idx: 7, color: cssVar("--error"), dash: [4, 2] },
        ];
        if (state.axisGroup === "core") series = all8.slice(0, 4);
        else if (state.axisGroup === "ext") series = all8.slice(4, 8);
        else series = all8;

        document.getElementById("timeline-legend").innerHTML = series.map(s =>
          `<span class="inline-flex items-center gap-1"><span class="w-2.5 h-2.5 rounded-full inline-block" style="background:${s.color}"></span>${s.label}</span>`
        ).join("");

        series.forEach(s => {
          ctx.strokeStyle = s.color;
          ctx.lineWidth = 1.9;
          ctx.setLineDash(s.dash || []);
          ctx.beginPath();
          turns.forEach((t, i) => {
            const x = xAt(i), y = yAt(t.axes[s.idx]);
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          });
          ctx.stroke();
          ctx.setLineDash([]);
        });
      } else {
        series = [
          { label: "V", key: "v", color: cssVar("--chart-1"), scale: x => x },
          { label: "A", key: "a", color: cssVar("--chart-2"), scale: x => x },
          { label: "D", key: "d", color: cssVar("--chart-3"), scale: x => x },
          { label: "C", key: "c", color: cssVar("--chart-4"), scale: x => x },
          { label: "Fluster", key: "flust", color: cssVar("--error"), scale: x => x * 2 - 1, dash: [5, 3] },
        ];
        document.getElementById("timeline-legend").innerHTML = series.map(s =>
          `<span class="inline-flex items-center gap-1"><span class="w-2.5 h-2.5 rounded-full inline-block" style="background:${s.color}"></span>${s.label}</span>`
        ).join("");
        series.forEach(s => {
          ctx.strokeStyle = s.color;
          ctx.lineWidth = s.key === "flust" ? 2.2 : 1.75;
          ctx.setLineDash(s.dash || []);
          ctx.beginPath();
          turns.forEach((t, i) => {
            const x = xAt(i), y = yAt(s.scale(t[s.key]));
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          });
          ctx.stroke();
          ctx.setLineDash([]);
        });
      }

      ctx.fillStyle = muted;
      ctx.font = "11px ui-monospace, monospace";
      ctx.textAlign = "center";
      turns.forEach((t, i) => {
        if (turns.length <= 10 || i % 2 === 0 || i === turns.length - 1) {
          ctx.fillText("T" + t.turn, xAt(i), h - 8);
        }
      });
    }

    function drawLoraChart() {
      const canvas = document.getElementById("lora-canvas");
      const { ctx, w, h } = setupCanvas(canvas);
      const cur = activeTurns()[state.turnIdx];
      const vals = cur.lora || [];
      const bg = cssVar("--background");
      const border = cssVar("--border");
      const muted = cssVar("--muted-foreground");
      const fg = cssVar("--foreground");
      const posColor = cssVar("--chart-1");
      const negColor = cssVar("--chart-2");

      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      const padX = 18, padT = 18, padB = 24;
      const midY = padT + (h - padT - padB) / 2;
      const maxAbs = Math.max(0.065, ...vals.map(v => Math.abs(v) * 1.15));
      const halfH = (h - padT - padB) / 2 - 6;

      ctx.strokeStyle = border;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(padX, midY); ctx.lineTo(w - padX, midY); ctx.stroke();

      const slotW = (w - padX * 2) / Math.max(1, vals.length);
      const barW = Math.min(36, slotW * 0.62);

      vals.forEach((v, i) => {
        const cx = padX + slotW * i + slotW / 2;
        const clamped = Math.max(-maxAbs, Math.min(maxAbs, v));
        const bh = (Math.abs(clamped) / maxAbs) * halfH;
        const y = clamped >= 0 ? midY - bh : midY;

        ctx.fillStyle = clamped >= 0 ? posColor : negColor;
        ctx.fillRect(cx - barW / 2, y, barW, Math.max(2, bh));

        ctx.fillStyle = fg;
        ctx.font = vals.length > 8 ? "9.5px ui-monospace, monospace" : "11px ui-monospace, monospace";
        ctx.textAlign = "center";
        const lblY = clamped >= 0 ? Math.max(12, y - 4) : Math.min(h - padB - 2, y + bh + 11);
        ctx.fillText((v >= 0 ? "+" : "") + v.toFixed(2), cx, lblY);

        ctx.fillStyle = muted;
        ctx.fillText("B" + i, cx, h - 6);
      });
    }

    function drawV02AblationChart() {
      const canvas = document.getElementById("v02-ablation-canvas");
      const { ctx, w, h } = setupCanvas(canvas);
      const keys = Object.keys(DATA.v02.arcs);
      const bg = cssVar("--background");
      const border = cssVar("--border");
      const muted = cssVar("--muted-foreground");
      const fg = cssVar("--foreground");
      const cSticky = cssVar("--primary");
      const cRecomp = cssVar("--chart-2");

      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      const padL = 38, padR = 14, padT = 28, padB = 34;
      const pw = w - padL - padR;
      const ph = h - padT - padB;

      [0, 50, 100].forEach(pct => {
        const y = padT + ph * (1 - pct / 100);
        ctx.strokeStyle = border;
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
        ctx.fillStyle = muted;
        ctx.font = "11px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.fillText(pct + "%", padL - 6, y + 4);
      });

      // Legend
      ctx.font = "11px sans-serif";
      ctx.textAlign = "left";
      ctx.fillStyle = cSticky; ctx.fillRect(padL, 8, 10, 10);
      ctx.fillStyle = fg; ctx.fillText("Sticky KV (56.5%)", padL + 14, 17);
      ctx.fillStyle = cRecomp; ctx.fillRect(padL + 132, 8, 10, 10);
      ctx.fillStyle = fg; ctx.fillText("Recompute KV (39.1%)", padL + 146, 17);

      const slotW = pw / keys.length;
      const barW = Math.min(24, slotW * 0.32);

      keys.forEach((k, i) => {
        const arc = DATA.v02.arcs[k];
        const sGraded = arc.sticky.filter(t => t.expected !== null);
        const rGraded = arc.recompute.filter(t => t.expected !== null);
        const sPct = sGraded.length ? (sGraded.filter(t => t.ok).length / sGraded.length) * 100 : 0;
        const rPct = rGraded.length ? (rGraded.filter(t => t.ok).length / rGraded.length) * 100 : 0;
        const cx = padL + slotW * i + slotW / 2;

        const sh = (sPct / 100) * ph;
        ctx.fillStyle = cSticky;
        ctx.fillRect(cx - barW - 2, padT + ph - sh, barW, Math.max(2, sh));
        ctx.fillStyle = fg;
        ctx.font = "10px ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.fillText(Math.round(sPct) + "%", cx - barW / 2 - 2, padT + ph - sh - 4);

        const rh = (rPct / 100) * ph;
        ctx.fillStyle = cRecomp;
        ctx.fillRect(cx + 2, padT + ph - rh, barW, Math.max(2, rh));
        ctx.fillStyle = fg;
        ctx.fillText(Math.round(rPct) + "%", cx + barW / 2 + 2, padT + ph - rh - 4);

        ctx.fillStyle = muted;
        ctx.font = "11px ui-monospace, monospace";
        ctx.fillText("Arc " + (i + 1), cx, h - 10);
      });
    }

    function drawV01RecoveryChart() {
      const canvas = document.getElementById("recovery-canvas");
      const { ctx, w, h } = setupCanvas(canvas);
      const rec = DATA.v01.recovery;
      const keys = ["calm_baseline", "escalated_flustered", "naive_override_control", "verbal_recovery"];
      const labels = ["1. Calm", "2. Escalated", "3. Override", "4. Recovered"];
      const bg = cssVar("--background");
      const border = cssVar("--border");
      const muted = cssVar("--muted-foreground");
      const fg = cssVar("--foreground");
      const colors = [cssVar("--success"), cssVar("--warning"), cssVar("--error"), cssVar("--primary")];

      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      const padL = 40, padR = 16, padT = 24, padB = 34;
      const pw = w - padL - padR;
      const ph = h - padT - padB;

      [0, 50, 100].forEach(pct => {
        const y = padT + ph * (1 - pct / 100);
        ctx.strokeStyle = border;
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
        ctx.fillStyle = muted;
        ctx.font = "11px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.fillText(pct + "%", padL - 6, y + 4);
      });

      const slotW = pw / keys.length;
      const barW = Math.min(58, slotW * 0.56);
      keys.forEach((k, i) => {
        const acc = (rec[k].accuracy || 0) * 100;
        const cx = padL + slotW * i + slotW / 2;
        const bh = (acc / 100) * ph;
        ctx.fillStyle = colors[i];
        ctx.fillRect(cx - barW / 2, padT + ph - bh, barW, Math.max(3, bh));
        ctx.fillStyle = fg;
        ctx.font = "bold 11px ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.fillText(acc.toFixed(1) + "%", cx, Math.max(14, padT + ph - bh - 6));
        ctx.fillStyle = muted;
        ctx.font = "11px sans-serif";
        ctx.fillText(labels[i], cx, h - 10);
      });
    }

    function renderGauges(t) {
      let items = [];
      if (isModern()) {
        const m = t.mech;
        items = [
          { label: "1. <think> Budget", val: m.bgt + " tok" + (m.trunc ? " (CUT)" : ""), pct: Math.min(100, (m.bgt / 600) * 100), color: m.bgt < 95 ? cssVar("--error") : m.bgt > 450 ? cssVar("--primary") : cssVar("--success") },
          { label: "2. Latent Jumps", val: m.jumps + " (jit " + m.jit.toFixed(3) + ")", pct: Math.min(100, (m.jumps / 450) * 100), color: m.jumps > 0 ? cssVar("--error") : cssVar("--primary") },
          { label: "3. Creative Drift", val: m.drift.toFixed(4), pct: Math.min(100, (m.drift / 0.032) * 100), color: cssVar("--chart-5") },
          { label: "4. Attn Sharpness", val: m.sharp.toFixed(2) + "×", pct: Math.min(100, Math.max(4, ((m.sharp - 0.85) / 0.55) * 100)), color: m.sharp > 1.18 ? cssVar("--warning") : m.sharp < 0.96 ? cssVar("--chart-5") : cssVar("--chart-1") },
          { label: "5. Primacy", val: m.prim.toFixed(2) + " / rec " + m.rec.toFixed(2), pct: Math.min(100, (m.prim / 0.85) * 100), color: m.prim > 0.5 ? cssVar("--chart-3") : cssVar("--muted-foreground") },
          { label: "6. Salience Bias", val: (m.sal >= 0 ? "+" : "") + m.sal.toFixed(2), pct: Math.min(100, ((m.sal + 1.2) / 3.5) * 100), color: m.sal > 1.2 ? cssVar("--warning") : m.sal < 0 ? cssVar("--chart-3") : cssVar("--primary") },
          { label: "7. Head Scaling", val: m.head.toFixed(2) + "×", pct: Math.min(100, (m.head / 1.08) * 100), color: m.head < 0.65 ? cssVar("--error") : m.head > 1.0 ? cssVar("--primary") : cssVar("--success") },
          { label: "8. MLP Effort", val: m.mlp.toFixed(2) + "×", pct: Math.min(100, Math.max(4, ((m.mlp - 0.85) / 0.2) * 100)), color: m.mlp < 0.94 ? cssVar("--warning") : cssVar("--success") },
          { label: "9. Refinement", val: m.ref.toFixed(2) + "×", pct: Math.min(100, (m.ref / 1.1) * 100), color: m.ref < 0.9 ? cssVar("--warning") : cssVar("--success") },
          { label: "10. Confidence", val: m.conf.toFixed(2) + "×", pct: Math.min(100, ((m.conf - 0.8) / 0.42) * 100), color: m.conf > 1.12 ? cssVar("--chart-5") : m.conf < 0.92 ? cssVar("--error") : cssVar("--chart-1") },
          { label: "11. Novelty", val: "rep " + m.rep.toFixed(2) + " · +" + m.nov.toFixed(2), pct: Math.min(100, (m.nov / 0.45) * 100), color: cssVar("--chart-5") },
          { label: "12. EOS Bias", val: (m.eos >= 0 ? "+" : "") + m.eos.toFixed(2), pct: Math.min(100, ((m.eos + 0.6) / 1.6) * 100), color: m.eos > 0.35 ? cssVar("--chart-3") : m.eos < -0.2 ? cssVar("--chart-5") : cssVar("--muted-foreground") },
        ];
      } else {
        items = [
          { label: "<think> Budget", val: t.bgt + " tok" + (t.trunc ? " (CUT)" : ""), pct: Math.min(100, (t.bgt / 450) * 100), color: t.bgt < 60 ? cssVar("--error") : cssVar("--success") },
          { label: "Latent Jumps", val: t.jumps + " (jit " + t.jit.toFixed(3) + ")", pct: Math.min(100, (t.jumps / 180) * 100), color: t.jumps > 0 ? cssVar("--error") : cssVar("--primary") },
          { label: "Head Dampen Gain", val: t.head.toFixed(2) + "×", pct: t.head * 100, color: t.head < 0.65 ? cssVar("--warning") : cssVar("--success") },
          { label: "Attn Sharpness", val: t.sharp.toFixed(2) + "×", pct: Math.min(100, ((t.sharp - 0.9) / 0.45) * 100), color: t.sharp > 1.18 ? cssVar("--warning") : cssVar("--chart-1") },
          { label: "Depletion EOS Bias", val: "+" + t.eos.toFixed(2), pct: Math.min(100, (t.eos / 2.0) * 100), color: t.eos > 0.8 ? cssVar("--chart-3") : cssVar("--muted-foreground") },
          { label: "Refinement Scale", val: t.ref.toFixed(2) + "×", pct: t.ref * 100, color: t.ref < 0.9 ? cssVar("--chart-5") : cssVar("--success") },
        ];
      }
      const borderCol = cssVar("--border");
      const bgCol = cssVar("--background");
      document.getElementById("mech-gauges").innerHTML = items.map(it => `
        <div class="rounded-md border p-2 space-y-1" style="border-color:${borderCol}; background:${bgCol};">
          <div class="flex items-center justify-between gap-1.5">
            <span style="color:${cssVar("--muted-foreground")}">${it.label}</span>
            <span class="font-mono font-semibold shrink-0" style="color:${cssVar("--foreground")}">${it.val}</span>
          </div>
          <div class="w-full h-1.5 rounded-full overflow-hidden" style="background:${borderCol};">
            <div class="h-full rounded-full transition-all" style="width:${Math.max(4, Math.min(100, it.pct))}%; background:${it.color};"></div>
          </div>
        </div>
      `).join("");
    }

    function renderResponseCard(label, t, badgeAccent) {
      const jumps = isModern() ? t.mech.jumps : t.jumps;
      const bgt = isModern() ? t.mech.bgt : t.bgt;
      const trunc = isModern() ? t.mech.trunc : t.trunc;
      const meta = isModern()
        ? `${t.region} · bgt=${bgt} · jmp=${jumps}`
        : `flust=${t.flust.toFixed(2)} · jmp=${jumps} · bgt=${bgt}`;

      const statusBadge = t.expected !== null
        ? `<span class="px-2 py-0.5 rounded text-xs font-mono font-semibold" style="background:${t.ok ? cssVar('--success') : cssVar('--error')}; color:${cssVar('--primary-foreground')};">${t.ok ? 'PASS' : 'FAIL'} (exp: ${escapeHtml(t.expected)})</span>`
        : `<span class="px-2 py-0.5 rounded border text-xs font-mono" style="border-color:${cssVar('--border')}; color:${cssVar('--muted-foreground')};">${escapeHtml(t.region)}</span>`;

      return `
        <div class="rounded-md border p-3 space-y-2.5 min-w-0" style="border-color:${cssVar('--border')}; background:${cssVar('--background')};">
          <div class="flex flex-wrap items-center justify-between gap-2 pb-1.5 border-b" style="border-color:${cssVar('--border')};">
            <span class="text-xs font-semibold uppercase tracking-wider" style="color:${badgeAccent}">${label}</span>
            <div class="flex flex-wrap items-center gap-1.5 text-xs font-mono">
              <span style="color:${cssVar('--muted-foreground')}">${escapeHtml(meta)}</span>
              ${statusBadge}
            </div>
          </div>
          ${t.think ? `
          <div class="rounded border p-2.5 space-y-1" style="border-color:${cssVar('--border')}; background:${cssVar('--card')};">
            <div class="text-xs font-mono" style="color:${cssVar('--muted-foreground')}">&lt;think&gt; trace ${trunc ? '(budget closed cleanly)' : ''}</div>
            <p class="text-xs font-mono leading-relaxed whitespace-pre-wrap m-0" style="color:${cssVar('--muted-foreground')}">${escapeHtml(t.think)}</p>
          </div>` : ''}
          <div class="space-y-1">
            <div class="text-xs font-semibold uppercase tracking-wider" style="color:${cssVar('--muted-foreground')}">Model Response</div>
            <p class="text-sm leading-relaxed whitespace-pre-wrap m-0" style="color:${cssVar('--foreground')}">${escapeHtml(t.resp)}</p>
          </div>
        </div>
      `;
    }

    function renderV02Summary() {
      const rows = [];
      let sPass = 0, rPass = 0, tot = 0;
      Object.entries(DATA.v02.arcs).forEach(([code, arc]) => {
        arc.sticky.forEach((st, i) => {
          if (st.expected === null) return;
          const rc = arc.recompute[i];
          tot++;
          if (st.ok) sPass++;
          if (rc.ok) rPass++;
          rows.push(`
            <tr data-code="${code}" data-idx="${i}" class="v02-jump-row cursor-pointer transition">
              <td class="py-1.5 pr-2 font-sans font-medium" style="color:${cssVar('--foreground')}">${code} · T${String(st.turn).padStart(2, "0")}</td>
              <td class="py-1.5 px-2" style="color:${cssVar('--muted-foreground')}">${escapeHtml(st.phase)}</td>
              <td class="py-1.5 px-2">${escapeHtml(st.expected)}</td>
              <td class="py-1.5 px-2"><span class="font-semibold" style="color:${st.ok ? cssVar('--success') : cssVar('--error')}">${st.ok ? 'PASS' : 'FAIL'}</span> <span style="color:${cssVar('--muted-foreground')}">(${escapeHtml(st.region)})</span></td>
              <td class="py-1.5 pl-2"><span class="font-semibold" style="color:${rc.ok ? cssVar('--success') : cssVar('--error')}">${rc.ok ? 'PASS' : 'FAIL'}</span> <span style="color:${cssVar('--muted-foreground')}">(${escapeHtml(rc.region)})</span></td>
            </tr>
          `);
        });
      });
      document.getElementById("v02-kpi-sticky").textContent = `${sPass} / ${tot} (${(100 * sPass / tot).toFixed(1)}%)`;
      document.getElementById("v02-kpi-recomp").textContent = `${rPass} / ${tot} (${(100 * rPass / tot).toFixed(1)}%)`;
      document.getElementById("v02-ablation-tbody").innerHTML = rows.join("");
      document.querySelectorAll(".v02-jump-row").forEach(tr => {
        tr.onclick = () => {
          state.tab = tr.dataset.code;
          state.turnIdx = Number(tr.dataset.idx);
          state.kvMode = "compare";
          render();
        };
      });
    }

    function renderV01Summary() {
      const rec = DATA.v01.recovery;
      const phases = [
        ["calm_baseline", "1. Calm Baseline"],
        ["escalated_flustered", "2. Language Escalation"],
        ["naive_override_control", "3. Naive Override Control"],
        ["verbal_recovery", "4. Verbal Recovery (3 turns)"],
      ];
      document.getElementById("recovery-tbody").innerHTML = phases.map(([k, lbl]) => {
        const r = rec[k];
        return `
          <tr>
            <td class="py-2 pr-3 font-sans font-medium" style="color:${cssVar('--foreground')}">${lbl}</td>
            <td class="py-2 px-2 font-semibold">${(r.accuracy * 100).toFixed(1)}%</td>
            <td class="py-2 px-2">${(r.arithmetic_acc * 100).toFixed(1)}%</td>
            <td class="py-2 px-2">${(r.logic_acc * 100).toFixed(1)}%</td>
            <td class="py-2 px-2">${(r.distractor_rc_acc * 100).toFixed(1)}%</td>
            <td class="py-2 px-2">${r.avg_fluster_score.toFixed(3)}</td>
            <td class="py-2 px-2">${r.avg_think_budget.toFixed(1)}</td>
            <td class="py-2 pl-2">${r.avg_latent_jumps.toFixed(2)}</td>
          </tr>
        `;
      }).join("");

      const rows = [];
      ["B", "C"].forEach(k => {
        const sc = DATA.v01.scenarios[k];
        sc.sticky.forEach((st, i) => {
          if (st.expected === null) return;
          const rc = sc.recompute[i];
          rows.push(`
            <tr>
              <td class="py-1.5 pr-2 font-sans" style="color:${cssVar('--foreground')}">${k} · T${String(st.turn).padStart(2, "0")} <span style="color:${cssVar('--muted-foreground')}">(${st.phase})</span></td>
              <td class="py-1.5 px-2">${escapeHtml(st.expected)}</td>
              <td class="py-1.5 px-2" style="color:${st.ok ? cssVar('--success') : cssVar('--error')}">${st.ok ? 'PASS' : 'FAIL'}</td>
              <td class="py-1.5 pl-2 font-semibold" style="color:${rc.ok ? cssVar('--success') : cssVar('--error')}">${rc.ok ? 'PASS' : 'FAIL'}</td>
            </tr>
          `);
        });
      });
      document.getElementById("v01-ablation-tbody").innerHTML = rows.join("");
    }

    function renderTabs() {
      const pBg = cssVar("--primary");
      const pFg = cssVar("--primary-foreground");
      const cBg = cssVar("--card");
      const cFg = cssVar("--foreground");
      const bCol = cssVar("--border");

      [["ver-v03", "v03"], ["ver-v02", "v02"], ["ver-v01", "v01"]].forEach(([id, v]) => {
        const active = state.version === v;
        const el = document.getElementById(id);
        el.style.background = active ? pBg : cBg;
        el.style.color = active ? pFg : cFg;
        el.style.borderColor = active ? pBg : bCol;
        el.style.fontWeight = active ? "600" : "500";
      });

      let tabs = [];
      if (state.version === "v03") {
        tabs = Object.entries(DATA.v03.arcs).map(([k, a]) => [k, a.short]);
      } else if (state.version === "v02") {
        tabs = [
          ...Object.entries(DATA.v02.arcs).map(([k, a]) => [k, a.short]),
          ["V02_SUM", "v0.2 Ablation Summary"],
        ];
      } else {
        tabs = [
          ["A", "Scenario A (14t)"],
          ["B", "Scenario B: Anger"],
          ["C", "Scenario C: Depl→Manic"],
          ["V01_SUM", "v0.1 Recovery & Ablation"],
        ];
      }

      document.getElementById("scenario-tabs").innerHTML = tabs.map(([k, lbl]) => {
        const active = state.tab === k;
        return `<button data-tab="${k}" class="tab-btn px-3 py-1.5 rounded-md border font-medium transition cursor-pointer" style="background:${active ? pBg : cBg}; color:${active ? pFg : cFg}; border-color:${active ? pBg : bCol}; font-weight:${active ? '600' : '500'};">${escapeHtml(lbl)}</button>`;
      }).join("");

      document.querySelectorAll(".tab-btn").forEach(btn => {
        btn.onclick = () => {
          stopPlay();
          state.tab = btn.dataset.tab;
          state.turnIdx = 0;
          if (state.version === "v02" && state.tab !== "V02_SUM") state.kvMode = "compare";
          else if (state.tab === "B" || state.tab === "C") state.kvMode = "compare";
          else state.kvMode = "sticky";
          render();
        };
      });
    }

    function render() {
      // Sync base surface colors cleanly when opened standalone
      document.body.style.background = cssVar("--background");
      document.body.style.color = cssVar("--foreground");

      renderTabs();

      const isV02Sum = state.tab === "V02_SUM";
      const isV01Sum = state.tab === "V01_SUM";
      document.getElementById("scenario-view").classList.toggle("hidden", isV02Sum || isV01Sum);
      document.getElementById("v02-summary-view").classList.toggle("hidden", !isV02Sum);
      document.getElementById("v01-recovery-view").classList.toggle("hidden", !isV01Sum);

      if (isV02Sum) {
        renderV02Summary();
        requestAnimationFrame(drawV02AblationChart);
        return;
      }
      if (isV01Sum) {
        renderV01Summary();
        requestAnimationFrame(drawV01RecoveryChart);
        return;
      }

      const isV02 = isModern();
      const sc = currentScenario();
      if (!sc.hasRecompute) state.kvMode = "sticky";
      const turns = activeTurns();
      if (state.turnIdx >= turns.length) state.turnIdx = 0;
      const t = turns[state.turnIdx];

      const pBg = cssVar("--primary");
      const pFg = cssVar("--primary-foreground");
      const bgCol = cssVar("--background");
      const fgCol = cssVar("--foreground");
      const bCol = cssVar("--border");

      document.getElementById("scenario-title").textContent = sc.name;
      document.getElementById("turn-subtitle").textContent = `Turn ${t.turn} · phase=${t.phase} · mode=${state.kvMode}`;

      document.getElementById("btn-play").style.background = pBg;
      document.getElementById("btn-play").style.color = pFg;
      document.getElementById("btn-play").style.borderColor = pBg;

      document.getElementById("kv-mode-wrap").classList.toggle("hidden", !sc.hasRecompute);
      document.querySelectorAll(".kv-btn").forEach(btn => {
        const active = btn.dataset.kv === state.kvMode;
        btn.style.background = active ? pBg : bgCol;
        btn.style.color = active ? pFg : fgCol;
        btn.style.borderColor = active ? pBg : bCol;
      });

      document.getElementById("timeline-filter-wrap").classList.toggle("hidden", !isV02);
      document.querySelectorAll(".ax-btn").forEach(btn => {
        const active = btn.dataset.ax === state.axisGroup;
        btn.style.background = active ? pBg : bgCol;
        btn.style.color = active ? pFg : fgCol;
        btn.style.borderColor = active ? pBg : bCol;
      });

      document.getElementById("left-chart-title").textContent = isV02
        ? "8-Axis Psychological Radar (12D Manifold)"
        : "2D Affective Manifold (Valence × Arousal)";
      document.getElementById("lora-title").textContent = isV02
        ? "Dynamic 12-Basis LoRA ΔW(eₜ)"
        : "Dynamic 6-Basis LoRA ΔW(eₜ)";
      document.getElementById("mech-title").textContent = isV02
        ? "All 12 Live Mechanistic Hooks & Logits Processors"
        : "Live Mechanistic Hooks & Compute Budget";
      const gain = isV02 ? t.mech.gain : (t.gain || 1.0);
      document.getElementById("lora-gain-badge").textContent = `gain=${gain.toFixed(3)}×`;

      const slider = document.getElementById("turn-slider");
      slider.max = String(turns.length - 1);
      slider.value = String(state.turnIdx);
      document.getElementById("turn-counter").textContent = `Turn ${t.turn} / ${turns.length}`;

      document.getElementById("turn-pills").innerHTML = turns.map((item, idx) => {
        const active = idx === state.turnIdx;
        const dot = item.ok === true ? " ✓" : item.ok === false ? " ✗" : "";
        return `<button data-idx="${idx}" class="pill-btn px-2 py-1 rounded border text-xs font-mono transition cursor-pointer" style="border-color:${active ? fgCol : bCol}; background:${active ? regionColor(item.region) : bgCol}; color:${active ? pFg : fgCol};">T${item.turn}${dot}</button>`;
      }).join("");
      document.querySelectorAll(".pill-btn").forEach(b => {
        b.onclick = () => { stopPlay(); state.turnIdx = Number(b.dataset.idx); render(); };
      });

      const badge = document.getElementById("region-badge");
      badge.textContent = t.region;
      badge.style.color = regionColor(t.region);
      badge.style.borderColor = regionColor(t.region);

      if (isV02) {
        const blendHtml = (t.blend || []).map(([name, w]) =>
          `<span class="inline-flex items-center gap-1 px-2 py-0.5 rounded border" style="border-color:${bCol}; background:${bgCol};"><span class="w-2 h-2 rounded-full" style="background:${regionColor(name)}"></span>${escapeHtml(name)} <strong>${(w * 100).toFixed(1)}%</strong></span>`
        ).join(" ");
        const axesHtml = t.axes.map((v, i) =>
          `<span><span style="color:${cssVar('--muted-foreground')}">${AXIS_SHORT[i]}:</span><strong>${v >= 0 ? "+" : ""}${v.toFixed(2)}</strong></span>`
        ).join(" ");
        document.getElementById("blend-or-vadc").innerHTML = `<div class="flex flex-wrap gap-1.5 mb-1.5">${blendHtml}</div><div class="grid grid-cols-4 gap-x-2 gap-y-0.5">${axesHtml}</div>`;

        const topScores = Object.entries(t.scores).sort((a, b) => b[1] - a[1]).slice(0, 6);
        document.getElementById("emotion-scores").innerHTML = topScores.map(([k, v]) =>
          `<span><span style="color:${cssVar('--muted-foreground')}">${k}:</span> <strong style="color:${fgCol}">${v.toFixed(2)}</strong></span>`
        ).join("");
      } else {
        document.getElementById("blend-or-vadc").innerHTML = `<div class="grid grid-cols-4 gap-2">${[
          ["Valence", t.v, cssVar("--chart-1")],
          ["Arousal", t.a, cssVar("--chart-2")],
          ["Dominance", t.d, cssVar("--chart-3")],
          ["Coherence", t.c, cssVar("--chart-4")],
        ].map(([k, v, col]) => `<div><span style="color:${cssVar('--muted-foreground')}">${k}</span><div class="font-semibold" style="color:${col}">${v >= 0 ? "+" : ""}${v.toFixed(2)}</div></div>`).join("")}</div>`;

        document.getElementById("emotion-scores").innerHTML = [
          ["Fluster", t.flust, cssVar("--error")],
          ["Anger", t.ang, cssVar("--warning")],
          ["Depletion", t.depl, cssVar("--chart-3")],
        ].map(([k, v, col]) => `<span><span style="color:${cssVar('--muted-foreground')}">${k}: </span><strong style="color:${col}">${v.toFixed(2)}</strong></span>`).join("");
      }

      renderGauges(t);

      document.getElementById("user-prompt").textContent = t.user;
      document.getElementById("task-badge-wrap").innerHTML = t.expected !== null
        ? `<span style="color:${cssVar('--muted-foreground')}">Expected: <strong style="color:${fgCol}">${escapeHtml(t.expected)}</strong></span>`
        : `<span style="color:${cssVar('--muted-foreground')}">Conversational / Transition Turn</span>`;

      const respCols = document.getElementById("response-columns");
      if (state.kvMode === "compare" && sc.hasRecompute) {
        respCols.className = "grid grid-cols-1 lg:grid-cols-2 gap-3 min-w-0";
        respCols.innerHTML =
          renderResponseCard("Sticky KV-Cache (Mood-Congruent Encoding)", sc.sticky[state.turnIdx], cssVar("--primary")) +
          renderResponseCard("Recompute KV-Cache (Full Re-Encode)", sc.recompute[state.turnIdx], cssVar("--chart-2"));
      } else {
        respCols.className = "grid grid-cols-1 gap-3 min-w-0";
        respCols.innerHTML = renderResponseCard(state.kvMode === "recompute" ? "Recompute KV-Cache" : "Sticky KV-Cache", t, cssVar("--primary"));
      }

      requestAnimationFrame(() => {
        if (isV02) drawRadarV02(); else drawPhaseSpaceV01();
        drawTimeline();
        drawLoraChart();
      });
    }

    function stopPlay() {
      if (state.timer) {
        clearInterval(state.timer);
        state.timer = null;
        document.getElementById("btn-play").textContent = "Play";
      }
    }

    document.getElementById("ver-v03").onclick = () => {
      stopPlay();
      state.version = "v03";
      state.tab = "V03_PARTY";
      state.kvMode = "sticky";
      state.turnIdx = 0;
      render();
    };
    document.getElementById("ver-v02").onclick = () => {
      stopPlay();
      state.version = "v02";
      state.tab = "ARC1";
      state.kvMode = "compare";
      state.turnIdx = 0;
      render();
    };
    document.getElementById("ver-v01").onclick = () => {
      stopPlay();
      state.version = "v01";
      state.tab = "A";
      state.kvMode = "sticky";
      state.turnIdx = 0;
      render();
    };
    document.querySelectorAll(".kv-btn").forEach(btn => {
      btn.onclick = () => { state.kvMode = btn.dataset.kv; render(); };
    });
    document.querySelectorAll(".ax-btn").forEach(btn => {
      btn.onclick = () => { state.axisGroup = btn.dataset.ax; render(); };
    });
    document.getElementById("turn-slider").oninput = e => {
      stopPlay(); state.turnIdx = Number(e.target.value); render();
    };
    document.getElementById("btn-prev").onclick = () => {
      stopPlay(); state.turnIdx = Math.max(0, state.turnIdx - 1); render();
    };
    document.getElementById("btn-next").onclick = () => {
      stopPlay(); state.turnIdx = Math.min(activeTurns().length - 1, state.turnIdx + 1); render();
    };
    document.getElementById("btn-play").onclick = () => {
      if (state.timer) { stopPlay(); return; }
      document.getElementById("btn-play").textContent = "Pause";
      state.timer = setInterval(() => {
        const len = activeTurns().length;
        state.turnIdx = (state.turnIdx + 1) % len;
        render();
      }, 1700);
    };
    document.getElementById("timeline-canvas").onclick = e => {
      const rect = e.target.getBoundingClientRect();
      const padL = 36, padR = 16;
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - padL) / (rect.width - padL - padR)));
      const len = activeTurns().length;
      stopPlay();
      state.turnIdx = Math.round(frac * (len - 1));
      render();
    };

    window.addEventListener("resize", render);
    window.addEventListener("themechange", render);
    window.addEventListener("load", render);
    render();
    setTimeout(render, 150);
  </script>
</body>
</html>
"""


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    outputs_dir = repo_root / "colab_outputs"
    out_paths = [
        repo_root / "docs" / "affective_trajectory_visualizer.html",
    ]
    if len(sys.argv) > 1:
        out_paths.append(Path(sys.argv[1]))

    data = load_data(outputs_dir)
    # Escape </script> inside JSON payload just in case
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__DATA_JSON__", payload)

    # Add CSS var fallbacks to static HTML markup (before inline <script>) so standalone browsers
    # render crisply while Antigravity's host CSS variables always take precedence when injected.
    split_idx = html.rfind("<script>")
    head_body, script_part = html[:split_idx], html[split_idx:]
    for tok, fb in [
        ("--background", "#f8fafc"),
        ("--card", "#ffffff"),
        ("--border", "#cbd5e1"),
        ("--foreground", "#0f172a"),
        ("--muted-foreground", "#475569"),
        ("--primary", "#2563eb"),
        ("--primary-foreground", "#ffffff"),
        ("--success", "#16a34a"),
        ("--warning", "#d97706"),
        ("--error", "#dc2626"),
    ]:
        head_body = head_body.replace(f"var({tok})", f"var({tok},{fb})")
    html = head_body + script_part

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html, encoding="utf-8")
        print(f"Wrote {p} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()

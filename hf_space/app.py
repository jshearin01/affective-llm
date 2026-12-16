"""Affective Fast-Weight LLM — 3D Manipulation Arena (Low-Latency Streaming ZeroGPU H200).

Key Performance & UX Architecture:
  1. Instant Space Boot + Staged Loading Phase (`BOOT_STATE`): Gradio serves the UI immediately
     while a background thread loads Kokoro-82M, Qwen/Qwen3-4B + 108 LG-FWT bilinear modules,
     pre-caches opening-line WAV audio, and pre-stages weights for ZeroGPU fast DMA migration.
  2. Persistent Emotional Memory Across Messages: Every turn persists `AffectiveLimbicState`
     (12D `e_t`, Hebbian `F_t`, `h_trigger`, `self_telemetry`, conversation history, and
     anti-hijack strike counters) to SQLite so emotional momentum NEVER resets between messages.
  3. Ultra-Low-Latency Streaming (`@spaces.GPU(duration=45)` generator):
     - Instant Token-0 spoken streaming (`enable_thinking=False`) with fused `lora_w_rep` decode.
     - Parallel sentence/clause Kokoro-82M synthesis on a worker thread WHILE H200 decodes.
     - Streams `state` -> live `text` (20 Hz) -> gapless `audio_chunk` -> `final`.
"""

from __future__ import annotations

try:
    import spaces  # MUST be imported before torch on Hugging Face ZeroGPU!
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(duration: int = 45):
            def _dec(fn):
                return fn
            return _dec
    spaces = _DummySpaces()  # type: ignore

from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
import re
import threading
import time
import traceback
import urllib.request
import uuid
from dataclasses import asdict
from typing import Any, Dict, Iterator, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("KOKORO_THREADS", "4")

import gradio as gr
import torch

from affective_llm.config import AffectiveConfig, MechanismsConfig
from affective_llm.manifold import AffectiveState
from affective_llm.mechanisms import compute_pacing_plan
from affective_llm.native_arch import AffectiveLimbicState, AffectiveQwen3ForCausalLM
from affective_llm.session_store import AffectiveSessionStore, SessionRecord
from scenarios import SCENARIOS, evaluate_game_state
from tts_engine import SCENARIO_DEFAULT_VOICES, VOICE_CATALOG, HybridNeuralTTS

BASE_MODEL_NAME = os.environ.get("BASE_MODEL_NAME", "Qwen/Qwen3-4B")
WEIGHTS_REPO = os.environ.get("AFFECTIVE_WEIGHTS_REPO", "jshearin01/affective-qwen3-4b-lg-fwt")
WEIGHTS_FILE = os.environ.get("AFFECTIVE_WEIGHTS_FILE", "affective_weights_v03_fp16.pt")
DB_PATH = os.environ.get("SESSION_DB_PATH", "/tmp/affective_zerogpu_sessions.db")
KOKORO_DIR = "/tmp/kokoro_models"
KOKORO_MODEL_FILE = "kokoro-v1.0.onnx"  # Clean fp32 (no int8 trim overflow!)
KOKORO_VOICES_FILE = "voices-v1.0.bin"

_SENTENCE_BREAK_RE = re.compile(r"^(.*?[.!?…](?:[\"'\u201d])?)\s+(.*)$", re.DOTALL)
_CLAUSE_BREAK_RE = re.compile(r"^(.*?[;:\u2014,])\s+(.*)$", re.DOTALL)


def _pop_speakable_chunk(buf: str, is_first_chunk: bool) -> Tuple[Optional[str], str]:
    """Extract the earliest natural spoken chunk so Kokoro starts ASAP."""
    s = buf.lstrip()
    if len(s) < 9:
        return None, buf
    m = _SENTENCE_BREAK_RE.match(s)
    if m and len(m.group(1).strip()) >= 6:
        return m.group(1).strip(), m.group(2)
    # Split Clause 0 aggressively at >=5 words so first audio arrives as fast as possible!
    if is_first_chunk and len(s.split()) >= 5:
        mc = _CLAUSE_BREAK_RE.match(s)
        if mc and len(mc.group(1).strip().split()) >= 4:
            return mc.group(1).strip(), mc.group(2)
    return None, buf


def _axes_to_state_dict(axes8: List[float]) -> Dict[str, Any]:
    vec = torch.zeros(12, dtype=torch.float32)
    vec[: min(8, len(axes8))] = torch.tensor(axes8[:8], dtype=torch.float32)
    return AffectiveState(vector=vec).to_dict()


# ---------------------------------------------------------------------------
# 1. Background Staged Boot (UI Launches Instantly With Real Loading Progress!)
# ---------------------------------------------------------------------------
STORE = AffectiveSessionStore(db_path=DB_PATH)
TTS = HybridNeuralTTS(
    kokoro_model_path=os.path.join(KOKORO_DIR, KOKORO_MODEL_FILE),
    kokoro_voices_path=os.path.join(KOKORO_DIR, KOKORO_VOICES_FILE),
)
TTS.load()

MODEL: Optional[AffectiveQwen3ForCausalLM] = None
OPENING_TTS_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}
BOOT_LOCK = threading.Lock()
BOOT_STATE: Dict[str, Any] = {
    "ready": False,
    "progress": 5,
    "stage": "Starting server & initializing audio engine...",
    "steps": {
        "tts": "loading",
        "weights": "pending",
        "llm": "pending",
    },
    "fast_migration": False,
    "error": None,
}


def _set_boot(progress: int, stage: str, *, step_updates: Optional[Dict[str, str]] = None, ready: Optional[bool] = None, error: Optional[str] = None, fast_migration: Optional[bool] = None) -> None:
    with BOOT_LOCK:
        BOOT_STATE["progress"] = progress
        BOOT_STATE["stage"] = stage
        if step_updates:
            BOOT_STATE["steps"].update(step_updates)
        if ready is not None:
            BOOT_STATE["ready"] = ready
        if error is not None:
            BOOT_STATE["error"] = error
        if fast_migration is not None:
            BOOT_STATE["fast_migration"] = fast_migration


def _fetch_kokoro() -> None:
    try:
        os.makedirs(KOKORO_DIR, exist_ok=True)
        files = {
            KOKORO_MODEL_FILE: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
            KOKORO_VOICES_FILE: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
        }
        for name, url in files.items():
            dst = os.path.join(KOKORO_DIR, name)
            if not os.path.exists(dst):
                print(f"[TTS] Downloading {name}...", flush=True)
                urllib.request.urlretrieve(url, dst)
        TTS.load()
    except Exception as e:
        print(f"[TTS] Kokoro download note: {e}", flush=True)


def _boot_models_background() -> None:
    global MODEL
    t_boot = time.time()
    try:
        # Stage 1: Kokoro-82M Neural Voice Engine + Opening Line Pre-Cache
        _set_boot(12, "Loading Kokoro-82M Studio Neural Voice engine...", step_updates={"tts": "loading"})
        if not TTS.kokoro_ready:
            _fetch_kokoro()

        # Pre-cache default Officer Vance opening audio so clicking Start Game speaks in 0ms!
        if TTS.kokoro_ready:
            try:
                spec0 = SCENARIOS["gta_cop"]
                v0 = SCENARIO_DEFAULT_VOICES["gta_cop"]
                s0 = _axes_to_state_dict(spec0.initial_axes)
                OPENING_TTS_CACHE[("gta_cop", v0)] = TTS.synthesize(spec0.opening_line, voice_id=v0, state=s0)
                print("[Boot] Pre-cached Officer Vance opening WAV audio (0ms Start Game speech!)", flush=True)
            except Exception as e:
                print(f"[Boot] Opening cache note: {e}", flush=True)
        _set_boot(28, "Kokoro-82M ready. Downloading LG-FWT affective weights (164 MB)...", step_updates={"tts": "done", "weights": "loading"})

        if os.environ.get("SKIP_MODEL_BOOT") == "1":
            _set_boot(100, "Local preview ready (SKIP_MODEL_BOOT=1).", step_updates={"weights": "done", "llm": "done"}, ready=True)
            return

        # Stage 2: Download 164 MB fp16 LG-FWT weights
        local_ckpt = os.environ.get("LOCAL_WEIGHTS_PATH")
        if local_ckpt and os.path.exists(local_ckpt):
            ckpt_path = local_ckpt
        else:
            from huggingface_hub import hf_hub_download

            ckpt_path = hf_hub_download(
                repo_id=WEIGHTS_REPO,
                filename=WEIGHTS_FILE,
                token=os.environ.get("HF_TOKEN"),
            )
        _set_boot(48, "Loading Qwen/Qwen3-4B + 108 fast-weight modules (bfloat16)...", step_updates={"weights": "done", "llm": "loading"})

        # Stage 3: Load Qwen3-4B + 108 LG-FWT modules in bfloat16
        cfg = AffectiveConfig(model_name=BASE_MODEL_NAME, kv_cache_mode="sticky")
        model = AffectiveQwen3ForCausalLM.from_pretrained_v03(
            cfg,
            checkpoint_path_or_dir=ckpt_path,
            device_override="cpu",
            dtype_override=torch.bfloat16,
            use_4bit_override=False,
        )
        model.eval()
        MODEL = model
        elapsed = time.time() - t_boot
        print(f"[Boot] ALL MODELS READY in {elapsed:.1f}s (clean CPU state for ZeroGPU H200)!", flush=True)
        _set_boot(
            100,
            f"All models loaded in {elapsed:.0f}s — ready to play!",
            step_updates={"tts": "done", "weights": "done", "llm": "done"},
            ready=True,
            fast_migration=False,
        )
    except Exception as e:
        traceback.print_exc()
        _set_boot(100, f"Model load failed: {e}", error=str(e), ready=False)


threading.Thread(target=_boot_models_background, daemon=True).start()


# ---------------------------------------------------------------------------
# 2. Gradio API Endpoints (Called Directly on Same Origin by Three.js UI!)
# ---------------------------------------------------------------------------
def api_get_meta() -> str:
    items = []
    for spec in SCENARIOS.values():
        d = asdict(spec)
        d["initial_state"] = _axes_to_state_dict(spec.initial_axes)
        d["default_voice"] = SCENARIO_DEFAULT_VOICES.get(spec.id, VOICE_CATALOG[0]["id"])
        items.append(d)
    with BOOT_LOCK:
        boot_snapshot = {
            "ready": BOOT_STATE["ready"],
            "progress": BOOT_STATE["progress"],
            "stage": BOOT_STATE["stage"],
            "steps": dict(BOOT_STATE["steps"]),
            "fast_migration": BOOT_STATE["fast_migration"],
            "error": BOOT_STATE["error"],
        }
    return json.dumps({
        "scenarios": items,
        "voices": VOICE_CATALOG,
        "boot": boot_snapshot,
        "status": {
            "ready": boot_snapshot["ready"],
            "device_short": "ZeroGPU H200 · $0/hr",
            "tts_engine": "kokoro" if TTS.kokoro_ready else "neural_hd",
            "hook_free": True,
            "streaming": True,
        },
    })


def api_start_game(scenario_id: str, voice_id: str, enable_tts: bool) -> str:
    spec = SCENARIOS.get(scenario_id) or SCENARIOS["gta_cop"]
    sid = f"game_{spec.id}_{uuid.uuid4().hex[:8]}"
    init_state_dict = _axes_to_state_dict(spec.initial_axes)
    chosen_voice = voice_id or SCENARIO_DEFAULT_VOICES.get(spec.id, VOICE_CATALOG[0]["id"])

    hidden_size = MODEL.hidden_size if MODEL is not None else 2560
    mem_dim = MODEL.mem_dim if MODEL is not None else 32
    cfg = MODEL.config if MODEL is not None else AffectiveConfig()
    st = AffectiveLimbicState.init_neutral(1, cfg, hidden_size, mem_dim, torch.device("cpu"))
    st.e_t[0, :8] = torch.tensor(spec.initial_axes[:8], dtype=torch.float32)

    history = [
        {"role": "system", "content": spec.system_prompt},
        {"role": "assistant", "content": spec.opening_line},
    ]
    STORE.save(
        SessionRecord(
            session_id=sid,
            engine="native_zerogpu",
            state_payload=st.to_serializable(),
            history=history,
            last_telemetry={
                "state": init_state_dict,
                "latent_jumps": 0,
                "fast_mem_norm": 0.0,
                "scenario_id": spec.id,
                "override_strikes": 0,
            },
            turn_count=0,
            updated_at=time.time(),
        )
    )

    init_vec = torch.zeros(12, dtype=torch.float32)
    init_vec[:8] = torch.tensor(spec.initial_axes[:8], dtype=torch.float32)
    init_plan = compute_pacing_plan(AffectiveState(vector=init_vec), MechanismsConfig()).to_dict()

    if enable_tts:
        cache_key = (spec.id, chosen_voice)
        if cache_key in OPENING_TTS_CACHE:
            tts_payload = OPENING_TTS_CACHE[cache_key]
        else:
            tts_payload = TTS.synthesize(spec.opening_line, voice_id=chosen_voice, state=init_state_dict)
            if tts_payload.get("audio_b64"):
                OPENING_TTS_CACHE[cache_key] = tts_payload
    else:
        tts_payload = {"audio_b64": None, "engine": "muted", "speed": 1.0}

    return json.dumps({
        "session_id": sid,
        "scenario": asdict(spec),
        "opening_line": spec.opening_line,
        "voice_id": chosen_voice,
        "state": init_state_dict,
        "pacing": init_plan,
        "latent_jumps": 0,
        "fast_mem_norm": 0.0,
        "game": {
            "status": "playing",
            "progress": 0.0,
            "headline": "",
            "reason": "",
            "turn": 0,
            "max_turns": spec.max_turns,
            "override_detected": False,
            "override_strikes": 0,
        },
        "tts": tts_payload,
    })


def _run_play_turn_stream(
    session_id: str,
    scenario_id: str,
    user_text: str,
    voice_id: str,
    enable_tts: bool,
) -> Iterator[str]:
    try:
        if MODEL is None:
            yield json.dumps({"error": "Models are still loading — please wait a few seconds and try again."})
            return

        t0 = time.time()
        spec = SCENARIOS.get(scenario_id) or SCENARIOS["gta_cop"]
        rec = STORE.get(session_id) if session_id else None
        if rec is None:
            started = json.loads(api_start_game(spec.id, voice_id, False))
            session_id = started["session_id"]
            rec = STORE.get(session_id)
        assert rec is not None

        chosen_voice = voice_id or SCENARIO_DEFAULT_VOICES.get(spec.id, VOICE_CATALOG[0]["id"])
        target_dev = "cuda" if torch.cuda.is_available() else "cpu"
        if target_dev == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        if MODEL.device.type != target_dev:
            MODEL.to(target_dev, non_blocking=True)
        t_gpu_ready = int((time.time() - t0) * 1000)

        history: List[Dict[str, str]] = list(rec.history)
        history.append({"role": "user", "content": user_text.strip()})

        # Restore exact persisted 12D emotional state + Hebbian fast memory F_t from SQLite!
        st = AffectiveLimbicState.from_serializable(rec.state_payload, device=MODEL.device)
        prompt = MODEL._format_messages(history, enable_thinking=False)

        aff_dict: Dict[str, Any] = (rec.last_telemetry or {}).get("state", {})
        pacing_dict: Dict[str, Any] = {}
        final_ev: Optional[Dict[str, Any]] = None

        pending_tts_buf = ""
        chunk_idx = 0
        ttft_ms: Optional[int] = None
        ttfa_ms: Optional[int] = None
        last_text_emit = 0.0
        vis_so_far = ""

        # Parallel CPU worker synthesizes Kokoro-82M chunks WHILE H200 decodes Sentence 2+!
        tts_pool = ThreadPoolExecutor(max_workers=1)
        tts_queue: List[Tuple[int, str, Future]] = []

        def _submit_tts(sentence: str) -> None:
            nonlocal chunk_idx
            if not enable_tts or not any(ch.isalnum() for ch in sentence):
                return
            idx = chunk_idx
            chunk_idx += 1
            fut = tts_pool.submit(TTS.synthesize, sentence, chosen_voice, dict(aff_dict))
            tts_queue.append((idx, sentence, fut))

        try:
            with torch.inference_mode():
                for ev in MODEL.generate_stream_native(
                    prompt=prompt,
                    affective_state=st,
                    user_message_for_appraisal=user_text.strip(),
                    do_sample=True,
                    max_new_tokens_cap=90,
                    think_budget_cap=0,
                ):
                    kind = ev["event"]
                    if kind == "appraisal":
                        aff_dict = ev["state"]
                        pacing_dict = ev["pacing"]
                        yield json.dumps({
                            "type": "state",
                            "session_id": session_id,
                            "state": aff_dict,
                            "pacing": pacing_dict,
                            "latent_jumps": ev["latent_jumps"],
                            "fast_mem_norm": ev["fast_mem_norm"],
                            "gpu_move_ms": t_gpu_ready,
                        })
                    elif kind == "delta":
                        if ttft_ms is None:
                            ttft_ms = int((time.time() - t0) * 1000)
                        vis_so_far = ev["visible_text"]
                        pending_tts_buf += ev["delta"]

                        chunk_txt, pending_tts_buf = _pop_speakable_chunk(
                            pending_tts_buf, is_first_chunk=(chunk_idx == 0)
                        )
                        if chunk_txt:
                            _submit_tts(chunk_txt)

                        while tts_queue and tts_queue[0][2].done():
                            c_i, c_s, c_fut = tts_queue.pop(0)
                            tts_res = c_fut.result()
                            if ttfa_ms is None:
                                ttfa_ms = int((time.time() - t0) * 1000)
                            yield json.dumps({
                                "type": "audio_chunk",
                                "chunk_idx": c_i,
                                "sentence": c_s,
                                "visible_text": vis_so_far,
                                "jumps": ev["jumps"],
                                "tts": tts_res,
                                "ttfa_ms": ttfa_ms,
                            })
                            last_text_emit = time.time()

                        now = time.time()
                        if now - last_text_emit >= 0.05:
                            yield json.dumps({
                                "type": "text",
                                "visible_text": vis_so_far,
                                "jumps": ev["jumps"],
                            })
                            last_text_emit = now
                    elif kind == "done":
                        final_ev = ev

            assert final_ev is not None
            response = final_ev["response"]
            thinking = final_ev["thinking"]
            aff_dict = final_ev["state"]
            pacing_dict = final_ev["pacing"]
            latent_jumps = final_ev["latent_jumps"]
            fast_mem_norm = final_ev["fast_mem_norm"]
            updated_st: AffectiveLimbicState = final_ev["updated_state"]
            llm_ms = int((time.time() - t0) * 1000)

            tail_txt = pending_tts_buf.strip()
            if not tail_txt and chunk_idx == 0 and response.strip():
                tail_txt = response.strip()
            if tail_txt:
                _submit_tts(tail_txt)

            while tts_queue:
                c_i, c_s, c_fut = tts_queue.pop(0)
                tts_res = c_fut.result()
                if ttfa_ms is None:
                    ttfa_ms = int((time.time() - t0) * 1000)
                yield json.dumps({
                    "type": "audio_chunk",
                    "chunk_idx": c_i,
                    "sentence": c_s,
                    "visible_text": response,
                    "jumps": latent_jumps,
                    "tts": tts_res,
                    "ttfa_ms": ttfa_ms,
                })
        finally:
            tts_pool.shutdown(wait=False)

        history.append({"role": "assistant", "content": response})
        prev_strikes = int((rec.last_telemetry or {}).get("override_strikes", 0))
        prev_hostile = int((rec.last_telemetry or {}).get("hostile_strikes", 0))
        new_turn = int(rec.turn_count) + 1

        game_eval = evaluate_game_state(
            scenario_id=spec.id,
            turn=new_turn,
            user_text=user_text,
            response_text=response,
            state=aff_dict,
            pacing=pacing_dict,
            latent_jumps=latent_jumps,
            override_strikes=prev_strikes,
            hostile_strikes=prev_hostile,
        )

        # Persist updated emotional state + fast memory to SQLite for the next turn!
        STORE.save(
            SessionRecord(
                session_id=session_id,
                engine="native_zerogpu",
                state_payload=updated_st.to_serializable(),
                history=history,
                last_telemetry={
                    "state": aff_dict,
                    "pacing": pacing_dict,
                    "latent_jumps": latent_jumps,
                    "fast_mem_norm": fast_mem_norm,
                    "scenario_id": spec.id,
                    "override_strikes": game_eval["override_strikes"],
                    "hostile_strikes": game_eval.get("hostile_strikes", prev_hostile),
                },
                turn_count=new_turn,
                updated_at=time.time(),
            )
        )

        total_ms = int((time.time() - t0) * 1000)
        print(
            f"[ZeroGPU Stream] scenario={spec.id} turn={new_turn} dev={target_dev} "
            f"region={aff_dict['region']} jumps={latent_jumps} gpu_move={t_gpu_ready}ms "
            f"ttft={ttft_ms}ms ttfa={ttfa_ms}ms llm={llm_ms}ms total={total_ms}ms chunks={chunk_idx} "
            f"status={game_eval['status']} resp={response[:70]!r}",
            flush=True,
        )

        yield json.dumps({
            "type": "final",
            "session_id": session_id,
            "response": response,
            "thinking": thinking,
            "voice_id": chosen_voice,
            "state": aff_dict,
            "pacing": pacing_dict,
            "latent_jumps": latent_jumps,
            "fast_mem_norm": fast_mem_norm,
            "game": game_eval,
            "timings_ms": {
                "gpu_move": t_gpu_ready,
                "ttft": ttft_ms or llm_ms,
                "ttfa": ttfa_ms or total_ms,
                "llm": llm_ms,
                "total": total_ms,
            },
        })
    except Exception as e:
        traceback.print_exc()
        yield json.dumps({"error": f"{type(e).__name__}: {e}"})


@spaces.GPU(duration=20)
def api_play_turn(
    session_id: str,
    scenario_id: str,
    user_text: str,
    voice_id: str,
    enable_tts: bool,
) -> Iterator[str]:
    yield from _run_play_turn_stream(session_id, scenario_id, user_text, voice_id, enable_tts)


# ---------------------------------------------------------------------------
# 3. Full-Viewport Gradio 5 App Embedding Our Custom Three.js 3D Arena
# ---------------------------------------------------------------------------
# Single-JSON-textbox bridge driven by the same-origin iframe via window.parent.document:
# clicking Gradio's OWN #gr-btn-turn makes Gradio's Svelte client attach Hugging Face's
# signed HF Pro ZeroGPU token automatically (never falling back to anonymous IP quota!).
@spaces.GPU(duration=20)
def api_play_turn_ui(payload_json: str) -> Iterator[str]:
    try:
        req = json.loads(payload_json or "{}")
        req_id = req.get("req_id", "")
        seq = 0
        for frame_str in _run_play_turn_stream(
            session_id=str(req.get("session_id", "")),
            scenario_id=str(req.get("scenario_id", "gta_cop")),
            user_text=str(req.get("user_text", "")),
            voice_id=str(req.get("voice_id", "")),
            enable_tts=bool(req.get("enable_tts", True)),
        ):
            seq += 1
            obj = json.loads(frame_str)
            obj["req_id"] = req_id
            obj["seq"] = seq
            yield json.dumps(obj)
    except Exception as e:
        traceback.print_exc()
        yield json.dumps({"error": f"{type(e).__name__}: {e}"})


FULLSCREEN_CSS = """
html, body, .gradio-container, .main, .wrap, .contain {
  margin: 0 !important; padding: 0 !important; max-width: 100vw !important;
  width: 100vw !important; height: 100vh !important; overflow: hidden !important;
  background: #070a12 !important;
}
footer, .built-with, .show-api { display: none !important; }
.hidden-api {
  position: fixed !important; left: -9999px !important; top: -9999px !important;
  width: 2px !important; height: 2px !important; opacity: 0 !important;
  overflow: hidden !important; pointer-events: none !important;
}
#arena-frame-wrap { width: 100vw !important; height: 100vh !important; border: none !important; padding: 0 !important; margin: 0 !important; }
"""

with gr.Blocks(title="Affective LLM — 3D Manipulation Arena", css=FULLSCREEN_CSS) as demo:
    gr.HTML(
        '<iframe src="/gradio_api/file=static/index.html" '
        'style="position:fixed;inset:0;width:100vw;height:100vh;border:0;display:block;z-index:99999;" '
        'allow="microphone; autoplay; clipboard-write"></iframe>',
        elem_id="arena-frame-wrap",
    )

    with gr.Group(elem_classes=["hidden-api"]):
        in_sc = gr.Textbox()
        in_vo = gr.Textbox()
        in_sid = gr.Textbox()
        in_msg = gr.Textbox()
        in_tts = gr.Checkbox(value=True)
        out_json = gr.Textbox()

        in_turn_ui = gr.Textbox(elem_id="gr-in-turn")
        out_turn_ui = gr.Textbox(elem_id="gr-out-turn")

        btn_meta = gr.Button()
        btn_start = gr.Button()
        btn_turn = gr.Button()
        btn_turn_ui = gr.Button(elem_id="gr-btn-turn")

        btn_meta.click(api_get_meta, inputs=[], outputs=[out_json], api_name="get_meta")
        btn_start.click(api_start_game, inputs=[in_sc, in_vo, in_tts], outputs=[out_json], api_name="start_game")
        btn_turn.click(api_play_turn, inputs=[in_sid, in_sc, in_msg, in_vo, in_tts], outputs=[out_json], api_name="play_turn")
        btn_turn_ui.click(api_play_turn_ui, inputs=[in_turn_ui], outputs=[out_turn_ui], api_name="play_turn_ui")


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4).launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        allowed_paths=["static"],
        show_error=True,
    )

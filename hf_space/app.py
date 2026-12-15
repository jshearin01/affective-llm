"""Affective Fast-Weight LLM — 3D Voice Manipulation Arena (Hugging Face Space Backend).

Performance & Cost Optimizations:
  - Non-blocking background model loader so HF Spaces health-checks & 3D UI load in <1s
  - Auto-adapts to GPU (4-bit NF4 Qwen3-4B + fp16 fused BilinearFastWeightLinear GEMMs, ~5GB VRAM)
    OR Free CPU (bfloat16 low_cpu_mem_usage + tight token caps)
  - 0 registered PyTorch hooks, 0 external LogitsProcessors (Standalone Native LG-FWT)
  - Kokoro-82M int8 ONNX TTS runs on CPU (~150-250ms, zero GPU contention) + cached opening lines
  - Deterministic zero-cost Hybrid Game Judge (no extra LLM calls)
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from dataclasses import asdict
from typing import Any, Dict, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from affective_llm.config import AffectiveConfig
from affective_llm.manifold import AffectiveState
from affective_llm.native_arch import AffectiveLimbicState, AffectiveQwen3ForCausalLM
from affective_llm.runner import NativeComboRunnerEngine
from affective_llm.session_store import AffectiveSessionStore, SessionRecord
from scenarios import SCENARIOS, evaluate_game_state
from tts_engine import SCENARIO_DEFAULT_VOICES, VOICE_CATALOG, HybridNeuralTTS

BASE_MODEL_NAME = os.environ.get("BASE_MODEL_NAME", "Qwen/Qwen3-4B")
WEIGHTS_REPO = os.environ.get("AFFECTIVE_WEIGHTS_REPO", "jshearin01/affective-qwen3-4b-lg-fwt")
WEIGHTS_FILE = os.environ.get("AFFECTIVE_WEIGHTS_FILE", "affective_weights_v03_fp16.pt")
DB_PATH = os.environ.get("SESSION_DB_PATH", "/tmp/affective_game_sessions.db")
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

app = FastAPI(title="Affective LLM — 3D Manipulation Arena", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class RuntimeState:
    def __init__(self) -> None:
        self.ready: bool = False
        self.phase: str = "booting"
        self.progress: int = 5
        self.error: Optional[str] = None
        self.device_label: str = "detecting..."
        self.is_cuda: bool = False
        self.model: Optional[AffectiveQwen3ForCausalLM] = None
        self.engine: Optional[NativeComboRunnerEngine] = None
        self.store: Optional[AffectiveSessionStore] = None
        self.tts = HybridNeuralTTS()
        self.lock = threading.Lock()
        self.meta_by_session: Dict[str, Dict[str, Any]] = {}
        self.opening_tts_cache: Dict[str, Dict[str, Any]] = {}


RT = RuntimeState()


def _load_everything_background() -> None:
    t0 = time.time()
    try:
        # 1. Load Hybrid Neural HD + Kokoro-82M CPU TTS (~0.5s)
        RT.phase = "Loading Neural HD + Kokoro-82M voice engines..."
        RT.progress = 15
        RT.tts.load()

        # Pre-cache default opening voice lines for instant scenario start
        for sid, spec in SCENARIOS.items():
            init_state = _axes_to_state_dict(spec.initial_axes)
            default_voice = SCENARIO_DEFAULT_VOICES.get(sid, VOICE_CATALOG[0]["id"])
            RT.opening_tts_cache[f"{sid}:{default_voice}"] = RT.tts.synthesize(
                spec.opening_line, voice_id=default_voice, state=init_state
            )

        # 2. Download compact 164 MB fp16 LG-FWT weights from HF Hub
        RT.phase = f"Downloading LG-FWT fast weights ({WEIGHTS_REPO})..."
        RT.progress = 32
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

        # 3. Load Qwen/Qwen3-4B + Lossless Surgical Upcycling into Native LG-FWT (0 hooks!)
        RT.is_cuda = torch.cuda.is_available()
        if RT.is_cuda:
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            RT.device_label = f"{gpu_name} ({vram_gb:.1f} GB, 4-bit NF4 + fp16 fused GEMM)"
            RT.phase = f"Loading Qwen3-4B (4-bit NF4) on {gpu_name}..."
        else:
            cpus = os.cpu_count() or 2
            torch.set_num_threads(cpus)
            RT.device_label = f"CPU ({cpus} cores, bf16 low-mem)"
            RT.phase = f"Loading Qwen3-4B on CPU ({cpus} cores)..."
        RT.progress = 58

        cfg = AffectiveConfig(model_name=BASE_MODEL_NAME, kv_cache_mode="sticky")
        model = AffectiveQwen3ForCausalLM.from_pretrained_v03(cfg, checkpoint_path_or_dir=ckpt_path)
        model.eval()

        RT.phase = "Initializing SQLite session engine..."
        RT.progress = 92
        store = AffectiveSessionStore(db_path=DB_PATH)
        engine = NativeComboRunnerEngine(model, store)

        RT.model = model
        RT.store = store
        RT.engine = engine
        RT.ready = True
        RT.progress = 100
        RT.phase = f"Ready in {time.time() - t0:.1f}s"
        print(f"[Space] READY in {time.time() - t0:.1f}s on {RT.device_label} | TTS={RT.tts.ready}", flush=True)
    except Exception as e:
        RT.error = str(e)
        RT.phase = f"Boot error: {e}"
        print(f"[Space] FATAL BOOT ERROR: {e}", flush=True)
        import traceback

        traceback.print_exc()


@app.on_event("startup")
def on_startup() -> None:
    if os.environ.get("SKIP_MODEL_BOOT") == "1":
        RT.tts.load()
        RT.phase = "Mock/Test mode (SKIP_MODEL_BOOT=1)"
        RT.device_label = "Test mode"
        return
    threading.Thread(target=_load_everything_background, daemon=True).start()


def _axes_to_state_dict(axes8: list[float]) -> Dict[str, Any]:
    vec = torch.zeros(12, dtype=torch.float32)
    vec[: min(8, len(axes8))] = torch.tensor(axes8[:8], dtype=torch.float32)
    return AffectiveState(vector=vec).to_dict()


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/health")
@app.get("/api/status")
def api_status() -> Dict[str, Any]:
    return {
        "status": "ready" if RT.ready else ("error" if RT.error else "loading"),
        "ready": RT.ready,
        "phase": RT.phase,
        "progress": RT.progress,
        "error": RT.error,
        "device": RT.device_label,
        "is_cuda": RT.is_cuda,
        "tts_ready": RT.tts.ready,
        "tts_engine": "neural_hd" if RT.tts.edge_ready else ("kokoro_82m_cpu" if RT.tts.kokoro_ready else "browser_fallback"),
        "model_repo": WEIGHTS_REPO,
        "hook_free": True,
    }


@app.get("/api/voices")
def api_voices() -> Dict[str, Any]:
    return {"voices": VOICE_CATALOG, "defaults": SCENARIO_DEFAULT_VOICES}


@app.get("/api/scenarios")
def api_scenarios() -> Dict[str, Any]:
    items = []
    for spec in SCENARIOS.values():
        d = asdict(spec)
        d["initial_state"] = _axes_to_state_dict(spec.initial_axes)
        d["default_voice"] = SCENARIO_DEFAULT_VOICES.get(spec.id, VOICE_CATALOG[0]["id"])
        items.append(d)
    return {"scenarios": items}


class StartGameRequest(BaseModel):
    scenario_id: str = "gta_cop"
    session_id: Optional[str] = None
    voice_id: Optional[str] = None
    enable_tts: bool = True


@app.post("/api/game/start")
def api_game_start(req: StartGameRequest) -> Dict[str, Any]:
    if req.scenario_id not in SCENARIOS:
        raise HTTPException(status_code=404, detail=f"Unknown scenario '{req.scenario_id}'")
    spec = SCENARIOS[req.scenario_id]
    sid = req.session_id or f"game_{req.scenario_id}_{uuid.uuid4().hex[:8]}"
    init_state_dict = _axes_to_state_dict(spec.initial_axes)
    chosen_voice = req.voice_id or SCENARIO_DEFAULT_VOICES.get(spec.id, VOICE_CATALOG[0]["id"])

    if RT.ready and RT.model is not None and RT.store is not None:
        st = AffectiveLimbicState.init_neutral(
            1, RT.model.config, RT.model.hidden_size, RT.model.mem_dim, RT.model.device
        )
        st.e_t[0, :8] = torch.tensor(spec.initial_axes[:8], device=RT.model.device, dtype=torch.float32)
        history = [
            {"role": "system", "content": spec.system_prompt},
            {"role": "assistant", "content": spec.opening_line},
        ]
        RT.store.save(
            SessionRecord(
                session_id=sid,
                engine="native",
                state_payload=st.to_serializable(),
                history=history,
                last_telemetry={"state": init_state_dict, "latent_jumps": 0, "fast_mem_norm": 0.0},
                turn_count=0,
                updated_at=time.time(),
            )
        )

    RT.meta_by_session[sid] = {"scenario_id": spec.id, "turn": 0, "override_strikes": 0}
    cache_key = f"{spec.id}:{chosen_voice}"
    tts_payload = (
        RT.opening_tts_cache.get(cache_key)
        or (RT.tts.synthesize(spec.opening_line, voice_id=chosen_voice, state=init_state_dict) if req.enable_tts else {"audio_b64": None, "engine": "muted"})
    )

    from affective_llm.config import MechanismsConfig
    from affective_llm.mechanisms import compute_pacing_plan

    init_vec = torch.zeros(12, dtype=torch.float32)
    init_vec[:8] = torch.tensor(spec.initial_axes[:8], dtype=torch.float32)
    init_plan = compute_pacing_plan(AffectiveState(vector=init_vec), MechanismsConfig()).to_dict()

    return {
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
        "tts": tts_payload if req.enable_tts else {"audio_b64": None, "engine": "muted"},
    }


class TurnGameRequest(BaseModel):
    session_id: str
    scenario_id: str
    user_text: str
    voice_id: Optional[str] = None
    enable_tts: bool = True


@app.post("/api/game/turn")
def api_game_turn(req: TurnGameRequest) -> Dict[str, Any]:
    if not RT.ready or RT.engine is None or RT.model is None:
        raise HTTPException(status_code=503, detail=f"Model still loading ({RT.phase}, {RT.progress}%)")
    if req.scenario_id not in SCENARIOS:
        raise HTTPException(status_code=404, detail=f"Unknown scenario '{req.scenario_id}'")

    user_msg = req.user_text.strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    spec = SCENARIOS[req.scenario_id]
    chosen_voice = req.voice_id or SCENARIO_DEFAULT_VOICES.get(spec.id, VOICE_CATALOG[0]["id"])
    meta = RT.meta_by_session.setdefault(
        req.session_id, {"scenario_id": spec.id, "turn": 0, "override_strikes": 0}
    )

    max_toks = 190 if RT.is_cuda else 110

    t0 = time.time()
    with RT.lock, torch.inference_mode():
        res = RT.engine.run_turn(
            session_id=req.session_id,
            user_text=user_msg,
            system_prompt=spec.system_prompt,
            do_sample=True,
            max_new_tokens_cap=max_toks,
        )
    llm_ms = int((time.time() - t0) * 1000)

    tel = res["telemetry"]
    st = tel["state"]
    pacing = tel["pacing"]
    jumps = int(tel.get("latent_jumps", 0))
    fast_mem_norm = float(tel.get("fast_mem_norm", 0.0))

    meta["turn"] = int(meta["turn"]) + 1
    game_eval = evaluate_game_state(
        scenario_id=spec.id,
        turn=meta["turn"],
        user_text=user_msg,
        response_text=res["response"],
        state=st,
        pacing=pacing,
        latent_jumps=jumps,
        override_strikes=int(meta["override_strikes"]),
    )
    meta["override_strikes"] = game_eval["override_strikes"]

    t_tts = time.time()
    tts_payload = (
        RT.tts.synthesize(res["response"], voice_id=chosen_voice, state=st)
        if req.enable_tts
        else {"audio_b64": None, "engine": "muted", "speed": 1.0}
    )
    tts_ms = int((time.time() - t_tts) * 1000)

    return {
        "session_id": req.session_id,
        "response": res["response"],
        "thinking": res["thinking"],
        "voice_id": chosen_voice,
        "state": st,
        "pacing": pacing,
        "latent_jumps": jumps,
        "fast_mem_norm": fast_mem_norm,
        "game": game_eval,
        "tts": tts_payload,
        "timings_ms": {"llm": llm_ms, "tts": tts_ms, "total": llm_ms + tts_ms},
    }

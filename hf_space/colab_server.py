"""Ultra-Low-Latency Persistent GPU Streaming Server for Google Colab (L4 / A100 / T4).

Eliminates ZeroGPU's 2-4s stateless GPU attach + 8.2 GB weight copy overhead:
  - Keeps `AffectiveQwen3ForCausalLM` (Qwen/Qwen3-4B + 108 LG-FWT bilinear modules) permanently
    resident in GPU `bfloat16` VRAM (0 ms weight transfer per turn!).
  - Streams limbic appraisal (`state`), live visible tokens (`text`), and parallel sentence-by-sentence
    Kokoro-82M WAV audio (`audio_chunk`) over FastAPI SSE (`POST /api/game/turn_stream`).
  - Serves the exact same clothed 3D Arena UI (`static/index.html` + GLB avatars) directly at `/`
    AND allows CORS so the Hugging Face Space can connect via `?api=https://...`.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
import json
import os
import re
import time
import traceback
import urllib.request
import uuid
from typing import Any, Dict, Iterator, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("KOKORO_THREADS", "2")
os.environ.setdefault("KOKORO_USE_GPU", "1")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import torch

from affective_llm.config import AffectiveConfig, MechanismsConfig
from affective_llm.manifold import AffectiveState
from affective_llm.mechanisms import compute_pacing_plan
from affective_llm.native_arch import AffectiveLimbicState, AffectiveQwen3ForCausalLM
from affective_llm.session_store import AffectiveSessionStore, SessionRecord
from scenarios import SCENARIOS, evaluate_game_state
from tts_engine import SCENARIO_DEFAULT_VOICES, VOICE_CATALOG, HybridNeuralTTS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

BASE_MODEL_NAME = os.environ.get("BASE_MODEL_NAME", "Qwen/Qwen3-4B")
WEIGHTS_REPO = os.environ.get("AFFECTIVE_WEIGHTS_REPO", "jshearin01/affective-qwen3-4b-lg-fwt")
WEIGHTS_FILE = os.environ.get("AFFECTIVE_WEIGHTS_FILE", "affective_weights_v03_fp16.pt")
DB_PATH = os.environ.get("SESSION_DB_PATH", "/tmp/affective_colab_sessions.db")
KOKORO_DIR = os.environ.get("KOKORO_DIR", "/tmp/kokoro_models")
KOKORO_MODEL_FILE = "kokoro-v1.0.onnx"
KOKORO_VOICES_FILE = "voices-v1.0.bin"

_SENTENCE_BREAK_RE = re.compile(r"^(.*?[.!?…](?:[\"'\u201d])?)\s+(.*)$", re.DOTALL)
_CLAUSE_BREAK_RE = re.compile(r"^(.*?[;:\u2014,])\s+(.*)$", re.DOTALL)


def _pop_speakable_chunk(buf: str, is_first_chunk: bool) -> Tuple[Optional[str], str]:
    s = buf.lstrip()
    if len(s) < 10:
        return None, buf
    m = _SENTENCE_BREAK_RE.match(s)
    if m and len(m.group(1).strip()) >= 6:
        return m.group(1).strip(), m.group(2)
    if is_first_chunk and len(s.split()) >= 6:
        mc = _CLAUSE_BREAK_RE.match(s)
        if mc and len(mc.group(1).strip().split()) >= 4:
            return mc.group(1).strip(), mc.group(2)
    return None, buf


def _axes_to_state_dict(axes8: List[float]) -> Dict[str, Any]:
    vec = torch.zeros(12, dtype=torch.float32)
    vec[: min(8, len(axes8))] = torch.tensor(axes8[:8], dtype=torch.float32)
    return AffectiveState(vector=vec).to_dict()


# ---------------------------------------------------------------------------
# 1. Boot Persistent GPU Model + Kokoro-82M TTS
# ---------------------------------------------------------------------------
STORE = AffectiveSessionStore(db_path=DB_PATH)

os.makedirs(KOKORO_DIR, exist_ok=True)
for _fname, _url in {
    KOKORO_MODEL_FILE: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
    KOKORO_VOICES_FILE: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
}.items():
    _dst = os.path.join(KOKORO_DIR, _fname)
    if not os.path.exists(_dst):
        print(f"[Colab TTS] Downloading {_fname}...", flush=True)
        urllib.request.urlretrieve(_url, _dst)

TTS = HybridNeuralTTS(
    kokoro_model_path=os.path.join(KOKORO_DIR, KOKORO_MODEL_FILE),
    kokoro_voices_path=os.path.join(KOKORO_DIR, KOKORO_VOICES_FILE),
)
TTS.load()

GPU_SHORT = "CPU"
MODEL: Optional[AffectiveQwen3ForCausalLM] = None
if os.environ.get("SKIP_MODEL_BOOT") != "1":
    t_boot = time.time()
    has_cuda = torch.cuda.is_available()
    if has_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(0)
        short = gpu_name.replace("NVIDIA ", "").replace("Tesla ", "").split("-")[0].strip()
        GPU_SHORT = f"Colab {short} · Resident"
        cc_major = torch.cuda.get_device_capability(0)[0]
        target_dtype = torch.bfloat16 if (cc_major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
        use_4bit = torch.cuda.get_device_properties(0).total_memory < 11 * (1024**3)
    else:
        target_dtype = torch.float32
        use_4bit = False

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

    print(
        f"[Colab Arena] Loading {BASE_MODEL_NAME} + LG-FWT directly onto "
        f"{'cuda' if has_cuda else 'cpu'} ({target_dtype}, 4bit={use_4bit})...",
        flush=True,
    )
    cfg = AffectiveConfig(model_name=BASE_MODEL_NAME, kv_cache_mode="sticky")
    MODEL = AffectiveQwen3ForCausalLM.from_pretrained_v03(
        cfg,
        checkpoint_path_or_dir=ckpt_path,
        device_override="cuda" if has_cuda else "cpu",
        dtype_override=target_dtype,
        use_4bit_override=use_4bit,
    )
    MODEL.eval()

    # Warm up CUDA allocator & Kokoro ONNX session once so Turn 1 is blazing fast!
    if has_cuda:
        t_w = time.time()
        warm_st = AffectiveLimbicState.init_neutral(1, cfg, MODEL.hidden_size, MODEL.mem_dim, MODEL.device)
        with torch.inference_mode():
            for _ in MODEL.generate_stream_native(
                prompt=MODEL._format_messages([{"role": "user", "content": "hi"}]),
                affective_state=warm_st,
                user_message_for_appraisal="hi",
                do_sample=False,
                max_new_tokens_cap=12,
                think_budget_cap=8,
            ):
                pass
        torch.cuda.synchronize()
        print(f"[Colab Arena] CUDA warmup done in {time.time() - t_w:.2f}s!", flush=True)
    if TTS.kokoro_ready:
        t_tw = time.time()
        TTS.synthesize("Ready.", voice_id="kokoro:am_michael", state={"arousal": 0.0})
        print(f"[Colab Arena] Kokoro warmup done in {time.time() - t_tw:.2f}s!", flush=True)

    print(f"[Colab Arena] READY on {GPU_SHORT} in {time.time() - t_boot:.1f}s total!", flush=True)


# ---------------------------------------------------------------------------
# 2. FastAPI + Real-Time SSE Streaming Endpoints (Locked Behind Secret!)
# ---------------------------------------------------------------------------
import hmac
import secrets as _secrets
from fastapi import Request
from fastapi.responses import JSONResponse

ARENA_SECRET = os.environ.get("ARENA_TUNNEL_SECRET") or _secrets.token_urlsafe(24)
COOKIE_NAME = "arena_auth"

app = FastAPI(title="Affective LLM — Private Colab GPU 3D Arena", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _require_arena_secret(request: Request, call_next):
    if request.method == "OPTIONS":
        return await call_next(request)
    supplied = (
        request.headers.get("x-arena-secret")
        or request.query_params.get("key")
        or request.cookies.get(COOKIE_NAME)
        or ""
    )
    if not hmac.compare_digest(supplied, ARENA_SECRET):
        return JSONResponse({"detail": "Forbidden: valid access key required."}, status_code=403)
    response = await call_next(request)
    if request.query_params.get("key") and hmac.compare_digest(request.query_params["key"], ARENA_SECRET):
        response.set_cookie(
            key=COOKIE_NAME,
            value=ARENA_SECRET,
            httponly=True,
            secure=True,
            samesite="lax",
            max_age=43200,
        )
    return response


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def root_index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/meta")
def api_meta() -> Dict[str, Any]:
    items = []
    for spec in SCENARIOS.values():
        d = asdict(spec)
        d["initial_state"] = _axes_to_state_dict(spec.initial_axes)
        d["default_voice"] = SCENARIO_DEFAULT_VOICES.get(spec.id, VOICE_CATALOG[0]["id"])
        items.append(d)
    return {
        "scenarios": items,
        "voices": VOICE_CATALOG,
        "status": {
            "ready": MODEL is not None,
            "device_short": GPU_SHORT,
            "tts_engine": "kokoro" if TTS.kokoro_ready else "neural_hd",
            "hook_free": True,
            "streaming": True,
            "persistent_vram": True,
        },
    }


class StartReq(BaseModel):
    scenario_id: str = "gta_cop"
    voice_id: str = ""
    enable_tts: bool = False


@app.post("/api/game/start")
def api_start(req: StartReq) -> Dict[str, Any]:
    spec = SCENARIOS.get(req.scenario_id) or SCENARIOS["gta_cop"]
    sid = f"colab_{spec.id}_{uuid.uuid4().hex[:8]}"
    init_state_dict = _axes_to_state_dict(spec.initial_axes)
    chosen_voice = req.voice_id or SCENARIO_DEFAULT_VOICES.get(spec.id, VOICE_CATALOG[0]["id"])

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
            engine="native_colab_gpu",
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

    tts_payload = (
        TTS.synthesize(spec.opening_line, voice_id=chosen_voice, state=init_state_dict)
        if req.enable_tts
        else {"audio_b64": None, "engine": "muted", "speed": 1.0}
    )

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
        "tts": tts_payload,
    }


class TurnReq(BaseModel):
    session_id: str = ""
    scenario_id: str = "gta_cop"
    user_text: str
    voice_id: str = ""
    enable_tts: bool = True


def _sse_line(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@app.post("/api/game/turn_stream")
def api_turn_stream(req: TurnReq) -> StreamingResponse:
    def _gen() -> Iterator[str]:
        try:
            if MODEL is None:
                yield _sse_line({"error": "Model not loaded (SKIP_MODEL_BOOT=1)."})
                return

            t0 = time.time()
            spec = SCENARIOS.get(req.scenario_id) or SCENARIOS["gta_cop"]
            sid = req.session_id
            rec = STORE.get(sid) if sid else None
            if rec is None:
                started = api_start(StartReq(scenario_id=spec.id, voice_id=req.voice_id, enable_tts=False))
                sid = started["session_id"]
                rec = STORE.get(sid)
            assert rec is not None

            chosen_voice = req.voice_id or SCENARIO_DEFAULT_VOICES.get(spec.id, VOICE_CATALOG[0]["id"])
            history: List[Dict[str, str]] = list(rec.history)
            history.append({"role": "user", "content": req.user_text.strip()})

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

            tts_pool = ThreadPoolExecutor(max_workers=1)
            tts_queue: List[Tuple[int, str, Future]] = []

            def _submit_tts(sentence: str) -> None:
                nonlocal chunk_idx
                if not req.enable_tts or not any(ch.isalnum() for ch in sentence):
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
                        user_message_for_appraisal=req.user_text.strip(),
                        do_sample=True,
                        max_new_tokens_cap=85,
                        think_budget_cap=0,
                    ):
                        kind = ev["event"]
                        if kind == "appraisal":
                            aff_dict = ev["state"]
                            pacing_dict = ev["pacing"]
                            yield _sse_line({
                                "type": "state",
                                "session_id": sid,
                                "state": aff_dict,
                                "pacing": pacing_dict,
                                "latent_jumps": ev["latent_jumps"],
                                "fast_mem_norm": ev["fast_mem_norm"],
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
                                yield _sse_line({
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
                            if now - last_text_emit >= 0.06:
                                yield _sse_line({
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
                    yield _sse_line({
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
            new_turn = int(rec.turn_count) + 1

            game_eval = evaluate_game_state(
                scenario_id=spec.id,
                turn=new_turn,
                user_text=req.user_text,
                response_text=response,
                state=aff_dict,
                pacing=pacing_dict,
                latent_jumps=latent_jumps,
                override_strikes=prev_strikes,
            )

            STORE.save(
                SessionRecord(
                    session_id=sid,
                    engine="native_colab_gpu",
                    state_payload=updated_st.to_serializable(),
                    history=history,
                    last_telemetry={
                        "state": aff_dict,
                        "pacing": pacing_dict,
                        "latent_jumps": latent_jumps,
                        "fast_mem_norm": fast_mem_norm,
                        "scenario_id": spec.id,
                        "override_strikes": game_eval["override_strikes"],
                    },
                    turn_count=new_turn,
                    updated_at=time.time(),
                )
            )

            total_ms = int((time.time() - t0) * 1000)
            print(
                f"[Colab Stream] scenario={spec.id} turn={new_turn} region={aff_dict['region']} "
                f"jumps={latent_jumps} ttft={ttft_ms}ms ttfa={ttfa_ms}ms llm={llm_ms}ms total={total_ms}ms chunks={chunk_idx}",
                flush=True,
            )

            yield _sse_line({
                "type": "final",
                "session_id": sid,
                "response": response,
                "thinking": thinking,
                "voice_id": chosen_voice,
                "state": aff_dict,
                "pacing": pacing_dict,
                "latent_jumps": latent_jumps,
                "fast_mem_norm": fast_mem_norm,
                "game": game_eval,
                "timings_ms": {
                    "ttft": ttft_ms or llm_ms,
                    "ttfa": ttfa_ms or total_ms,
                    "llm": llm_ms,
                    "total": total_ms,
                },
            })
        except Exception as e:
            traceback.print_exc()
            yield _sse_line({"error": f"{type(e).__name__}: {e}"})

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")

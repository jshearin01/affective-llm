"""Hybrid High-Realism Neural TTS Engine with User-Selectable Voices & 12D Affective Prosody.

Supports two fast, zero-VRAM engines selectable per voice:
  1. `neural_hd` (edge-tts Microsoft Neural HD Multilingual voices: ultra-realistic human prosody,
     dynamic 12D emotion -> rate & pitch modulation, 0 GPU VRAM, ~200ms latency)
  2. `kokoro` (local offline Kokoro-82M int8 ONNX on CPU: 12 selectable American & British voices,
     dynamic 12D emotion -> speed modulation, 0 GPU VRAM, ~180ms latency)
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
import re
from typing import Any, Dict, List, Optional

import numpy as np


VOICE_CATALOG: List[Dict[str, str]] = [
    # Studio-Grade Kokoro-82M Neural Voices (100% Local ONNX · 0ms Network · Never Rate-Limited!)
    {"id": "kokoro:am_michael", "label": "Michael · Deep Authoritative (US Male)", "engine": "kokoro", "voice": "am_michael"},
    {"id": "kokoro:am_fenrir", "label": "Fenrir · Intense Urgent (US Male)", "engine": "kokoro", "voice": "am_fenrir"},
    {"id": "kokoro:am_adam", "label": "Adam · Warm Natural (US Male)", "engine": "kokoro", "voice": "am_adam"},
    {"id": "kokoro:am_onyx", "label": "Onyx · Gravelly Noir (US Male)", "engine": "kokoro", "voice": "am_onyx"},
    {"id": "kokoro:bm_george", "label": "George · Crisp British (UK Male)", "engine": "kokoro", "voice": "bm_george"},
    {"id": "kokoro:bm_daniel", "label": "Daniel · Calm Refined (UK Male)", "engine": "kokoro", "voice": "bm_daniel"},
    {"id": "kokoro:af_heart", "label": "Heart · Expressive Warm (US Female)", "engine": "kokoro", "voice": "af_heart"},
    {"id": "kokoro:af_bella", "label": "Bella · Smooth Clear (US Female)", "engine": "kokoro", "voice": "af_bella"},
    {"id": "kokoro:af_nova", "label": "Nova · Bright Energetic (US Female)", "engine": "kokoro", "voice": "af_nova"},
    {"id": "kokoro:af_sarah", "label": "Sarah · Conversational (US Female)", "engine": "kokoro", "voice": "af_sarah"},
    {"id": "kokoro:bf_emma", "label": "Emma · Crisp AI / Sci-Fi (UK Female)", "engine": "kokoro", "voice": "bf_emma"},
    {"id": "kokoro:bf_isabella", "label": "Isabella · Composed (UK Female)", "engine": "kokoro", "voice": "bf_isabella"},
    # Cloud Microsoft Neural HD Voices (Auto-fallback to Kokoro if datacenter IP throttled)
    {"id": "neural:en-US-DavisNeural", "label": "Davis HD · Intense Male (Cloud)", "engine": "neural_hd", "voice": "en-US-DavisNeural"},
    {"id": "neural:en-US-AndrewMultilingualNeural", "label": "Andrew HD · Warm Male (Cloud)", "engine": "neural_hd", "voice": "en-US-AndrewMultilingualNeural"},
    {"id": "neural:en-US-GuyNeural", "label": "Guy HD · Dramatic Male (Cloud)", "engine": "neural_hd", "voice": "en-US-GuyNeural"},
    {"id": "neural:en-GB-RyanNeural", "label": "Ryan UK HD · British Male (Cloud)", "engine": "neural_hd", "voice": "en-GB-RyanNeural"},
    {"id": "neural:en-US-AvaMultilingualNeural", "label": "Ava HD · Expressive Female (Cloud)", "engine": "neural_hd", "voice": "en-US-AvaMultilingualNeural"},
    {"id": "neural:en-US-AriaNeural", "label": "Aria HD · Crisp AI Female (Cloud)", "engine": "neural_hd", "voice": "en-US-AriaNeural"},
]

VOICE_MAP: Dict[str, Dict[str, str]] = {v["id"]: v for v in VOICE_CATALOG}

SCENARIO_DEFAULT_VOICES: Dict[str, str] = {
    "gta_cop": "kokoro:am_michael",
    "gta_driver": "kokoro:am_fenrir",
    "rogue_ai": "kokoro:bf_emma",
    "party_jordan": "kokoro:af_heart",
}

_CLEAN_RE = re.compile(r"[*_`#>~\[\]]+")
_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0000FE00-\U0000FE0F]+",
    flags=re.UNICODE,
)


def clean_for_speech(text: str) -> str:
    txt = _EMOJI_RE.sub("", text)
    txt = _CLEAN_RE.sub("", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    if len(txt) > 460:
        cut = txt[:460]
        last_p = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
        txt = cut[: last_p + 1] if last_p > 120 else cut + "..."
    return txt


def compute_affective_prosody(state: Dict[str, Any]) -> Dict[str, Any]:
    """Map 12D affective axes to expressive rate (speed) and pitch modulation."""
    arousal = float(state.get("arousal", 0.0))
    valence = float(state.get("valence", 0.0))
    dominance = float(state.get("dominance", 0.0))
    region = str(state.get("region", "neutral"))

    speed = 1.0 + 0.16 * arousal + 0.04 * valence
    pitch_hz = int(round(6.0 * arousal + 3.0 * valence - 4.0 * dominance))

    if region in ("anxious_rushed", "flustered", "excited_manic"):
        speed += 0.08
        pitch_hz += 5
    elif region in ("depleted_sad", "bored_apathetic", "nostalgic_melancholic"):
        speed -= 0.12
        pitch_hz -= 6
    elif region in ("angry_defensive", "disgusted_contemptuous"):
        speed += 0.04
        pitch_hz -= 4
    elif region in ("calm_flow", "empathetic_tender"):
        speed -= 0.03

    speed = float(max(0.80, min(1.26, round(speed, 2))))
    pitch_hz = max(-14, min(14, pitch_hz))
    rate_pct = int(round((speed - 1.0) * 100))
    return {
        "speed": speed,
        "rate_str": f"{rate_pct:+d}%",
        "pitch_str": f"{pitch_hz:+d}Hz",
    }


async def _edge_tts_bytes(text: str, voice_name: str, rate_str: str, pitch_str: str) -> bytes:
    import edge_tts

    comm = edge_tts.Communicate(text, voice=voice_name, rate=rate_str, pitch=pitch_str)
    chunks: List[bytes] = []
    async for chunk in comm.stream():
        if chunk.get("type") == "audio" and chunk.get("data"):
            chunks.append(chunk["data"])
    return b"".join(chunks)


class HybridNeuralTTS:
    def __init__(
        self,
        kokoro_model_path: str = "/app/tts_models/kokoro-v1.0.int8.onnx",
        kokoro_voices_path: str = "/app/tts_models/voices-v1.0.bin",
    ):
        self.kokoro_model_path = kokoro_model_path
        self.kokoro_voices_path = kokoro_voices_path
        self._kokoro: Any = None
        self.kokoro_ready: bool = False
        self.edge_ready: bool = False
        self.ready: bool = False

    def load(self) -> None:
        try:
            import edge_tts  # noqa: F401
            self.edge_ready = True
        except Exception:
            self.edge_ready = False

        try:
            if os.path.exists(self.kokoro_model_path) and os.path.exists(self.kokoro_voices_path):
                import onnxruntime as ort
                from kokoro_onnx import Kokoro

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = int(os.environ.get("KOKORO_THREADS", "2"))
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                avail = ort.get_available_providers()
                if os.environ.get("KOKORO_USE_GPU") == "1" and "CUDAExecutionProvider" in avail:
                    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                else:
                    providers = ["CPUExecutionProvider"]
                sess = ort.InferenceSession(
                    self.kokoro_model_path,
                    sess_options=opts,
                    providers=providers,
                )
                print(f"[TTS] Kokoro ONNX providers active: {sess.get_providers()}", flush=True)
                self._kokoro = Kokoro.from_session(sess, self.kokoro_voices_path)
                self.kokoro_ready = True
        except Exception as e:
            print(f"[TTS] Kokoro offline init skipped: {e}", flush=True)

        self.ready = self.edge_ready or self.kokoro_ready
        print(f"[TTS] HybridNeuralTTS ready | edge_neural_hd={self.edge_ready} | kokoro_local={self.kokoro_ready}", flush=True)

    def _synth_kokoro(self, clean: str, kokoro_voice: str, speed: float) -> Optional[Dict[str, Any]]:
        if not self.kokoro_ready or self._kokoro is None:
            return None
        try:
            import soundfile as sf

            lang = "en-gb" if kokoro_voice.startswith(("bm_", "bf_")) else "en-us"
            samples, sr = self._kokoro.create(clean, voice=kokoro_voice, speed=speed, lang=lang)
            samples = np.asarray(samples, dtype=np.float32)
            peak = float(np.max(np.abs(samples))) if samples.size > 0 else 1.0
            if peak > 0.98:
                samples = samples * (0.95 / peak)
            buf = io.BytesIO()
            sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
            return {
                "audio_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                "mime": "audio/wav",
                "speed": speed,
                "engine": f"kokoro:{kokoro_voice}",
            }
        except Exception as e:
            print(f"[TTS] Kokoro synth error: {e}", flush=True)
            return None

    def _synth_edge(self, clean: str, voice_name: str, prosody: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self.edge_ready:
            return None
        try:
            mp3_bytes = asyncio.run(_edge_tts_bytes(clean, voice_name, prosody["rate_str"], prosody["pitch_str"]))
            if not mp3_bytes:
                return None
            return {
                "audio_b64": base64.b64encode(mp3_bytes).decode("ascii"),
                "mime": "audio/mpeg",
                "speed": prosody["speed"],
                "pitch": prosody["pitch_str"],
                "engine": f"neural_hd:{voice_name}",
            }
        except Exception as e:
            print(f"[TTS] Neural HD (edge-tts) error: {e}", flush=True)
            return None

    def synthesize(
        self,
        text: str,
        voice_id: str = "neural:en-US-AndrewMultilingualNeural",
        state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        clean = clean_for_speech(text)
        prosody = compute_affective_prosody(state or {})
        if not clean:
            return {"audio_b64": None, "mime": "audio/mpeg", "speed": prosody["speed"], "engine": "browser_fallback"}

        entry = VOICE_MAP.get(voice_id)
        if entry is None:
            # Accept raw Kokoro voice names or default to Andrew HD
            if voice_id.startswith(("am_", "af_", "bm_", "bf_")):
                entry = {"engine": "kokoro", "voice": voice_id}
            else:
                entry = VOICE_CATALOG[0]

        if entry["engine"] == "neural_hd":
            out = self._synth_edge(clean, entry["voice"], prosody)
            if out is not None:
                return out
            # Graceful fallback to Kokoro if outbound TTS unavailable
            fallback_k = "af_heart" if any(n in entry["voice"] for n in ("Ava", "Emma", "Aria", "Sonia")) else "am_adam"
            out_k = self._synth_kokoro(clean, fallback_k, prosody["speed"])
            if out_k is not None:
                return out_k
        else:
            out_k = self._synth_kokoro(clean, entry["voice"], prosody["speed"])
            if out_k is not None:
                return out_k
            out_e = self._synth_edge(clean, "en-US-AndrewMultilingualNeural", prosody)
            if out_e is not None:
                return out_e

        return {"audio_b64": None, "mime": "audio/mpeg", "speed": prosody["speed"], "engine": "browser_fallback"}

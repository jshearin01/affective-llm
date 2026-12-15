"""Ultra-fast CPU Kokoro-82M ONNX TTS engine with 12D affective speed/prosody modulation.

Runs 100% on CPU (~150-250ms per reply) so it NEVER competes with GPU LLM VRAM or compute.
"""

from __future__ import annotations

import base64
import io
import os
import re
from typing import Any, Dict, Optional

import numpy as np


_CLEAN_RE = re.compile(r"[*_`#>~\[\]]+")
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "]+",
    flags=re.UNICODE,
)


def clean_for_speech(text: str) -> str:
    txt = _EMOJI_RE.sub("", text)
    txt = _CLEAN_RE.sub("", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    # Keep spoken turns snappy (< 420 chars) for ultra-low latency
    if len(txt) > 440:
        cut = txt[:440]
        last_p = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
        txt = cut[: last_p + 1] if last_p > 120 else cut + "..."
    return txt


def compute_affective_speech_speed(state: Dict[str, Any]) -> float:
    """Map 12D affective axes directly to expressive Kokoro-82M playback speed."""
    arousal = float(state.get("arousal", 0.0))
    valence = float(state.get("valence", 0.0))
    region = str(state.get("region", "neutral"))

    speed = 1.0 + 0.16 * arousal + 0.04 * valence
    if region in ("anxious_rushed", "flustered", "excited_manic"):
        speed += 0.07
    elif region in ("depleted_sad", "bored_apathetic", "nostalgic_melancholic"):
        speed -= 0.10
    elif region in ("calm_flow", "empathetic_tender"):
        speed -= 0.03
    return float(max(0.80, min(1.26, round(speed, 2))))


class KokoroCPUTTS:
    def __init__(
        self,
        model_path: str = "/app/tts_models/kokoro-v1.0.int8.onnx",
        voices_path: str = "/app/tts_models/voices-v1.0.bin",
    ):
        self.model_path = model_path
        self.voices_path = voices_path
        self._kokoro: Any = None
        self.ready: bool = False
        self.error: Optional[str] = None

    def load(self) -> None:
        try:
            if not (os.path.exists(self.model_path) and os.path.exists(self.voices_path)):
                self.error = "Kokoro model files not found; browser speech fallback active."
                return
            from kokoro_onnx import Kokoro

            self._kokoro = Kokoro(self.model_path, self.voices_path)
            self.ready = True
            print("[TTS] Kokoro-82M int8 ONNX loaded cleanly on CPU!", flush=True)
        except Exception as e:
            self.error = f"Kokoro TTS unavailable ({e}); browser speech fallback active."
            print(f"[TTS] {self.error}", flush=True)

    def synthesize_b64_wav(
        self,
        text: str,
        voice: str = "af_heart",
        state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        clean = clean_for_speech(text)
        speed = compute_affective_speech_speed(state or {})
        if not self.ready or self._kokoro is None or not clean:
            return {"audio_b64": None, "sample_rate": 24000, "speed": speed, "engine": "browser_fallback"}
        try:
            import soundfile as sf

            samples, sr = self._kokoro.create(clean, voice=voice, speed=speed, lang="en-us")
            # Normalize gently and encode compact PCM_16 WAV
            samples = np.asarray(samples, dtype=np.float32)
            peak = float(np.max(np.abs(samples))) if samples.size > 0 else 1.0
            if peak > 0.98:
                samples = samples * (0.95 / peak)
            buf = io.BytesIO()
            sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return {"audio_b64": b64, "sample_rate": int(sr), "speed": speed, "engine": "kokoro_82m_cpu"}
        except Exception as e:
            print(f"[TTS] Synthesis error: {e}", flush=True)
            return {"audio_b64": None, "sample_rate": 24000, "speed": speed, "engine": "browser_fallback"}

"""Agent-side speech recognition: silero VAD (from faster-whisper) -> Whisper on 8 kHz phone audio.

Backends:
  LocalASR        faster-whisper (CTranslate2, CPU int8). Default `small.en`; `large-v3-turbo`
                  (mobiuslabsgmbh/faster-whisper-large-v3-turbo) for accuracy.
  OpenAICompatASR any /v1/audio/transcriptions server (e.g. vLLM serving whisper-large-v3).
"""
from __future__ import annotations

import io
import time

import numpy as np
import soundfile as sf
from faster_whisper.vad import VadOptions, get_speech_timestamps

from .dsp import PHONE_SR, resample

ASR_SR = 16000
HOTWORDS = None  # a hotword prompt made Whisper drop punctuation and casing, which the NLU uses
MODEL_ALIASES = {"large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo"}


def vad_segments(audio16: np.ndarray) -> list[tuple[int, int]]:
    # threshold 0.3: silero under-detects band-limited 8 kHz mu-law speech at the default 0.5
    opts = VadOptions(threshold=0.3, min_silence_duration_ms=400, speech_pad_ms=200, min_speech_duration_ms=200)
    return [(t["start"], t["end"]) for t in get_speech_timestamps(audio16, opts)]


class LocalASR:
    def __init__(self, model: str = "small.en", compute_type: str = "int8", hotwords: str | None = HOTWORDS):
        from faster_whisper import WhisperModel

        self.name = f"faster-whisper:{model}"
        self.model = WhisperModel(MODEL_ALIASES.get(model, model), device="cpu", compute_type=compute_type)
        self.hotwords = hotwords
        self.calls, self.secs, self.audio_s = 0, 0.0, 0.0

    def _decode(self, audio16: np.ndarray) -> str:
        segs, _ = self.model.transcribe(audio16, language="en", beam_size=5, vad_filter=False,
                                        condition_on_previous_text=False, without_timestamps=True,
                                        hotwords=self.hotwords)
        return " ".join(s.text.strip() for s in segs).strip()

    def transcribe(self, audio8k: np.ndarray) -> str:
        """VAD first; only speech regions reach Whisper (silence/hold audio costs no ASR)."""
        a16 = resample(audio8k, PHONE_SR, ASR_SR)
        segs = vad_segments(a16)
        if not segs:
            return ""
        gap = np.zeros(int(0.25 * ASR_SR), dtype=np.float32)
        speech = np.concatenate([x for s, e in segs for x in (a16[s:e], gap)])
        t0 = time.time()
        text = self._decode(speech)
        self.calls += 1
        self.secs += time.time() - t0
        self.audio_s += len(speech) / ASR_SR
        return text


class OpenAICompatASR:
    """`vllm serve openai/whisper-large-v3` (or any compatible server)."""

    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY"):
        import httpx

        self.name = f"openai-asr:{model}"
        self.client = httpx.Client(base_url=base_url.rstrip("/"), timeout=120,
                                   headers={"Authorization": f"Bearer {api_key}"})
        self.model = model
        self.calls, self.secs, self.audio_s = 0, 0.0, 0.0

    def transcribe(self, audio8k: np.ndarray) -> str:
        a16 = resample(audio8k, PHONE_SR, ASR_SR)
        if not vad_segments(a16):
            return ""
        buf = io.BytesIO()
        sf.write(buf, a16, ASR_SR, format="WAV", subtype="PCM_16")
        t0 = time.time()
        r = self.client.post("/audio/transcriptions", data={"model": self.model, "language": "en", "prompt": HOTWORDS},
                             files={"file": ("utt.wav", buf.getvalue(), "audio/wav")})
        r.raise_for_status()
        self.calls += 1
        self.secs += time.time() - t0
        return r.json()["text"].strip()

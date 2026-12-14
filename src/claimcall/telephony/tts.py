"""Text-to-speech with macOS `say`, cached on disk, rendered onto an 8 kHz phone line."""
from __future__ import annotations

import hashlib
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from ..numbers import MONTHS
from .dsp import PHONE_SR, phone_line

SAY_SR = 22050
CACHE = Path.home() / ".cache" / "claimcall" / "tts"


def speakable(text: str) -> str:
    """Make IDs and codes read the way a person reads them on the phone."""
    t = re.sub(r"\b([A-Z]{2})-(\d{1,3})\b", lambda m: " ".join(m.group(1)) + " " + m.group(2), text)   # CO-197
    t = re.sub(r"(?<![$\d,.])\b(\d{5,})\b", lambda m: " ".join(m.group(1)), t)                       # long IDs
    t = re.sub(r"\b(\d{2})/(\d{2})/(\d{4})\b",
               lambda m: f"{MONTHS[int(m.group(1)) - 1].capitalize()} {int(m.group(2))}, {m.group(3)}", t)
    t = t.replace("#", " pound").replace("*", " star")
    return t


def say_wav(text: str, voice: str, rate: int = 175) -> tuple[np.ndarray, int]:
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{voice}|{rate}|{text}".encode()).hexdigest()[:20]
    path = CACHE / f"{key}.wav"
    if not path.exists():
        with tempfile.TemporaryDirectory() as tmp:
            tmpf = Path(tmp) / "x.wav"
            subprocess.run(["say", "-v", voice, "-r", str(rate), "--file-format=WAVE",
                            f"--data-format=LEI16@{SAY_SR}", "-o", str(tmpf), text], check=True)
            tmpf.replace(path)
    audio, sr = sf.read(path, dtype="float32")
    return (audio if audio.ndim == 1 else audio.mean(axis=1)), sr


def synth_phone(text: str, voice: str, rate: int = 175, snr_db: float | None = 35.0, seed: int = 0) -> np.ndarray:
    """TTS -> resample to 8 kHz -> 300-3400 Hz -> line hiss -> mu-law round trip. Returns 8 kHz float."""
    audio, sr = say_wav(speakable(text), voice, rate)
    return phone_line(audio, sr, snr_db=snr_db, seed=seed)


__all__ = ["synth_phone", "speakable", "PHONE_SR"]

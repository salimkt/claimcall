"""AudioLine: the full voice loop on a simulated phone line.

payer text --say TTS--> 8 kHz, 300-3400 Hz, mu-law round trip --> recording
                                                        \\--> agent: silero VAD -> Whisper -> text
agent text --say TTS--> 8 kHz mu-law --> recording (payer sim receives the text; see README)
agent DTMF --> dual tones, mu-law --> recording --> Goertzel detector --> payer sim gets the digits

The whole call is written to one 8 kHz mono WAV plus a timestamped transcript.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf

from ..payer_sim.ivr import Out
from ..payer_sim.sim import PayerSim
from .base import Heard, TranscriptEntry
from .dsp import PHONE_SR, dtmf_decode, dtmf_tones, mulaw_decode, mulaw_encode, silence
from .tts import synth_phone


class AudioLine:
    def __init__(self, sim: PayerSim, asr, agent_voice: str = "Samantha", snr_db: float | None = 35.0):
        self.sim, self.asr, self.agent_voice, self.snr_db = sim, asr, agent_voice, snr_db
        self.q: deque[Out] = deque()
        self.chunks: list[np.ndarray] = []
        self.n = 0
        self.transcript: list[TranscriptEntry] = []
        self.closed = False
        self.seed = 0

    @property
    def clock(self) -> float:
        return self.n / PHONE_SR

    def _append(self, audio: np.ndarray) -> float:
        start = self.clock
        self.chunks.append(audio.astype(np.float32))
        self.n += len(audio)
        return start

    def _log(self, t: float, who: str, text: str, heard: str | None = None, dur: float = 0.0, **meta) -> None:
        self.transcript.append(TranscriptEntry(round(t, 2), who, text, heard, round(dur, 2), meta))

    def _hear_payer(self, o: Out) -> str:
        self.seed += 1
        audio = synth_phone(o.text, o.voice or "Kathy", snr_db=self.snr_db, seed=self.seed)
        t = self._append(np.concatenate([audio, silence(0.3)]))
        heard = self.asr.transcribe(audio)
        self._log(t, o.speaker, o.text, heard, len(audio) / PHONE_SR)
        return heard

    def dial(self, number: str) -> None:
        self._log(0.0, "system", f"dialing {number} (simulated)")
        self._append(silence(2.0))
        self.q.extend(self.sim.connect())

    def listen(self, timeout_s: float) -> Heard:
        if self.closed:
            return Heard("hangup")
        if not self.q:
            outs, el = self.sim.silence(timeout_s)
            chunk = silence(el)
            self._append(chunk)
            self.q.extend(outs)
            if not outs:
                return Heard("silence", seconds=el)
        texts, speaker = [], None
        while self.q and self.q[0].kind in ("say", "pause"):
            o = self.q[0]
            if o.kind == "say" and speaker is not None and o.speaker != speaker:
                break
            self.q.popleft()
            if o.kind == "pause":
                self._append(silence(o.seconds))
                continue
            speaker = o.speaker
            texts.append(self._hear_payer(o))
        if texts:
            return Heard("speech", " ".join(t for t in texts if t))
        o = self.q.popleft()
        if o.kind == "hangup":
            self.closed = True
            self._log(self.clock, "system", "payer hung up")
            return Heard("hangup")
        return Heard("silence")

    def send_dtmf(self, digits: str) -> None:
        tones = mulaw_decode(mulaw_encode(dtmf_tones(digits)))
        t = self._append(np.concatenate([silence(0.2), tones]))
        detected = dtmf_decode(tones)
        self._log(t, "dtmf", digits, heard=detected, dur=len(tones) / PHONE_SR)
        if detected:
            self.q.extend(self.sim.dtmf(detected))

    def say(self, text: str) -> None:
        self.seed += 1
        audio = synth_phone(text, self.agent_voice, snr_db=None, seed=self.seed)
        t = self._append(np.concatenate([silence(0.25), audio, silence(0.2)]))
        self._log(t, "agent", text, dur=len(audio) / PHONE_SR)
        self.q.extend(self.sim.speech(text))

    def hangup(self) -> None:
        if not self.closed:
            self._log(self.clock, "system", "agent hung up")
        self.closed = True
        self.sim.hangup()

    def save(self, wav_path: Path) -> None:
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        audio = np.concatenate(self.chunks) if self.chunks else np.zeros(1, np.float32)
        sf.write(wav_path, np.clip(audio, -1, 1), PHONE_SR, subtype="PCM_16")
        lines = []
        for e in self.transcript:
            who = {"ivr": "IVR", "hold": "HOLD", "rep": "REP", "agent": "AGENT", "dtmf": "DTMF", "system": "--"}[e.who]
            heard = f"\n{'':>18}(agent heard: {e.heard})" if e.heard is not None and e.heard != e.text else ""
            lines.append(f"[{int(e.t // 60):02d}:{e.t % 60:05.2f}] {who:>6}: {e.text}{heard}")
        wav_path.with_suffix(".transcript.txt").write_text("\n".join(lines) + "\n")
        wav_path.with_suffix(".transcript.json").write_text(json.dumps([asdict(e) for e in self.transcript], indent=2))

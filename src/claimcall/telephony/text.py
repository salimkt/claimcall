"""TextLine: the payer simulator speaks text; the agent 'hears' it through an ASR noise model.

A virtual clock advances with speech length (2.6 words/s), keypresses and silence, so handle
time is meaningful without real audio. Used for large evals.
"""
from __future__ import annotations

from collections import deque

from ..payer_sim.ivr import Out
from ..payer_sim.sim import PayerSim
from .base import Heard, TranscriptEntry
from .noise import NoiseModel

WORDS_PER_S = 2.6
DTMF_S = 0.25


def speech_seconds(text: str) -> float:
    return round(0.4 + len(text.split()) / WORDS_PER_S, 2)


class TextLine:
    def __init__(self, sim: PayerSim, noise: NoiseModel | None = None):
        self.sim = sim
        self.noise = noise or NoiseModel("none")
        self._clock = 0.0
        self.q: deque[Out] = deque()
        self.transcript: list[TranscriptEntry] = []
        self.closed = False

    @property
    def clock(self) -> float:
        return self._clock

    def _log(self, who: str, text: str, heard: str | None = None, dur: float = 0.0, **meta) -> None:
        self.transcript.append(TranscriptEntry(round(self._clock, 2), who, text, heard, dur, meta))

    # payer -> agent -----------------------------------------------------------------------
    def _hear_payer(self, o: Out) -> str:
        """Render one payer utterance onto the line; return what the agent's ASR produced."""
        dur = speech_seconds(o.text)
        heard = self.noise.apply(o.text)
        self._log(o.speaker, o.text, heard, dur)
        self._clock += dur
        return heard

    def dial(self, number: str) -> None:
        self._log("system", f"dialing {number} (simulated)")
        self._clock += 3.0  # ringing
        self.q.extend(self.sim.connect())

    def listen(self, timeout_s: float) -> Heard:
        if self.closed:
            return Heard("hangup")
        if not self.q:
            outs, el = self.sim.silence(timeout_s)
            self._clock += el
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
                self._clock += o.seconds
                continue
            speaker = o.speaker
            texts.append(self._hear_payer(o))
        if texts:
            return Heard("speech", " ".join(t for t in texts if t))
        o = self.q.popleft()
        if o.kind == "hangup":
            self.closed = True
            self._log("system", "payer hung up")
            return Heard("hangup")
        return Heard("silence")

    # agent -> payer -----------------------------------------------------------------------
    def send_dtmf(self, digits: str) -> None:
        self._log("dtmf", digits, dur=DTMF_S * len(digits))
        self._clock += DTMF_S * len(digits)
        self.q.extend(self.sim.dtmf(digits))

    def say(self, text: str) -> None:
        dur = speech_seconds(text)
        self._log("agent", text, dur=dur)
        self._clock += dur
        self.q.extend(self.sim.speech(text))

    def hangup(self) -> None:
        if not self.closed:
            self._log("system", "agent hung up")
        self.closed = True
        self.sim.hangup()

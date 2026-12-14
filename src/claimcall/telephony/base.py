"""Line abstraction between the caller agent and whatever is on the other end.

The agent only ever sees `Heard` events and calls `send_dtmf`, `say`, `listen`, `hangup`.
Implementations: TextLine (fast text-sim), AudioLine (TTS -> 8 kHz mu-law -> VAD -> ASR),
and TwilioMediaStreamLine (real PSTN via Twilio Media Streams; documented stub).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol


@dataclass
class Heard:
    kind: Literal["speech", "silence", "hangup"]
    text: str = ""
    seconds: float = 0.0


@dataclass
class TranscriptEntry:
    t: float                  # seconds from call start
    who: str                  # ivr | hold | rep | agent | dtmf | system
    text: str                 # what was actually said / pressed
    heard: str | None = None  # what the agent's ASR produced (payer side only)
    dur: float = 0.0
    meta: dict = field(default_factory=dict)


class Line(Protocol):
    transcript: list[TranscriptEntry]

    @property
    def clock(self) -> float: ...

    def dial(self, number: str) -> None: ...

    def listen(self, timeout_s: float) -> Heard: ...

    def send_dtmf(self, digits: str) -> None: ...

    def say(self, text: str) -> None: ...

    def hangup(self) -> None: ...

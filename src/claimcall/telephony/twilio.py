"""Twilio Media Streams adapter: how a real phone line plugs into the same agent.

STATUS: documented stub. Nothing in this repo places a real call, and the evals never touch
the network. The message codec below is real and unit-tested; the websocket session is a sketch
of the production wiring.

Call flow
---------
1. Place the outbound call with the Twilio REST API and point it at a bidirectional stream:

       client.calls.create(
           to=payer_phone, from_=CALLER_ID, record=False,
           twiml='<Response><Connect><Stream url="wss://agent.example.com/media"/></Connect></Response>')

2. Twilio opens a websocket and sends JSON frames:
       {"event": "connected"}
       {"event": "start", "start": {"streamSid": "MZ...", "callSid": "CA...",
                                    "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1}}}
       {"event": "media", "media": {"track": "inbound", "timestamp": "960", "payload": "<base64 mu-law, 20 ms>"}}
       {"event": "stop"}
3. To speak, send mu-law 8 kHz back on the same socket, followed by a mark so we know when
   playback finished:
       {"event": "media", "streamSid": sid, "media": {"payload": "<base64 mu-law>"}}
       {"event": "mark", "streamSid": sid, "mark": {"name": "utt-7"}}
   Barge-in: when the payer starts talking over us, send {"event": "clear", "streamSid": sid}.
4. DTMF to an IVR: send the tones in-band as media frames (dsp.dtmf_tones; what this repo's
   simulator decodes with Goertzel), or update the call with <Play digits="w1234#"/>.

Production notes: run the websocket server next to the ASR/LLM (latency budget ~800 ms per
turn), sign a BAA with the telephony and model vendors, keep `record=False` unless audio
retention is approved, and pass only the minimum PHI the payer asks for (see README).
"""
from __future__ import annotations

import base64
import json
from collections import deque

import numpy as np

from ..payer_sim.ivr import Out  # noqa: F401  (same event vocabulary as the simulator)
from .base import Heard, TranscriptEntry
from .dsp import PHONE_SR, dtmf_tones, mulaw_decode, mulaw_encode

FRAME_MS = 20
FRAME_BYTES = PHONE_SR * FRAME_MS // 1000  # 160 mu-law bytes per 20 ms frame


# ---- message codec (pure functions, tested) ------------------------------------------------

def media_messages(stream_sid: str, audio8k: np.ndarray, mark: str | None = None) -> list[str]:
    """Encode 8 kHz float audio into Twilio outbound `media` frames (+ optional `mark`)."""
    ulaw = mulaw_encode(audio8k)
    msgs = [json.dumps({"event": "media", "streamSid": stream_sid,
                        "media": {"payload": base64.b64encode(ulaw[i:i + FRAME_BYTES]).decode()}})
            for i in range(0, len(ulaw), FRAME_BYTES)]
    if mark:
        msgs.append(json.dumps({"event": "mark", "streamSid": stream_sid, "mark": {"name": mark}}))
    return msgs


def parse_message(raw: str) -> tuple[str, dict, np.ndarray | None]:
    """Decode one inbound Twilio frame -> (event, message, audio8k or None)."""
    msg = json.loads(raw)
    ev = msg.get("event", "")
    if ev == "media" and msg.get("media", {}).get("track", "inbound") == "inbound":
        return ev, msg, mulaw_decode(base64.b64decode(msg["media"]["payload"]))
    return ev, msg, None


def clear_message(stream_sid: str) -> str:
    return json.dumps({"event": "clear", "streamSid": stream_sid})


# ---- streaming endpointing -----------------------------------------------------------------

class Endpointer:
    """Groups 20 ms inbound frames into utterances: speech until `end_silence_ms` of quiet.

    A real deployment would run silero VAD per 32 ms window; an energy gate keeps this stub
    dependency-free. Output utterances go to the same ASR as the audio simulator.
    """

    def __init__(self, end_silence_ms: int = 700, energy_db: float = -45.0):
        self.end_frames = end_silence_ms // FRAME_MS
        self.gate = 10 ** (energy_db / 20)
        self.buf: list[np.ndarray] = []
        self.quiet = 0
        self.active = False

    def push(self, frame: np.ndarray) -> np.ndarray | None:
        loud = float(np.sqrt(np.mean(frame ** 2))) > self.gate
        if loud:
            self.active, self.quiet = True, 0
        elif self.active:
            self.quiet += 1
        if self.active:
            self.buf.append(frame)
        if self.active and self.quiet >= self.end_frames:
            utt = np.concatenate(self.buf)
            self.buf, self.active, self.quiet = [], False, 0
            return utt
        return None


# ---- Line implementation (sketch; not executed) -----------------------------------------------

class TwilioMediaStreamLine:
    """Implements the same Line protocol as TextLine/AudioLine over a Twilio websocket.

    `ws` is any object with blocking `send(str)` / `recv() -> str` (e.g. websockets.sync).
    `tts(text) -> 8 kHz float` and `asr.transcribe(8 kHz float) -> str` are the same
    components used by AudioLine.
    """

    def __init__(self, ws, tts, asr):
        self.ws, self.tts, self.asr = ws, tts, asr
        self.sid: str | None = None
        self.samples = 0
        self.transcript: list[TranscriptEntry] = []
        self.endpointer = Endpointer()
        self.pending: deque[np.ndarray] = deque()
        self.closed = False
        self._marks = 0

    @property
    def clock(self) -> float:
        return self.samples / PHONE_SR

    def dial(self, number: str) -> None:
        raise NotImplementedError("Place the call with the Twilio REST API (see module docstring); "
                                  "this repo never dials real numbers.")

    def _pump(self, timeout_s: float) -> np.ndarray | None:
        waited = 0.0
        while waited < timeout_s:
            ev, msg, audio = parse_message(self.ws.recv())
            if ev == "start":
                self.sid = msg["start"]["streamSid"]
            elif ev == "stop":
                self.closed = True
                return None
            elif audio is not None:
                self.samples += len(audio)
                waited += len(audio) / PHONE_SR
                utt = self.endpointer.push(audio)
                if utt is not None:
                    return utt
        return None

    def listen(self, timeout_s: float) -> Heard:
        if self.closed:
            return Heard("hangup")
        utt = self._pump(timeout_s)
        if self.closed:
            return Heard("hangup")
        if utt is None:
            return Heard("silence", seconds=timeout_s)
        text = self.asr.transcribe(utt)
        self.transcript.append(TranscriptEntry(round(self.clock, 2), "payer", text, text))
        return Heard("speech", text)

    def _play(self, audio8k: np.ndarray) -> None:
        self._marks += 1
        for m in media_messages(self.sid, audio8k, mark=f"utt-{self._marks}"):
            self.ws.send(m)

    def send_dtmf(self, digits: str) -> None:
        self.transcript.append(TranscriptEntry(round(self.clock, 2), "dtmf", digits))
        self._play(dtmf_tones(digits))

    def say(self, text: str) -> None:
        self.transcript.append(TranscriptEntry(round(self.clock, 2), "agent", text))
        self._play(self.tts(text))

    def hangup(self) -> None:
        self.closed = True  # then: client.calls(call_sid).update(status="completed")

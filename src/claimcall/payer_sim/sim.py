"""PayerSim: one simulated phone call to a fictional payer (IVR -> hold -> representative)."""
from __future__ import annotations

import random

from .config import PayerConfig
from .ivr import IVR, Out, SimLog
from .rep import Rep
from .truth import ClaimTruth, Provider, SimSettings


class PayerSim:
    """Reactive payer side. Inputs: DTMF digits, caller speech (text), silence. Output: Out events."""

    def __init__(self, payer: PayerConfig, claim: ClaimTruth, provider: Provider, settings: SimSettings):
        self.p, self.claim, self.provider, self.s = payer, claim, provider, settings
        self.rng = random.Random(settings.seed)
        self.log = SimLog()
        self.ivr = IVR(payer, claim, provider, settings, self.rng, self.log)
        self.mode = "ivr"          # ivr | hold | rep | ended
        self.hold_left = 0.0
        self.since_msg = 0.0
        self.msg_i = 0
        self.rep: Rep | None = None
        self.next_rep_transfer = False

    # ---- mode switches --------------------------------------------------------------------
    def _after_ivr(self, outs: list[Out]) -> list[Out]:
        if self.ivr.handoff == "hold":
            self._start_hold(self.s.hold_s)
        elif self.ivr.handoff == "rep":
            outs = outs + self._new_rep()
        elif self.ivr.handoff == "hangup":
            self.mode = "ended"
            self.log.ended_by = "ivr"
        return outs

    def _start_hold(self, seconds: float) -> None:
        self.mode = "hold"
        self.hold_left = seconds
        self.since_msg = 0.0

    def _new_rep(self) -> list[Out]:
        if self.next_rep_transfer:
            verify = ["caller_name", "claim_number"]
        else:
            verify = self.p.rep.verify if self.log.ivr_authenticated else self.p.rep.verify_without_ivr
        self.rep = Rep(self.p, self.claim, self.provider, self.s, self.rng, self.log, verify,
                       is_transfer=self.next_rep_transfer, exclude=tuple(self.log.reps))
        self.mode = "rep"
        return self.rep.greet()

    def _after_rep(self, outs: list[Out]) -> list[Out]:
        if self.rep and self.rep.transfer_now:
            self.log.transferred = True
            self.next_rep_transfer = True
            self.rep.transfer_now = False
            self._start_hold(self.s.transfer_hold_s)
        elif any(o.kind == "hangup" for o in outs):
            self.mode = "ended"
            self.log.ended_by = self.log.ended_by or "rep"
        return outs

    # ---- inputs ---------------------------------------------------------------------------
    def connect(self) -> list[Out]:
        return self._after_ivr(self.ivr.start())

    def dtmf(self, digits: str) -> list[Out]:
        if self.mode == "ivr":
            return self._after_ivr(self.ivr.dtmf(digits))
        return []   # keypresses on hold or with a rep are ignored

    def speech(self, text: str) -> list[Out]:
        if self.mode == "ivr":
            return self._after_ivr(self.ivr.speech(text))
        if self.mode == "rep" and self.rep:
            return self._after_rep(self.rep.hear(text))
        return []

    def silence(self, seconds: float) -> tuple[list[Out], float]:
        """Advance time by up to `seconds`; returns (events, seconds actually elapsed)."""
        if self.mode == "ivr":
            outs, el = self.ivr.silence(seconds)
            return self._after_ivr(outs), el
        if self.mode == "hold":
            step = min(seconds, self.hold_left, self.p.hold.interval_s - self.since_msg)
            step = max(step, 0.0)
            self.hold_left -= step
            self.since_msg += step
            self.log.hold_s += step
            if self.hold_left <= 1e-6:
                return self._new_rep(), step
            if self.since_msg >= self.p.hold.interval_s - 1e-6:
                self.since_msg = 0.0
                msg = self.p.hold.messages[self.msg_i % len(self.p.hold.messages)]
                self.msg_i += 1
                # the announcement itself takes time out of the hold
                spoken = 0.4 + len(msg.split()) / 2.6
                self.hold_left = max(0.0, self.hold_left - spoken)
                self.log.hold_s += spoken
                return [Out("say", msg, "hold", self.p.ivr_voice)], step
            return [], step
        if self.mode == "rep" and self.rep:
            outs, el = self.rep.silence(seconds)
            return self._after_rep(outs), el
        return [], seconds

    def hangup(self) -> None:
        if self.mode != "ended":
            self.log.ended_by = self.log.ended_by or "caller"
        self.mode = "ended"

    @property
    def ended(self) -> bool:
        return self.mode == "ended"

    @property
    def final_rep(self) -> str | None:
        return self.log.reps[-1] if self.log.reps else None

    @property
    def final_reference(self) -> str | None:
        return self.log.references[-1] if self.log.references else None

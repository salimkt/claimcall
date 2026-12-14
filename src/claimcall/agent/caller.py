"""The caller agent: listen -> (IVR navigator | rep dialogue) -> tool call, until the call ends."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from ..models import ClaimStatus, WorklistRow
from ..telephony.base import Heard, Line, TranscriptEntry
from .dialog import RepDialog
from .ivr_nav import HOLD_RE, REP_RE, IVRNavigator
from .nlu import NAME_RE, detect_requests

# Tool surface, in OpenAI function-calling format. The default policy calls these
# deterministically; the same schema lets an LLM planner drive the call instead.
TOOL_SPECS = [
    {"type": "function", "function": {"name": "get_claim", "description": "Load the worklist row for the claim being worked.",
                                      "parameters": {"type": "object", "properties": {"claim_id": {"type": "string"}}, "required": ["claim_id"]}}},
    {"type": "function", "function": {"name": "send_dtmf", "description": "Press keypad digits (0-9, *, #) on the open call.",
                                      "parameters": {"type": "object", "properties": {"digits": {"type": "string", "pattern": "^[0-9*#]+$"}}, "required": ["digits"]}}},
    {"type": "function", "function": {"name": "say", "description": "Speak a sentence to the IVR or representative.",
                                      "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "wait_on_hold", "description": "Keep listening silently while on hold.",
                                      "parameters": {"type": "object", "properties": {"max_seconds": {"type": "number"}}}}},
    {"type": "function", "function": {"name": "record_outcome", "description": "Write the validated ClaimStatus back to the worklist.",
                                      "parameters": {"type": "object", "properties": {"status": {"type": "object"}}, "required": ["status"]}}},
    {"type": "function", "function": {"name": "hangup", "description": "End the call.", "parameters": {"type": "object", "properties": {}}}},
]


class CallTools:
    """The only way the agent touches the phone line or the worklist. Every call is logged."""

    def __init__(self, line: Line, row: WorklistRow):
        self.line, self.row = line, row
        self.calls: list[dict] = []
        self.outcome: ClaimStatus | None = None

    def _log(self, name: str, **args) -> None:
        self.calls.append({"t": round(self.line.clock, 2), "tool": name, "args": args})

    def get_claim(self, claim_id: str) -> WorklistRow:
        self._log("get_claim", claim_id=claim_id)
        assert claim_id == self.row.claim_id
        return self.row

    def send_dtmf(self, digits: str) -> None:
        assert re.fullmatch(r"[0-9*#]+", digits), digits
        self._log("send_dtmf", digits=digits)
        self.line.send_dtmf(digits)

    def say(self, text: str) -> None:
        self._log("say", text=text)
        self.line.say(text)

    def wait_on_hold(self, max_seconds: float = 30.0) -> Heard:
        return self.line.listen(max_seconds)

    def record_outcome(self, status: ClaimStatus) -> ClaimStatus:
        self._log("record_outcome", status=status.status.value, needs_review=status.needs_review)
        self.outcome = status
        return status

    def hangup(self) -> None:
        self._log("hangup")
        self.line.hangup()


@dataclass
class CallResult:
    status: ClaimStatus
    transcript: list[TranscriptEntry]
    tool_calls: list[dict]
    dialog_log: list = field(default_factory=list)
    wall_s: float = 0.0


STRONG_REP_RE = re.compile(r"\b([Mm]y name is|[Tt]his is) [A-Z][a-z]+\b")


class CallerAgent:
    def __init__(self, nlu, readback: bool = True, max_hold_s: float = 45 * 60, max_actions: int = 80):
        self.nlu, self.readback = nlu, readback
        self.max_hold_s, self.max_actions = max_hold_s, max_actions

    def run(self, row: WorklistRow, line: Line) -> CallResult:
        t0 = time.time()
        tools = CallTools(line, row)
        claim = tools.get_claim(row.claim_id)
        nav = IVRNavigator(claim)
        dm = RepDialog(claim, self.nlu, self.readback)
        phase, hold_s, actions, failure = "ivr", 0.0, 0, None
        hold_start: float | None = None
        hold_from_rep = False   # a rep put us on hold: whatever speaks next (not a hold message) is a rep

        def set_phase(new: str) -> None:
            nonlocal phase, hold_s, hold_start
            if new == "hold" and phase != "hold":
                hold_start = line.clock
            if phase == "hold" and new != "hold" and hold_start is not None:
                hold_s += line.clock - hold_start
                hold_start = None
            phase = new

        line.dial(claim.payer_phone)
        while True:
            if actions >= self.max_actions:
                failure = "turn_limit"
                break
            if phase == "hold":
                heard = tools.wait_on_hold(30.0)
            else:
                heard = line.listen(6.0 if phase == "rep" else 4.0)
            if heard.kind == "hangup":
                if not dm.closing_sent:
                    failure = "payer_hung_up" if phase == "rep" else "ivr_hung_up"
                break
            if phase == "hold" and hold_s + (line.clock - hold_start) > self.max_hold_s:
                failure = "hold_timeout"
                break
            if heard.kind == "silence":
                if phase == "rep":
                    r = dm.on_silence()
                    if r.say:
                        tools.say(r.say)
                        actions += 1
                    if r.hangup:
                        failure = "rep_unresponsive"
                        break
                continue
            text = heard.text
            if phase == "hold" and not HOLD_RE.search(text) and (
                    REP_RE.search(text) or NAME_RE.search(text) or detect_requests(text) or hold_from_rep
                    or re.search(r"are you (still )?there|hello\?", text, re.I)):
                set_phase("rep")
            elif phase == "ivr" and STRONG_REP_RE.search(text):
                set_phase("rep")
            if phase == "hold":
                continue  # hold announcements
            if phase == "ivr":
                act = nav.decide(text)
                if act.kind == "dtmf":
                    tools.send_dtmf(act.value)
                    actions += 1
                elif act.kind == "say":
                    tools.say(act.value)
                    actions += 1
                elif act.kind == "hold":
                    set_phase("hold")
                continue
            reply = dm.on_rep(text)
            if reply.hold:
                set_phase("hold")
                hold_from_rep = True
                continue
            if reply.say:
                tools.say(reply.say)
                actions += 1
            if reply.hangup:
                break
        set_phase("ended")
        tools.hangup()
        payer_utts = [e.heard or e.text for e in line.transcript if e.who in ("ivr", "rep", "hold")]
        status = dm.build_status(duration_s=line.clock, hold_s=hold_s, turns=actions, failure=failure,
                                 payer_utterances=payer_utts)
        tools.record_outcome(status)
        return CallResult(status, list(line.transcript), tools.calls, dm.log, round(time.time() - t0, 2))

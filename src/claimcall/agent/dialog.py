"""Dialogue manager for the live-representative part of the call.

Division of labour:
  * the NLU (rules or LLM) turns each rep utterance into facts / requests / confirmations;
  * this checklist decides what to say next: answer verification questions with the minimum
    PHI requested, read back every identifier and amount, ask for whatever is still missing,
    and close the call only when the checklist for the claim's status is complete.

The LLM never decides that the call is finished and never invents what to disclose.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import date

from ..grounding import ground
from ..models import ClaimState, ClaimStatus, WorklistRow
from ..nextaction import next_action
from ..numbers import say_date, say_money, spaced_digits
from .nlu import NLUContext, NLUResult, coerce_fact

AGENT_NAME = "Ava"
REPEAT_RE = re.compile(r"say that again|repeat that|didn't (catch|get) that|come again|pardon", re.I)
STILL_THERE_RE = re.compile(r"are you (still )?there|hello\?", re.I)
ANYTHING_ELSE_RE = re.compile(r"anything else", re.I)
MAX_ASK = 3
MAX_READBACK = 3
READBACK_SLOTS = ("check_eft_number", "paid_amount", "paid_date", "carc_codes", "call_reference")

QUESTIONS = {
    "status": "What's the current status of the claim?",
    "paid_amount": "What was the paid amount?",
    "check_eft_number": "Was that paid by check or EFT, and what's the check or EFT trace number?",
    "paid_date": "What date was the payment issued?",
    "carc_codes": "What are the denial reason code and remark code?",
    "rarc_codes": "Was there a remark code on the denial?",
    "denial_reason": "Can you tell me the reason for the denial?",
    "pending_reason": "What is the claim pending for?",
    "call_reference": "Can I get a reference number for this call?",
    "rep_name": "And may I have your name, please?",
}
LABEL = {
    "status": "claim status", "paid_amount": "paid amount", "check_eft_number": "check or EFT number",
    "paid_date": "payment date", "carc_codes": "reason codes", "rarc_codes": "remark code", "denial_reason": "denial reason",
    "pending_reason": "pending reason", "call_reference": "reference number", "rep_name": "name",
}


@dataclass
class Reply:
    say: str | None = None
    hangup: bool = False
    wait: bool = False
    hold: bool = False


@dataclass
class TurnLog:
    rep: str
    parsed: dict
    reply: str | None
    source: str


class RepDialog:
    def __init__(self, row: WorklistRow, nlu, readback: bool = True, call_date: date | None = None):
        self.row, self.nlu, self.readback = row, nlu, readback
        self.call_date = call_date or date.today()
        self.facts: dict = {}
        self.confirmed: set[str] = set()
        self.unconfirmed: set[str] = set()
        self.asked: Counter = Counter()
        self.rb_tries: Counter = Counter()
        self.rb_unanswered: Counter = Counter()
        self.awaiting: str | None = None
        self.expecting: str | None = None
        self.intro_done = False
        self.purpose_stated = False
        self.closing_sent = False
        self.disclosed: list[str] = []
        self.rep_utts: list[str] = []
        self.last_agent = ""
        self.log: list[TurnLog] = []
        self.silences = 0
        self.clarify = 0

    # ---- what we say ----------------------------------------------------------------------
    def intro(self) -> str:
        name = self.facts.get("rep_name")
        hi = f"Hi {name}," if name else "Hi,"
        return (f"{hi} this is {AGENT_NAME}, an automated assistant calling on behalf of the billing office "
                f"at {self.row.provider_name}.")

    def purpose(self) -> str:
        self.purpose_stated = True
        self._disclose("claim_number", "dos")
        return (f"I'm calling to check the status of a claim. The claim number is {spaced_digits(self.row.claim_number)}, "
                f"date of service {say_date(self.row.dos)}.")

    def _disclose(self, *items: str) -> None:
        for i in items:
            if i not in self.disclosed:
                self.disclosed.append(i)

    def answer(self, req: str) -> str | None:
        r = self.row
        self._disclose(req)
        cb = "".join(c for c in r.callback_number if c.isdigit())[1:]
        return {
            "caller_name": f"My name is {AGENT_NAME}.",
            "npi": f"The NPI is {spaced_digits(r.npi)}.",
            "tin": f"The tax ID is {spaced_digits(r.tin)}.",
            "patient_name": f"The patient is {r.patient_first} {r.patient_last}.",
            "dob": f"The date of birth is {say_date(r.dob)}.",
            "member_id": f"The member ID is {spaced_digits(r.member_id)}.",
            "claim_number": f"The claim number is {spaced_digits(r.claim_number)}.",
            "dos": f"The date of service is {say_date(r.dos)}.",
            "billed_amount": f"The billed amount is {say_money(r.billed_amount)}.",
            "callback_number": f"The callback number is {spaced_digits(cb[:3])}, {spaced_digits(cb[3:6])}, {spaced_digits(cb[6:])}.",
        }.get(req)

    def readback_text(self, slot: str) -> str:
        v = self.facts[slot]
        if slot == "paid_amount":
            return f"Just to confirm, the paid amount is {say_money(v)}, is that right?"
        if slot == "call_reference":
            return f"Let me read back the reference number: {spaced_digits(v)}. Is that correct?"
        if slot == "paid_date":
            return f"And to confirm, the payment was issued on {say_date(v)}, is that correct?"
        if slot == "carc_codes":
            rarc = self.facts.get("rarc_codes")
            tail = f" with remark code {' '.join(rarc)}" if rarc else (" with no remark code" if rarc == [] else "")
            return f"Just to confirm, the reason code is {' '.join(v)}{tail}, is that correct?"
        method = self.facts.get("payment_method")
        label = {"check": "check number", "eft": "EFT trace number"}.get(method, "check or EFT number")
        return f"Let me read that back. The {label} is {spaced_digits(v)}. Is that correct?"

    # ---- state ----------------------------------------------------------------------------
    def required(self) -> list[str]:
        st = self.facts.get("status")
        need = ["status"]
        if st == ClaimState.PAID:
            need += ["paid_amount", "check_eft_number", "paid_date"]
        elif st == ClaimState.DENIED:
            need += ["carc_codes", "rarc_codes", "denial_reason"]
        elif st == ClaimState.PENDING:
            need += ["pending_reason"]
        return need + ["call_reference", "rep_name"]

    def next_missing(self) -> str | None:
        for s in self.required():
            if s not in self.facts and self.asked[s] < MAX_ASK:
                return s
        return None

    def _plausible(self, slot: str, v) -> bool:
        """Cheap sanity checks that catch mis-heard values before they reach the worklist."""
        if slot == "paid_date":
            return self.row.dos <= v <= self.call_date
        if slot == "paid_amount":
            return 0 < v <= self.row.billed_amount
        return True

    def _merge(self, res: NLUResult) -> set[str]:
        changed = set()
        for slot, raw in res.facts.items():
            v = coerce_fact(slot, raw)
            if v is None or not self._plausible(slot, v):
                continue
            if slot in self.confirmed and slot != self.awaiting and v != self.facts.get(slot):
                continue  # a confirmed value only changes through a read-back correction
            if self.facts.get(slot) != v:
                changed.add(slot)
            self.facts[slot] = v
        return changed

    # ---- turn handling -----------------------------------------------------------------------
    def on_rep(self, text: str) -> Reply:
        self.rep_utts.append(text)
        self.silences = 0
        if not text.strip():
            # the rep spoke but ASR produced nothing (often a one-word "Correct."): ask, don't guess
            if self.closing_sent:
                return Reply(hangup=True)
            self.clarify += 1
            if self.awaiting and self.clarify <= 2:
                say = "Sorry, I didn't catch that. " + self.readback_text(self.awaiting)
            else:
                say = "Sorry, I didn't catch that. Could you repeat that?"
            self.log.append(TurnLog(text, {"facts": {}, "requests": [], "confirm": None, "waiting": False,
                                           "transfer": False}, say, "empty-asr"))
            self.last_agent = say
            return Reply(say=say)
        ctx = NLUContext(last_agent=self.last_agent, expecting=self.expecting, awaiting_readback=self.awaiting)
        res = self.nlu.parse(text, ctx)
        reply = self._decide(res)
        self.log.append(TurnLog(text, {"facts": {k: str(v) for k, v in res.facts.items()}, "requests": res.requests,
                                       "confirm": res.confirm, "waiting": res.waiting, "transfer": res.transfer},
                                reply.say, res.source))
        if reply.say:
            self.last_agent = reply.say
        return reply

    def _decide(self, res: NLUResult) -> Reply:
        if res.transfer:
            self.facts.pop("rep_name", None)
            self.intro_done, self.expecting, self.awaiting = False, None, None
            return Reply(hold=True)
        if re.search(r"please hold|please stay on the line", self.rep_utts[-1], re.I) and not res.facts \
                and not res.requests:
            # the rep put us on hold, maybe a transfer the ASR garbled: whoever picks up may be someone else
            self.facts.pop("rep_name", None)
            return Reply(hold=True)
        if self.closing_sent:
            return Reply(hangup=True)
        changed = self._merge(res)
        parts: list[str] = []

        if self.awaiting:
            slot = self.awaiting
            if slot in changed:  # correction: read the new value back
                self.rb_tries[slot] += 1
                if self.rb_tries[slot] <= MAX_READBACK:
                    return Reply(say=self.readback_text(slot))
                self.unconfirmed.add(slot)
                self.awaiting = None
            elif res.confirm is True:
                self.confirmed.add(slot)
                self.awaiting = None
            elif res.confirm is False:
                self.facts.pop(slot, None)
                self.awaiting = None
                self.expecting = slot
                return Reply(say=f"Sorry, could you repeat the {LABEL[slot]}?")
            elif not res.requests and not res.waiting:
                self.rb_unanswered[slot] += 1
                if self.rb_unanswered[slot] <= 1:
                    return Reply(say="Sorry, I didn't catch that. " + self.readback_text(slot))
                self.unconfirmed.add(slot)
                self.awaiting = None

        if not self.intro_done:
            parts.append(self.intro())
            self.intro_done = True
            res.requests = [r for r in res.requests if r != "caller_name"]
        for r in res.requests:
            if r == "purpose":
                parts.append(self.purpose())
            else:
                a = self.answer(r)
                if a:
                    parts.append(a)
        if parts:
            return Reply(say=" ".join(parts))
        said = self.rep_utts[-1]
        if res.waiting and not STILL_THERE_RE.search(said):
            return Reply(wait=True)
        if REPEAT_RE.search(said) and self.last_agent and not res.facts:
            self.clarify += 1
            if self.clarify <= 2:
                return Reply(say=self.last_agent)
        prefix = "Yes, I'm still here. " if STILL_THERE_RE.search(said) else ""
        if res.unclear and not prefix and not ANYTHING_ELSE_RE.search(said) and not self.awaiting:
            self.clarify += 1
            if self.clarify <= 2:
                return Reply(say="I'm sorry, the line cut out. Could you repeat that?")
        self.clarify = 0

        if self.readback and not self.awaiting:
            for slot in READBACK_SLOTS:
                if slot in self.facts and slot not in self.confirmed and slot not in self.unconfirmed:
                    self.awaiting = slot
                    self.rb_tries[slot] += 1
                    return Reply(say=self.readback_text(slot))

        if "status" not in self.facts and not self.purpose_stated:
            return Reply(say=self.purpose())
        slot = self.next_missing()
        if slot:
            again = self.asked[slot] > 0
            self.asked[slot] += 1
            self.expecting = slot
            q = QUESTIONS[slot]
            if again:
                q = f"Sorry, I didn't catch that. {q}"
            elif res.reply and not res.facts:
                q = f"{res.reply} {q}"
            return Reply(say=prefix + q)
        self.closing_sent = True
        self.expecting = None
        return Reply(say=prefix + "That's everything I needed. Thank you for your help, have a great day.")

    def on_silence(self) -> Reply:
        self.silences += 1
        if self.silences == 3:
            return Reply(say="Hello, are you still there?")
        if self.silences >= 6:
            return Reply(hangup=True)
        return Reply(wait=True)

    # ---- result ---------------------------------------------------------------------------
    def build_status(self, *, duration_s: float, hold_s: float, turns: int, failure: str | None,
                     payer_utterances: list[str]) -> ClaimStatus:
        f = self.facts
        status = f.get("status", ClaimState.UNKNOWN)
        st = ClaimStatus(
            claim_id=self.row.claim_id, payer_id=self.row.payer_id, status=status,
            paid_amount=f.get("paid_amount") if status == ClaimState.PAID else None,
            payment_method=f.get("payment_method") if status == ClaimState.PAID else None,
            check_eft_number=f.get("check_eft_number") if status == ClaimState.PAID else None,
            paid_date=f.get("paid_date") if status == ClaimState.PAID else None,
            carc_codes=f.get("carc_codes", []) if status == ClaimState.DENIED else [],
            rarc_codes=f.get("rarc_codes", []) if status == ClaimState.DENIED else [],
            denial_reason=f.get("denial_reason") if status == ClaimState.DENIED else None,
            pending_reason=f.get("pending_reason") if status == ClaimState.PENDING else None,
            call_reference=f.get("call_reference"),
            rep_name=f.get("rep_name"),
            call_outcome="failed" if failure else "completed",
            failure_reason=failure,
            call_duration_s=round(duration_s, 1), hold_s=round(hold_s, 1), turns=turns,
            phi_disclosed=list(self.disclosed),
        )
        st.next_action = next_action(st.status, st.carc_codes, st.pending_reason, call_failed=status == ClaimState.UNKNOWN)
        st.grounding = ground(st, payer_utterances)
        for fld, ok in st.grounding.items():
            if not ok:
                st._flag(f"ungrounded: {fld}")
        if failure:
            st._flag(f"call failed: {failure}")
        for m in st.missing_required():
            st._flag(f"missing: {m}")
        for s in sorted(self.unconfirmed):
            if getattr(st, s, None):
                st._flag(f"read-back not confirmed: {s}")
        if self.awaiting and getattr(st, self.awaiting, None):
            st._flag(f"read-back not confirmed: {self.awaiting}")
        return st

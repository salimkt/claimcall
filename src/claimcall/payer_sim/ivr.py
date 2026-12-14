"""YAML-driven IVR engine: menus, keypad/speech entry, read-back confirmation, re-prompts."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from datetime import date

from ..numbers import digits_of, say_date, say_money, spaced_digits
from .config import Node, Option, PayerConfig
from .truth import ClaimTruth, Provider, SimSettings

NO_INPUT_TIMEOUT_S = 7.0


@dataclass
class Out:
    """Something the payer side emits onto the line."""

    kind: str                 # say | pause | hangup
    text: str = ""
    speaker: str = "ivr"      # ivr | hold | rep
    voice: str = ""
    seconds: float = 0.0


@dataclass
class SimLog:
    path: list[str] = field(default_factory=list)
    inputs: int = 0
    invalid: int = 0
    wrong_branches: int = 0
    no_input: int = 0
    reentries: int = 0
    ivr_authenticated: bool = False
    lookup_found: bool | None = None
    hold_s: float = 0.0
    reps: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    told: list[str] = field(default_factory=list)   # facts the rep actually spoke
    transferred: bool = False
    disconnected: bool = False
    ended_by: str | None = None

    @property
    def nav_errors(self) -> int:
        return self.invalid + self.wrong_branches + self.no_input + self.reentries

    def nav_error_rate(self) -> float:
        return self.nav_errors / max(1, self.inputs + self.no_input)


def fmt_date(d: date, fmt: str) -> str:
    return {"MMDDYYYY": d.strftime("%m%d%Y"), "YYYYMMDD": d.strftime("%Y%m%d"),
            "MMDDYY": d.strftime("%m%d%y")}[fmt]


class IVR:
    def __init__(self, payer: PayerConfig, claim: ClaimTruth, provider: Provider,
                 settings: SimSettings, rng: random.Random, log: SimLog):
        self.p, self.claim, self.provider, self.s, self.rng, self.log = payer, claim, provider, settings, rng, log
        self.node_id: str = payer.start
        self.retries = 0
        self.buffer = ""
        self.no_input_s = 0.0
        self.awaiting_confirm = False
        self.collected: dict[str, str] = {}
        self.attempts: dict[str, int] = {}
        self.handoff: str | None = None   # "hold" | "hangup" once the IVR is done
        self.keymap = self._shuffle_keys() if settings.ivr_variant == "shuffled" else {}

    # ---- variants -----------------------------------------------------------------------
    def _shuffle_keys(self) -> dict[str, dict[str, str]]:
        """Menu options 'have changed': permute the digit keys of every menu (not 0/9/*)."""
        maps = {}
        for nid, n in self.p.nodes.items():
            if n.type != "menu":
                continue
            keys = [o.key for o in n.options if o.key and o.key in "12345678" and o.key != n.repeat_key]
            if len(keys) < 2:
                continue
            perm = keys[:]
            while perm == keys:
                self.rng.shuffle(perm)
            maps[nid] = dict(zip(keys, perm))
        return maps

    def _key(self, nid: str, o: Option) -> str | None:
        return self.keymap.get(nid, {}).get(o.key, o.key)

    def _prompt(self, nid: str, n: Node) -> str:
        text = n.prompt
        m = self.keymap.get(nid)
        if m:
            text = re.sub(r"\b([1-8])\b", lambda x: m.get(x.group(1), x.group(1)), text)
        return text

    # ---- traversal ----------------------------------------------------------------------
    def say(self, text: str) -> Out:
        return Out("say", text, "ivr", self.p.ivr_voice)

    def start(self) -> list[Out]:
        outs = self.enter(self.p.start)
        if self.s.ivr_variant == "shuffled" and "changed" not in outs[0].text:
            outs.insert(1, self.say("Please listen carefully, as our menu options have changed."))
        return outs

    def enter(self, nid: str) -> list[Out]:
        outs: list[Out] = []
        for _ in range(20):
            self.node_id, n = nid, self.p.nodes[nid]
            self.log.path.append(nid)
            self.retries, self.buffer, self.no_input_s, self.awaiting_confirm = 0, "", 0.0, False
            if n.type == "message":
                outs.append(self.say(n.prompt))
                nid = n.next
            elif n.type == "lookup":
                found = self._lookup(n.by)
                self.log.lookup_found = found
                self.log.ivr_authenticated = found
                nid = n.found if found else n.not_found
            elif n.type == "readout":
                outs.append(self.say(self._readout(n)))
                nid = n.next
            elif n.type in ("menu", "collect"):
                outs.append(self.say(self._prompt(nid, n)))
                return outs
            elif n.type == "hold":
                self.handoff = "hold"
                return outs
            elif n.type == "rep":
                self.handoff = "rep"
                return outs
            elif n.type == "hangup":
                outs.append(self.say(n.prompt))
                outs.append(Out("hangup"))
                self.handoff = "hangup"
                return outs
        raise RuntimeError("IVR loop without input node")

    def _lookup(self, by: list[str]) -> bool:
        if not self.claim.on_file:
            return False
        return all(self.collected.get(f) == self._expected(f, self._fmt_for(f)) for f in by)

    def _fmt_for(self, f: str) -> str | None:
        for n in self.p.nodes.values():
            if n.type == "collect" and n.field == f:
                return n.fmt
        return None

    def _expected(self, f: str, fmt: str | None) -> str:
        c, p = self.claim, self.provider
        return {
            "npi": p.npi, "tin": p.tin, "claim_number": c.claim_number,
            "member_id_digits": re.sub(r"\D", "", c.member_id),
            "dob": fmt_date(c.dob, fmt or "MMDDYYYY"), "dos": fmt_date(c.dos, fmt or "MMDDYYYY"),
        }[f]

    def _readout(self, n: Node) -> str:
        c = self.claim
        tpl = n.templates.get(c.status.value, "")
        ctx = {
            "processed_date": say_date(c.processed_date) if c.processed_date else "",
            "paid_date": say_date(c.paid_date) if c.paid_date else "",
            "received_date": say_date(c.received_date) if c.received_date else "",
            "paid_amount": say_money(c.paid_amount) if c.paid_amount is not None else "",
            "claim_last4": spaced_digits(c.claim_number[-4:]),
        }
        return tpl.format(**ctx)

    # ---- input handling -------------------------------------------------------------------
    @property
    def node(self) -> Node:
        return self.p.nodes[self.node_id]

    def _retry(self, msg: str) -> list[Out]:
        self.retries += 1
        n = self.node
        if self.retries > n.max_retries:
            if n.on_fail:
                return [self.say("Sorry, I'm having trouble.")] + self.enter(n.on_fail)
            return [self.say("Goodbye."), Out("hangup")]
        self.buffer, self.awaiting_confirm = "", False
        return [self.say(msg), self.say(self._prompt(self.node_id, n))]

    def dtmf(self, digits: str) -> list[Out]:
        n = self.node
        self.no_input_s = 0.0
        if n.type == "menu":
            self.log.inputs += 1
            if n.speech_only:
                self.log.invalid += 1
                return self._retry("Sorry, I didn't understand. Please say your answer.")
            k = digits[0]
            if n.repeat_key and k == n.repeat_key:
                return [self.say(self._prompt(self.node_id, n))]
            for o in n.options:
                if self._key(self.node_id, o) == k:
                    return self._choose(o)
            self.log.invalid += 1
            return self._retry("Sorry, that is not a valid selection.")
        if n.type == "collect":
            if self.awaiting_confirm:
                self.log.inputs += 1
                if digits[0] == "1":
                    return self.enter(n.next)
                if digits[0] == "2":
                    self.log.reentries += 1
                    self.awaiting_confirm, self.buffer = False, ""
                    return [self.say(self._prompt(self.node_id, n))]
                self.log.invalid += 1
                return self._retry("Sorry, that is not a valid selection.")
            self.buffer += self._maybe_drop(n.field, digits)
            return self._maybe_complete(n, force=False)
        return []

    def _maybe_drop(self, f: str, digits: str) -> str:
        """Simulate in-band DTMF detection misses (one digit lost)."""
        first = self.attempts.get(f, 0) == 0
        body = digits.rstrip("#")
        drop = (self.s.dtmf_drop_field == f and first) or (self.rng.random() < self.s.dtmf_drop_rate)
        if drop and len(body) > 2:
            i = self.rng.randrange(1, len(body) - 1)
            digits = body[:i] + body[i + 1:] + digits[len(body):]
        return digits

    def _maybe_complete(self, n: Node, force: bool) -> list[Out]:
        buf = self.buffer
        if "#" in buf:  # pound ends keypad entry on every collect node, as on most real IVRs
            buf = buf.split("#")[0]
        elif n.terminator and not force:
            return []
        elif not force:
            want = n.length or (len(n.fmt) if n.fmt else None)
            if want is None or len(buf) < want:
                return []
        return self._validate(n, buf)

    def _validate(self, n: Node, entered: str) -> list[Out]:
        self.log.inputs += 1
        self.attempts[n.field] = self.attempts.get(n.field, 0) + 1
        self.buffer = ""
        f = n.field
        ok_format = entered.isdigit() and (
            (n.length is None or len(entered) == n.length)
            and (not n.fmt or len(entered) == len(n.fmt))
            and (f != "claim_number" or 8 <= len(entered) <= 16)
            and (f != "member_id_digits" or len(entered) >= 6)
        )
        if ok_format and n.fmt:
            try:
                y, m, d = {"MMDDYYYY": (entered[4:], entered[:2], entered[2:4]),
                           "YYYYMMDD": (entered[:4], entered[4:6], entered[6:]),
                           "MMDDYY": ("20" + entered[4:], entered[:2], entered[2:4])}[n.fmt]
                date(int(y), int(m), int(d))
            except ValueError:
                ok_format = False
        if not ok_format:
            self.log.invalid += 1
            return self._retry("That entry is not valid.")
        if f in ("npi", "tin") and entered != self._expected(f, None):
            self.log.invalid += 1
            return self._retry("That number does not match our records.")
        self.collected[f] = entered
        if n.confirm:
            self.awaiting_confirm = True
            return [self.say(n.confirm.format(entered=spaced_digits(entered)))]
        return self.enter(n.next)

    def _choose(self, o: Option) -> list[Out]:
        if o.wrong:
            self.log.wrong_branches += 1
        return self.enter(o.goto)

    def speech(self, text: str) -> list[Out]:
        n = self.node
        self.no_input_s = 0.0
        low = text.lower()
        if n.type == "menu":
            self.log.inputs += 1
            matches = [o for o in n.options if any(re.search(rf"\b{re.escape(s)}\b", low) for s in o.say)]
            if matches:
                return self._choose(next((o for o in matches if not o.wrong), matches[0]))
            self.log.invalid += 1
            return self._retry("Sorry, I didn't get that.")
        if n.type == "collect" and n.accept_speech and not self.awaiting_confirm:
            return self._validate(n, digits_of(text))
        if n.type == "collect" and self.awaiting_confirm:
            if re.search(r"\b(yes|correct|right)\b", low):
                self.log.inputs += 1
                return self.enter(n.next)
        self.log.inputs += 1
        self.log.invalid += 1
        return self._retry("Sorry, please use your keypad.")

    def silence(self, seconds: float) -> tuple[list[Out], float]:
        n = self.node
        if n.type == "collect" and self.buffer and not self.awaiting_confirm:
            # inter-digit timeout: evaluate what was typed
            return self._maybe_complete(n, force=True), min(seconds, 3.0)
        need = NO_INPUT_TIMEOUT_S - self.no_input_s
        if seconds < need:
            self.no_input_s += seconds
            return [], seconds
        self.no_input_s = 0.0
        self.log.no_input += 1
        return self._retry("I didn't hear a response."), need

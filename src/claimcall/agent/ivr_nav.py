"""Deterministic IVR navigation: prompt -> intent -> DTMF (or a short spoken phrase).

No payer-specific paths are hard-coded. Each prompt is parsed for options ("for X, press N",
"press N for X", "N for X", "you can say X or Y") and data-entry requests (NPI, TIN, claim
number, member ID, DOB/DOS with their digit format). Options are scored against the goal
(provider -> claims -> claim status -> representative) so re-ordered menus still work.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..models import WorklistRow
from ..numbers import digits_of, words_to_digits

HOLD_RE = re.compile(r"please hold|continue to hold|next available|your call is important|assisting other callers|"
                     r"answered in the order|stay on the line|while i connect you|transfer your call|please stay|"
                     r"\bhold\b(?!ing)|portal|important to us|representatives are|in the order|your patience|"
                     r"with you shortly", re.I)
REP_RE = re.compile(r"\b(my name is|this is|you're speaking with|speaking)\b\s*[A-Z]?[a-z]*|who am i speaking|"
                    r"how (can|may) i help|can i (get|have) your name|thanks for holding, this is", re.I)
NOT_FOUND_RE = re.compile(r"unable to locate|couldn't find|could not find|not found|no claim", re.I)

POS = {"provider": 5, "doctor": 4, "hospital": 2, "office": 2, "claim status": 6, "claims": 5, "claim": 4,
       "payment": 2, "english": 4}
NEG = {"member": -6, "pharmacy": -6, "broker": -6, "eligibility": -5, "benefit": -2, "authorization": -5,
       "appeal": -5, "grievance": -5, "español": -6, "espanol": -6, "spanish": -6, "repeat": -3,
       "another claim": -9, "main menu": -6, "end this call": -9, "end the call": -9, "try again": -3}
HOMOPHONE_KEYS = {"to": "2", "too": "2", "for": "4", "fore": "4", "won": "1", "ate": "8", "oh": "0", "zero": "0"}
KEYWORD = {"star": "*", "pound": "#", "hash": "#"}


@dataclass
class Action:
    kind: str            # dtmf | say | wait | hold
    value: str = ""
    why: str = ""


def _norm(text: str) -> str:
    t = words_to_digits(text)
    # ASR homophones after "press": "press to" -> "press 2"
    t = re.sub(r"\b(press|oprima(?: el n[úu]mero)?)\s+(to|too|for|fore|won|ate|oh|zero)\b",
               lambda m: f"{m.group(1)} {HOMOPHONE_KEYS[m.group(2).lower()]}", t, flags=re.I)
    t = re.sub(r"\b(press|oprima(?: el n[úu]mero)?)\s+(star|pound|hash)\b",
               lambda m: f"{m.group(1)} {KEYWORD[m.group(2).lower()]}", t, flags=re.I)
    return t


_OPT_A = re.compile(r"(?:\bfor|\bto|\bif you(?:'re| are)?(?: calling)?(?: from)?)\s+(?P<label>[^.;?]*?),?\s*(?:please\s+)?"
                    r"(?:press|oprima(?: el n[úu]mero)?|dial)\s+(?P<key>[0-9*#])", re.I)
_LABEL = r"(?P<label>(?:(?!\b\d\s+for\b)[^,.;?])+)"
_OPT_B = re.compile(r"(?:press|oprima(?: el n[úu]mero)?)\s+(?P<key>[0-9*#])\s+(?:for|to)\s+" + _LABEL, re.I)
_OPT_C = re.compile(r"(?:,|\bor|\bfor)\s+(?P<key>[0-9])\s+for\s+" + _LABEL, re.I)


def parse_options(text: str) -> dict[str, str]:
    """{key: label} for every keypad option in a prompt."""
    t = _norm(text)
    opts: dict[str, str] = {}
    for sent in re.split(r"(?<=[.;?!])\s+", t):
        for rx in (_OPT_A, _OPT_B, _OPT_C):
            for m in rx.finditer(sent):
                label = m.group("label").strip().lower()
                if label and m.group("key") not in opts:
                    opts[m.group("key")] = label
    return opts


def parse_speech_options(text: str) -> list[str]:
    m = re.search(r"you (?:can )?say(?: things like)?\s+(.+?)(?:\.|$|\?)(?:\s|$)", text, re.I)
    if not m:
        return []
    body = m.group(1)
    body = re.split(r"\bor press\b|\bor enter\b", body, flags=re.I)[0]
    parts = re.split(r",\s*or\s+|,\s*|\s+or\s+", body)
    return [p.strip(" '\"") for p in parts if p.strip(" '\"")]


def score(label: str, want_rep: bool) -> int:
    s = 0
    low = label.lower()
    for k, v in POS.items():
        if k in low:
            s += v
    for k, v in NEG.items():
        if k in low:
            s += v
    if re.search(r"representative|agent\b(?! or broker)|operator|speak with|other questions", low):
        s += 8 if want_rep else 1
    return s


FIELD_PATTERNS = [
    ("npi", r"\bnpi\b|national provider identifier"),
    ("tin", r"tax id|tax identification|\btin\b"),
    ("member_id", r"member id|subscriber id|member identification"),
    ("claim_number", r"claim number"),
    ("dob", r"date of birth|birth ?date|date of the|birth:"),
    ("dos", r"date of service|first date|service date"),
]


def detect_collect(text: str) -> dict | None:
    low = _norm(text).lower()
    if not re.search(r"\benter\b|\bkey in\b|\btype\b|say or enter|using your keypad|\bdigits?\b|followed by", low):
        return None
    if re.search(r"you entered|if this is correct", low):
        return None
    for field, rx in FIELD_PATTERNS:
        if re.search(rx, low):
            fmt = None
            if field in ("dob", "dos"):
                if re.search(r"\b(6|six)[ -]digit", low):
                    fmt = "MMDDYY"
                else:
                    yr = [m.start() for m in re.finditer(r"year|\b(4|four)[ -]digit", low)]
                    others = [m.start() for m in re.finditer(r"month|\bday\b|\b(2|two)[ -]digit", low)]
                    year_first = bool(yr) and (not others or min(yr) < min(others))
                    fmt = "YYYYMMDD" if year_first else "MMDDYYYY"
            return {"field": field, "fmt": fmt,
                    # "followed by the pound sign" is often heard as "...the power sign": key on "followed by"
                    "terminator": "#" if re.search(r"pound|hash|followed by", low) else "",
                    "digits_only": bool(re.search(r"numbers only|skipping any letters|numeric", low))}
    return None


def detect_confirm(text: str) -> str | None:
    """'You entered 9 3 1 4 ... If this is correct, press 1' -> the digits read back.

    Phone ASR often drops or mangles "You" ("Enter 9314...", "Reenter 9314..."), so any
    entered/enter/heard followed by a digit run, in a prompt that asks for confirmation, counts.
    """
    low = _norm(text)
    if not re.search(r"correct|re-?enter", low, re.I):
        return None
    m = re.search(r"(?:entered|enter|heard)\s+([0-9][0-9\s,\-]*)", low, re.I)
    if m:
        digits = re.sub(r"\D", "", m.group(1))
        if len(digits) >= 4:
            return digits
    return None


def _close(a: str, b: str) -> bool:
    """DTMF we sent is exact; the read-back went through ASR. Accept one substitution."""
    return len(a) == len(b) and sum(x != y for x, y in zip(a, b)) <= 1


class IVRNavigator:
    def __init__(self, row: WorklistRow):
        self.row = row
        self.want_rep = False
        self.ivr_not_found = False
        self.last_entry: str | None = None
        self.unparsed = 0
        self.seen: dict[str, int] = {}

    def value_for(self, field: str, fmt: str | None, digits_only: bool) -> str:
        r = self.row
        if field == "npi":
            return r.npi
        if field == "tin":
            return r.tin
        if field == "claim_number":
            return r.claim_number
        if field == "member_id":  # keypads cannot send letters
            return re.sub(r"\D", "", r.member_id)
        d = r.dob if field == "dob" else r.dos
        return {"MMDDYYYY": d.strftime("%m%d%Y"), "YYYYMMDD": d.strftime("%Y%m%d"),
                "MMDDYY": d.strftime("%m%d%y")}[fmt or "MMDDYYYY"]

    def decide(self, text: str) -> Action:
        low = text.lower()
        if NOT_FOUND_RE.search(low):
            self.ivr_not_found = True
            self.want_rep = True
        if re.search(r"has a status of|this claim was|is currently in process|is pending", low):
            self.want_rep = True

        entered = detect_confirm(text)
        if entered is not None and self.last_entry:
            opts = parse_options(text)
            yes = next((k for k, v in opts.items() if "correct" in v), "1")
            no = next((k for k, v in opts.items() if "enter" in v), "2")
            ok = _close(self.last_entry, entered)
            return Action("dtmf", yes if ok else no, f"read-back {'matches' if ok else 'differs'}")

        col = detect_collect(text)
        if col:
            v = self.value_for(col["field"], col["fmt"], col["digits_only"])
            self.last_entry = v
            if col["field"] in ("claim_number", "dob"):
                self.want_rep = False
            return Action("dtmf", v + col["terminator"], f"enter {col['field']}" + (f" ({col['fmt']})" if col["fmt"] else ""))

        opts = parse_options(text)
        if opts:
            ranked = sorted(opts.items(), key=lambda kv: score(kv[1], self.want_rep), reverse=True)
            key, label = ranked[0]
            sig = "|".join(sorted(opts))
            self.seen[sig] = self.seen.get(sig, 0) + 1
            if score(label, self.want_rep) > 0:
                return Action("dtmf", key, f"menu: '{label}'")
            rep = next((k for k, v in opts.items() if score(v, True) >= 8), None)
            if rep:
                return Action("dtmf", rep, "menu: representative fallback")
        speech = parse_speech_options(text)
        if speech:
            best = max(speech, key=lambda s: score(s, self.want_rep))
            if score(best, self.want_rep) > 0:
                return Action("say", best, "speech menu")
        if re.search(r"in a few words|tell me (what|why)|say your answer|please say", low):
            return Action("say", "I'm calling from a provider's office about claim status.", "open speech prompt")
        if HOLD_RE.search(text):
            return Action("hold", why="hold message")
        self.unparsed += 1
        return Action("wait", why="no actionable prompt")

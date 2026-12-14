"""Understanding what the payer rep just said.

Two interchangeable backends produce the same `NLUResult`:
  RulesNLU : regex + spoken-number normalisation. Deterministic, no model; the CI baseline.
  LLMNLU   : a local or self-hosted LLM returns JSON (see llm_nlu.py); values are then
             normalised and validated by the same code, and grounded against the transcript.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from ..models import ClaimState
from ..numbers import (find_amounts, find_carcs, find_dates, find_ids, find_rarcs, longest_id, normalize)

REQUESTS = ["caller_name", "npi", "tin", "patient_name", "dob", "member_id", "claim_number", "dos",
            "billed_amount", "callback_number", "purpose"]

REQUEST_PATTERNS = {
    "caller_name": r"who am i speaking|your name|who'?s calling|who do i have|get your name|have your name|your first name",
    "npi": r"\bnpi\b",
    "tin": r"tax id|tax identification|\btin\b",
    "patient_name": r"(patient|member)'?s?\b.{0,20}\bname|name of the (patient|member)",
    "dob": r"date (of )?birth|birth ?date|\bdob\b",
    "member_id": r"member id|subscriber id|member number",
    "claim_number": r"claim number",
    "dos": r"date of service",
    "billed_amount": r"billed amount|total charge",
    "callback_number": r"call ?back number|phone number|number to reach you",
    "purpose": r"how (can|may) i help|what can i help you with|what are you calling about|calling about today",
}
REQUEST_CUE = re.compile(r"\?|\b(may i|can i|could i|can you|could you|what'?s|what is|please provide|verify|"
                         r"i'll need|i need|and the|give me|do you have)\b", re.I)

ID_KEYS = {
    "check_eft_number": [r"check\s*(?:number|#|no\.?)", r"\beft\b\s*(?:trace\s*)?(?:number|#)?(?:\s*is)?",
                         r"trace\s*(?:number|#)", r"payment\s*number"],
    "call_reference": [r"reference\s*(?:number|#|no\.?)?", r"\bref\s*(?:number|#)", r"confirmation\s*number"],
}
STATUS_RULES = [
    (ClaimState.NOT_ON_FILE, r"not on file|no record|unable to locate|can'?t find|cannot find|not finding|"
                             r"don'?t see|do not see|not in our system|never received|haven'?t received|not received"),
    (ClaimState.DENIED, r"\bdenied\b|\bdenial\b|\bdeny\b"),
    (ClaimState.PAID, r"(?<!not been )(?<!hasn't been )(?<!not )\bpaid\b|payment was issued|processed for payment"),
    (ClaimState.PENDING, r"\bpending\b|\bpended\b|waiting on|waiting for"),
    (ClaimState.IN_PROCESS, r"in process|in processing|being processed|under review"),
]
YES_RE = re.compile(r"\b(that'?s (correct|right)|correct|yes|yeah|yep|you got it|that is (correct|right))\b", re.I)
NO_RE = re.compile(r"\b(no|nope|not quite|that'?s not|actually)\b", re.I)
WAIT_RE = re.compile(r"one moment|hold on|let me (pull|check|look)|bear with me|give me a (moment|second|minute)", re.I)
TRANSFER_RE = re.compile(r"transfer you|transferring|let me transfer|i'll transfer", re.I)
GOODBYE_RE = re.compile(r"have a (great|good|nice) day|goodbye|thank you for calling", re.I)
NAME_RE = re.compile(r"\b(?:[Mm]y name is|[Tt]his is|you're speaking with|[Ii]t's)\s+([A-Z][a-z]+)|\b([A-Z][a-z]+) speaking\b")
NAME_STOP = {"Acme", "Northwind", "Pinecrest", "Provider", "Claims", "The", "Health", "Mutual", "Thank", "Ava",
             "Okay", "Sorry", "Correct", "Yes", "No", "That", "Paid", "Your", "Calling",
             # sentence starters the ASR can leave right after "this is" when it drops the name
             "Can", "May", "Could", "Would", "What", "Whats", "How", "Who", "Where", "When", "Why", "And", "Is",
             "It", "Its", "Hi", "Hello", "Thanks", "Let", "Please", "Before", "Do", "Did", "Sure", "One", "In",
             "With", "From", "For", "Speaking", "Good", "Morning", "Afternoon", "Welcome", "This", "Our", "We",
             "Are", "Am", "Have", "Got", "Just", "So", "Well", "Now", "Here", "There", "Again", "Today"}


@dataclass
class NLUContext:
    last_agent: str = ""
    expecting: str | None = None       # slot the agent just asked for
    awaiting_readback: str | None = None
    payer_name: str = ""


@dataclass
class NLUResult:
    facts: dict = field(default_factory=dict)
    requests: list[str] = field(default_factory=list)
    confirm: bool | None = None
    waiting: bool = False
    transfer: bool = False
    goodbye: bool = False
    reply: str | None = None           # optional free-text reply (LLM only)
    unclear: bool = False              # looks like a question we could not parse
    source: str = "rules"


def _window_before(text: str, pos: int, n: int = 45) -> str:
    return text[max(0, pos - n):pos].lower()


def extract_facts(text: str, expecting: str | None = None) -> dict:
    """Pull claim-status facts out of one rep utterance."""
    norm = normalize(text)
    low = norm.lower()
    f: dict = {}
    for state, rx in STATUS_RULES:
        if re.search(rx, low):
            if state == ClaimState.PAID and re.search(r"no payment|hasn't been paid|not been paid|wasn't paid", low):
                continue
            f["status"] = state
            break

    amounts = find_amounts(text)
    paid_amts = []
    for p, a in amounts:
        cues = list(re.finditer(r"paid|payment|pay\b|allowed|responsib|deductible|copay|coinsurance|billed|charge",
                                _window_before(norm, p)))
        if cues and re.fullmatch(r"paid|payment|pay", cues[-1].group(0)):
            paid_amts.append(a)
    if paid_amts:
        f["paid_amount"] = paid_amts[-1]
    elif expecting == "paid_amount" and len(amounts) == 1:
        f["paid_amount"] = amounts[0][1]

    for slot, keys in ID_KEYS.items():
        ids = find_ids(text, keys)
        if ids:
            f[slot] = ids[-1]
    if expecting in ID_KEYS and expecting not in f:
        v = longest_id(text, min_digits=5)
        if v:
            f[expecting] = v
    if re.search(r"\bcheck\b", low) and "check_eft_number" in f:
        f["payment_method"] = "check"
    if re.search(r"\beft\b|electronic|direct deposit|\bach\b|trace", low) and "check_eft_number" in f:
        f["payment_method"] = "eft"

    dates = find_dates(text)
    paid_dates = []
    for p, d in dates:
        w = _window_before(norm, p, 40)
        last_cue = max(((m.start(), m.group(0)) for m in re.finditer(
            r"paid|issued|sent|mailed|payment date|check date|went out|processed|received|denied|requested|request",
            w)), default=None)
        if last_cue and last_cue[1] in ("paid", "issued", "sent", "mailed", "payment date", "check date", "went out"):
            paid_dates.append(d)
    if paid_dates:
        f["paid_date"] = paid_dates[-1]
    elif expecting == "paid_date" and len(dates) == 1:
        f["paid_date"] = dates[0][1]

    carcs = find_carcs(text)
    if carcs:
        f["carc_codes"] = carcs
    rarcs = find_rarcs(text)
    if rarcs:
        f["rarc_codes"] = rarcs
    elif re.search(r"no remark code", low):
        f["rarc_codes"] = []

    m = re.search(r"(?:denied because|denial reason is(?: that)?|basically,?|it denied because)\s+([^.]+)", norm, re.I)
    if m:
        f["denial_reason"] = m.group(1).strip()
    m = re.search(r"(?:request for|waiting on|pending for)\s+(.+?)(?:\s+on\s+[A-Z0-9]|\.|$)", norm, re.I)
    if m:
        f["pending_reason"] = m.group(1).strip()

    for m in NAME_RE.finditer(text):
        name = m.group(1) or m.group(2)
        if name and name not in NAME_STOP:
            f["rep_name"] = name
            break
    if expecting == "rep_name" and "rep_name" not in f:
        m = re.fullmatch(r"\s*([A-Z][a-z]+)\.?\s*", text)
        if m and m.group(1) not in NAME_STOP:
            f["rep_name"] = m.group(1)
    return f


def detect_requests(text: str) -> list[str]:
    reqs = []
    for sent in re.split(r"(?<=[.?!])\s+", text):
        low = sent.lower()
        cue = bool(REQUEST_CUE.search(sent))
        for r, rx in REQUEST_PATTERNS.items():
            if re.search(rx, low) and (cue or r == "purpose") and r not in reqs:
                reqs.append(r)
    return reqs


class RulesNLU:
    name = "rules"

    def parse(self, text: str, ctx: NLUContext) -> NLUResult:
        facts = extract_facts(text, ctx.expecting or ctx.awaiting_readback)
        res = NLUResult(facts=facts, requests=detect_requests(text))
        low = text.lower()
        if ctx.awaiting_readback:
            if NO_RE.search(low) and not re.search(r"that'?s correct", low):
                res.confirm = False
            elif YES_RE.search(low):
                res.confirm = True
        res.transfer = bool(TRANSFER_RE.search(text))
        res.goodbye = bool(GOODBYE_RE.search(text)) and not res.requests
        waits = list(WAIT_RE.finditer(text))
        res.waiting = bool(waits) and len(text[waits[-1].end():].split()) < 5 and not facts and not res.requests
        res.unclear = (not facts and not res.requests and not res.waiting and res.confirm is None
                       and bool(REQUEST_CUE.search(text)))
        return res


def coerce_fact(slot: str, value):
    """Normalise/validate one fact value coming from any NLU backend. Returns None if unusable."""
    from ..numbers import normalize_carc, normalize_id, normalize_rarc, parse_amount, parse_date

    if value in (None, "", [], "null", "none", "unknown"):
        return [] if slot == "rarc_codes" and value == [] else None
    try:
        if slot == "status":
            v = str(value).lower().replace(" ", "_").replace("-", "_")
            return ClaimState(v) if v in ClaimState._value2member_map_ else None
        if slot == "paid_amount":
            return value if isinstance(value, Decimal) else parse_amount(value)
        if slot == "paid_date":
            return value if isinstance(value, date) else parse_date(value)
        if slot in ("check_eft_number", "call_reference"):
            v = normalize_id(value)
            return v if v and 4 <= len(v) <= 20 and any(c.isdigit() for c in v) else None
        if slot == "carc_codes":
            vals = value if isinstance(value, list) else [value]
            out = [normalize_carc(str(v)) for v in vals]
            return [o for o in out if o] or None
        if slot == "rarc_codes":
            vals = value if isinstance(value, list) else [value]
            return [o for o in (normalize_rarc(str(v)) for v in vals) if o]
        if slot == "payment_method":
            v = str(value).lower()
            return "eft" if "eft" in v or "electronic" in v else ("check" if "check" in v else None)
        if slot == "rep_name":
            v = str(value).strip().split()[0].strip(".,").capitalize()
            return v if v.isalpha() and v not in NAME_STOP else None
        if slot in ("denial_reason", "pending_reason"):
            return str(value).strip().rstrip(".") or None
    except (ValueError, TypeError, ArithmeticError):
        return None
    return None

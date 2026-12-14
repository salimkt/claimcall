"""Grounding check: every extracted value must be traceable to something the payer said.

The LLM (or the regex NLU) can be wrong in two ways: it can mis-hear (ASR noise, caught by
read-back confirmation) or it can invent/misplace a value (caught here). A value that cannot be
found in the payer side of the transcript is flagged and the call is routed to human review.
"""
from __future__ import annotations

import re

from .models import ClaimState, ClaimStatus
from .numbers import find_amounts, find_carcs, find_dates, find_rarcs, id_stream, normalize

STATUS_EVIDENCE = {
    ClaimState.PAID: r"\bpaid\b|payment was issued",
    ClaimState.DENIED: r"\bdenied\b|\bdenial\b|\bdeny\b",
    ClaimState.PENDING: r"\bpending\b|\bpended\b|waiting on|waiting for",
    ClaimState.IN_PROCESS: r"in process|processing|being processed|under review|received",
    ClaimState.NOT_ON_FILE: r"not on file|no record|unable to locate|can'?t find|not finding|don'?t see|not found|"
                            r"couldn'?t find|not received|haven'?t received",
}
_STOP = {"the", "a", "an", "of", "for", "or", "and", "is", "was", "that", "to", "it", "this", "by", "has", "be",
         "from", "on", "in", "with", "per", "we", "our", "been", "not", "are"}


def _content_words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in _STOP and len(w) > 2}


def ground(st: ClaimStatus, payer_utterances: list[str]) -> dict[str, bool]:
    """Return {field: grounded?} for every populated field of the result."""
    text = " \n ".join(payer_utterances)
    low = normalize(text).lower()
    streams = [id_stream(u) for u in payer_utterances]
    amounts = {a for _, a in find_amounts(text)}
    dates = {d for _, d in find_dates(text)}
    carcs = set(find_carcs(text))
    rarcs = {r for u in payer_utterances for r in find_rarcs(u)}
    words = _content_words(text)
    g: dict[str, bool] = {}
    if st.status != ClaimState.UNKNOWN:
        g["status"] = bool(re.search(STATUS_EVIDENCE[st.status], low))
    if st.paid_amount is not None:
        g["paid_amount"] = st.paid_amount in amounts
    if st.paid_date is not None:
        g["paid_date"] = st.paid_date in dates
    for f in ("check_eft_number", "call_reference"):
        v = getattr(st, f)
        if v:
            g[f] = any(v in s for s in streams)
    if st.carc_codes:
        g["carc_codes"] = set(st.carc_codes) <= carcs
    if st.rarc_codes:
        g["rarc_codes"] = set(st.rarc_codes) <= rarcs
    if st.rep_name:
        g["rep_name"] = bool(re.search(rf"\b{re.escape(st.rep_name.lower())}\b", text.lower()))
    for f in ("denial_reason", "pending_reason"):
        v = getattr(st, f)
        if v:
            cw = _content_words(v)
            g[f] = bool(cw) and len(cw & words) / len(cw) >= 0.6
    return g

"""Business rules: map a call outcome to the AR team's next action (deterministic, auditable)."""
from __future__ import annotations

import re

from .models import ClaimState, NextAction

CARC_ACTIONS = {
    16: NextAction.CORRECT_AND_RESUBMIT,     # claim lacks information / billing error
    18: NextAction.CLOSE_DUPLICATE,          # exact duplicate
    22: NextAction.BILL_OTHER_PAYER,         # coordination of benefits
    27: NextAction.VERIFY_ELIGIBILITY,       # coverage terminated
    29: NextAction.APPEAL_TIMELY_FILING,     # timely filing expired
    50: NextAction.APPEAL_MEDICAL_NECESSITY, # not medically necessary
    197: NextAction.REQUEST_RETRO_AUTH,      # precert/authorization absent
}


def next_action(status: ClaimState, carc_codes: list[str] | None = None, pending_reason: str | None = None,
                call_failed: bool = False) -> NextAction:
    if call_failed or status == ClaimState.UNKNOWN:
        return NextAction.RETRY_CALL
    if status == ClaimState.PAID:
        return NextAction.POST_PAYMENT
    if status == ClaimState.NOT_ON_FILE:
        return NextAction.SUBMIT_CLAIM
    if status == ClaimState.IN_PROCESS:
        return NextAction.FOLLOW_UP
    if status == ClaimState.PENDING:
        r = (pending_reason or "").lower()
        if re.search(r"coordination|benefits|\bcob\b|other insurance", r):
            return NextAction.CONTACT_PATIENT_COB
        if re.search(r"record|medical|itemized|documentation|notes", r):
            return NextAction.SEND_RECORDS
        return NextAction.FOLLOW_UP
    if status == ClaimState.DENIED:
        for c in carc_codes or []:
            n = int(c.split("-")[1])
            if n in CARC_ACTIONS:
                return CARC_ACTIONS[n]
        return NextAction.HUMAN_REVIEW
    return NextAction.HUMAN_REVIEW

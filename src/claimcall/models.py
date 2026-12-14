"""Typed records shared by the simulator, the agent and the evals."""
from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CARC_RE = re.compile(r"^(CO|PR|OA|PI|CR)-\d{1,3}$")
RARC_RE = re.compile(r"^(MA|M|N)\d{1,3}$")
FICTIONAL_PHONE_RE = re.compile(r"^\+1-\d{3}-555-01\d{2}$")  # 555-0100..0199 is reserved for fiction


class ClaimState(StrEnum):
    PAID = "paid"
    DENIED = "denied"
    PENDING = "pending"
    IN_PROCESS = "in_process"
    NOT_ON_FILE = "not_on_file"
    UNKNOWN = "unknown"


class NextAction(StrEnum):
    POST_PAYMENT = "post_payment"
    CORRECT_AND_RESUBMIT = "correct_and_resubmit"
    APPEAL_MEDICAL_NECESSITY = "appeal_medical_necessity"
    APPEAL_TIMELY_FILING = "appeal_timely_filing"
    REQUEST_RETRO_AUTH = "request_retro_auth"
    BILL_OTHER_PAYER = "bill_other_payer"
    CLOSE_DUPLICATE = "close_duplicate"
    VERIFY_ELIGIBILITY = "verify_eligibility"
    SEND_RECORDS = "send_records"
    CONTACT_PATIENT_COB = "contact_patient_cob"
    FOLLOW_UP = "follow_up"
    SUBMIT_CLAIM = "submit_claim"
    RETRY_CALL = "retry_call"
    HUMAN_REVIEW = "human_review"


class WorklistRow(BaseModel):
    """One open claim on the billing team's AR worklist (what a human caller would see)."""

    model_config = ConfigDict(frozen=True)

    claim_id: str
    payer_id: str
    payer_name: str
    payer_phone: str
    provider_name: str
    npi: str
    tin: str
    patient_first: str
    patient_last: str
    dob: date
    member_id: str
    claim_number: str
    dos: date
    billed_amount: Decimal
    callback_number: str = "+1-312-555-0142"

    @field_validator("npi")
    @classmethod
    def _npi(cls, v: str) -> str:
        if not re.fullmatch(r"9\d{9}", v):
            raise ValueError("synthetic NPIs are 10 digits starting with 9 (outside the issued range)")
        return v

    @field_validator("tin")
    @classmethod
    def _tin(cls, v: str) -> str:
        if not re.fullmatch(r"00\d{7}", v):
            raise ValueError("synthetic TINs are 9 digits with the never-issued 00 prefix")
        return v

    @field_validator("payer_phone", "callback_number")
    @classmethod
    def _phone(cls, v: str) -> str:
        if not FICTIONAL_PHONE_RE.fullmatch(v):
            raise ValueError("only fictional 555-01xx numbers are allowed")
        return v

    @property
    def patient_name(self) -> str:
        return f"{self.patient_first} {self.patient_last}"


class ClaimStatus(BaseModel):
    """Structured result written back to the worklist after one call."""

    claim_id: str
    payer_id: str
    status: ClaimState = ClaimState.UNKNOWN
    paid_amount: Decimal | None = Field(default=None, ge=0)
    payment_method: Literal["check", "eft"] | None = None
    check_eft_number: str | None = None
    paid_date: date | None = None
    carc_codes: list[str] = Field(default_factory=list)
    rarc_codes: list[str] = Field(default_factory=list)
    denial_reason: str | None = None
    pending_reason: str | None = None
    call_reference: str | None = None
    rep_name: str | None = None
    next_action: NextAction = NextAction.HUMAN_REVIEW
    call_outcome: Literal["completed", "failed"] = "completed"
    failure_reason: str | None = None
    call_duration_s: float = 0.0
    hold_s: float = 0.0
    turns: int = 0
    grounding: dict[str, bool] = Field(default_factory=dict)
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)
    phi_disclosed: list[str] = Field(default_factory=list)

    @field_validator("carc_codes")
    @classmethod
    def _carc(cls, v: list[str]) -> list[str]:
        for c in v:
            if not CARC_RE.fullmatch(c):
                raise ValueError(f"bad CARC {c!r}; expected e.g. CO-197")
        return sorted(set(v))

    @field_validator("rarc_codes")
    @classmethod
    def _rarc(cls, v: list[str]) -> list[str]:
        for c in v:
            if not RARC_RE.fullmatch(c):
                raise ValueError(f"bad RARC {c!r}; expected e.g. N115")
        return sorted(set(v))

    @field_validator("check_eft_number", "call_reference")
    @classmethod
    def _alnum(cls, v: str | None) -> str | None:
        if v is not None and not re.fullmatch(r"[A-Z0-9]{4,20}", v):
            raise ValueError(f"identifier {v!r} must be 4-20 upper-case letters/digits")
        return v

    @model_validator(mode="after")
    def _consistency(self) -> "ClaimStatus":
        if self.status != ClaimState.PAID and (self.paid_amount or self.check_eft_number):
            # A non-paid claim with payment details is contradictory: keep the data, force review.
            self._flag("payment details on a non-paid claim")
        return self

    def _flag(self, reason: str) -> None:
        if reason not in self.review_reasons:
            self.review_reasons.append(reason)
        self.needs_review = True

    def missing_required(self) -> list[str]:
        need = {"call_reference", "rep_name"}
        if self.status == ClaimState.PAID:
            need |= {"paid_amount", "paid_date", "check_eft_number"}
        elif self.status == ClaimState.DENIED:
            need |= {"carc_codes", "denial_reason"}
        elif self.status == ClaimState.PENDING:
            need |= {"pending_reason"}
        return sorted(f for f in need if not getattr(self, f))


# Fields scored by the evals (exact match after normalisation).
SCORED_FIELDS = (
    "status", "paid_amount", "check_eft_number", "paid_date", "carc_codes",
    "rarc_codes", "call_reference", "rep_name", "next_action",
)

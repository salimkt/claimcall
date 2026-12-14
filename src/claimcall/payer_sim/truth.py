"""Hidden payer-side records. The agent never sees these; only the simulator does."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

from ..models import ClaimState

Behavior = Literal["standard", "terse", "chatty", "spells", "callback"]
Noise = Literal["none", "low", "medium", "high"]


class Provider(BaseModel):
    name: str
    npi: str
    tin: str


class ClaimTruth(BaseModel):
    claim_number: str
    patient_first: str
    patient_last: str
    dob: date
    member_id: str
    dos: date
    billed_amount: Decimal
    status: ClaimState
    received_date: date | None = None
    processed_date: date | None = None
    allowed_amount: Decimal | None = None
    patient_resp: Decimal | None = None
    paid_amount: Decimal | None = None
    payment_method: Literal["check", "eft"] | None = None
    payment_number: str | None = None
    paid_date: date | None = None
    carc: list[str] = Field(default_factory=list)
    rarc: list[str] = Field(default_factory=list)
    denial_reason: str | None = None
    pending_reason: str | None = None
    pending_request_date: date | None = None

    @property
    def on_file(self) -> bool:
        return self.status != ClaimState.NOT_ON_FILE


class SimSettings(BaseModel):
    """Per-call knobs for the payer simulator and the line."""

    seed: int = 0
    behavior: Behavior = "standard"
    noise: Noise = "none"
    hold_s: float = 90.0
    transfer: bool = False
    transfer_hold_s: float = 75.0
    disconnect: bool = False
    ivr_variant: Literal["default", "shuffled"] = "default"
    dtmf_drop_field: str | None = None
    dtmf_drop_rate: float = 0.0

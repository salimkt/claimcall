"""Synthetic worklists, hidden payer records and eval scenarios.

Everything is invented and seeded: NPIs start with 9 (outside the issued range), TINs start
with the never-issued 00 prefix, phone numbers use the reserved 555-01xx block, and names are
random combinations of common first/last names.
"""
from __future__ import annotations

import csv
import json
import random
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel

from .models import ClaimState, WorklistRow
from .payer_sim.config import load_payer
from .payer_sim.truth import ClaimTruth, Provider, SimSettings

TODAY = date(2026, 11, 16)
PROVIDER = Provider(name="Lakeside Family Medicine", npi="9314027786", tin="004817265")
FIRST = ["Jordan", "Avery", "Morgan", "Riley", "Casey", "Taylor", "Jamie", "Quinn", "Reese", "Rowan", "Skyler",
         "Emerson", "Harper", "Logan", "Parker", "Sawyer", "Elliot", "Finley", "Hayden", "Kendall"]
LAST = ["Rivera", "Okafor", "Lindqvist", "Brennan", "Castillo", "Whitaker", "Nakamura", "Delgado", "Ferreira",
        "Holloway", "Kowalski", "Mbeki", "Saunders", "Thornton", "Vasquez", "Yamada", "Abernathy", "Caldwell"]
MEMBER_PREFIX = {"acme": "ACM", "northwind": "NWM", "pinecrest": "PHA"}
CLAIM_LEN = {"acme": 12, "northwind": 13, "pinecrest": 11}
DENIALS = [  # CARC, RARC list, plain-language reason (public X12 code meanings, paraphrased)
    ("CO-16", ["M76"], "the claim lacks information or has a billing error, the diagnosis is missing or invalid"),
    ("CO-197", [], "precertification or authorization was absent"),
    ("CO-50", ["N115"], "the service is not deemed a medical necessity"),
    ("CO-29", [], "the time limit for filing has expired"),
    ("CO-18", [], "it is an exact duplicate of a claim already processed"),
    ("CO-22", ["MA04"], "this care may be covered by another payer per coordination of benefits"),
    ("CO-27", [], "the expenses were incurred after coverage terminated"),
]
PENDING = ["medical records", "coordination of benefits information from the member", "an itemized bill"]
BEHAVIORS = ["standard", "terse", "chatty", "spells", "callback"]
NOISES = ["none", "low", "medium", "high"]
STATUSES = [ClaimState.PAID, ClaimState.DENIED, ClaimState.PENDING, ClaimState.IN_PROCESS, ClaimState.NOT_ON_FILE]


class Scenario(BaseModel):
    id: str
    edge: str | None = None
    row: WorklistRow
    truth: ClaimTruth
    settings: SimSettings


def _digits(rng: random.Random, n: int) -> str:
    return str(rng.randint(1, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(n - 1))


def _money(rng: random.Random, lo: float, hi: float) -> Decimal:
    return Decimal(str(round(rng.uniform(lo, hi), 2))).quantize(Decimal("0.01"))


def make_claim(rng: random.Random, payer_id: str, status: ClaimState, claim_id: str) -> tuple[WorklistRow, ClaimTruth]:
    payer = load_payer(payer_id)
    first, last = rng.choice(FIRST), rng.choice(LAST)
    dob = date(rng.randint(1948, 2012), rng.randint(1, 12), rng.randint(1, 28))
    if status in (ClaimState.IN_PROCESS, ClaimState.PENDING):
        dos = TODAY - timedelta(days=rng.randint(30, 50))
    else:
        dos = date(2026, rng.randint(6, 9), rng.randint(1, 28))
    billed = Decimal(rng.choice([145, 180, 225, 260, 310, 385, 420, 575, 640, 890, 1250, 1875])) + \
        (Decimal(rng.choice([0, 0, 50, 75])) / 100)
    member_id = MEMBER_PREFIX[payer_id] + _digits(rng, 9)
    claim_number = _digits(rng, CLAIM_LEN[payer_id])
    received = dos + timedelta(days=rng.randint(4, 15))
    t = dict(claim_number=claim_number, patient_first=first, patient_last=last, dob=dob, member_id=member_id,
             dos=dos, billed_amount=billed, status=status)
    if status == ClaimState.PAID:
        allowed = (billed * Decimal(str(round(rng.uniform(0.45, 0.8), 2)))).quantize(Decimal("0.01"))
        resp = rng.choice([Decimal("0.00"), _money(rng, 20, 120)])
        resp = min(resp, allowed - Decimal("10"))
        processed = received + timedelta(days=rng.randint(10, 25))
        method = rng.choice(["check", "eft", "eft"])
        t |= dict(received_date=received, processed_date=processed, allowed_amount=allowed, patient_resp=resp,
                  paid_amount=allowed - resp, payment_method=method,
                  payment_number=_digits(rng, 8 if method == "check" else 10),
                  paid_date=processed + timedelta(days=rng.randint(2, 5)))
    elif status == ClaimState.DENIED:
        carc, rarc, reason = rng.choice(DENIALS)
        t |= dict(received_date=received, processed_date=received + timedelta(days=rng.randint(10, 25)),
                  carc=[carc], rarc=rarc, denial_reason=reason)
    elif status == ClaimState.PENDING:
        t |= dict(received_date=received, pending_reason=rng.choice(PENDING),
                  pending_request_date=received + timedelta(days=rng.randint(7, 12)))
    elif status == ClaimState.IN_PROCESS:
        t |= dict(received_date=received)
    truth = ClaimTruth(**t)
    row = WorklistRow(claim_id=claim_id, payer_id=payer_id, payer_name=payer.name, payer_phone=payer.phone,
                      provider_name=PROVIDER.name, npi=PROVIDER.npi, tin=PROVIDER.tin, patient_first=first,
                      patient_last=last, dob=dob, member_id=member_id, claim_number=claim_number, dos=dos,
                      billed_amount=billed)
    return row, truth


def make_scenarios(seed: int = 7) -> list[Scenario]:
    rng = random.Random(seed)
    payers = ["acme", "northwind", "pinecrest"]
    out: list[Scenario] = []
    n = 0

    def add(payer: str, status: ClaimState, edge: str | None, **settings) -> None:
        nonlocal n
        n += 1
        cid = f"CLM-{n:04d}"
        row, truth = make_claim(rng, payer, status, cid)
        s = SimSettings(seed=seed * 1000 + n, hold_s=round(rng.uniform(60, 300)), **settings)
        out.append(Scenario(id=f"S{n:03d}-{payer}-{status.value}-{settings.get('noise', 'none')}"
                               + (f"-{edge}" if edge else ""), edge=edge, row=row, truth=truth, settings=s))

    for pi, payer in enumerate(payers):
        for si, status in enumerate(STATUSES):
            for ni, noise in enumerate(NOISES):
                add(payer, status, None, noise=noise, behavior=BEHAVIORS[(pi + 2 * si + ni) % 5])
    edges = [
        ("dob_reprompt", "acme", ClaimState.PAID, dict(dtmf_drop_field="dob", noise="low")),
        ("dob_reprompt", "northwind", ClaimState.DENIED, dict(dtmf_drop_field="dob", noise="low")),
        ("dob_reprompt", "pinecrest", ClaimState.PENDING, dict(dtmf_drop_field="dob", noise="low")),
        ("long_hold", "acme", ClaimState.DENIED, dict(noise="low")),
        ("long_hold", "northwind", ClaimState.PAID, dict(noise="medium")),
        ("long_hold", "pinecrest", ClaimState.IN_PROCESS, dict(noise="none")),
        ("hold_timeout", "acme", ClaimState.PAID, dict(noise="low")),
        ("hold_timeout", "northwind", ClaimState.PENDING, dict(noise="none")),
        ("transfer", "acme", ClaimState.PAID, dict(transfer=True, noise="low", behavior="standard")),
        ("transfer", "northwind", ClaimState.DENIED, dict(transfer=True, noise="medium", behavior="chatty")),
        ("transfer", "pinecrest", ClaimState.PAID, dict(transfer=True, noise="none", behavior="spells")),
        ("menu_changed", "acme", ClaimState.DENIED, dict(ivr_variant="shuffled", noise="low")),
        ("menu_changed", "northwind", ClaimState.PAID, dict(ivr_variant="shuffled", noise="none")),
        ("menu_changed", "pinecrest", ClaimState.PAID, dict(ivr_variant="shuffled", noise="medium")),
        ("disconnect", "acme", ClaimState.PENDING, dict(disconnect=True, noise="none")),
        ("disconnect", "pinecrest", ClaimState.DENIED, dict(disconnect=True, noise="low")),
    ]
    for edge, payer, status, kw in edges:
        kw.setdefault("behavior", rng.choice(BEHAVIORS))
        add(payer, status, edge, **kw)
        if edge == "long_hold":
            out[-1].settings.hold_s = float(rng.randint(1800, 2400))
        if edge == "hold_timeout":
            out[-1].settings.hold_s = 3600.0
    return out


def save_scenarios(scenarios: list[Scenario], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(s.model_dump_json() + "\n" for s in scenarios))


def load_scenarios(path: Path) -> list[Scenario]:
    return [Scenario.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()]


WORKLIST_FIELDS = list(WorklistRow.model_fields)


def write_demo_worklist(data_dir: Path, seed: int = 11) -> None:
    """A 12-claim AR worklist (what the billing team sees) + the payers' hidden records."""
    rng = random.Random(seed)
    plan = [("acme", ClaimState.PAID, "chatty"), ("acme", ClaimState.DENIED, "standard"),
            ("acme", ClaimState.PENDING, "terse"), ("acme", ClaimState.NOT_ON_FILE, "standard"),
            ("northwind", ClaimState.PAID, "spells"), ("northwind", ClaimState.DENIED, "callback"),
            ("northwind", ClaimState.IN_PROCESS, "standard"), ("northwind", ClaimState.PAID, "terse"),
            ("pinecrest", ClaimState.PAID, "standard"), ("pinecrest", ClaimState.DENIED, "chatty"),
            ("pinecrest", ClaimState.PENDING, "callback"), ("pinecrest", ClaimState.IN_PROCESS, "spells")]
    rows, hidden = [], {}
    for i, (payer, status, behavior) in enumerate(plan, 1):
        row, truth = make_claim(rng, payer, status, f"AR-{1000 + i}")
        rows.append(row)
        hidden[row.claim_id] = {"truth": json.loads(truth.model_dump_json()),
                                "settings": json.loads(SimSettings(seed=500 + i, behavior=behavior, noise="low",
                                                                   hold_s=round(rng.uniform(20, 90))).model_dump_json())}
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / "worklist.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=WORKLIST_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(json.loads(r.model_dump_json()))
    (data_dir / "payer_truth.json").write_text(json.dumps(hidden, indent=2))


def read_worklist(path: Path) -> list[WorklistRow]:
    with path.open() as fh:
        return [WorklistRow.model_validate(r) for r in csv.DictReader(fh)]

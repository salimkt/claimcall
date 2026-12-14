"""YAML schema for a payer's IVR tree, hold behaviour and representative persona."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

PAYER_DIR = Path(__file__).parent / "payers"


class Option(BaseModel):
    key: str | None = None            # DTMF key ("0"-"9", "*", "#")
    label: str
    say: list[str] = Field(default_factory=list)  # accepted speech phrases
    goto: str
    wrong: bool = False               # leads away from claim status (counts as a navigation error)


class Node(BaseModel):
    type: Literal["message", "menu", "collect", "lookup", "readout", "hold", "rep", "hangup"]
    prompt: str = ""
    options: list[Option] = Field(default_factory=list)
    speech_only: bool = False
    repeat_key: str | None = None
    field: str | None = None
    fmt: str | None = None            # MMDDYYYY | YYYYMMDD | MMDDYY
    length: int | None = None
    terminator: str | None = None
    accept_speech: bool = False
    confirm: str | None = None
    by: list[str] = Field(default_factory=list)
    templates: dict[str, str] = Field(default_factory=dict)
    next: str | None = None
    found: str | None = None
    not_found: str | None = None
    on_fail: str | None = None
    max_retries: int = 2


class RepConfig(BaseModel):
    department: str
    verify: list[str]
    verify_without_ivr: list[str]
    transfer_unit: str


class HoldConfig(BaseModel):
    interval_s: float = 45
    messages: list[str]


class RefFormat(BaseModel):
    letters: int = 0
    digits: int = 10


class PayerConfig(BaseModel):
    id: str
    name: str
    phone: str
    ivr_voice: str
    reference: RefFormat
    rep: RepConfig
    hold: HoldConfig
    start: str
    nodes: dict[str, Node]

    @model_validator(mode="after")
    def _links(self) -> "PayerConfig":
        ids = set(self.nodes)
        if self.start not in ids:
            raise ValueError(f"start node {self.start!r} missing")
        for nid, n in self.nodes.items():
            targets = [n.next, n.found, n.not_found, n.on_fail] + [o.goto for o in n.options]
            for t in targets:
                if t is not None and t not in ids:
                    raise ValueError(f"{self.id}:{nid} points to unknown node {t!r}")
            if n.type == "menu" and not n.options:
                raise ValueError(f"{self.id}:{nid} menu without options")
            if n.type == "collect" and not n.field:
                raise ValueError(f"{self.id}:{nid} collect without field")
        return self


@lru_cache
def load_payer(payer_id: str) -> PayerConfig:
    return PayerConfig.model_validate(yaml.safe_load((PAYER_DIR / f"{payer_id}.yaml").read_text()))


def payer_ids() -> list[str]:
    return sorted(p.stem for p in PAYER_DIR.glob("*.yaml"))

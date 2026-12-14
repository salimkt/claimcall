"""Scoring: expected values from the hidden payer record, per-field exact match, aggregate metrics."""
from __future__ import annotations

from collections import defaultdict
from statistics import mean

from ..models import SCORED_FIELDS, ClaimState, ClaimStatus
from ..nextaction import next_action
from ..payer_sim.ivr import SimLog
from ..payer_sim.truth import ClaimTruth

FAILURE_EDGES = {"hold_timeout", "disconnect"}


def expected_fields(truth: ClaimTruth, edge: str | None, log: SimLog) -> dict:
    """What a perfect caller would have written back for this call."""
    empty = {"paid_amount": None, "check_eft_number": None, "paid_date": None, "carc_codes": [], "rarc_codes": []}
    if edge in FAILURE_EDGES:
        return {"status": ClaimState.UNKNOWN.value, **empty, "call_reference": None,
                "rep_name": log.reps[-1] if (edge == "disconnect" and log.reps) else None,
                "next_action": "retry_call"}
    st = truth.status
    exp = {"status": st.value, **empty, "call_reference": log.references[-1] if log.references else None,
           "rep_name": log.reps[-1] if log.reps else None,
           "next_action": next_action(st, truth.carc, truth.pending_reason).value}
    if st == ClaimState.PAID:
        exp |= {"paid_amount": f"{truth.paid_amount:.2f}", "check_eft_number": truth.payment_number,
                "paid_date": truth.paid_date.isoformat()}
    if st == ClaimState.DENIED:
        exp |= {"carc_codes": sorted(truth.carc), "rarc_codes": sorted(truth.rarc)}
    return exp


def predicted_fields(st: ClaimStatus) -> dict:
    return {
        "status": st.status.value,
        "paid_amount": f"{st.paid_amount:.2f}" if st.paid_amount is not None else None,
        "check_eft_number": st.check_eft_number,
        "paid_date": st.paid_date.isoformat() if st.paid_date else None,
        "carc_codes": sorted(st.carc_codes), "rarc_codes": sorted(st.rarc_codes),
        "call_reference": st.call_reference,
        "rep_name": st.rep_name.lower() if st.rep_name else None,
        "next_action": st.next_action.value,
    }


def compare(pred: dict, exp: dict) -> dict[str, bool]:
    e = dict(exp)
    if e.get("rep_name"):
        e["rep_name"] = e["rep_name"].lower()
    return {f: pred[f] == e[f] for f in SCORED_FIELDS}


def applicable(f: str, pred: dict, exp: dict) -> bool:
    """A field counts toward field accuracy if either side has a value."""
    return bool(exp.get(f)) or bool(pred.get(f)) or f in ("status", "next_action")


def call_metrics(st: ClaimStatus, log: SimLog, truth: ClaimTruth, edge: str | None) -> dict:
    exp = expected_fields(truth, edge, log)
    pred = predicted_fields(st)
    match = compare(pred, exp)
    success = all(match.values())
    return {
        "expected": exp, "predicted": pred, "match": match, "success": success,
        "applicable": [f for f in SCORED_FIELDS if applicable(f, pred, exp)],
        "nav_inputs": log.inputs + log.no_input, "nav_errors": log.nav_errors,
        "nav_detail": {"invalid": log.invalid, "wrong_branch": log.wrong_branches, "no_input": log.no_input,
                       "reentry": log.reentries},
        "turns": st.turns, "handle_s": st.call_duration_s, "hold_s": log.hold_s,
        "grounding_flag": any(not v for v in st.grounding.values()),
        "needs_review": st.needs_review,
        "silent_error": (not success) and (not st.needs_review),
        "phi_items": len(st.phi_disclosed),
    }


def summarize(rows: list[dict]) -> dict:
    """rows: [{"scenario": {...}, "metrics": call_metrics(...)}]"""
    def agg(sub: list[dict]) -> dict:
        ms = [r["metrics"] for r in sub]
        if not ms:
            return {}
        field_acc = {}
        for f in SCORED_FIELDS:
            vals = [m["match"][f] for m in ms if f in m["applicable"]]
            field_acc[f] = round(mean(vals), 4) if vals else None
        macro = [v for v in field_acc.values() if v is not None]
        return {
            "n": len(ms),
            "task_success": round(mean(m["success"] for m in ms), 4),
            "field_accuracy": field_acc,
            "field_accuracy_macro": round(mean(macro), 4) if macro else None,
            "nav_error_rate": round(sum(m["nav_errors"] for m in ms) / max(1, sum(m["nav_inputs"] for m in ms)), 4),
            "avg_turns": round(mean(m["turns"] for m in ms), 2),
            "avg_handle_s": round(mean(m["handle_s"] for m in ms), 1),
            "avg_handle_ex_hold_s": round(mean(m["handle_s"] - m["hold_s"] for m in ms), 1),
            "grounding_flag_rate": round(mean(m["grounding_flag"] for m in ms), 4),
            "review_rate": round(mean(m["needs_review"] for m in ms), 4),
            "silent_error_rate": round(mean(m["silent_error"] for m in ms), 4),
            "avg_phi_items": round(mean(m["phi_items"] for m in ms), 2),
        }

    out = {"overall": agg(rows)}
    for key in ("noise", "payer", "behavior", "edge"):
        groups = defaultdict(list)
        for r in rows:
            groups[r["scenario"][key] or "none"].append(r)
        out[f"by_{key}"] = {k: agg(v) for k, v in sorted(groups.items())}
    return out

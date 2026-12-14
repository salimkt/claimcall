"""Batch runner: worklist rows (or eval scenarios) -> simulated calls -> results on disk."""
from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

from .agent.caller import CallerAgent, CallResult
from .agent.nlu import RulesNLU
from .data_gen import Scenario
from .evals.metrics import call_metrics, summarize
from .models import WorklistRow
from .payer_sim.config import load_payer
from .payer_sim.sim import PayerSim
from .payer_sim.truth import ClaimTruth, Provider, SimSettings
from .telephony.noise import NoiseModel
from .telephony.text import TextLine


def make_nlu(kind: str, model: str | None = None, base_url: str | None = None):
    if kind == "rules":
        return RulesNLU()
    from .agent.llm import DEFAULT_MLX_MODEL, LLMNLU, MLXLLM, OpenAICompatLLM

    hybrid = not kind.endswith("-pure")
    if kind.startswith("mlx"):
        return LLMNLU(MLXLLM(model or DEFAULT_MLX_MODEL), hybrid=hybrid)
    if kind.startswith("openai"):
        return LLMNLU(OpenAICompatLLM(base_url or "http://localhost:8000/v1", model or "Qwen/Qwen3-4B-Instruct-2507"),
                      hybrid=hybrid)
    raise ValueError(kind)


def run_call(row: WorklistRow, truth: ClaimTruth, settings: SimSettings, nlu, mode: str = "text",
             readback: bool = True, audio=None, audio_out: Path | None = None) -> tuple[CallResult, PayerSim]:
    payer = load_payer(row.payer_id)
    sim = PayerSim(payer, truth, Provider(name=row.provider_name, npi=row.npi, tin=row.tin), settings)
    if mode == "text":
        line = TextLine(sim, NoiseModel(settings.noise, settings.seed))
    else:
        from .telephony.audio import AudioLine

        line = AudioLine(sim, audio, agent_voice="Samantha")
    result = CallerAgent(nlu, readback=readback).run(row, line)
    if mode == "audio" and audio_out is not None:
        line.save(audio_out)
    return result, sim


def record_json(result: CallResult, sim: PayerSim, extra: dict | None = None) -> dict:
    return {
        **(extra or {}),
        "result": json.loads(result.status.model_dump_json()),
        "sim": {"path": sim.log.path, "reps": sim.log.reps, "references": sim.log.references,
                "hold_s": round(sim.log.hold_s, 1), "nav_errors": sim.log.nav_errors, "inputs": sim.log.inputs,
                "transferred": sim.log.transferred, "disconnected": sim.log.disconnected, "ended_by": sim.log.ended_by},
        "transcript": [asdict(e) for e in result.transcript],
        "tool_calls": result.tool_calls,
        "dialog": [asdict(t) for t in result.dialog_log],
        "wall_s": result.wall_s,
    }


def run_scenarios(scenarios: list[Scenario], nlu, readback: bool = True, progress: bool = False) -> list[dict]:
    rows = []
    for i, sc in enumerate(scenarios, 1):
        result, sim = run_call(sc.row, sc.truth, sc.settings, nlu, readback=readback)
        m = call_metrics(result.status, sim.log, sc.truth, sc.edge)
        meta = {"id": sc.id, "payer": sc.row.payer_id, "status": sc.truth.status.value, "noise": sc.settings.noise,
                "behavior": sc.settings.behavior, "edge": sc.edge}
        rows.append({"scenario": meta, "metrics": m, **record_json(result, sim)})
        if progress:
            print(f"[{i}/{len(scenarios)}] {sc.id}: {'OK ' if m['success'] else 'ERR'} "
                  f"{'(review)' if m['needs_review'] else ''} {result.wall_s:.1f}s", flush=True)
    return rows


def write_eval(rows: list[dict], out_dir: Path, meta: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"meta": meta, **summarize(rows)}
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    (out_dir / "calls.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
    return summary


# ---- worklist mode ----------------------------------------------------------------------------

WRITEBACK_FIELDS = ["call_status", "paid_amount", "payment_method", "check_eft_number", "paid_date", "carc_codes",
                    "rarc_codes", "denial_reason", "pending_reason", "call_reference", "rep_name", "next_action",
                    "needs_review", "review_reasons", "call_duration_s", "turns"]


def run_worklist(rows: list[WorklistRow], hidden: dict, nlu, mode: str, out_dir: Path, audio=None,
                 limit: int | None = None, progress: bool = True) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "calls").mkdir(exist_ok=True)
    records = []
    for i, row in enumerate(rows[:limit] if limit else rows, 1):
        h = hidden[row.claim_id]
        truth = ClaimTruth.model_validate(h["truth"])
        settings = SimSettings.model_validate(h["settings"])
        t0 = time.time()
        audio_path = out_dir / "calls" / f"{row.claim_id}.wav" if mode == "audio" else None
        result, sim = run_call(row, truth, settings, nlu, mode=mode, audio=audio, audio_out=audio_path)
        m = call_metrics(result.status, sim.log, truth, None)
        rec = {"claim_id": row.claim_id, "payer": row.payer_name, "mode": mode, "metrics": m,
               "audio": f"calls/{row.claim_id}.wav" if audio_path else None,
               **record_json(result, sim, {"scenario": {"id": row.claim_id, "payer": row.payer_id,
                                                        "status": truth.status.value, "noise": settings.noise,
                                                        "behavior": settings.behavior, "edge": None}})}
        (out_dir / "calls" / f"{row.claim_id}.json").write_text(json.dumps(rec, indent=2, default=str))
        records.append(rec)
        if progress:
            st = result.status
            print(f"[{i}] {row.claim_id} {row.payer_name:<26} -> {st.status.value:<11} "
                  f"{'REVIEW ' if st.needs_review else ''}{'ok' if m['success'] else 'MISMATCH'} "
                  f"({st.call_duration_s:.0f}s call, {time.time() - t0:.1f}s wall)", flush=True)
    # updated worklist
    with (out_dir / "worklist_updated.csv").open("w", newline="") as fh:
        base = list(WorklistRow.model_fields)
        w = csv.DictWriter(fh, fieldnames=base + WRITEBACK_FIELDS)
        w.writeheader()
        for row, rec in zip(rows, records):
            r = rec["result"]
            w.writerow({**json.loads(row.model_dump_json()),
                        "call_status": r["status"], "paid_amount": r["paid_amount"] or "",
                        "payment_method": r["payment_method"] or "", "check_eft_number": r["check_eft_number"] or "",
                        "paid_date": r["paid_date"] or "", "carc_codes": " ".join(r["carc_codes"]),
                        "rarc_codes": " ".join(r["rarc_codes"]), "denial_reason": r["denial_reason"] or "",
                        "pending_reason": r["pending_reason"] or "", "call_reference": r["call_reference"] or "",
                        "rep_name": r["rep_name"] or "", "next_action": r["next_action"],
                        "needs_review": r["needs_review"], "review_reasons": "; ".join(r["review_reasons"]),
                        "call_duration_s": r["call_duration_s"], "turns": r["turns"]})
    (out_dir / "results.json").write_text(json.dumps(
        {"mode": mode, "nlu": getattr(nlu, "name", "rules"), "summary": summarize(records),
         "calls": records}, indent=2, default=str))
    return records

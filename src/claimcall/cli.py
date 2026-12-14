"""claimcall CLI.

  claimcall gen-data                              synthetic worklist, hidden payer records, eval scenarios
  claimcall run --worklist data/worklist.csv --mode text|audio [--nlu rules|mlx|openai]
  claimcall eval [--nlu rules|mlx] [--no-readback]
  claimcall report --results out/run/results.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from . import data_gen
from .report import render
from .runner import make_nlu, run_scenarios, run_worklist, write_eval


def pick_example(records: list[dict]) -> str | None:
    """Prefer a successful call where read-back or ASR noise mattered: it shows the safety loop."""
    def interesting(r):
        heard_diff = sum(1 for e in r["transcript"] if e.get("heard") not in (None, e["text"]))
        readback = sum(1 for e in r["transcript"] if e["who"] == "agent" and "read" in e["text"].lower())
        return (r["metrics"]["success"], r["result"]["status"] == "paid", heard_diff > 0, readback, -len(r["transcript"]))
    return max(records, key=interesting)["scenario"]["id"] if records else None


def cmd_gen(a) -> None:
    data_gen.write_demo_worklist(Path(a.data_dir))
    sc = data_gen.make_scenarios(a.seed)
    data_gen.save_scenarios(sc, Path(a.scenarios))
    ho = data_gen.make_scenarios(a.holdout_seed)
    data_gen.save_scenarios(ho, Path(a.holdout))
    print(f"wrote {a.data_dir}/worklist.csv, {a.data_dir}/payer_truth.json, {len(sc)} dev scenarios -> {a.scenarios} "
          f"and {len(ho)} held-out scenarios -> {a.holdout}")


def cmd_run(a) -> None:
    rows = data_gen.read_worklist(Path(a.worklist))
    if a.claims:
        keep = set(a.claims.split(","))
        rows = [r for r in rows if r.claim_id in keep]
    hidden = json.loads(Path(a.payer_truth).read_text())
    asr = None
    if a.mode == "audio":
        from .telephony.asr import LocalASR, OpenAICompatASR

        asr = OpenAICompatASR(a.asr_url, a.asr) if a.asr_url else LocalASR(a.asr)
        for h in hidden.values():  # keep demo recordings listenable; documented in README
            h["settings"]["hold_s"] = min(h["settings"]["hold_s"], a.audio_max_hold)
    nlu = make_nlu(a.nlu, a.model, a.base_url)
    out = Path(a.out or f"out/run-{a.mode}-{a.nlu}-{datetime.now():%Y%m%d-%H%M%S}")
    t0 = time.time()
    records = run_worklist(rows, hidden, nlu, a.mode, out, audio=asr)
    data = json.loads((out / "results.json").read_text())
    data["asr"] = getattr(asr, "name", None)
    (out / "results.json").write_text(json.dumps(data, indent=2, default=str))
    render(records, data["summary"], {"mode": a.mode, "nlu": getattr(nlu, "name", a.nlu), "asr": data["asr"]},
           out / "report.html", example_id=pick_example(records))
    print(f"\n{len(records)} calls in {time.time() - t0:.0f}s -> {out}/worklist_updated.csv, results.json, report.html")


def cmd_eval(a) -> None:
    scs = data_gen.load_scenarios(Path(a.scenarios))
    if a.limit:
        scs = scs[: a.limit]
    nlu = make_nlu(a.nlu, a.model, a.base_url)
    t0 = time.time()
    rows = run_scenarios(scs, nlu, readback=not a.no_readback, progress=a.nlu != "rules")
    meta = {"nlu": getattr(nlu, "name", a.nlu), "readback": not a.no_readback, "scenarios": len(scs),
            "wall_s": round(time.time() - t0, 1), "mode": "text-sim",
            "llm_fallbacks": getattr(nlu, "fallbacks", 0), "llm_turns": getattr(nlu, "turns", 0)}
    out = Path(a.out or f"evals/results/{a.nlu}{'-noreadback' if a.no_readback else ''}")
    summary = write_eval(rows, out, meta)
    render(rows, summary, {"mode": "text-sim eval", "nlu": meta["nlu"]}, out / "report.html",
           title="Eval: claim-status calls", example_id=pick_example(rows), breakdown_key="noise", max_rows=40)
    o = summary["overall"]
    print(json.dumps({k: o[k] for k in ("n", "task_success", "field_accuracy_macro", "nav_error_rate", "avg_turns",
                                        "avg_handle_s", "grounding_flag_rate", "review_rate", "silent_error_rate")},
                     indent=1))
    print(f"-> {out}/metrics.json, calls.jsonl, report.html ({meta['wall_s']}s)")


def cmd_report(a) -> None:
    data = json.loads(Path(a.results).read_text())
    out = Path(a.out or Path(a.results).with_name("report.html"))
    render(data["calls"], data["summary"], {"mode": data["mode"], "nlu": data["nlu"], "asr": data.get("asr")}, out,
           example_id=a.example or pick_example(data["calls"]))
    print(out)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="claimcall", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen-data", help="generate synthetic worklist, payer records and eval scenarios")
    g.add_argument("--data-dir", default="data")
    g.add_argument("--scenarios", default="evals/scenarios.jsonl")
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--holdout", default="evals/scenarios_holdout.jsonl",
                   help="same generator, different seed; never looked at while developing the agent")
    g.add_argument("--holdout-seed", type=int, default=2027)
    g.set_defaults(fn=cmd_gen)

    def llm_args(sp):
        sp.add_argument("--nlu", choices=["rules", "mlx", "mlx-pure", "openai", "openai-pure"], default="rules",
                        help="rep understanding: regex baseline, local MLX LLM (+regex guardrails), or an "
                             "OpenAI-compatible server such as vLLM; '-pure' disables the regex fill-in (ablation)")
        sp.add_argument("--model", help="LLM id (default mlx-community/Qwen3-4B-Instruct-2507-4bit)")
        sp.add_argument("--base-url", help="OpenAI-compatible base URL, e.g. http://gpu-box:8000/v1")

    r = sub.add_parser("run", help="call every claim on a worklist (simulated payers)")
    r.add_argument("--worklist", default="data/worklist.csv")
    r.add_argument("--payer-truth", default="data/payer_truth.json", help="hidden payer-side records for the simulator")
    r.add_argument("--mode", choices=["text", "audio"], default="text")
    r.add_argument("--asr", default="small.en", help="faster-whisper model for audio mode (small.en, large-v3-turbo)")
    r.add_argument("--asr-url", help="OpenAI-compatible /audio/transcriptions server instead of local ASR")
    r.add_argument("--audio-max-hold", type=float, default=15.0, help="cap simulated hold in audio mode (seconds)")
    r.add_argument("--claims", help="comma-separated claim ids to call")
    r.add_argument("--out")
    llm_args(r)
    r.set_defaults(fn=cmd_run)

    e = sub.add_parser("eval", help="run the text-sim eval suite and write metrics + report")
    e.add_argument("--scenarios", default="evals/scenarios.jsonl")
    e.add_argument("--no-readback", action="store_true", help="ablation: disable read-back confirmation")
    e.add_argument("--limit", type=int)
    e.add_argument("--out")
    llm_args(e)
    e.set_defaults(fn=cmd_eval)

    rp = sub.add_parser("report", help="re-render the HTML report from results.json")
    rp.add_argument("--results", required=True)
    rp.add_argument("--example")
    rp.add_argument("-o", "--out")
    rp.set_defaults(fn=cmd_report)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

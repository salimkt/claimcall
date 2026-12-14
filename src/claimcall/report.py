"""Static HTML report for a batch run or an eval run (single self-contained file)."""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from jinja2 import Environment

from .models import SCORED_FIELDS

STATUS_COLORS = {"paid": "#15803d", "denied": "#b91c1c", "pending": "#b45309", "in_process": "#1d4ed8",
                 "not_on_file": "#475569", "unknown": "#9ca3af"}
STATUS_LABEL = {"paid": "Paid", "denied": "Denied", "pending": "Pending", "in_process": "In process",
                "not_on_file": "Not on file", "unknown": "Unknown"}
FIELD_LABEL = {"status": "Claim status", "paid_amount": "Paid amount", "check_eft_number": "Check / EFT #",
               "paid_date": "Paid date", "carc_codes": "CARC codes", "rarc_codes": "RARC codes",
               "call_reference": "Call reference #", "rep_name": "Rep name", "next_action": "Next action"}

TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>claimcall report</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root{--ink:#0f172a;--muted:#64748b;--line:#e2e8f0;--bg:#f6f7fb;--card:#fff;--accent:#0f766e;--accent2:#4f46e5;--soft:#f1f5f9}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1240px;margin:0 auto;padding:28px 24px 48px}
header{display:flex;justify-content:space-between;align-items:flex-end;margin-bottom:20px}
.brand{display:flex;align-items:center;gap:12px}.logo{width:40px;height:40px;border-radius:11px;background:linear-gradient(135deg,var(--accent),var(--accent2));display:grid;place-items:center;color:#fff}
h1{font-size:22px;margin:0;letter-spacing:-.02em}.sub{color:var(--muted);font-size:13px;margin-top:2px}
.tag{display:inline-block;font-size:11px;font-weight:600;padding:3px 8px;border-radius:999px;background:#ecfdf5;color:#047857;border:1px solid #a7f3d0}
.meta{text-align:right;color:var(--muted);font-size:12px}.meta b{color:var(--ink);font-weight:600}
.kpis{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin-bottom:16px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px}
.kpi .l{font-size:12px;color:var(--muted)}.kpi .v{font-size:26px;font-weight:700;letter-spacing:-.02em;margin-top:2px}.kpi .s{font-size:12px;color:var(--muted)}
.grid2{display:grid;grid-template-columns:1.15fr 1fr;gap:16px;margin-bottom:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px}
.card h2{font-size:14px;margin:0 0 12px;font-weight:600}.card h2 span{color:var(--muted);font-weight:400}
.stack{display:flex;height:16px;border-radius:8px;overflow:hidden;margin:6px 0 12px;background:var(--soft)}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:12px;color:var(--muted)}.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}
.bars .row{display:grid;grid-template-columns:130px 1fr 52px;align-items:center;gap:10px;margin:7px 0;font-size:12.5px}
.track{height:9px;border-radius:6px;background:var(--soft);overflow:hidden}.fill{height:100%;border-radius:6px;background:linear-gradient(90deg,var(--accent),#14b8a6)}
.pct{text-align:right;font-variant-numeric:tabular-nums;font-weight:600}
table{width:100%;border-collapse:collapse;font-size:12.5px}th{text-align:left;color:var(--muted);font-weight:500;font-size:11.5px;text-transform:uppercase;letter-spacing:.04em;padding:8px;border-bottom:1px solid var(--line)}
td{padding:8px;border-bottom:1px solid var(--soft);vertical-align:middle}tr:last-child td{border-bottom:0}
.mono{font-family:"JetBrains Mono",ui-monospace,Menlo,monospace;font-size:11.5px}
.pill{display:inline-block;padding:2px 9px;border-radius:999px;font-size:11.5px;font-weight:600;color:#fff;white-space:nowrap}
.flag{display:inline-block;padding:2px 7px;border-radius:6px;font-size:11px;font-weight:600;background:#fff7ed;color:#c2410c;border:1px solid #fed7aa}
.okb{display:inline-block;padding:2px 7px;border-radius:6px;font-size:11px;font-weight:600;background:#f0fdf4;color:#15803d;border:1px solid #bbf7d0}
.acc{font-variant-numeric:tabular-nums;font-weight:600}.acc.bad{color:#b91c1c}.muted{color:var(--muted)}
.split{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.chat{display:flex;flex-direction:column;gap:7px;max-height:none}
.msg{max-width:78%;padding:8px 12px;border-radius:12px;font-size:12.8px}
.msg .who{font-size:10.5px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;margin-bottom:2px;opacity:.75}
.msg .t{float:right;font-size:10.5px;opacity:.55;margin-left:10px}
.ivr{background:var(--soft);align-self:flex-start;border:1px solid var(--line);font-size:12px;color:#334155}
.rep{background:#eef2ff;align-self:flex-start;border:1px solid #c7d2fe}
.agent{background:#0f766e;color:#fff;align-self:flex-end}
.hold{align-self:center;color:var(--muted);font-style:italic;font-size:12px}
.dtmf{align-self:flex-end;display:flex;gap:4px;align-items:center;font-size:11px;color:var(--muted)}
.key{display:inline-grid;place-items:center;min-width:22px;height:22px;padding:0 4px;border-radius:6px;background:#fff;border:1px solid var(--line);box-shadow:0 1px 0 var(--line);font:600 11.5px "JetBrains Mono",monospace;color:var(--ink)}
.heard{display:block;margin-top:4px;font-size:11.5px;color:#b45309}.heard b{font-weight:600}
.facts dt{color:var(--muted);font-size:11.5px}.facts dd{margin:0 0 9px;font-weight:600}
.small{font-size:12px;color:var(--muted)}
.breakdown td,.breakdown th{text-align:right}.breakdown td:first-child,.breakdown th:first-child{text-align:left}
.minis{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.minis div{background:var(--soft);border-radius:10px;padding:10px 12px}
.minis b{display:block;font-size:20px;letter-spacing:-.02em}.minis span{font-size:11.5px;color:var(--muted);line-height:1.3;display:block}
footer{margin-top:22px;color:var(--muted);font-size:11.5px;line-height:1.6}
audio{width:100%;margin:6px 0 10px}
</style></head><body><div class="wrap">
<header>
  <div class="brand"><div class="logo"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.8 19.8 0 0 1-8.63-3.07 19.5 19.5 0 0 1-6-6A19.8 19.8 0 0 1 2.12 4.18 2 2 0 0 1 4.11 2h3a2 2 0 0 1 2 1.72c.13.96.36 1.9.7 2.81a2 2 0 0 1-.45 2.11L8.09 9.91a16 16 0 0 0 6 6l1.27-1.27a2 2 0 0 1 2.11-.45c.9.34 1.85.57 2.81.7A2 2 0 0 1 22 16.92z"/></svg></div>
  <div><h1>{{ title }}</h1><div class="sub">AI voice agent for payer claim-status calls &middot; <span class="tag">Synthetic payers &amp; patients only</span></div></div></div>
  <div class="meta"><b>{{ meta.mode }}</b> mode &middot; NLU <b>{{ meta.nlu }}</b>{% if meta.asr %} &middot; ASR <b>{{ meta.asr }}</b>{% endif %}<br>{{ meta.generated }} &middot; {{ n }} calls</div>
</header>

<div class="kpis">
  <div class="kpi"><div class="l">Task success</div><div class="v">{{ pct(o.task_success) }}</div><div class="s">all scored fields exact</div></div>
  <div class="kpi"><div class="l">Field accuracy</div><div class="v">{{ pct(o.field_accuracy_macro) }}</div><div class="s">macro over {{ fields|length }} fields</div></div>
  <div class="kpi"><div class="l">Silent errors</div><div class="v">{{ pct(o.silent_error_rate) }}</div><div class="s">wrong &amp; not flagged</div></div>
  <div class="kpi"><div class="l">Sent to human review</div><div class="v">{{ pct(o.review_rate) }}</div><div class="s">grounding flags {{ pct(o.grounding_flag_rate) }}</div></div>
  <div class="kpi"><div class="l">Avg handle time</div><div class="v">{{ mmss(o.avg_handle_s) }}</div><div class="s">{{ mmss(o.avg_handle_ex_hold_s) }} excluding hold</div></div>
  <div class="kpi"><div class="l">IVR nav error rate</div><div class="v">{{ pct(o.nav_error_rate) }}</div><div class="s">{{ o.avg_turns }} agent turns / call</div></div>
</div>

<div class="grid2">
  <div class="card"><h2>Call outcomes <span>&middot; status written back to the worklist</span></h2>
    <div class="stack">{% for s,c in outcome %}<div style="width:{{ 100*c/n }}%;background:{{ colors[s] }}" title="{{ labels[s] }} {{ c }}"></div>{% endfor %}</div>
    <div class="legend">{% for s,c in outcome %}<span><i class="dot" style="background:{{ colors[s] }}"></i>{{ labels[s] }} <b style="color:var(--ink)">{{ c }}</b></span>{% endfor %}</div>
    <h2 style="margin-top:18px">Where the call time goes <span>&middot; average per call, {{ mmss(time_total) }}</span></h2>
    <div class="stack" style="height:22px">{% for k,v,c in time_split %}<div style="width:{{ 100*v/time_total if time_total else 0 }}%;background:{{ c }};color:#fff;font-size:11px;font-weight:600;display:grid;place-items:center">{{ mmss(v) if v/time_total > 0.12 else '' }}</div>{% endfor %}</div>
    <div class="legend">{% for k,v,c in time_split %}<span><i class="dot" style="background:{{ c }}"></i>{{ k }} <b style="color:var(--ink)">{{ mmss(v) }}</b></span>{% endfor %}</div>
    {% if breakdown %}<h2 style="margin-top:16px">{{ breakdown_title }}</h2>
    <table class="breakdown"><tr><th>{{ breakdown_key }}</th><th>Calls</th><th>Success</th><th>Field acc.</th><th>Review</th><th>Silent err.</th><th>Nav err.</th><th>Handle</th></tr>
    {% for k,v in breakdown %}<tr><td>{{ k|replace('_',' ')|capitalize }}</td><td>{{ v.n }}</td><td>{{ pct(v.task_success) }}</td><td>{{ pct(v.field_accuracy_macro) }}</td><td>{{ pct(v.review_rate) }}</td><td>{{ pct(v.silent_error_rate) }}</td><td>{{ pct(v.nav_error_rate) }}</td><td>{{ mmss(v.avg_handle_s) }}</td></tr>{% endfor %}</table>{% endif %}
  </div>
  <div class="card bars"><h2>Per-field accuracy <span>&middot; exact match vs. hidden payer record</span></h2>
    {% for f in fields %}{% set v = o.field_accuracy[f] %}<div class="row"><div>{{ flabels[f] }}</div><div class="track"><div class="fill" style="width:{{ 100*(v or 0) }}%"></div></div><div class="pct">{{ pct(v) }}</div></div>{% endfor %}
    <div class="small" style="margin-top:10px">A field counts when either the agent or the payer record has a value.</div>
    <h2 style="margin-top:16px">Safety loop <span>&middot; before anything is written back</span></h2>
    <div class="minis"><div><b>{{ safety.readbacks }}</b><span>read-backs to the rep</span></div><div><b>{{ safety.corrections }}</b><span>mis-heard values corrected by the rep</span></div>
    <div><b>{{ safety.ungrounded }}</b><span>values not found in the transcript</span></div><div><b>{{ safety.flagged }}</b><span>calls routed to a human</span></div></div>
  </div>
</div>

<div class="card" style="margin-bottom:16px"><h2>Calls <span>&middot; {{ calls|length }}{% if calls|length < n %} of {{ n }}{% endif %} shown</span></h2>
<table><tr><th>Claim</th><th>Payer</th><th>Status</th><th>Paid</th><th>Check / EFT</th><th>CARC / RARC</th><th>Reference</th><th>Rep</th><th>Next action</th><th>Call</th><th>Turns</th><th>Review</th><th>Fields</th></tr>
{% for c in calls %}<tr>
<td class="mono">{{ c.id }}</td><td>{{ c.payer }}</td><td><span class="pill" style="background:{{ colors[c.r.status] }}">{{ labels[c.r.status] }}</span></td>
<td class="mono">{{ c.r.paid_amount and ('$' ~ c.r.paid_amount) or '' }}</td><td class="mono">{{ c.r.check_eft_number or '' }}</td>
<td class="mono">{{ (c.r.carc_codes + c.r.rarc_codes)|join(' ') }}</td><td class="mono">{{ c.r.call_reference or '' }}</td><td>{{ c.r.rep_name or '' }}</td>
<td>{{ c.r.next_action|replace('_',' ') }}</td><td class="mono">{{ mmss(c.r.call_duration_s) }}</td><td class="mono">{{ c.r.turns }}</td>
<td>{% if c.r.needs_review %}<span class="flag" title="{{ c.r.review_reasons|join('; ') }}">review</span>{% else %}<span class="okb">auto</span>{% endif %}</td>
<td class="acc {{ 'bad' if c.ok < c.tot else '' }}">{{ c.ok }}/{{ c.tot }}</td></tr>{% endfor %}
</table></div>

{% if example %}<div class="split">
<div class="card"><h2>Example call <span>&middot; {{ example.id }} &middot; {{ example.payer }} &middot; {{ mmss(example.r.call_duration_s) }}</span></h2>
{% if example.audio %}<audio controls src="{{ example.audio }}"></audio>{% endif %}
<div class="chat">{% for e in example.transcript %}
{% if e.who == 'dtmf' %}<div class="dtmf">keypad {% for k in e.text %}<span class="key">{{ k }}</span>{% endfor %}</div>
{% elif e.who == 'hold' %}<div class="hold">on hold &middot; &ldquo;{{ e.text }}&rdquo;</div>
{% elif e.who == 'system' %}<div class="hold">{{ e.text }}</div>
{% else %}<div class="msg {{ e.who }}"><div class="who">{{ {'ivr':'IVR','rep':'Payer rep','agent':'Agent (Ava)'}[e.who] }}<span class="t">{{ mmss(e.t) }}</span></div>{{ e.text }}{% if e.heard is not none and e.heard != e.text %}<span class="heard"><b>ASR heard:</b> {{ e.heard }}</span>{% endif %}</div>{% endif %}
{% endfor %}</div></div>
<div class="card"><h2>Written back <span>&middot; validated ClaimStatus</span></h2>
<dl class="facts">{% for k,v in example_facts %}<dt>{{ k }}</dt><dd class="{{ 'mono' if k in mono_keys else '' }}">{{ v }}</dd>{% endfor %}</dl>
<h2 style="margin-top:14px">Grounding <span>&middot; every value traced to the transcript</span></h2>
<div>{% for k,v in example.r.grounding.items() %}<span class="{{ 'okb' if v else 'flag' }}" style="margin:0 6px 6px 0;display:inline-block">{{ k }}</span>{% endfor %}</div>
<h2 style="margin-top:14px">PHI disclosed <span>&middot; only what the payer asked for</span></h2>
<div class="small">{{ example.r.phi_disclosed|join(', ') }}</div>
</div></div>{% endif %}

<footer>{{ footnote }}</footer>
</div></body></html>"""


def _pct(v) -> str:
    return "n/a" if v is None else f"{100 * v:.0f}%" if v in (0, 1) else f"{100 * v:.1f}%"


def _mmss(s) -> str:
    s = float(s or 0)
    return f"{int(s // 60)}:{int(s % 60):02d}"


def render(records: list[dict], summary: dict, meta: dict, out: Path, title: str = "Claim-status call report",
           example_id: str | None = None, breakdown_key: str | None = "payer", max_rows: int = 40,
           footnote: str = "") -> Path:
    o = summary["overall"]
    n = o["n"]
    counts: dict[str, int] = {}
    for r in records:
        counts[r["result"]["status"]] = counts.get(r["result"]["status"], 0) + 1
    outcome = [(s, counts[s]) for s in STATUS_COLORS if counts.get(s)]
    calls = []
    for r in records[:max_rows]:
        m = r["metrics"]
        app = m["applicable"]
        calls.append({"id": r["scenario"]["id"].split("-")[0] if r["scenario"]["id"].startswith("S") else r["scenario"]["id"],
                      "payer": r.get("payer") or r["scenario"]["payer"].capitalize(), "r": r["result"],
                      "ok": sum(m["match"][f] for f in app), "tot": len(app)})
    ex = None
    if records:
        pick = next((r for r in records if r["scenario"]["id"] == example_id), None) or records[0]
        ex = {"id": pick["scenario"]["id"], "payer": pick.get("payer") or pick["scenario"]["payer"],
              "r": pick["result"], "transcript": pick["transcript"], "audio": pick.get("audio")}
    facts = []
    if ex:
        r = ex["r"]
        for k, label in [("status", "Status"), ("paid_amount", "Paid amount"), ("payment_method", "Method"),
                         ("check_eft_number", "Check / EFT #"), ("paid_date", "Paid date"), ("carc_codes", "CARC"),
                         ("rarc_codes", "RARC"), ("denial_reason", "Denial reason"), ("pending_reason", "Pending reason"),
                         ("call_reference", "Call reference"), ("rep_name", "Rep"), ("next_action", "Next action"),
                         ("review_reasons", "Review reasons")]:
            v = r.get(k)
            if v in (None, [], ""):
                continue
            if isinstance(v, list):
                v = ", ".join(v)
            if k == "paid_amount":
                v = f"${v}"
            if k == "payment_method":
                v = str(v).upper() if v == "eft" else str(v).capitalize()
            facts.append((label, str(v).replace("_", " ") if k in ("status", "next_action") else v))
    ivr_t = hold_t = rep_t = 0.0
    for r in records:
        dur, hold = r["result"]["call_duration_s"], r["result"]["hold_s"]
        first_rep = next((e["t"] for e in r["transcript"] if e["who"] == "rep"), None)
        if first_rep is None:
            ivr_t += max(0.0, dur - hold)
        else:
            ivr_t += max(0.0, first_rep - hold)
            rep_t += max(0.0, dur - first_rep)
        hold_t += hold
    rb = corr = 0
    for r in records:
        prev_rb = False
        for e in r["transcript"]:
            if e["who"] == "agent":
                prev_rb = bool(re.search(r"read (that|it)? ?back|to confirm", e["text"], re.I))
                rb += prev_rb
            elif e["who"] == "rep" and prev_rb:
                corr += bool(re.match(r"\s*no\b", e["text"], re.I))
                prev_rb = False
    safety = {"readbacks": rb, "corrections": corr,
              "ungrounded": sum(1 for r in records for v in r["result"]["grounding"].values() if not v),
              "flagged": sum(1 for r in records if r["result"]["needs_review"])}
    k = max(1, len(records))
    time_split = [("IVR navigation", ivr_t / k, "#64748b"), ("On hold", hold_t / k, "#cbd5e1"),
                  ("Talking to the rep", rep_t / k, "#0f766e")]
    time_total = sum(v for _, v, _ in time_split)
    breakdown = None
    if breakdown_key and f"by_{breakdown_key}" in summary:
        order = {"none": 0, "low": 1, "medium": 2, "high": 3}
        breakdown = sorted(summary[f"by_{breakdown_key}"].items(), key=lambda kv: (order.get(kv[0], 9), kv[0]))
    env = Environment(autoescape=True)
    env.globals.update(pct=_pct, mmss=_mmss)
    page = env.from_string(TEMPLATE).render(
        title=title, meta={**meta, "generated": meta.get("generated") or datetime.now().strftime("%Y-%m-%d %H:%M")},
        n=n, o=o, outcome=outcome, colors=STATUS_COLORS, labels=STATUS_LABEL, fields=SCORED_FIELDS,
        flabels=FIELD_LABEL, calls=calls, example=ex, example_facts=facts,
        mono_keys={"Paid amount", "Check / EFT #", "Paid date", "CARC", "RARC", "Call reference"},
        breakdown=breakdown, breakdown_key=(breakdown_key or "").capitalize(), time_split=time_split,
        time_total=time_total, safety=safety,
        breakdown_title=f"By {breakdown_key}" if breakdown_key else "",
        footnote=footnote or ("All payers, patients, NPIs, claim numbers and representatives are fictional. "
                              "Accuracy is measured against the simulator's hidden claim record; read-back "
                              "confirmation and a transcript grounding check gate every write-back."))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    return out


def render_from_results(results_json: Path, out: Path, **kw) -> Path:
    data = json.loads(results_json.read_text())
    return render(data["calls"], data["summary"], {"mode": data["mode"], "nlu": data["nlu"], "asr": data.get("asr")},
                  out, **kw)


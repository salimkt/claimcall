# claimcall

**An AI voice agent that phones health-insurance payers, gets through the IVR, waits on hold, talks to the claims rep, and writes a validated claim status back to the AR worklist.**

It runs end to end on an 8 GB M1 MacBook against simulated payers (text or real audio on an 8 kHz μ-law phone line), and the line abstraction is built so a real Twilio Media Streams call plugs into the same agent.

> Everything here is synthetic. The payers (Acme Health Plan, Northwind Mutual, Pinecrest Health Alliance), patients, NPIs, claim numbers, reference numbers and reps are invented. NPIs start with 9 (outside the issued range), TINs use the never-issued `00` prefix, and phone numbers use the reserved `555-01xx` block. No real insurer, IVR, PHI or phone number is used anywhere.

![claimcall report](docs/report.png)

### Listen to two calls (full voice loop on an 8 kHz phone line)

| Call | Payer | What happens | Audio | Transcript |
|---|---|---|---|---|
| AR-1001 | Acme Health Plan | IVR navigation, keypad entry, hold, rep conversation, EFT trace and paid amount read back and confirmed. Written back as **paid**, no review needed. 4 min 14 s. | [mp3](docs/demo-calls/AR-1001.mp3) | [txt](docs/demo-calls/AR-1001.transcript.txt) |
| AR-1006 | Northwind Mutual | Denial with a coordination-of-benefits reason. Phone-quality ASR garbles the remark code ("MA04" heard as "ME04") and the reason text ("another payer" as "another pair"). The agent keeps asking instead of guessing, hits its 80-turn limit, writes nothing unconfirmed and routes the claim to a **human**. A safe failure. | [mp3](docs/demo-calls/AR-1006.mp3) | [txt](docs/demo-calls/AR-1006.transcript.txt) |

The transcripts show what the payer said next to what the agent heard, for example "followed by the pound sign" heard as "followed by the power sign".

## The problem

In US revenue-cycle management (RCM), every claim that hasn't paid after 30 to 45 days lands on an AR follow-up worklist. Someone has to call the payer: dial the provider line, get through the IVR (provider or member, claims or eligibility, NPI, claim number, date of birth), wait on hold for anywhere from a few minutes to half an hour, and then ask a rep the same questions every time:

- Is the claim paid, denied, pending, in process, or not on file?
- If paid: how much, on what date, by check or EFT, and what's the check or trace number?
- If denied: which CARC/RARC codes, and why?
- What's the reference number for this call, and who am I speaking with?

Then they type the answers into the billing system and decide the next action (post the payment, appeal, correct and resubmit, send records). Portals and 276/277 claim-status transactions answer part of this, but denial details and anything non-standard still go through the phone. AR callers spend most of their day in IVRs and on hold, and the output is a handful of structured fields per call. It's a well-defined, high-volume, verifiable task, which is why companies like LunaBill (YC F25) automate these calls.

claimcall is my take on that system, with the emphasis on what makes it safe to run unattended: deterministic control where the task allows it, an LLM only where the language is open, read-back confirmation of every number, a grounding check on every extracted value, and a human-review queue for anything that doesn't verify.

## How it works

```mermaid
flowchart LR
    WL[(AR worklist CSV)] --> RUN[Batch runner]
    RUN --> AG

    subgraph AG[Caller agent]
        direction TB
        LISTEN[Listen<br/>silero VAD, Whisper ASR] --> PHASE{Who is talking?}
        PHASE -->|IVR prompt| NAV[IVR navigator<br/>deterministic: parse options,<br/>score intent, send DTMF]
        PHASE -->|hold| HOLD[wait_on_hold]
        PHASE -->|live rep| DM[Dialogue manager<br/>checklist per claim status,<br/>read-back every number]
        DM <--> NLU[Rep NLU<br/>Qwen3-4B via MLX or vLLM<br/>+ regex guardrails]
        DM --> GR[Grounding check<br/>every value must appear<br/>in the transcript]
    end

    AG <-->|"Line: text-sim | audio-sim | Twilio (stub)"| SIM

    subgraph SIM[Payer simulator]
        direction TB
        IVR[YAML IVR tree<br/>menus, keypad entry,<br/>re-prompts] --> Q[Hold] --> REP[Scripted rep<br/>hidden claim record,<br/>5 behaviours]
    end

    GR --> OUT[Validated ClaimStatus]
    OUT --> CSV[(worklist_updated.csv)]
    OUT --> JS[results.json]
    OUT --> HTML[report.html]
    OUT -.->|needs_review| HUMAN[Human review queue]
```

**One call, step by step**

1. `get_claim(row)` loads the worklist row. The agent dials the payer's (fictional) provider line.
2. **IVR**: each prompt is transcribed and parsed for options (`For claim status, press 2`, `press 1 for eligibility, 2 for claims`, `you can say "I'm calling from a provider's office"`) and for data-entry requests (NPI, TIN, claim number, member ID, DOB or date of service, including the digit format: `MMDDYYYY`, `YYYYMMDD` or `MMDDYY`). Options are scored against the goal (provider, then claims, then status, then a representative), so re-ordered menus and "our options have changed" still work. No payer path is hard-coded. Read-backs like "You entered 9 3 1 4..." are compared with what was sent before pressing 1.
3. **Hold**: the agent recognises hold announcements, keeps listening and gives up after 45 minutes (`hold_timeout`, next action `retry_call`).
4. **Rep**: the agent discloses that it's an automated assistant, answers verification questions with only the item asked for, states the claim, and works through a per-status checklist (paid: amount, date, check/EFT number; denied: CARC/RARC and reason; pending: what's missing; always: reference number and rep name). Every identifier, amount, date and code is read back; the rep's correction is taken and read back again.
5. `record_outcome` writes a pydantic-validated `ClaimStatus`; a rules table maps status and CARC to the next action (CO-197 → request retro auth, CO-29 → timely-filing appeal, CO-16 → correct and resubmit...). Anything ungrounded, unconfirmed or missing goes to human review.

The tool surface (`get_claim`, `send_dtmf`, `say`, `wait_on_hold`, `record_outcome`, `hangup`) is defined once with OpenAI-style JSON schemas in [`agent/caller.py`](src/claimcall/agent/caller.py). The default policy calls them deterministically and every call is logged with its timestamp.

### Two simulation modes

| | text-sim | audio-sim |
|---|---|---|
| Payer speech | text through a seeded ASR-noise model: digit confusions (five/nine), dropped digits, teen/ty swaps, "press two" → "press to", dropped words; four levels | macOS `say` → resampled to 8 kHz → 300-3400 Hz band → line hiss → G.711 μ-law round trip |
| Agent hears | the noisy text | silero VAD → faster-whisper |
| Agent speaks | text | `say` → 8 kHz μ-law (written into the call recording) |
| DTMF | events | real dual tones on the line, decoded by a Goertzel detector on the payer side |
| Clock | virtual (speech length, keypresses, hold) | real audio timeline |
| Use | 76-scenario evals in under a second (rules) or ~20 min (LLM) | demo calls with WAV + transcript |

### Payer simulator

Three payers, each a YAML tree ([`payer_sim/payers/`](src/claimcall/payer_sim/payers)) with different structures:

- **Acme Health Plan**: classic DTMF tree, NPI with "you entered... press 1" confirmation, claim number + 8-digit DOB, automated status read-out, then `press 0` for a rep.
- **Northwind Mutual**: speech-first IVR ("in a few words, tell me what you're calling about") that rejects keypresses, then say-or-press menus, TIN, member ID digits only, DOB as `YYYYMMDD`, first date of service; always transfers to a rep. Reference numbers carry a letter prefix ("R as in Robert").
- **Pinecrest Health Alliance**: language menu, non-sequential option numbers, TIN, claim number, 6-digit DOB, a terse "status of finalized" read-out.

The IVR engine handles re-prompts on invalid or missing input, retries, `on_fail` transfers, dropped DTMF digits, and a "menu options have changed" variant that shuffles keys. The rep answers from a hidden `ClaimTruth` with five behaviours: `standard`, `terse` (you must ask for each field), `chatty` (volunteers everything at once, including distractor amounts such as allowed amount and patient responsibility), `spells` (digits in words, letters phonetically) and `callback` (asks for a callback number first). Edge behaviours: transfer to another unit (second hold, new rep, re-verification), dropped call, long hold and hold beyond the agent's limit.

## Results

All numbers below come from runs in this repo (`evals/results/*/metrics.json`). Accuracy is exact match against the simulator's hidden claim record. **Silent errors** are calls where a written-back field is wrong *and* the call wasn't flagged for review. That's the number that matters for unattended automation.

| Run (76 scenarios each) | Rep understanding | Task success | Field accuracy | Sent to review | Silent errors | Runtime |
|---|---|---|---|---|---|---|
| Dev set | regex rules | **98.7%** | 99.4% | 7.9% | **0%** | 0.4 s |
| Held-out set, first run | regex rules | 96.1% | 99.1% | 6.6% | 2.6% | 1.7 s |
| Held-out set, after 2 bug fixes | regex rules | 98.7% | 99.4% | 6.6% | 0% | 0.4 s |
| Dev set, read-back **off** (ablation) | regex rules | 76.3% | 94.4% | 5.3% | **23.7%** | 0.3 s |
| Dev set | Qwen3-4B (4-bit, MLX) + regex guardrails | 96.1% | 99.5% | 15.8% | 1.3% | 30 min on an M1 |

**Read-back is the single most important feature.** Turn it off and a quarter of calls write a wrong value without anyone noticing. With it on, the agent repeats every number to the rep, so mis-heard digits get corrected on the call instead of in the AR system. The local LLM sends more calls to review (15.8%), which is the right direction for an unattended agent. Its one silent error is in `evals/results/mlx/calls.jsonl`.

### What the numbers do and don't say

- The simulator and the agent were both written by me, and I developed the agent by reading failures on the dev scenarios (seed 7). The held-out set (seed 2027) comes from the same generator with different claims, behaviours and noise draws. Its first run is reported as-is. I then fixed the two bugs it exposed (a rep-name regex grabbing "Can" when ASR dropped the name; a stale rep name after an unannounced transfer), so the post-fix held-out number is no longer clean.
- The regex NLU scores so well because the scripted rep's language is templated. Real reps aren't, and that's the case the LLM path exists for. The LLM numbers measure a 4-bit 4B model on the same templated rep, so read them as "works with a small local model", not "generalises to real payers".
- Text-sim noise is a synthetic error model, not an acoustic one. The audio demos are the reality check, and they show different errors (for example "EFT" heard as "F", "Enter" heard as "to the").

## Design choices

**Deterministic IVR navigation, LLM only for the rep.** IVRs are finite-state machines with formulaic prompts; regex option parsing plus intent scoring is fast (no model call per prompt), auditable, and testable. Pressing keys rather than speaking whenever the IVR allows it avoids a whole class of speech-recognition failures on the payer side. The rep conversation is where the language is open, so that's where the LLM goes, and even there it only *understands*. A checklist decides what to ask, what to disclose and when the call is done. The LLM never decides that a call is finished and never chooses what PHI to share.

**Read-back confirmation.** AR callers read numbers back, so the agent does too, for every check/EFT number, amount, paid date, CARC/RARC and reference number. In the ablation it's the single most important safety feature (see table): without it, mis-heard digits go straight into the billing system.

**Grounding check.** After the call, every extracted value must be found in the payer side of the transcript, after normalising spoken numbers ("four four one" = "441"), money, dates, phonetic letters and code formats ("C O one ninety-seven" = `CO-197`). A value the model invented or moved from the allowed amount to the paid amount gets flagged. The unit tests include an LLM that hallucinates a check number; grounding catches it and the call goes to review.

**Human in the loop by construction.** `needs_review` is set for ungrounded values, unconfirmed read-backs, missing required fields, contradictory results (payment on a denial) and failed calls (`hold_timeout`, `payer_hung_up`). The metric I optimise is silent errors, not raw accuracy: a call that's honestly flagged costs a human two minutes, while a silently wrong check number costs a posting error and a second call.

**Plausibility guards.** Paid dates must fall between the date of service and the call date, and the paid amount can't exceed billed charges. These catch ASR errors like "2026" heard as "2426" before read-back even starts.

**LLM guardrails.** The LLM returns JSON only. Every value passes through the same validators as the regex path, and requests it reports ("they asked for the NPI") are accepted only if the rep's words contain evidence for them. A read-back is never confirmed if the regex path hears a "no". Unparseable output falls back to the regex NLU for that turn. In the default `hybrid` mode the regex NLU also fills slots the LLM missed. `--nlu mlx-pure` runs the raw model as an ablation.

**Local-first models, fast turns.** Qwen3-4B-Instruct-2507 (4-bit, MLX) runs on the laptop; the same interface talks to any OpenAI-compatible server (vLLM) for production GPUs. The static system prompt's KV cache is pre-filled once and reused on every turn, which cut per-turn latency from about 6.5 s to about 1.2 s on the M1.

**Auditable next action.** Status + CARC → next action is a lookup table in [`nextaction.py`](src/claimcall/nextaction.py), not a model output, so a billing manager can read and change it.

## HIPAA and compliance notes

This repo uses only synthetic data. A production deployment would need at least:

- **BAAs** with every vendor that touches PHI: telephony, any hosted ASR/LLM, storage and logging. Self-hosting the models (MLX on-prem, vLLM in your VPC) shrinks that list. The LLM interface is provider-agnostic for that reason.
- **Minimum necessary disclosure.** The agent volunteers only the claim number and date of service; NPI, TIN, patient name, DOB, member ID and callback number are given only when the payer asks (`phi_disclosed` is recorded per call; 4.5 items on average in the evals).
- **Audio retention.** Recording is off by default in the Twilio sketch (`record=False`). Store transcripts instead of audio where possible, redact them, set a retention window, and encrypt at rest and in transit. The demo WAVs here exist only because the data is synthetic.
- **Consent and disclosure.** The agent identifies itself as an automated assistant at the start of every rep conversation. Call-recording consent rules (including two-party-consent states) apply to the recording, not just to the people on the call.
- **Audit trail.** Every tool call (DTMF, utterance, outcome) is logged with a timestamp, and every write-back carries its grounding map and review reasons.

## Run it

Needs [uv](https://docs.astral.sh/uv/). Unit tests, the eval gate and text-sim run anywhere (the CI workflow targets Linux). MLX and the audio demo need an Apple-Silicon Mac (macOS `say`).

```bash
uv sync
uv run pytest -q                       # unit tests + eval CI gate (76 text-sim calls, no models)

uv run claimcall gen-data              # synthetic worklist, hidden payer records, dev + held-out scenarios
uv run claimcall run --worklist data/worklist.csv --mode text                  # rules NLU, <1 s
uv run claimcall run --worklist data/worklist.csv --mode text --nlu mlx        # Qwen3-4B on MLX
uv run claimcall run --worklist data/worklist.csv --mode audio --nlu mlx \
    --claims AR-1001,AR-1006 --asr small.en                                    # full voice loop

uv run claimcall eval                                  # 76 scenarios, rules NLU
uv run claimcall eval --no-readback                    # ablation
uv run claimcall eval --nlu mlx                        # LLM NLU (~30 min on an 8 GB M1)
uv run claimcall eval --nlu openai --base-url http://gpu-box:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507
```

Each run writes `worklist_updated.csv`, `results.json` (full transcripts, tool calls, NLU parses), `report.html`, and for audio runs one WAV and transcript per call.

Machine notes: built and measured on an 8 GB M1. The `pyproject.toml` pins wheels that work with this machine's macOS 13-era wheel tags (`mlx==0.29.3`, `onnxruntime==1.23.2`, `av==15.1.0`) and forbids source builds. Only one heavy model is loaded at a time: in audio mode that's Qwen3-4B (about 2.5 GB) next to the small Whisper model.

## Repository layout

```
src/claimcall/
  payer_sim/      YAML IVR trees (payers/*.yaml), IVR engine, scripted rep, PayerSim
  agent/          caller loop + tools, IVR navigator, dialogue manager, regex NLU, LLM NLU/backends
  telephony/      Line protocol, TextLine + ASR-noise model, AudioLine, DSP (μ-law, DTMF/Goertzel),
                  TTS (say), ASR (VAD + faster-whisper), Twilio Media Streams adapter (stub)
  evals/          expected values, per-field scoring, aggregate metrics
  models.py       WorklistRow, ClaimStatus (pydantic), enums
  grounding.py    transcript grounding check
  numbers.py      spoken-number, money, date, ID and CARC/RARC normalisation
  nextaction.py   status + CARC -> next action rules
  report.py       static HTML report
  runner.py, cli.py
evals/            scenarios.jsonl (dev), scenarios_holdout.jsonl, thresholds.yaml, results/
data/             worklist.csv (what the billing team sees), payer_truth.json (hidden, simulator only)
tests/            unit tests, eval gate, slow audio test (CLAIMCALL_SLOW=1)
docs/             report screenshot, demo call audio + transcripts
```

## Plugging in a real line

[`telephony/twilio.py`](src/claimcall/telephony/twilio.py) documents the production wiring and implements the parts that can be tested offline: the Media Streams message codec (base64 μ-law 20 ms frames, `mark`, `clear` for barge-in), an endpointer that turns 20 ms frames into utterances, and a `TwilioMediaStreamLine` implementing the same `Line` protocol as the simulators. Placing the call (`calls.create` with `<Connect><Stream>`) is deliberately not implemented. Nothing in this repo dials a real number.

## Limitations

- **Simulated payers only.** The scripted rep is templated, so in-distribution scores are optimistic. Real IVRs have hold music, barge-in, speech-only prompts and far more variety.
- **Half-duplex turn-taking.** The agent waits for each prompt to finish: no barge-in, no streaming ASR, no DTMF type-ahead. Latency isn't optimised; a real deployment needs streaming ASR and sub-second turns.
- **The payer side reads the agent's text in audio mode.** The agent's speech is synthesised into the recording, but the simulator doesn't run ASR on it. DTMF *is* decoded from the audio.
- **Demo holds are capped at 15 s** in audio mode so the recordings stay listenable. Text-sim uses the full simulated hold (1 to 60 minutes).
- One claim per call; human AR callers often batch several claims with the same rep.
- English only. The ASR-noise model is synthetic. The eval set is 76 scenarios, built by the same author as the agent.
- No real phone call has been placed. The Twilio adapter is untested against Twilio, and the CI workflow hasn't run on GitHub yet.

## Roadmap

- Streaming Twilio Media Streams loop with partial ASR, barge-in and DTMF type-ahead; measure latency per turn.
- Per-payer IVR maps learned from successful calls (skip known prompts, detect tree changes).
- LLM-driven adversarial rep simulator and consented real-call recordings for evals; ASR word-confidence feeding the review decision.
- Multiple claims per call; 276/277 EDI first, phone only when EDI can't answer.
- A review-queue UI where a biller confirms flagged fields while listening to the exact audio span.

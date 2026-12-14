"""LLM backends behind one tiny interface, plus the LLM-based rep NLU.

  MLXLLM          local Apple-Silicon inference with mlx-lm (default Qwen3-4B-Instruct-2507 4-bit).
                  Keeps the KV cache of the static system prompt and reuses it on every turn.
  OpenAICompatLLM any /v1/chat/completions server: vLLM, llama.cpp server, a hosted endpoint.

LLMNLU asks the model for JSON only; every value is then normalised and validated by the same
code as the regex NLU (coerce_fact), and later grounded against the transcript. If the model
returns unusable JSON the turn falls back to the regex NLU, so a bad generation degrades the
call instead of breaking it.
"""
from __future__ import annotations

import json
import re
import time
from typing import Protocol

from .nlu import NO_RE, REQUEST_PATTERNS, WAIT_RE, YES_RE, NLUContext, NLUResult, RulesNLU

EXTRA_EVIDENCE = {"purpose": r"|help|calling about|calling for|reason for", "caller_name": r"|\bname\b",
                  "dob": r"|birth", "claim_number": r"|claim"}

DEFAULT_MLX_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"


class LLM(Protocol):
    name: str

    def chat(self, system: str, user: str, max_tokens: int = 256) -> str: ...


class MLXLLM:
    def __init__(self, model: str = DEFAULT_MLX_MODEL):
        from mlx_lm import load

        self.name = f"mlx:{model.split('/')[-1]}"
        self.model, self.tok = load(model)
        self._prefix_key: str | None = None
        self._prefix_cache = None
        self._prefix_len = 0
        self.calls = 0
        self.gen_s = 0.0

    def _ensure_prefix(self, system: str) -> None:
        """Pre-fill and keep the KV cache for the (static) system prompt."""
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        if self._prefix_key == system:
            return
        prefix = self.tok.apply_chat_template([{"role": "system", "content": system}], tokenize=False)
        ids = self.tok.encode(prefix, add_special_tokens=False)
        cache = make_prompt_cache(self.model)
        self.model(mx.array(ids)[None], cache=cache)
        mx.eval([c.state for c in cache])
        self._prefix_key, self._prefix_cache, self._prefix_len, self._prefix_ids = system, cache, len(ids), ids

    def chat(self, system: str, user: str, max_tokens: int = 256) -> str:
        from mlx_lm import generate
        from mlx_lm.models.cache import trim_prompt_cache
        from mlx_lm.sample_utils import make_sampler

        t0 = time.time()
        self._ensure_prefix(system)
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        full = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        ids = self.tok.encode(full, add_special_tokens=False)
        cache = self._prefix_cache
        if ids[: self._prefix_len] == self._prefix_ids:
            rest = ids[self._prefix_len:]
        else:  # template did not render the system block as a pure prefix; no reuse
            from mlx_lm.models.cache import make_prompt_cache
            cache, rest = make_prompt_cache(self.model), ids
        out = generate(self.model, self.tok, prompt=rest, max_tokens=max_tokens, prompt_cache=cache,
                       sampler=make_sampler(temp=0.0), verbose=False)
        if cache is self._prefix_cache:
            extra = cache[0].offset - self._prefix_len
            if extra > 0:
                trim_prompt_cache(cache, extra)
        self.calls += 1
        self.gen_s += time.time() - t0
        return out


class OpenAICompatLLM:
    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY"):
        import httpx

        self.name = f"openai:{model}"
        self.client = httpx.Client(base_url=base_url.rstrip("/"), timeout=120,
                                   headers={"Authorization": f"Bearer {api_key}"})
        self.model = model
        self.calls = 0
        self.gen_s = 0.0

    def chat(self, system: str, user: str, max_tokens: int = 256) -> str:
        t0 = time.time()
        r = self.client.post("/chat/completions", json={
            "model": self.model, "temperature": 0, "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        r.raise_for_status()
        self.calls += 1
        self.gen_s += time.time() - t0
        return r.json()["choices"][0]["message"]["content"]


NLU_SYSTEM = """You are the listening component of a phone agent that calls US health-insurance payers to check claim status for a medical billing office.
Each turn you get the payer representative's latest words as a speech-recognition transcript (it may contain recognition errors) and what our agent said just before.
Return ONLY a compact JSON object. Include a key only if the representative's latest words state it:
  "status": "paid" | "denied" | "pending" | "in_process" | "not_on_file"
  "paid_amount": the amount the payer PAID, e.g. "412.50" (never the allowed, billed or patient-responsibility amount)
  "paid_date": date the payment was issued, "YYYY-MM-DD"
  "payment_method": "check" | "eft"
  "check_eft_number": check number or EFT trace number, digits/letters only, no spaces
  "carc_codes": list like ["CO-197"]; "rarc_codes": list like ["N115"] ([] if they say there is no remark code)
  "denial_reason": short phrase in their words; "pending_reason": short phrase in their words
  "call_reference": the reference number for this call, digits/letters only, no spaces ("R as in Robert" is R)
  "rep_name": the representative's own first name
  "requests": what the representative's latest words ask US to provide, any of ["caller_name","npi","tin","patient_name","dob","member_id","claim_number","dos","billed_amount","callback_number","purpose"] ("purpose" = they ask how they can help or why we are calling). Never copy a request from what our agent said.
  "confirm": true if they confirm our read-back is correct, false if they say it is wrong
  "waiting": true if they only ask us to wait while they look something up
  "transfer": true if they are transferring the call
  "reply": only if they ask a question not covered by "requests", one short polite sentence answering it
Rules: copy numbers exactly as heard; convert spoken numbers to digits ("four four one" -> "441"); never guess a value that was not said; output {} if nothing applies.
Examples:
Agent: "What was the paid amount?" Rep: "we paid three hundred twelve dollars and forty cents" -> {"paid_amount":"312.40"}
Agent: "Hi, this is Ava..." Rep: "Thanks. And what's the provider's NPI?" -> {"requests":["npi"]}
Agent: "The NPI is 9 1 2 3 4 5 6 7 8 9." Rep: "Thank you. How can I help you today?" -> {"requests":["purpose"]}
Agent: "Let me read that back. The check number is 5 5 1 2. Is that correct?" Rep: "No, it's 5 5 1 7." -> {"confirm":false,"check_eft_number":"5517"}
Agent: "...date of service June 3, 2026." Rep: "Let me pull that up. One moment. That claim was denied on July 2, 2026 with reason code CO 50, remark code N115." -> {"status":"denied","carc_codes":["CO-50"],"rarc_codes":["N115"]}
Agent: "Can I get a reference number for this call?" Rep: "Sure, it's B as in Boy 7 7 1 0 2." -> {"call_reference":"B77102"}"""

SLOTS = ("status", "paid_amount", "paid_date", "payment_method", "check_eft_number", "carc_codes", "rarc_codes",
         "denial_reason", "pending_reason", "call_reference", "rep_name")
REQS = {"caller_name", "npi", "tin", "patient_name", "dob", "member_id", "claim_number", "dos", "billed_amount",
        "callback_number", "purpose"}


def _parse_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError(f"no JSON in {text[:120]!r}")
    return json.loads(m.group(0))


class LLMNLU:
    """LLM understanding with deterministic guardrails.

    hybrid=True (default): slots the LLM missed are filled from the regex NLU, and read-back
    confirmations use the regex verdict when the LLM gives none. hybrid=False is the ablation
    that measures the raw model.
    """

    def __init__(self, llm: LLM, hybrid: bool = True):
        self.llm = llm
        self.hybrid = hybrid
        self.name = f"llm:{llm.name}" + ("+rules" if hybrid else "")
        self.fallback = RulesNLU()
        self.fallbacks = 0
        self.turns = 0

    def parse(self, text: str, ctx: NLUContext) -> NLUResult:
        self.turns += 1
        hint = f' (we are waiting for them to confirm our read-back of the {ctx.awaiting_readback})' if ctx.awaiting_readback else ""
        user = f'Agent said: "{ctx.last_agent}"{hint}\nRepresentative said: "{text}"\nJSON:'
        try:
            data = _parse_json(self.llm.chat(NLU_SYSTEM, user))
            if not isinstance(data, dict):
                raise ValueError("not an object")
        except Exception:  # noqa: BLE001 - any model failure degrades to the rules NLU
            self.fallbacks += 1
            res = self.fallback.parse(text, ctx)
            res.source = "rules-fallback"
            return res
        facts = {k: data[k] for k in SLOTS if k in data and data[k] not in (None, "")}
        # guardrail: a request is only accepted if the rep's words contain evidence for it
        low = text.lower()
        reqs = [r for r in data.get("requests", []) or []
                if r in REQS and re.search(REQUEST_PATTERNS[r] + EXTRA_EVIDENCE.get(r, ""), low)]
        conf = data.get("confirm")
        rules = self.fallback.parse(text, ctx)
        if conf is True and rules.confirm is False:
            conf = False  # conservative: never confirm a read-back the rep may have rejected
        if conf is not None and not (YES_RE.search(text) or NO_RE.search(text) or facts):
            conf = rules.confirm  # no lexical evidence of a yes/no: don't trust the model's verdict
        if self.hybrid:
            if conf is None:
                conf = rules.confirm
            for k, v in rules.facts.items():
                facts.setdefault(k, v)
            reqs += [r for r in rules.requests if r not in reqs]
        return NLUResult(
            facts=facts, requests=reqs,
            confirm=conf if isinstance(conf, bool) and ctx.awaiting_readback else None,
            waiting=bool(data.get("waiting")) and not facts and not reqs and bool(WAIT_RE.search(text)),
            transfer=bool(data.get("transfer")),
            reply=data.get("reply") if isinstance(data.get("reply"), str) else None,
            source="llm",
        )

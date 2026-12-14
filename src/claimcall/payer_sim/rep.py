"""Scripted payer representative with seeded variation.

The rep answers from the hidden ClaimTruth. Behaviours change *how* facts are delivered:

  standard  facts in plain sentences, one at a time when asked
  terse     bare answers ("It's paid."), the caller must ask for every field
  chatty    volunteers everything at once, including distractor numbers (allowed amount,
            patient responsibility) and the reference number
  spells    reads identifiers digit by digit in words and letters phonetically
  callback  asks for a callback number before giving information

Edge behaviours (transfer to another unit, dropped call) are set by SimSettings.
"""
from __future__ import annotations

import random
import re
from decimal import Decimal

from ..models import ClaimState
from ..numbers import (date_words, digit_words, digits_of, find_amounts, find_carcs, find_dates, find_rarcs, longest_id,
                       money_words, normalize, normalize_id, say_date, say_money)
from .config import PayerConfig
from .ivr import Out, SimLog
from .truth import ClaimTruth, Provider, SimSettings

PHONETIC = {"A": "Adam", "B": "Boy", "C": "Charlie", "D": "David", "E": "Edward", "F": "Frank",
            "G": "George", "H": "Henry", "J": "John", "K": "King", "L": "Larry", "M": "Mary",
            "N": "Nancy", "P": "Paul", "R": "Robert", "T": "Tom", "V": "Victor", "W": "William"}

CARC_TEXT = {
    "CO-16": "the claim lacks information or has a billing error",
    "CO-18": "it is an exact duplicate of a claim already processed",
    "CO-22": "this care may be covered by another payer per coordination of benefits",
    "CO-27": "the expenses were incurred after coverage terminated",
    "CO-29": "the time limit for filing has expired",
    "CO-50": "the service is not deemed a medical necessity",
    "CO-197": "precertification or authorization was absent",
}

FEMALE = ["Dana", "Priya", "Keisha", "Maria", "Jennifer", "Aisha", "Laura", "Grace", "Nicole", "Tanya"]
MALE = ["Marcus", "Luis", "Kevin", "Raj", "Tom", "Andre", "Brian", "Victor", "Sam", "Derek"]
FEMALE_VOICES = ["Moira", "Tara", "Karen", "Kathy"]
MALE_VOICES = ["Daniel", "Rishi", "Reed (English (US))"]  # "Aman" renders English as gibberish

REQUEST_TEXT = {
    "caller_name": ["Who am I speaking with?", "Can I get your name, please?", "May I have your first name?"],
    "npi": ["What's the provider's NPI?", "Can I get the NPI, please?", "And the rendering provider NPI?"],
    "tin": ["Can I have the provider's tax ID number?", "And what's the tax ID?"],
    "patient_name": ["What's the patient's first and last name?", "Can I get the member's name?"],
    "dob": ["And the patient's date of birth?", "What's the member's date of birth?"],
    "member_id": ["What's the member ID?"],
    "claim_number": ["Do you have the claim number?", "What's the claim number you're calling about?"],
    "callback_number": ["Before we go further, can I get a good callback number in case we get disconnected?"],
}
REQUEST_LABEL = {"caller_name": "your name", "npi": "NPI", "tin": "tax ID", "patient_name": "patient's name",
                 "dob": "date of birth", "member_id": "member ID", "claim_number": "claim number",
                 "callback_number": "callback number"}


def make_reference(payer: PayerConfig, rng: random.Random) -> str:
    letters = "".join(rng.choice(sorted(PHONETIC)) for _ in range(payer.reference.letters))
    digits = str(rng.randint(1, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(payer.reference.digits - 1))
    return letters + digits


class Style:
    """How a rep reads numbers aloud."""

    def __init__(self, behavior: str, rng: random.Random):
        self.b, self.rng = behavior, rng

    def ident(self, s: str) -> str:
        if self.b == "spells":
            parts = []
            for ch in s:
                parts.append(f"{ch} as in {PHONETIC[ch]}" if ch.isalpha() else digit_words(ch))
            return ", ".join(parts)
        letters = "".join(c for c in s if c.isalpha())
        digits = s[len(letters):]
        choice = self.rng.random()
        if choice < 0.4:
            body = digits
        elif choice < 0.8:
            body = " ".join(digits)
        else:
            body = " ".join(digits[i:i + 3] for i in range(0, len(digits), 3))
        return (" ".join(letters) + " " + body).strip() if letters else body

    def money(self, a: Decimal) -> str:
        return money_words(a) if self.b == "spells" else say_money(a)

    def date(self, d) -> str:
        if self.b == "spells":
            return date_words(d)
        return say_date(d) if self.rng.random() < 0.8 else d.strftime("%m/%d/%Y")

    def carc(self, c: str) -> str:
        grp, num = c.split("-")
        if self.b == "spells":
            return f"{' '.join(grp)} {digit_words(num, oh=False)}"
        return c if self.rng.random() < 0.6 else f"{grp} {num}"

    def rarc(self, r: str) -> str:
        if self.b == "spells":
            letters = re.match(r"[A-Z]+", r).group(0)
            return " ".join(f"{ch} as in {PHONETIC.get(ch, ch)}" for ch in letters) + " " + digit_words(r[len(letters):], oh=False)
        return r


class Rep:
    def __init__(self, payer: PayerConfig, claim: ClaimTruth, provider: Provider, settings: SimSettings,
                 rng: random.Random, log: SimLog, verify: list[str], is_transfer: bool = False,
                 exclude: tuple[str, ...] = ()):
        self.p, self.c, self.prov, self.s, self.rng, self.log = payer, claim, provider, settings, rng, log
        female = rng.random() < 0.55
        names = [n for n in (FEMALE if female else MALE) if n not in exclude]
        self.name = rng.choice(names)
        self.voice = rng.choice(FEMALE_VOICES if female else MALE_VOICES)
        self.ref = make_reference(payer, rng)
        self.style = Style(settings.behavior, rng)
        self.pending = list(verify)
        if settings.behavior == "callback" and "callback_number" not in self.pending:
            self.pending.insert(1, "callback_number")
        self.is_transfer = is_transfer
        self.verified = False
        self.purpose_known = False
        self.status_given = False
        self.ref_given = False
        self.fail = 0
        self.idle = 0
        self.silence_s = 0.0
        self.anything_else = 0
        self.turns_heard = 0
        self.transfer_now = False
        self.done = False
        self.last_said = ""
        log.reps.append(self.name)
        log.references.append(self.ref)

    # ---- helpers --------------------------------------------------------------------------
    def out(self, *sentences: str) -> list[Out]:
        text = " ".join(s for s in sentences if s)
        if text:
            self.last_said = text
        return [Out("say", text, "rep", self.voice)] if text else []

    def pick(self, options: list[str]) -> str:
        return self.rng.choice(options)

    def told(self, *fields: str) -> None:
        for f in fields:
            if f not in self.log.told:
                self.log.told.append(f)

    def ask_next(self) -> str:
        return self.pick(REQUEST_TEXT[self.pending[0]])

    # ---- conversation ---------------------------------------------------------------------
    def greet(self) -> list[Out]:
        dept = self.p.rep.department
        if self.is_transfer:
            hello = f"Hi, thanks for holding, this is {self.name} with {self.p.rep.transfer_unit.replace('our ', '')}."
        else:
            hello = self.pick([
                f"Thank you for calling {self.p.name} {dept}, my name is {self.name}.",
                f"Thanks for holding, this is {self.name} in {dept}.",
                f"{self.p.name}, this is {self.name} speaking.",
            ])
        return self.out(hello, self.ask_next() if self.pending else "How can I help you today?")

    def _satisfies(self, req: str, text: str) -> bool:
        low = text.lower()
        digits = digits_of(text)
        if req == "caller_name":
            return bool(re.search(r"\b(?:[Mm]y name is|[Tt]his is|I'm|I am|[Ii]t's)\s+[A-Z][a-z]+", text))
        if req == "npi":
            return self.prov.npi in digits
        if req == "tin":
            return self.prov.tin in digits
        if req == "patient_name":
            return self.c.patient_last.lower() in low and self.c.patient_first.lower() in low
        if req == "dob":
            return any(d == self.c.dob for _, d in find_dates(text))
        if req == "member_id":
            return re.sub(r"\D", "", self.c.member_id) in digits
        if req == "claim_number":
            return self.c.claim_number in digits
        if req == "callback_number":
            return "55501" in digits
        return False

    def hear(self, text: str) -> list[Out]:
        self.turns_heard += 1
        self.silence_s = 0.0
        if self.done:
            return []
        if self.s.disconnect and self.turns_heard >= 2 and not self.is_transfer:
            self.log.disconnected = True
            self.done = True
            return [Out("hangup")]
        low = text.lower()
        if re.search(r"\b(status|calling about|check on|following up|follow up)\b", low):
            self.purpose_known = True

        if self.pending:
            before = len(self.pending)
            self.pending = [r for r in self.pending if not self._satisfies(r, text)]
            if self.pending:
                if len(self.pending) < before:
                    return self.out(self.pick(["Thank you.", "Okay.", "Got it."]), self.ask_next())
                self.fail += 1
                if self.fail > 4:
                    self.done = True
                    return self.out("I'm sorry, I'm unable to verify that information. Please call back with the correct details.") + [Out("hangup")]
                return self.out(f"Sorry, I'll need the {REQUEST_LABEL[self.pending[0]]} first.", self.ask_next())
            self.verified = True
            if not self.purpose_known:
                return self.out(self.pick(["Thank you. How can I help you today?", "Okay, thank you. What can I help you with?"]))
        if not self.verified:
            self.verified = True
            if not self.purpose_known:
                return self.out("How can I help you today?")

        if not self.status_given:
            if not self.purpose_known:
                return self.out("Sorry, what are you calling about today?")
            if self.s.transfer and not self.is_transfer:
                self.transfer_now = True
                self.done = True
                return self.out(f"Okay, I see this claim is handled by {self.p.rep.transfer_unit}. "
                                "Let me transfer you over. Please hold.")
            self.status_given = True
            outs = [Out("say", "Let me pull that up. One moment.", "rep", self.voice), Out("pause", seconds=4.0)]
            return outs + self.out(*self.status_statement())
        return self.qa(text)

    # ---- facts ----------------------------------------------------------------------------
    def status_statement(self) -> list[str]:
        c, st, b = self.c, self.style, self.s.behavior
        if c.status == ClaimState.NOT_ON_FILE:
            self.told("status")
            return ["I'm not finding any claim on file for that patient and date of service.",
                    "It doesn't look like we've received it." if b != "terse" else ""]
        self.told("status")
        if b == "terse":
            return [{"paid": "It's paid.", "denied": "That one was denied.", "pending": "It's pending.",
                     "in_process": "It's in process."}[c.status.value]]
        if c.status == ClaimState.PAID:
            if b == "chatty":
                self.told("paid_amount", "check_eft_number", "paid_date", "call_reference")
                self.ref_given = True
                method = "check, check number" if c.payment_method == "check" else "EFT, trace number"
                return [f"Okay, so that claim processed on {st.date(c.processed_date)}.",
                        f"The allowed amount was {st.money(c.allowed_amount)}, patient responsibility is "
                        f"{st.money(c.patient_resp)} for deductible, and we paid {st.money(c.paid_amount)}.",
                        f"That went out by {method} {st.ident(c.payment_number)}, issued on {st.date(c.paid_date)}.",
                        f"And your reference number for today's call is {st.ident(self.ref)}."]
            self.told("paid_date")
            return [f"That claim was processed on {st.date(c.processed_date)} and paid on {st.date(c.paid_date)}."]
        if c.status == ClaimState.DENIED:
            carc = c.carc[0]
            if b == "chatty":
                self.told("carc_codes", "rarc_codes", "denial_reason", "call_reference")
                self.ref_given = True
                rarc = f", with remark code {st.rarc(c.rarc[0])}" if c.rarc else ", no remark code"
                return [f"That claim denied on {st.date(c.processed_date)} with reason code {st.carc(carc)}{rarc}.",
                        f"Basically, {c.denial_reason}.",
                        f"Your reference number for this call is {st.ident(self.ref)}."]
            self.told("denial_reason")
            return [f"That claim was denied on {st.date(c.processed_date)}.", f"The denial reason is that {c.denial_reason}."]
        if c.status == ClaimState.PENDING:
            self.told("pending_reason")
            extra = " Once we receive it, processing takes about 30 days." if b == "chatty" else ""
            return [f"That claim is pending. We sent a request for {c.pending_reason} on "
                    f"{st.date(c.pending_request_date)}.{extra}"]
        self.told("received_date")
        return [f"We received that claim on {st.date(c.received_date)} and it's currently in process.",
                "Please allow 30 days from receipt."]

    def _readback(self, text: str) -> str:
        c, low = self.c, text.lower()
        if "reference" in low:
            ok = normalize_id(longest_id(text[low.index("reference"):]) or "") == self.ref
            return "That's correct." if ok else f"No, the reference number is {self.style.ident(self.ref)}."
        if re.search(r"check|eft|trace", low) and c.payment_number:
            ok = (normalize_id(longest_id(text) or "") == c.payment_number)
            label = "check number" if c.payment_method == "check" else "trace number"
            return self.pick(["That's correct.", "Yes, that's right."]) if ok else \
                f"No, the {label} is {self.style.ident(c.payment_number)}."
        carcs = find_carcs(text)
        if carcs and c.carc:
            ok = carcs == c.carc and find_rarcs(text) == c.rarc
            r = f" and remark code {self.style.rarc(c.rarc[0])}" if c.rarc else ", no remark code"
            return "That's correct." if ok else f"No, it's reason code {self.style.carc(c.carc[0])}{r}."
        dates = find_dates(text)
        if dates and c.paid_date and not re.search(r"\$|dollar", low):
            ok = dates[0][1] == c.paid_date
            return "That's correct." if ok else f"No, it was issued on {self.style.date(c.paid_date)}."
        if ("$" in text or "dollar" in low or "amount" in low) and c.paid_amount is not None:
            am = find_amounts(text)
            ok = bool(am) and am[0][1] == c.paid_amount
            return "Correct." if ok else f"No, the paid amount is {self.style.money(c.paid_amount)}."
        return "Sorry, which number was that?"

    def qa(self, text: str) -> list[Out]:
        c, st, low = self.c, self.style, normalize(text).lower()
        ans: list[str] = []
        paid = c.status == ClaimState.PAID
        denied = c.status == ClaimState.DENIED
        if re.search(r"read (that|it) back|to confirm|is that (correct|right)|correct\?|right\?", low):
            ans.append(self._readback(text))
        else:
            if re.search(r"paid amount|amount paid|how much|payment amount|allowed", low):
                self.told("paid_amount")
                ans.append(f"The paid amount was {st.money(c.paid_amount)}." if paid else "There was no payment on this claim.")
            if re.search(r"check number|check or eft|eft|trace|payment number", low):
                if paid:
                    self.told("check_eft_number")
                    ans.append(f"It was paid by check, check number {st.ident(c.payment_number)}."
                               if c.payment_method == "check" else
                               f"It was paid by EFT, the trace number is {st.ident(c.payment_number)}.")
                else:
                    ans.append("No payment was issued on this claim.")
            if re.search(r"what date|when was (it|that|the payment) (paid|issued)|paid date|date (it was|of) (paid|payment)|issue date|date paid|payment issued", low):
                self.told("paid_date")
                ans.append(f"It was paid on {st.date(c.paid_date)}." if paid else "There's no payment date, it hasn't been paid.")
            if re.search(r"\bcodes?\b|carc|rarc", low):
                if denied:
                    self.told("carc_codes", "rarc_codes")
                    r = (f" and the remark code is {st.rarc(c.rarc[0])}" if c.rarc else ", and there's no remark code")
                    ans.append(f"The reason code is {st.carc(c.carc[0])}{r}.")
                else:
                    ans.append("There are no denial codes on this claim.")
            if re.search(r"reason for the denial|denial reason|why (was|did) (it|the claim|that)|\bwhy\b", low):
                if denied:
                    self.told("denial_reason")
                    ans.append(f"It denied because {c.denial_reason}.")
            if re.search(r"pending for|pending on|why is it pending|what is it pending|what('s| is) (needed|missing)|what do you need", low):
                if c.status == ClaimState.PENDING:
                    self.told("pending_reason")
                    ans.append(f"We're waiting on {c.pending_reason}. We requested it on {st.date(c.pending_request_date)}.")
            if re.search(r"\breceived\b", low) and c.received_date:
                ans.append(f"We received it on {st.date(c.received_date)}.")
            if re.search(r"reference|ref number|call ref", low):
                self.told("call_reference")
                self.ref_given = True
                ans.append(self.pick([f"Sure, your reference number is {st.ident(self.ref)}.",
                                      f"The call reference number is {st.ident(self.ref)}."]))
            if re.search(r"your name|who am i speaking|may i have your name|can i get your name", low):
                self.told("rep_name")
                ans.append(self.name + "." if self.s.behavior == "terse" else f"My name is {self.name}.")
            if not ans and re.search(r"\bstatus\b", low):
                ans.extend(self.status_statement())
        if ans:
            return self.out(*ans)
        if re.search(r"repeat that|say that again|didn't catch that|come again", low) and self.last_said:
            return self.out(self.last_said)
        if re.search(r"that's (all|everything)|thank you|thanks|goodbye|have a (good|great|nice) day", low):
            self.done = True
            self.log.ended_by = "rep_goodbye"
            return self.out(f"You're welcome. Thank you for calling {self.p.name}, have a great day.") + [Out("hangup")]
        self.anything_else += 1
        if self.anything_else > 3:
            self.done = True
            return self.out("Okay. Thank you for calling, goodbye.") + [Out("hangup")]
        return self.out(self.pick(["Is there anything else I can help you with?", "Sorry, could you say that again?"]))

    def silence(self, seconds: float) -> tuple[list[Out], float]:
        if self.done:
            return [], seconds
        need = 10.0 - self.silence_s
        if seconds < need:
            self.silence_s += seconds
            return [], seconds
        self.silence_s = 0.0
        self.idle += 1
        if self.idle > 2:
            self.done = True
            return self.out("I'm not hearing anything, so I'm going to disconnect.") + [Out("hangup")], need
        return self.out("Hello? Are you still there?"), need

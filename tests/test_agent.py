import random
from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from claimcall.agent.dialog import RepDialog
from claimcall.agent.ivr_nav import IVRNavigator, detect_collect, parse_options, parse_speech_options
from claimcall.agent.llm import LLMNLU
from claimcall.agent.nlu import NLUContext, RulesNLU, detect_requests, extract_facts
from claimcall.data_gen import make_claim
from claimcall.grounding import ground
from claimcall.models import ClaimState, ClaimStatus, NextAction
from claimcall.nextaction import next_action


@pytest.fixture
def row():
    return make_claim(random.Random(3), "acme", ClaimState.PAID, "T-9")[0]


def test_option_parsing_variants():
    assert parse_options("If you are a member, press 1. If you are a health care provider, press 2.") == \
        {"1": "a member", "2": "a health care provider"}
    o = parse_options("Or press won for eligibility, 2 for claims, or 3 for authorizations.")
    assert o["2"] == "claims" and o["1"] == "eligibility"
    assert parse_options("For claim status, press to.") == {"2": "claim status"}   # ASR homophone
    assert parse_options("To end this call, press star.") == {"*": "end this call"}


def test_speech_options():
    assert parse_speech_options("You can say things like 'I'm a member', or 'I'm calling from a provider's office'.") == \
        ["I'm a member", "I'm calling from a provider's office"]


def test_collect_detection_and_date_formats():
    assert detect_collect("Enter the patient's date of birth as an 8 digit number: two digits for the month, "
                          "two for the day, and four for the year.")["fmt"] == "MMDDYYYY"
    assert detect_collect("Enter the member's date of birth: the four digit year, then the two digit month.")["fmt"] == "YYYYMMDD"
    assert detect_collect("Enter the patient's six digit date of birth.")["fmt"] == "MMDDYY"
    c = detect_collect("Please enter your 10 digit National Provider Identifier, followed by the pound sign.")
    assert c["field"] == "npi" and c["terminator"] == "#"
    assert detect_collect("You entered 1 2 3. If this is correct, press 1.") is None


def test_navigator_prefers_claims_and_rep(row):
    nav = IVRNavigator(row)
    a = nav.decide("For eligibility and benefits, press 1. For claim status, press 2. For prior authorization, press 3.")
    assert (a.kind, a.value) == ("dtmf", "2")
    a = nav.decide("This claim was processed on May 1, 2026. To speak with a claims representative, press 0. "
                   "To check another claim, press 1. To end this call, press star.")
    assert a.value == "0"
    a = nav.decide("Please enter your 10 digit National Provider Identifier, followed by the pound sign.")
    assert a.value == row.npi + "#"
    assert nav.decide(f"You entered {' '.join(row.npi)}. If this is correct, press 1. To re-enter, press 2.").value == "1"
    wrong = "0" * 10
    assert nav.decide(f"You entered {' '.join(wrong)}. If this is correct, press 1. To re-enter, press 2.").value == "2"


def test_rules_nlu_ignores_distractor_amounts():
    f = extract_facts("The allowed amount was $512.40, patient responsibility is $87.50 for deductible, and we paid "
                      "$424.90. That went out by EFT, trace number 7 2 8 1 9 4 8 2 1 9, issued on October 5, 2026.")
    assert f["status"] == ClaimState.PAID
    assert f["paid_amount"] == Decimal("424.90")
    assert f["check_eft_number"] == "7281948219" and f["payment_method"] == "eft"
    assert f["paid_date"] == date(2026, 10, 5)


def test_rules_nlu_denial_and_requests():
    f = extract_facts("That claim denied on August 3, 2026 with reason code CO 50, with remark code N115. "
                      "Basically, the service is not deemed a medical necessity.")
    assert f["status"] == ClaimState.DENIED and f["carc_codes"] == ["CO-50"] and f["rarc_codes"] == ["N115"]
    assert "medical necessity" in f["denial_reason"]
    assert detect_requests("Thank you. What's the provider's NPI?") == ["npi"]
    assert detect_requests("I'm not finding any claim for that patient and date of service.") == []


def test_claimstatus_validation():
    with pytest.raises(ValidationError):
        ClaimStatus(claim_id="x", payer_id="acme", carc_codes=["197"])
    with pytest.raises(ValidationError):
        ClaimStatus(claim_id="x", payer_id="acme", paid_amount=Decimal("-1"))
    s = ClaimStatus(claim_id="x", payer_id="acme", status=ClaimState.DENIED, paid_amount=Decimal("10"))
    assert s.needs_review  # contradictory payment on a denial


def test_next_action_rules():
    assert next_action(ClaimState.DENIED, ["CO-197"]) == NextAction.REQUEST_RETRO_AUTH
    assert next_action(ClaimState.DENIED, ["CO-29"]) == NextAction.APPEAL_TIMELY_FILING
    assert next_action(ClaimState.PENDING, [], "medical records") == NextAction.SEND_RECORDS
    assert next_action(ClaimState.NOT_ON_FILE) == NextAction.SUBMIT_CLAIM
    assert next_action(ClaimState.UNKNOWN) == NextAction.RETRY_CALL


def test_grounding_flags_invented_values():
    st = ClaimStatus(claim_id="x", payer_id="acme", status=ClaimState.PAID, paid_amount=Decimal("424.90"),
                     check_eft_number="7281948219", call_reference="9999999999", rep_name="Dana")
    g = ground(st, ["Thanks for holding, this is Dana.", "We paid $424.90 by EFT, trace number 7 2 8 1 9 4 8 2 1 9."])
    assert g["paid_amount"] and g["check_eft_number"] and g["rep_name"] and g["status"]
    assert g["call_reference"] is False


class FakeLLM:
    name = "fake"

    def __init__(self, outputs):
        self.outputs = list(outputs)

    def chat(self, system, user, max_tokens=256):
        return self.outputs.pop(0)


def test_llm_nlu_parses_validates_and_falls_back():
    nlu = LLMNLU(FakeLLM(['{"status":"paid","paid_amount":"$424.90","requests":["npi"]}', "sorry, no json"]))
    r = nlu.parse("It was paid, we paid four twenty four ninety.", NLUContext())
    assert r.facts["status"] == "paid" and r.requests == []          # 'npi' rejected: no evidence in the words
    r = nlu.parse("What's the provider's NPI?", NLUContext())
    assert r.source == "rules-fallback" and r.requests == ["npi"]
    assert nlu.fallbacks == 1


def test_hallucinated_llm_value_is_flagged(row):
    """The LLM invents a check number that the rep never said: grounding must catch it."""
    llm = FakeLLM(['{"status":"paid","check_eft_number":"55554444"}', '{"confirm":true}'])
    dm = RepDialog(row, LLMNLU(llm), readback=True, call_date=date(2026, 11, 16))
    dm.intro_done = dm.purpose_stated = True
    dm.on_rep("It's paid, by check.")
    dm.on_rep("Yes.")
    st = dm.build_status(duration_s=10, hold_s=0, turns=2, failure=None, payer_utterances=dm.rep_utts)
    assert st.check_eft_number == "55554444"
    assert st.grounding["check_eft_number"] is False and st.needs_review
    assert any("ungrounded: check_eft_number" in r for r in st.review_reasons)


def test_dialog_minimum_necessary_disclosure(row):
    dm = RepDialog(row, RulesNLU())
    dm.on_rep("Thanks for holding, this is Dana. Who am I speaking with?")
    r = dm.on_rep("Thank you. What's the provider's NPI?")
    assert row.npi[:3] in r.say.replace(" ", "")
    assert "dob" not in dm.disclosed and "member_id" not in dm.disclosed

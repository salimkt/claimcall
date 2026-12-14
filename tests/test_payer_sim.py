import random

import pytest

from claimcall.data_gen import PROVIDER, make_claim
from claimcall.models import ClaimState
from claimcall.payer_sim.config import load_payer, payer_ids
from claimcall.payer_sim.ivr import IVR, SimLog
from claimcall.payer_sim.sim import PayerSim
from claimcall.payer_sim.truth import SimSettings


def _sim(payer="acme", status=ClaimState.PAID, **kw):
    row, truth = make_claim(random.Random(1), payer, status, "T-1")
    return row, truth, PayerSim(load_payer(payer), truth, PROVIDER, SimSettings(seed=1, **kw))


def _text(outs):
    return " ".join(o.text for o in outs if o.kind == "say")


def test_three_payers_with_distinct_trees():
    ids = payer_ids()
    assert len(ids) >= 3
    trees = [tuple(sorted(load_payer(p).nodes)) for p in ids]
    assert len(set(trees)) == len(trees)
    for p in ids:
        assert "555-01" in load_payer(p).phone  # reserved fictional range only


def test_acme_happy_path_to_hold():
    row, truth, sim = _sim()
    assert "member, press 1" in _text(sim.connect())
    assert "claim status, press 2" in _text(sim.dtmf("2"))
    assert "National Provider Identifier" in _text(sim.dtmf("2"))
    assert "You entered" in _text(sim.dtmf(row.npi + "#"))
    assert "claim number" in _text(sim.dtmf("1"))
    sim.dtmf(row.claim_number + "#")
    readout = _text(sim.dtmf(row.dob.strftime("%m%d%Y")))
    assert "paid" in readout and str(truth.paid_amount) in readout.replace(",", "")
    assert "transfer" in _text(sim.dtmf("0"))
    assert sim.mode == "hold"


def test_invalid_key_reprompts_and_counts_error():
    _, _, sim = _sim()
    sim.connect()
    out = _text(sim.dtmf("7"))
    assert "not a valid selection" in out and "press 2" in out
    assert sim.log.invalid == 1


def test_wrong_branch_counted():
    _, _, sim = _sim()
    sim.connect()
    sim.dtmf("1")
    assert sim.log.wrong_branches == 1


def test_dropped_dtmf_digit_reprompts_dob():
    row, _, sim = _sim(dtmf_drop_field="dob")
    sim.connect(); sim.dtmf("2"); sim.dtmf("2"); sim.dtmf(row.npi + "#"); sim.dtmf("1"); sim.dtmf(row.claim_number + "#")
    out = _text(sim.dtmf(row.dob.strftime("%m%d%Y")))
    assert out == ""                                  # 7 digits arrived, IVR waits for the 8th
    outs, _ = sim.silence(4.0)                        # inter-digit timeout -> invalid
    assert "not valid" in _text(outs)
    assert "processed" in _text(sim.dtmf(row.dob.strftime("%m%d%Y")))


def test_speech_only_menu_rejects_keypad():
    _, _, sim = _sim("northwind")
    sim.connect()
    assert "say your answer" in _text(sim.dtmf("2"))
    assert "provider services" in _text(sim.speech("I'm calling from a provider's office"))


def test_shuffled_menu_changes_keys():
    _, _, a = _sim("pinecrest")
    _, _, b = _sim("pinecrest", ivr_variant="shuffled")
    assert _text(a.connect()) != _text(b.connect())


def test_not_on_file_goes_to_rep_and_rep_says_so():
    row, _, sim = _sim("pinecrest", status=ClaimState.NOT_ON_FILE, hold_s=5)
    sim.connect(); sim.dtmf("1"); sim.dtmf("4"); sim.dtmf("3"); sim.dtmf(row.tin + "#"); sim.dtmf(row.claim_number + "#")
    assert "not found" in _text(sim.dtmf(row.dob.strftime("%m%d%y")))
    greet, _ = sim.silence(30)
    assert sim.mode == "rep" and sim.rep.name in _text(greet)
    for line in ["This is Ava.", f"The NPI is {row.npi}.", f"The patient is {row.patient_first} {row.patient_last}.",
                 f"Date of birth {row.dob:%B %-d, %Y}.", f"I'm checking claim status, claim number {row.claim_number}."]:
        out = _text(sim.speech(line))
    assert "not finding" in out


@pytest.mark.parametrize("behavior", ["standard", "terse", "chatty", "spells", "callback"])
def test_rep_readback_confirms_or_corrects(behavior):
    row, truth, sim = _sim("acme", behavior=behavior, hold_s=1)
    rep = sim._new_rep()
    r = sim.rep
    r.verified = r.purpose_known = r.status_given = True
    r.pending = []
    num = truth.payment_number
    assert "correct" in _text(r.hear(f"Let me read that back. The check number is {' '.join(num)}. Is that correct?")).lower() \
        or "right" in _text(r.hear(f"Let me read that back. The check number is {' '.join(num)}. Is that correct?")).lower()
    wrong = num[:-1] + ("0" if num[-1] != "0" else "1")
    assert _text(r.hear(f"Let me read that back. The check number is {' '.join(wrong)}. Is that correct?")).startswith("No")

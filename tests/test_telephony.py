import json

import numpy as np

from claimcall.telephony.dsp import dtmf_decode, dtmf_tones, mulaw_decode, mulaw_encode, phone_line
from claimcall.telephony.noise import NoiseModel
from claimcall.telephony.twilio import FRAME_BYTES, Endpointer, media_messages, parse_message


def test_mulaw_roundtrip_is_close():
    x = (0.5 * np.sin(np.linspace(0, 200, 8000))).astype(np.float32)
    y = mulaw_decode(mulaw_encode(x))
    assert np.max(np.abs(x - y)) < 0.02
    assert len(mulaw_encode(x)) == len(x)  # 1 byte per sample at 8 kHz


def test_dtmf_survives_mulaw():
    for digits in ["9314027786#", "*0", "77", "02012011"]:
        assert dtmf_decode(mulaw_decode(mulaw_encode(dtmf_tones(digits)))) == digits


def test_no_dtmf_false_positive_on_noise():
    rng = np.random.default_rng(0)
    assert dtmf_decode(phone_line(rng.normal(0, 0.1, 16000).astype(np.float32), 8000)) == ""


def test_twilio_codec_roundtrip():
    audio = (0.3 * np.sin(np.linspace(0, 400, 1600))).astype(np.float32)
    msgs = media_messages("MZ123", audio, mark="utt-1")
    assert len(msgs) == 1600 // FRAME_BYTES + 1
    assert json.loads(msgs[-1]) == {"event": "mark", "streamSid": "MZ123", "mark": {"name": "utt-1"}}
    back = []
    for m in msgs[:-1]:
        inbound = json.loads(m)
        inbound["media"]["track"] = "inbound"
        ev, _, a = parse_message(json.dumps(inbound))
        back.append(a)
    assert np.max(np.abs(np.concatenate(back) - audio)) < 0.02


def test_endpointer_splits_on_silence():
    ep = Endpointer(end_silence_ms=200)
    speech = [np.full(160, 0.2, np.float32)] * 10
    quiet = [np.zeros(160, np.float32)] * 12
    outs = [u for f in speech + quiet for u in [ep.push(f)] if u is not None]
    assert len(outs) == 1 and len(outs[0]) >= 1600


def test_noise_model_is_seeded_and_level_dependent():
    t = "The check number is 4 4 1 2 9 0 7 and the paid amount is $412.50. Please press 2 for claims."
    assert NoiseModel("none").apply(t) == t
    a, b = NoiseModel("high", seed=3).apply(t), NoiseModel("high", seed=3).apply(t)
    assert a == b
    changed = sum(NoiseModel("high", seed=s).apply(t) != t for s in range(30))
    assert changed > 15

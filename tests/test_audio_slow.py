"""End-to-end audio loop (macOS `say` + faster-whisper). Run with CLAIMCALL_SLOW=1."""
import pytest

from claimcall.agent.nlu import RulesNLU
from claimcall.data_gen import make_scenarios
from claimcall.runner import run_call


@pytest.mark.slow
def test_audio_call_end_to_end(tmp_path):
    from claimcall.telephony.asr import LocalASR

    sc = next(s for s in make_scenarios() if s.row.payer_id == "acme" and s.truth.status.value == "paid"
              and s.settings.noise == "none")
    sc.settings.hold_s = 5
    result, sim = run_call(sc.row, sc.truth, sc.settings, RulesNLU(), mode="audio", audio=LocalASR("small.en"),
                           audio_out=tmp_path / "call.wav")
    assert (tmp_path / "call.wav").exists()
    assert result.status.status.value == "paid"

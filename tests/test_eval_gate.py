"""CI gate: run the whole text-sim suite with the deterministic NLU and enforce thresholds."""
from pathlib import Path

import pytest
import yaml

from claimcall.agent.nlu import RulesNLU
from claimcall.data_gen import load_scenarios
from claimcall.evals.metrics import summarize
from claimcall.runner import run_scenarios

ROOT = Path(__file__).resolve().parents[1]
T = yaml.safe_load((ROOT / "evals" / "thresholds.yaml").read_text())


@pytest.fixture(scope="module")
def scenarios():
    return load_scenarios(ROOT / "evals" / "scenarios.jsonl")


@pytest.fixture(scope="module")
def summary(scenarios):
    return summarize(run_scenarios(scenarios, RulesNLU()))


def test_suite_size_and_coverage(scenarios):
    assert len(scenarios) >= T["min_scenarios"]
    assert {s.row.payer_id for s in scenarios} >= {"acme", "northwind", "pinecrest"}
    assert {s.truth.status.value for s in scenarios} >= {"paid", "denied", "pending", "in_process", "not_on_file"}
    assert {s.settings.noise for s in scenarios} == {"none", "low", "medium", "high"}
    assert {s.edge for s in scenarios} >= {"dob_reprompt", "long_hold", "hold_timeout", "transfer", "menu_changed",
                                           "disconnect", None}


def test_quality_thresholds(summary):
    o = summary["overall"]
    assert o["task_success"] >= T["task_success"], o
    assert o["field_accuracy_macro"] >= T["field_accuracy_macro"], o
    assert o["silent_error_rate"] <= T["max_silent_error_rate"], o
    assert o["nav_error_rate"] <= T["max_nav_error_rate"], o
    assert o["review_rate"] <= T["max_review_rate"], o
    assert o["avg_turns"] <= T["max_avg_turns"], o


def test_no_noise_level_collapses(summary):
    for level, m in summary["by_noise"].items():
        assert m["task_success"] >= T["min_per_noise_success"], (level, m)


def test_readback_earns_its_keep(scenarios, summary):
    ablated = summarize(run_scenarios(scenarios, RulesNLU(), readback=False))["overall"]
    assert summary["overall"]["task_success"] - ablated["task_success"] >= T["min_readback_gain"]
    assert ablated["silent_error_rate"] > summary["overall"]["silent_error_rate"]

"""tools/grammar/aba_map.py: reads both stimulus sets' outputs, keyed by A frequency."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
PATH = ROOT / "tools" / "grammar" / "aba_map.py"


@pytest.fixture(scope="module")
def aba_map():
    spec = importlib.util.spec_from_file_location("aba_map", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_paper_stimuli_have_a_at_1000_hz(aba_map):
    found = aba_map.collect([ROOT / "results" / "data" / "C02" / "one_converged"])
    assert {key[3] for key in found} == {1000.0}


def test_time_shift_outputs_are_keyed_by_a_frequency(aba_map):
    found = aba_map.collect([ROOT / "results" / "data" / "N01" / "fits"])
    assert {key[3] for key in found} == {500.0, 1000.0, 2000.0}
    odds = aba_map.log_odds(found, 6, 80, "vi_importance", 500.0)
    # the file's own line: "500 Hz 6 st 80 ms  log odds two vs one: ... variational 50.6"
    assert odds == pytest.approx(50.6, abs=0.15)

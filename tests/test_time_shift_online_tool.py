"""tools/other_species/time_shift_online.py (N03): the task variable at the stimulus's own onsets."""

import importlib.util
from pathlib import Path

import pytest

from sonore_infer.online import prefix_scene
from sonore_infer.stimuli import time_shift as ts

TOOLS = Path(__file__).parent.parent / "tools" / "other_species"


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def online():
    return load("time_shift_online")


@pytest.fixture(scope="module")
def surprise():
    return load("rhythm_surprise")


@pytest.mark.parametrize("delay", [0.0, 0.0112, 0.036])
def test_drop_at_stimulus_onsets_matches_closed_form(online, surprise, delay):
    triplets = 6
    total = online.LEAD + triplets * 0.32
    one_sham, two_sham = surprise.structures(triplets, triplets - 1, 0.0)
    one, two = surprise.structures(triplets, triplets - 1, delay)
    for name, expected in (("one", one_sham - one), ("two", two_sham - two)):
        _, init = prefix_scene(online.hypotheses(1000.0, 6, triplets, delay)[name], total, ts.FS, ts.RAMP)
        fitted, on_time, drop = online.task_drop(init, name, triplets - 1)
        assert fitted - on_time == pytest.approx(delay, abs=1e-9)
        assert drop == pytest.approx(expected, abs=1e-9)


def test_hypotheses_split_the_tones(online):
    specs = online.hypotheses(500.0, 12, 4, 0.016)
    assert len(specs["one"][0].tones) == 12
    a, b = specs["two"]
    assert {tone.freq for tone in a.tones} == {500.0}
    assert len(b.tones) == 4 and b.tones[-1].onset == pytest.approx(online.LEAD + 3 * 0.32 + 0.08 + 0.016)

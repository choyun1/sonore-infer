"""tools/grammar/compare_aba.py: its hypotheses start from each stimulus set's own tones (C02, N01)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from sonore_infer.model import Model

INFERRED = Model.default().changed(sources=dict(infer_kernel=True))
PATH = Path(__file__).parent.parent / "tools" / "grammar" / "compare_aba.py"


@pytest.fixture(scope="module")
def compare_aba():
    spec = importlib.util.spec_from_file_location("compare_aba", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def starts(compare_aba, **tones):
    interval = tones.pop("interval")
    return {
        label: (scene, start[0])
        for label, scene, start in compare_aba.hypotheses(6, interval, INFERRED, **tones)
    }


def test_paper_tones_by_default(compare_aba):
    hypotheses = starts(compare_aba, interval=0.1)
    scene, start = hypotheses["one"]
    assert scene.timing.ramp == 0.010
    np.testing.assert_allclose(start["w0.log_duration"].exp().numpy(), 0.050)
    assert start["w0.log_duration"].numel() == 12


def test_time_shift_tones(compare_aba):
    ts = compare_aba.ts
    tones = {
        "a_freq": 500.0,
        "tone_duration": ts.TONE_DURATION,
        "level_db": ts.TONE_LEVEL_DB,
        "ramp": ts.RAMP,
    }
    hypotheses = starts(compare_aba, interval=ts.ONSET_INTERVAL, **tones)
    scene, start = hypotheses["two"]
    assert scene.timing.ramp == 0.005
    np.testing.assert_allclose(start["w0.log_duration"].exp().numpy(), 0.040)
    assert start["w0.log_duration"].numel() == 8 and start["w1.log_duration"].numel() == 4
    # the B whistle's first tone is one onset-to-onset interval after the first A tone
    np.testing.assert_allclose(start["w1.onset"].item(), compare_aba.LEAD + 0.080)


def test_time_shift_set_names():
    from sonore_infer.recipes import aba

    conditions = [
        {"stimulus": "time-shift", "a_freq": a_freq, "semitones": semitones}
        for a_freq in (500.0, 2000.0)
        for semitones in (0, 12)
    ]
    names = [aba.stimulus(condition)[0] for condition in conditions]
    assert names == ["500 Hz 0 st 80 ms", "500 Hz 12 st 80 ms", "2000 Hz 0 st 80 ms", "2000 Hz 12 st 80 ms"]

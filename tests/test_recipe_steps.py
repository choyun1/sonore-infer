"""The four steps a scene recipe gives (design model-library K11), checked on B04."""

from types import SimpleNamespace

import pytest

from sonore_infer.model import Model
from sonore_infer.recipes import two_notes as b04
from sonore_infer.recipes.outputs import markdown, stored
from sonore_infer.recipes.steps import Hypothesis, log_odds


def result(variational: float, structure: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(log_posterior_variational=variational + structure)


def test_log_odds_is_against_the_best_reference():
    results = {
        "one@200": result(-10.0),
        "one@100": result(-4.0),
        "two": result(1.0),
        "whistles": result(-6.0),
    }
    odds = log_odds(results, lambda name: name.startswith("one@"), "variational")  # type: ignore[arg-type]
    assert odds == {"two": 5.0, "whistles": -2.0}


def test_log_odds_without_a_reference_is_empty():
    assert log_odds({"two": result(1.0)}, lambda name: name.startswith("one@"), "variational") == {}  # type: ignore[arg-type]


def test_log_odds_rejects_an_unknown_estimate():
    with pytest.raises(ValueError):
        log_odds({"one@200": result(0.0)}, lambda name: True, "map")  # type: ignore[arg-type]


def test_b04_gives_the_four_steps():
    octave = {"interval": "octave", "asynchrony": 0.0}
    waveform = b04.stimulus(octave)
    assert waveform.ndim == 1
    found = b04.hypotheses(octave, Model.default())
    assert all(isinstance(h, Hypothesis) for h in found)
    assert [h.name for h in found] == ["one@400", "one@200", "one@100", "two"]
    assert callable(b04.fit) and callable(b04.compare)


def test_stored_full_run_reads_back():
    analysis = stored(b04.B04)
    assert analysis.verdicts and analysis.verdicts[0].passed is True
    assert "Reference test 7" in markdown(analysis)

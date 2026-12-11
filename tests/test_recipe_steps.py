"""The four steps a scene recipe gives (design model-library K11), checked on B04 and A08."""

from types import SimpleNamespace

import pytest

from sonore_infer.model import Model
from sonore_infer.recipes import mistuned_harmonic as a08
from sonore_infer.recipes import two_notes as b04
from sonore_infer.recipes.outputs import markdown, stored, stored_outputs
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


def test_a08_gives_the_four_steps():
    condition = {"f0": 200.0, "harmonic": 3, "percent": 10.0}
    assert a08.stimulus(condition).ndim == 1
    one, two = a08.hypotheses(condition, Model.default())
    assert (one.name, two.name) == ("one", "two")
    assert len(one.starts) == 1 and len(two.starts) == 2
    assert [s.name for s in two.scene.sources] == ["h0", "w0"]
    sparse = a08.hypotheses(condition, Model.default().changed(harmonic={"sparse_spectrum": True}))
    assert len(sparse[0].starts) == 2  # with the mistuned harmonic dropped too


def test_a08_stored_full_run_is_a_miss():
    analysis = stored(a08.A08)
    assert analysis.verdicts[0].passed is False
    assert set(a08.by_condition(a08.A08, stored_outputs(a08.A08))) == set(a08.LISTENERS)

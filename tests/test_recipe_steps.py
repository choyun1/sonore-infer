"""The four steps a scene recipe gives (design model-library K11), checked on B04, A08, C02, P01, and P12."""

import io
import math
from types import SimpleNamespace

import pytest

from sonore_infer.model import Model
from sonore_infer.recipes import Online
from sonore_infer.recipes import aba as c02
from sonore_infer.recipes import buildup as o01
from sonore_infer.recipes import mistuned_harmonic as a08
from sonore_infer.recipes import reset as o03
from sonore_infer.recipes import shepard_pair as p12
from sonore_infer.recipes import shepard_tone as p01
from sonore_infer.recipes import time_shift as n03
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


def test_c02_gives_the_four_steps():
    condition = {"stimulus": "paper", "semitones": 6.0, "interval": 0.1}
    assert c02.label(condition) == "6 st 100 ms"
    assert c02.stimulus(condition).ndim == 1
    one, two = c02.hypotheses(condition, Model.default())
    assert (one.name, two.name) == ("one", "two")
    assert len(one.scene.sources) == 1 and len(two.scene.sources) == 2


def test_c02_stored_full_run_passes():
    assert stored(c02.C02).verdicts[0].passed is True


def test_p01_gives_the_four_steps():
    tone = {"step": 6, "highest": 120.0}
    assert p01.stimulus(tone).ndim == 1
    names = [h.name for h in p01.hypotheses(tone, Model.default())]
    assert names == ["harmonic@55.0", "harmonic@110.0", "whistles×5"]
    sparse = p01.hypotheses(tone, Model.default().changed(harmonic={"sparse_spectrum": True}))
    assert [h.name for h in sparse][:2] == ["harmonic@55.0 [start 1]", "harmonic@55.0 [start 2]"]
    assert [
        h.name for h in p01.hypotheses(tone, Model.default().changed(sources={"frequency_floor_hz": None}))
    ] == [
        "harmonic@110.0",
        "whistles×4",
    ]


def test_p01_compare_adds_starts_and_is_against_the_best_whistles():
    def fitted(value: float) -> SimpleNamespace:
        return SimpleNamespace(log_posterior_variational=value, variational=True)

    results = {
        "harmonic@55.0 [start 1]": fitted(-10.0),
        "harmonic@55.0 [start 2]": fitted(-10.0),
        "whistles×5": fitted(-8.0),
    }
    odds = p01.compare(results)  # type: ignore[arg-type]
    assert odds == pytest.approx({"harmonic@55.0": -2.0 + math.log(2)})


def test_p01_stored_full_run_is_a_miss():
    analysis = stored(p01.P01)
    assert analysis.verdicts[0].passed is False
    found = p01.by_tone(p01.P01, stored_outputs(p01.P01))
    assert sorted(step for step, (_, _, margin) in found.items() if margin <= 0) == [6, 7]


def test_p12_gives_the_four_steps():
    pair = {"first": 1, "second": 6, "octave": 0, "harmonic_only": True}
    assert p12.stimulus(pair).ndim == 1
    names = [h.name for h in p12.hypotheses(pair, Model.default())]
    assert names == ["harmonic up 77.8->110.0", "harmonic down 77.8->55.0"]
    assert len(p12.hypotheses({"first": 1, "second": 6}, Model.default())) == 4  # whistles too


def test_p12_p_up_is_the_mass_fitted_upward():
    assert p12.p_up({"up": 0.0, "down": 0.0}, {"up": 0.5, "down": -0.5}) == pytest.approx(0.5)
    assert p12.p_up({"up": math.log(3), "down": 0.0}, {"up": 0.5, "down": -0.5}) == pytest.approx(0.75)


def test_p12_stored_full_run_is_a_miss():
    assert stored(p12.P12).verdicts[0].passed is False
    assert len(p12.by_pair(p12.P12, stored_outputs(p12.P12))) == 90


def test_online_recipes_give_the_four_steps():
    from sonore_infer.recipes import buildup as o01
    from sonore_infer.recipes import reset as o03
    from sonore_infer.recipes import time_shift as n03

    buildup = {"semitones": 8.0, "triplets": 2}
    assert o01.stimulus(buildup).ndim == 1
    assert [h.name for h in o01.hypotheses(buildup)] == ["one", "two"]
    cusack = {
        "study": "cusack",
        "semitones": 6.0,
        "silence": 1.0,
        "test_duration": 1.0,
        "first_duration": 1.0,
    }
    assert o03.stimulus(cusack).ndim == 1
    assert [h.name for h in o03.hypotheses(cusack)] == ["one", "two", "one_restart", "two_restart"]
    task = {"a_freq": 1000.0, "semitones": 6.0, "triplets": 2, "delay_ms": 36.0}
    assert n03.stimulus(task).ndim == 1
    assert [h.name for h in n03.hypotheses(task)] == ["one", "two"]


def test_o01_compare_is_two_over_one_at_each_end():
    from sonore_infer.recipes import buildup as o01

    def steps(*totals: float) -> dict[float, SimpleNamespace]:
        return {0.5 * (k + 1): SimpleNamespace(log_posterior=t) for k, t in enumerate(totals)}

    odds = o01.compare({"one": steps(-1.0, -3.0), "two": steps(-2.0, 1.0)})  # type: ignore[arg-type]
    assert odds == {0.5: -1.0, 1.0: 4.0}


def test_buildup_values_from_printed_lines() -> None:
    """A stopped O01 job's numbers rebuilt from its printed window lines match what its values
    line would hold, to the printed two decimals."""
    out = io.StringIO()
    runs = o01.run(8.0, 1, Model.default(), Online(steps=5, patience=None, window=0.25), (1.0,), out)
    full = o01.values(runs, 1)
    rebuilt = o01.values_from_printed(out.getvalue(), 1)
    assert set(rebuilt) == set(full)
    assert all(abs(rebuilt[k] - full[k]) <= 0.02 for k in full)


def test_online_stored_verdicts() -> None:
    """The stored full runs give reference tests 3 and 5 a pass and test 4 a miss."""
    assert [v.passed for v in stored(o01.O01).verdicts] == [True, True]
    assert [v.passed for v in stored(o03.O03).verdicts] == [False]


def test_starlings_stored_verdict() -> None:
    """The stored full run gives reference test 9 a miss."""
    assert [v.passed for v in stored(n03.N03).verdicts] == [False]


def test_online_recipes_take_the_model_s_sd_and_refuse_the_correlogram_term():
    """The online recipes score with their model's likelihood SD; the online code scores the
    cochleagram only, so a model with the correlogram term stops instead of running without it."""
    from sonore_infer.recipes.steps import online_likelihood_sd

    model = Model.default().changed(noise=dict(sigma_db=5.0))
    assert online_likelihood_sd(model, model.observation()) == 5.0
    timing = Model.default().changed(noise=dict(correlogram="autocorrelation"))
    with pytest.raises(NotImplementedError):
        online_likelihood_sd(timing, timing.observation())

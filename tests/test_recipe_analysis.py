"""The recipes' analyses: the page's table and each reference test's verdict (model-testing G2)."""

import math
from pathlib import Path

import pytest

from sonore_infer import __main__ as cli
from sonore_infer import recipes
from sonore_infer.recipes import readout
from sonore_infer.recipes.shepard_pair import SEEDS
from sonore_infer.stimuli import shepard as sh

ROOT = Path(__file__).parent.parent


def evidence(hypothesis: str, value: float) -> dict[str, float | int]:
    """A hypothesis's numbers with log posterior ``value`` (structure prior 0)."""
    return {
        f"{hypothesis}.structure": 0.0,
        f"{hypothesis}.laplace": value,
        f"{hypothesis}.floored_eigenvalues": 0,
        f"{hypothesis}.elbo": value - 1,
        f"{hypothesis}.vi_importance": value,
    }


def verdicts(recipe_id, outputs):
    recipe = recipes.get(recipe_id)
    analysis = recipe.analyze(recipe, outputs)
    assert analysis.table.startswith("| ")
    return [verdict.passed for verdict in analysis.verdicts]


def test_every_recipe_has_its_reference_tests_and_an_analysis():
    numbers = sorted(test.number for r in recipes.recipes().values() for test in r.tests)
    assert numbers == list(range(1, 10))
    assert all(r.analyze is not None for r in recipes.recipes().values())


@pytest.mark.parametrize("recipe_id", sorted(recipes.recipes()))
def test_the_stored_quick_outputs_are_analyzed_but_not_judged(recipe_id):
    recipe = recipes.get(recipe_id).quick()
    outputs = cli.read_outputs(recipe, ROOT / "results" / "data" / recipe_id / "quick")
    assert len(outputs) == len(recipe.jobs())
    analysis = recipe.analyze(recipe, outputs)
    assert [v.passed for v in analysis.verdicts] == [None] * len(recipe.tests)


def test_the_log_posterior_falls_back_to_the_elbo():
    values = evidence("one", -10.0) | {"one.vi_importance": float("-inf"), "one.structure": -2.0}
    assert readout.log_posterior(values, "one") == -13.0
    assert readout.spearman([1, 2, 3], [10, 30, 20]) == pytest.approx(0.5)


def test_c02_passes_on_the_right_signs_only():
    def outputs(flip):
        found = {}
        for job in recipes.get("C02").jobs():
            st = job.condition["semitones"]
            odds = {1.0: -5.0, 3.0: 50.0}.get(st, 20.0)
            if flip and st == 12.0:
                odds = -1.0
            found[job.name] = evidence("one", 0.0) | evidence("two", odds)
        return found

    assert verdicts("C02", outputs(False)) == [True]
    assert verdicts("C02", outputs(True)) == [False]


def test_a08_needs_listeners_rank_order_and_100_1_within_2x():
    def outputs(crossing):
        found = {}
        for job in recipes.get("A08").jobs():
            c = job.condition
            # log odds rise through zero at the condition's crossing
            odds = 0.5 * (c["percent"] - crossing[(c["f0"], c["harmonic"])])
            found[job.name] = evidence("one", 0.0) | evidence("two", odds)
        return found

    good = {(100.0, 1): 7.5, (200.0, 2): 4.0, (200.0, 3): 3.0, (400.0, 3): 2.0}
    assert verdicts("A08", outputs(good)) == [True]
    assert verdicts("A08", outputs(good | {(100.0, 1): 22.5})) == [False]  # 100/1 too high
    assert verdicts("A08", outputs(good | {(400.0, 3): 6.0})) == [False]  # rank order


def test_b04_needs_two_notes_for_the_fifth_and_tritones_and_one_for_the_octave():
    def outputs(octave_two):
        found = {}
        for job in recipes.get("B04").jobs():
            interval = job.condition["interval"]
            two = 10.0 if interval != "octave" else (5.0 if octave_two else -5.0)
            found[job.name] = evidence("one@200", 0.0) | evidence("two", two) | evidence("whistles", -1.0)
        return found

    assert verdicts("B04", outputs(False)) == [True]
    assert verdicts("B04", outputs(True)) == [False]


def test_p01_needs_the_harmonic_reading_at_every_tone():
    def outputs(lost):
        found = {}
        for job in recipes.get("P01").jobs():
            margin = -3.0 if job.condition["step"] in lost else 3.0
            found[job.name] = evidence("harmonic@100", margin) | evidence("whistles×4", 0.0)
        return found

    assert verdicts("P01", outputs(())) == [True]
    assert verdicts("P01", outputs((3,))) == [False]


def test_o01_judges_buildup_and_identical_tones():
    def outputs(rise, identical_end):
        found = {}
        for job in recipes.get("O01").jobs():
            c = job.condition
            curve = [rise * n for n in range(1, c["triplets"] + 1)]
            if c["semitones"] == 0.0:
                curve[-1] = identical_end
            found[job.name] = {f"lag1.odds.{n}": value for n, value in enumerate(curve, 1)}
        return found

    assert verdicts("O01", outputs(1.0, -3.0)) == [True, True]
    assert verdicts("O01", outputs(-1.0, 3.0)) == [False, False]


def test_o03_compares_the_second_sequence_with_a_fresh_one():
    def outputs(gain):
        """Two streams gain ``gain`` per 0.5 s in both sequences, nothing over the silence."""
        found = {}
        for job in recipes.get("O03").jobs():
            c = job.condition
            onset = 0.05 + 10.0 + c["silence"]
            ends = [0.5 * k for k in range(1, 21)] + [10.05, onset] + [onset + 0.5 * k for k in range(1, 9)]
            values = {}
            for end in ends:
                term = gain if end < 10.0 + 1e-9 or end > onset + 1e-9 else 0.0
                for name, value in (("one", 0.0), ("two", term), ("one_restart", 0.0), ("two_restart", term)):
                    values[f"{name}.{end:.3f}.term"] = value
            found[job.name] = values
        return found

    assert verdicts("O03", outputs(0.0)) == [True]
    # the first sequence's leaky log odds carry over the 1 s silence
    assert verdicts("O03", outputs(2.0)) == [False]


def test_p12_judges_p_up_at_5_steps_and_certainty():
    def outputs(p_up_at_5):
        found = {}
        for job in recipes.get("P12").jobs():
            c = job.condition
            steps = sh.steps_clockwise(c["first"], c["second"])
            # one up and one down hypothesis per reading; their gap sets P(up)
            p = p_up_at_5 if steps == 5 else (0.9 if steps < 5 else 0.1)
            gap = math.log(p / (1 - p))
            values = {}
            for seed in SEEDS:
                for label, value, shift in (
                    (f"up{c['octave']}", gap, 1.0),
                    (f"down{c['octave']}", 0.0, -1.0),
                ):
                    values |= {f"s{seed}.{k}": v for k, v in evidence(label, value).items()}
                    values[f"s{seed}.{label}.shift_erb"] = shift
            found[job.name] = values
        return found

    assert verdicts("P12", outputs(0.5)) == [True]
    assert verdicts("P12", outputs(0.2)) == [False]


def test_n03_reads_the_6_st_threshold_from_the_0_st_criterion():
    def outputs(two_drops):
        found = {}
        for job in recipes.get("N03").jobs():
            c = job.condition
            delay, h = c["delay_ms"], c["hypothesis"]
            one_drop = {0.0: 0.0, 16.0: 0.8, 36.0: 9.0}[delay]
            two_drop = two_drops[delay]
            # one stream wins at 0 st, two at 6 st
            wins = (c["semitones"] == 0.0) == (h == "one")
            found[job.name] = {
                f"{h}.log_posterior": 0.0 if wins else -100.0,
                f"{h}.drop": one_drop if h == "one" else two_drop,
            }
        return found

    assert verdicts("N03", outputs({0.0: 0.0, 16.0: 0.7, 36.0: 2.0})) == [True]  # crosses near 13 ms
    assert verdicts("N03", outputs({0.0: 0.0, 16.0: 0.02, 36.0: 0.08})) == [False]  # never reaches it


def test_outputs_written_in_a_windows_code_page_are_still_read(tmp_path):
    recipe = recipes.get("P01")
    job = recipe.jobs()[0]
    text = '# run: {}\nharmonic@77.8 whistles×6\n# values: {"a": 1}\n# end: {}\n'
    (tmp_path / f"{job.name}.txt").write_bytes(text.encode("cp1252"))
    assert cli.read_outputs(recipe, tmp_path) == {job.name: {"a": 1}}
    assert "PYTHONUTF8" in cli._environment()


def test_u01_reads_the_threshold_where_the_mean_log_odds_crosses_0():
    from sonore_infer.recipes import tone_in_noise as tn

    recipe = recipes.get("U01")

    def outputs(odds, importance=None):
        found = {}
        for job in recipe.jobs():
            if "steps" in job.condition:
                continue
            ratio = job.condition["ratio"]
            value = -10.0 if ratio is None else odds[ratio]
            found[job.name] = {
                "log_odds.laplace": value,
                "log_odds.importance": value if importance is None else importance.get(ratio, value),
                "noise.noise_level_db": 70.2,
                "noise+whistle.whistle_hz": 1001.0,
            }
        return found

    rising = {12.0: -8.0, 18.0: -2.0, 24.0: 4.0, 30.0: 9.0, 36.0: 20.0}
    analysis = recipe.analyze(recipe, outputs(rising))
    assert analysis.table.startswith("| ")
    assert "Threshold 21.0 dB" in analysis.notes[1] and "PASS" in analysis.notes[1]
    assert "no failure" in analysis.notes[2]
    # 18 dB left out where the two estimates disagree: 12 to 24 dB gives 12 + 12 * 8/12 = 20.0 dB
    flagged = recipe.analyze(recipe, outputs(rising, {18.0: 1.0}))
    assert "Threshold 20.0 dB" in flagged.notes[1]
    never = recipe.analyze(recipe, outputs(dict.fromkeys(rising, -1.0)))
    assert "above 36 dB" in never.notes[1] and "miss" in never.notes[1]
    assert tn.threshold({24.0: -1.0, 30.0: 2.0}) == pytest.approx(26.0)

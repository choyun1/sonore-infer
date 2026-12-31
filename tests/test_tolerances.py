"""verify's judgment of a rerun on another machine (model-library.md §16, K15 to K19)."""

from pathlib import Path

import pytest

from sonore_infer import __main__ as cli
from sonore_infer import recipes, tolerances
from sonore_infer.recipes import Analysis, Conclusion, ReferenceTest, Verdict, readout
from sonore_infer.recipes.outputs import TEXT, stored

ROOT = Path(__file__).parent.parent


def hypothesis(name, value, draws=3.0, floored=0, laplace=None):
    """A hypothesis's numbers with scored log posterior ``value`` (structure prior 0)."""
    return {
        f"{name}.structure": 0.0,
        f"{name}.laplace": value if laplace is None else laplace,
        f"{name}.floored_eigenvalues": floored,
        f"{name}.elbo": value - 1,
        f"{name}.vi_importance": value,
        f"{name}.vi_effective_sample_size": draws,
    }


def test_a_sign_and_a_winner_carry_their_distance_from_changing():
    assert readout.sign("cell", -2.5) == [Conclusion("cell", "-", 2.5)]
    assert readout.sign("cell", float("nan")) == []
    assert readout.winner("w", {"a": 3.0, "b": 1.0, "c": -4.0}) == [Conclusion("w", "a", 2.0)]


def test_the_shift_margin_finds_the_smallest_move_that_changes_a_conclusion():
    # a threshold-like conclusion that changes once every log odds rises by 3 or falls by 7
    def value_of(shift):
        return "low" if shift >= 3 else "high" if shift <= -7 else "middle"

    assert readout.shift_margin(value_of) == pytest.approx(3.0, abs=0.02)
    assert readout.shift_margin(lambda shift: "same") == readout.MARGIN_LIMIT


def test_a_verdicts_margin_is_that_of_the_conclusions_it_rests_on():
    test = ReferenceTest(1, "a test", "listeners", "a rule")
    found = readout.with_verdicts(
        [Conclusion("a", "+", 1.0), Conclusion("b threshold", "10 to 15%", 30.0)],
        [Verdict(test, True, "")],
        lambda c: c.name.endswith("threshold"),
    )
    assert found[-1] == Conclusion("reference test 1", "pass", 30.0)


def test_scored_log_odds_within_the_tolerance_pass_and_beyond_it_fail():
    stored_values = hypothesis("one", -100.0) | hypothesis("two", -90.0)
    tolerance = tolerances.SCORED[("full", False)].nats
    near = hypothesis("one", -100.0) | hypothesis("two", -90.0 + tolerance - 0.5)
    far = hypothesis("one", -100.0) | hypothesis("two", -90.0 + tolerance + 0.5)
    assert tolerances.judge_numbers(stored_values, near, quick=False).failures == []
    assert len(tolerances.judge_numbers(stored_values, far, quick=False).failures) == 1


def test_a_laplace_log_odds_with_a_different_floored_count_is_listed_not_judged():
    def laplace_only(name, value, floored):
        values = hypothesis(name, value, floored=floored)
        del values[f"{name}.vi_importance"], values[f"{name}.elbo"]
        return values

    stored_values = laplace_only("one", -100.0, 0) | laplace_only("two", -90.0, 2)
    moved = laplace_only("one", -100.0, 0) | laplace_only("two", -60.0, 3)
    judgment = tolerances.judge_numbers(stored_values, moved, quick=False)
    assert judgment.failures == [] and len(judgment.listed) == 1
    same_count = laplace_only("one", -100.0, 0) | laplace_only("two", -60.0, 2)
    assert len(tolerances.judge_numbers(stored_values, same_count, quick=False).failures) == 1


def test_an_online_window_is_unstable_from_the_first_different_floored_count():
    def online(values_by_time, floored_by_time):
        found = {}
        for time, value in values_by_time.items():
            found[f"lag1.one.{time:.3f}.log_posterior"] = value
            found[f"lag1.one.{time:.3f}.floored"] = floored_by_time[time]
        return found

    stored_values = online({0.5: -10.0, 1.0: -20.0, 1.5: -30.0}, {0.5: 0, 1.0: 0, 1.5: 0})
    new = online({0.5: -60.0, 1.0: -70.0, 1.5: -80.0}, {0.5: 0, 1.0: 1, 1.5: 0})
    judgment = tolerances.judge_numbers(stored_values, new, quick=True)
    assert len(judgment.failures) == 1 and "0.500" in judgment.failures[0]
    assert len(judgment.listed) == 2


def test_a_conclusion_that_changes_fails_unless_it_is_too_close_to_call():
    limit = tolerances.conclusion_tolerance(quick=False)
    before = Analysis("", conclusions=(Conclusion("far", "+", 3 * limit), Conclusion("near", "+", limit / 2)))
    after = Analysis("", conclusions=(Conclusion("far", "-", 3 * limit), Conclusion("near", "-", limit / 2)))
    judgment = tolerances.judge_conclusions(before, after, quick=False)
    assert [line.split(":")[0] for line in judgment.failures] == ["far"]
    assert [line.split(":")[0] for line in judgment.listed] == ["near"]


# only recipes with a stored full run: U01 (the tone-in-noise test) has none until it is run
WITH_FULL_RUNS = sorted(i for i in recipes.recipes() if (ROOT / "results" / "data" / i / "full").is_dir())


@pytest.mark.parametrize("recipe_id", WITH_FULL_RUNS)
def test_every_stored_full_run_names_its_conclusions_and_verdicts(recipe_id):
    recipe = recipes.get(recipe_id)
    analysis = stored(recipe)
    names = [c.name for c in analysis.conclusions]
    assert len(names) == len(set(names)) > len(analysis.verdicts)
    word = {True: "pass", False: "miss", None: "not judged"}
    for verdict in analysis.verdicts:
        found = [c for c in analysis.conclusions if c.name == f"reference test {verdict.test.number}"]
        assert [c.value for c in found] == [word[verdict.passed]]


def test_verify_fails_when_a_conclusion_flips_on_another_machine(monkeypatch, capsys):
    stored_folder = ROOT / "results" / "data" / "A08" / "quick"
    flip = "200Hz-h3-p10-seed0"

    def fake_run(recipe, out, quick, parallel):
        # the stored outputs as if from another machine, with one job's log odds moved far
        for job in recipe.jobs():
            text = (stored_folder / f"{job.name}.txt").read_text(**TEXT)
            text = text.replace('"processor": "', '"processor": "another ', 1)
            if job.name == flip:
                # one source loses by thousands of nats, so two sources win
                text = text.replace('"one.vi_importance": -', '"one.vi_importance": -1', 1)
            (out / f"{job.name}.txt").write_text(text, encoding="utf-8")
        return []

    monkeypatch.setattr(cli, "run_jobs", fake_run)
    # the table's own values change as machines are measured; this checks the tiers' logic
    small = tolerances.Tolerance(6.0, "a test value")
    monkeypatch.setattr(tolerances, "SCORED", {key: small for key in tolerances.SCORED})
    code = cli.main(["verify", "A08", "--quick", "--stored", str(stored_folder)])
    printed = capsys.readouterr().out
    assert code == 1
    assert f"{flip}: FAIL" in printed and "conclusions: FAIL" in printed

    # unchanged numbers from another machine pass
    def same_run(recipe, out, quick, parallel):
        for job in recipe.jobs():
            text = (stored_folder / f"{job.name}.txt").read_text(**TEXT)
            (out / f"{job.name}.txt").write_text(text.replace('"processor": "', '"processor": "x', 1))
        return []

    monkeypatch.setattr(cli, "run_jobs", same_run)
    assert cli.main(["verify", "A08", "--quick", "--stored", str(stored_folder)]) == 0

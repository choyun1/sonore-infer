"""Recipes and their command line (design model-library K1, K7, K8)."""

import dataclasses
import io
import json
from pathlib import Path

import pytest

from sonore_infer import __main__ as cli
from sonore_infer import provenance, recipes
from sonore_infer.model import Model
from sonore_infer.recipes import VALUES_PREFIX, Inference
from sonore_infer.recipes import two_notes as b04

ROOT = Path(__file__).parent.parent
TINY = Inference(steps=2, tolerance=None, samples=2, variational_steps=0)


def test_every_recipe_has_unique_job_names_and_a_quick_version_of_the_same_model():
    for recipe in recipes.recipes().values():
        names = [job.name for job in recipe.jobs()]
        assert len(names) == len(set(names))
        quick = recipe.quick()
        assert quick.model == recipe.model
        assert type(quick.inference) is type(recipe.inference)
        # a quick job is either one of the recipe's own or a shortened stimulus with its own name
        for job in quick.jobs():
            if job.name in names:
                assert recipe.job(job.name).condition == job.condition


def test_b04_is_the_default_model_over_ten_seeds():
    recipe = recipes.get("B04")
    assert recipe.model == Model.default()
    assert recipe.seeds == tuple(range(10))
    assert len(recipe.jobs()) == 27 * 10
    with pytest.raises(KeyError):
        recipes.get("Z99")


def test_a_recipe_is_frozen_and_changed_by_replacing():
    recipe = recipes.get("B04")
    with pytest.raises(dataclasses.FrozenInstanceError):
        recipe.seeds = (0,)  # type: ignore[misc]
    variant = dataclasses.replace(recipe, model=recipe.model.changed(noise=dict(sigma_db=5.0)))
    assert recipe.model.noise.sigma_db == 10.0 and variant.model.noise.sigma_db == 5.0


def test_a_job_writes_the_tools_text_and_returns_every_number_it_prints():
    recipe = dataclasses.replace(recipes.get("B04").quick(), inference=TINY)
    job = recipe.jobs()[0]
    stream = io.StringIO()
    values = recipe.run_job(recipe, job, stream)
    lines = stream.getvalue().splitlines()
    assert lines[0].startswith("2 Adam steps, 2 samples, sigma 10 dB, seed 0")
    hypotheses = {name.split(".")[0] for name in values}
    assert hypotheses == {"one@400", "one@200", "one@100", "two"}
    rows = [line[36:].split()[0] for line in lines[2:] if "log odds" not in line]
    assert set(rows) == hypotheses
    again = recipe.run_job(recipe, job, io.StringIO())
    assert cli.compare(values, again) == ([], [])  # same machine, same process: identical


def test_compare_names_what_differs():
    problems, lines = cli.compare({"a": 1.0, "b": 2.0}, {"a": 1.0, "b": 2.5, "c": 0.0})
    assert problems == ["new c"]
    assert lines == ["b: stored 2.0, now 2.5 (difference +0.5)"]
    assert cli.compare({"a": float("nan")}, {"a": float("nan")}) == ([], [])


def test_same_machine_lists_the_fields_that_differ():
    record = provenance.run_record()
    assert cli.same_machine(record, record) == []
    other = record | {"processor": "another", "commit": "abc"}
    assert cli.same_machine(record, other) == ["processor"]  # the commit is not the machine


def test_finished_needs_the_end_record(tmp_path):
    path = tmp_path / "job.txt"
    assert not cli.finished(path)
    path.write_text("# run: {}\nrow\n")
    assert not cli.finished(path)
    path.write_text("# run: {}\nrow\n" + provenance.end_line(0.0) + "\n")
    assert cli.finished(path)


def _same_model(stored: dict, today: dict, default: dict) -> bool:
    """Whether a stored run record's model is ``today``'s, where a field the record lacks counts as
    the same when today's value is the default model's: a field added after the record was written
    has a default that keeps the model of the time (the Model module's rule for adding options), as
    the noise source's group and prior numbers did on 2026-12-31."""
    for name, value in today.items():
        if name not in stored:
            if value != default.get(name):
                return False
        elif isinstance(value, dict) and isinstance(stored[name], dict):
            if not _same_model(stored[name], value, default.get(name, {})):
                return False
        elif stored[name] != value:
            return False
    return set(stored) <= set(today)


def test_the_stored_quick_outputs_are_of_todays_recipe():
    for recipe in recipes.recipes().values():
        quick = recipe.quick()
        folder = ROOT / "results" / "data" / recipe.id / "quick"
        for job in quick.jobs():
            text = (folder / f"{job.name}.txt").read_text(encoding="utf-8")
            record, end = provenance.read_record(text)
            assert record is not None and end is not None
            assert record["recipe"] == json.loads(json.dumps(quick.as_dict()))
            assert _same_model(record["model"], quick.model.as_dict(), Model.default().as_dict())
            assert record["job"]["name"] == job.name
            assert cli.read_values(text) is not None
            assert any(line.startswith(VALUES_PREFIX) for line in text.splitlines())


def test_the_two_notes_tool_and_the_recipe_share_one_hypotheses():
    import sys

    sys.path.insert(0, str(ROOT / "tools" / "bass"))
    try:
        import compare_two_notes
    finally:
        sys.path.pop(0)
    assert compare_two_notes.hypotheses is b04.hypotheses


def test_a08_is_four_conditions_at_seven_mistunings_and_a_job_returns_both_hypotheses():
    recipe = recipes.get("A08")
    assert recipe.model == Model.default()
    assert len(recipe.jobs()) == 4 * 7 * 10
    quick = dataclasses.replace(recipe.quick(), inference=TINY)
    stream = io.StringIO()
    values = quick.run_job(quick, quick.jobs()[0], stream)
    assert {name.split(".")[0] for name in values} == {"one", "two"}
    assert stream.getvalue().startswith("f0 200 Hz, harmonic 3 mistuned; 2 Adam steps")


@pytest.mark.slow
def test_c02_is_the_papers_grid_and_a_job_returns_both_streams():
    recipe = recipes.get("C02")
    assert recipe.model == Model.default()
    assert len(recipe.jobs()) == 5 * 6
    quick = dataclasses.replace(recipe.quick(), inference=TINY)
    stream = io.StringIO()
    values = quick.run_job(quick, quick.jobs()[0], stream)
    assert {name.split(".")[0] for name in values} == {"one", "two"}
    assert "log odds two vs one" in stream.getvalue()


def test_the_online_recipes_cover_reference_tests_3_4_and_5():
    o01, o03 = recipes.get("O01"), recipes.get("O03")
    assert {(c["semitones"], c["triplets"]) for c in o01.conditions} == {(4.0, 6), (8.0, 6), (0.0, 60)}
    assert {(c["study"], c["semitones"], c["silence"]) for c in o03.conditions} == {
        ("cusack", 4.0, 1.0),
        ("cusack", 6.0, 1.0),
    }
    assert o01.inference == o03.inference == recipes.Online()  # design E7's budget


def test_an_online_job_returns_the_odds_at_each_triplets_end():
    recipe = recipes.get("O01")
    quick = dataclasses.replace(recipe.quick(), inference=recipes.Online(steps=2, patience=None, window=0.5))
    values = quick.run_job(quick, quick.jobs()[0], io.StringIO())
    assert "lag1.odds.1" in values
    assert any(name.startswith("lag1.two.") and name.endswith(".log_posterior") for name in values)


def test_every_reference_test_has_a_recipe():
    with_tests = {i for i, recipe in recipes.recipes().items() if recipe.tests}
    assert with_tests == {"A08", "B04", "C02", "O01", "O03", "P01", "P12", "N03"}


@pytest.mark.slow
def test_p12_scores_one_mode_at_each_seed_and_n03_has_one_hypothesis_per_job():
    p12, n03 = recipes.get("P12"), recipes.get("N03")
    assert len(p12.jobs()) == 90 * 3
    assert {job.condition["hypothesis"] for job in n03.jobs()} == {"one", "two"}
    assert len(n03.jobs()) == 2 * 3 * 2
    quick = dataclasses.replace(p12.quick(), inference=dataclasses.replace(TINY, variational_steps=2))
    stream = io.StringIO()
    values = quick.run_job(quick, quick.jobs()[0], stream)
    assert {name.split(".")[0] for name in values} == {"s0", "s1"}
    assert stream.getvalue().count("P(up)") == 2  # one block per seed

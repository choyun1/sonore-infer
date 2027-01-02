"""Experiments as recipes (design model-library K1, K7, K8).

A :class:`Recipe` is a value that says everything an experiment's runs
depend on: its stimuli (a tuple of conditions), the hypotheses compared
(through its experiment's code), its :class:`~sonore_infer.model.Model`,
its :class:`Inference` settings and its seeds. Nothing runs until
:mod:`sonore_infer.__main__` is asked to::

    python -m sonore_infer list
    python -m sonore_infer show B04
    python -m sonore_infer run B04 --out runs/B04 --jobs 6
    python -m sonore_infer verify B04 --quick
    python -m sonore_infer analyze B04 --out runs/B04

A run is split into :class:`Job` values, one stimulus at one seed, each
written to its own file, so a stopped run continues where it stopped.
Each file begins with the ``# run:`` record of
:mod:`~sonore_infer.provenance`, which holds the recipe, the job, every
field of the model and the machine. A variant of a recipe is a new value
(``dataclasses.replace(recipe, model=...)``), never an edit of the old one.

:meth:`Recipe.quick` is the same recipe with short budgets and a few jobs,
minutes in all: :mod:`sonore_infer.__main__`'s ``verify --quick``
compares it against the outputs stored under ``results/data/<id>/quick/``.

A recipe that is a reference test (design model-testing G2) carries its
:class:`ReferenceTest` values (listener data and pass rule) and an
``analyze`` function, which turns the numbers of its finished jobs into the
page's table and a :class:`Verdict` per test: pass, miss, or not judged
when the jobs that the rule needs are not all there (as in a quick run).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from typing import IO, Any

from sonore_infer.model import Model

# the line of a job's output that holds every number of the job at full precision, as JSON
VALUES_PREFIX = "# values: "


@dataclass(frozen=True)
class Inference:
    """How each hypothesis is fitted and scored (methods.md §3).

    ``steps`` Adam steps at most; with ``tolerance``, a fit stops once its
    log joint has risen by less than that over 1000 steps. ``samples``
    importance samples from the Laplace Gaussian, and, if
    ``variational_steps`` is not 0, a variational fit of that many steps.
    """

    steps: int = 15000
    tolerance: float | None = 0.5
    samples: int = 128
    variational_steps: int = 2000


@dataclass(frozen=True)
class Online:
    """How each hypothesis is run online (methods.md §3; design online O1-O10, order-effects E7).

    Window ends every ``window`` s; a grid point is frozen ``lag`` s after it is heard; each
    window gets at most ``steps`` Adam steps and, with ``patience``, stops once its log joint
    gains less than ``tolerance`` over that many steps (the default is the fixed budget of
    order-effects.md, E7, set once and never fitted to listeners,
    which O02 chose); a tone enters the scene ``heard`` s after its onset; the evidence is taken
    every ``evidence_every`` s (and at the times the experiment adds); with
    ``summarize_past``, the past's likelihood is a quadratic in the whole-sound latents
    (online-speed S4).
    """

    window: float = 0.1
    lag: float = 1.0
    steps: int = 2000
    patience: int | None = 50
    tolerance: float = 1.0
    heard: float = 0.02
    evidence_every: float = 0.5
    summarize_past: bool = True


@dataclass(frozen=True)
class Job:
    """One stimulus (``condition``) of a recipe at one sampling ``seed``; ``name`` names its file."""

    name: str
    condition: dict[str, Any]
    seed: int


@dataclass(frozen=True)
class ReferenceTest:
    """One of model-testing G2's reference tests: its ``number`` there, the listener
    ``reference`` data, and the pass ``rule``, written before the run. ``reading`` says how the
    analysis turns the rule into a yes-or-no test, where the rule leaves a choice."""

    number: int
    name: str
    reference: str
    rule: str
    reading: str = ""


@dataclass(frozen=True)
class Verdict:
    """A reference test's outcome: ``passed`` True or False, or None when the outputs do not
    cover what the rule needs; ``because`` gives the numbers the verdict rests on."""

    test: ReferenceTest
    passed: bool | None
    because: str

    def line(self) -> str:
        word = {True: "PASS", False: "MISS", None: "NOT JUDGED"}[self.passed]
        return f"Reference test {self.test.number} ({self.test.name}): {word}. {self.because}"


@dataclass(frozen=True)
class Conclusion:
    """One thing a results page concludes, as a discrete ``value`` that must come out the same
    when the recipe is rerun on another machine (model-library.md, K16): the sign of a log odds
    its table shows, which hypothesis wins, which grid steps a threshold lies between, a
    reference test's verdict. ``margin`` is how far, in nats, the log odds it rests on would
    have to move to change ``value``: a conclusion whose margin is within the tolerance of
    the numbers across machines is too close to call, and ``verify`` does not compare it."""

    name: str
    value: str
    margin: float


@dataclass(frozen=True)
class Analysis:
    """What a recipe's analysis gives: the page's ``table`` (Markdown), notes on it, a
    verdict per reference test, and the conclusions that ``verify`` compares across machines."""

    table: str
    notes: tuple[str, ...] = ()
    verdicts: tuple[Verdict, ...] = ()
    conclusions: tuple[Conclusion, ...] = ()


@dataclass(frozen=True)
class Recipe:
    """An experiment as a value (see the module's docstring).

    ``run_job`` is the experiment's own code: it runs one job of this
    recipe, writes its output (the same text the experiment's tool prints)
    to the stream it is given, and returns every number of the job at full
    precision, by name, without run times; ``verify`` compares those. ``quick_conditions`` and
    ``quick_inference`` make :meth:`quick`. ``analyze`` takes the numbers of the finished jobs,
    by job name, and gives an :class:`Analysis`.
    """

    id: str
    title: str
    conditions: tuple[dict[str, Any], ...]
    model: Model
    inference: Inference | Online
    seeds: tuple[int, ...]
    run_job: Callable[[Recipe, Job, IO[str]], dict[str, float | int]]
    job_name: Callable[[dict[str, Any], int], str]
    quick_conditions: tuple[dict[str, Any], ...] = ()
    quick_inference: Inference | Online = Inference(
        steps=100, tolerance=None, samples=32, variational_steps=200
    )
    quick_seeds: tuple[int, ...] = (0,)
    tests: tuple[ReferenceTest, ...] = ()
    analyze: Callable[[Recipe, dict[str, dict[str, float | int]]], Analysis] | None = None

    def jobs(self) -> list[Job]:
        """Every job, seed by seed, so that whole seeds finish first."""
        return [
            Job(self.job_name(condition, seed), condition, seed)
            for seed in self.seeds
            for condition in self.conditions
        ]

    def job(self, name: str) -> Job:
        """The job called ``name``."""
        for job in self.jobs():
            if job.name == name:
                return job
        raise KeyError(f"{self.id} has no job {name!r}")

    def quick(self) -> Recipe:
        """The same recipe with short budgets and a few jobs, for ``verify --quick``."""
        return dataclasses.replace(
            self,
            id=self.id,
            conditions=self.quick_conditions or self.conditions[:1],
            inference=self.quick_inference,
            seeds=self.quick_seeds,
        )

    def as_dict(self) -> dict[str, Any]:
        """The recipe for a run's record: its id, conditions, inference, and seeds (the model is
        recorded on its own)."""
        return {
            "id": self.id,
            "conditions": list(self.conditions),
            "inference": dataclasses.asdict(self.inference),
            "seeds": list(self.seeds),
        }


def source_options(model: Model) -> str:
    """The sparse-spectrum and frequency-floor options of ``model``'s harmonic source, as a run's
    header line gives them."""
    h = model.harmonic
    spectrum = ", sparse spectra" if h.sparse_spectrum else ""
    if h.frequency_floor_hz is None:
        return spectrum + ", frequency floor 87.5 Hz (Table A.2)"
    return spectrum + f", frequency floor {h.frequency_floor_hz:g} Hz"


def recipes() -> dict[str, Recipe]:
    """Every recipe, by id."""
    from sonore_infer.recipes import (
        aba,
        buildup,
        mistuned_harmonic,
        reset,
        shepard_pair,
        shepard_tone,
        time_shift,
        tone_in_noise,
        two_notes,
    )

    found = (
        mistuned_harmonic.A08,
        two_notes.B04,
        aba.C02,
        buildup.O01,
        reset.O03,
        shepard_tone.P01,
        shepard_pair.P12,
        time_shift.N03,
        tone_in_noise.U01,
        tone_in_noise.U02,
    )
    return {recipe.id: recipe for recipe in found}


def get(recipe_id: str) -> Recipe:
    """The recipe ``recipe_id`` (e.g. ``"B04"``)."""
    found = recipes()
    if recipe_id not in found:
        raise KeyError(f"no recipe {recipe_id!r}; recipes: {', '.join(sorted(found))}")
    return found[recipe_id]

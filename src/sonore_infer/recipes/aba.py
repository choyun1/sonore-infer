"""One stream or two for ABA sequences (paper App. C.10; milestone-c.md, C8), and recipe C02.

The tones start 50 ms into the 3.1 s (``LEAD``). For each stimulus, two hypotheses, each
fitted from the stimulus's own tones (frequencies, onsets, and durations), as the paper did:

- ``one``: one whistle source with all 12 tones as its events;
- ``two``: one whistle source with the 8 A tones and one with the 4 B tones.

:func:`run` prints one line per fit and, per stimulus, the log posterior odds of ``two`` over
``one`` (positive favors two streams) by each evidence estimate. A condition is either the
paper's stimulus (``{"stimulus": "paper", "semitones": ..., "interval": ...}``) or Itatani &
Klump's (2014) starling stimulus (``{"stimulus": "time-shift", "a_freq": ..., "semitones":
...}``: 40 ms tones every 80 ms, 5 ms ramps, 65 dB; experiment N01).
``tools/grammar/compare_aba.py`` is its command line.

The recipe's steps (design model-library K11, :mod:`sonore_infer.recipes.steps`):
:func:`stimulus`, :func:`hypotheses`, :func:`fit` and :func:`compare`, which :func:`run`
composes. :func:`tone_hypotheses` builds the hypotheses from explicit tone settings (the
tools call it by that name, or as ``compare_aba.hypotheses``).
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable, Sequence
from typing import IO, Any

import torch

from sonore_infer.model import Model
from sonore_infer.recipes import Analysis, Inference, Job, Recipe, ReferenceTest, Verdict
from sonore_infer.recipes.readout import log_posterior, mean, sign, signed, table, with_verdicts
from sonore_infer.recipes.steps import Hypothesis
from sonore_infer.recipes.steps import log_odds as odds_against
from sonore_infer.scene import Scene, SceneResult, SceneTiming, evaluate
from sonore_infer.stimuli import bistability as ab
from sonore_infer.stimuli import time_shift as ts

DTYPE = torch.float64
# silence before the first tone, out of the 3.1 s: the onset prior starts at 0,
# and a fit cannot move an onset that starts exactly there
LEAD = 0.05

Condition = dict[str, Any]


def tone_hypotheses(
    semitones: float,
    onset_interval: float,
    model: Model | None = None,
    a_freq: float = ab.A_FREQ,
    tone_duration: float = ab.TONE_DURATION,
    level_db: float = ab.TONE_LEVEL_DB,
    ramp: float = ab.RAMP,
) -> list[Hypothesis]:
    """The two hypotheses (name, scene, starts) of one stimulus, with the whistles of
    ``model`` (a ``Model``; default ``Model.default()``); the last four arguments default to the
    paper's tones (App. C.10)."""
    model = model or Model.default()
    freqs = {"A": a_freq, "B": a_freq * 2 ** (semitones / 12)}
    tones = ab.tone_onsets(onset_interval, lead=LEAD)
    timing = SceneTiming(fs=ab.FS, total_duration=ab.TOTAL_DURATION, ramp=ramp)

    def whistle(name: str, selected: list[tuple[float, str]]) -> tuple[Any, dict]:
        source = model.whistle_source(name, n_events=len(selected))
        start = source.initial(
            timing,
            freq=[freqs[kind] for _, kind in selected],
            level_db=level_db,
            onset=[onset for onset, _ in selected],
            duration=[tone_duration] * len(selected),
            dtype=DTYPE,
        )
        return source, start

    one, one_start = whistle("w0", tones)
    a, a_start = whistle("w0", [tone for tone in tones if tone[1] == "A"])
    b, b_start = whistle("w1", [tone for tone in tones if tone[1] == "B"])
    return [
        Hypothesis("one", Scene((one,), timing), [one_start]),
        Hypothesis("two", Scene((a, b), timing), [a_start | b_start]),
    ]


def parts(condition: Condition) -> tuple[str, Any, float, float, dict[str, float]]:
    """(name, sound, semitones, onset interval, :func:`tone_hypotheses` keyword arguments) of one
    condition."""
    semitones = condition["semitones"]
    if condition["stimulus"] == "paper":
        interval = condition["interval"]
        sound = ab.bistability_stimulus(interval, semitones, lead=LEAD)
        return f"{semitones:g} st {1000 * interval:g} ms", sound, semitones, interval, {}
    a_freq = condition["a_freq"]
    sound = ts.time_shift_stimulus(a_freq, semitones, lead=LEAD)
    tones = {
        "a_freq": a_freq,
        "tone_duration": ts.TONE_DURATION,
        "level_db": ts.TONE_LEVEL_DB,
        "ramp": ts.RAMP,
    }
    name = f"{a_freq:g} Hz {semitones:g} st {1000 * ts.ONSET_INTERVAL:g} ms"
    return name, sound, semitones, ts.ONSET_INTERVAL, tones


def label(condition: Condition) -> str:
    """The condition's name, e.g. ``6 st 100 ms``."""
    return parts(condition)[0]


def stimulus(condition: Condition) -> torch.Tensor:
    """The waveform of one condition: 12 tones, ABA- repeated four times, in 3.1 s."""
    return torch.tensor(parts(condition)[1].data[:, 0], dtype=DTYPE)


def hypotheses(condition: Condition, model: Model | None = None) -> list[Hypothesis]:
    """The two hypotheses compared on one condition (``one`` stream, ``two`` streams), each
    started at the stimulus's own tones, with the whistles of ``model`` (default: the default
    model)."""
    _, _, semitones, interval, tones = parts(condition)
    return tone_hypotheses(semitones, interval, model, **tones)


def fit(
    hypothesis: Hypothesis,
    observed: torch.Tensor,
    model: Model,
    inference: Inference,
    seed: int,
    report: Callable[[str], None] | None = None,
) -> SceneResult:
    """One hypothesis fitted to ``observed`` (``model.observation()`` of the stimulus) with
    ``inference``'s budget, the random numbers seeded by ``seed``."""
    cochleagram: Any = model.observation()
    result: SceneResult = evaluate(
        hypothesis.scene,
        hypothesis.starts,
        observed,
        cochleagram,
        steps=inference.steps,
        n_samples=inference.samples,
        generator=torch.Generator().manual_seed(seed),
        variational_steps=inference.variational_steps,
        report=report,
        tolerance=inference.tolerance,
        sigma=model.likelihood_sd(cochleagram),
    )
    return result


def compare(results: dict[str, SceneResult], estimate: str = "variational") -> dict[str, float]:
    """The log posterior odds of ``two`` streams over ``one`` by ``estimate`` (laplace,
    importance, elbo, or variational); positive favors two streams."""
    return odds_against(results, lambda name: name == "one", estimate)


def status(prefix: str) -> Callable[[str], None]:
    """A ``report`` for ``evaluate`` that writes progress to stderr."""
    return lambda message: print(f"status: {prefix}: {message}", file=sys.stderr, flush=True)


def log_odds(results: dict[str, Any], estimate: str) -> float:
    """Log posterior odds of two streams over one by one evidence estimate."""
    two, one = (getattr(results[h], f"log_posterior_{estimate}") for h in ("two", "one"))
    return float(two - one)


def run(
    conditions: Sequence[Condition],
    model: Model,
    inference: Inference,
    seed: int,
    out: IO[str] | None = None,
    only: Sequence[str] = ("one", "two"),
) -> dict[str, dict[str, Any]]:
    """Fit the hypotheses in ``only`` to every stimulus and write the header, the rows and the log
    odds to ``out`` (default standard output). Return the results by stimulus name and
    hypothesis."""
    stream = sys.stdout if out is None else out

    def write(line: str) -> None:
        print(line, file=stream, flush=True)

    time_shift = any(condition["stimulus"] == "time-shift" for condition in conditions)
    cochleagram: Any = model.observation()
    tolerance = inference.tolerance
    write(
        ("Itatani & Klump (2014) stimuli, " if time_shift else "")
        + f"{inference.steps} Adam steps"
        + (f" at most, stopping at a rise under {tolerance} over 1000" if tolerance else "")
        + f", {inference.samples} samples, seed {seed}, "
        "fft-bass-gain cochleagram, trajectories, all timing inferred"
        + (", GP sigma and lengthscale inferred" if model.harmonic.infer_kernel else "")
        + (", threshold floor" if model.ear.threshold_floor else "")
        + (", dominance" if model.noise.dominance else "")
    )
    write(
        "stimulus  hypothesis  n_params  structure  fit_steps  laplace  importance  ess  floored"
        "  log_joint_at_mode  seconds"
        + ("  elbo  vi_importance  vi_ess" if inference.variational_steps else "")
    )
    every: dict[str, dict[str, Any]] = {}
    for condition in conditions:
        name = label(condition)
        observed = cochleagram(stimulus(condition))
        results: dict[str, Any] = {}
        every[name] = results
        for found in hypotheses(condition, model):
            hypothesis, starts = found.name, found.starts
            if hypothesis not in only:
                continue
            begin = time.perf_counter()
            result = fit(found, observed, model, inference, seed, status(hypothesis))
            results[hypothesis] = result
            e = result.evidence
            n_params = sum(value.numel() for value in starts[0].values())
            write(
                f"{name:16s}  {hypothesis:4s}  {n_params:5d}  {result.structure_log_prior:7.2f}"
                f"  {len(result.fit.history) - 1:9d}"
                f"  {e.laplace:9.1f}  {e.importance:9.1f}  {e.effective_sample_size:4.0f}"
                f"  {e.floored_eigenvalues:3d}"
                f"  {e.log_joint_at_mode:9.1f}  {time.perf_counter() - begin:7.1f}"
                + (
                    f"  {result.variational.elbo:9.1f}  {result.variational.importance:9.1f}"
                    f"  {result.variational.effective_sample_size:4.0f}"
                    if result.variational
                    else ""
                )
            )
        if len(results) < 2:
            continue
        estimates = ["laplace", "importance"] + (
            ["elbo", "variational"] if inference.variational_steps else []
        )
        odds = ", ".join(f"{estimate} {log_odds(results, estimate):.1f}" for estimate in estimates)
        write(f"{name:16s}  log odds two vs one: {odds}")
    return every


def values(results: dict[str, Any]) -> dict[str, float | int]:
    """Every number of one stimulus's fits, at full precision, named ``<hypothesis>.<quantity>``
    (no run times)."""
    out: dict[str, float | int] = {}
    for hypothesis, result in results.items():
        e = result.evidence
        out[f"{hypothesis}.structure"] = float(result.structure_log_prior)
        out[f"{hypothesis}.fit_steps"] = len(result.fit.history) - 1
        for quantity in ("laplace", "importance", "effective_sample_size", "log_joint_at_mode"):
            out[f"{hypothesis}.{quantity}"] = float(getattr(e, quantity))
        out[f"{hypothesis}.floored_eigenvalues"] = int(e.floored_eigenvalues)
        if result.variational:
            v = result.variational
            out[f"{hypothesis}.elbo"] = float(v.elbo)
            out[f"{hypothesis}.vi_importance"] = float(v.importance)
            out[f"{hypothesis}.vi_effective_sample_size"] = float(v.effective_sample_size)
    return out


# the paper's grid (App. C.10): 5 tone gaps x 6 onset-to-onset intervals
CONDITIONS: tuple[Condition, ...] = tuple(
    {"stimulus": "paper", "semitones": float(semitones), "interval": interval}
    for semitones in ab.SEMITONES
    for interval in ab.ONSET_INTERVALS
)


def job_name(condition: Condition, seed: int) -> str:
    if condition["stimulus"] == "paper":
        return f"{condition['semitones']:g}st-{1000 * condition['interval']:g}ms-seed{seed}"
    return f"timeshift-{condition['a_freq']:g}Hz-{condition['semitones']:g}st-seed{seed}"


def run_job(recipe: Recipe, job: Job, out: IO[str]) -> dict[str, float | int]:
    inference = recipe.inference
    assert isinstance(inference, Inference)
    results = run([job.condition], recipe.model, inference, job.seed, out)
    return values(next(iter(results.values())))


TEST = ReferenceTest(
    number=2,
    name="ABA streaming",
    reference="van Noorden (1975), as shown in the paper's Fig. 8D",
    rule="Log odds negative (one stream) at 1 st, positive (two) from 6 st. 3 st not scored: "
    "listeners are near the boundary there",
    reading="Every onset-to-onset interval counts: negative in all six cells at 1 st, positive in "
    "all eighteen at 6, 9 and 12 st.",
)


def by_cell(
    recipe: Recipe, outputs: dict[str, dict[str, float | int]]
) -> dict[tuple[float, float], list[float]]:
    """From stored job outputs, the log odds of two streams over one (variational importance
    estimate plus structure prior), one entry per seed, by (semitones, onset interval [s]) of
    the paper's stimuli."""
    odds: dict[tuple[float, float], list[float]] = {}
    for job in recipe.jobs():
        c = job.condition
        if c["stimulus"] == "paper" and job.name in outputs:
            v = outputs[job.name]
            cell = (c["semitones"], c["interval"])
            odds.setdefault(cell, []).append(log_posterior(v, "two") - log_posterior(v, "one"))
    return odds


def analyze(recipe: Recipe, outputs: dict[str, dict[str, float | int]]) -> Analysis:
    """The log odds of two streams over one in each cell of the grid (mean over seeds), and
    reference test 2."""
    odds = by_cell(recipe, outputs)
    cells = {cell: mean(found) for cell, found in odds.items()}
    semitones = sorted({c["semitones"] for c in recipe.conditions})
    intervals = sorted({c["interval"] for c in recipe.conditions})
    rows = [
        [f"{st:g}"] + [signed(cells.get((st, interval), math.nan)) for interval in intervals]
        for st in semitones
    ]
    text = table(["Semitones"] + [f"{1000 * i:g} ms" for i in intervals], rows)
    scored = {1.0: -1, 6.0: 1, 9.0: 1, 12.0: 1}
    needed = [(st, i) for st in scored for i in ab.ONSET_INTERVALS]
    if not all(cell in cells for cell in needed):
        verdict = Verdict(TEST, None, f"{sum(c in cells for c in needed)} of {len(needed)} scored cells run")
    else:
        wrong = [
            f"{st:g} st {1000 * i:g} ms ({cells[(st, i)]:+.1f})"
            for st, i in needed
            if cells[(st, i)] * scored[st] <= 0
        ]
        verdict = Verdict(
            TEST,
            not wrong,
            "Wrong sign: " + ", ".join(wrong) if wrong else "Every scored cell has the right sign.",
        )
    return Analysis(
        text,
        (
            "Log odds of two streams over one (variational importance estimate plus structure prior; "
            "positive favors two streams), mean over seeds.",
        ),
        (verdict,),
        with_verdicts(
            [c for (st, i), x in sorted(cells.items()) for c in sign(f"{st:g} st {1000 * i:g} ms", x)],
            (verdict,),
            lambda c: float(c.name.split()[0]) in scored,
        ),
    )


C02 = Recipe(
    id="C02",
    title="ABA streaming on the paper's grid, on the default model",
    conditions=CONDITIONS,
    model=Model.default(),
    inference=Inference(steps=15000, tolerance=0.5, samples=128, variational_steps=2000),
    seeds=(0,),
    run_job=run_job,
    job_name=job_name,
    quick_conditions=(
        {"stimulus": "paper", "semitones": 1.0, "interval": 0.1},
        {"stimulus": "paper", "semitones": 6.0, "interval": 0.1},
    ),
    tests=(TEST,),
    analyze=analyze,
)

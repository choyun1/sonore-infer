"""Two notes or one: milestone (b)'s experiment (docs/design/milestone-b.md) and recipe B04.

For each stimulus, three kinds of hypothesis (decision B2), each fitted from known starting
points (decision B3):

- ``one@<f0>``: one harmonic source, started at 200 Hz, at the upper note's f0, and at 100 Hz
  (every component of the just fifth is a harmonic of 100 Hz); each start has every harmonic up
  to 2400 Hz, so they differ in size and each is its own hypothesis; the best is reported;
- ``two``: two harmonic sources, started at the two notes (on a control, one note split into
  two sources an octave apart that sum to it);
- ``whistles``: a harmonic source at 200 Hz plus one whistle for each upper component that is
  not a harmonic of 200 Hz (not fitted at the octave, where there are none, nor on the
  controls).

Every start takes its levels and timing from the stimulus: each harmonic's level is that of the
stimulus component at its frequency (coinciding components add in phase), or 30 dB below the
note's level where the stimulus has none.

The module gives the four steps of every scene recipe (:mod:`sonore_infer.recipes.steps`):
:func:`stimulus`, :func:`hypotheses`, :func:`fit` and :func:`compare` (the log posterior odds
of ``two`` and ``whistles`` over the best ``one``; positive favors the alternative). :func:`run`
calls them for the command line and prints one line per fit and the odds per stimulus.
``tools/bass/compare_two_notes.py`` is also a command line for it.
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable, Sequence
from typing import IO, Any

import torch

from sonore_infer.model import Model
from sonore_infer.modes import mode_lines
from sonore_infer.recipes import (
    Analysis,
    Inference,
    Job,
    Recipe,
    ReferenceTest,
    Verdict,
    source_options,
)
from sonore_infer.recipes.readout import hypotheses as names_of
from sonore_infer.recipes.readout import log_posterior, mean, sign, signed, table, with_verdicts
from sonore_infer.recipes.readout import winner as winner_conclusion
from sonore_infer.recipes.steps import Hypothesis, log_odds
from sonore_infer.recipes.steps import fit as fit_hypothesis
from sonore_infer.scene import Scene, SceneResult, SceneTiming
from sonore_infer.stimuli import two_notes as tn

TIMING = SceneTiming(fs=tn.FS, total_duration=tn.DURATION + 2 * tn.PADDING, ramp=tn.RAMP)
ABSENT_DB = 30.0
DTYPE = torch.float64

Condition = dict[str, Any]


def notes(condition: Condition) -> list[tuple[float, bool, float, float]]:
    """The stimulus's notes as (f0, falling, onset, duration)."""
    if condition["interval"] == "control":
        return [(condition["f0"], False, tn.PADDING, tn.DURATION)]
    interval, asynchrony = condition["interval"], condition["asynchrony"]
    upper_duration = round((tn.DURATION - asynchrony) * tn.FS) / tn.FS
    return [
        (tn.LOWER_F0, False, tn.PADDING, tn.DURATION),
        (tn.UPPER_F0S[interval], interval in tn.DIFFERENT_SPECTRA, tn.PADDING + asynchrony, upper_duration),
    ]


def components(condition: Condition) -> dict[float, float]:
    """Steady-state level [dB] of every component, by frequency rounded to 0.01 Hz."""
    amplitudes: dict[float, float] = {}
    for f0, falling, _, _ in notes(condition):
        for number, level in zip(tn.harmonic_numbers(f0), tn.harmonic_levels_db(f0, falling), strict=True):
            key = round(number * f0, 2)
            amplitudes[key] = amplitudes.get(key, 0.0) + 10 ** (level / 20)
    return {freq: 20 * math.log10(amplitude) for freq, amplitude in amplitudes.items()}


def harmonic_start(source: Any, f0: float, onset: float, duration: float, levels: dict[float, float]) -> dict:
    """A harmonic source at ``f0`` whose harmonics take the stimulus's levels."""
    found = [levels.get(round(n * f0, 2)) for n in tn.harmonic_numbers(f0)]
    present = [level for level in found if level is not None]
    level_mean = tn.COMPONENT_LEVEL_DB if not present else max(present)
    spectrum = torch.tensor(
        [(level - level_mean) if level is not None else -ABSENT_DB for level in found], dtype=DTYPE
    )
    return source.initial(
        TIMING, f0=f0, level_db=level_mean, onset=onset, duration=duration, spectrum_db=spectrum, dtype=DTYPE
    )


def hypotheses(condition: Condition, model: Model | None = None) -> list[Hypothesis]:
    """Every hypothesis fitted to this stimulus, with the sources of ``model`` (default
    ``Model.default()``)."""
    model = model or Model.default()
    levels = components(condition)
    note_list = notes(condition)
    lower_f0, _, lower_onset, lower_duration = note_list[0]
    out = []
    one_f0s = sorted({f0 for f0, *_ in note_list} | {100.0}, reverse=True)
    for f0 in one_f0s:
        source = model.harmonic_source("h0", len(tn.harmonic_numbers(f0)))
        start = harmonic_start(source, f0, lower_onset, lower_duration, levels)
        out.append(Hypothesis(f"one@{f0:g}", Scene((source,), TIMING), [start]))
    if len(note_list) == 1:
        # the note split into two sources an octave apart, which sum to it: the
        # lower with its even harmonics 6 dB down, the upper at those harmonics, 6 dB down
        half = {freq: level - 20 * math.log10(2) for freq, level in levels.items()}
        split = {
            freq: (half[freq] if round(freq / lower_f0) % 2 == 0 else level) for freq, level in levels.items()
        }
        lower = model.harmonic_source("h0", len(tn.harmonic_numbers(lower_f0)))
        upper = model.harmonic_source("h1", len(tn.harmonic_numbers(2 * lower_f0)))
        start = harmonic_start(lower, lower_f0, lower_onset, lower_duration, split) | harmonic_start(
            upper, 2 * lower_f0, lower_onset, lower_duration, half
        )
        out.append(Hypothesis("two", Scene((lower, upper), TIMING), [start]))
        return out
    upper_f0, falling, upper_onset, upper_duration = note_list[1]
    lower = model.harmonic_source("h0", len(tn.harmonic_numbers(lower_f0)))
    upper = model.harmonic_source("h1", len(tn.harmonic_numbers(upper_f0)))
    upper_levels = dict(
        zip(
            [round(n * upper_f0, 2) for n in tn.harmonic_numbers(upper_f0)],
            tn.harmonic_levels_db(upper_f0, falling),
            strict=True,
        )
    )
    lower_levels = {round(n * lower_f0, 2): tn.COMPONENT_LEVEL_DB for n in tn.harmonic_numbers(lower_f0)}
    start = harmonic_start(lower, lower_f0, lower_onset, lower_duration, lower_levels) | harmonic_start(
        upper, upper_f0, upper_onset, upper_duration, upper_levels
    )
    out.append(Hypothesis("two", Scene((lower, upper), TIMING), [start]))
    unshared = tn.unshared_upper_harmonics(condition["interval"])
    if len(unshared):
        whistles = [model.whistle_source(f"w{index}") for index in range(len(unshared))]
        start = harmonic_start(lower, lower_f0, lower_onset, lower_duration, levels)
        for whistle, number in zip(whistles, unshared, strict=True):
            freq = number * upper_f0
            start |= whistle.initial(
                TIMING,
                freq=freq,
                level_db=levels[round(freq, 2)],
                onset=upper_onset,
                duration=upper_duration,
                dtype=DTYPE,
            )
        out.append(Hypothesis("whistles", Scene((lower, *whistles), TIMING), [start]))
    return out


def status(prefix: str) -> Callable[[str], None]:
    """A ``report`` for ``evaluate`` that writes progress to stderr."""
    return lambda message: print(f"status: {prefix}: {message}", file=sys.stderr, flush=True)


def label(condition: Condition) -> str:
    if condition["interval"] == "control":
        return f"control {condition['f0']:.1f} Hz"
    return f"{condition['interval']} {1000 * condition['asynchrony']:g} ms"


def header(model: Model, inference: Inference, seed: int) -> list[str]:
    """The two header lines of an output: the settings, and the column names."""
    h = model.harmonic
    tolerance = inference.tolerance
    settings = (
        f"{inference.steps} Adam steps"
        + (f" at most, stopping at a rise under {tolerance} over 1000" if tolerance else "")
        + f", {inference.samples} samples, sigma {model.noise.sigma_db:g} dB, seed {seed}, "
        "fft-bass-gain cochleagram, trajectories, all timing inferred"
        + (", GP sigma and lengthscale inferred" if h.infer_kernel else "")
        + source_options(model)
        + (", threshold floor" if model.ear.threshold_floor else "")
        + (", dominance" if model.noise.dominance else "")
    )
    columns = (
        "stimulus  hypothesis  n_params  structure  laplace  importance  ess  floored"
        "  log_joint_at_mode  seconds"
        + ("  elbo  vi_importance  vi_ess" if inference.variational_steps else "")
    )
    return [settings, columns]


def stimulus(condition: Condition) -> torch.Tensor:
    """The waveform of one condition (a two-note interval or a one-note control)."""
    if condition["interval"] == "control":
        sound = tn.single_note_control(condition["f0"])
    else:
        sound = tn.two_notes_stimulus(condition["interval"], condition["asynchrony"])
    return torch.tensor(sound.data[:, 0], dtype=DTYPE)


stimulus_waveform = stimulus  # the name the tools/samples scripts use


def fit(
    hypothesis: Hypothesis,
    observed: torch.Tensor,
    model: Model,
    inference: Inference,
    seed: int,
    report: Callable[[str], None] | None = None,
) -> SceneResult:
    """One hypothesis fitted to ``observed`` (see :func:`sonore_infer.recipes.steps.fit`)."""
    return fit_hypothesis(hypothesis, observed, model, inference, seed, report)


def compare(results: dict[str, SceneResult], estimate: str = "variational") -> dict[str, float]:
    """The log posterior odds of each hypothesis other than ``one@...`` over the best
    ``one@...``, by ``estimate`` (laplace, importance, elbo, or variational); empty if no
    one-note hypothesis was fitted."""
    return log_odds(results, lambda name: name.startswith("one@"), estimate)


def run(
    conditions: Sequence[Condition],
    model: Model,
    inference: Inference,
    seed: int,
    out: IO[str] | None = None,
    only: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Fit every hypothesis to every stimulus and write the rows and log odds to ``out``
    (default standard output), after the two header lines. Return each fit's result, by
    stimulus label and then hypothesis."""
    stream = sys.stdout if out is None else out

    def write(line: str) -> None:
        print(line, file=stream, flush=True)

    for line in header(model, inference, seed):
        write(line)
    cochleagram = model.observation()
    every: dict[str, dict[str, Any]] = {}
    for condition in conditions:
        name = label(condition)
        observed = cochleagram(stimulus(condition))
        results: dict[str, Any] = {}
        every[name] = results
        for hypothesis in hypotheses(condition, model):
            if only and hypothesis.name not in only:
                continue
            begin = time.perf_counter()
            result = fit(hypothesis, observed, model, inference, seed, report=status(hypothesis.name))
            results[hypothesis.name] = result
            write(row(name, hypothesis, result, time.perf_counter() - begin))
            if model.harmonic.sparse_spectrum:
                write("\n".join(mode_lines(result, " " * 36)))
        if not any(h.startswith("one@") for h in results):
            continue
        estimates = ["laplace", "importance"] + (
            ["elbo", "variational"] if inference.variational_steps else []
        )
        for estimate in estimates:
            odds = compare(results, estimate)
            if odds:
                text = ", ".join(f"{h} {value:.1f}" for h, value in odds.items())
                write(f"{name:34s}  log odds vs best one ({estimate}): {text}")
    return every


def row(name: str, hypothesis: Hypothesis, result: SceneResult, seconds: float) -> str:
    """One fit's line of a job's output: the stimulus, the hypothesis, its number of latent
    values, its structure prior, its evidence estimates, and the fit's run time."""
    e = result.evidence
    n_params = sum(value.numel() for value in hypothesis.starts[0].values())
    return (
        f"{name:34s}  {hypothesis.name:9s}  {n_params:5d}  {result.structure_log_prior:7.2f}"
        f"  {e.laplace:9.1f}  {e.importance:9.1f}  {e.effective_sample_size:4.0f}"
        f"  {e.floored_eigenvalues:3d}"
        f"  {e.log_joint_at_mode:9.1f}  {seconds:7.1f}"
        + (
            f"  {result.variational.elbo:9.1f}  {result.variational.importance:9.1f}"
            f"  {result.variational.effective_sample_size:4.0f}"
            if result.variational
            else ""
        )
    )


def values(results: dict[str, Any]) -> dict[str, float | int]:
    """Every number of one stimulus's fits, at full precision, named
    ``<hypothesis>.<quantity>`` (no run times)."""
    out: dict[str, float | int] = {}
    for hypothesis, result in results.items():
        e = result.evidence
        out[f"{hypothesis}.structure"] = float(result.structure_log_prior)
        for quantity in ("laplace", "importance", "effective_sample_size", "log_joint_at_mode"):
            out[f"{hypothesis}.{quantity}"] = float(getattr(e, quantity))
        out[f"{hypothesis}.floored_eigenvalues"] = int(e.floored_eigenvalues)
        if result.variational:
            v = result.variational
            out[f"{hypothesis}.elbo"] = float(v.elbo)
            out[f"{hypothesis}.vi_importance"] = float(v.importance)
            out[f"{hypothesis}.vi_effective_sample_size"] = float(v.effective_sample_size)
    return out


# the stimuli of tools/run_seeds.py's milestone (b): the intervals at five asynchronies, the
# octave also at 120 to 240 ms, and the four one-note controls
INTERVALS = ("tritone_different_spectra", "tritone", "just_fifth", "octave")
ASYNCHRONIES = (0.0, 0.01, 0.02, 0.04, 0.08)
OCTAVE_EXTRA = (0.12, 0.16, 0.24)
CONTROLS = (200.0, 200.0 * 2**0.5, 300.0, 400.0)
CONDITIONS: tuple[Condition, ...] = (
    *({"interval": interval, "asynchrony": a} for interval in INTERVALS for a in ASYNCHRONIES),
    *({"interval": "octave", "asynchrony": a} for a in OCTAVE_EXTRA),
    *({"interval": "control", "f0": f0} for f0 in CONTROLS),
)


def job_name(condition: Condition, seed: int) -> str:
    if condition["interval"] == "control":
        return f"control-{condition['f0']:.1f}-seed{seed}"
    return f"{condition['interval']}-{1000 * condition['asynchrony']:g}ms-seed{seed}"


def run_job(recipe: Recipe, job: Job, out: IO[str]) -> dict[str, float | int]:
    inference = recipe.inference
    assert isinstance(inference, Inference)
    results = run([job.condition], recipe.model, inference, job.seed, out)
    return values(results[label(job.condition)])


TEST = ReferenceTest(
    number=7,
    name="two simultaneous notes",
    reference="No graded listener data; common sense",
    rule="Two notes for the fifth and the tritones starting together; one for the octave",
    reading="At 0 ms asynchrony, with each hypothesis's log posterior averaged over seeds: two "
    "notes beat every other hypothesis for the just fifth and both tritones, and a one-note "
    "hypothesis beats every other for the octave.",
)
SCORED = {"just_fifth": "two", "tritone": "two", "tritone_different_spectra": "two", "octave": "one"}


Seeded = dict[str, dict[str, list[float]]]


def by_stimulus(recipe: Recipe, outputs: dict[str, dict[str, float | int]]) -> tuple[Seeded, Seeded]:
    """From stored job outputs, each stimulus's (``label``) log posterior of every hypothesis, one
    entry per seed, and the log odds of every hypothesis but one note over the best one-note
    hypothesis of the same seed (variational importance estimate plus structure prior)."""
    posteriors: Seeded = {}
    odds: Seeded = {}
    for job in recipe.jobs():
        if job.name not in outputs:
            continue
        v, name = outputs[job.name], label(job.condition)
        found = {h: log_posterior(v, h) for h in names_of(v)}
        best_one = max(value for h, value in found.items() if h.startswith("one@"))
        for h, value in found.items():
            posteriors.setdefault(name, {}).setdefault(h, []).append(value)
            if not h.startswith("one@"):
                odds.setdefault(name, {}).setdefault(h, []).append(value - best_one)
    return posteriors, odds


def analyze(recipe: Recipe, outputs: dict[str, dict[str, float | int]]) -> Analysis:
    """Each stimulus's log odds of two notes, and of whistles, over the best one-note hypothesis
    (mean over seeds), and reference test 7."""
    posteriors, odds = by_stimulus(recipe, outputs)
    rows = []
    for condition in recipe.conditions:
        name = label(condition)
        by = odds.get(name, {})
        seeds = len(next(iter(posteriors[name].values()))) if name in posteriors else 0
        rows.append([name, signed(mean(by.get("two", []))), signed(mean(by.get("whistles", []))), seeds])
    text = table(["Stimulus", "Two notes", "Whistles", "Seeds"], rows)
    notes = (
        "Log odds over the best one-note hypothesis of the same seed (variational importance "
        "estimate plus structure prior; positive favors the hypothesis), mean over seeds.",
    )
    missing = [
        i
        for i in SCORED
        if len(next(iter(posteriors.get(f"{i} 0 ms", {"": []}).values()))) < len(recipe.seeds)
    ]
    if missing:
        verdict = Verdict(TEST, None, "not run at 0 ms on every seed: " + ", ".join(missing))
    else:
        wrong = []
        for interval, wanted in SCORED.items():
            means = {h: mean(found) for h, found in posteriors[f"{interval} 0 ms"].items()}
            winner = max(means, key=lambda h: means[h])
            if not winner.startswith(wanted):
                wrong.append(f"{interval}: {winner} wins")
        verdict = Verdict(
            TEST,
            not wrong,
            "; ".join(wrong)
            if wrong
            else "Two notes win for the fifth and the tritones, one for the octave.",
        )
    conclusions = []
    for condition in recipe.conditions:
        name = label(condition)
        by = odds.get(name, {})
        for hypothesis in ("two", "whistles"):
            conclusions += sign(f"{name}: {hypothesis} over best one note", mean(by.get(hypothesis, [])))
        if name in posteriors:
            means = {h: mean(found) for h, found in posteriors[name].items()}
            conclusions += winner_conclusion(f"{name}: winner", means)
    return Analysis(
        text,
        notes,
        (verdict,),
        with_verdicts(conclusions, (verdict,), lambda c: c.name in {f"{i} 0 ms: winner" for i in SCORED}),
    )


B04 = Recipe(
    id="B04",
    title="Two notes over seeds, on the default model",
    conditions=CONDITIONS,
    model=Model.default(),
    inference=Inference(steps=15000, tolerance=0.5, samples=128, variational_steps=2000),
    seeds=tuple(range(10)),
    run_job=run_job,
    job_name=job_name,
    quick_conditions=(
        {"interval": "octave", "asynchrony": 0.0},
        {"interval": "just_fifth", "asynchrony": 0.01},
    ),
    tests=(TEST,),
    analyze=analyze,
)

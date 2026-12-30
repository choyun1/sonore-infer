"""Experiments P03 to P12: does the model hear a pair of Shepard tones go up or down? And recipe P12.

Per pair, enumerated hypotheses, so every reading the stimulus allows is scored
(relative-pitch.md, P4), each a source with two
events, one per tone:

- ``harmonic up`` and ``harmonic down``: one harmonic source whose first
  event starts at ``reading``'s component of the first tone (default: the
  one between 52 and 104 Hz, experiment P05's reading) and whose second event
  starts at the nearest component of the second tone above it (up) or below
  it (down). Harmonics start at the first tone's levels where it has a
  component; with the sparse-spectrum option the others start absent, as on P05,
  whose octave tones all preferred that start.
- ``whistles up`` and ``whistles down``: one whistle per component of the
  first tone at or above 30 dB and above the floor, each moving to the
  nearest component of the second tone above (up) or below (down) it.

With ``octave=k`` the harmonic hypotheses start the first tone's f0 at its
component k octaves from that reading (experiment P08), and the whistle
hypotheses, which do not depend on the reading, are left out.

Each hypothesis is fitted and scored as on P05. Its direction is read at its
fitted mode, not from its start: up when the second event's mean f0 (or,
for whistles, the mean of the whistles' frequency shifts, in ERB number) is
higher than the first's. P(up), the model's output with no lapse or noise model
(relative-pitch.md, P5 (A)), is the posterior mass of
the hypotheses whose fitted direction is up, each weighted by its
variational evidence plus structure prior (the ELBO where importance
sampling fails).

With several ``seeds`` (design relative-pitch-seeds, P27) the mode is fitted
once per hypothesis and the importance sampling and variational fit, the
only steps that use the seed, are run once per seed from that mode; each
seed's rows go to its own stream, in the format of a single run, and its ``seconds`` column is
the time of that seed's sampling alone (the first seed's also includes the mode fit).

The recipe's steps (design model-library K11): :func:`stimulus`, :func:`hypotheses`, :func:`fit`
and :func:`compare` (each hypothesis's log posterior relative to the best, and P(up)).
``tools/relative_pitch/pair.py`` is its command line.
"""

from __future__ import annotations

import io
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import IO, Any

import numpy as np
import torch

from sonore_infer.erb import freq_to_erb_float
from sonore_infer.evidence import log_evidence, variational_evidence
from sonore_infer.model import Model
from sonore_infer.priors import ABSENT_OFFSET_DB
from sonore_infer.recipes import Analysis, Conclusion, Inference, Job, Recipe, ReferenceTest, Verdict
from sonore_infer.recipes.readout import MARGIN_LIMIT, log_mean_exp, log_posterior, mean, table, with_verdicts
from sonore_infer.recipes.readout import hypotheses as names_of
from sonore_infer.recipes.steps import Hypothesis
from sonore_infer.scene import GRID_STEP, Scene, SceneResult, SceneTiming, evaluate
from sonore_infer.stimuli import shepard as sh

TOTAL = 2 * sh.DURATION + sh.GAP + 2 * sh.PADDING
TIMING = SceneTiming(fs=sh.FS, total_duration=TOTAL, ramp=sh.RAMP)
ONSETS = [sh.PADDING, sh.PADDING + sh.DURATION + sh.GAP]
DURATIONS = [sh.DURATION, sh.DURATION]
ABSENT_DB = 30.0
DTYPE = torch.float64
READING_RANGE = (52.0, 104.0)


def default_reading(freqs: Any) -> float:
    inside = freqs[(freqs >= READING_RANGE[0]) & (freqs < READING_RANGE[1])]
    return float(inside[0])


def nearest(freqs: Any, f: float, up: bool) -> float:
    """The component of ``freqs`` nearest to ``f`` strictly above it (``up``) or at or below it."""
    candidates = freqs[freqs > f * 1.0001] if up else freqs[freqs <= f * 1.0001]
    return float(candidates[0] if up else candidates[-1])


def harmonic_start(source: Any, f0s: Sequence[float], freqs: Any, levels: Any) -> dict:
    """Two events at ``f0s``; harmonics at the first tone's levels where it has a component."""
    f0 = f0s[0]
    found: list[Any] = []
    for n in range(1, source.n_harmonics + 1):
        match = abs(freqs - n * f0) < 0.01 * n
        found.append(float(levels[match][0]) if match.any() else None)
    loudest = max(level for level in found if level is not None)
    present = [n for n, level in enumerate(found) if level is not None]
    extra: dict[str, Any] = {}
    if source.sparse_spectrum:
        erbs = [freq_to_erb_float((n + 1) * f0) for n in range(source.n_harmonics)]
        spectrum = torch.tensor(
            np.interp(erbs, [erbs[n] for n in present], [found[n] - loudest for n in present]), dtype=DTYPE
        )
        offsets = torch.tensor(
            [0.0 if level is not None else ABSENT_OFFSET_DB for level in found], dtype=DTYPE
        )
        fraction = len(present) / source.n_harmonics
        extra = dict(spectrum_offset_db=offsets, presence_logit=math.log(fraction / (1 - fraction)))
    else:
        spectrum = torch.tensor(
            [(level - loudest) if level is not None else -ABSENT_DB for level in found], dtype=DTYPE
        )
    return source.initial(
        TIMING,
        f0=list(f0s),
        level_db=loudest,
        onset=ONSETS,
        duration=DURATIONS,
        spectrum_db=spectrum,
        dtype=DTYPE,
        **extra,
    )


def pair_hypotheses(
    first: int,
    second: int,
    reading: float | None,
    model: Model,
    whistle_floor: float,
    octave: int = 0,
    harmonic_only: bool = False,
) -> list[tuple[str, Scene, dict, list[str]]]:
    """(label, scene, start, frequency parameter names) for every hypothesis of this pair, with
    the sources of ``model`` (a ``Model``); components below ``whistle_floor`` [dB] get no whistle."""
    floor = model.harmonic.frequency_floor_hz
    freqs1, levels1 = sh.components(first)
    freqs2, _ = sh.components(second)
    reading = reading or default_reading(freqs1)
    if octave:
        # the first tone's component nearest the reading moved by ``octave`` octaves
        reading = float(freqs1[np.argmin(abs(np.log2(freqs1 / reading) - octave))])
    out: list[tuple[str, Scene, dict, list[str]]] = []
    for direction in ("up", "down"):
        f0s = (reading, nearest(freqs2, reading, direction == "up"))
        if floor and min(f0s) < floor:
            continue  # starts outside the f0 prior
        source = model.harmonic_source("h0", int(sh.F_MAX // min(f0s)), n_events=2)
        label = f"harmonic {direction} {f0s[0]:.1f}->{f0s[1]:.1f}"
        out.append((label, Scene((source,), TIMING), harmonic_start(source, f0s, freqs1, levels1), ["h0.f0"]))
    if harmonic_only:
        return out
    lowest = floor or 87.5
    keep = (freqs1 >= lowest) & (levels1 >= whistle_floor)
    for direction in ("up", "down"):
        whistles: list[Any] = []
        start: dict = {}
        for index, (f, level) in enumerate(zip(freqs1[keep], levels1[keep], strict=True)):
            target = nearest(freqs2, f, direction == "up")
            if target < lowest:
                continue
            whistle = model.whistle_source(f"w{index}", n_events=2)
            whistles.append(whistle)
            start |= whistle.initial(
                TIMING,
                freq=[float(f), target],
                level_db=float(level),
                onset=ONSETS,
                duration=DURATIONS,
                dtype=DTYPE,
            )
        label = f"whistles×{len(whistles)} {direction}"
        out.append((label, Scene(tuple(whistles), TIMING), start, [f"{w.name}.freq" for w in whistles]))
    return out


def event_means(params: dict, name: str) -> list[float]:
    """Mean of a trajectory [ERB number] over each tone's span."""
    trajectory = params[f"{name}_mean"] + params[f"{name}_deviation"]
    t = torch.arange(len(trajectory), dtype=DTYPE) * GRID_STEP
    return [
        trajectory[(t >= onset) & (t < onset + duration)].mean().item()
        for onset, duration in zip(ONSETS, DURATIONS, strict=True)
    ]


def shift(params: dict, names: Sequence[str]) -> float:
    """The second tone's mean frequency minus the first's [ERB number], averaged over sources."""
    shifts: list[float] = []
    for name in names:
        first, second = event_means(params, name)
        shifts.append(second - first)
    return sum(shifts) / len(shifts)


Condition = dict[str, Any]


def stimulus(condition: Condition) -> torch.Tensor:
    """The waveform of one condition: Shepard tone ``first``, a gap, then tone ``second``."""
    return torch.tensor(sh.pair(condition["first"], condition["second"]).data[:, 0], dtype=DTYPE)


def hypotheses(condition: Condition, model: Model | None = None) -> list[Hypothesis]:
    """Every hypothesis of one condition, with the sources of ``model`` (default: the default
    model). A condition may set ``reading`` [Hz] (default: the first tone's component between 52
    and 104 Hz), ``octave`` (the reading moved by that many octaves; harmonic hypotheses only, as
    P08 and P12 ran it unless ``harmonic_only`` is given as False), and ``whistle_floor`` [dB]."""
    model = model if model is not None else Model.default()
    octave = condition.get("octave", 0)
    return [
        Hypothesis(label, scene, [start])
        for label, scene, start, _ in pair_hypotheses(
            condition["first"],
            condition["second"],
            condition.get("reading"),
            model,
            condition.get("whistle_floor", 30.0),
            octave,
            harmonic_only=condition.get("harmonic_only", octave != 0),
        )
    ]


def fit(
    hypothesis: Hypothesis,
    observed: torch.Tensor,
    model: Model,
    inference: Inference,
    seed: int,
    report: Callable[[str], None] | None = None,
) -> SceneResult:
    """One hypothesis fitted to ``observed`` (``model.observation()`` of the stimulus) from its
    start, with ``inference``'s budget, the random numbers seeded by ``seed``."""
    cochleagram: Any = model.observation()
    result: SceneResult = evaluate(
        hypothesis.scene,
        hypothesis.starts,
        observed,
        cochleagram,
        steps=inference.steps,
        tolerance=inference.tolerance,
        n_samples=inference.samples,
        generator=torch.Generator().manual_seed(seed),
        variational_steps=inference.variational_steps,
        sigma=model.likelihood_sd(cochleagram),
        report=report,
    )
    return result


def fitted_shift(result: SceneResult) -> float:
    """The fitted direction of a hypothesis: the second tone's mean frequency minus the first's
    [ERB number], averaged over its sources; positive is up."""
    params = result.fit.params
    return shift(
        params, [name[: -len("_mean")] for name in params if name.endswith(("f0_mean", "freq_mean"))]
    )


def score(result: SceneResult) -> float:
    """The log posterior the pairs are ranked by: the variational importance estimate (the ELBO
    where importance sampling failed) plus the structure prior."""
    v = result.variational
    assert v is not None, "the pairs are scored by their variational evidence"
    evidence = v.importance if math.isfinite(v.importance) else v.elbo
    return evidence + result.structure_log_prior


def p_up(posteriors: dict[str, float], shifts: dict[str, float]) -> float:
    """The posterior mass of the hypotheses whose fitted ``shifts`` are upward, each weighted by
    its log posterior (``posteriors``, by hypothesis)."""
    top = max(posteriors.values())
    weights = {label: math.exp(value - top) for label, value in posteriors.items()}
    return sum(w for label, w in weights.items() if shifts[label] > 0) / sum(weights.values())


def compare(results: dict[str, SceneResult]) -> dict[str, float]:
    """Each hypothesis's log posterior relative to the best (by :func:`score`), and ``P(up)``,
    the posterior mass of the hypotheses fitted upward."""
    posteriors = {label: score(result) for label, result in results.items()}
    top = max(posteriors.values())
    shifts = {label: fitted_shift(result) for label, result in results.items()}
    return {label: value - top for label, value in posteriors.items()} | {"P(up)": p_up(posteriors, shifts)}


def status(prefix: str) -> Callable[[str], None]:
    return lambda message: print(f"status: {prefix}: {message}", file=sys.stderr, flush=True)


def run(
    first: int,
    seconds: Sequence[int],
    model: Model,
    inference: Inference,
    outs: dict[int, IO[str]],
    reading: float | None = None,
    octave: int = 0,
    whistle_floor: float = 30.0,
    only: Sequence[str] | None = None,
) -> dict[int, dict[str, dict[str, float | int]]]:
    """Fit every hypothesis of each pair once and score it at each seed of ``outs`` (a stream per
    seed), writing each seed's header, rows, relative posteriors, and P(up) to its stream. Return
    each seed's numbers by pair (``"<first>-><second>"``) and quantity."""
    seeds = list(outs)
    floor = model.harmonic.frequency_floor_hz
    cochleagram: Any = model.observation()
    sigma = model.likelihood_sd(cochleagram)
    for seed, out in outs.items():
        print(
            f"Shepard pairs from tone {first}; up to {inference.steps} Adam steps, stop at a rise under "
            f"{inference.tolerance} over 1000; {inference.variational_steps} variational steps, "
            f"{inference.samples} samples, "
            f"seed {seed}; fft-bass-gain cochleagram, sigma {model.noise.sigma_db:g} dB; "
            f"threshold floor {model.ear.threshold_floor}, dominance {model.noise.dominance}; "
            f"floor {floor or 87.5:g} Hz, {'sparse' if model.harmonic.sparse_spectrum else 'GP'} spectrum",
            file=out,
        )
        print(
            "first  second  steps_clockwise  hypothesis  n_params  structure  log_joint_at_mode  laplace"
            "  elbo  vi_importance  vi_ess  shift_erb  seconds",
            file=out,
            flush=True,
        )
    numbers: dict[int, dict[str, dict[str, float | int]]] = {seed: {} for seed in seeds}
    for second in seconds:
        pair_name = f"{first}->{second}"
        observed = cochleagram(stimulus({"first": first, "second": second}))
        clockwise = sh.steps_clockwise(first, second)
        posteriors: dict[int, dict[str, float]] = {seed: {} for seed in seeds}
        shifts: dict[str, float] = {}
        for seed in seeds:
            numbers[seed][pair_name] = {}
        for label, scene, start, names in pair_hypotheses(
            first, second, reading, model, whistle_floor, octave, harmonic_only=octave != 0
        ):
            if only and not any(label.startswith(prefix) for prefix in only):
                continue
            n_params = sum(value.numel() for value in start.values())
            for index, seed in enumerate(seeds):
                begin = time.perf_counter()
                report = status(f"{first}->{second} {label} seed {seed}")
                generator = torch.Generator().manual_seed(seed)
                if index == 0:
                    result = fit(Hypothesis(label, scene, [start]), observed, model, inference, seed, report)
                    e, v = result.evidence, result.variational
                    shifts[label] = shift(result.fit.params, names)
                else:
                    # the same mode; only the sampling uses the seed (scene.evaluate's order)
                    log_joint = scene.log_joint(observed, cochleagram, sigma)
                    report(f"Laplace and importance sampling ({inference.samples} samples)")
                    e = log_evidence(
                        log_joint, result.fit.params, n_samples=inference.samples, generator=generator
                    )
                    v = variational_evidence(
                        log_joint,
                        result.fit.params,
                        steps=inference.variational_steps,
                        generator=generator,
                        report=report,
                    )
                assert v is not None, "the pairs are scored by their variational evidence"
                posteriors[seed][label] = score(replace(result, evidence=e, variational=v))
                row = numbers[seed][pair_name]
                row[f"{label}.structure"] = float(result.structure_log_prior)
                row[f"{label}.log_joint_at_mode"] = float(e.log_joint_at_mode)
                row[f"{label}.laplace"] = float(e.laplace)
                row[f"{label}.floored_eigenvalues"] = int(e.floored_eigenvalues)
                row[f"{label}.elbo"] = float(v.elbo)
                row[f"{label}.vi_importance"] = float(v.importance)
                row[f"{label}.vi_effective_sample_size"] = float(v.effective_sample_size)
                row[f"{label}.shift_erb"] = float(shifts[label])
                print(
                    f"{first:5d}  {second:6d}  {clockwise:15d}  {label:34s}  {n_params:5d}"
                    f"  {result.structure_log_prior:7.2f}  {e.log_joint_at_mode:9.1f}  {e.laplace:9.1f}"
                    f"  {v.elbo:9.1f}  {v.importance:9.1f}  {v.effective_sample_size:5.0f}"
                    f"  {shifts[label]:+8.3f}  {time.perf_counter() - begin:7.1f}",
                    file=outs[seed],
                    flush=True,
                )
        for seed in seeds:
            if posteriors[seed]:
                top = max(posteriors[seed].values())
                up = p_up(posteriors[seed], shifts)
                numbers[seed][pair_name]["p_up"] = up
                text = ", ".join(f"{label} {value - top:.1f}" for label, value in posteriors[seed].items())
                print(f"{first}->{second}: relative to the best: {text}", file=outs[seed], flush=True)
                print(
                    f"{first}->{second}: steps clockwise {clockwise}, P(up) {up:.3f}",
                    file=outs[seed],
                    flush=True,
                )
    return numbers


# reference test 6 (model-testing G2), as P12 ran it (P09's last section): every ordered pair of the
# 10 tones, harmonic hypotheses only, from the first tone's three readings (the 52-104 Hz
# component and an octave either side), each mode scored at seeds 0, 1 and 2
SEEDS = (0, 1, 2)
CONDITIONS: tuple[dict[str, Any], ...] = tuple(
    {"first": first, "second": second, "octave": octave}
    for first in range(1, sh.STEPS_PER_OCTAVE + 1)
    for second in range(1, sh.STEPS_PER_OCTAVE + 1)
    if second != first
    for octave in (-1, 0, 1)
)


def job_name(condition: dict[str, Any], seed: int) -> str:
    seeds = condition.get("seeds")
    tail = "-seeds" + "-".join(map(str, seeds)) if seeds else ""
    return f"{condition['first']}-{condition['second']}-octave{condition['octave']}{tail}"


def run_job(recipe: Recipe, job: Job, out: IO[str]) -> dict[str, float | int]:
    """Both harmonic hypotheses of one pair from one reading, scored at each of ``SEEDS``: each
    seed's block in turn, in the format of a single run."""
    inference = recipe.inference
    assert isinstance(inference, Inference)
    c = job.condition
    buffers = {seed: io.StringIO() for seed in c.get("seeds", SEEDS)}
    streams: dict[int, IO[str]] = dict(buffers)
    numbers = run(
        c["first"], [c["second"]], recipe.model, inference, streams, octave=c["octave"], only=["harmonic"]
    )
    for buffer in buffers.values():
        out.write(buffer.getvalue())
    return {
        f"s{seed}.{quantity}": value
        for seed, by_pair in numbers.items()
        for values in by_pair.values()
        for quantity, value in values.items()
    }


# Shepard (1964) Fig. 3, Group I listeners: fraction "2nd tone judged higher" at 1 to 9 steps
# clockwise (read by eye; as tools/relative_pitch/pair_summary.py)
GROUP_I = (1.00, 1.00, 0.89, 0.75, 0.53, 0.25, 0.09, 0.02, 0.02)
CERTAIN = 0.0005  # P(up) this close to 0 or 1 prints as 0.000 or 1.000: "exactly 0 or 1"
TEST = ReferenceTest(
    number=6,
    name="Shepard pairs",
    reference="Shepard (1964), Group I listeners",
    rule="P(up) at 5 steps within 0.1 of listeners' 0.53, and at most half of the 90 pairs with "
    "P(up) exactly 0 or 1",
    reading="P(up) per pair is the posterior mass of the hypotheses fitted upward, over the "
    "three readings, each hypothesis's evidence pooled over seeds (log of the mean of exp); "
    "P(up) at 5 steps is the mean over the 10 pairs 5 steps apart; exactly 0 or 1 means within "
    f"{CERTAIN:g} of it (it prints as 0.000 or 1.000).",
)


def by_pair(recipe: Recipe, outputs: dict[str, dict[str, float | int]]) -> dict[tuple[int, int], float]:
    """P(up) of each pair (first, second) whose readings were all run, from stored ``outputs`` (by
    job name): the posterior mass of the hypotheses fitted upward, over the first tone's
    readings, each hypothesis's log posterior pooled over seeds (log of the mean of exp)."""
    readings: dict[tuple[int, int], int] = {}
    pooled: dict[tuple[int, int], dict[str, list[float]]] = {}
    shifts: dict[tuple[int, int], dict[str, float]] = {}
    for job in recipe.jobs():
        if job.name not in outputs:
            continue
        c, v = job.condition, outputs[job.name]
        pair = (c["first"], c["second"])
        readings[pair] = readings.get(pair, 0) + 1
        for seed in c.get("seeds", SEEDS):
            prefix = f"s{seed}."
            own = {name[len(prefix) :]: value for name, value in v.items() if name.startswith(prefix)}
            for label in names_of(own):
                pooled.setdefault(pair, {}).setdefault(label, []).append(log_posterior(own, label))
                shifts.setdefault(pair, {})[label] = float(own[f"{label}.shift_erb"])
    wanted = len({c["octave"] for c in recipe.conditions})
    out: dict[tuple[int, int], float] = {}
    for pair, count in readings.items():
        if count < wanted or pair not in pooled:
            continue
        evidence = {label: log_mean_exp(found) for label, found in pooled[pair].items()}
        out[pair] = p_up(evidence, shifts[pair])
    return out


def analyze(recipe: Recipe, outputs: dict[str, dict[str, float | int]]) -> Analysis:
    """P(up) per number of steps clockwise beside Shepard's Group I, and reference test 6."""
    ups = by_pair(recipe, outputs)
    by_steps: dict[int, list[float]] = {}
    for (first, second), value in ups.items():
        by_steps.setdefault(sh.steps_clockwise(first, second), []).append(value)
    certain = [pair for pair, value in ups.items() if value < CERTAIN or value > 1 - CERTAIN]
    rows = [
        [
            steps,
            len(by_steps.get(steps, [])),
            f"{mean(by_steps[steps]):.2f}" if steps in by_steps else "",
            f"{GROUP_I[steps - 1]:.2f}",
            sum(1 for pair in certain if sh.steps_clockwise(*pair) == steps),
        ]
        for steps in range(1, sh.STEPS_PER_OCTAVE)
    ]
    text = table(["Steps clockwise", "Pairs", "P(up), mean", "Shepard Group I", "Pairs at 0 or 1"], rows)
    notes = (
        "P(up): posterior mass of the harmonic hypotheses whose fitted shift is upward, from the "
        "first tone's three readings, each hypothesis's variational evidence plus structure prior "
        "pooled over seeds.",
    )
    pairs = sh.STEPS_PER_OCTAVE * (sh.STEPS_PER_OCTAVE - 1)
    if len(ups) < pairs:
        verdict = Verdict(TEST, None, f"{len(ups)} of {pairs} pairs complete")
    else:
        at_five = mean(by_steps[5])
        verdict = Verdict(
            TEST,
            abs(at_five - GROUP_I[4]) <= 0.1 and len(certain) <= pairs / 2,
            f"P(up) at 5 steps {at_five:.2f} against {GROUP_I[4]:.2f} (needs within 0.1); "
            f"{len(certain)} of {pairs} pairs at 0 or 1 (needs at most {pairs // 2}).",
        )
    conclusions = []
    for (first, second), value in sorted(ups.items()):
        # P(up) is a posterior probability; the log odds of up over down that it comes from
        # is how far it is from 0.5
        clipped = min(max(value, 1e-300), 1 - 1e-16)
        margin = min(abs(math.log(clipped / (1 - clipped))), MARGIN_LIMIT)
        conclusions.append(
            Conclusion(
                f"pair {first} to {second}: P(up) side of 0.5", "up" if value > 0.5 else "down", margin
            )
        )
    return Analysis(
        text,
        notes,
        (verdict,),
        with_verdicts(
            conclusions,
            (verdict,),
            lambda c: (
                c.name.startswith("pair ")
                and sh.steps_clockwise(*map(int, c.name.split(":")[0].split()[1::2])) == 5
            ),
        ),
    )


P12 = Recipe(
    id="P12",
    title="Shepard pairs, harmonic readings at three octaves, seeds 0 to 2, on the default model",
    conditions=CONDITIONS,
    model=Model.default(),
    inference=Inference(steps=15000, tolerance=0.5, samples=128, variational_steps=2000),
    seeds=(0,),
    run_job=run_job,
    job_name=job_name,
    quick_conditions=({"first": 1, "second": 6, "octave": 0, "seeds": (0, 1)},),
    tests=(TEST,),
    analyze=analyze,
)

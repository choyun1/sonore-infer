"""How the model hears one Shepard tone: experiments P01 and P02 (docs/design/relative-pitch.md), and
recipe P01.

For each tone, these hypotheses (relative-pitch.md, P4), each fitted from a start built
from the stimulus and scored by its variational evidence:

- ``harmonic@F``: one harmonic source with f0 started at component F [Hz],
  one reading per component from ``lowest`` to ``highest`` Hz. It has
  every harmonic up to 5 kHz; the stimulus's components start at their own
  levels and the harmonics it lacks 30 dB below the loudest (as in
  ``tools/bass/compare_two_notes.py``).
- ``whistles``: one whistle per component at or above ``whistle_floor`` dB
  and inside the frequency prior.
- ``harmonic@F+whistle@G`` (with ``mixed``): the harmonic reading at F plus
  a whistle at the component an octave below it, G = F/2, the structure the
  scene search found best on the octave tone 1 (``results/P01-shepard-one-tone.md``).
- ``chord×K`` (with ``chord``): K harmonic sources, one at each of the K
  lowest readings, K being the components per octave, so each source takes
  one octave-spaced series of components. With minor-third spacing, four
  Shepard-like tones a minor third apart: the chord listeners hear [Shepard §V].

In Table A.2 the f0 and whistle-frequency prior is uniform on 3 to 33.19 ERB
number, from 87.5 Hz, so no hypothesis can explain components below 87.5 Hz
(Shepard's tones have components down to 4.9 Hz; those from 20 Hz reach the
cochleagram). Readings start at the lowest component above the floor.
The model's ``frequency_floor_hz`` sets it (30 Hz by default since Cho's choice of 2026-11-06,
relative-pitch-prior.md §4;
None for Table A.2's, as P01 and P02 ran), and
the model's ``sparse_spectrum`` lets each harmonic be absent (design relative-pitch-prior
P10 to P12). With a sparse spectrum the
start puts the Gaussian-process spectrum through the stimulus's levels,
interpolated in ERB number between components (held flat beyond them), and
starts the offsets at 0 dB for harmonics the stimulus has and at
``ABSENT_OFFSET_DB`` for the others, with the presence probability at the
fraction present. A second start has every harmonic present, as without a
sparse spectrum (its 30 dB-down harmonics lie between the two parts of the
offset prior, so a fit from one start rarely reaches the other's mode).
The two modes differ in which harmonics are present, so each start's mode
gets its own evidence estimate, printed as ``label [start k]``, and the
hypothesis's evidence is their log-sum-exp (the modes are taken as
separate; if both starts reach the same mode this overcounts by at most
log 2). ``start_index`` fits one start only.

Prints one line per fit and, per tone, the log posterior of each hypothesis
relative to the best (0 is the best).

The recipe's steps (design model-library K11): :func:`stimulus`, :func:`hypotheses` (one
:class:`~sonore_infer.recipes.steps.Hypothesis` per start), :func:`fit` and :func:`compare`.
``tools/relative_pitch/one_tone.py`` is its command line.
"""

from __future__ import annotations

import math
import re
import sys
import time
from collections.abc import Callable, Sequence
from typing import IO, Any

import numpy as np
import torch

from sonore_infer.erb import erb_to_freq, freq_to_erb_float
from sonore_infer.model import Model
from sonore_infer.priors import ABSENT_OFFSET_DB, F0_TRAJECTORY
from sonore_infer.recipes import Analysis, Inference, Job, Recipe, ReferenceTest, Verdict
from sonore_infer.recipes.readout import hypotheses as names_of
from sonore_infer.recipes.readout import log_posterior, sign, signed, table, winner, with_verdicts
from sonore_infer.recipes.steps import Hypothesis
from sonore_infer.scene import Scene, SceneResult, SceneTiming, evaluate
from sonore_infer.stimuli import shepard as sh

TOTAL = sh.DURATION + 2 * sh.PADDING
TIMING = SceneTiming(fs=sh.FS, total_duration=TOTAL, ramp=sh.RAMP)
ABSENT_DB = 30.0
# the f0 and whistle-frequency prior is uniform on 3 to 33.19 ERB number:
# 87.5 Hz to 8.0 kHz; nothing in the model has a fundamental below 87.5 Hz
PRIOR_LOW_HZ = float(erb_to_freq(F0_TRAJECTORY.mean_range[0]))
DTYPE = torch.float64


def harmonic_starts(source: Any, f0: float, freqs: Any, levels: Any) -> list[dict]:
    """Starts for a harmonic source at ``f0``: one, or with a sparse spectrum two (see above)."""
    if not source.sparse_spectrum:
        return [harmonic_start(source, f0, freqs, levels)]
    return [harmonic_start(source, f0, freqs, levels), harmonic_start(source, f0, freqs, levels, dense=True)]


def harmonic_start(source: Any, f0: float, freqs: Any, levels: Any, dense: bool = False) -> dict:
    """A harmonic source at ``f0`` whose harmonics take the stimulus's levels where it has a component;
    with ``dense``, a sparse source starts with every harmonic present."""
    found: list[Any] = []
    for n in range(1, source.n_harmonics + 1):
        match = abs(freqs - n * f0) < 0.01
        found.append(float(levels[match][0]) if match.any() else None)
    loudest = max(level for level in found if level is not None)
    present = [n for n, level in enumerate(found) if level is not None]
    if source.sparse_spectrum and not dense:
        # the GP spectrum through the present harmonics, interpolated in ERB number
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
        extra = {"presence_logit": 2.0} if source.sparse_spectrum else {}
    return source.initial(
        TIMING,
        f0=f0,
        level_db=loudest,
        onset=sh.PADDING,
        duration=sh.DURATION,
        spectrum_db=spectrum,
        dtype=DTYPE,
        **extra,
    )


def whistle_start(whistle: Any, f: float, level: float) -> dict:
    return whistle.initial(
        TIMING, freq=float(f), level_db=float(level), onset=sh.PADDING, duration=sh.DURATION, dtype=DTYPE
    )


def tone_hypotheses(
    step: int,
    components_per_octave: int,
    lowest: float,
    highest: float,
    whistle_floor: float,
    model: Model,
    mixed: bool,
    chord: bool,
) -> list[tuple[str, Scene, list[dict]]]:
    """(label, scene, starts) for every hypothesis fitted to this tone, with the sources of
    ``model`` (a ``Model``); components below ``whistle_floor`` [dB] get no whistle."""
    floor = model.harmonic.frequency_floor_hz
    freqs, levels = sh.components(step, components_per_octave=components_per_octave)
    out = []
    readings = freqs[(freqs >= lowest) & (freqs <= highest)]
    for f0 in readings:
        source = model.harmonic_source("h0", int(sh.F_MAX // f0))
        out.append(
            (f"harmonic@{f0:.1f}", Scene((source,), TIMING), harmonic_starts(source, f0, freqs, levels))
        )
    if mixed:
        for f0 in readings:
            below = abs(freqs - f0 / 2) < 0.01
            if not below.any() or f0 / 2 < (floor or PRIOR_LOW_HZ):
                continue
            source = model.harmonic_source("h0", int(sh.F_MAX // f0))
            whistle = model.whistle_source("w0")
            whistle_params = whistle_start(whistle, freqs[below][0], levels[below][0])
            starts = [start | whistle_params for start in harmonic_starts(source, f0, freqs, levels)]
            label = f"harmonic@{f0:.1f}+whistle@{f0 / 2:.1f}"
            out.append((label, Scene((source, whistle), TIMING), starts))
    if chord and len(readings) >= components_per_octave:
        sources, starts = [], [{}, {}] if model.harmonic.sparse_spectrum else [{}]
        for index, f0 in enumerate(readings[:components_per_octave]):
            source = model.harmonic_source(f"h{index}", int(sh.F_MAX // f0))
            sources.append(source)
            for start, part in zip(starts, harmonic_starts(source, f0, freqs, levels), strict=True):
                start |= part
        label = f"chord×{components_per_octave}@" + "/".join(
            f"{f:.1f}" for f in readings[:components_per_octave]
        )
        out.append((label, Scene(tuple(sources), TIMING), starts))
    keep = (freqs >= (floor or PRIOR_LOW_HZ)) & (levels >= whistle_floor)
    whistles = [model.whistle_source(f"w{index}") for index in range(int(keep.sum()))]
    start = {}
    for whistle, f, level in zip(whistles, freqs[keep], levels[keep], strict=True):
        start |= whistle_start(whistle, f, level)
    out.append((f"whistles×{len(whistles)}", Scene(tuple(whistles), TIMING), [start]))
    return out


Condition = dict[str, Any]


def per_octave(condition: Condition) -> int:
    """Components per octave: 4 with ``minor_third`` in the condition, else 1."""
    return 4 if condition.get("minor_third") else 1


def stimulus(condition: Condition) -> torch.Tensor:
    """The waveform of one condition: Shepard tone ``step`` (1 to 10), octave-spaced or, with
    ``minor_third``, minor-third-spaced components."""
    sound = sh.single_tone(condition["step"], components_per_octave=per_octave(condition))
    return torch.tensor(sound.data[:, 0], dtype=DTYPE)


def hypotheses(condition: Condition, model: Model | None = None) -> list[Hypothesis]:
    """Every hypothesis fitted to one condition, with the sources of ``model`` (default: the
    default model). A condition may set ``lowest`` and ``highest`` [Hz] (the readings tried;
    ``lowest`` defaults to the model's frequency floor), ``whistle_floor`` [dB], ``mixed`` and
    ``chord`` (see above). A hypothesis with two starts (sparse spectra) becomes two, named
    ``label [start k]``; :func:`compare` adds their evidence back together."""
    model = model if model is not None else Model.default()
    floor = model.harmonic.frequency_floor_hz
    out = []
    for label, scene, starts in tone_hypotheses(
        condition["step"],
        per_octave(condition),
        condition.get("lowest", floor or PRIOR_LOW_HZ),
        condition.get("highest", 1300.0),
        condition.get("whistle_floor", 30.0),
        model,
        condition.get("mixed", False),
        condition.get("chord", False),
    ):
        for index, start in enumerate(starts):
            name = f"{label} [start {index + 1}]" if len(starts) > 1 else label
            out.append(Hypothesis(name, scene, [start]))
    return out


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
        report=report,
        sigma=model.likelihood_sd(cochleagram),
    )
    return result


def label_of(name: str) -> str:
    """The hypothesis a fit belongs to: its name without `` [start k]``."""
    return re.sub(r" \[start \d+\]$", "", name)


def posteriors(results: dict[str, SceneResult], estimate: str | None = None) -> dict[str, float]:
    """The log posterior of each hypothesis: its fits' evidence by ``estimate`` (laplace,
    importance, elbo, or variational; default variational where it was run, else Laplace) plus
    the structure prior, summed over starts (log-sum-exp)."""
    groups: dict[str, list[float]] = {}
    for name, result in results.items():
        chosen = estimate or ("variational" if result.variational else "laplace")
        groups.setdefault(label_of(name), []).append(getattr(result, f"log_posterior_{chosen}"))
    return {label: torch.logsumexp(torch.tensor(v, dtype=DTYPE), 0).item() for label, v in groups.items()}


def compare(results: dict[str, SceneResult], estimate: str = "variational") -> dict[str, float]:
    """The log posterior odds of each harmonic (or chord) hypothesis over the best whistle
    hypothesis; positive favors that reading over separate whistles."""
    found = posteriors(results, estimate)
    whistles = [value for label, value in found.items() if label.startswith("whistles")]
    if not whistles:
        return {}
    best = max(whistles)
    return {label: value - best for label, value in found.items() if not label.startswith("whistles")}


def status(prefix: str) -> Callable[[str], None]:
    return lambda message: print(f"status: {prefix}: {message}", file=sys.stderr, flush=True)


def run(
    steps_of_circle: Sequence[int],
    model: Model,
    inference: Inference,
    seed: int,
    out: IO[str] | None = None,
    minor_third: bool = False,
    lowest: float | None = None,
    highest: float = 1300.0,
    whistle_floor: float = 30.0,
    mixed: bool = False,
    chord: bool = False,
    only: Sequence[str] | None = None,
    exact: bool = False,
    list_only: bool = False,
    start_index: int | None = None,
) -> dict[int, dict[str, Any]]:
    """Fit every hypothesis to each tone and write the rows and each tone's log posteriors
    relative to the best to ``out`` (default standard output). Return the results by tone and
    fit (``label`` or ``label [start k]``)."""
    stream = sys.stdout if out is None else out

    def emit(*values: Any, flush: bool = False) -> None:
        print(*values, file=stream, flush=True)

    floor = model.harmonic.frequency_floor_hz
    every: dict[int, dict[str, Any]] = {}
    results: dict[str, Any]
    components = 4 if minor_third else 1
    lowest = lowest if lowest is not None else (floor or PRIOR_LOW_HZ)
    cochleagram: Any = model.observation()
    emit(
        f"Shepard tones, {'minor-third' if minor_third else 'octave'} spacing; up to {inference.steps} "
        f"Adam steps, stop at a rise under {inference.tolerance} over 1000; "
        f"{inference.variational_steps} variational "
        f"steps, {inference.samples} samples, seed {seed}; fft-bass-gain cochleagram, sigma 10 dB; "
        f"floor {floor or PRIOR_LOW_HZ:.1f} Hz, "
        f"{'sparse' if model.harmonic.sparse_spectrum else 'GP'} spectrum"
    )
    emit(
        "step  hypothesis  n_params  structure  log_joint_at_mode  laplace"
        "  elbo  vi_importance  vi_ess  seconds"
    )
    for step in steps_of_circle:
        observed = cochleagram(stimulus({"step": step, "minor_third": minor_third}))
        every[step] = results = {}
        for label, scene, starts in tone_hypotheses(
            step,
            components,
            lowest,
            highest,
            whistle_floor,
            model,
            mixed,
            chord,
        ):
            if only and not any(label == prefix if exact else label.startswith(prefix) for prefix in only):
                continue
            if list_only:
                emit(f"{step} {label}")
                continue
            if start_index and len(starts) > 1:
                starts = [starts[start_index - 1]]
            for index, start in enumerate(starts):
                begin = time.perf_counter()
                name = f"{label} [start {index + 1}]" if len(starts) > 1 else label
                result = fit(
                    Hypothesis(name, scene, [start]),
                    observed,
                    model,
                    inference,
                    seed,
                    report=status(f"step {step} {label} start {index + 1}"),
                )
                e, v = result.evidence, result.variational
                n_params = sum(value.numel() for value in start.values())
                emit(
                    f"{step:4d}  {name:34s}  {n_params:5d}  {result.structure_log_prior:7.2f}"
                    f"  {e.log_joint_at_mode:9.1f}  {e.laplace:9.1f}"
                    + (f"  {v.elbo:9.1f}  {v.importance:9.1f}  {v.effective_sample_size:5.0f}" if v else "")
                    + f"  {time.perf_counter() - begin:7.1f}",
                    flush=True,
                )
                results[name] = result
        found = posteriors(results)
        if found:
            best = max(found.values())
            text = ", ".join(f"{label} {value - best:.1f}" for label, value in found.items())
            emit(f"step {step}: log posterior relative to the best: {text}", flush=True)
    return every


def values(results: dict[str, Any]) -> dict[str, float | int]:
    """Every number of one tone's fits, at full precision, named ``<fit>.<quantity>`` (no run
    times)."""
    out: dict[str, float | int] = {}
    for name, result in results.items():
        e, v = result.evidence, result.variational
        out[f"{name}.structure"] = float(result.structure_log_prior)
        out[f"{name}.log_joint_at_mode"] = float(e.log_joint_at_mode)
        out[f"{name}.laplace"] = float(e.laplace)
        out[f"{name}.floored_eigenvalues"] = int(e.floored_eigenvalues)
        if v:
            out[f"{name}.elbo"] = float(v.elbo)
            out[f"{name}.vi_importance"] = float(v.importance)
            out[f"{name}.vi_effective_sample_size"] = float(v.effective_sample_size)
    return out


# reference test 8 (model-testing G2): each of the 10 octave-spaced Shepard tones, the harmonic
# readings and the whistles (decision P4)
CONDITIONS: tuple[dict[str, Any], ...] = tuple({"step": step} for step in range(1, 11))


def job_name(condition: dict[str, Any], seed: int) -> str:
    highest = condition.get("highest")
    return f"tone{condition['step']}" + (f"-to{highest:g}Hz" if highest else "") + f"-seed{seed}"


def run_job(recipe: Recipe, job: Job, out: IO[str]) -> dict[str, float | int]:
    inference = recipe.inference
    assert isinstance(inference, Inference)
    step = job.condition["step"]
    every = run([step], recipe.model, inference, job.seed, out, highest=job.condition.get("highest", 1300.0))
    return values(every[step])


TEST = ReferenceTest(
    number=8,
    name="one Shepard tone",
    reference="Shepard (1964) §I: heard as one tone",
    rule="One harmonic source preferred over separate whistles",
    reading="At every one of the 10 tones, the best harmonic reading has a higher log posterior "
    "than the best whistle hypothesis.",
)


def by_tone(recipe: Recipe, outputs: dict[str, dict[str, float | int]]) -> dict[int, tuple[str, str, float]]:
    """For each tone run, from stored ``outputs`` (by job name): its best harmonic reading, its
    best whistle hypothesis, and the log odds of the first over the second (variational
    importance estimate plus structure prior; positive favors one harmonic source)."""
    out: dict[int, tuple[str, str, float]] = {}
    for job in recipe.jobs():
        if job.name not in outputs:
            continue
        v, step = outputs[job.name], job.condition["step"]
        found = {h: log_posterior(v, h) for h in names_of(v)}
        harmonic = {h: x for h, x in found.items() if h.startswith("harmonic")}
        whistles = {h: x for h, x in found.items() if h.startswith("whistles")}
        if not harmonic or not whistles:
            continue
        best = max(harmonic, key=lambda h: harmonic[h])
        loud = max(whistles, key=lambda h: whistles[h])
        out[step] = (best, loud, harmonic[best] - whistles[loud])
    return out


def analyze(recipe: Recipe, outputs: dict[str, dict[str, float | int]]) -> Analysis:
    """Each tone's best harmonic reading and its log odds over the best whistle hypothesis, and
    reference test 8."""
    found = by_tone(recipe, outputs)
    margins = {step: margin for step, (_, _, margin) in found.items()}
    rows = [[step, best, loud, signed(margin)] for step, (best, loud, margin) in found.items()]
    text = table(["Tone", "Best harmonic reading", "Best whistles", "Harmonic over whistles"], rows)
    notes = (
        "Log odds of the best harmonic reading over the best whistle hypothesis (variational "
        "importance estimate plus structure prior; positive favors one harmonic source).",
    )
    steps = sorted({c["step"] for c in recipe.conditions})
    if len(margins) < len(steps) or len(steps) < sh.STEPS_PER_OCTAVE:
        verdict = Verdict(TEST, None, f"{len(margins)} of {sh.STEPS_PER_OCTAVE} tones run")
    else:
        lost = [step for step, margin in sorted(margins.items()) if margin <= 0]
        verdict = Verdict(
            TEST,
            not lost,
            f"Whistles win at {len(lost)} of {len(margins)} tones"
            + (f" (tones {', '.join(map(str, lost))})." if lost else "."),
        )
    conclusions = [
        c
        for step, margin in sorted(margins.items())
        for c in sign(f"tone {step}: harmonic over whistles", margin)
    ]
    for job in recipe.jobs():
        if job.name in outputs:
            v = outputs[job.name]
            harmonic = {h: log_posterior(v, h) for h in names_of(v) if h.startswith("harmonic")}
            conclusions += winner(f"tone {job.condition['step']}: best harmonic reading", harmonic)
    return Analysis(
        text,
        notes,
        (verdict,),
        with_verdicts(conclusions, (verdict,), lambda c: c.name.endswith("harmonic over whistles")),
    )


P01 = Recipe(
    id="P01",
    title="One Shepard tone at each of the 10 steps, on the default model",
    conditions=CONDITIONS,
    model=Model.default(),
    inference=Inference(steps=15000, tolerance=0.5, samples=128, variational_steps=2000),
    seeds=(0,),
    run_job=run_job,
    job_name=job_name,
    quick_conditions=({"step": 1, "highest": 50.0},),
    tests=(TEST,),
    analyze=analyze,
)

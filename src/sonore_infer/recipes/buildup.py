"""Buildup of streaming online (docs/design/online.md, step 2), and recipe O01.

The stimulus is App. C.11's: ``triplets`` ABA triplets, A at 500 Hz, B ``semitones`` higher,
after 50 ms of silence (``LEAD``). Both hypotheses of the paper are run online, each in one
pass with :func:`sonore_infer.online.run_online`:

- ``one``: one whistle source with every tone as its events;
- ``two``: one whistle source with the A tones and one with the B tones (born with the first B
  tone, design O7).

:func:`run` prints one line per evidence window and hypothesis, then, at the end of each
triplet, the log odds of two streams over one from the online run and, with ``batch_steps``,
from the batch method on the same prefix (O5 (A)): Adam from the tones, then Laplace.
``batch@online`` is the batch Laplace estimate at the online run's mode.
The recipe's steps (design model-library K11): :func:`stimulus`, :func:`hypotheses`, :func:`fit`
(one hypothesis run online, its step at each window end) and :func:`compare` (the log odds of
two streams over one at each evidence time). ``tools/online/online_buildup.py`` is its command
line.
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable, Sequence
from typing import IO, Any

import torch

from sonore_infer.fit import fit as batch_fit
from sonore_infer.model import Model
from sonore_infer.online import OnlineStep, Tone, WhistleSpec, batch_laplace, prefix_scene, run_online
from sonore_infer.recipes import Analysis, Job, Online, Recipe, ReferenceTest, Verdict
from sonore_infer.recipes.readout import sign, signed, table, with_verdicts
from sonore_infer.recipes.steps import OnlineHypothesis, online_likelihood_sd
from sonore_infer.stimuli import buildup as bu

DTYPE = torch.float64
LEAD = 0.05


def whistle_specs(semitones: float, triplets: int) -> dict[str, tuple[WhistleSpec, ...]]:
    """The whistle specs of ``one`` and ``two`` for the stimulus of ``triplets`` triplets."""
    freqs = bu.tone_freqs(semitones)
    onsets = bu.tone_onsets(triplets, LEAD)
    tones = [(Tone(onset, bu.TONE_DURATION, freqs[kind], bu.TONE_LEVEL_DB), kind) for onset, kind in onsets]
    return {
        "one": (WhistleSpec("w0", tuple(tone for tone, _ in tones)),),
        "two": (
            WhistleSpec("w0", tuple(tone for tone, kind in tones if kind == "A")),
            WhistleSpec("w1", tuple(tone for tone, kind in tones if kind == "B")),
        ),
    }


Condition = dict[str, Any]


def stimulus(condition: Condition) -> torch.Tensor:
    """The waveform of one condition: ``triplets`` ABA triplets, B ``semitones`` above A."""
    sound = bu.buildup_stimulus(condition["triplets"], condition["semitones"], lead=LEAD)
    return torch.tensor(sound.data[:, 0], dtype=DTYPE)


def hypotheses(condition: Condition, model: Model | None = None) -> list[OnlineHypothesis]:
    """``one`` and ``two`` streams for one condition (``model`` is unused here: :func:`fit`
    builds the whistles with it)."""
    specs = whistle_specs(condition["semitones"], condition["triplets"])
    return [OnlineHypothesis(name, sources) for name, sources in specs.items()]


def schedule(condition: Condition, online: Online) -> tuple[list[float], list[float], list[float] | None]:
    """The times [s] of a condition's run: each triplet's end, the window ends (multiples of the
    window plus each triplet's end) and the evidence times (every ``evidence_every`` s plus each
    triplet's end; None to take the evidence at every window)."""
    triplets = condition["triplets"]
    checkpoints = [round(bu.duration(n, LEAD), 9) for n in range(1, triplets + 1)]
    total = bu.duration(triplets, LEAD)
    grid = [round((k + 1) * online.window, 9) for k in range(int(total / online.window + 1e-9))]
    ends = sorted(set(grid) | set(checkpoints))
    evidence_ends = None
    if online.evidence_every:
        n_evidence = int(total / online.evidence_every + 1e-9)
        every = [round((k + 1) * online.evidence_every, 9) for k in range(n_evidence)]
        evidence_ends = sorted(set(every) | set(checkpoints))
    return checkpoints, ends, evidence_ends


def fit(
    hypothesis: OnlineHypothesis,
    waveform: torch.Tensor,
    model: Model,
    online: Online,
    condition: Condition,
    lag: float | None = None,
    report: Callable[[OnlineStep], None] | None = None,
) -> dict[float, OnlineStep]:
    """One hypothesis run online over ``waveform`` (the condition's :func:`stimulus`) with
    ``online``'s budget, at ``lag`` (default ``online.lag``), with ``model``'s ear, likelihood SD,
    and whistles. Returns its step at each window end [s]; the evidence is taken at the
    condition's evidence times."""
    _, ends, evidence_ends = schedule(condition, online)
    cochleagram: Any = model.observation()
    sigma = online_likelihood_sd(model, cochleagram)
    return {
        round(step.window.end, 9): step
        for step in run_online(
            waveform,
            hypothesis.sources,
            cochleagram,
            fs=bu.FS,
            ramp=bu.RAMP,
            window=online.window,
            lag=online.lag if lag is None else lag,
            steps=online.steps,
            patience=online.patience,
            tolerance=online.tolerance,
            heard=online.heard,
            sigma=sigma,
            whistle=model.whistle_source,
            ends=ends,
            evidence_ends=evidence_ends,
            summarize_past=online.summarize_past,
            report=report,
        )
    }


def compare(results: dict[str, dict[float, OnlineStep]]) -> dict[float, float]:
    """The log posterior odds of ``two`` streams over one at each window end [s] of both runs;
    positive favors two streams. The evidence is updated only at the evidence times (each
    triplet's end among them), so between them the odds carry the last value."""
    one, two = results["one"], results["two"]
    return {end: two[end].log_posterior - one[end].log_posterior for end in two if end in one}


def run(
    semitones: float,
    triplets: int,
    model: Model,
    online: Online,
    lags: Sequence[float] = (1.0,),
    out: IO[str] | None = None,
    batch_steps: int = 0,
    batch_patience: int | None = None,
    device: str = "cpu",
) -> dict[float, dict[str, dict[float, Any]]]:
    """Run both hypotheses online at each lag and write the windows and the log odds at each
    triplet's end to ``out`` (default standard output). Return each run's steps, by lag,
    hypothesis, and window end. ``model`` gives the observation, the likelihood SD, and the
    whistles, online and in the batch fits."""
    stream = sys.stdout if out is None else out

    def emit(*values: Any, flush: bool = False) -> None:
        print(*values, file=stream, flush=True)

    all_runs: dict[float, dict[str, dict[float, Any]]] = {}
    torch.set_default_device(device)
    started = time.perf_counter()
    cochleagram: Any = model.observation()
    sigma = online_likelihood_sd(model, cochleagram)
    condition = {"semitones": semitones, "triplets": triplets}
    waveform = stimulus(condition)
    specs = whistle_specs(semitones, triplets)
    checkpoints, ends, evidence_ends = schedule(condition, online)
    emit(
        f"{semitones:g} st, {triplets} triplets, window {1000 * online.window:g} ms, "
        f"{online.steps} Adam steps per window"
        + (f", evidence every {online.evidence_every:g} s and at each triplet's end" if evidence_ends else "")
        + (", past summarized" if online.summarize_past else "")
        + f", fft-bass-gain cochleagram, all timing inferred, {device}"
    )

    batch: dict[tuple[int, str], float] = {}
    if batch_steps:
        emit("batch: triplets  hypothesis  laplace  structure  log_joint  seconds  steps")
        for n, end in enumerate(checkpoints, start=1):
            observed = cochleagram(waveform[: round(end * bu.FS)])
            for name, spec in specs.items():
                begin = time.perf_counter()
                scene, init = prefix_scene(spec, end, bu.FS, bu.RAMP, whistle=model.whistle_source)
                assert scene is not None
                result = batch_fit(
                    scene.render,
                    init,
                    observed,
                    cochleagram,
                    learning_rates=scene.learning_rates(),
                    steps=batch_steps,
                    sigma=sigma,
                    log_prior=scene.log_prior,
                    patience=batch_patience,
                )
                state = batch_laplace(scene, result.params, observed, cochleagram, sigma)
                batch[n, name] = state.value + scene.structure_log_prior()
                emit(
                    f"batch: {n}  {name}  {state.value:10.2f}  {scene.structure_log_prior():6.2f}"
                    f"  {state.peak:10.2f}  {time.perf_counter() - begin:6.1f}  {len(result.history) - 1}",
                    flush=True,
                )

    for lag in lags:
        emit(f"lag {lag:g} s")
        emit(
            "window: lag  hypothesis  end  n_free  term  total  structure  floored  log_joint  seconds  steps"
        )
        runs: dict[str, dict[float, Any]] = {}
        all_runs[lag] = runs
        for name, spec in specs.items():

            def report(step: Any, name: str = name, lag: float = lag) -> None:
                w = step.window
                emit(
                    f"window: {lag:g}  {name}  {w.end:.3f}  {w.n_free:4d}  {w.term:9.2f}"
                    f"  {w.total:10.2f}  {step.structure_log_prior:6.2f}  {w.floored:2d}"
                    f"  {w.log_joint:10.2f}  {w.seconds:6.2f}  {w.adam_steps}",
                    flush=True,
                )

            runs[name] = fit(OnlineHypothesis(name, spec), waveform, model, online, condition, lag, report)
        emit("odds: lag  triplets  online  batch@online  batch  (log odds two vs one)")
        for n, end in enumerate(checkpoints, start=1):
            observed = cochleagram(waveform[: round(end * bu.FS)])
            at_online: dict[str, float] = {}
            for name, spec in specs.items():
                scene, _ = prefix_scene(spec, end, bu.FS, bu.RAMP, whistle=model.whistle_source)
                assert scene is not None
                state = batch_laplace(scene, runs[name][end].params, observed, cochleagram, sigma)
                at_online[name] = state.value + scene.structure_log_prior()
            online_odds = runs["two"][end].log_posterior - runs["one"][end].log_posterior
            batch_odds = batch[n, "two"] - batch[n, "one"] if batch else math.nan
            emit(
                f"odds: {lag:g}  {n}  {online_odds:9.2f}  {at_online['two'] - at_online['one']:9.2f}"
                f"  {batch_odds:9.2f}",
                flush=True,
            )
    emit(f"wall {time.perf_counter() - started:.0f} s")
    return all_runs


def values(runs: dict[float, dict[str, dict[float, Any]]], triplets: int) -> dict[str, float | int]:
    """Every number of the runs at full precision: each hypothesis's log posterior, window
    term and log joint at each evidence time, named ``lag<lag>.<hypothesis>.<end>.<quantity>``,
    and the log odds at each triplet's end (no run times or step counts)."""
    out: dict[str, float | int] = {}
    for lag, by_name in runs.items():
        for name, steps in by_name.items():
            for end, step in steps.items():
                key = f"lag{lag:g}.{name}.{end:.3f}"
                out[f"{key}.log_posterior"] = float(step.log_posterior)
                out[f"{key}.term"] = float(step.window.term)
                out[f"{key}.log_joint"] = float(step.window.log_joint)
                out[f"{key}.floored"] = int(step.window.floored)
        for n in range(1, triplets + 1):
            end = round(bu.duration(n, LEAD), 9)
            odds = by_name["two"][end].log_posterior - by_name["one"][end].log_posterior
            out[f"lag{lag:g}.odds.{n}"] = float(odds)
    return out


def values_from_printed(text: str, triplets: int) -> dict[str, float | int]:
    """The numbers of :func:`values` rebuilt from the ``window:`` lines a job printed, for a job
    stopped before it wrote its ``# values:`` line (O01's 0 st job, stopped by hand while it
    computed the optional ``batch@online`` check). The printed lines round to two decimals, so
    the numbers are as precise as that. The log posterior is the printed total plus the
    structure prior, as :class:`sonore_infer.online.OnlineStep` adds them."""
    out: dict[str, float | int] = {}
    posterior: dict[tuple[str, str, float], float] = {}
    for line in text.splitlines():
        fields = line.split()
        if not line.startswith("window: ") or fields[2] == "hypothesis":
            continue
        lag, name, end = fields[1], fields[2], float(fields[3])
        term, total, structure = float(fields[5]), float(fields[6]), float(fields[7])
        key = f"lag{lag}.{name}.{end:.3f}"
        posterior[lag, name, end] = total + structure
        out[f"{key}.log_posterior"] = total + structure
        out[f"{key}.term"] = term
        out[f"{key}.log_joint"] = float(fields[9])
        out[f"{key}.floored"] = int(fields[8])
    for lag in sorted({lag for lag, _, _ in posterior}):
        for n in range(1, triplets + 1):
            end = round(bu.duration(n, LEAD), 9)
            out[f"lag{lag}.odds.{n}"] = posterior[lag, "two", end] - posterior[lag, "one", end]
    return out


# reference tests 3 and 5 (model-testing G2): buildup at 4 and 8 st over 6 triplets (O01), and
# identical tones (0 st) over 60 triplets, 30 s
CONDITIONS: tuple[dict[str, Any], ...] = (
    {"semitones": 4.0, "triplets": 6},
    {"semitones": 8.0, "triplets": 6},
    {"semitones": 0.0, "triplets": 60},
)


def job_name(condition: dict[str, Any], seed: int) -> str:
    return f"{condition['semitones']:g}st-{condition['triplets']}triplets-seed{seed}"


def run_job(recipe: Recipe, job: Job, out: IO[str]) -> dict[str, float | int]:
    c = job.condition
    online = recipe.inference
    assert isinstance(online, Online)
    runs = run(c["semitones"], c["triplets"], recipe.model, online, (online.lag,), out)
    return values(runs, c["triplets"])


BUILDUP = ReferenceTest(
    number=3,
    name="buildup",
    reference="Listeners in the paper's Fig. 8F",
    rule="Log odds rise over the first seconds at 4 and 8 st",
    reading="The log odds of two streams over one at the end of the sixth triplet (3 s) are "
    "higher than at the end of the first, at both 4 and 8 st.",
)
IDENTICAL = ReferenceTest(
    number=5,
    name="identical tones stay one stream",
    reference="Common sense, and Bendixen et al. (2010): a regular rhythm does not by itself "
    "split a sequence",
    rule="Log odds negative at 60 triplets (30 s)",
)


def analyze(recipe: Recipe, outputs: dict[str, dict[str, float | int]]) -> Analysis:
    """The log odds of two streams over one at the end of each triplet, and reference tests 3
    and 5."""
    online = recipe.inference
    assert isinstance(online, Online)
    curves: dict[float, list[float]] = {}
    for job in recipe.jobs():
        if job.name in outputs:
            c, v = job.condition, outputs[job.name]
            curves[c["semitones"]] = [
                float(v[f"lag{online.lag:g}.odds.{n}"]) for n in range(1, c["triplets"] + 1)
            ]
    shown = (1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60)
    rows = [
        [f"{st:g}"] + [signed(curve[n - 1]) if n <= len(curve) else "" for n in shown]
        for st, curve in sorted(curves.items())
    ]
    text = table(["Semitones"] + [f"{n}" for n in shown], rows)
    notes = (
        "Log odds of two streams over one at the end of each triplet (columns: triplet number; "
        "one triplet is 0.5 s), online, with the structure prior.",
    )
    if all(len(curves.get(st, [])) >= 6 for st in (4.0, 8.0)):
        rises = {st: curves[st][5] - curves[st][0] for st in (4.0, 8.0)}
        every = all(b > a for st in (4.0, 8.0) for a, b in zip(curves[st][:5], curves[st][1:6], strict=True))
        buildup = Verdict(
            BUILDUP,
            all(rise > 0 for rise in rises.values()),
            "From triplet 1 to 6: "
            + ", ".join(f"{st:g} st {rise:+.1f}" for st, rise in rises.items())
            + ("; they rise at every triplet." if every else "; not at every triplet."),
        )
    else:
        buildup = Verdict(BUILDUP, None, "the 4 and 8 st runs of 6 triplets are not both there")
    if len(curves.get(0.0, [])) >= 60:
        end = curves[0.0][59]
        identical = Verdict(IDENTICAL, end < 0, f"Log odds at 60 triplets {end:+.1f}.")
    else:
        identical = Verdict(IDENTICAL, None, "the 0 st run of 60 triplets is not there")
    conclusions = [
        c
        for st, curve in sorted(curves.items())
        for n in shown
        if n <= len(curve)
        for c in sign(f"{st:g} st, triplet {n}", curve[n - 1])
    ]
    for st in (4.0, 8.0):
        if len(curves.get(st, [])) >= 6:
            conclusions += sign(f"{st:g} st, rise from triplet 1 to 6", curves[st][5] - curves[st][0])
    # test 3 rests on the rises, test 5 on the log odds at 60 triplets
    found = with_verdicts(conclusions, (buildup,), lambda c: "rise" in c.name)
    found += with_verdicts(conclusions, (identical,), lambda c: c.name == "0 st, triplet 60")[-1:]
    return Analysis(text, notes, (buildup, identical), found)


O01 = Recipe(
    id="O01",
    title="Buildup online at 4 and 8 st, and identical tones over 60 triplets, on the default model",
    conditions=CONDITIONS,
    model=Model.default(),
    inference=Online(),
    seeds=(0,),
    run_job=run_job,
    job_name=job_name,
    quick_conditions=({"semitones": 8.0, "triplets": 1},),
    quick_inference=Online(steps=30, patience=None),
    tests=(BUILDUP, IDENTICAL),
    analyze=analyze,
)

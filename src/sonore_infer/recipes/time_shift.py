"""Itatani & Klump's (2014) time-shift task, online: a regular background, then a target (experiment N03), and
recipe N03.

Design other-species §9 (N9 to N12). The sound is ``triplets`` ABA-
triplets (``stimuli.time_shift``), A at ``a_freq``, B ``semitones``
higher, after 50 ms of silence; the last triplet is the target, its B tone
``delay_ms`` late (0 for a sham). Both of the paper's hypotheses are run
online, each in one pass, with :func:`sonore_infer.online.run_online` and
O02's defaults (as ``tools/online/online_buildup.py``):

- ``one``: one whistle source with every tone as its events;
- ``two``: one whistle source with the A tones and one with the B tones.

Each is started from the stimulus's own tones, as the paper's hypotheses
are. After the last window it prints:

- the log odds of two streams over one, from the online run;
- for each structure, the target B tone's fitted onset, where it would be
  on time (the fitted onset of the triplet's first A plus one 80 ms slot),
  and the task variable of N9: the drop in the rhythm prior's log density
  (``NormalGammaMarginal`` on the source's log rests) from the target B
  on time to the fitted one, with the source's fitted durations. The same
  drop at the stimulus's own onsets is printed beside it; the two agree
  if the fit finds the tones, which is what N11 checks;
- the drop mixed over the structures by their posterior (a weighted mean).

The recipe's steps (design model-library K11): :func:`stimulus`, :func:`hypotheses`, :func:`fit`
(one hypothesis run online, its step at each window end) and :func:`compare` (the log odds and
the task variable at the end). ``tools/other_species/time_shift_online.py`` is its command line.
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable, Sequence
from typing import IO, Any

import numpy as np
import torch

from sonore_infer.model import Model
from sonore_infer.online import OnlineStep, Tone, WhistleSpec, prefix_scene, run_online
from sonore_infer.priors import TIMING_NORMAL_GAMMA, NormalGamma, NormalGammaMarginal
from sonore_infer.recipes import Analysis, Conclusion, Job, Online, Recipe, ReferenceTest, Verdict
from sonore_infer.recipes.readout import shift_margin, sign, signed, table, with_verdicts
from sonore_infer.recipes.steps import OnlineHypothesis, online_likelihood_sd
from sonore_infer.stimuli import time_shift as ts

DTYPE = torch.float64
LEAD = 0.05


def whistle_specs(
    a_freq: float, semitones: float, triplets: int, delay: float
) -> dict[str, tuple[WhistleSpec, ...]]:
    """The paper's two hypotheses, started from the tones of the stimulus whose last triplet is the target."""
    freqs = {"A": a_freq, "B": a_freq * 2 ** (semitones / 12)}
    onsets = ts.time_shift_onsets(triplets, LEAD, triplets - 1, delay)
    tones = [(Tone(onset, ts.TONE_DURATION, freqs[kind], ts.TONE_LEVEL_DB), kind) for onset, kind in onsets]
    return {
        "one": (WhistleSpec("w0", tuple(tone for tone, _ in tones)),),
        "two": (
            WhistleSpec("w0", tuple(tone for tone, kind in tones if kind == "A")),
            WhistleSpec("w1", tuple(tone for tone, kind in tones if kind == "B")),
        ),
    }


def source_timing(params: Any, name: str) -> tuple[list[float], list[float]]:
    """A source's event onsets and durations [s] from its timing latents."""
    durations = params[f"{name}.log_duration"].reshape(-1).exp().tolist()
    rests = params[f"{name}.log_rest"].reshape(-1).exp().tolist()
    onsets = [params[f"{name}.onset"].item()]
    for duration, rest in zip(durations[:-1], rests, strict=True):
        onsets.append(onsets[-1] + duration + rest)
    return onsets, durations


def rhythm_log_prior(
    onsets: list[float], durations: list[float], prior: NormalGamma = TIMING_NORMAL_GAMMA
) -> float:
    """The rhythm prior's log density of a source's rests under the normal-gamma ``prior`` (the
    model's ``priors.event_timing``); -inf if its events would overlap."""
    rests = [onsets[j + 1] - onsets[j] - durations[j] for j in range(len(onsets) - 1)]
    if min(rests) <= 0:
        return -math.inf
    log_rests = torch.tensor(rests, dtype=DTYPE).log()
    return float(NormalGammaMarginal(len(rests), prior=prior).log_prob(log_rests))


def task_drop(
    params: Any, structure: str, target: int, prior: NormalGamma = TIMING_NORMAL_GAMMA
) -> tuple[float, float, float]:
    """(target B's fitted onset, its on-time onset, drop) for one structure; ``target`` counts from 0.

    The drop is the rhythm prior's log density of the B tone's source with
    the target B on time minus with it where it was fitted (positive when
    the fitted B is less regular). On time is the fitted onset of the
    target triplet's first A plus one slot.
    """
    if structure == "one":
        onsets, durations = source_timing(params, "w0")
        first_a, b = onsets[3 * target], 3 * target + 1
    else:
        a_onsets, _ = source_timing(params, "w0")
        onsets, durations = source_timing(params, "w1")
        first_a, b = a_onsets[2 * target], target
    on_time = first_a + ts.ONSET_INTERVAL
    moved = list(onsets)
    moved[b] = on_time
    drop = rhythm_log_prior(moved, durations, prior) - rhythm_log_prior(onsets, durations, prior)
    return onsets[b], on_time, drop


Condition = dict[str, Any]


def total_duration(condition: Condition) -> float:
    """The sound's duration [s]: the lead, then four slots per triplet."""
    return LEAD + condition["triplets"] * 4 * ts.ONSET_INTERVAL


def stimulus(condition: Condition) -> torch.Tensor:
    """The waveform of one condition: ``triplets`` ABA- triplets, A at ``a_freq`` Hz, B
    ``semitones`` higher, the last triplet's B ``delay_ms`` late."""
    sound = ts.time_shift_stimulus(
        condition["a_freq"],
        condition["semitones"],
        repeats=condition["triplets"],
        total_duration=total_duration(condition),
        lead=LEAD,
        target=condition["triplets"] - 1,
        delay=condition["delay_ms"] / 1000,
    )
    return torch.tensor(sound.data[:, 0], dtype=DTYPE)


def hypotheses(condition: Condition, model: Model | None = None) -> list[OnlineHypothesis]:
    """``one`` and ``two`` streams, started from the condition's own tones (``model`` is unused
    here: :func:`fit` builds the whistles with it)."""
    specs = whistle_specs(
        condition["a_freq"], condition["semitones"], condition["triplets"], condition["delay_ms"] / 1000
    )
    return [OnlineHypothesis(name, sources) for name, sources in specs.items()]


def schedule(condition: Condition, online: Online) -> tuple[list[float], list[float] | None]:
    """The window ends and evidence times [s] of a condition's run (None: every window)."""
    total = total_duration(condition)
    n_windows = int(total / online.window + 1e-9)
    ends = sorted({round((k + 1) * online.window, 9) for k in range(n_windows)} | {round(total, 9)})
    evidence_ends = None
    if online.evidence_every:
        n_evidence = int(total / online.evidence_every + 1e-9)
        evidence_ends = sorted(
            {round((k + 1) * online.evidence_every, 9) for k in range(n_evidence)} | {round(total, 9)}
        )
    return ends, evidence_ends


def fit(
    hypothesis: OnlineHypothesis,
    waveform: torch.Tensor,
    model: Model,
    online: Online,
    condition: Condition,
    report: Callable[[OnlineStep], None] | None = None,
) -> dict[float, OnlineStep]:
    """One hypothesis run online over ``waveform`` (the condition's :func:`stimulus`) with
    ``online``'s budget, with ``model``'s ear, likelihood SD, and whistles. Returns its step at
    each window end [s]."""
    ends, evidence_ends = schedule(condition, online)
    cochleagram: Any = model.observation()
    sigma = online_likelihood_sd(model, cochleagram)
    steps = run_online(
        waveform,
        hypothesis.sources,
        cochleagram,
        fs=ts.FS,
        ramp=ts.RAMP,
        window=online.window,
        lag=online.lag,
        steps=online.steps,
        patience=online.patience or None,
        tolerance=online.tolerance,
        heard=online.heard,
        sigma=sigma,
        whistle=model.whistle_source,
        ends=ends,
        evidence_ends=evidence_ends,
        summarize_past=online.summarize_past,
        report=report,
    )
    return {round(step.window.end, 9): step for step in steps}


def compare(
    results: dict[str, dict[float, OnlineStep]], condition: Condition, model: Model | None = None
) -> dict[str, float]:
    """At the end of the sound: the log odds of ``two`` streams over ``one`` (``log_odds``),
    each structure's task variable (``drop.one``, ``drop.two``: the drop in the B source's
    rhythm prior from the target B on time to where it was fitted) and the drops mixed by the
    structures' posterior (``drop.mixed``). The rhythm prior is ``model``'s (default: the
    default model's)."""
    prior = (model or Model.default()).priors.event_timing
    target = condition["triplets"] - 1
    final = {name: steps[max(steps)] for name, steps in results.items()}
    out = {f"drop.{name}": task_drop(step.params, name, target, prior)[2] for name, step in final.items()}
    odds = final["two"].log_posterior - final["one"].log_posterior
    p_two = 1 / (1 + math.exp(-odds)) if odds > -700 else 0.0
    return {"log_odds": odds} | out | {"drop.mixed": p_two * out["drop.two"] + (1 - p_two) * out["drop.one"]}


def run(
    a_freq: float,
    semitones: float,
    triplets: int,
    delay_ms: float,
    model: Model,
    online: Online,
    out: IO[str] | None = None,
    only: Sequence[str] = ("one", "two"),
) -> tuple[dict[str, Any], dict[str, float]]:
    """Run each hypothesis in ``only`` online on one stimulus and write the windows, the task
    variable and (with both hypotheses) the log odds to ``out`` (default standard output). Return
    each hypothesis's last step and its drop. ``model`` gives the observation, the likelihood SD,
    and the whistles."""
    stream = sys.stdout if out is None else out

    def emit(*values: Any, flush: bool = False) -> None:
        print(*values, file=stream, flush=True)

    started = time.perf_counter()
    delay = delay_ms / 1000
    target = triplets - 1
    condition = {"a_freq": a_freq, "semitones": semitones, "triplets": triplets, "delay_ms": delay_ms}
    total = total_duration(condition)
    waveform = stimulus(condition)
    specs = whistle_specs(a_freq, semitones, triplets, delay)
    emit(
        f"Itatani & Klump (2014) time-shift task, A {a_freq:g} Hz, {semitones:g} st, "
        f"{triplets} triplets, target the last, B delayed {delay_ms:g} ms; "
        f"window {1000 * online.window:g} ms, lag {online.lag:g} s, "
        f"at most {online.steps} Adam steps per window"
        + (f", patience {online.patience}" if online.patience else "")
        + (", past summarized" if online.summarize_past else "")
        + ", fft-bass-gain cochleagram, all timing inferred"
    )
    emit("window: hypothesis  end  n_free  term  total  structure  floored  log_joint  seconds  steps")
    final: dict[str, Any] = {}
    for name in only:

        def report(step: Any, name: str = name) -> None:
            w = step.window
            # progress for tools/run_seeds.py, which shows "status:" lines on the console
            print(f"status: {name} {w.end:.1f} of {total:.1f} s of sound", file=sys.stderr, flush=True)
            emit(
                f"window: {name}  {w.end:.3f}  {w.n_free:4d}  {w.term:9.2f}  {w.total:10.2f}"
                f"  {step.structure_log_prior:6.2f}  {w.floored:2d}  {w.log_joint:10.2f}"
                f"  {w.seconds:6.2f}  {w.adam_steps}",
                flush=True,
            )

        begin = time.perf_counter()
        steps = fit(OnlineHypothesis(name, specs[name]), waveform, model, online, condition, report)
        final[name] = steps[max(steps)]
        emit(f"seconds: {name}  {time.perf_counter() - begin:.0f}", flush=True)

    emit("task: hypothesis  fitted_b_onset  on_time_onset  drop  drop_at_stimulus_onsets")
    drops: dict[str, float] = {}
    for name, step in final.items():
        _, init = prefix_scene(specs[name], total, ts.FS, ts.RAMP, whistle=model.whistle_source)
        prior = model.priors.event_timing
        fitted_onset, on_time, drop = task_drop(step.params, name, target, prior)
        _, _, drop_at_stimulus = task_drop(init, name, target, prior)
        drops[name] = drop
        emit(f"task: {name}  {fitted_onset:.4f}  {on_time:.4f}  {drop:8.3f}  {drop_at_stimulus:8.3f}")
    if set(final) == {"one", "two"}:
        odds = final["two"].log_posterior - final["one"].log_posterior
        p_two = 1 / (1 + math.exp(-odds)) if odds > -700 else 0.0
        mixed = p_two * drops["two"] + (1 - p_two) * drops["one"]
        emit(f"odds: log odds two vs one {odds:.2f}, p(two) {p_two:.4f}, mixed drop {mixed:.3f}")
    emit(f"wall {time.perf_counter() - started:.0f} s")
    return final, drops


def values(final: dict[str, Any], drops: dict[str, float]) -> dict[str, float | int]:
    """Every number of the last window of each run, at full precision, named
    ``<hypothesis>.<quantity>``, and the task variable (no run times or step counts)."""
    out: dict[str, float | int] = {}
    for name, step in final.items():
        out[f"{name}.log_posterior"] = float(step.log_posterior)
        out[f"{name}.total"] = float(step.window.total)
        out[f"{name}.log_joint"] = float(step.window.log_joint)
        out[f"{name}.floored"] = int(step.window.floored)
        out[f"{name}.drop"] = float(drops[name])
    return out


# reference test 9 (model-testing G2), as N03 ran it: A at 1000 Hz, 0 and 6 st, 22 background
# triplets and a target whose B is 0 (sham), 16 or 36 ms late; one hypothesis per job
CONDITIONS: tuple[dict[str, Any], ...] = tuple(
    {"a_freq": 1000.0, "semitones": semitones, "triplets": 23, "delay_ms": delay, "hypothesis": hypothesis}
    for semitones in (0.0, 6.0)
    for delay in (0.0, 16.0, 36.0)
    for hypothesis in ("one", "two")
)


def job_name(condition: dict[str, Any], seed: int) -> str:
    return (
        f"a{condition['a_freq']:g}-{condition['semitones']:g}st-{condition['triplets']}triplets"
        f"-d{condition['delay_ms']:g}ms-{condition['hypothesis']}"
    )


def run_job(recipe: Recipe, job: Job, out: IO[str]) -> dict[str, float | int]:
    online = recipe.inference
    assert isinstance(online, Online)
    c = job.condition
    final, drops = run(
        c["a_freq"],
        c["semitones"],
        c["triplets"],
        c["delay_ms"],
        recipe.model,
        online,
        out,
        (c["hypothesis"],),
    )
    return values(final, drops)


BIRDS_MS = {0.0: 11.2, 6.0: 14.0}  # delay thresholds, Itatani & Klump (2014) Fig. 1B, read by eye
TEST = ReferenceTest(
    number=9,
    name="starlings' time-shift task",
    reference="Itatani & Klump (2014), Fig. 1B: delay thresholds about 11, 14, 16 ms at 0, 6, 12 st",
    rule="6 st threshold within 2x of 14 ms, with the criterion set at 0 st (other-species.md, N10)",
    reading="The task variable (each structure's drop in the B source's rhythm prior, mixed by "
    "the structures' posterior) is interpolated linearly between the run delays; the criterion "
    "is its 0 st value at the birds' 11.2 ms, and the 6 st threshold is the delay where the 6 st "
    "task variable reaches it, which must lie between 7 and 28 ms. Not reached by the longest "
    "delay run counts as beyond it.",
)


def _interpolate(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    return float(np.interp(x, xs, ys))


def _crossing(xs: Sequence[float], ys: Sequence[float], level: float) -> float | None:
    """The first ``x`` where the piecewise linear ``ys`` reaches ``level``, or None."""
    if ys[0] >= level:
        return xs[0]
    for k in range(1, len(xs)):
        if ys[k - 1] < level <= ys[k]:
            return xs[k - 1] + (level - ys[k - 1]) * (xs[k] - xs[k - 1]) / (ys[k] - ys[k - 1])
    return None


def analyze(recipe: Recipe, outputs: dict[str, dict[str, float | int]]) -> Analysis:
    """Log odds of two streams over one, each structure's drop and the task variable at each
    delay, and reference test 9."""
    runs: dict[tuple[float, float], dict[str, dict[str, float | int]]] = {}
    for job in recipe.jobs():
        if job.name in outputs:
            c = job.condition
            runs.setdefault((c["semitones"], c["delay_ms"]), {})[c["hypothesis"]] = outputs[job.name]
    task: dict[float, dict[float, float]] = {}
    rows = []
    conclusions: list[Conclusion] = []
    scored: dict[float, dict[float, tuple[float, float, float]]] = {}
    for (st, delay), found in sorted(runs.items()):
        if set(found) != {"one", "two"}:
            rows.append([f"{st:g}", f"{delay:g}", "", "", "", "only " + ", ".join(found)])
            continue
        one, two = found["one"], found["two"]
        odds = float(two["two.log_posterior"]) - float(one["one.log_posterior"])
        p_two = 1 / (1 + math.exp(-odds)) if odds > -700 else 0.0
        mixed = p_two * float(two["two.drop"]) + (1 - p_two) * float(one["one.drop"])
        task.setdefault(st, {})[delay] = mixed
        scored.setdefault(st, {})[delay] = (odds, float(one["one.drop"]), float(two["two.drop"]))
        conclusions += sign(f"{st:g} st, {delay:g} ms: two streams over one", odds)
        rows.append(
            [
                f"{st:g}",
                f"{delay:g}",
                signed(odds),
                f"{float(one['one.drop']):.3f}",
                f"{float(two['two.drop']):.3f}",
                f"{mixed:.3f}",
            ]
        )
    text = table(
        [
            "Semitones",
            "Delay (ms)",
            "Log odds, two vs one",
            "Drop, one stream",
            "Drop, two streams",
            "Task variable",
        ],
        rows,
    )
    notes = (
        "Log odds at the end of the sound (online, with the structure prior). Drops in nats, at "
        "the fitted onsets. As on N03's page, each sound ends with the target triplet, so only one "
        "of the two rests the delay changes is scored.",
    )
    delays = sorted({c["delay_ms"] for c in recipe.conditions})
    if not all(len(task.get(st, {})) == len(delays) for st in (0.0, 6.0)) or len(delays) < 2:
        verdict = Verdict(TEST, None, "the 0 and 6 st runs at every delay are not all there")
    else:
        criterion = _interpolate(delays, [task[0.0][d] for d in delays], BIRDS_MS[0.0])
        found_ms = _crossing(delays, [task[6.0][d] for d in delays], criterion)
        birds = BIRDS_MS[6.0]
        verdict = Verdict(
            TEST,
            found_ms is not None and birds / 2 <= found_ms <= 2 * birds,
            f"Criterion {criterion:.3f} nats (0 st at {BIRDS_MS[0.0]:g} ms); 6 st threshold "
            + (f"{found_ms:.1f} ms" if found_ms is not None else f"beyond {delays[-1]:g} ms")
            + f" against the birds' {birds:g} ms (needs {birds / 2:g} to {2 * birds:g}).",
        )

        def bracket(shift: float) -> str:
            # the 6 st threshold's place on the grid of delays, with every log odds moved by shift
            def task_at(st: float, delay: float) -> float:
                odds, drop_one, drop_two = scored[st][delay]
                p = 1 / (1 + math.exp(-(odds + shift))) if odds + shift > -700 else 0.0
                return p * drop_two + (1 - p) * drop_one

            level = _interpolate(delays, [task_at(0.0, d) for d in delays], BIRDS_MS[0.0])
            crossing = _crossing(delays, [task_at(6.0, d) for d in delays], level)
            if crossing is None:
                return f"beyond {delays[-1]:g} ms"
            below = max(d for d in delays if d <= crossing)
            above = min((d for d in delays if d > crossing), default=delays[-1])
            return f"{below:g} to {above:g} ms"

        conclusions.append(Conclusion("6 st threshold", bracket(0.0), shift_margin(bracket)))
    return Analysis(
        text, notes, (verdict,), with_verdicts(conclusions, (verdict,), lambda c: c.name == "6 st threshold")
    )


N03 = Recipe(
    id="N03",
    title="Starlings' time-shift task online, on the default model",
    conditions=CONDITIONS,
    model=Model.default(),
    inference=Online(),
    seeds=(0,),
    run_job=run_job,
    job_name=job_name,
    quick_conditions=(
        {"a_freq": 1000.0, "semitones": 6.0, "triplets": 2, "delay_ms": 36.0, "hypothesis": "two"},
    ),
    quick_inference=Online(steps=30, patience=None, window=0.25),
    tests=(TEST,),
    analyze=analyze,
)

"""Reset of streaming after silence, online (docs/design/order-effects.md, step 3 of §7), and recipe O03.

The stimulus is one of :mod:`sonore_infer.stimuli.reset`'s: ``bm`` for
Beauvois & Meddis (1997), an inducer of A tones, ``silence`` s, then an
ABAB test (``silence=None`` for the test alone); ``cusack`` for Cusack et
al. (2004, Exp. 3), a 10 s ABA- sequence at ``semitones``, ``silence``
s, then the start of another. 50 ms of silence come first (``LEAD``, as
``tools/online/online_buildup.py``).

Hypotheses (design E3), each run online with
:func:`sonore_infer.online.run_online`:

- ``one``: one whistle source with every tone;
- ``two``: one source with the A tones and one with the B tones;
- ``one_restart`` and ``two_restart``: the same within each part, but the
  sources of the first part end at the silence and new ones start after it
  (``restart`` adds them; the test alone has no restart).

Each tone starts its event; where tones fill their slots (Cusack et al.),
the event starts half a ramp shorter, since one source's events need a
positive rest between them.

The compute per window is a fixed budget, part of the model and never fitted to listeners
(order-effects.md, E7), the one O02 chose and
the O1/O2 runs used (``--window 0.1 --steps 2000 --window-patience 50``):
each window stops once it gains less than 1 over 50 Adam steps.

Window ends are multiples of ``online.window`` from the start of each part,
with one window spanning the silence, so a gap costs one update (order-effects.md, E5). The evidence is taken
every ``online.evidence_every`` s within each part and at the ends of the parts
and of the silence. Prints one line per evidence window and hypothesis, as
``online_buildup.py`` does, then at each evidence time each hypothesis's
log posterior and the log odds of two streams over one: the full sum and
the leaky decision (O10) for each ``taus``, without the structure prior,
as ``leaky_odds.py`` prints them, and the structure prior's log odds.

Several runs at once on one machine must split its cores (for example
``OMP_NUM_THREADS=2`` each for two runs on four cores): left to take every
core each, two runs on the cloud's four were 20 to 100 times slower per
window than one alone, while capped at two threads each they ran as fast
as one alone.

The recipe's steps (design model-library K11): :func:`stimulus`, :func:`hypotheses`, :func:`fit`
(one hypothesis run online, its step at each window end) and :func:`compare` (the leaky log odds
of two streams over one). ``tools/online/online_reset.py`` is its command line.
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable, Sequence
from typing import IO, Any

import torch

from sonore_infer.model import Model
from sonore_infer.online import OnlineStep, Tone, WhistleSpec, leaky_log_odds, run_online
from sonore_infer.recipes import Analysis, Conclusion, Job, Online, Recipe, ReferenceTest, Verdict
from sonore_infer.recipes.readout import sign, signed, table, with_verdicts
from sonore_infer.recipes.steps import OnlineHypothesis, online_likelihood_sd
from sonore_infer.stimuli import reset
from sonore_infer.stimuli.levels import FS

DTYPE = torch.float64
LEAD = 0.05


def whistle_specs(stimulus: reset.ResetStimulus, restart: bool) -> dict[str, tuple[WhistleSpec, ...]]:
    """The whistle specs of each hypothesis (order-effects.md, E3)."""
    # Cusack et al.'s tones fill their 125 ms slots, so one source's events would touch, and the
    # scene needs a positive rest between them: such events start half a ramp shorter, centered
    # on the tone (an initial value only; the fit moves it)
    interval = min(b.onset - a.onset for a, b in zip(stimulus.tones, stimulus.tones[1:], strict=False))
    trim = stimulus.ramp / 2 if stimulus.tone_duration >= interval else 0.0

    def tone(placed: Any) -> Tone:
        return Tone(
            placed.onset + trim / 2,
            stimulus.tone_duration - trim,
            stimulus.freqs[placed.kind],
            stimulus.level_db,
        )

    def sources(tones: Sequence[Any], prefix: str) -> tuple[tuple[WhistleSpec, ...], tuple[WhistleSpec, ...]]:
        one = (WhistleSpec(f"{prefix}0", tuple(tone(t) for t in tones)),)
        two = tuple(
            WhistleSpec(f"{prefix}{kind}", tuple(tone(t) for t in tones if t.kind == kind))
            for kind in "AB"
            if any(t.kind == kind for t in tones)
        )
        return one, two

    one, two = sources(stimulus.tones, "w")
    specs = {"one": one, "two": two}
    parts = [[t for t in stimulus.tones if t.part == part] for part in ("first", "second")]
    if restart and parts[0]:
        (one_a, two_a), (one_b, two_b) = sources(parts[0], "f"), sources(parts[1], "s")
        specs["one_restart"] = one_a + one_b
        specs["two_restart"] = two_a + two_b
    return specs


def part_grid(start: float, end: float, step: float) -> list[float]:
    """Multiples of ``step`` after ``start`` and before ``end``, then ``end``."""
    n = int((end - start) / step + 1e-9)
    return sorted({round(start + (k + 1) * step, 9) for k in range(n)} | {round(end, 9)})


Condition = dict[str, Any]


def reset_stimulus(condition: Condition) -> reset.ResetStimulus:
    """The stimulus of one condition: ``study`` (``"bm"`` or ``"cusack"``), ``silence`` [s],
    and for Cusack et al. ``semitones`` and ``test_duration`` [s]; ``first_duration`` [s] cuts
    the first part."""
    study, silence = condition["study"], condition["silence"]
    first_duration = condition.get("first_duration")
    if study == "bm":
        inducer = reset.BM_INDUCER_TONES
        if first_duration is not None:
            inducer = int((first_duration - reset.BM_TONE_DURATION) / reset.BM_ONSET_INTERVAL + 1e-9) + 1
        return reset.beauvois_meddis(silence, inducer_tones=inducer, lead=LEAD)
    first = reset.CU_SEQUENCE_DURATION if first_duration is None else first_duration
    assert silence is not None, "Cusack et al.'s stimulus has a silence"
    return reset.cusack(
        silence,
        condition.get("semitones", 6.0),
        test_duration=condition.get("test_duration", 4.0),
        first_duration=first,
        lead=LEAD,
    )


def stimulus(condition: Condition) -> torch.Tensor:
    """The waveform of one condition (see :func:`reset_stimulus`)."""
    return torch.tensor(reset_stimulus(condition).sound.data[:, 0], dtype=DTYPE)


def hypotheses(condition: Condition, model: Model | None = None) -> list[OnlineHypothesis]:
    """The hypotheses of one condition (order-effects.md, E3): ``one``, ``two`` and, unless the condition
    sets ``restart`` False, ``one_restart`` and ``two_restart`` (``model`` is unused
    here: :func:`fit` builds the whistles with it)."""
    specs = whistle_specs(reset_stimulus(condition), condition.get("restart", True))
    return [OnlineHypothesis(name, sources) for name, sources in specs.items()]


def schedule(condition: Condition, online: Online) -> tuple[list[float], list[float]]:
    """The window ends and evidence times [s] of a condition's run: each part on its own grid,
    the silence one window (design E5)."""
    stimulus = reset_stimulus(condition)
    gap_start, gap_end = stimulus.gap
    if not any(t.part == "first" for t in stimulus.tones):
        whole = (0.0, stimulus.duration)
        return part_grid(*whole, online.window), part_grid(*whole, online.evidence_every)
    ends = sorted(
        set(part_grid(0.0, gap_start, online.window))
        | set(part_grid(gap_end, stimulus.duration, online.window))
        | {round(gap_end, 9)}
    )
    evidence = sorted(
        set(part_grid(0.0, gap_start, online.evidence_every))
        | {round(gap_end, 9)}
        | set(part_grid(gap_end, stimulus.duration, online.evidence_every))
    )
    return ends, evidence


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
    ends, evidence = schedule(condition, online)
    cochleagram: Any = model.observation()
    sigma = online_likelihood_sd(model, cochleagram)
    return {
        round(step.window.end, 9): step
        for step in run_online(
            waveform,
            hypothesis.sources,
            cochleagram,
            fs=FS,
            ramp=reset_stimulus(condition).ramp,
            window=online.window,
            lag=online.lag,
            steps=online.steps,
            patience=online.patience,
            tolerance=online.tolerance,
            heard=online.heard,
            sigma=sigma,
            whistle=model.whistle_source,
            ends=ends,
            evidence_ends=evidence,
            summarize_past=online.summarize_past,
            report=report,
        )
    }


def compare(results: dict[str, dict[float, OnlineStep]], tau: float = math.inf) -> dict[float, float]:
    """The log odds of ``two`` streams over ``one`` at each window end [s] of both runs, from
    their window terms without the structure prior: the full sum (``tau`` infinite), or the
    leaky decision of online.md, O10, with time constant ``tau`` [s] (the reference test reads
    ``TAU``)."""
    common = sorted(set(results["one"]) & set(results["two"]))
    terms = {n: [results[n][e].window.term for e in common] for n in ("one", "two")}
    return dict(zip(common, leaky_log_odds(common, terms["two"], terms["one"], tau), strict=True))


def run(
    study: str,
    silence: float | None,
    model: Model,
    online: Online,
    out: IO[str] | None = None,
    semitones: float = 6.0,
    test_duration: float = 4.0,
    restart: bool = False,
    only: Sequence[str] | None = None,
    taus: Sequence[float] = (1.0, 2.5, 5.0),
    first_duration: float | None = None,
) -> dict[str, dict[float, Any]]:
    """Run each hypothesis online on one stimulus (``study`` ``"bm"`` or ``"cusack"``) and write
    the windows and the log odds to ``out`` (default standard output). Return each run's steps,
    by hypothesis and window end. ``model`` gives the observation, the likelihood SD, and the whistles."""
    stream = sys.stdout if out is None else out

    def emit(*values: Any, flush: bool = False) -> None:
        print(*values, file=stream, flush=True)

    taus = list(taus)
    started = time.perf_counter()
    condition = {
        "study": study,
        "silence": silence,
        "semitones": semitones,
        "test_duration": test_duration,
        "first_duration": first_duration,
        "restart": restart,
    }
    stimulus = reset_stimulus(condition)
    waveform = torch.tensor(stimulus.sound.data[:, 0], dtype=DTYPE)
    specs = whistle_specs(stimulus, restart)
    if only:
        specs = {name: spec for name, spec in specs.items() if name in only}
    gap_start, gap_end = stimulus.gap
    ends, evidence = schedule(condition, online)
    emit(
        f"{study}, silence {'none' if silence is None else f'{silence:g}'} s"
        + (f", {semitones:g} st, second sequence {test_duration:g} s" if study == "cusack" else "")
        + (f", first part cut to {first_duration:g} s" if first_duration is not None else "")
        + f", gap {gap_start:.3f}-{gap_end:.3f} s, {stimulus.duration:.3f} s in all"
        + f"; window {1000 * online.window:g} ms, lag {online.lag:g} s, at most {online.steps} Adam steps,"
        + f" patience {online.patience},"
        + f" evidence every {online.evidence_every:g} s,"
        + (" past summarized," if online.summarize_past else "")
        + " fft-bass-gain cochleagram"
    )
    emit("window: hypothesis  end  n_free  term  total  structure  floored  log_joint  seconds  steps")
    runs: dict[str, dict[float, Any]] = {}
    for name, spec in specs.items():

        def report(step: Any, name: str = name) -> None:
            w = step.window
            emit(
                f"window: {name}  {w.end:.3f}  {w.n_free:4d}  {w.term:9.2f}  {w.total:10.2f}"
                f"  {step.structure_log_prior:6.2f}  {w.floored:2d}  {w.log_joint:10.2f}"
                f"  {w.seconds:7.2f}  {w.adam_steps}",
                flush=True,
            )

        runs[name] = fit(OnlineHypothesis(name, spec), waveform, model, online, condition, report)
    names = list(runs)
    common = sorted(set.intersection(*(set(run) for run in runs.values())))
    emit(
        "odds: end  "
        + "  ".join(f"logpost_{n}" for n in names)
        + "  structure  full_sum  "
        + "  ".join(f"tau_{tau:g}" for tau in taus)
        + "  (two vs one)"
    )
    curves: list[Any] = []
    if "one" in runs and "two" in runs:
        terms = {n: [runs[n][e].window.term for e in common] for n in ("one", "two")}
        curves = [leaky_log_odds(common, terms["two"], terms["one"], tau) for tau in [math.inf, *taus]]
    for k, end in enumerate(common):
        posts = "  ".join(f"{runs[n][end].log_posterior:11.2f}" for n in names)
        if curves:
            structure = runs["two"][end].structure_log_prior - runs["one"][end].structure_log_prior
            leaky = "  ".join(f"{curve[k]:9.2f}" for curve in curves)
            emit(f"odds: {end:.3f}  {posts}  {structure:7.2f}  {leaky}", flush=True)
        else:
            emit(f"odds: {end:.3f}  {posts}", flush=True)
    emit(f"wall {time.perf_counter() - started:.0f} s")
    return runs


def values(runs: dict[str, dict[float, Any]]) -> dict[str, float | int]:
    """Every number of the runs at full precision: each hypothesis's log posterior, window term
    and log joint at each evidence time, named ``<hypothesis>.<end>.<quantity>`` (no run times
    or step counts)."""
    out: dict[str, float | int] = {}
    for name, steps in runs.items():
        for end, step in steps.items():
            key = f"{name}.{end:.3f}"
            out[f"{key}.log_posterior"] = float(step.log_posterior)
            out[f"{key}.term"] = float(step.window.term)
            out[f"{key}.log_joint"] = float(step.window.log_joint)
            out[f"{key}.floored"] = int(step.window.floored)
    return out


# reference test 4 (model-testing G2): Cusack et al. (2004) at 4 and 6 st, 1 s of silence, the
# second sequence's first 4 s, with the restart hypotheses (the reset rule E12 is a readout of
# these runs)
CONDITIONS: tuple[dict[str, Any], ...] = tuple(
    {"study": "cusack", "semitones": semitones, "silence": 1.0, "test_duration": 4.0}
    for semitones in (4.0, 6.0)
)


def job_name(condition: dict[str, Any], seed: int) -> str:
    first = condition.get("first_duration")
    cut = f"-first{first:g}s" if first is not None else ""
    return (
        f"{condition['study']}-{condition['semitones']:g}st-silence{condition['silence']:g}s{cut}-seed{seed}"
    )


def run_job(recipe: Recipe, job: Job, out: IO[str]) -> dict[str, float | int]:
    c = job.condition
    online = recipe.inference
    assert isinstance(online, Online)
    runs = run(
        c["study"],
        c["silence"],
        recipe.model,
        online,
        out,
        semitones=c["semitones"],
        test_duration=c["test_duration"],
        restart=True,
        first_duration=c.get("first_duration"),
    )
    return values(runs)


TAU = 2.5  # s, the leak of the decision (design online O10)
TIMES = (0.5, 1.0, 2.0, 3.0, 4.0)  # s from a sequence's first onset
TOLERANCE = 3.5  # the agreement O03's page accepted for the reset rule at 4 st
TEST = ReferenceTest(
    number=4,
    name="reset after silence",
    reference="Cusack et al. (2004), Exp. 3; Beauvois & Meddis (1997)",
    rule="After 1 s of silence, the log odds start again from where a fresh sequence starts",
    reading=f"With the default readout (the leaky decision of online.md, O10, tau {TAU:g} s, carried "
    "through the silence), the second sequence's log odds at 0.5, 1, 2, 3 and 4 s after its "
    "first onset are each within 3.5 of the first sequence's at the same times after its "
    "onset, at 4 and 6 st. The reset rule of order-effects-reset.md, E12, an option, is shown "
    "beside it but not "
    "judged.",
)


def _curve(values: dict[str, float | int], a: str, b: str, ends: list[float], start: float) -> list[float]:
    """The leaky log odds of ``a`` over ``b`` (window terms, without the structure prior) at
    ``ends`` after ``start``, starting from 0 at ``start``."""
    after = [end for end in ends if end > start + 1e-6]
    return leaky_log_odds(
        after,
        [float(values[f"{a}.{end:.3f}.term"]) for end in after],
        [float(values[f"{b}.{end:.3f}.term"]) for end in after],
        TAU,
    )


def _at(ends: list[float], curve: list[float], t: float) -> float:
    """The value of ``curve`` (one per ``ends``) at the end nearest ``t``."""
    return curve[min(range(len(ends)), key=lambda k: abs(ends[k] - t))]


def analyze(recipe: Recipe, outputs: dict[str, dict[str, float | int]]) -> Analysis:
    """The leaky log odds of two streams over one after each sequence's first onset, the same
    with the reset rule (order-effects-reset.md, E12), and reference test 4."""
    rows, differences, judged = [], {}, {}
    conclusions: list[Conclusion] = []
    for job in recipe.jobs():
        if job.name not in outputs:
            continue
        c, v = job.condition, outputs[job.name]
        first = c.get("first_duration", reset.CU_SEQUENCE_DURATION)
        second_onset = LEAD + first + c["silence"]
        suffix = ".term"
        ends = sorted(
            {
                float(name[len("one.") : -len(suffix)])
                for name in v
                if name.startswith("one.") and name.endswith(suffix)
            }
        )
        whole = _curve(v, "two", "one", ends, 0.0)
        times = [t for t in TIMES if t <= min(first, c["test_duration"]) + 1e-9]
        fresh = [_at(ends, whole, LEAD + t) for t in times]
        second = [_at(ends, whole, second_onset + t) for t in times]
        label = f"{c['semitones']:g} st"
        rows.append([label, "first sequence"] + [signed(x) for x in fresh])
        rows.append([label, "second sequence"] + [signed(x) for x in second])
        for readout, curve in (("first sequence", fresh), ("second sequence", second)):
            conclusions += [
                c for t, x in zip(times, curve, strict=True) for c in sign(f"{label}, {readout}, {t:g} s", x)
            ]
        if any(name.startswith("one_restart.") for name in v):
            after = [end for end in ends if end > second_onset + 1e-6]
            gated = _curve(v, "two_restart", "one_restart", ends, second_onset)
            restart = [_at(after, gated, second_onset + t) for t in times]
            rows.append([label, "second, reset rule (E12)"] + [signed(x) for x in restart])
        differences[c["semitones"]] = [b - a for a, b in zip(fresh, second, strict=True)]
        judged[c["semitones"]] = times == list(TIMES)
    text = table(["Stimulus", "Readout"] + [f"{t:g} s" for t in TIMES], rows)
    notes = (
        f"Log odds of two streams over one, leaky decision (tau {TAU:g} s, online.md, O10), without "
        "the structure prior (it adds under 2), at each time after a sequence's first onset. The "
        "reset-rule row empties the decision at the second onset and compares the restart "
        "hypotheses (order-effects-reset.md, E12; an option, not the default).",
    )
    if not all(judged.get(st) for st in (4.0, 6.0)):
        verdict = Verdict(TEST, None, "the 4 and 6 st runs with 10 s and 4 s sequences are not both there")
    else:
        worst = {st: max(abs(d) for d in differences[st]) for st in (4.0, 6.0)}
        verdict = Verdict(
            TEST,
            all(w <= TOLERANCE for w in worst.values()),
            "Largest difference between the second and a fresh sequence: "
            + ", ".join(f"{st:g} st {w:.1f}" for st, w in worst.items())
            + f" (needs at most {TOLERANCE:g}).",
        )
    for st, found in sorted(differences.items()):
        if judged.get(st):
            largest = max(abs(d) for d in found)
            # the test asks whether the largest difference is within its tolerance; the
            # margin is how far it is from that limit
            conclusions.append(
                Conclusion(
                    f"{st:g} st, second sequence within {TOLERANCE:g} of a fresh one",
                    "yes" if largest <= TOLERANCE else "no",
                    abs(largest - TOLERANCE),
                )
            )
    return Analysis(
        text, notes, (verdict,), with_verdicts(conclusions, (verdict,), lambda c: "within" in c.name)
    )


O03 = Recipe(
    id="O03",
    title="Reset after 1 s of silence (Cusack et al. 2004), on the default model",
    conditions=CONDITIONS,
    model=Model.default(),
    inference=Online(),
    seeds=(0,),
    run_job=run_job,
    job_name=job_name,
    quick_conditions=(
        {"study": "cusack", "semitones": 6.0, "silence": 1.0, "test_duration": 1.0, "first_duration": 1.0},
    ),
    quick_inference=Online(steps=30, patience=None, window=0.25),
    tests=(TEST,),
    analyze=analyze,
)

"""The masked threshold of a 1 kHz tone in noise: experiment U01, the tone-in-noise test of the
noise source (docs/design/noise-source.md, "Tone-in-noise test of the noise source").

Each job is one stimulus (``sonore_infer.stimuli.tone_in_noise``: white noise from 20 Hz to
9950 Hz, 700 ms at 70 dB, spectrum level 30.0 dB, with a 1 kHz tone of 300 ms starting 200 ms
into it) at one noise ``exemplar`` (the seed of its noise). Its tone is ``ratio`` dB above the noise's
spectrum level, or absent when ``ratio`` is None. Two hypotheses are fitted to it, each from
the stimulus's own values (so the test measures the scoring, not the search):

- ``noise``: one noise source with one event, at 70 dB with a flat shape over the noise's onset
  and duration;
- ``noise+whistle``: the same noise source and one whistle at 1 kHz, at the tone's level (the
  18 dB level when there is no tone) over the tone's onset and duration.

Each is scored by its Laplace and importance-sampling evidence (no variational fit) plus its
structure prior. The log odds is "noise+whistle" minus "noise"; the model's threshold is the
tone ratio where the mean Laplace log odds over the exemplars crosses 0, interpolated linearly
in dB. The plan's pass rule: within 3 dB of listeners' 18 dB (Hawkins & Stevens 1950, as
quoted by Scharf 1961). A condition may set ``steps`` to override the recipe's step limit, for
the plan's convergence check.

The recipe's steps (design model-library K11): :func:`stimulus`, :func:`hypotheses`,
:func:`fit` and :func:`compare`.
"""

from __future__ import annotations

import dataclasses
import math
import sys
import time
from collections.abc import Callable
from typing import IO, Any

import torch

from sonore_infer.erb import erb_to_freq
from sonore_infer.model import Model
from sonore_infer.recipes import Analysis, Inference, Job, Recipe
from sonore_infer.recipes.readout import sign, signed, table
from sonore_infer.recipes.steps import Hypothesis
from sonore_infer.scene import Params, Scene, SceneResult, SceneTiming, evaluate
from sonore_infer.stimuli import tone_in_noise as tn
from sonore_infer.stimuli.levels import FS, REFERENCE_RMS

DTYPE = torch.float64
TOTAL = tn.NOISE_DURATION + 2 * tn.PADDING
TIMING = SceneTiming(fs=FS, total_duration=TOTAL, ramp=tn.RAMP)
LISTENER_THRESHOLD_DB = tn.LISTENER_CRITICAL_RATIO_DB
PASS_WITHIN_DB = 3.0  # the plan's pass rule: within one 3 dB step of listeners' threshold
NO_TONE_START_DB = 18.0  # where the whistle starts on the noise alone

Condition = dict[str, Any]


def stimulus(condition: Condition) -> torch.Tensor:
    """The waveform of one condition."""
    ratio = condition["ratio"]
    sound = tn.tone_in_noise_stimulus(
        0.0 if ratio is None else ratio, tone=ratio is not None, seed=condition["exemplar"]
    )
    return torch.tensor(sound.data[:, 0], dtype=DTYPE)


def hypotheses(condition: Condition, model: Model | None = None) -> list[Hypothesis]:
    """``noise`` and ``noise+whistle`` (see the module's docstring), with the sources of ``model``
    (default: the default model)."""
    model = model if model is not None else Model.default()
    ratio = condition["ratio"]
    noise = model.make_noise_source("n0")
    noise_start = noise.initial(
        TIMING, level_db=tn.NOISE_LEVEL_DB, onset=tn.PADDING, duration=tn.NOISE_DURATION, dtype=DTYPE
    )
    whistle = model.whistle_source("w0")
    tone_level = tn.noise_spectrum_level_db() + (NO_TONE_START_DB if ratio is None else ratio)
    whistle_start = whistle.initial(
        TIMING,
        freq=tn.TONE_FREQ,
        level_db=tone_level,
        onset=tn.PADDING + tn.TONE_ONSET,
        duration=tn.TONE_DURATION,
        dtype=DTYPE,
    )
    return [
        Hypothesis("noise", Scene((noise,), TIMING), [noise_start]),
        Hypothesis("noise+whistle", Scene((noise, whistle), TIMING), [noise_start | whistle_start]),
    ]


def fit(
    hypothesis: Hypothesis,
    observed: torch.Tensor,
    model: Model,
    inference: Inference,
    seed: int,
    report: Callable[[str], None] | None = None,
) -> SceneResult:
    """One hypothesis fitted to ``observed`` from its start, with ``inference``'s budget."""
    cochleagram: Any = model.observation()
    return evaluate(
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


def compare(results: dict[str, SceneResult]) -> dict[str, float]:
    """The log odds of ``noise+whistle`` over ``noise`` by the Laplace and the importance
    estimate (positive favors hearing the tone)."""
    tone, alone = results["noise+whistle"], results["noise"]
    return {
        "laplace": tone.log_posterior_laplace - alone.log_posterior_laplace,
        "importance": tone.log_posterior_importance - alone.log_posterior_importance,
    }


def rendered_noise_level_db(params: Params, model: Model) -> float:
    """The level [dB] of the noise source ``n0`` as fitted: the RMS of its waveform rendered
    from ``params`` over the noise's span without its ramps. Its ``level_mean`` alone is not
    that level: the spectral shape's power gain adds to it (a shape that tilts by 20 dB across
    the grid has a mean power above its mean in dB), so plan check 3 reads this instead."""
    noise = model.make_noise_source("n0")
    waveform = noise.render(params, TIMING).detach()
    begin = round((tn.PADDING + tn.RAMP) * FS)
    end = round((tn.PADDING + tn.NOISE_DURATION - tn.RAMP) * FS)
    rms = waveform[begin:end].pow(2).mean().sqrt().item()
    return 20 * math.log10(rms / REFERENCE_RMS)


def values(results: dict[str, SceneResult], model: Model) -> dict[str, float | int]:
    """Every number of one job's fits at full precision, named ``<hypothesis>.<quantity>``, and
    the fitted noise level and whistle frequency the plan's checks read."""
    out: dict[str, float | int] = {}
    for name, result in results.items():
        e = result.evidence
        out[f"{name}.structure"] = float(result.structure_log_prior)
        out[f"{name}.log_joint_at_mode"] = float(e.log_joint_at_mode)
        out[f"{name}.laplace"] = float(e.laplace)
        out[f"{name}.importance"] = float(e.importance)
        out[f"{name}.effective_sample_size"] = float(e.effective_sample_size)
        out[f"{name}.floored_eigenvalues"] = int(e.floored_eigenvalues)
        params = result.fit.params
        out[f"{name}.noise_level_mean_db"] = float(params["n0.level_mean"])
        out[f"{name}.noise_level_db"] = rendered_noise_level_db(params, model)
        if "w0.freq_mean" in params:
            out[f"{name}.whistle_hz"] = float(erb_to_freq(float(params["w0.freq_mean"])))
    for estimate, odds in compare(results).items():
        out[f"log_odds.{estimate}"] = float(odds)
    return out


def status(prefix: str) -> Callable[[str], None]:
    return lambda message: print(f"status: {prefix}: {message}", file=sys.stderr, flush=True)


def job_name(condition: Condition, seed: int) -> str:
    ratio = condition["ratio"]
    level = "none" if ratio is None else f"{ratio:g}dB"
    steps = f"-steps{condition['steps']}" if "steps" in condition else ""
    return f"tone-{level}-noise{condition['exemplar']}{steps}" + (f"-seed{seed}" if seed else "")


def run_job(recipe: Recipe, job: Job, out: IO[str]) -> dict[str, float | int]:
    inference = recipe.inference
    assert isinstance(inference, Inference)
    if "steps" in job.condition:
        inference = dataclasses.replace(inference, steps=job.condition["steps"])
    model = recipe.model
    observed = model.observation()(stimulus(job.condition))
    ratio, exemplar = job.condition["ratio"], job.condition["exemplar"]
    print(
        f"Tone in noise, tone {'absent' if ratio is None else f'{ratio:g} dB above the spectrum level'}, "
        f"noise exemplar {exemplar}; up to {inference.steps} Adam steps, stop at a rise under "
        f"{inference.tolerance} over 1000; {inference.samples} importance samples",
        file=out,
        flush=True,
    )
    print("hypothesis  n_params  structure  log_joint_at_mode  laplace  importance  ess  seconds", file=out)
    results = {}
    for hypothesis in hypotheses(job.condition, model):
        begin = time.perf_counter()
        report = status(f"{job.name} {hypothesis.name}")
        result = fit(hypothesis, observed, model, inference, job.seed, report)
        e = result.evidence
        n_params = sum(value.numel() for value in hypothesis.starts[0].values())
        print(
            f"{hypothesis.name:14s}  {n_params:5d}  {result.structure_log_prior:7.2f}"
            f"  {e.log_joint_at_mode:9.1f}"
            f"  {e.laplace:9.1f}  {e.importance:9.1f}  {e.effective_sample_size:5.1f}"
            f"  {time.perf_counter() - begin:7.1f}",
            file=out,
            flush=True,
        )
        results[hypothesis.name] = result
    odds = compare(results)
    print(
        f"log odds of noise+whistle over noise: Laplace {odds['laplace']:+.1f}, "
        f"importance {odds['importance']:+.1f}",
        file=out,
        flush=True,
    )
    return values(results, model)


def threshold(mean_odds: dict[float, float]) -> float | None:
    """The tone ratio [dB] where the mean log odds first crosses 0 going up, interpolated
    linearly; None if it never does in the levels run."""
    levels = sorted(mean_odds)
    for low, high in zip(levels, levels[1:], strict=False):
        if mean_odds[low] <= 0 < mean_odds[high]:
            return low + (high - low) * (0 - mean_odds[low]) / (mean_odds[high] - mean_odds[low])
    return None


def analyze(recipe: Recipe, outputs: dict[str, dict[str, float | int]]) -> Analysis:
    """The log odds per level and exemplar, the threshold against the plan's pass rule, and
    the plan's checks that the run works."""
    by_level: dict[float | None, dict[str, list[float]]] = {}
    checks: list[str] = []
    for job in recipe.jobs():
        if job.name not in outputs or "steps" in job.condition:
            continue
        v, exemplar = outputs[job.name], job.condition["exemplar"]
        entry = by_level.setdefault(job.condition["ratio"], {"laplace": [], "importance": []})
        entry["laplace"].append(float(v["log_odds.laplace"]))
        entry["importance"].append(float(v["log_odds.importance"]))
        if job.condition["ratio"] is None:
            if float(v["log_odds.laplace"]) >= 0:
                checks.append(f"check 1 fails: on the noise alone, exemplar {exemplar} has log odds >= 0")
            level = float(v["noise.noise_level_db"])
            if abs(level - tn.NOISE_LEVEL_DB) > 1:
                checks.append(f"check 3 fails: fitted noise level {level:.1f} dB, exemplar {exemplar}")
        if job.condition["ratio"] == 36:
            if float(v["log_odds.laplace"]) <= 0:
                checks.append(f"check 2 fails: at 36 dB, exemplar {exemplar} has log odds <= 0")
            hz = float(v["noise+whistle.whistle_hz"])
            if abs(hz / tn.TONE_FREQ - 1) > 0.01:
                checks.append(f"check 2 fails: fitted whistle at {hz:.1f} Hz, exemplar {exemplar}")
    for job in recipe.jobs():
        if "steps" not in job.condition or job.name not in outputs:
            continue
        short = job_name({k: v for k, v in job.condition.items() if k != "steps"}, job.seed)
        if short in outputs:
            moved = float(outputs[job.name]["log_odds.laplace"]) - float(outputs[short]["log_odds.laplace"])
            if abs(moved) >= 3:
                checks.append(
                    f"check 4 fails: at {job.condition['ratio']:g} dB, {job.condition['steps']} steps move "
                    f"the log odds by {moved:+.1f}"
                )

    def mean(numbers: list[float]) -> float:
        return sum(numbers) / len(numbers)

    # the plan: a level where the mean Laplace and mean importance log odds differ in sign is
    # flagged and left out of the threshold, since the two estimates disagree about it
    rows, flagged = [], set()
    for ratio in sorted(by_level, key=lambda r: -math.inf if r is None else r):
        laplace, importance = by_level[ratio]["laplace"], by_level[ratio]["importance"]
        disagree = (mean(laplace) > 0) != (mean(importance) > 0)
        if disagree:
            flagged.add(ratio)
        rows.append(
            [
                "none" if ratio is None else f"{ratio:g}",
                ", ".join(signed(x) for x in laplace),
                signed(mean(laplace)),
                ", ".join(signed(x) for x in importance),
                signed(mean(importance)),
                "yes" if disagree else "",
            ]
        )
    header = ["Tone ratio (dB)", "Laplace log odds by exemplar", "Laplace mean", "Importance log odds"]
    header += ["Importance mean", "Signs differ (left out)"]
    text = table(header, rows)
    mean_odds = {r: mean(e["laplace"]) for r, e in by_level.items() if r is not None and r not in flagged}
    found = threshold(mean_odds)
    if len(mean_odds) < 2:
        verdict = "Not judged: fewer than two tone levels run."
    elif found is None:
        top = max(mean_odds)
        verdict = (
            f"The mean log odds does not cross 0 in the levels run (up to {top:g} dB): threshold above "
            f"{top:g} dB, a miss against listeners' {LISTENER_THRESHOLD_DB:g} dB."
            if all(x <= 0 for x in mean_odds.values())
            else "The mean log odds does not cross 0 going up in the levels run."
        )
    else:
        passed = abs(found - LISTENER_THRESHOLD_DB) <= PASS_WITHIN_DB
        verdict = (
            f"Threshold {found:.1f} dB against listeners' {LISTENER_THRESHOLD_DB:g} dB: "
            f"{'PASS' if passed else 'MISS'} (pass within {PASS_WITHIN_DB:g} dB)."
        )
    notes = (
        "Log odds of noise+whistle over noise alone (evidence plus structure prior); positive "
        "favors hearing the tone. The threshold uses the Laplace mean.",
        verdict,
        *(checks or ["Checks 1 to 4 of the plan: no failure among the jobs run."]),
    )
    conclusions = [
        c for ratio, odds in sorted(mean_odds.items()) for c in sign(f"{ratio:g} dB: tone heard", odds)
    ]
    return Analysis(text, notes, (), tuple(conclusions))


# the plan's first pass: 12 to 36 dB in 6 dB steps and the noise alone, at noise exemplars 0, 1
# and 2, exemplar by exemplar so whole exemplars finish first; then its convergence check, 6000
# steps at 24 and 30 dB on exemplar 0. The exemplar is part of the condition, not the recipe's
# seed, so that the convergence check runs on one exemplar only.
LEVELS: tuple[float | None, ...] = (None, 12.0, 18.0, 24.0, 30.0, 36.0)
EXEMPLARS = (0, 1, 2)
CONDITIONS: tuple[Condition, ...] = tuple(
    {"ratio": ratio, "exemplar": exemplar} for exemplar in EXEMPLARS for ratio in LEVELS
)
CONVERGENCE: tuple[Condition, ...] = (
    {"ratio": 24.0, "exemplar": 0, "steps": 6000},
    {"ratio": 30.0, "exemplar": 0, "steps": 6000},
)

U01 = Recipe(
    id="U01",
    title="Masked threshold of a 1 kHz tone in noise (first pass), on the default model",
    conditions=CONDITIONS + CONVERGENCE,
    model=Model.default(),
    inference=Inference(steps=3000, tolerance=0.5, samples=128, variational_steps=0),
    seeds=(0,),
    run_job=run_job,
    job_name=job_name,
    quick_conditions=({"ratio": 36.0, "exemplar": 0},),
    quick_inference=Inference(steps=20, tolerance=None, samples=16, variational_steps=0),
    analyze=analyze,
)

# the plan's second pass: U01's mean log odds crossed 0 between 30 and 36 dB (threshold 31.0 dB),
# so 27 and 33 dB are added, 3 dB on each side of the crossing. Every first-pass level is run
# again with them (without the convergence check), so that U02's threshold comes from one run;
# on the same machine its first-pass jobs should repeat U01's numbers exactly.
SECOND_PASS_LEVELS: tuple[float | None, ...] = (None, 12.0, 18.0, 24.0, 27.0, 30.0, 33.0, 36.0)

U02 = dataclasses.replace(
    U01,
    id="U02",
    title="Masked threshold of a 1 kHz tone in noise (second pass, 27 and 33 dB added), on the default model",
    conditions=tuple(
        {"ratio": ratio, "exemplar": exemplar} for exemplar in EXEMPLARS for ratio in SECOND_PASS_LEVELS
    ),
    quick_conditions=({"ratio": 33.0, "exemplar": 0},),
)

"""Mistuned harmonic: one source, or a harmonic plus a whistle (milestone (a), docs/design/milestone-a.md),
and recipe A08.

The stimulus is a harmonic complex at ``f0`` with one harmonic mistuned by a percentage of ``f0``.
Two hypotheses are fitted from fixed starts: one harmonic source, or the harmonic source plus a
whistle at the mistuned frequency (started with the harmonic 30 dB down and the whistle at
60 dB, and 6 dB down with the whistle at 50 dB). :func:`run` prints one row per mistuning with
both evidence estimates and the log odds of two sources over one (positive favors two).
``tools/bass/scene_mistuned_harmonic.py`` is its command line.

With the sparse-spectrum option, each start with the mistuned harmonic 30 dB down gets a twin
with it marked absent, the one-source hypothesis gets such a start too, and each start is scored
on its own (:mod:`sonore_infer.modes`). With a correlogram term (design timing-likelihood, T2
and T5), each start is first fitted on the cochleagram alone and the fit with both terms
continues from there (T7); ``two_source_start="direct"`` skips that for the
harmonic-plus-whistle starts.

The recipe's steps (design model-library K11, :mod:`sonore_infer.recipes.steps`):
:func:`stimulus`, :func:`hypotheses`, :func:`fit` and :func:`compare`, which :func:`run`
composes. :func:`run` fits both hypotheses from one random-number generator, one after the
other, as it always has; a notebook can pass one ``generator`` to :func:`fit` to do the same.
With both a correlogram term and sparse spectra, the warm start now comes before each start
gets its sparse twin (it came after); no recorded run used that combination.
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable, Sequence
from typing import IO, Any

import torch

from sonore_infer.correlogram import WithCorrelogram
from sonore_infer.erb import erb_to_freq
from sonore_infer.fit import fit as fit_params
from sonore_infer.model import Model
from sonore_infer.modes import mode_lines
from sonore_infer.recipes import (
    Analysis,
    Conclusion,
    Inference,
    Job,
    Recipe,
    ReferenceTest,
    Verdict,
    source_options,
)
from sonore_infer.recipes.readout import (
    log_posterior,
    mean,
    shift_margin,
    sign,
    signed,
    spearman,
    table,
    with_verdicts,
)
from sonore_infer.recipes.steps import Hypothesis, log_odds
from sonore_infer.recipes.steps import fit as fit_hypothesis
from sonore_infer.scene import Scene, SceneResult, SceneTiming
from sonore_infer.stimuli import mistuned_harmonic as mh
from sonore_infer.thresholds import probability_from_log_odds, threshold

TIMING = SceneTiming(fs=mh.FS, total_duration=mh.DURATION + 2 * mh.PADDING, ramp=mh.RAMP)
DTYPE = torch.float64
Condition = dict[str, Any]  # {"f0": Hz, "harmonic": number, "percent": mistuning, % of f0}


def stimulus(condition: Condition) -> torch.Tensor:
    """The waveform of one condition: a harmonic complex at ``f0`` with harmonic ``harmonic``
    mistuned by ``percent`` of ``f0``."""
    sound = mh.mistuned_harmonic_stimulus(condition["f0"], condition["harmonic"], condition["percent"])
    return torch.tensor(sound.data[:, 0], dtype=DTYPE)


def hypotheses(condition: Condition, model: Model | None = None) -> list[Hypothesis]:
    """The two hypotheses compared on one condition, with the sources of ``model`` (default:
    the default model): ``one``, one harmonic source started at the stimulus; ``two``, the
    harmonic source plus a whistle at the mistuned frequency, from two starts (the mistuned
    harmonic 30 dB down with the whistle at 60 dB, and 6 dB down with the whistle at 50 dB).
    With sparse spectra, ``one`` also starts with the mistuned harmonic 30 dB down."""
    model = model or Model.default()
    f0, number, percent = condition["f0"], condition["harmonic"], condition["percent"]
    harmonic = model.harmonic_source("h0", len(mh.harmonic_numbers(f0)))
    whistle = model.whistle_source("w0")
    one = Scene((harmonic,), TIMING)
    two = Scene((harmonic, whistle), TIMING)
    timing: dict[str, Any] = dict(onset=mh.PADDING, duration=mh.DURATION, dtype=DTYPE)
    base = harmonic.initial(TIMING, f0=f0, level_db=mh.COMPONENT_LEVEL_DB, **timing)
    mistuned_freq = number * f0 + f0 * percent / 100
    two_starts = []
    for drop_db, whistle_db in [(30.0, 60.0), (6.0, 50.0)]:
        spectrum = base["h0.spectrum_db"].clone()
        spectrum[number - 1] -= drop_db
        two_starts.append(
            base
            | {"h0.spectrum_db": spectrum}
            | whistle.initial(TIMING, freq=mistuned_freq, level_db=whistle_db, **timing)
        )
    one_starts = [base]
    if model.harmonic.sparse_spectrum:
        dropped = base["h0.spectrum_db"].clone()
        dropped[number - 1] -= 30.0
        one_starts = [base, base | {"h0.spectrum_db": dropped}]
    return [Hypothesis("one", one, one_starts), Hypothesis("two", two, two_starts)]


def fit(
    hypothesis: Hypothesis,
    observed: torch.Tensor,
    model: Model,
    inference: Inference,
    seed: int,
    report: Callable[[str], None] | None = None,
    generator: torch.Generator | None = None,
    sigma: float | torch.Tensor | None = None,
) -> SceneResult:
    """One hypothesis fitted to ``observed`` (see :func:`sonore_infer.recipes.steps.fit`)."""
    return fit_hypothesis(hypothesis, observed, model, inference, seed, report, generator, sigma)


def compare(results: dict[str, SceneResult], estimate: str = "variational") -> dict[str, float]:
    """The log posterior odds of ``two`` (harmonic plus whistle) over ``one`` by ``estimate``
    (laplace, importance, elbo, or variational); positive favors two sources."""
    return log_odds(results, lambda name: name == "one", estimate)


def status(prefix: str) -> Callable[[str], None]:
    """A ``report`` for ``evaluate`` that writes progress to stderr."""
    return lambda message: print(f"status: {prefix}: {message}", file=sys.stderr, flush=True)


def variational_columns(r1: Any, r2: Any) -> str:
    v1, v2 = r1.variational, r2.variational
    return (
        f"  {v1.elbo:10.1f}  {v1.importance:11.1f}  {v1.effective_sample_size:7.0f}"
        f"  {v2.elbo:10.1f}  {v2.importance:11.1f}  {v2.effective_sample_size:7.0f}"
        f"  {r2.log_posterior_elbo - r1.log_posterior_elbo:13.1f}"
        f"  {r2.log_posterior_variational - r1.log_posterior_variational:14.1f}"
    )


def fit_lines(name: str, scene: Scene, result: Any, harmonic: int) -> list[str]:
    """One line per start of ``result``: log likelihood, log joint, and the whistle's frequency and level."""
    lines = []
    for index, start in enumerate(result.fits or [result.fit]):
        params = start.params
        log_joint = start.log_likelihood + float(scene.log_prior(params))
        text = f"         fit {name} start {index}: log likelihood {start.log_likelihood:.1f}"
        text += f", log joint {log_joint:.1f}"
        h = params["h0.spectrum_db"][harmonic - 1]
        text += f", mistuned harmonic {float(h):.1f} dB"
        if "w0.freq_mean" in params:
            freq = float(erb_to_freq(params["w0.freq_mean"]))
            text += f", whistle {freq:.1f} Hz at {float(params['w0.level_mean']):.1f} dB"
        lines.append(text)
    return lines


def warm_start(
    scene: Scene, init: dict, observed: Any, cochleagram: Any, settings: Any, report: Callable[[str], None]
) -> dict:
    """Fit ``init`` on the cochleagram alone, as the start of the fit with
    both terms (design timing-likelihood T7). ``settings`` has ``steps`` and ``tolerance``
    (an :class:`~sonore_infer.recipes.Inference`, or a tool's parsed arguments)."""
    limit = (
        f"up to {settings.steps} steps, stopping at a rise under {settings.tolerance}"
        if settings.tolerance
        else f"{settings.steps} steps"
    )
    report(f"warm start on the cochleagram alone (Adam, {limit})")
    return fit_params(
        scene.render,
        init,
        observed,
        cochleagram,
        learning_rates=scene.learning_rates(),
        steps=settings.steps,
        log_prior=scene.log_prior,
        patience=1000 if settings.tolerance else None,
        tolerance=settings.tolerance if settings.tolerance else 1.0,
    ).params


def warmed(hypothesis: Hypothesis, observed: Any, cochleagram: Any, settings: Any, label: str) -> Hypothesis:
    """``hypothesis`` with each start replaced by its :func:`warm_start` on the cochleagram alone."""
    starts = [
        warm_start(hypothesis.scene, init, observed, cochleagram, settings, status(label))
        for init in hypothesis.starts
    ]
    return hypothesis._replace(starts=starts)


def run(
    f0: float,
    number: int,
    percents: Sequence[float],
    model: Model,
    inference: Inference,
    seed: int,
    out: IO[str] | None = None,
    two_source_start: str = "warm",
    report_fits: bool = False,
) -> dict[float, tuple[Any, Any]]:
    """Fit both hypotheses at each mistuning of harmonic ``number`` of ``f0`` and write the header
    and one row per mistuning to ``out`` (default standard output). Return the results (one
    source, two sources) by percent."""
    stream = sys.stdout if out is None else out

    def emit(*values: Any, flush: bool = False) -> None:
        print(*values, file=stream, flush=True)

    results: dict[float, tuple[Any, Any]] = {}
    cochleagram = model.observation()
    timing_term = cochleagram.correlogram if isinstance(cochleagram, WithCorrelogram) else None
    level_cochleagram = cochleagram.cochleagram if isinstance(cochleagram, WithCorrelogram) else cochleagram
    one, two = (h.scene for h in hypotheses({"f0": f0, "harmonic": number, "percent": 0.0}, model))
    emit(
        f"f0 {f0:g} Hz, harmonic {number} mistuned; "
        f"{inference.steps} Adam steps"
        + (
            f" at most, stopping at a rise under {inference.tolerance} over 1000"
            if inference.tolerance
            else ""
        )
        + f", {inference.samples} samples, seed {seed}, "
        + ("fft-bass-gain" if model.ear.filters == "fft" else "gammatone")
        + " cochleagram, cosine phases, whistle timing inferred, trajectories, "
        "harmonic timing inferred (through sonore_infer.scene)"
        + (", GP sigma and lengthscale inferred" if model.harmonic.infer_kernel else "")
        + source_options(model)
        + (", threshold floor" if model.ear.threshold_floor else "")
        + (", dominance" if model.noise.dominance else "")
        + (
            f", {model.noise.correlogram} correlogram term, sigma_r {model.noise.sigma_r:g}"
            f" (lags to {timing_term.max_lag * 1000:g} ms every {timing_term.lag_step} samples)"
            if timing_term
            else ""
        )
        + (", two-source fits started directly" if two_source_start == "direct" else "")
    )
    emit(
        f"log prior of structure: one source {one.structure_log_prior():.2f}, "
        f"two sources {two.structure_log_prior():.2f}"
    )
    emit(
        "percent  logZ1_laplace  logZ1_is  ess1  logZ2_laplace  logZ2_is  ess2"
        "  log_odds_laplace  log_odds_is  seconds"
        + (
            "  logZ1_elbo  logZ1_vi_is  ess1_vi  logZ2_elbo  logZ2_vi_is  ess2_vi"
            "  log_odds_elbo  log_odds_vi_is"
            if inference.variational_steps
            else ""
        )
    )
    for percent in percents:
        start = time.perf_counter()
        condition = {"f0": f0, "harmonic": number, "percent": percent}
        waveform = stimulus(condition)
        observed = cochleagram(waveform)
        sigma = model.likelihood_sd(cochleagram, observed, waveform.shape[-1])
        h1, h2 = hypotheses(condition, model)
        if timing_term:
            level_observed = level_cochleagram(waveform)
            h1 = warmed(h1, level_observed, level_cochleagram, inference, f"{percent:g}%, one source")
            if two_source_start != "direct":
                h2 = warmed(
                    h2, level_observed, level_cochleagram, inference, f"{percent:g}%, harmonic plus whistle"
                )
        generator = torch.Generator().manual_seed(seed)
        r1 = fit(h1, observed, model, inference, seed, status(f"{percent:g}%, one source"), generator, sigma)
        report = status(f"{percent:g}%, harmonic plus whistle")
        r2 = fit(h2, observed, model, inference, seed, report, generator, sigma)
        e1, e2 = r1.evidence, r2.evidence
        odds_laplace = r2.log_posterior_laplace - r1.log_posterior_laplace
        odds_is = r2.log_posterior_importance - r1.log_posterior_importance
        emit(
            f"{percent:7g}  {e1.laplace:13.1f}  {e1.importance:8.1f}  {e1.effective_sample_size:4.0f}"
            f"  {e2.laplace:13.1f}  {e2.importance:8.1f}  {e2.effective_sample_size:4.0f}"
            f"  {odds_laplace:16.1f}  {odds_is:11.1f}  {time.perf_counter() - start:7.1f}"
            + (variational_columns(r1, r2) if inference.variational_steps else ""),
            flush=True,
        )
        if model.harmonic.sparse_spectrum:
            for name, result in [("one source", r1), ("two sources", r2)]:
                emit(f"         {name}:")
                emit("\n".join(mode_lines(result, "           ")))
        if report_fits:
            emit("\n".join(fit_lines("one", one, r1, number) + fit_lines("two", two, r2, number)), flush=True)
        if e1.floored_eigenvalues or e2.floored_eigenvalues:
            emit(
                "         note: floored Hessian eigenvalues"
                f" H1 {e1.floored_eigenvalues}, H2 {e2.floored_eigenvalues}"
            )
        results[percent] = (r1, r2)
    return results


def values(results: dict[float, tuple[Any, Any]]) -> dict[str, float | int]:
    """Every number of the fits, at full precision, named ``<hypothesis>.<quantity>`` with
    hypothesis ``one`` or ``two`` (no run times); for one mistuning."""
    ((r1, r2),) = results.values()
    out: dict[str, float | int] = {}
    for hypothesis, result in (("one", r1), ("two", r2)):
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


# milestone (a)'s four conditions (f0 [Hz], mistuned harmonic) at 0 to 30% in steps of 5, as in A07
# and A08 (tools/run_seeds.py)
CONDITIONS: tuple[dict[str, Any], ...] = tuple(
    {"f0": f0, "harmonic": number, "percent": percent}
    for f0, number in ((100.0, 1), (200.0, 2), (200.0, 3), (400.0, 3))
    for percent in (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0)
)


def job_name(condition: dict[str, Any], seed: int) -> str:
    return f"{condition['f0']:g}Hz-h{condition['harmonic']}-p{condition['percent']:g}-seed{seed}"


def run_job(recipe: Recipe, job: Job, out: IO[str]) -> dict[str, float | int]:
    c = job.condition
    inference = recipe.inference
    assert isinstance(inference, Inference)
    results = run(c["f0"], c["harmonic"], [c["percent"]], recipe.model, inference, job.seed, out)
    return values(results)


# listeners' thresholds [% of f0]: geometric mean of the listeners of Moore, Glasberg & Peters
# (1986) in the paper's Fig. 7D (left), read by pixel (results/mistuned-harmonic.md)
LISTENERS = {(100.0, 1): 4.6, (200.0, 2): 1.9, (200.0, 3): 1.6, (400.0, 3): 1.4}

TEST = ReferenceTest(
    number=1,
    name="mistuned harmonic",
    reference="Moore, Glasberg & Peters (1986), as shown in the paper's Fig. 7D: about 1-5% of f0",
    rule="Thresholds in the same rank order as listeners' (Spearman correlation, as the paper "
    "uses), and the 100 Hz, harmonic 1 threshold within 2x of listeners'",
    reading="Thresholds by Eqn 2 from the mean log odds over seeds; same rank order means a "
    "Spearman correlation of 1 with the listeners' thresholds over the four conditions; within "
    "2x means between half and twice the listeners' 4.6%.",
)


def by_condition(
    recipe: Recipe, outputs: dict[str, dict[str, float | int]]
) -> dict[tuple[float, int], dict[float, list[float]]]:
    """From stored job outputs, the log odds of two sources over one (variational importance
    estimate plus structure prior), one entry per seed, by (f0, harmonic) and then percent."""
    odds: dict[tuple[float, int], dict[float, list[float]]] = {}
    for job in recipe.jobs():
        if job.name in outputs:
            c, v = job.condition, outputs[job.name]
            by_percent = odds.setdefault((c["f0"], c["harmonic"]), {})
            by_percent.setdefault(c["percent"], []).append(log_posterior(v, "two") - log_posterior(v, "one"))
    return odds


def analyze(recipe: Recipe, outputs: dict[str, dict[str, float | int]]) -> Analysis:
    """Mean log odds of two sources over one at each mistuning, each condition's threshold (Eqn 2),
    and reference test 1."""
    odds = by_condition(recipe, outputs)
    percents = sorted({c["percent"] for c in recipe.conditions})
    conditions = sorted({(c["f0"], c["harmonic"]) for c in recipe.conditions})
    thresholds: dict[tuple[float, int], float] = {}
    rows = []
    conclusions = []
    for condition in conditions:
        means = {p: mean(found) for p, found in odds.get(condition, {}).items()}
        name = f"{condition[0]:g}/{condition[1]}"
        conclusions += [c for p in percents if p in means for c in sign(f"{name} {p:g}%", means[p])]
        complete = all(len(odds.get(condition, {}).get(p, [])) == len(recipe.seeds) for p in percents)
        if complete:
            thresholds[condition] = threshold(
                percents, probability_from_log_odds([means[p] for p in percents])
            )

            def bracket(shift: float, means: dict[float, float] = means) -> str:
                found = threshold(percents, probability_from_log_odds([means[p] + shift for p in percents]))
                below = max((p for p in percents if p <= found), default=percents[0])
                above = min((p for p in percents if p > found), default=percents[-1])
                return f"{below:g} to {above:g}%"

            conclusions.append(Conclusion(f"{name} threshold", bracket(0.0), shift_margin(bracket)))
        shown = thresholds.get(condition)
        rows.append(
            [f"{condition[0]:g}/{condition[1]}"]
            + [signed(means.get(p, math.nan)) for p in percents]
            + [f"{shown:.1f}" if shown is not None else "", f"{LISTENERS[condition]:g}"]
        )
    text = table(["Condition"] + [f"{p:g}%" for p in percents] + ["Threshold (%)", "Listeners (%)"], rows)
    notes = (
        "Log odds of two sources over one (variational importance estimate plus structure prior; "
        "positive favors two sources), mean over seeds. Threshold: Eqn 2 on the mean log odds; "
        f"{percents[-1]:g}% means two sources were never preferred (not measurable).",
    )
    if len(thresholds) < len(LISTENERS):
        verdict = Verdict(
            TEST,
            None,
            f"thresholds for {len(thresholds)} of {len(LISTENERS)} conditions (all mistunings, all seeds)",
        )
    else:
        keys = sorted(LISTENERS)
        rho = spearman([thresholds[k] for k in keys], [LISTENERS[k] for k in keys])
        low = thresholds[(100.0, 1)]
        listener = LISTENERS[(100.0, 1)]
        within = listener / 2 <= low <= 2 * listener
        verdict = Verdict(
            TEST,
            rho > 1 - 1e-9 and within,
            f"Spearman correlation with listeners {rho:.2f} (needs 1); 100/1 threshold {low:.1f}% "
            f"against listeners' {listener:g}% (needs {listener / 2:g} to {2 * listener:g}).",
        )
    return Analysis(
        text,
        notes,
        (verdict,),
        with_verdicts(conclusions, (verdict,), lambda c: c.name.endswith("threshold")),
    )


A08 = Recipe(
    id="A08",
    title="Mistuned harmonic over seeds, on the default model",
    conditions=CONDITIONS,
    model=Model.default(),
    inference=Inference(steps=15000, tolerance=0.5, samples=128, variational_steps=2000),
    seeds=tuple(range(10)),
    run_job=run_job,
    job_name=job_name,
    quick_conditions=(
        {"f0": 200.0, "harmonic": 3, "percent": 10.0},
        {"f0": 100.0, "harmonic": 1, "percent": 25.0},
    ),
    tests=(TEST,),
    analyze=analyze,
)

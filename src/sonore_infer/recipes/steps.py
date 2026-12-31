"""The steps every scene recipe is made of (design model-library K11).

A recipe module gives four functions with the same names and arguments:

- ``stimulus(condition)``: the waveform of one condition;
- ``hypotheses(condition, model)``: the :class:`Hypothesis` values compared on it;
- ``fit(hypothesis, observed, model, inference, seed)``: one hypothesis fitted, a
  :class:`~sonore_infer.scene.SceneResult`;
- ``compare(results)``: the log odds of each hypothesis against the recipe's reference.

An online recipe (O01, O03, N03) gives the same four, with :class:`OnlineHypothesis` values,
and its ``fit`` runs one hypothesis online over the waveform, returning its
:class:`~sonore_infer.online.OnlineStep` at each window end.

The command line (``run_job``) and a notebook call the same four; the text a job writes is made
from their results by the recipe's own formatter. :func:`fit` and :func:`log_odds` here are the
shared versions the recipes use.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import torch

from sonore_infer.model import Model
from sonore_infer.modes import evaluate_modes, with_sparse_starts
from sonore_infer.online import WhistleSpec
from sonore_infer.recipes import Inference
from sonore_infer.scene import Scene, SceneResult, evaluate

ESTIMATES = ("laplace", "importance", "elbo", "variational")


class OnlineHypothesis(NamedTuple):
    """One hypothesis of an online recipe (O01, O03, N03): its ``name`` and its whistle
    ``sources``, each with the tones it is started from (see :mod:`sonore_infer.online`)."""

    name: str
    sources: tuple[WhistleSpec, ...]


class Hypothesis(NamedTuple):
    """One hypothesis about what made a sound: its ``name``, its ``scene`` (the sources it
    contains, with their priors) and the ``starts`` its fit begins from (one dict of latent
    values per start)."""

    name: str
    scene: Scene
    starts: list[dict[str, torch.Tensor]]


def online_likelihood_sd(model: Model, cochleagram: Any) -> float | torch.Tensor:
    """The likelihood SD an online run of ``model`` uses with its observation ``cochleagram``
    (``model.observation()``): ``model.noise.sigma_db``, or one SD per channel with spectral
    dominance. The online code scores the cochleagram alone, so a model with the correlogram
    term stops here instead of running without it."""
    if model.noise.correlogram != "none":
        raise NotImplementedError("online runs score the cochleagram only, not the correlogram term")
    return model.likelihood_sd(cochleagram)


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
    """Fit ``hypothesis`` to the ``observed`` representation (``model.observation()`` of the
    stimulus) with ``inference``'s budget, the random numbers seeded by ``seed``, or drawn from
    ``generator`` when one is given (a recipe that fits several hypotheses from one generator,
    as A08 does, passes it). ``sigma`` overrides the model's likelihood SD (the correlogram
    term's SD depends on the observation; see :meth:`~sonore_infer.model.Model.likelihood_sd`).

    The best mode of the starts is kept, and its evidence estimated (Laplace, importance
    sampling and, with ``inference.variational_steps``, variational). With the model's sparse
    spectra, each start is also tried with its weak harmonics absent, and every distinct mode
    is kept (see :mod:`sonore_infer.modes`)."""
    cochleagram = model.observation()
    starts: list[dict[str, Any]] = list(hypothesis.starts)
    evaluator: Callable[..., Any] = evaluate
    if model.harmonic.sparse_spectrum:
        starts = with_sparse_starts(hypothesis.scene, starts)
        evaluator = evaluate_modes
    result: SceneResult = evaluator(
        hypothesis.scene,
        starts,
        observed,
        cochleagram,
        steps=inference.steps,
        n_samples=inference.samples,
        generator=generator if generator is not None else torch.Generator().manual_seed(seed),
        variational_steps=inference.variational_steps,
        tolerance=inference.tolerance,
        sigma=sigma if sigma is not None else model.likelihood_sd(cochleagram),
        report=report,
    )
    return result


def log_posterior(result: SceneResult, estimate: str) -> float:
    """The unnormalized log posterior of a fitted hypothesis by ``estimate`` (one of
    :data:`ESTIMATES`): its evidence estimate plus its structure prior."""
    if estimate not in ESTIMATES:
        raise ValueError(f"estimate must be one of {ESTIMATES}, not {estimate!r}")
    value: float = getattr(result, f"log_posterior_{estimate}")
    return value


def log_odds(
    results: Mapping[str, SceneResult], reference: Callable[[str], bool], estimate: str
) -> dict[str, float]:
    """Each hypothesis's log posterior minus the best of those ``reference`` picks by name;
    positive favors the hypothesis. The reference hypotheses themselves are left out; empty if
    there is none."""
    best = [log_posterior(r, estimate) for name, r in results.items() if reference(name)]
    if not best:
        return {}
    top = max(best)
    return {name: log_posterior(r, estimate) - top for name, r in results.items() if not reference(name)}

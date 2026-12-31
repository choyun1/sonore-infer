"""Point estimates by gradient ascent on the likelihood (design-v1.md, D5, first step).

A hypothesis is a function from named parameter tensors to a waveform. The
fit maximizes the Gaussian log likelihood of the observed cochleagram with
Adam, from a given initialization, optionally plus a log prior (then the
result is the posterior mode). The best log likelihoods of hypotheses with
different numbers of parameters are not comparable as evidence: the larger
hypothesis can only do as well or better (App. B.1.1 of Cusimano et al.,
2024). :mod:`sonore_infer.evidence` turns the posterior modes into
marginal likelihoods, which are.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from sonore_infer.cochleagram import Cochleagram, gaussian_log_likelihood


@dataclass
class FitResult:
    params: dict[str, torch.Tensor]
    log_likelihood: float
    history: list[float] = field(default_factory=list)


def fit(
    render: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    init: dict[str, torch.Tensor],
    observed: torch.Tensor,
    cochleagram: Cochleagram,
    *,
    learning_rates: dict[str, float],
    steps: int = 300,
    sigma: float | torch.Tensor = 10.0,
    log_prior: Callable[[dict[str, torch.Tensor]], torch.Tensor] | None = None,
    patience: int | None = None,
    tolerance: float = 1.0,
    log_likelihood: Callable[[dict[str, torch.Tensor]], torch.Tensor] | None = None,
) -> FitResult:
    """Maximize ``log p(observed | render(params))`` over ``params`` with Adam.

    ``init`` gives each parameter's starting value and ``learning_rates``
    its step size (Adam's steps are roughly that size in the parameter's own
    units, so dB and log-frequency parameters want different ones). Returns
    the parameters with the best objective seen, which is evaluated before
    every step. With ``log_prior``, the objective is the log likelihood plus
    the log prior, and ``log_likelihood`` in the result holds that sum.

    With ``patience``, ``steps`` is a maximum: the fit stops once the best
    objective has risen by less than ``tolerance`` over the last ``patience``
    steps.

    ``log_likelihood``, if given, replaces the Gaussian likelihood of the rendered cochleagram
    (``render``, ``observed`` and ``cochleagram`` are then unused): a scene with noise sources
    scored by their expected cochleagram passes :meth:`~sonore_infer.scene.Scene.log_likelihood`
    (design noise-source U4).
    """
    params = {name: value.detach().clone().requires_grad_() for name, value in init.items()}
    optimizer = torch.optim.Adam([{"params": [params[name]], "lr": learning_rates[name]} for name in params])
    best = FitResult({name: value.detach().clone() for name, value in params.items()}, float("-inf"))
    for _ in range(steps + 1):
        optimizer.zero_grad()
        objective = (
            gaussian_log_likelihood(observed, cochleagram(render(params)), sigma)
            if log_likelihood is None
            else log_likelihood(params)
        )
        if log_prior is not None:
            objective = objective + log_prior(params)
        value = objective.item()
        best.history.append(value)
        if value > best.log_likelihood:
            best.log_likelihood = value
            best.params = {name: tensor.detach().clone() for name, tensor in params.items()}
        if patience is not None and len(best.history) > patience:
            if best.log_likelihood - max(best.history[:-patience]) < tolerance:
                break
        (-objective).backward()
        optimizer.step()
    return best

"""Marginal likelihoods of hypotheses, for enumerative inference (design-v1.md, D5).

Comparing hypotheses with different numbers of parameters needs the
marginal likelihood ``p(sound | H) = integral of p(sound | theta, H) p(theta | H)``,
not the best fit [App. B.1.1 of Cusimano et al., 2024]. Two estimates are
given, from the posterior mode ``theta*`` found by :func:`sonore_infer.fit.fit`
with the prior included:

- **Laplace**: a Gaussian fitted at the mode, ``log p(sound, theta*) +
  d/2 log 2 pi - 1/2 log det H``, with ``H`` the Hessian of the negative
  log joint density.
- **Importance sampling** with that Gaussian as the proposal, which is
  unbiased for ``p(sound | H)`` and checks the Laplace estimate. Its
  effective sample size says how well the proposal covers the posterior.

The paper used variational inference followed by importance sampling
[App. B.3]. :func:`variational_evidence` does the same: a Gaussian is fitted
to the posterior by maximizing the evidence lower bound (ELBO), then used as
the importance-sampling proposal. It is slower than Laplace but does not
assume the posterior is a smooth peak, which matters where the likelihood is
rugged (milestone (b): small changes to an f0 trajectory shift the relative
phase of harmonics sharing a cochleagram channel, so the curvature at the
mode changes sign from point to point).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import torch


def flatten(
    params: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, Callable[[torch.Tensor], dict[str, torch.Tensor]]]:
    """One vector holding every parameter, and the function that splits it back into a dict."""
    names = list(params)
    shapes = [params[name].shape for name in names]
    sizes = [params[name].numel() for name in names]
    vector = torch.cat([params[name].reshape(-1) for name in names])

    def unflatten(flat: torch.Tensor) -> dict[str, torch.Tensor]:
        pieces = torch.split(flat, sizes)
        return {name: piece.reshape(shape) for name, piece, shape in zip(names, pieces, shapes, strict=True)}

    return vector, unflatten


@dataclass
class Evidence:
    """What :func:`log_evidence` returns: the Laplace and importance-sampling
    estimates of ``log p(sound | H)``, the effective sample size of the
    ``n_samples`` importance draws, ``log p(sound, theta*)`` at the mode, and how
    many Hessian eigenvalues were raised to ``min_eigenvalue``. ``draws`` and
    ``log_weights`` are the importance draws themselves (as parameter dicts) and
    their log weights, so that posterior draws can be picked from them by weight
    (design listening-samples V4)."""

    laplace: float
    importance: float
    effective_sample_size: float
    n_samples: int
    log_joint_at_mode: float
    floored_eigenvalues: int
    draws: list[dict[str, torch.Tensor]] = field(default_factory=list, repr=False)
    log_weights: torch.Tensor | None = field(default=None, repr=False)


def log_evidence(
    log_joint: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    mode: dict[str, torch.Tensor],
    *,
    n_samples: int = 128,
    generator: torch.Generator | None = None,
    min_eigenvalue: float = 1e-6,
) -> Evidence:
    """Laplace and importance-sampling estimates of ``log p(sound | H)``.

    ``log_joint`` maps parameters to ``log p(sound | theta) + log p(theta)``;
    ``mode`` is where it peaks. Eigenvalues of the Hessian below
    ``min_eigenvalue`` (a mode that is not quite a maximum, or a flat
    direction) are raised to it, and how many were is reported.
    """
    vector, unflatten = flatten({name: value.detach() for name, value in mode.items()})

    def flat_log_joint(flat: torch.Tensor) -> torch.Tensor:
        return log_joint(unflatten(flat))

    peak = flat_log_joint(vector).item()
    hessian = torch.autograd.functional.hessian(lambda flat: -flat_log_joint(flat), vector)
    hessian = 0.5 * (hessian + hessian.T)
    eigenvalues, eigenvectors = torch.linalg.eigh(hessian)
    floored = int((eigenvalues < min_eigenvalue).sum())
    eigenvalues = eigenvalues.clamp_min(min_eigenvalue)
    dimension = vector.numel()
    laplace = peak + 0.5 * dimension * math.log(2 * math.pi) - 0.5 * eigenvalues.log().sum().item()

    covariance = eigenvectors @ torch.diag(1 / eigenvalues) @ eigenvectors.T
    covariance = 0.5 * (covariance + covariance.T)
    proposal = torch.distributions.MultivariateNormal(vector, covariance_matrix=covariance)
    if generator is not None:
        draws = (
            vector
            + torch.randn(n_samples, dimension, generator=generator, dtype=vector.dtype)
            @ torch.linalg.cholesky(covariance).T
        )
    else:
        draws = proposal.sample((n_samples,))

    def log_weight(draw: torch.Tensor) -> torch.Tensor:
        # a draw far outside the prior's support can make the model itself
        # fail (an overflowing f0, say); it carries no weight
        try:
            return flat_log_joint(draw) - proposal.log_prob(draw)
        except ValueError:
            return torch.tensor(-math.inf, dtype=vector.dtype)

    with torch.no_grad():
        log_weights = torch.stack([log_weight(draw) for draw in draws])
    finite = torch.isfinite(log_weights)
    log_weights = torch.where(finite, log_weights, torch.full_like(log_weights, -math.inf))
    importance = (torch.logsumexp(log_weights, 0) - math.log(n_samples)).item()
    normalized = torch.softmax(log_weights, 0)
    effective = (1 / (normalized**2).sum()).item()
    return Evidence(
        laplace, importance, effective, n_samples, peak, floored, [unflatten(d) for d in draws], log_weights
    )


@dataclass
class VariationalEvidence:
    """What :func:`variational_evidence` returns: the ELBO (mean of the last
    tenth of the steps), the importance-sampling estimate of ``log p(sound | H)``
    and its effective sample size over ``n_samples`` draws, the ELBO at
    every step, and, as in :class:`Evidence`, the importance draws and their
    log weights. ``dropped_draws`` counts the draws, in the fit and in importance
    sampling, that fell outside the prior's support; when there were any, ``elbo``
    is instead :func:`restricted_elbo` of the importance draws."""

    elbo: float
    importance: float
    effective_sample_size: float
    n_samples: int
    elbo_history: list[float]
    draws: list[dict[str, torch.Tensor]] = field(default_factory=list, repr=False)
    log_weights: torch.Tensor | None = field(default=None, repr=False)
    dropped_draws: int = 0


def variational_evidence(
    log_joint: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    mode: dict[str, torch.Tensor],
    *,
    steps: int = 2000,
    learning_rate: float = 0.01,
    n_draws: int = 10,
    n_samples: int = 256,
    generator: torch.Generator | None = None,
    min_eigenvalue: float = 1e-2,
    report: Callable[[str], None] | None = None,
) -> VariationalEvidence:
    """ELBO and importance-sampling estimates of ``log p(sound | H)`` from a fitted Gaussian.

    The Gaussian ``q`` is fitted in coordinates whitened by the Laplace
    approximation at ``mode`` (absolute eigenvalues of the Hessian, raised to
    at least ``min_eigenvalue``): ``theta = mode + W z``, with ``z`` Gaussian
    with its own mean and independent scales, fitted by Adam on the ELBO with
    ``n_draws`` reparameterized draws per step. Draws outside the prior's
    support (log joint -inf) are left out of a step's average, and that step's
    estimate is then :func:`restricted_elbo`. ``elbo`` is the mean of the last
    tenth of the steps' estimates, a lower bound on the log evidence up to noise,
    when no draw fell outside the support; otherwise it is :func:`restricted_elbo`
    of the importance draws (issue #242). ``importance`` uses ``q`` as the proposal.
    ``report``, if given, receives a progress message every tenth of the steps.
    """
    vector, unflatten = flatten({name: value.detach() for name, value in mode.items()})

    def flat_log_joint(flat: torch.Tensor) -> torch.Tensor:
        return log_joint(unflatten(flat))

    dimension = vector.numel()
    hessian = torch.autograd.functional.hessian(lambda flat: -flat_log_joint(flat), vector)
    eigenvalues, eigenvectors = torch.linalg.eigh(0.5 * (hessian + hessian.T))
    curvature = eigenvalues.abs().clamp_min(min_eigenvalue)
    whitening = eigenvectors * curvature.rsqrt()
    log_det_whitening = -0.5 * curvature.log().sum().item()
    mean = torch.zeros(dimension, dtype=vector.dtype, requires_grad=True)
    log_scale = torch.zeros(dimension, dtype=vector.dtype, requires_grad=True)
    optimizer = torch.optim.Adam([mean, log_scale], lr=learning_rate)
    gaussian_entropy = 0.5 * dimension * (1 + math.log(2 * math.pi)) + log_det_whitening
    history: list[float] = []
    dropped_draws = 0  # draws outside the prior's support, in the fit and in importance sampling
    for step in range(steps):
        if report and step % max(1, steps // 10) == 0:
            report(f"variational fit, step {step}/{steps}")
        optimizer.zero_grad()
        noise = torch.randn(n_draws, dimension, generator=generator, dtype=vector.dtype)
        draws = vector + (mean + noise * log_scale.exp()) @ whitening.T
        values: list[torch.Tensor] = []
        kept: list[int] = []
        for index, draw in enumerate(draws):
            value = flat_log_joint(draw)  # evaluated once; a draw outside the support is left out
            if math.isfinite(value.item()):
                values.append(value)
                kept.append(index)
        if not values:
            dropped_draws += n_draws
            continue
        if len(values) == n_draws:
            elbo = torch.stack(values).mean() + log_scale.sum() + gaussian_entropy
        else:
            # some draws fell outside the prior's support: the bound of q restricted to it
            # (see restricted_elbo); its gradient in the mean and scales is the same as above
            dropped_draws += n_draws - len(values)
            log_q = _log_q(noise[kept], log_scale, log_det_whitening)
            elbo = restricted_elbo(torch.stack(values) - log_q, n_draws)
        (-elbo).backward()
        optimizer.step()
        history.append(elbo.item())

    if report:
        report(f"importance sampling from the variational fit ({n_samples} samples)")
    with torch.no_grad():
        scale = log_scale.exp()
        noise = torch.randn(n_samples, dimension, generator=generator, dtype=vector.dtype)
        latent = mean + noise * scale
        log_q = _log_q(noise, log_scale, log_det_whitening)

        def log_weight(z: torch.Tensor, log_q_z: torch.Tensor) -> torch.Tensor:
            try:
                return flat_log_joint(vector + whitening @ z) - log_q_z
            except ValueError:
                return torch.tensor(-math.inf, dtype=vector.dtype)

        log_weights = torch.stack([log_weight(z, lq) for z, lq in zip(latent, log_q, strict=True)])
    finite = torch.isfinite(log_weights)
    log_weights = torch.where(finite, log_weights, torch.full_like(log_weights, -math.inf))
    importance = (torch.logsumexp(log_weights, 0) - math.log(n_samples)).item()
    effective = (1 / (torch.softmax(log_weights, 0) ** 2).sum()).item()
    dropped_draws += int((~finite).sum())
    if dropped_draws == 0:
        tail = history[-max(1, len(history) // 10) :]
        elbo_estimate = sum(tail) / len(tail)
    else:
        # The steps' estimates are conditioned on a step keeping a draw, and with ten draws
        # the fraction kept is a poor estimate of q's mass inside the support, so they can
        # exceed log Z (issue #242). The importance draws give the same bound from 256 draws.
        elbo_estimate = restricted_elbo(log_weights[finite], n_samples).item()
    draws = [unflatten(vector + whitening @ z) for z in latent]
    return VariationalEvidence(
        elbo_estimate, importance, effective, n_samples, history, draws, log_weights, dropped_draws
    )


def _log_q(noise: torch.Tensor, log_scale: torch.Tensor, log_det_whitening: float) -> torch.Tensor:
    """``log q(theta)`` at the draws ``theta = mode + W (mean + noise * scale)``:
    ``log N(z; mean, diag(scale^2)) - log |det W|``, one value per row of ``noise``."""
    dimension = noise.shape[-1]
    return (
        -0.5 * (noise**2).sum(-1)
        - log_scale.sum()
        - 0.5 * dimension * math.log(2 * math.pi)
        - log_det_whitening
    )


def restricted_elbo(log_ratios: torch.Tensor, n_drawn: int) -> torch.Tensor:
    """The ELBO of ``q`` restricted to the prior's support and renormalized (``q'``), from the
    ``log p - log q`` of the draws that fell inside it, out of ``n_drawn`` draws from ``q``.

    Where ``q`` puts mass outside the support its own ELBO is -inf, but ``q'`` is a proper
    distribution on the support, so its ELBO is a lower bound on log Z:
    ``ELBO(q') = E_q'[log p - log q] + log P_q(support)``. The kept draws are draws from
    ``q'``, and the mass is estimated by the fraction kept (whose log is biased low, which keeps
    the bound). -inf if no draw was kept."""
    if log_ratios.numel() == 0:
        return torch.tensor(-math.inf, dtype=torch.float64)
    return log_ratios.mean() + math.log(log_ratios.numel() / n_drawn)

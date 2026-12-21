"""A check on the evidence estimates by Markov chain Monte Carlo (design evidence-check X1-X8).

The evidence ``Z_H = p(sound | H)`` of :mod:`sonore_infer.evidence` is estimated from the
posterior mode and the Hessian there. This module estimates it without that assumption:

- :func:`nuts_chain` draws from the posterior ``p(theta | sound, H)`` with Pyro's No-U-Turn
  Sampler (NUTS), on unconstrained coordinates (X2);
- :func:`convergence` gives the checks of X6 on several chains: rank-normalized split R-hat,
  bulk effective sample size, divergences (Vehtari et al., 2021);
- :func:`bridge_evidence` turns the draws into ``log Z_H`` by bridge sampling (Meng & Wong,
  1996; Gronau et al., 2017), with its standard error (Fruhwirth-Schnatter, 2004) (X3);
- :func:`product_space` estimates log odds between hypotheses by Carlin & Chib's (1995)
  product-space sampler, with Gaussian pseudo-priors and a working prior over hypotheses that
  is divided out afterwards (X3, X4).

Every method works on a :class:`Target`: a log density on a flat vector of unconstrained
coordinates, ``log p(sound, theta | H)`` plus the log Jacobian of the change of coordinates,
so that it integrates to the same ``Z_H``. :func:`scene_target` makes one from a
:class:`~sonore_infer.scene.Scene`; nothing here reads a prior's value (X1). This is a check,
not the default evidence method (X1).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch

from sonore_infer.cochleagram import Cochleagram

Params = dict[str, torch.Tensor]


@dataclass
class Target:
    """A hypothesis's log density on ``dimension`` unconstrained coordinates.

    ``log_density`` gives ``log p(sound, theta | H)`` plus the log Jacobian of the change of
    coordinates (``-inf`` where the model cannot be evaluated, X "Foreseen problems" 5);
    ``to_vector`` maps the model's own parameters to the coordinates and ``to_params`` back.
    """

    log_density: Callable[[torch.Tensor], torch.Tensor]
    dimension: int
    to_vector: Callable[[Params], torch.Tensor] = field(repr=False, default=lambda p: p["x"])
    to_params: Callable[[torch.Tensor], Params] = field(repr=False, default=lambda x: {"x": x})


def safe(log_density: Callable[[torch.Tensor], torch.Tensor]) -> Callable[[torch.Tensor], torch.Tensor]:
    """``log_density`` with a failure of the model (a ``ValueError``, such as an overflowing
    f0, or a covariance that is not positive definite) or a NaN turned into ``-inf``, which
    NUTS rejects. The result still has a (zero) gradient with respect to its input, so NUTS can
    carry on."""

    def wrapped(x: torch.Tensor) -> torch.Tensor:
        try:
            value = log_density(x)
        except (ValueError, torch.linalg.LinAlgError):
            return x.sum() * 0.0 - math.inf
        if torch.isnan(value):
            return x.sum() * 0.0 - math.inf
        return value

    return wrapped


def scene_target(
    scene: object,
    observed: torch.Tensor,
    cochleagram: Cochleagram,
    sigma: float | torch.Tensor = 10.0,
    *,
    at: Params,
    whiten: bool = False,
    recenter: bool = False,
) -> Target:
    """The :class:`Target` of ``scene``'s posterior given ``observed``.

    Built from :meth:`Scene.model` with Pyro's own transforms to unconstrained coordinates
    (bounded uniform priors through a scaled logistic), whose log Jacobians Pyro adds. With
    ``whiten``, the Gaussian-process deviations and spectra are sampled as standard normals
    (X2). Pyro's set-up pass evaluates the model at ``at`` (the scene's parameters, such as the
    fit's start or mode) rather than at a draw from the prior, which can fail (a prior draw of
    a very low f0 makes the spectrum's covariance singular). ``to_vector`` and ``to_params``
    convert between the scene's parameters (as
    :meth:`Scene.log_joint` takes them) and the coordinates.

    With ``recenter``, each trajectory (a mean plus Gaussian-process deviations, such as a
    harmonic's f0 or level) gets coordinates in which moving the mean leaves the trajectory
    where it is. The deviations' prior lets their constant part move freely (a constant offset
    with a standard deviation of 5.9 ERB for f0), so in Pyro's coordinates the mean and that
    constant part form a long ridge: the data fix only their sum, and the logistic transform
    of the bounded mean bends it. NUTS crossed it slowly in the B05 pilot (split R-hat 2.0 on
    the octave's one-note hypothesis). Here the deviation coordinate is
    ``deviation + (mean - c)``, with ``c`` the mean at ``at``; the trajectory then depends on the
    deviation coordinate alone, and moving along the mean coordinate changes only the prior.
    The map from these coordinates to Pyro's is triangular with ones on its diagonal, so its
    Jacobian is 1 and the density is unchanged. Only with plain (not whitened) coordinates.
    """
    if whiten and recenter:
        raise ValueError("recenter works on plain coordinates only")
    import pyro
    from pyro.infer.autoguide.initialization import init_to_value
    from pyro.infer.mcmc.util import initialize_model

    sigma_value = sigma

    def model() -> Params:
        return scene.model(observed, cochleagram, sigma_value, whiten=whiten)  # type: ignore[attr-defined]

    pyro.clear_param_store()
    with pyro.validation_enabled(False):
        init, potential_fn, transforms, _ = initialize_model(
            model, max_plate_nesting=0, init_strategy=init_to_value(values=_sites(scene, at, whiten))
        )
    names = sorted(init)
    shapes = [init[name].shape for name in names]
    sizes = [init[name].numel() for name in names]

    def split(x: torch.Tensor) -> Params:
        return {n: p.reshape(s) for n, p, s in zip(names, torch.split(x, sizes), shapes, strict=True)}

    # each trajectory's (mean, deviation) site names, and the mean at ``at``
    pairs = (
        [
            (name, name.removesuffix("_mean") + "_deviation")
            for name in names
            if name.endswith("_mean") and name.removesuffix("_mean") + "_deviation" in init
        ]
        if recenter
        else []
    )
    centers = {mean: transforms[mean].inv(init[mean]).detach() for mean, _ in pairs}

    def to_pyro(unconstrained: Params, sign: float) -> Params:
        # sign -1: recentered -> Pyro's coordinates; +1: Pyro's -> recentered
        out = dict(unconstrained)
        for mean, deviation in pairs:
            shift = transforms[mean].inv(unconstrained[mean]) - centers[mean]
            out[deviation] = unconstrained[deviation] + sign * shift
        return out

    def log_density(x: torch.Tensor) -> torch.Tensor:
        with pyro.validation_enabled(False):
            return -potential_fn(to_pyro(split(x), -1.0))

    def to_vector(params: Params) -> torch.Tensor:
        sites = _sites(scene, params, whiten)
        unconstrained = {n: transforms[n](sites[n]) for n in names}
        recentered = to_pyro(unconstrained, 1.0)
        return torch.cat([recentered[n].reshape(-1) for n in names]).detach()

    def to_params(x: torch.Tensor) -> Params:
        unconstrained = to_pyro(split(x), -1.0)
        constrained = {n: transforms[n].inv(v) for n, v in unconstrained.items()}
        return _from_sites(scene, constrained, whiten)

    return Target(safe(log_density), sum(sizes), to_vector, to_params)


def _walk(scene: object, values: Params, whiten: bool, forward: bool) -> Params:
    """Run the scene's programs with the given values, converting each Gaussian deviation
    between its own value and its whitened value (``forward``: own -> whitened)."""
    out: Params = {}
    found: Params = {}

    def sample(name: str, distribution: torch.distributions.Distribution, term: int) -> torch.Tensor:
        if whiten and isinstance(distribution, torch.distributions.MultivariateNormal):
            loc, scale_tril = distribution.loc, distribution.scale_tril
            if forward:
                value = values[name]
                white = torch.linalg.solve_triangular(
                    scale_tril, (value - loc).unsqueeze(-1), upper=False
                ).squeeze(-1)
                out[f"{name}_white"] = white
            else:
                white = values[f"{name}_white"]
                value = loc + (scale_tril @ white.unsqueeze(-1)).squeeze(-1)
                out[name] = value
            found[name] = value
            return value
        value = values[name]
        out[name] = value
        found[name] = value
        return value

    for source in scene.sources:  # type: ignore[attr-defined]
        source.program(sample, scene.timing)  # type: ignore[attr-defined]
    return out if forward else found


def _sites(scene: object, params: Params, whiten: bool) -> Params:
    return _walk(scene, params, whiten, forward=True) if whiten else dict(params)


def _from_sites(scene: object, sites: Params, whiten: bool) -> Params:
    return _walk(scene, sites, whiten, forward=False) if whiten else dict(sites)


@dataclass
class Chain:
    """One NUTS chain: its kept ``draws`` (one row per draw, in the target's coordinates), the
    log density at each, the divergent transitions after warm-up, the gradient evaluations each
    kept draw took, how many draws hit the maximum tree depth, the adapted step size, and the
    warm-up and sampling times [s]."""

    draws: torch.Tensor
    log_density: torch.Tensor
    divergences: int
    gradients: list[int]
    at_max_depth: int
    step_size: float
    warmup_seconds: float
    seconds: float


def nuts_chain(
    target: Target,
    start: torch.Tensor,
    *,
    warmup: int = 1000,
    draws: int = 1000,
    max_tree_depth: int = 8,
    dense_mass: bool = True,
    seed: int = 0,
    report: Callable[[str], None] | None = None,
) -> Chain:
    """One NUTS chain on ``target`` from ``start`` (X2): ``warmup`` steps adapting the step size
    and the (dense) mass matrix, then ``draws`` kept draws. ``report``, if given, receives a
    progress line every tenth of the steps."""
    import pyro
    from pyro.infer.mcmc import NUTS

    pyro.set_rng_seed(seed)
    counter = [0]

    def potential(z: dict[str, torch.Tensor]) -> torch.Tensor:
        counter[0] += 1
        return -target.log_density(z["x"])

    kernel = NUTS(
        potential_fn=potential,
        full_mass=dense_mass,
        max_tree_depth=max_tree_depth,
        adapt_step_size=True,
        adapt_mass_matrix=True,
    )
    kernel.initial_params = {"x": start.detach().clone()}
    kernel.setup(warmup)
    params = kernel.initial_params
    kept, densities, gradients = [], [], []
    at_max = 0
    total = warmup + draws
    begin = time.perf_counter()
    warmup_seconds = 0.0
    for step in range(total):
        if report and step % max(1, total // 10) == 0:
            report(f"NUTS step {step}/{total}, step size {kernel.step_size:.3g}")
        before = counter[0]
        with pyro.validation_enabled(False):
            params = kernel.sample(params)
        used = counter[0] - before
        if step == warmup - 1:
            warmup_seconds = time.perf_counter() - begin
        if step >= warmup:
            kept.append(params["x"].detach().clone())
            densities.append(-float(kernel._potential_energy_last))
            gradients.append(used)
            if used >= 2**max_tree_depth - 1:
                at_max += 1
    seconds = time.perf_counter() - begin - warmup_seconds
    return Chain(
        torch.stack(kept),
        torch.tensor(densities, dtype=start.dtype),
        len(kernel._divergences),
        gradients,
        at_max,
        float(kernel.step_size),
        warmup_seconds,
        seconds,
    )


def _rank_normalize(x: torch.Tensor) -> torch.Tensor:
    """Ranks over all chains and draws turned into standard-normal scores (Vehtari et al.,
    2021, Eqn 14); ``x`` has shape (chains, draws, parameters)."""
    from scipy.stats import norm, rankdata

    chains, n, d = x.shape
    flat = x.reshape(chains * n, d).numpy()
    ranks = rankdata(flat, axis=0)
    scores = norm.ppf((ranks - 3 / 8) / (chains * n + 1 / 4))
    return torch.as_tensor(scores, dtype=x.dtype).reshape(chains, n, d)


def _split(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[1] // 2
    return torch.cat([x[:, :half], x[:, half : 2 * half]], dim=0)


def _r_hat(x: torch.Tensor) -> torch.Tensor:
    """Gelman-Rubin R-hat of chains ``x`` (chains, draws, parameters), per parameter."""
    n = x.shape[1]
    within = x.var(dim=1).mean(dim=0)
    between = n * x.mean(dim=1).var(dim=0)
    return ((n - 1) / n + between / (n * within)).sqrt()


def effective_sample_size(x: torch.Tensor) -> torch.Tensor:
    """Effective sample size of chains ``x`` (chains, draws, parameters), per parameter, with
    Geyer's initial monotone sequence (as Pyro and Stan compute it)."""
    from pyro.ops.stats import effective_sample_size as ess

    return ess(x, chain_dim=0, sample_dim=1)


@dataclass
class Convergence:
    """X6's checks on several chains: the largest rank-normalized split R-hat (bulk and
    folded), the smallest bulk effective sample size, over parameters (and the log density),
    and the total divergences. ``r_hat_by_coordinate`` holds each coordinate's R-hat (the log
    density last), to see which parameters the chains disagree on."""

    r_hat: float
    bulk_ess: float
    divergences: int
    r_hat_by_coordinate: torch.Tensor | None = None

    @property
    def passed(self) -> bool:
        return self.r_hat <= 1.01 and self.bulk_ess >= 400 and self.divergences == 0


def convergence(chains: Sequence[Chain]) -> Convergence:
    """X6's convergence checks (Vehtari et al., 2021) on ``chains``, over every coordinate and
    the log density."""
    x = torch.stack([torch.cat([c.draws, c.log_density[:, None]], dim=1) for c in chains])
    split = _split(x)
    bulk = _rank_normalize(split)
    folded = _rank_normalize((split - split.flatten(0, 1).median(dim=0).values).abs())
    by_coordinate = torch.maximum(_r_hat(bulk), _r_hat(folded))
    bulk_ess = effective_sample_size(bulk).min().item()
    divergences = sum(c.divergences for c in chains)
    return Convergence(by_coordinate.max().item(), bulk_ess, divergences, by_coordinate)


def gaussian_of(draws: torch.Tensor, jitter: float = 1e-9) -> torch.distributions.MultivariateNormal:
    """The Gaussian with the mean and covariance of ``draws`` (one row per draw)."""
    mean = draws.mean(dim=0)
    centered = draws - mean
    covariance = centered.T @ centered / (draws.shape[0] - 1)
    covariance = 0.5 * (covariance + covariance.T)
    scale = covariance.diagonal().mean()
    covariance = covariance + jitter * scale * torch.eye(draws.shape[1], dtype=draws.dtype)
    return torch.distributions.MultivariateNormal(mean, covariance_matrix=covariance)


@dataclass
class BridgeEstimate:
    """What :func:`bridge_evidence` returns: ``log Z_H`` and its standard error, the iterations
    the bridge equation took, the posterior draws used (and their effective number) and the
    proposal draws, and how many proposal draws the model could not evaluate."""

    log_evidence: float
    standard_error: float
    iterations: int
    n_posterior: int
    effective_posterior: float
    n_proposal: int
    failed_proposals: int


def bridge_evidence(
    target: Target,
    chains: Sequence[Chain],
    *,
    n_proposal: int | None = None,
    generator: torch.Generator | None = None,
    tolerance: float = 1e-10,
    max_iterations: int = 1000,
) -> BridgeEstimate:
    """``log Z_H`` by bridge sampling from ``chains`` (X3).

    The first half of every chain's draws fits the Gaussian proposal ``g`` (their mean and
    covariance); the second half are the posterior draws of the bridge equation, solved by
    Meng & Wong's (1996) iteration with the optimal bridge function, as in Gronau et al.
    (2017). ``n_proposal`` draws from ``g`` (default: as many as posterior draws). As in
    Gronau et al.'s R package, the weight ``s1`` of the posterior draws uses their effective
    number (of the log density) rather than their count. The standard error of ``log Z`` is
    the square root of Fruhwirth-Schnatter's (2004) relative mean-squared error, with the
    autocorrelation of the posterior draws' term taken from its effective sample size.
    """
    half = min(c.draws.shape[0] for c in chains) // 2
    fit = torch.cat([c.draws[:half] for c in chains])
    posterior = torch.stack([c.draws[half : 2 * half] for c in chains])  # chains, draws, d
    posterior_density = torch.stack([c.log_density[half : 2 * half] for c in chains])
    proposal = gaussian_of(fit)
    n1 = posterior.shape[0] * posterior.shape[1]
    n2 = n_proposal or n1
    if generator is not None:
        noise = torch.randn(n2, target.dimension, generator=generator, dtype=fit.dtype)
        proposal_draws = proposal.loc + noise @ proposal.scale_tril.T
    else:
        proposal_draws = proposal.sample((n2,))
    with torch.no_grad():
        proposal_density = torch.stack([target.log_density(x) for x in proposal_draws])
    failed = int((~torch.isfinite(proposal_density)).sum())

    flat_posterior = posterior.reshape(n1, -1)
    with torch.no_grad():
        l1 = posterior_density.reshape(n1) - proposal.log_prob(flat_posterior)  # log q/g at posterior draws
        l2 = proposal_density - proposal.log_prob(proposal_draws)  # log q/g at proposal draws
    neff = min(float(effective_sample_size(posterior_density[:, :, None]).item()), float(n1))
    s1 = neff / (neff + n2)
    s2 = n2 / (neff + n2)
    shift = l1.median()
    e1 = (l1 - shift).exp()
    e2 = (l2 - shift).exp()  # 0 where the model failed
    r = torch.tensor(1.0, dtype=fit.dtype)
    iterations = 0
    while iterations < max_iterations:
        iterations += 1
        numerator = (e2 / (s1 * e2 + s2 * r)).mean()
        denominator = (1 / (s1 * e1 + s2 * r)).mean()
        new = numerator / denominator
        if (new.log() - r.log()).abs() < tolerance:
            r = new
            break
        r = new
    log_z = (r.log() + shift).item()

    # Fruhwirth-Schnatter (2004): relative mean-squared error of Z
    with torch.no_grad():
        p_g = (proposal_density - log_z).exp()  # posterior density at the proposal draws
        g_g = proposal.log_prob(proposal_draws).exp()
        p_p = (posterior_density - log_z).exp()
        g_p = proposal.log_prob(posterior).exp()
    f1 = p_g / (s1 * p_g + s2 * g_g)
    f2 = g_p / (s1 * p_p + s2 * g_p)
    f2_ess = float(effective_sample_size(f2[:, :, None]).item())
    term1 = f1.var() / f1.mean() ** 2 / n2
    term2 = f2.var() / f2.mean() ** 2 / max(f2_ess, 1.0)
    standard_error = float((term1 + term2).sqrt())
    return BridgeEstimate(log_z, standard_error, iterations, n1, neff, n2, failed)


@dataclass
class ProductSpaceEstimate:
    """What :func:`product_space` returns: each hypothesis's visits, its log posterior odds
    against hypothesis 0 (working prior divided out, structure prior included) and their
    standard errors (batch means), and each kernel's adapted step size."""

    visits: list[int]
    log_odds: list[float]
    standard_errors: list[float]
    step_sizes: list[float]
    seconds: float


def product_space(
    targets: Sequence[Target],
    starts: Sequence[torch.Tensor],
    pseudo_priors: Sequence[torch.distributions.MultivariateNormal],
    log_working_prior: Sequence[float],
    log_prior: Sequence[float],
    *,
    warmup: int = 1000,
    steps: int = 4000,
    max_tree_depth: int = 8,
    batches: int = 20,
    seed: int = 0,
    report: Callable[[str], None] | None = None,
) -> ProductSpaceEstimate:
    """Log posterior odds between hypotheses by Carlin & Chib's (1995) product space (X3, X4).

    Each hypothesis's NUTS kernel is first warmed up on its own (``warmup`` steps from its
    start). Then each of ``steps`` steps: the current hypothesis's parameters take one NUTS
    step, every other hypothesis's are drawn from its pseudo-prior, and the hypothesis is
    redrawn with probability proportional to
    ``pi(H_k) p(sound, theta_k | H_k) / g_k(theta_k)`` (the product of the other pseudo-prior
    densities is common to all ``k``). The visits estimate the posterior under the working
    prior ``pi``; the returned log odds replace it by ``log_prior`` (the structure prior). Their
    standard error is by batch means over ``batches`` blocks and the delta method.
    """
    import pyro
    from pyro.infer.mcmc import NUTS

    pyro.set_rng_seed(seed)
    kernels: list = []
    states: list[torch.Tensor] = []
    for target, start in zip(targets, starts, strict=True):

        def potential(z: dict[str, torch.Tensor], target: Target = target) -> torch.Tensor:
            return -target.log_density(z["x"])

        kernel = NUTS(potential_fn=potential, full_mass=True, max_tree_depth=max_tree_depth)
        kernel.initial_params = {"x": start.detach().clone()}
        kernel.setup(warmup)
        params = kernel.initial_params
        for step in range(warmup):
            if report and step % max(1, warmup // 5) == 0:
                report(f"warm-up of hypothesis {len(kernels)}: step {step}/{warmup}")
            with pyro.validation_enabled(False):
                params = kernel.sample(params)
        kernels.append(kernel)
        states.append(params["x"].detach().clone())

    k = 0
    fresh = [False] * len(targets)
    visits_by_step: list[int] = []
    begin = time.perf_counter()
    for step in range(steps):
        if report and step % max(1, steps // 10) == 0:
            report(
                f"product space step {step}/{steps}, visits so far {_counts(visits_by_step, len(targets))}"
            )
        kernel = kernels[k]
        if fresh[k]:
            kernel.clear_cache()
            fresh[k] = False
        with pyro.validation_enabled(False):
            states[k] = kernel.sample({"x": states[k]})["x"].detach().clone()
        for j, prior in enumerate(pseudo_priors):
            if j != k:
                states[j] = prior.sample()
                fresh[j] = True
        with torch.no_grad():
            weights = torch.tensor(
                [
                    log_working_prior[j]
                    + float(targets[j].log_density(states[j]))
                    - float(pseudo_priors[j].log_prob(states[j]))
                    for j in range(len(targets))
                ]
            )
        weights = torch.nan_to_num(weights, nan=-math.inf)
        new = int(torch.multinomial(torch.softmax(weights, 0), 1).item())
        if new != k:
            # the new hypothesis's parameters are the pseudo-prior draw just made
            fresh[new] = True
        k = new
        visits_by_step.append(k)
    seconds = time.perf_counter() - begin

    visits = _counts(visits_by_step, len(targets))
    indicators = torch.nn.functional.one_hot(torch.tensor(visits_by_step), len(targets)).double()
    log_odds, errors = [], []
    size = steps // batches
    batch_means = indicators[: size * batches].reshape(batches, size, -1).mean(dim=1)
    for j in range(len(targets)):
        if visits[j] == 0 or visits[0] == 0:
            log_odds.append(math.inf if visits[0] == 0 else -math.inf)
            errors.append(math.inf)
            continue
        p0, pj = visits[0] / steps, visits[j] / steps
        log_odds.append(
            math.log(pj / p0) - (log_working_prior[j] - log_working_prior[0]) + (log_prior[j] - log_prior[0])
        )
        # delta method: d log(pj/p0) = d pj / pj - d p0 / p0
        if j == 0:
            errors.append(0.0)
            continue
        per_batch = batch_means[:, j] / pj - batch_means[:, 0] / p0
        errors.append(float(per_batch.std() / math.sqrt(batches)))
    return ProductSpaceEstimate(visits, log_odds, errors, [float(k.step_size) for k in kernels], seconds)


def _counts(visits: list[int], n: int) -> list[int]:
    return [visits.count(j) for j in range(n)]

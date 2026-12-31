"""A check on the evidence estimates by Markov chain Monte Carlo (design evidence-check X1-X8).

The evidence ``Z_H = p(sound | H)`` of :mod:`sonore_infer.evidence` is estimated from the
posterior mode and the Hessian there. This module estimates it without that assumption:

- :func:`nuts_chain` draws from the posterior ``p(theta | sound, H)`` with Pyro's No-U-Turn
  Sampler (NUTS), on unconstrained coordinates, because it runs on the existing ``Scene.model()``
  with no second copy of the model (evidence-check.md, X2);
- :func:`convergence` gives the checks of X6 on several chains: rank-normalized split R-hat,
  bulk effective sample size, divergences (Vehtari et al., 2021);
- :func:`bridge_evidence` turns the draws into ``log Z_H`` by bridge sampling (Meng & Wong,
  1996; Gronau et al., 2017), with its standard error (Fruhwirth-Schnatter, 2004)
  (evidence-check.md, X3);
- :func:`product_space` estimates log odds between hypotheses by Carlin & Chib's (1995)
  product-space sampler, with Gaussian pseudo-priors and a working prior over hypotheses that
  is divided out afterwards, as a second check whose errors differ from the bridge's
  (evidence-check.md, X3 and X4);
- :func:`annealed_evidence` estimates ``log Z_H`` by annealing a cloud of particles from the
  Laplace Gaussian (:func:`laplace_gaussian`) to the posterior, for posteriors that NUTS
  chains cannot cross in a practical time (evidence-check.md, X9).

Every method works on a :class:`Target`: a log density on a flat vector of unconstrained
coordinates, ``log p(sound, theta | H)`` plus the log Jacobian of the change of coordinates,
so that it integrates to the same ``Z_H``. :func:`scene_target` makes one from a
:class:`~sonore_infer.scene.Scene`; nothing here reads a prior's value. This is a check,
not the default evidence method, so a disagreement is recorded and changes no result by itself
(evidence-check.md, X1).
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
    ``prior_draws(n, seed)``, where given, returns ``n`` draws from the prior in the same
    coordinates (one row each), for a starting distribution that covers the whole posterior.
    """

    log_density: Callable[[torch.Tensor], torch.Tensor]
    dimension: int
    to_vector: Callable[[Params], torch.Tensor] = field(repr=False, default=lambda p: p["x"])
    to_params: Callable[[torch.Tensor], Params] = field(repr=False, default=lambda x: {"x": x})
    prior_draws: Callable[[int, int], torch.Tensor] | None = field(repr=False, default=None)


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
    (evidence-check.md, X2). Pyro's set-up pass evaluates the model at ``at`` (the scene's
    parameters, such as the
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

    def prior_draws(n: int, seed: int) -> torch.Tensor:
        # draws of every sampled value with no sound observed; a draw the model cannot
        # evaluate (such as a spectrum covariance that is not positive definite at a very
        # low f0) is skipped
        pyro.set_rng_seed(seed)
        rows: list[torch.Tensor] = []
        attempts = 0
        while len(rows) < n and attempts < 20 * n:
            attempts += 1
            try:
                with pyro.validation_enabled(False):
                    trace = pyro.poutine.trace(
                        lambda: scene.model(None, cochleagram, sigma_value, whiten=whiten)  # type: ignore[attr-defined]
                    ).get_trace()
                unconstrained = {n_: transforms[n_](trace.nodes[n_]["value"]) for n_ in names}
                recentered = to_pyro(unconstrained, 1.0)
                row = torch.cat([recentered[n_].reshape(-1) for n_ in names]).detach()
            except (ValueError, RuntimeError):
                continue
            if torch.isfinite(row).all():
                rows.append(row)
        return torch.stack(rows)

    return Target(safe(log_density), sum(sizes), to_vector, to_params, prior_draws)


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
    """One NUTS chain on ``target`` from ``start`` (evidence-check.md, X2): ``warmup`` steps
    adapting the step size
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
    """``log Z_H`` by bridge sampling from ``chains`` (evidence-check.md, X3).

    The first half of every chain's draws fits the Gaussian proposal ``g`` (their mean and
    covariance); the second half are the posterior draws of the bridge equation, solved by
    Meng & Wong's (1996) iteration with the optimal bridge function, as in Gronau et al.
    (2017). ``n_proposal`` draws from ``g`` (default: as many as posterior draws). The weight
    ``s1`` of the posterior draws uses their effective number (of the log density) rather than
    their count; Gronau et al.'s R package uses the median effective number over the
    parameters instead, which changes only the efficiency. The standard error of ``log Z`` is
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

    # Fruhwirth-Schnatter (2004): relative mean-squared error of Z. Her terms are
    # f1 = p / (s1 p + s2 g) at the proposal draws and f2 = g / (s1 p + s2 g) at the posterior
    # draws, with p the normalized posterior density. They are written here through the log
    # ratio u = log p - log g (l1, l2 above, less log Z), as the iteration is: the densities
    # themselves overflow once log p is above about 709, and inf / inf gave NaN (issue #245).
    with torch.no_grad():
        u2 = l2 - log_z  # -inf where the model failed, where f1 is 0
        u1 = (l1 - log_z).reshape(posterior_density.shape)
        f1 = 1 / (s1 + s2 * (-u2).exp())
        f2 = 1 / (s1 * u1.exp() + s2)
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
    """Log posterior odds between hypotheses by Carlin & Chib's (1995) product space (evidence-check.md, X3
    and X4).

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


def broad_gaussian(draws: torch.Tensor) -> torch.distributions.MultivariateNormal:
    """A Gaussian with the mean and covariance of ``draws`` (usually prior draws, from
    :attr:`Target.prior_draws`): a starting distribution for :func:`annealed_evidence` that
    covers the whole posterior, unlike the Laplace Gaussian, which misses mass on a curved
    ridge far from the best fit (the shared-harmonic ridge of two notes; evidence-check X9)."""
    return gaussian_of(draws, jitter=1e-6)


def laplace_gaussian(
    target: Target, at: torch.Tensor, floor: float = 1e-6
) -> torch.distributions.MultivariateNormal:
    """The Laplace Gaussian of ``target`` at ``at`` (usually the posterior mode): mean ``at``,
    covariance the inverse of the Hessian of ``-log_density`` there. Eigenvalues are taken by
    absolute value and floored at ``floor``, so the Gaussian exists even where the Hessian is
    not positive definite (as :mod:`sonore_infer.evidence` floors them)."""
    hessian = torch.autograd.functional.hessian(lambda x: -target.log_density(x), at.detach())
    eigenvalues, eigenvectors = torch.linalg.eigh(0.5 * (hessian + hessian.T))
    precision = (eigenvectors * eigenvalues.abs().clamp_min(floor)) @ eigenvectors.T
    return torch.distributions.MultivariateNormal(
        at.detach(), precision_matrix=0.5 * (precision + precision.T)
    )


@dataclass
class AnnealingEstimate:
    """What :func:`annealed_evidence` returns: ``log Z_H``, the inverse temperatures it went
    through, the effective number of particles before each resampling, the mean acceptance
    rate of the Hamiltonian moves at each step, the time taken, and the final particles
    (draws from the posterior, one row each)."""

    log_evidence: float
    betas: list[float]
    effective_particles: list[float]
    acceptance: list[float]
    seconds: float
    particles: torch.Tensor | None = None


def _ess(log_weights: torch.Tensor) -> float:
    w = torch.softmax(log_weights, dim=0)
    return float(1.0 / (w**2).sum())


def _hmc_move(
    log_target: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    scale_tril: torch.Tensor,
    step_size: float,
    n_leapfrog: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, bool]:
    """One Hamiltonian Monte Carlo step from ``x`` that leaves ``exp(log_target)`` unchanged,
    with mass matrix the inverse of ``scale_tril @ scale_tril.T`` (so the momentum's kinetic
    energy is measured in the particles' own scale)."""

    def value_and_grad(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # a position or gradient that is not finite (a leapfrog step thrown far out by a steep
        # gradient) counts as minus infinity, so the move is rejected
        if not torch.isfinite(y).all():
            return torch.tensor(-math.inf, dtype=y.dtype), torch.zeros_like(y)
        y = y.detach().requires_grad_(True)
        value = log_target(y)
        if not torch.isfinite(value):
            return value.detach(), torch.zeros_like(y)
        (gradient,) = torch.autograd.grad(value, y)
        if not torch.isfinite(gradient).all():
            return torch.tensor(-math.inf, dtype=y.dtype), torch.zeros_like(y)
        return value.detach(), gradient

    # momentum p ~ N(0, M) with M = (L L^T)^-1; velocity M^-1 p = L L^T p
    z = torch.randn(x.shape, generator=generator, dtype=x.dtype)
    momentum = torch.linalg.solve_triangular(scale_tril.T, z.unsqueeze(-1), upper=True).squeeze(-1)

    def kinetic(p: torch.Tensor) -> torch.Tensor:
        v = scale_tril.T @ p
        return 0.5 * (v * v).sum()

    value, gradient = value_and_grad(x)
    start_energy = -value + kinetic(momentum)
    y, p = x.detach().clone(), momentum.clone()
    p = p + 0.5 * step_size * gradient
    for i in range(n_leapfrog):
        y = y + step_size * (scale_tril @ (scale_tril.T @ p))
        new_value, gradient = value_and_grad(y)
        if not torch.isfinite(new_value):
            return x.detach(), False
        p = p + (step_size if i < n_leapfrog - 1 else 0.5 * step_size) * gradient
    log_accept = start_energy - (-new_value + kinetic(p))
    if torch.log(torch.rand((), generator=generator, dtype=x.dtype)) < log_accept:
        return y.detach(), True
    return x.detach(), False


def annealed_evidence(
    target: Target,
    reference: torch.distributions.MultivariateNormal,
    n_particles: int = 200,
    *,
    target_ess: float = 0.8,
    n_moves: int = 3,
    n_leapfrog: int = 10,
    step_size: float = 0.5,
    seed: int = 0,
    map_moves: Callable[..., list] | None = None,
    report: Callable[[str], None] | None = None,
) -> AnnealingEstimate:
    """``log Z_H`` by annealing a cloud of particles from ``reference`` (a normalized Gaussian,
    usually the Laplace Gaussian) to the posterior (evidence-check X9 (A)).

    The particles pass through the distributions ``g^(1 - beta) p^beta``, with ``g`` the
    reference's density and ``p`` the target's unnormalized density, as ``beta`` goes from 0
    to 1 (sequential Monte Carlo with adaptive tempering: Jasra et al. 2011; Zhou, Johansen &
    Aston 2016). At each step the next ``beta`` is the largest for which the reweighted
    particles keep an effective number of ``target_ess * n_particles``; the log of the mean
    weight is added to the estimate; the particles are resampled (systematic) and each is
    moved by ``n_moves`` Hamiltonian steps that leave the current distribution unchanged.
    Because ``g`` integrates to one, the sum of the logs of the mean weights estimates
    ``log Z_H``. With fixed steps in beta it would be unbiased in ``Z_H``; here the steps
    and the step size adapt to the particles, which voids that guarantee. On a Gaussian test
    target with a known answer (230 coordinates, 256 particles, issue #232) the estimate was
    0.1 and 0.2 nats from it on two seeds. The particles cover the whole region of high
    probability at every step, so no single chain has to travel along a long, curved region
    of it, the problem NUTS met on the two-note hypotheses.

    The Hamiltonian moves use a covariance of the particles as the inverse mass matrix. The
    cloud is split into two halves, and each half is moved with the covariance of the other
    half, so that no particle's move depends on where that particle is. Until 2026-12-30
    every particle was moved with the covariance of the whole cloud, itself included, and on
    the same kind of test target the estimate was several nats off (5.9 and 5.0 nats low in
    230 coordinates with 256 particles, and 14 nats high in 118 coordinates with 64
    particles; issue #232). Runs made that way are reproduced from a
    commit before the change (B05's from ``f7ccd9b``). The step size, in the mass matrix's
    units, is adjusted after each round of moves toward an acceptance rate of 0.65.
    ``map_moves(function, list_of_args)`` runs the moves of a list of particles; pass a
    process pool's ``map`` to spread them over cores (each worker then needs
    its own copy of ``target``: see :func:`annealing_worker`). By default they run here.
    """
    started = time.perf_counter()
    generator = torch.Generator().manual_seed(seed)
    x = _sample(reference, n_particles, generator)
    log_g = reference.log_prob(x)
    with torch.no_grad():
        log_p = torch.stack([target.log_density(xi) for xi in x])
    beta, log_evidence = 0.0, 0.0
    betas, effective, acceptance = [0.0], [], []
    while beta < 1.0:
        difference = log_p - log_g
        difference = torch.where(
            torch.isfinite(difference), difference, torch.full_like(difference, -math.inf)
        )

        def ess_at(b: float, beta: float = beta, difference: torch.Tensor = difference) -> float:
            return _ess((b - beta) * difference)

        if ess_at(1.0) >= target_ess * n_particles:
            next_beta = 1.0
        else:
            low, high = beta, 1.0
            for _ in range(60):
                middle = 0.5 * (low + high)
                if ess_at(middle) >= target_ess * n_particles:
                    low = middle
                else:
                    high = middle
            next_beta = max(low, beta + 1e-12)
        increment = (next_beta - beta) * difference
        log_evidence += float(torch.logsumexp(increment, 0) - math.log(n_particles))
        effective.append(_ess(increment))
        # systematic resampling
        weights = torch.softmax(increment, 0)
        positions = (
            torch.arange(n_particles, dtype=x.dtype) + torch.rand((), generator=generator, dtype=x.dtype)
        ) / n_particles
        index = torch.searchsorted(torch.cumsum(weights, 0), positions).clamp_max(n_particles - 1)
        x, log_g, log_p = x[index], log_g[index], log_p[index]
        beta = next_beta
        betas.append(beta)
        # Move every particle, with a covariance of the particles as the scale of its moves.
        # A particle's move must not use a scale that was computed from that particle: the
        # move then no longer leaves the current distribution unchanged, and the error adds up
        # over the steps (issue #232: with the whole cloud's covariance, a Gaussian test target
        # in 230 coordinates with 256 particles came out 5 to 6 nats low). So the cloud is split
        # into two halves, each moved with the covariance of the other, the second half after
        # the first has moved. Copies of one particle made by the resampling sit next to each
        # other, and the split falls between two families of copies, so no particle's copy is in
        # the half that sets its scale.
        split = _family_split(index)
        halves = [torch.arange(split), torch.arange(split, n_particles)]
        # n_moves rounds of one Hamiltonian step per particle; after each round the step size
        # moves toward an acceptance rate of 0.65 (a step that suited the last temperature can
        # be far too long for this one, where the likelihood is sharper)
        accepted_total = 0
        log_p = log_p.clone()
        for _ in range(n_moves):
            accepted = 0
            for number, half in enumerate(halves):
                scale_tril = _particle_scale(x[halves[1 - number]])
                seeds = torch.randint(0, 2**62, (len(half),), generator=generator).tolist()
                args = [
                    (x[i], beta, reference.loc, reference.scale_tril, scale_tril, step_size, n_leapfrog, 1, s)
                    for i, s in zip(half.tolist(), seeds, strict=True)
                ]
                moved = (map_moves or _local_map(target))(_move_particle, args)
                x = x.clone()
                x[half] = torch.stack([m[0] for m in moved])
                log_p[half] = torch.tensor([m[1] for m in moved], dtype=x.dtype)
                accepted += sum(m[2] for m in moved)
            accepted_total += accepted
            step_size *= math.exp(2.0 * (accepted / n_particles - 0.65))
        log_g = reference.log_prob(x)
        rate = accepted_total / (n_moves * n_particles)
        acceptance.append(rate)
        if report is not None:
            report(
                f"beta {beta:.6f}, effective particles {effective[-1]:.0f}, acceptance {rate:.2f}, "
                f"step {step_size:.3f}, log Z so far {log_evidence:.2f}"
            )
    return AnnealingEstimate(log_evidence, betas, effective, acceptance, time.perf_counter() - started, x)


def _family_split(index: torch.Tensor) -> int:
    """Where to split the resampled particles into two halves: the boundary between two
    families of copies (runs of equal ``index``, which systematic resampling leaves sorted)
    nearest the middle, so all copies of one particle land in the same half. If that boundary
    would leave either half with fewer than a quarter of the particles (a few particles with
    nearly all the weight), the middle, with one family on both sides."""
    n = len(index)
    boundaries = (torch.nonzero(index[1:] != index[:-1]).flatten() + 1).tolist()
    best = min(boundaries, key=lambda b: abs(b - n / 2), default=n // 2)
    return best if n / 4 <= best <= 3 * n / 4 else n // 2


def _particle_scale(x: torch.Tensor) -> torch.Tensor:
    """Cholesky factor of the covariance of the particles ``x`` (one per row), used as the
    scale of the Hamiltonian moves. The sample covariance of fewer particles than coordinates
    is singular, and moves could not leave the particles' span, so the cloud would shrink step
    by step (seen on the octave's one note: 64 particles in 118 coordinates ended 25 nats
    above the posterior's typical log density). So it is shrunk toward its diagonal by
    d / (n + d), for n particles in d coordinates."""
    n, dimension = x.shape
    centered = x - x.mean(0)
    sample = centered.T @ centered / max(n - 1, 1)
    shrink = dimension / (n + dimension)
    covariance = (1 - shrink) * sample + shrink * torch.diag(sample.diagonal())
    covariance = covariance + 1e-9 * covariance.diagonal().mean() * torch.eye(dimension, dtype=x.dtype)
    return torch.linalg.cholesky(0.5 * (covariance + covariance.T))


def _sample(
    distribution: torch.distributions.MultivariateNormal, n: int, generator: torch.Generator
) -> torch.Tensor:
    z = torch.randn((n, distribution.loc.shape[0]), generator=generator, dtype=distribution.loc.dtype)
    return distribution.loc + z @ distribution.scale_tril.T


# the target a move works on: set by _local_map in this process, or by annealing_worker in a
# pool's worker process
_WORKER_TARGET: Target | None = None


def _local_map(target: Target) -> Callable[..., list]:
    def run(function: Callable, args: list) -> list:
        global _WORKER_TARGET
        _WORKER_TARGET = target
        return [function(a) for a in args]

    return run


def annealing_worker(make_target: Callable[..., Target], *args: object) -> None:
    """Initializer for a process pool whose ``map`` is passed to :func:`annealed_evidence`:
    builds the worker's own copy of the target with ``make_target(*args)`` (a target holds
    closures that cannot be sent between processes)."""
    global _WORKER_TARGET
    torch.set_num_threads(1)
    _WORKER_TARGET = make_target(*args)


def _move_particle(args: tuple) -> tuple[torch.Tensor, float, int]:
    x, beta, ref_loc, ref_tril, scale_tril, step_size, n_leapfrog, n_moves, seed = args
    target = _WORKER_TARGET
    assert target is not None, "no target: use annealing_worker as the pool's initializer"
    reference = torch.distributions.MultivariateNormal(ref_loc, scale_tril=ref_tril, validate_args=False)

    def log_tempered(y: torch.Tensor) -> torch.Tensor:
        return (1.0 - beta) * reference.log_prob(y) + beta * target.log_density(y)

    generator = torch.Generator().manual_seed(seed)
    accepted = 0
    for _ in range(n_moves):
        x, ok = _hmc_move(log_tempered, x, scale_tril, step_size, n_leapfrog, generator)
        accepted += int(ok)
    with torch.no_grad():
        log_p = float(target.log_density(x))
    return x, log_p, accepted

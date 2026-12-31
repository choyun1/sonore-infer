"""The MCMC evidence check (design evidence-check X7): models whose evidence is known in
closed form, and the scene's density in the sampler's coordinates."""

from __future__ import annotations

import math

import pytest
import torch

pytest.importorskip("pyro")

from sonore_infer import mcmc  # noqa: E402

DTYPE = torch.float64


def regression(seed: int, n: int = 30, d: int = 4, prior_sd: float = 2.0, noise_sd: float = 0.5):
    """Bayesian linear regression, y = X b + noise, b ~ N(0, prior_sd^2 I): its target on b and
    its exact log evidence, log N(y; 0, noise_sd^2 I + prior_sd^2 X X^T)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g, dtype=DTYPE)
    b = torch.randn(d, generator=g, dtype=DTYPE)
    y = x @ b + noise_sd * torch.randn(n, generator=g, dtype=DTYPE)
    return x, y


def regression_target(x, y, prior_sd: float, noise_sd: float = 0.5):
    d = x.shape[1]
    prior = torch.distributions.Normal(torch.zeros(d, dtype=DTYPE), prior_sd)

    def log_density(b: torch.Tensor) -> torch.Tensor:
        likelihood = torch.distributions.Normal(x @ b, noise_sd).log_prob(y).sum()
        return likelihood + prior.log_prob(b).sum()

    covariance = noise_sd**2 * torch.eye(len(y), dtype=DTYPE) + prior_sd**2 * x @ x.T
    exact = torch.distributions.MultivariateNormal(torch.zeros(len(y), dtype=DTYPE), covariance).log_prob(y)
    return mcmc.Target(mcmc.safe(log_density), d), float(exact)


def banana_target(log_scale: float = -7.0, shape: float = 0.5):
    """A curved and skewed density with known normalizer, in 8 coordinates: x0 standard normal;
    x1 normal around x0^2 - 1 (a "banana"; the bend has Jacobian 1); x2, x3 standard normal;
    x4 to x7 each the log of a Gamma(``shape``, 1) variable, which is skewed. Each factor
    integrates to 1, so the log evidence is ``log_scale``. Laplace at the mode is off by about
    0.15 per skewed coordinate (0.6 in all)."""
    standard = torch.distributions.Normal(torch.tensor(0.0, dtype=DTYPE), 1.0)

    def log_density(x: torch.Tensor) -> torch.Tensor:
        bent = x[1] - (x[0] ** 2 - 1)
        log_gamma = (shape * x[4:] - x[4:].exp()).sum() - 4 * math.lgamma(shape)
        return (
            standard.log_prob(x[0])
            + standard.log_prob(bent)
            + standard.log_prob(x[2:4]).sum()
            + log_gamma
            + log_scale
        )

    return mcmc.Target(mcmc.safe(log_density), 8), log_scale


def chains(target, n_chains=2, warmup=300, draws=600, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [
        mcmc.nuts_chain(
            target,
            0.5 * torch.randn(target.dimension, generator=g, dtype=DTYPE),
            warmup=warmup,
            draws=draws,
            seed=seed + i,
        )
        for i in range(n_chains)
    ]


def test_bridge_matches_closed_form_regression():
    x, y = regression(0)
    target, exact = regression_target(x, y, prior_sd=2.0)
    found = chains(target)
    estimate = mcmc.bridge_evidence(target, found, generator=torch.Generator().manual_seed(1))
    assert estimate.standard_error < 0.2
    assert abs(estimate.log_evidence - exact) < max(4 * estimate.standard_error, 0.1)


@pytest.mark.slow
def test_bridge_matches_closed_form_banana():
    target, exact = banana_target()
    found = chains(target, draws=1000)
    estimate = mcmc.bridge_evidence(target, found, generator=torch.Generator().manual_seed(2))
    assert abs(estimate.log_evidence - exact) < max(4 * estimate.standard_error, 0.15)

    # where the Laplace estimate is wrong by about 0.6
    from sonore_infer.evidence import log_evidence

    mode = torch.tensor([0.0, -1.0, 0.0, 0.0] + [math.log(0.5)] * 4, dtype=DTYPE)
    laplace = log_evidence(lambda p: target.log_density(p["x"]), {"x": mode}).laplace
    assert abs(laplace - exact) > 0.5


@pytest.mark.slow
def test_product_space_matches_closed_form_odds():
    x, y = regression(3)
    narrow, exact_narrow = regression_target(x, y, prior_sd=0.3)
    wide, exact_wide = regression_target(x, y, prior_sd=3.0)
    targets = [narrow, wide]
    pseudo = [mcmc.gaussian_of(torch.cat([c.draws for c in chains(t, draws=400)])) for t in targets]
    # a working prior a few nats off the truth, as from an imperfect estimate
    working = [-exact_narrow, -exact_wide + 2.0]
    log_prior = [0.0, -1.0]
    result = mcmc.product_space(
        targets,
        [p.loc for p in pseudo],
        pseudo,
        working,
        log_prior,
        warmup=200,
        steps=3000,
        seed=4,
    )
    exact = exact_wide - exact_narrow + log_prior[1] - log_prior[0]
    assert min(result.visits) > 100
    assert abs(result.log_odds[1] - exact) < max(4 * result.standard_errors[1], 0.3)


def test_convergence_flags_chains_in_different_places():
    g = torch.Generator().manual_seed(5)

    def fake(offset: float) -> mcmc.Chain:
        draws = torch.randn(400, 3, generator=g, dtype=DTYPE) + offset
        return mcmc.Chain(draws, -0.5 * (draws**2).sum(1), 0, [3] * 400, 0, 0.1, 0.0, 0.0)

    mixed = mcmc.convergence([fake(0.0), fake(0.0), fake(0.0), fake(0.0)])
    stuck = mcmc.convergence([fake(0.0), fake(0.0), fake(0.0), fake(3.0)])
    assert mixed.r_hat < 1.01 and mixed.bulk_ess > 400 and mixed.passed
    assert stuck.r_hat > 1.1 and not stuck.passed


def test_safe_turns_model_failure_into_minus_infinity():
    def failing(x: torch.Tensor) -> torch.Tensor:
        raise ValueError("f0 overflow")

    x = torch.zeros(3, dtype=DTYPE, requires_grad=True)
    value = mcmc.safe(failing)(x)
    assert value.item() == -math.inf
    (gradient,) = torch.autograd.grad(value, x)
    assert torch.equal(gradient, torch.zeros(3, dtype=DTYPE))


@pytest.mark.parametrize("coordinates", ["plain", "whitened", "recentered"])
def test_scene_target_density_is_the_log_joint_plus_jacobians(coordinates):
    from sonore_infer.model import Model
    from sonore_infer.recipes import two_notes

    model = Model.default()
    cochleagram = model.observation()
    sigma = model.likelihood_sd(cochleagram)
    condition = {"interval": "octave", "asynchrony": 0.0}
    observed = cochleagram(two_notes.stimulus_waveform(condition))
    name, scene, starts = next(h for h in two_notes.hypotheses(condition, model) if h[0] == "one@400")
    params = starts[0]
    whiten = coordinates == "whitened"
    # recentered coordinates are centered on the means at ``at``: take a different point, so
    # the shift between the coordinates is not zero where the density is checked
    at = (
        {k: v + 0.3 if k.endswith("_mean") else v for k, v in params.items()}
        if coordinates == "recentered"
        else params
    )
    target = mcmc.scene_target(
        scene, observed, cochleagram, sigma, at=at, whiten=whiten, recenter=coordinates == "recentered"
    )
    vector = target.to_vector(params)
    back = target.to_params(vector)
    for key, value in params.items():
        assert torch.allclose(back[key], value, rtol=1e-9, atol=1e-9), key

    # the log Jacobian of every change of coordinates, computed here on its own
    import pyro.distributions as pd
    from torch.distributions import biject_to

    jacobian = 0.0
    record = {}

    def sample(site: str, distribution, term):
        value = params[site]
        if whiten and isinstance(distribution, torch.distributions.MultivariateNormal):
            # deviation = loc + L z: log density of z = that of the deviation + log |det L|
            record[site] = distribution.scale_tril.diagonal().log().sum()
        elif not isinstance(distribution.support, type(pd.constraints.real)):
            transform = biject_to(distribution.support)
            unconstrained = transform.inv(value)
            record[site] = transform.log_abs_det_jacobian(unconstrained, value).sum()
        return value

    for source in scene.sources:
        source.program(sample, scene.timing)
    jacobian = float(sum(record.values()))
    expected = float(scene.log_joint(observed, cochleagram, sigma)(params)) + jacobian
    assert float(target.log_density(vector)) == pytest.approx(expected, rel=1e-10, abs=1e-6)


def test_recentered_coordinates_move_the_mean_without_moving_the_trajectory():
    from sonore_infer.model import Model
    from sonore_infer.recipes import two_notes

    model = Model.default()
    cochleagram = model.observation()
    sigma = model.likelihood_sd(cochleagram)
    condition = {"interval": "octave", "asynchrony": 0.0}
    observed = cochleagram(two_notes.stimulus_waveform(condition))
    name, scene, starts = next(h for h in two_notes.hypotheses(condition, model) if h[0] == "one@400")
    params = starts[0]
    target = mcmc.scene_target(scene, observed, cochleagram, sigma, at=params, recenter=True)
    names = sorted(params)
    sizes = [params[n].numel() for n in names]
    index = sum(sizes[: names.index("h0.f0_mean")])
    vector = target.to_vector(params)
    moved = vector.clone()
    moved[index] += 0.5
    before, after = target.to_params(vector), target.to_params(moved)
    assert not torch.allclose(before["h0.f0_mean"], after["h0.f0_mean"])
    trajectory = before["h0.f0_mean"] + before["h0.f0_deviation"]
    assert torch.allclose(after["h0.f0_mean"] + after["h0.f0_deviation"], trajectory, atol=1e-10)


def test_annealing_matches_closed_form_regression():
    x, y = regression(0)
    target, exact = regression_target(x, y, prior_sd=2.0)
    # the posterior mean, which is also its mode: (X^T X / noise^2 + I / prior^2)^-1 X^T y / noise^2
    precision = x.T @ x / 0.5**2 + torch.eye(x.shape[1], dtype=DTYPE) / 2.0**2
    mode = torch.linalg.solve(precision, x.T @ y / 0.5**2)
    reference = mcmc.laplace_gaussian(target, mode)
    estimate = mcmc.annealed_evidence(target, reference, n_particles=100, seed=0)
    # the Laplace Gaussian is this posterior, so one step is enough and the estimate is exact
    assert estimate.betas == [0.0, 1.0]
    assert abs(estimate.log_evidence - exact) < 1e-6


@pytest.mark.slow
def test_annealing_matches_closed_form_banana():
    target, exact = banana_target()
    mode = torch.tensor([0.0, -1.0, 0.0, 0.0] + [math.log(0.5)] * 4, dtype=DTYPE)
    # a broad start, as evidence-check X9 now proposes (the Laplace start is unreliable on the
    # skewed coordinates' long tails)
    reference = torch.distributions.MultivariateNormal(mode, 9.0 * torch.eye(8, dtype=DTYPE))
    found = [mcmc.annealed_evidence(target, reference, n_particles=200, seed=s).log_evidence for s in (0, 1)]
    # about 0.15 spread between seeds with 200 particles (measured 2026-12-22)
    assert all(abs(f - exact) < 0.35 for f in found), found


def shared_power_target(noise_db: float = 0.3):
    """The shape that stopped NUTS on two notes, in two coordinates: two levels a and b (dB,
    each with a broad normal prior, SD 10 around 60) whose powers add to an observed level of
    63 dB with a small error. The posterior lies along the curve 10 log10(10^(a/10) +
    10^(b/10)) = 63. Its exact log evidence is found by quadrature on a fine grid."""
    prior = torch.distributions.Normal(torch.tensor(60.0, dtype=DTYPE), 10.0)
    noise = torch.distributions.Normal(torch.tensor(63.0, dtype=DTYPE), noise_db)

    def log_density(v: torch.Tensor) -> torch.Tensor:
        total = (
            10 * torch.logaddexp(v[..., 0] * math.log(10) / 10, v[..., 1] * math.log(10) / 10) / math.log(10)
        )
        return noise.log_prob(total) + prior.log_prob(v[..., 0]) + prior.log_prob(v[..., 1])

    grid = torch.linspace(0.0, 80.0, 4001, dtype=DTYPE)
    a, b = torch.meshgrid(grid, grid, indexing="ij")
    values = log_density(torch.stack([a, b], dim=-1))
    step = float(grid[1] - grid[0])
    exact = float(torch.logsumexp(values.flatten(), 0)) + 2 * math.log(step)
    return mcmc.Target(mcmc.safe(log_density), 2), exact


@pytest.mark.slow
def test_annealing_on_a_shared_power_ridge_needs_a_broad_start():
    target, exact = shared_power_target()
    # from the prior, which covers the whole curved ridge: close to the exact value
    prior = torch.distributions.MultivariateNormal(
        torch.tensor([60.0, 60.0], dtype=DTYPE), 100.0 * torch.eye(2, dtype=DTYPE)
    )
    broad = mcmc.annealed_evidence(target, prior, n_particles=300, n_moves=5, seed=0)
    assert abs(broad.log_evidence - exact) < 0.35, (broad.log_evidence, exact)
    # From the Laplace Gaussian at a point on the ridge, the particles do not fully reach the
    # ridge's far, curved parts, and the estimate is too low: 0.16 to 0.28 nats on seeds 0 to 3
    # (2026-12-30). Before each half of the cloud was moved with the other half's covariance
    # (issue #232), the shortfall was 0.4 to 0.9 nats (2026-12-22), so part of it came from
    # that error. What is left is why evidence-check X9 starts broad in the level coordinates.
    reference = mcmc.laplace_gaussian(target, torch.tensor([60.0, 60.0], dtype=DTYPE))
    narrow = mcmc.annealed_evidence(target, reference, n_particles=300, n_moves=5, seed=0)
    assert narrow.log_evidence < exact - 0.1, (narrow.log_evidence, exact)


def stiff_gaussian_target(dimension: int):
    """A Gaussian posterior in ``dimension`` coordinates with SDs spread evenly in log between
    0.02 and 1 and an arbitrary mean, times a constant, so its log evidence is that constant's
    log (-100): the test target of issue #232, where the annealing estimate was several nats
    off."""
    generator = torch.Generator().manual_seed(0)
    sd = torch.exp(torch.linspace(math.log(0.02), 0.0, dimension, dtype=DTYPE))
    sd = sd[torch.randperm(dimension, generator=generator)]
    mean = torch.randn(dimension, generator=generator, dtype=DTYPE)
    posterior = torch.distributions.Normal(mean, sd)
    log_z = -100.0
    return mcmc.Target(mcmc.safe(lambda v: posterior.log_prob(v).sum() + log_z), dimension), log_z


@pytest.mark.slow
def test_annealing_moves_need_a_scale_that_does_not_depend_on_the_particle_moved():
    target, exact = stiff_gaussian_target(40)
    broad = torch.distributions.MultivariateNormal(
        torch.zeros(40, dtype=DTYPE), 4.0 * torch.eye(40, dtype=DTYPE)
    )
    # Each half of the cloud is moved with the other half's covariance: 0.06 nats low on seed 0
    # (0.91 and 0.83 on seeds 1 and 2; 2026-12-30). Before that change, when every particle
    # was moved with the whole cloud's covariance, itself included, the same run was 2.00 nats
    # low, so this test fails on the old code, and a replica of the old code was 2.9 to 3.4
    # nats low on three seeds (tools/mcmc/anneal_replica.py; issue #232).
    fixed = mcmc.annealed_evidence(target, broad, n_particles=64, n_moves=5, seed=0)
    assert abs(fixed.log_evidence - exact) < 1.5, fixed.log_evidence


def test_bridge_standard_error_is_finite_for_a_sharp_posterior_in_many_dimensions():
    """Issue #245: with exact draws of a sharp Gaussian (230 coordinates, SD 0.01) whose log
    density is near 20 000, far above the 709 where its exponential overflows, the standard
    error, written through log ratios, stays finite and small."""
    d, sd = 230, 0.01
    log_peak = 0.5 * d * math.log(2 * math.pi) + d * math.log(sd)  # log Z of exp(-|x|^2 / 2 sd^2)
    shift = 2e4  # the density's height: log Z is then about shift - 9978

    def log_density(x: torch.Tensor) -> torch.Tensor:
        return shift - 0.5 * (x**2).sum() / sd**2

    target = mcmc.Target(log_density, d)
    g = torch.Generator().manual_seed(0)
    found = []
    for _ in range(2):
        draws = sd * torch.randn(1000, d, generator=g, dtype=DTYPE)
        density = torch.stack([log_density(x) for x in draws])
        found.append(mcmc.Chain(draws, density, 0, [1] * 1000, 0, 0.1, 0.0, 0.0))
    estimate = mcmc.bridge_evidence(target, found, generator=torch.Generator().manual_seed(1))
    exact = shift + log_peak
    assert math.isfinite(estimate.standard_error) and estimate.standard_error < 0.5
    assert abs(estimate.log_evidence - exact) < max(4 * estimate.standard_error, 0.1)

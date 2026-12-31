"""The noise source (design noise-source U2, U3, U4 (A)): its level, prior, sampling and gradients."""

import math

import torch

from sonore_infer.priors import (
    NOISE_LEVEL_KERNEL,
    NOISE_SPECTRUM_KERNEL,
    noise_spectrum_distribution,
    noise_spectrum_grid,
    softplus,
)
from sonore_infer.scene import NoiseSource, Scene, SceneTiming

TIMING = SceneTiming(20_000, 0.5, 0.01)


def test_grid_has_113_points_over_the_ear():
    """0.3 ERB apart from 20 Hz (ERB number 0.776) to at most 9423 Hz (34.668), as U2 says."""
    grid = noise_spectrum_grid()
    assert len(grid) == 113
    assert math.isclose(float(grid[1] - grid[0]), 0.3)


def test_flat_noise_has_its_level():
    """With the shape at 0 dB, the noise's RMS in its steady part is its level re 1e-6, within
    0.3 dB (the RMS is set over the whole frozen sample, not over each part of it)."""
    source = NoiseSource("n0")
    params = source.initial(TIMING, level_db=60.0, onset=0.0, duration=0.5)
    waveform = Scene((source,), TIMING).render(params)
    steady = waveform[400:-400]
    level = 20 * torch.log10(steady.pow(2).mean().sqrt() / 1e-6)
    assert abs(float(level) - 60.0) < 0.3


def test_two_sources_draw_different_noise():
    """Each source's frozen sample is seeded from its name, so two sources are not the same noise."""
    first, second = NoiseSource("n0"), NoiseSource("n1")
    a = Scene((first,), TIMING).render(first.initial(TIMING, level_db=60.0, onset=0.0, duration=0.5))
    b = Scene((second,), TIMING).render(second.initial(TIMING, level_db=60.0, onset=0.0, duration=0.5))
    assert torch.corrcoef(torch.stack([a, b]))[0, 1].abs() < 0.1


def test_spectrum_prior_is_ornstein_uhlenbeck():
    """Neighboring grid points' covariance is sigma^2 exp(-0.3 / lengthscale), the OU kernel."""
    grid = noise_spectrum_grid()
    covariance = noise_spectrum_distribution(grid, 8.4, 16.5, 0.0).covariance_matrix
    assert math.isclose(float(covariance[0, 1]), 8.4**2 * math.exp(-0.3 / 16.5), rel_tol=1e-9)


def test_kernel_priors_reproduce_table_a2_medians():
    """The medians of softplus of the truncated normals are Table A.2's 1.3 dB, 0.05 s (0.044 with
    the configuration's mean, design noise-source U3), 8.4 dB and 16.5 ERB, to 10%."""
    expected = (1.3, 0.044, 8.4, 16.5)
    for prior, median in zip(NOISE_LEVEL_KERNEL + NOISE_SPECTRUM_KERNEL, expected, strict=True):
        torch.manual_seed(0)
        draws = softplus(prior.raw_distribution().sample((20_000,)))
        assert abs(float(draws.median()) / median - 1) < 0.1


def test_sampled_scenes_include_noise_and_score_finite():
    """Scene.sample draws noise sources, and every draw has a finite log prior and finite gradients."""
    kinds = set()
    for seed in range(30):
        scene, params = Scene.sample(TIMING, seed, n_harmonics=4)
        kinds |= {source.kind for source in scene.sources}
        if not any(source.kind == "noise" for source in scene.sources):
            continue
        params = {name: value.clone().requires_grad_() for name, value in params.items()}
        log_prior = scene.log_prior(params)
        assert torch.isfinite(log_prior)
        scene.render(params).pow(2).sum().backward()
        assert all(torch.isfinite(value.grad).all() for value in params.values() if value.grad is not None)
    assert "noise" in kinds


def test_excluding_noise_gives_no_noise():
    for seed in range(10):
        scene, _ = Scene.sample(TIMING, seed, n_harmonics=4, exclude=("noise",))
        assert all(source.kind != "noise" for source in scene.sources)

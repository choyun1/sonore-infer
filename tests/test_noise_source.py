"""The noise source (design noise-source U2 to U5): its level, prior, sampling, likelihood and gradients."""

import math

import pytest
import torch

from sonore_infer import expected_noise
from sonore_infer.cochleagram import Cochleagram, gaussian_log_likelihood
from sonore_infer.model import Model
from sonore_infer.noise import band_power_gains, noise_psd, pink_power
from sonore_infer.priors import (
    NOISE_LEVEL_KERNEL,
    NOISE_SPECTRUM_KERNEL,
    noise_spectrum_distribution,
    noise_spectrum_grid,
    softplus,
)
from sonore_infer.scene import NoiseSource, Scene, SceneTiming, Whistle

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


def _noise_and_tone(render_mode: str) -> tuple[Scene, dict[str, torch.Tensor]]:
    noise = NoiseSource("n0", render_mode=render_mode)  # type: ignore[arg-type]
    tone = Whistle("w0")
    params = noise.initial(TIMING, level_db=60.0, onset=0.05, duration=0.4) | tone.initial(
        TIMING, freq=1000.0, level_db=65.0, onset=0.15, duration=0.2
    )
    return Scene((noise, tone), TIMING), params


@pytest.mark.parametrize("render_mode", ["expected", "expected_mean_only", "frozen"])
def test_render_modes_score_finite_with_gradients(render_mode):
    """Every noise rendering (design noise-source U4 (A), (C), (D)) gives a finite log likelihood with
    finite gradients for every latent, and "frozen" is BASS's Gaussian around the rendered sample."""
    ear = Model.default().ear.cochleagram()
    scene, params = _noise_and_tone(render_mode)
    observed = ear(scene.render(params)).detach()
    params = {name: value.clone().requires_grad_() for name, value in params.items()}
    log_likelihood = scene.log_likelihood(params, observed, ear)
    assert torch.isfinite(log_likelihood)
    log_likelihood.backward()
    assert all(value.grad is not None and torch.isfinite(value.grad).all() for value in params.values())
    if render_mode == "frozen":
        expected = gaussian_log_likelihood(observed, ear(scene.render(params)), 10.0)
        assert torch.equal(log_likelihood, expected)


def test_scene_without_expected_noise_scores_as_before():
    """A scene with no noise source scored by its expected cochleagram keeps BASS's likelihood exactly."""
    ear = Model.default().ear.cochleagram()
    tone = Whistle("w0")
    scene = Scene((tone,), TIMING)
    params = tone.initial(TIMING, freq=500.0, level_db=60.0, onset=0.1, duration=0.2)
    observed = ear(scene.render(params))
    before = gaussian_log_likelihood(observed, ear(scene.render(params)))
    assert torch.equal(scene.log_likelihood(params, observed, ear), before)


def test_expected_modes_need_one_mode_and_the_fft_ear():
    scene, params = _noise_and_tone("expected")
    ear = Model.default().ear.cochleagram()
    observed = ear(scene.render(params))
    mixed = Scene(scene.sources + (NoiseSource("n1", render_mode="expected_mean_only"),), TIMING)
    mixed_params = params | {
        name.replace("n0.", "n1."): value for name, value in params.items() if name.startswith("n0.")
    }
    with pytest.raises(ValueError, match="render_mode"):
        mixed.log_likelihood(mixed_params, observed, ear)
    gammatone = Cochleagram()
    with pytest.raises(NotImplementedError):
        scene.log_likelihood(params, gammatone(scene.render(params)), gammatone)


def test_expected_reading_of_flat_noise_matches_monte_carlo():
    """For a flat noise alone at 70 dB, the expected reading is within 0.5 dB of the mean over 40 noise
    samples in every channel, and its SD within 25% (a coarse version of
    tools/measurements/noise_expected_check.py, which applies the design's pass rule)."""
    ear = Model.default().ear.cochleagram()
    n_samples = round(0.5 * ear.fs)
    freqs = torch.fft.rfftfreq(n_samples, 1 / ear.fs, dtype=torch.float64)
    grid = noise_spectrum_grid()
    psd = noise_psd(
        torch.zeros(len(grid), dtype=torch.float64),
        band_power_gains(freqs, grid, float(grid[1] - grid[0])),
        pink_power(freqs),
        n_samples,
    )
    amplitude = 1e-6 * 10 ** (70 / 20)
    spectrum = expected_noise.windowed_spectrum(psd, n_samples, ear)
    mean_square = torch.full((ear.n_windows(n_samples),), amplitude**2, dtype=torch.float64)
    silence = torch.zeros(n_samples, dtype=torch.float64)
    mean, variance = expected_noise.expected_reading(ear, silence, [(spectrum, mean_square)])
    generator = torch.Generator().manual_seed(0)

    def draw() -> torch.Tensor:
        white = torch.randn(n_samples, generator=generator, dtype=torch.float64)
        return ear(torch.fft.irfft(torch.fft.rfft(white) * psd.sqrt(), n=n_samples) * amplitude)

    readings = torch.stack([draw() for _ in range(40)])
    assert (mean - readings.mean(0)).mean(-1).abs().max() < 0.5
    ratio = variance.sqrt().mean(-1) / readings.std(0).mean(-1)
    assert ((ratio - 1).abs() < 0.25).all()


@pytest.mark.slow
@pytest.mark.parametrize("render_mode", ["expected", "frozen"])
def test_the_laplace_hessian_is_finite(render_mode):
    """The Laplace estimate needs second derivatives: they are finite for a noise source's spectral
    shape, whose bands give exactly zero power outside them (found 2026-12-31: a square root at 0
    made the Hessian not-a-number)."""
    ear = Model.default().ear.cochleagram()
    scene, params = _noise_and_tone(render_mode)
    observed = ear(scene.render(params)).detach()
    key = "n0.spectrum_db"

    def log_joint(spectrum: torch.Tensor) -> torch.Tensor:
        changed = params | {key: spectrum}
        return scene.log_likelihood(changed, observed, ear) + scene.log_prior(changed)

    assert torch.isfinite(torch.autograd.functional.hessian(log_joint, params[key])).all()

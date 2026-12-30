"""The structured Hessian and prior of sonore_infer.structured_hessian against the plain ones.

Both are meant to be the same numbers as the autograd Laplace state
(:func:`sonore_infer.online.laplace` with every latent free) and
:meth:`sonore_infer.scene.Scene.log_prior` (up to a constant for the prior) computed a
faster way, so each test compares them on short prefixes of the buildup stimulus, at a
point moved off the tones so that no term is zero by symmetry.
"""

import pytest
import torch

from sonore_infer.model import Model
from sonore_infer.online import batch_laplace, laplace, prefix_scene
from sonore_infer.recipes import buildup
from sonore_infer.scene import Harmonic, Scene, SceneTiming
from sonore_infer.stimuli import buildup as bu
from sonore_infer.structured_hessian import WhistlePrior, applies, whistle_batch_laplace

END = 1.05  # two triplets: six tones


def _case(semitones: float, hypothesis: str, seed: int):
    scene, init = prefix_scene(buildup.whistle_specs(semitones, 2)[hypothesis], END, bu.FS, bu.RAMP)
    generator = torch.Generator().manual_seed(seed)
    point = {
        name: value + 0.01 * torch.randn(value.shape, generator=generator, dtype=value.dtype)
        for name, value in init.items()
    }
    return scene, point


@pytest.mark.parametrize("semitones", [0.0, 8.0])
@pytest.mark.parametrize("hypothesis", ["one", "two"])
def test_hessian_matches_batch_laplace(semitones, hypothesis):
    cochleagram = Model.default().observation()
    waveform = buildup.stimulus({"semitones": semitones, "triplets": 2})
    observed = cochleagram(waveform[: round(END * bu.FS)])
    scene, point = _case(semitones, hypothesis, seed=0)
    free = {name: torch.ones(value.shape, dtype=torch.bool) for name, value in point.items()}
    plain = laplace(scene.log_joint(observed, cochleagram, 10.0), point, free)
    structured = whistle_batch_laplace(scene, point, observed, cochleagram)
    # the one entry point uses the structured Hessian for this scene
    assert torch.equal(batch_laplace(scene, point, observed, cochleagram).hessian, structured.hessian)
    assert structured.keys == plain.keys
    assert structured.peak == plain.peak
    scale = plain.hessian.abs().max()
    assert (structured.hessian - plain.hessian).abs().max() <= 1e-11 * scale
    value, floored = structured.restricted(structured.keys)
    plain_value, plain_floored = plain.restricted(plain.keys)
    assert floored == plain_floored
    assert value == pytest.approx(plain_value, abs=1e-5)


@pytest.mark.parametrize("semitones", [0.0, 8.0])
@pytest.mark.parametrize("hypothesis", ["one", "two"])
def test_prior_differs_from_scene_prior_by_a_constant(semitones, hypothesis):
    offsets = []
    for seed in (1, 2):
        scene, point = _case(semitones, hypothesis, seed)
        params = {name: value.clone().requires_grad_() for name, value in point.items()}
        prior = WhistlePrior(scene)
        plain, structured = scene.log_prior(params), prior(params)
        plain_gradient = torch.autograd.grad(plain, list(params.values()), allow_unused=True)
        structured_gradient = torch.autograd.grad(structured, list(params.values()), allow_unused=True)
        for value, a, b in zip(params.values(), plain_gradient, structured_gradient, strict=True):
            a = torch.zeros_like(value) if a is None else a
            b = torch.zeros_like(value) if b is None else b
            assert (a - b).abs().max() <= 1e-9 * max(a.abs().max().item(), 1.0)
        offsets.append((plain - structured).item())
    assert offsets[0] == pytest.approx(offsets[1], abs=1e-7)


def test_refuses_what_it_does_not_handle():
    timing = SceneTiming(fs=bu.FS, total_duration=0.5, ramp=bu.RAMP)
    scene = Scene((Harmonic("h0", n_harmonics=3),), timing)
    with pytest.raises(ValueError):
        WhistlePrior(scene)
    # so the one entry point, batch_laplace, takes the autograd path for it
    assert not applies(scene, Model.default().observation())

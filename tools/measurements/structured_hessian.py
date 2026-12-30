"""Time the plain and the structured batch Laplace Hessian, and the fit's step, on O01 prefixes.

For each ``--lengths`` value [s], each hypothesis of recipe O01 (``one``, ``two``) on
the ``--semitones`` buildup stimulus cut there, at the tones' starting values:

- ``latents``: how many latents the batch Laplace estimate integrates over;
- ``row``: seconds for one Hessian-vector product of the negative log joint, which is
  what the autograd Laplace (:func:`sonore_infer.online.laplace`) pays per row of its Hessian, and
  ``plain_h`` = latents x row / 3600, the estimated hours of its whole Hessian;
- ``prior_row``, ``likelihood_row``: the same product for the log prior and the log
  likelihood alone;
- ``structured``: seconds for :func:`sonore_infer.structured_hessian.whistle_batch_laplace`'s
  Hessian, and ``eigen`` for the eigenvalues of the Laplace estimate;
- ``step_plain``, ``step_structured``: seconds for one Adam step's value and gradient with
  the scene's log prior and with :class:`~sonore_infer.structured_hessian.WhistlePrior`.

With ``--compare`` it also builds the plain Hessian (slow past a few seconds of sound)
at a point moved off the tones and prints the largest difference between the two
Hessians, relative to the largest entry, and both Laplace estimates and floored counts.

    python tools/measurements/structured_hessian.py --lengths 15.05 20.05 25.05 30.05
    python tools/measurements/structured_hessian.py --lengths 1.55 --compare
"""

from __future__ import annotations

import argparse
import time

import torch

from sonore_infer import provenance
from sonore_infer.cochleagram import gaussian_log_likelihood
from sonore_infer.model import Model
from sonore_infer.online import free_vector, laplace, prefix_scene
from sonore_infer.recipes import buildup
from sonore_infer.stimuli import buildup as bu
from sonore_infer.structured_hessian import WhistlePrior, whistle_batch_laplace


def product_seconds(function, vector: torch.Tensor, repeats: int = 2) -> float:
    """Mean seconds of one Hessian-vector product of ``function`` at ``vector``."""
    direction = torch.randn(vector.shape, generator=torch.Generator().manual_seed(0), dtype=vector.dtype)
    began = time.perf_counter()
    for _ in range(repeats):
        torch.autograd.functional.hvp(function, vector, direction)
    return (time.perf_counter() - began) / repeats


def row_seconds(scene, vector, unflatten, observed, cochleagram) -> tuple[float, float, float]:
    """Seconds of one Hessian-vector product of the negative log joint, prior and likelihood."""
    joint = scene.log_joint(observed, cochleagram)

    def negative_joint(flat):
        return -joint(unflatten(flat))

    def negative_prior(flat):
        return -scene.log_prior(unflatten(flat))

    def negative_likelihood(flat):
        return -gaussian_log_likelihood(observed, cochleagram(scene.render(unflatten(flat))))

    return tuple(product_seconds(f, vector) for f in (negative_joint, negative_prior, negative_likelihood))


def step_seconds(scene, params, observed, cochleagram, log_prior, repeats: int = 3) -> float:
    """Mean seconds of the log joint's value and gradient, as one Adam step needs."""
    leaves = {name: value.detach().clone().requires_grad_() for name, value in params.items()}
    began = time.perf_counter()
    for _ in range(repeats):
        value = gaussian_log_likelihood(observed, cochleagram(scene.render(leaves)), 10.0) + log_prior(leaves)
        torch.autograd.grad(value, list(leaves.values()), allow_unused=True)
    return (time.perf_counter() - began) / repeats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--semitones", type=float, default=0.0)
    parser.add_argument("--lengths", type=float, nargs="+", default=[15.05, 30.05])
    parser.add_argument("--compare", action="store_true", help="also build the plain Hessian and compare")
    args = parser.parse_args()
    model = Model.default()
    provenance.record_run(model=model)
    torch.set_num_threads(1)
    cochleagram = model.observation()
    longest = max(args.lengths)
    triplets = int(longest / (4 * bu.ONSET_INTERVAL)) + 1
    waveform = buildup.stimulus({"semitones": args.semitones, "triplets": triplets})
    print(
        "time: length  hypothesis  latents  row  prior_row  likelihood_row  plain_h  structured  eigen"
        "  step_plain  step_structured"
    )
    for length in args.lengths:
        observed = cochleagram(waveform[: round(length * bu.FS)])
        for name, spec in buildup.whistle_specs(args.semitones, triplets).items():
            scene, init = prefix_scene(spec, length, bu.FS, bu.RAMP)
            assert scene is not None
            free = {key: torch.ones(value.shape, dtype=torch.bool) for key, value in init.items()}
            vector, keys, unflatten = free_vector(init, free)
            row, prior_row, likelihood_row = row_seconds(scene, vector, unflatten, observed, cochleagram)
            began = time.perf_counter()
            state = whistle_batch_laplace(scene, init, observed, cochleagram)
            built = time.perf_counter()
            state.restricted(state.keys)
            eigen = time.perf_counter() - built
            step_plain = step_seconds(scene, init, observed, cochleagram, scene.log_prior)
            step_structured = step_seconds(scene, init, observed, cochleagram, WhistlePrior(scene))
            print(
                f"time: {length:.2f}  {name}  {len(keys)}  {row:.3f}  {prior_row:.3f}  {likelihood_row:.3f}"
                f"  {len(keys) * row / 3600:.2f}  {built - began:.1f}  {eigen:.1f}"
                f"  {step_plain:.3f}  {step_structured:.3f}",
                flush=True,
            )
            if not args.compare:
                continue
            generator = torch.Generator().manual_seed(0)
            point = {
                key: value + 0.01 * torch.randn(value.shape, generator=generator, dtype=value.dtype)
                for key, value in init.items()
            }
            began = time.perf_counter()
            every = {key: torch.ones(value.shape, dtype=torch.bool) for key, value in point.items()}
            plain = laplace(scene.log_joint(observed, cochleagram, 10.0), point, every)
            plain_seconds = time.perf_counter() - began
            structured = whistle_batch_laplace(scene, point, observed, cochleagram)
            difference = (plain.hessian - structured.hessian).abs().max() / plain.hessian.abs().max()
            plain_value, plain_floored = plain.restricted(plain.keys)
            value, floored = structured.restricted(structured.keys)
            print(
                f"compare: {length:.2f}  {name}  plain {plain_seconds:.1f} s"
                f"  relative difference {difference:.2e}"
                f"  laplace {plain_value:.6f} vs {value:.6f}  floored {plain_floored} vs {floored}",
                flush=True,
            )


if __name__ == "__main__":
    main()

"""Runs ``mcmc.annealed_evidence`` on a Gaussian test target whose log evidence is known, the
check that issue #232 asks for before annealed values are used.

The target is a Gaussian in ``dimension`` coordinates with SDs spread evenly in log between
0.02 and 1, times exp(-100), so its log evidence is -100. "broad" starts from N(0, 4 I);
"mixed" starts exactly at the posterior in half the coordinates and broad in the other half,
like B05's mixed start. The script was first written by the adversarial review of
evidence-check.md (2026-12-30). Example, at B05's size and settings:

    python tools/mcmc/anneal_gaussian_check.py 230 256 0 mixed --moves 10

Measured on the cloud machine, 2026-12-30, after each half of the cloud was moved with the
other half's covariance (error in log Z, nats; seeds 0 and 1): 230 coordinates, 256
particles, mixed start: -0.07 and +0.17 with 10 moves, +0.09 and -0.22 with 5 moves. Before
that change: -5.94 and -4.96 at the same size with 5 moves, -5.96 (60 coordinates, 128
particles, broad, seed 0) and +14.46 (118, 64, broad, seed 0), among others listed in the
issue. A run at B05's size took roughly 20 minutes with
5 moves and 35 with 10, on one core of the cloud machine.
"""

import argparse
import math

import torch

from sonore_infer import mcmc

DTYPE = torch.float64


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dimension", type=int)
    parser.add_argument("particles", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("start", choices=["broad", "mixed"])
    parser.add_argument("--moves", type=int, default=5)
    args = parser.parse_args()
    d = args.dimension

    generator = torch.Generator().manual_seed(0)
    sd = torch.exp(torch.linspace(math.log(0.02), 0.0, d, dtype=DTYPE))
    sd = sd[torch.randperm(d, generator=generator)]
    mean = torch.randn(d, generator=generator, dtype=DTYPE)
    posterior = torch.distributions.Normal(mean, sd)
    log_constant = -100.0
    target = mcmc.Target(mcmc.safe(lambda x: posterior.log_prob(x).sum() + log_constant), d)
    variance = sd**2
    if args.start == "mixed":
        variance = variance.clone()
        variance[d // 2 :] = 4.0
        start_mean = mean.clone()
        start_mean[d // 2 :] = 0.0
    else:
        variance = torch.full((d,), 4.0, dtype=DTYPE)
        start_mean = torch.zeros(d, dtype=DTYPE)
    reference = torch.distributions.MultivariateNormal(start_mean, torch.diag(variance))
    estimate = mcmc.annealed_evidence(target, reference, args.particles, n_moves=args.moves, seed=args.seed)
    assert estimate.particles is not None
    log_densities = torch.stack([target.log_density(x) for x in estimate.particles])
    # where draws from the posterior sit: log density at the mode minus half the coordinates
    typical = log_constant - 0.5 * d * math.log(2 * math.pi) - float(sd.log().sum()) - d / 2
    print(
        f"{d} coordinates, {args.particles} particles, {args.start} start, seed {args.seed}, "
        f"{args.moves} moves: error in log Z {estimate.log_evidence - log_constant:+.2f} nats after "
        f"{len(estimate.betas) - 1} steps; final particles' log density minus typical "
        f"{float(log_densities.mean()) - typical:+.1f} (SD {float(log_densities.std()):.1f}, "
        f"expected {math.sqrt(d / 2):.1f})"
    )


if __name__ == "__main__":
    main()

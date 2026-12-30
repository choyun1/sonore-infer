"""A standalone replica of ``mcmc.annealed_evidence`` on a Gaussian test target, written to find
the cause of issue #232. It shares no code with sonore_infer, works on all particles at once
(so it runs in minutes where the real code takes an hour), and has switches for the scale of
the Hamiltonian moves:

- ``--scale cloud``: every particle moved with the shrunk covariance of the whole cloud,
  itself included (``annealed_evidence`` before 2026-12-30);
- ``--scale halves``: the cloud split into two halves, each moved with the shrunk covariance
  of the other, the second after the first (``annealed_evidence`` from 2026-12-30);
- ``--scale exact``: the tempered distribution's own covariance, which no particle affects.

The target is a Gaussian in ``dimension`` coordinates with SDs spread evenly in log between
0.02 and 1, times exp(-100), so its log evidence is -100. "broad" starts from N(0, 4 I);
"mixed" starts exactly at the posterior in half the coordinates and broad in the other half,
like B05's mixed start. Example (230 coordinates, 256 particles, seed 0):

    python tools/mcmc/anneal_replica.py 230 256 0 mixed --scale cloud

Measured 2026-12-30 (5 moves, 10 leapfrog steps; error in log Z, nats):
230/256 mixed: cloud -5.98 and -3.27 (seeds 0, 1), halves -0.02 and -0.46, exact -0.58 and
-1.29; 118/64 broad: cloud +10.83, halves -0.33; 60/128 broad: cloud -6.44 and -7.30,
halves -0.15 and -0.58.
"""

import argparse
import math

import torch

DTYPE = torch.float64
LOG_2PI = math.log(2 * math.pi)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dimension", type=int)
    parser.add_argument("particles", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("start", choices=["broad", "mixed"])
    parser.add_argument("--scale", choices=["cloud", "halves", "exact"], default="halves")
    parser.add_argument("--moves", type=int, default=5)
    parser.add_argument("--leapfrog", type=int, default=10)
    args = parser.parse_args()
    d, n = args.dimension, args.particles

    target_generator = torch.Generator().manual_seed(0)
    sd = torch.exp(torch.linspace(math.log(0.02), 0.0, d, dtype=DTYPE))
    sd = sd[torch.randperm(d, generator=target_generator)]
    mean = torch.randn(d, generator=target_generator, dtype=DTYPE)
    log_constant = -100.0
    posterior_variance = sd**2
    if args.start == "mixed":
        start_variance = posterior_variance.clone()
        start_variance[d // 2 :] = 4.0
        start_mean = mean.clone()
        start_mean[d // 2 :] = 0.0
    else:
        start_variance = torch.full((d,), 4.0, dtype=DTYPE)
        start_mean = torch.zeros(d, dtype=DTYPE)

    def log_start(x: torch.Tensor) -> torch.Tensor:
        squared = (x - start_mean) ** 2 / start_variance
        return (-0.5 * squared - 0.5 * torch.log(start_variance) - 0.5 * LOG_2PI).sum(-1)

    def log_target(x: torch.Tensor) -> torch.Tensor:
        squared = (x - mean) ** 2 / posterior_variance
        return (-0.5 * squared - torch.log(sd) - 0.5 * LOG_2PI).sum(-1) + log_constant

    def gradient(x: torch.Tensor, beta: float) -> torch.Tensor:
        return (1 - beta) * (-(x - start_mean) / start_variance) + beta * (-(x - mean) / posterior_variance)

    def scale_of(x: torch.Tensor, beta: float) -> torch.Tensor:
        if args.scale == "exact":
            precision = (1 - beta) / start_variance + beta / posterior_variance
            return torch.diag(precision.rsqrt())
        count = x.shape[0]
        centered = x - x.mean(0)
        sample = centered.T @ centered / (count - 1)
        shrink = d / (count + d)
        covariance = (1 - shrink) * sample + shrink * torch.diag(sample.diagonal())
        covariance = covariance + 1e-9 * covariance.diagonal().mean() * torch.eye(d, dtype=DTYPE)
        return torch.linalg.cholesky(covariance)

    generator = torch.Generator().manual_seed(args.seed)

    def hamiltonian_move(x: torch.Tensor, scale: torch.Tensor, beta: float, step: float):
        def log_tempered(y: torch.Tensor) -> torch.Tensor:
            return (1 - beta) * log_start(y) + beta * log_target(y)

        def kinetic(p: torch.Tensor) -> torch.Tensor:
            return 0.5 * ((p @ scale) ** 2).sum(-1)

        z = torch.randn(x.shape, generator=generator, dtype=DTYPE)
        momentum = torch.linalg.solve_triangular(scale.T, z.T, upper=True).T
        start_energy = -log_tempered(x) + kinetic(momentum)
        y = x.clone()
        p = momentum + 0.5 * step * gradient(y, beta)
        for i in range(args.leapfrog):
            y = y + step * ((p @ scale) @ scale.T)
            p = p + (step if i < args.leapfrog - 1 else 0.5 * step) * gradient(y, beta)
        accepted = torch.log(torch.rand(x.shape[0], generator=generator, dtype=DTYPE)) < start_energy - (
            -log_tempered(y) + kinetic(p)
        )
        return torch.where(accepted[:, None], y, x), accepted

    x = start_mean + torch.randn((n, d), generator=generator, dtype=DTYPE) * start_variance.sqrt()
    beta, log_evidence, step, steps = 0.0, 0.0, 0.5, 0
    while beta < 1:
        difference = log_target(x) - log_start(x)

        def effective(b: float, beta: float = beta, difference: torch.Tensor = difference) -> float:
            weights = torch.softmax((b - beta) * difference, 0)
            return float(1 / (weights**2).sum())

        if effective(1.0) >= 0.8 * n:
            next_beta = 1.0
        else:
            low, high = beta, 1.0
            for _ in range(60):
                middle = 0.5 * (low + high)
                low, high = (middle, high) if effective(middle) >= 0.8 * n else (low, middle)
            next_beta = max(low, beta + 1e-12)
        increment = (next_beta - beta) * difference
        log_evidence += float(torch.logsumexp(increment, 0) - math.log(n))
        weights = torch.softmax(increment, 0)
        positions = (torch.arange(n, dtype=DTYPE) + torch.rand((), generator=generator, dtype=DTYPE)) / n
        index = torch.searchsorted(torch.cumsum(weights, 0), positions).clamp_max(n - 1)
        x = x[index]
        beta = next_beta
        steps += 1
        if args.scale == "cloud":
            whole = scale_of(x, beta)
        for _ in range(args.moves):
            if args.scale == "halves":
                # split at the middle; the real code splits between families of copies
                half = n // 2
                first, accepted_first = hamiltonian_move(x[:half], scale_of(x[half:], beta), beta, step)
                second, accepted_second = hamiltonian_move(x[half:], scale_of(first, beta), beta, step)
                x, accepted = torch.cat([first, second]), torch.cat([accepted_first, accepted_second])
            else:
                scale = whole if args.scale == "cloud" else scale_of(x, beta)
                x, accepted = hamiltonian_move(x, scale, beta, step)
            step *= math.exp(2.0 * (float(accepted.double().mean()) - 0.65))
    print(
        f"{d} coordinates, {n} particles, {args.start} start, seed {args.seed}, scale {args.scale}, "
        f"{args.moves} moves: error in log Z {log_evidence - log_constant:+.2f} nats after {steps} steps"
    )


if __name__ == "__main__":
    main()

"""Do the U4 options differ on a tone-in-noise threshold? A rough check before building (noise-source U4).

For a 1 kHz tone in white noise (``sonore_infer.stimuli.tone_in_noise``),
this computes, for each U4 option, how much the likelihood gains when the
prediction includes the tone, against a prediction of the noise alone:

    gain = log p(observed | noise + tone) - log p(observed | noise alone)

with the Gaussian likelihood of the default ear (``Model.default()``, SD 10 dB
per cell), and the predictions taken from Monte Carlo cochleagrams instead of
fits:

- ``A`` (one frozen sample): the prediction is the cochleagram of one fixed
  noise exemplar (seed 999), with and without the tone.
- ``C`` (expected cochleagram, observation variance only): the prediction is
  the mean, cell by cell, of ``--samples`` noise exemplars' cochleagrams, with
  and without the tone; variance 10**2.
- ``D`` (expected cochleagram with the noise's own variance): the same mean,
  with variance 10**2 plus each cell's variance over those exemplars.

The observed sounds are other exemplars (seeds 0 to ``--observed`` - 1). No
parameter is fitted and no prior is scored: a fitted "noise alone" could
also raise its spectrum near 1 kHz to absorb part of the tone, and a
hypothesis with a whistle pays the whistle's prior. Both would move every
option's threshold. So this shows only whether the options' likelihoods
treat the tone differently, which is what decides whether a threshold test
can tell them apart. It is an estimate of that, not a threshold.

    python tools/measurements/tone_in_noise_gain.py
"""

import argparse

import numpy as np
import torch

from sonore_infer.model import Model
from sonore_infer.stimuli.tone_in_noise import tone_in_noise_stimulus


def log_likelihood(observed: torch.Tensor, mean: torch.Tensor, variance: torch.Tensor) -> float:
    """Gaussian log density of ``observed`` around ``mean``, summed over cells."""
    return float((-((observed - mean) ** 2) / (2 * variance) - 0.5 * torch.log(2 * np.pi * variance)).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ratios", type=float, nargs="+", default=[0, 6, 12, 18, 24, 30, 36])
    parser.add_argument(
        "--samples", type=int, default=60, help="exemplars for the Monte Carlo mean and variance"
    )
    parser.add_argument("--observed", type=int, default=10, help="observed exemplars per tone level")
    args = parser.parse_args()

    ear = Model.default().ear.cochleagram()
    sigma_y = Model.default().noise.sigma_db

    def cochleagram(sound) -> torch.Tensor:
        return ear(torch.tensor(sound.data[:, 0], dtype=torch.float64))

    def moments(**kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        readings = torch.stack(
            [cochleagram(tone_in_noise_stimulus(seed=1000 + k, **kwargs)) for k in range(args.samples)]
        )
        return readings.mean(0), readings.var(0)

    noise_mean, noise_var = moments(tone_ratio_db=0.0, tone=False)
    frozen_noise = cochleagram(tone_in_noise_stimulus(0.0, tone=False, seed=999))
    observation_var = torch.full_like(noise_mean, sigma_y**2)
    print(
        f"# gain [nats] of 'noise + tone' over 'noise alone', mean (SD) over {args.observed} observed"
        f" exemplars;"
        f" Monte Carlo from {args.samples} exemplars; likelihood SD {sigma_y} dB"
    )
    print("tone_ratio_db  A_frozen  C_expected  D_expected_with_variance")
    for ratio in args.ratios:
        tone_mean, tone_var = moments(tone_ratio_db=ratio)
        frozen_tone = cochleagram(tone_in_noise_stimulus(ratio, seed=999))
        gains: dict[str, list[float]] = {"A": [], "C": [], "D": []}
        for seed in range(args.observed):
            observed = cochleagram(tone_in_noise_stimulus(ratio, seed=seed))
            gains["A"].append(
                log_likelihood(observed, frozen_tone, observation_var)
                - log_likelihood(observed, frozen_noise, observation_var)
            )
            gains["C"].append(
                log_likelihood(observed, tone_mean, observation_var)
                - log_likelihood(observed, noise_mean, observation_var)
            )
            gains["D"].append(
                log_likelihood(observed, tone_mean, observation_var + tone_var)
                - log_likelihood(observed, noise_mean, observation_var + noise_var)
            )
        cells = "  ".join(f"{np.mean(gains[o]):7.1f} ({np.std(gains[o]):.1f})" for o in ("A", "C", "D"))
        print(f"{ratio:13.0f}  {cells}", flush=True)


if __name__ == "__main__":
    main()

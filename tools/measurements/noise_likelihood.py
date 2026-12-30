"""Which likelihood should a random noise source use? (design noise-source, U4)

``noise_fluctuation.py`` measures how far a frozen noise sample's cochleagram
is from another noise's. This tool asks the next question: if the noise
source's excitation is random, the model's likelihood of an observed
cochleagram ``y`` is the average, over noise samples, of the Gaussian
likelihood around each sample's cochleagram (the "marginal" likelihood).
How close do the cheap renderers come to it?

The target, computed by Monte Carlo cell by cell: for each cell,
``log mean_k N(y; r_k, sigma**2)`` over ``K`` cochleagrams ``r_k`` of other
noise samples, summed over cells. Summing per-cell marginals treats cells as
independent; neighboring windows overlap (25 ms windows every 10 ms), so
this is an approximation of the joint marginal, the same one every renderer
below makes.

Compared with it, in nats per second of noise (log likelihood minus the
target's, so negative means the renderer charges the noise hypothesis more
than the marginal does):

- ``frozen``: one fixed sample, ``N(y; r_1, sigma**2)`` (U4 option A).
- ``mean``: the mean cochleagram, ``N(y; mean_k r_k, sigma**2)`` (option C).
- ``mean+var``: the mean cochleagram with each cell's variance widened by
  the noise's own fluctuation, ``N(y; mean, sigma**2 + s**2)`` with ``s**2``
  the variance over samples in that cell (option D).

on two kinds of data: ``recording``, a noise's cochleagram as it is (what a
recorded noise gives), and ``model``, a noise's cochleagram plus Gaussian
noise of SD ``sigma`` in each cell (data drawn from the model itself).

Second, the tool checks option C's recipe as the design first wrote it
(expected power of noise plus tone in each FFT bin, pooled as the ear pools,
then a per-channel correction measured once on noise alone at 70 dB). It
reports the bias, in dB, of the prediction against the Monte Carlo mean
cochleagram in the tone's channel, with the correction applied after adding
the tone's power (``after``) or to the noise's power before (``before``), for
a 1 kHz tone at -10, 0 and +10 dB relative to the noise's total RMS; and, for
pink noise alone at 70, 50, 40 and 35 dB, the largest bias over channels,
which shows whether a correction measured at 70 dB holds near the ear's
20 dB floor.

    python tools/measurements/noise_likelihood.py
    python tools/measurements/noise_likelihood.py --samples 200
"""

import argparse
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from noise_fluctuation import noise  # noqa: E402

from sonore_infer.model import Model  # noqa: E402
from sonore_infer.sources import REFERENCE_RMS  # noqa: E402


def gaussian_log_density(y: torch.Tensor, mean: torch.Tensor, variance: torch.Tensor) -> torch.Tensor:
    """Log density of ``y`` under independent Gaussians, summed over every cell."""
    return (-0.5 * torch.log(2 * math.pi * variance) - (y - mean) ** 2 / (2 * variance)).sum()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--samples", type=int, default=340, help="independent noises per condition")
    parser.add_argument("--observed", type=int, default=20, help="noises used as observations")
    parser.add_argument("--sigma", type=float, default=10.0, help="the likelihood's SD [dB]")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cochleagram = Model.default().ear.cochleagram()
    fs = cochleagram.fs
    n_samples = round(fs)  # 1 s noises
    sigma2 = args.sigma**2
    print(f"# FFT cochleagram (Model.default()), 1 s noises, {args.samples} samples, sigma {args.sigma} dB")

    # Part 1: the renderers against the Monte Carlo marginal.
    print("\n## Log likelihood minus the per-cell Monte Carlo marginal [nats per second]")
    print("noise     data       frozen     mean  mean+var")
    for kind in ("pink", "highpass"):
        generator = torch.Generator().manual_seed(args.seed)
        readings = torch.stack(
            [cochleagram(noise(kind, n_samples, fs, 70.0, generator)) for _ in range(args.samples)]
        )
        for data in ("recording", "model"):
            noise_generator = torch.Generator().manual_seed(args.seed + 1)
            totals = {"frozen": 0.0, "mean": 0.0, "mean+var": 0.0}
            for index in range(args.observed):
                y = readings[index]
                if data == "model":
                    y = y + args.sigma * torch.randn(y.shape, generator=noise_generator, dtype=y.dtype)
                others = torch.cat([readings[:index], readings[index + 1 :]])
                per_sample = -0.5 * math.log(2 * math.pi * sigma2) - (y - others) ** 2 / (2 * sigma2)
                target = float((torch.logsumexp(per_sample, 0) - math.log(others.shape[0])).sum())
                mean = others.mean(0)
                spread = others.var(0)
                variance = torch.full_like(mean, sigma2)
                totals["frozen"] += float(gaussian_log_density(y, others[0], variance)) - target
                totals["mean"] += float(gaussian_log_density(y, mean, variance)) - target
                totals["mean+var"] += float(gaussian_log_density(y, mean, variance + spread)) - target
            print(
                f"{kind:9s} {data:9s}"
                + "".join(f" {totals[name] / args.observed:9.1f}" for name in ("frozen", "mean", "mean+var"))
            )

    # Part 2: option C's recipe as first written.
    weights = cochleagram._weights(torch.float64, torch.device("cpu"))  # (channels, bins)
    hann = torch.hann_window(cochleagram.win_samples, periodic=False, dtype=torch.float64)

    def power(x: torch.Tensor) -> torch.Tensor:
        """Power in each FFT bin of each window, as the ear frames the sound."""
        frames = x.unfold(-1, cochleagram.win_samples, cochleagram.hop_samples) * hann
        return torch.fft.rfft(frames, n=cochleagram.fft_size).abs() ** 2

    def ear_from_power(bin_power: torch.Tensor) -> torch.Tensor:
        """The ear's reading (channels, windows) if each bin's magnitude were the root of its power."""
        pooled = bin_power.clamp_min(1e-300).sqrt() @ weights.T
        level = 20 * torch.log10(pooled.clamp_min(1e-300) / REFERENCE_RMS)
        return level.clamp_min(cochleagram.floor_db).transpose(-1, -2)

    def noise_power_and_mean(kind: str, level_db: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        generator = torch.Generator().manual_seed(args.seed + 2)
        sounds = torch.stack([noise(kind, n_samples, fs, level_db, generator) for _ in range(args.samples)])
        stationary = power(sounds).mean(dim=(0, 1), keepdim=True)[0]  # (1, bins): averaged over windows
        return sounds, stationary, cochleagram(sounds).mean(0)

    sounds, noise_power, monte_carlo = noise_power_and_mean("pink", 70.0)
    noise_power = noise_power.expand(monte_carlo.shape[-1], -1)
    correction = (monte_carlo - ear_from_power(noise_power)).mean(-1, keepdim=True)  # (channels, 1)
    loudest_channel = weights.argmax(0)  # each bin's channel, to carry the correction to bins
    bin_scale = 10 ** (correction[loudest_channel, 0] / 10)
    tone_channel = int(torch.as_tensor(cochleagram.cfs - 1000.0).abs().argmin())
    times = torch.arange(n_samples, dtype=torch.float64) / fs

    print(f"\n## Option C's bias in the tone's channel ({cochleagram.cfs[tone_channel]:.0f} Hz), dB")
    print("tone re noise RMS   after  before")
    for relative_db in (-10.0, 0.0, 10.0):
        amplitude = REFERENCE_RMS * 10 ** ((70.0 + relative_db) / 20) * math.sqrt(2)
        tone = amplitude * torch.sin(2 * math.pi * 1000.0 * times)
        target = cochleagram(sounds + tone).mean(0)
        tone_power = power(tone)
        after = ear_from_power(noise_power + tone_power) + correction
        before = ear_from_power(noise_power * bin_scale + tone_power)
        bias_after = float((after - target)[tone_channel].mean())
        bias_before = float((before - target)[tone_channel].mean())
        print(f"{relative_db:+17.0f} {bias_after:7.2f} {bias_before:7.2f}")

    print("\n## Option C on pink noise alone, correction measured at 70 dB: largest bias over channels")
    for level_db in (70.0, 50.0, 40.0, 35.0):
        _, level_power, level_mean = noise_power_and_mean("pink", level_db)
        predicted = ear_from_power(level_power.expand(level_mean.shape[-1], -1) * bin_scale)
        bias = (predicted - level_mean).mean(-1)
        worst = int(bias.abs().argmax())
        print(f"{level_db:4.0f} dB: {float(bias[worst]):+.2f} dB at {cochleagram.cfs[worst]:.0f} Hz")


if __name__ == "__main__":
    main()

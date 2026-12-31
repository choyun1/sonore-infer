"""Check the expected cochleagram of a noise source against Monte Carlo (design noise-source U4's pass rule).

U4 (D) scores a noise source by one Gaussian per cell, with mean the cell's
expected reading and variance ``sigma**2 + s**2`` (``s**2`` the reading's
variance over noise samples), computed without drawing a sample
(``sonore_infer.expected_noise``). The pass rule, written in the design
before this check: for pink and high-pass noise at 35, 40, 50 and 70 dB, and
for a 1 kHz tone at -10, 0 and +10 dB relative to the pink noise's total RMS
at 70 dB, on both kinds of data,

1. (D)'s log likelihood is within 5 nats per second of the Monte Carlo
   marginal (the log of the mean, over ``--samples`` noise samples, of each
   cell's Gaussian density around that sample's reading, summed over cells);
2. (D)'s mean is within 0.3 dB of the Monte Carlo mean reading in every
   channel (the mean over windows of the difference).

The noises are drawn from the noise source's own process: pink noise
filtered by the source's bands with the spectral shape at 0 dB ("pink"), or
at 0 dB from 3 kHz up and -60 dB below it ("high-pass"), with a constant
level. "Recording" data are another sample's cochleagram as it is; "model"
data add Gaussian noise of SD ``sigma`` to each cell. Option (C) (the same
mean with variance ``sigma**2``) is reported too, for comparison.

    python tools/measurements/noise_expected_check.py
"""

import argparse
import math

import torch

from sonore_infer import expected_noise
from sonore_infer.erb import freq_to_erb
from sonore_infer.model import Model
from sonore_infer.noise import band_power_gains, noise_psd, pink_power
from sonore_infer.priors import noise_spectrum_grid
from sonore_infer.sources import REFERENCE_RMS


def gaussian(y: torch.Tensor, mean: torch.Tensor, variance: torch.Tensor) -> torch.Tensor:
    return -0.5 * torch.log(2 * math.pi * variance) - (y - mean) ** 2 / (2 * variance)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--samples", type=int, default=340, help="noise samples for the Monte Carlo")
    parser.add_argument("--observed", type=int, default=20, help="observed noises per condition")
    parser.add_argument("--sigma", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    ear = Model.default().ear.cochleagram()
    fs, n_samples = ear.fs, round(ear.fs)
    freqs = torch.fft.rfftfreq(n_samples, 1 / fs, dtype=torch.float64)
    grid = noise_spectrum_grid()
    gains = band_power_gains(freqs, grid, float(grid[1] - grid[0]))
    pink = pink_power(freqs)
    t = torch.arange(n_samples, dtype=torch.float64) / fs
    sigma2 = args.sigma**2
    shapes = {
        "pink": torch.zeros(len(grid), dtype=torch.float64),
        "high-pass": torch.where(grid >= float(freq_to_erb(3000.0)), 0.0, -60.0).to(torch.float64),
    }
    conditions = [(shape, level, None) for shape in shapes for level in (35.0, 40.0, 50.0, 70.0)]
    conditions += [("pink", 70.0, ratio) for ratio in (-10.0, 0.0, 10.0)]
    generator = torch.Generator().manual_seed(args.seed)
    print(
        f"# FFT ear (Model.default()), 1 s noises, {args.samples} Monte Carlo samples, sigma {args.sigma} dB"
    )
    print("# nats per second: option minus the Monte Carlo marginal, mean over observed noises")
    print("noise      level  tone  D_recording  D_model  C_recording  C_model  max_mean_bias_db  pass")
    all_pass = True
    for shape, level, ratio in conditions:
        psd = noise_psd(shapes[shape], gains, pink, n_samples)
        amplitude = REFERENCE_RMS * 10 ** (level / 20)
        tone = torch.zeros(n_samples, dtype=torch.float64)
        if ratio is not None:
            tone = (
                math.sqrt(2)
                * REFERENCE_RMS
                * 10 ** ((level + ratio) / 20)
                * torch.cos(2 * math.pi * 1000 * t)
            )
        spectrum = expected_noise.windowed_spectrum(psd, n_samples, ear)
        mean_square = torch.full((ear.n_windows(n_samples),), amplitude**2, dtype=torch.float64)
        mean, variance = expected_noise.expected_reading(ear, tone, [(spectrum, mean_square)])

        def draw(
            tone: torch.Tensor = tone, psd: torch.Tensor = psd, amplitude: float = amplitude
        ) -> torch.Tensor:
            white = torch.randn(n_samples, generator=generator, dtype=torch.float64)
            return ear(tone + torch.fft.irfft(torch.fft.rfft(white) * psd.sqrt(), n=n_samples) * amplitude)

        readings = torch.stack([draw() for _ in range(args.samples)])
        bias = float((mean - readings.mean(0)).mean(-1).abs().max())
        results = {"D_recording": [], "D_model": [], "C_recording": [], "C_model": []}
        for _ in range(args.observed):
            recording = draw()
            model_data = recording + args.sigma * torch.randn(
                recording.shape, generator=generator, dtype=torch.float64
            )
            for kind, y in (("recording", recording), ("model", model_data)):
                marginal = (
                    torch.logsumexp(gaussian(y[None], readings, torch.tensor(sigma2)), 0)
                    - math.log(args.samples)
                ).sum()
                results[f"D_{kind}"].append(float(gaussian(y, mean, sigma2 + variance).sum() - marginal))
                results[f"C_{kind}"].append(float(gaussian(y, mean, torch.tensor(sigma2)).sum() - marginal))
        averages = {name: sum(values) / len(values) for name, values in results.items()}  # per 1 s sound
        passed = abs(averages["D_recording"]) <= 5 and abs(averages["D_model"]) <= 5 and bias <= 0.3
        all_pass &= passed
        tone_text = "none" if ratio is None else f"{ratio:+.0f}"
        widths = (11, 7, 11, 7)
        pairs = zip(results, widths, strict=True)
        columns = "  ".join(f"{averages[name]:{width}.1f}" for name, width in pairs)
        verdict = "yes" if passed else "NO"
        print(f"{shape:10s} {level:5.0f}  {tone_text:>4s}  {columns}  {bias:16.2f}  {verdict}", flush=True)
    print(f"pass rule met on every condition: {'yes' if all_pass else 'NO'}")


if __name__ == "__main__":
    main()

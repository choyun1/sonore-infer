"""How much does a frozen noise sample's cochleagram differ from another noise's? (design noise-source)

A noise source in BASS is rendered from one fixed ("frozen") sample of pink
noise [App. A.5 of Cusimano et al., 2024]. A recorded noise is a different
sample, so even when the model's noise has exactly the right spectrum and
level, its cochleagram differs from the observed one cell by cell, because
each cell is the level of a random signal in one channel over one 25 ms
window. This tool measures that difference with the model's default ear
(``Model.default().ear.cochleagram()``, the FFT cochleagram with BASS's
gain), for two noises:

- ``pink``: pink noise (power falling 3 dB per octave) from 20 Hz up, the
  excitation BASS renders.
- ``highpass``: white noise above 3 kHz, a stand-in for a fricative such as
  "s" (a choice made here, not measured from speech).

Each noise is ``--duration`` s long at ``--level`` dB re RMS 1e-6 (the
model's reference). For each, it draws ``--samples`` independent noises and
reports, per channel, the SD over cells of:

- ``between``: the difference, in dB, between two independent samples'
  cochleagrams. This is the mismatch a frozen-sample renderer has with a
  recorded noise of the same spectrum and level.
- ``average_k``: the difference between one sample's cochleagram and the
  mean, in dB cell by cell, of the cochleagrams of ``k`` other samples (for
  each ``k`` in ``--average``). This is the mismatch of a renderer that
  averages ``k`` frozen samples' cochleagrams.
- ``to_mean``: the difference between one sample's cochleagram and the mean
  cochleagram over all samples (the mean of the dB readings, cell by cell,
  which is the deterministic prediction with the smallest mean squared
  error). This is the mismatch a renderer that predicts the expected
  cochleagram has.

It also converts each into what it costs in the likelihood: with a Gaussian
likelihood of SD ``sigma`` dB on each cell (BASS's 10 dB), a mismatch of SD
``d`` lowers the log likelihood by ``d**2 / (2 * sigma**2)`` per cell on
average, summed over the channels and the 100 windows of each second.

    python tools/measurements/noise_fluctuation.py
    python tools/measurements/noise_fluctuation.py --level 60 --samples 100 --average 4
"""

import argparse
import math

import torch

from sonore_infer.model import Model
from sonore_infer.sources import REFERENCE_RMS


def noise(kind: str, n_samples: int, fs: float, level_db: float, generator: torch.Generator) -> torch.Tensor:
    """One noise of ``kind`` ("pink" or "highpass"), ``n_samples`` long, at ``level_db`` dB re RMS 1e-6."""
    white = torch.randn(n_samples, generator=generator, dtype=torch.float64)
    spectrum = torch.fft.rfft(white)
    freqs = torch.fft.rfftfreq(n_samples, 1 / fs, dtype=torch.float64)
    if kind == "pink":
        gain = torch.where(freqs >= 20, 1 / freqs.clamp_min(20).sqrt(), torch.zeros_like(freqs))
    elif kind == "highpass":
        gain = (freqs >= 3000).to(torch.float64)
    else:
        raise ValueError(f"unknown noise {kind!r}")
    shaped = torch.fft.irfft(spectrum * gain, n=n_samples)
    rms = shaped.pow(2).mean().sqrt()
    return shaped / rms * REFERENCE_RMS * 10 ** (level_db / 20)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--duration", type=float, default=1.0, help="each noise's length [s]")
    parser.add_argument("--level", type=float, default=70.0, help="each noise's level [dB re RMS 1e-6]")
    parser.add_argument("--samples", type=int, default=340, help="independent noises per kind")
    parser.add_argument("--sigma", type=float, default=10.0, help="the likelihood's SD [dB]")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--average", type=int, nargs="+", default=[2, 4, 8, 16], help="k values for average_k"
    )
    args = parser.parse_args()

    cochleagram = Model.default().ear.cochleagram()
    n_samples = round(args.duration * cochleagram.fs)
    cfs = cochleagram.cfs
    print(
        f"# FFT cochleagram (Model.default()), {cochleagram.n_channels} channels, "
        f"{args.duration} s noises at {args.level} dB, {args.samples} samples, sigma {args.sigma} dB"
    )
    for kind in ("pink", "highpass"):
        generator = torch.Generator().manual_seed(args.seed)
        readings = torch.stack(
            [
                cochleagram(noise(kind, n_samples, cochleagram.fs, args.level, generator))
                for _ in range(args.samples)
            ]
        )  # (samples, channels, windows)
        n_windows = readings.shape[-1]
        between = (readings[0::2] - readings[1::2]).std(dim=(0, 2))
        to_mean = (readings - readings.mean(0)).std(dim=(0, 2))
        mean_level = readings.mean(dim=(0, 2))
        cells_per_second = cochleagram.n_channels / cochleagram.hop_dur

        def cost(sd: torch.Tensor, cells_per_second: float = cells_per_second) -> float:
            """Mean log-likelihood loss per second of sound [nats] for per-channel mismatch SDs ``sd``."""
            return float((sd**2).mean() / (2 * args.sigma**2) * cells_per_second)

        print(f"\n## {kind} ({n_windows} windows per sample)")
        print("channel  cf_hz  mean_reading_db  between_sd_db  to_mean_sd_db")
        for channel in range(0, cochleagram.n_channels, 7):
            print(
                f"{channel:7d} {cfs[channel]:6.0f} {float(mean_level[channel]):16.1f}"
                f" {float(between[channel]):14.2f} {float(to_mean[channel]):14.2f}"
            )
        print(
            f"all channels: between SD {math.sqrt(float((between**2).mean())):.2f} dB, "
            f"to_mean SD {math.sqrt(float((to_mean**2).mean())):.2f} dB (root mean square over channels)"
        )
        print(
            f"log-likelihood loss per second at sigma {args.sigma}: frozen sample {cost(between):.0f} nats, "
            f"expected cochleagram {cost(to_mean):.0f} nats"
        )
        for k in args.average:
            groups = readings.shape[0] // (k + 1)
            sets = readings[: groups * (k + 1)].reshape(groups, k + 1, *readings.shape[1:])
            average = (sets[:, 0] - sets[:, 1:].mean(1)).std(dim=(0, 2))
            print(
                f"average of {k:2d} frozen samples: SD {math.sqrt(float((average**2).mean())):.2f} dB, "
                f"loss {cost(average):.0f} nats per second ({groups} comparisons)"
            )


if __name__ == "__main__":
    main()

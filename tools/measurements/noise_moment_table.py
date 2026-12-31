"""Measure the reading offsets and spreads that the expected cochleagram uses (design noise-source U4 (D)).

``sonore_infer.expected_noise`` predicts a cell's reading from the mean
magnitude in each FFT bin, pooled as the ear pools: the level ``L0``
(``expected_noise.pooled_level``). The ear's actual reading of a random
noise, a log, averages below ``L0`` and scatters around its mean. This
tool measures, per channel of the default FFT ear, against the cell's
spread ratio (``expected_noise.spread_ratio``: how much a tone steadies the
reading, 0 for a tone alone, 1 for noise alone):

- ``offset_db``: mean reading minus ``L0``;
- ``sd_db``: the SD of the reading over noise samples,

each also against the distance of ``L0`` above the ear's floor (-10 to 40 dB
in 2.5 dB steps), since the floor clips the reading: the readings are taken
without a floor and clipped at each distance afterwards. The spread ratios
are 0, 0.01, 0.02, 0.05 and 0.1 to 1 in steps of 0.1, finer near 0.

It measures them by Monte Carlo: pink noise filtered flat over the noise source's band (the
process the noise source draws from) at 70 dB, 50 dB above the ear's floor
with the ear's floor removed, plus a tone at the channel's center frequency
whose level makes the channel's spread ratio, averaged over windows, the
value in the grid. Tones go into every 16th channel at once (16 passes); the tone of one pass
in a channel 16 channels (8.6 ERB) away from another is taken not to
change it. Each spread ratio takes ``--samples`` noises of 1 s, and the windows
whose 25 ms span is wholly inside the sound are used. Writes
``src/sonore_infer/noise_moments.npz``.

    python tools/measurements/noise_moment_table.py
"""

import argparse
import dataclasses
import math
from pathlib import Path

import numpy as np
import torch

from sonore_infer import expected_noise
from sonore_infer.cochleagram import FFTCochleagram
from sonore_infer.model import Model
from sonore_infer.noise import band_power_gains, noise_psd, pink_power
from sonore_infer.priors import noise_spectrum_grid
from sonore_infer.sources import REFERENCE_RMS

RATIOS = np.array([0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
# the predicted level L0 minus the ear's floor [dB]
DISTANCES = np.arange(-10.0, 40.1, 2.5)
LEVEL_DB = 70.0
SPACING = 16


def tone_scale(
    ratio: float,
    channel: int,
    unit_spectrum: torch.Tensor,
    noise_bins: torch.Tensor,
    weights: torch.Tensor,
    ear: FFTCochleagram,
) -> float:
    """The amplitude of the unit tone whose spread ratio in ``channel``
    (``expected_noise.spread_ratio``, averaged over windows) is ``ratio``, by bisection over the
    log of the amplitude."""
    # the channel's own bins and a few windows suffice: the tone is steady and the weights elsewhere
    # are negligible
    bins = torch.nonzero(weights[channel] > 1e-6 * weights[channel].max()).flatten()
    bins = torch.arange(max(0, int(bins[0]) - 8), min(weights.shape[1], int(bins[-1]) + 9))
    windows = slice(10, 20)
    tone, noise = unit_spectrum[windows, bins], noise_bins[windows, bins]
    weight = weights[channel : channel + 1, bins]
    low, high = -8.0, 8.0
    for _ in range(40):
        middle = (low + high) / 2
        got = expected_noise.spread_ratio(10**middle * tone, noise, weight, ear)
        low, high = (middle, high) if float(got.mean()) > ratio else (low, middle)
    return 10 ** ((low + high) / 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--samples", type=int, default=60, help="noises per spread ratio and pass")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=expected_noise.TABLE_PATH)
    args = parser.parse_args()

    ear = Model.default().ear.cochleagram()
    fs, n_samples = ear.fs, round(ear.fs)
    freqs = torch.fft.rfftfreq(n_samples, 1 / fs, dtype=torch.float64)
    grid = noise_spectrum_grid()
    gains = band_power_gains(freqs, grid, float(grid[1] - grid[0]))
    pink = pink_power(freqs)
    psd = noise_psd(torch.zeros(len(grid), dtype=torch.float64), gains, pink, n_samples)
    amplitude = REFERENCE_RMS * 10 ** (LEVEL_DB / 20)
    spectrum = expected_noise.windowed_spectrum(psd, n_samples, ear)
    weights = ear._weights(torch.float64, torch.device("cpu"))
    t = torch.arange(n_samples, dtype=torch.float64) / fs
    cfs = ear.cfs
    unfloored = dataclasses.replace(ear, floor_db=-1000.0)
    generator = torch.Generator().manual_seed(args.seed)
    shape = (ear.n_channels, len(RATIOS), len(DISTANCES))
    # a tone alone reads exactly L0 (each bin's magnitude is its steady one), so its clipped
    # reading is max(L0, floor) and it does not vary
    offsets = np.zeros(shape)
    offsets[:, 0, :] = np.maximum(-DISTANCES, 0.0)[None, :]
    spreads = np.zeros(shape)
    for first in range(SPACING):
        channels = list(range(first, ear.n_channels, SPACING))
        unit_tones = [torch.cos(2 * math.pi * float(cfs[c]) * t) for c in channels]
        unit_spectra = [expected_noise.window_spectrum(tone, ear) for tone in unit_tones]  # (windows, bins)
        mean_square = torch.full((ear.n_windows(n_samples),), amplitude**2, dtype=torch.float64)
        noise_bins = mean_square[:, None] * spectrum[None, :]
        for column, ratio in enumerate(RATIOS):
            if ratio == 0:
                continue
            tone = torch.zeros(n_samples, dtype=torch.float64)
            if ratio < 1:
                for c, unit, unit_spectrum in zip(channels, unit_tones, unit_spectra, strict=True):
                    tone = tone + tone_scale(float(ratio), c, unit_spectrum, noise_bins, weights, ear) * unit
            # L0 as the model computes it, (windows, channels)
            tone_spectrum = expected_noise.window_spectrum(tone, ear)
            level = expected_noise.pooled_level(tone_spectrum, noise_bins, weights)
            readings = []
            for _ in range(args.samples):
                white = torch.randn(n_samples, generator=generator, dtype=torch.float64)
                noise = torch.fft.irfft(torch.fft.rfft(white) * psd.sqrt(), n=n_samples) * amplitude
                readings.append(unfloored(tone + noise).T - level)  # reading minus L0, (windows, channels)
            stack = torch.stack(readings)  # (samples, windows, channels)
            for c in channels:
                for row, distance in enumerate(DISTANCES):
                    # a floor `distance` dB below L0 clips the reading minus L0 at -distance
                    clipped = stack[:, :, c].clamp_min(-float(distance))
                    offsets[c, column, row] = float(clipped.mean())
                    spreads[c, column, row] = float(clipped.var(0).mean().sqrt())
        print(f"pass {first + 1} of {SPACING} done (channels {channels})", flush=True)
    np.savez(
        args.out,
        ratios=RATIOS,
        distances=DISTANCES,
        offset_db=offsets,
        sd_db=spreads,
        fs=ear.fs,
        win_samples=ear.win_samples,
        hop_samples=ear.hop_samples,
        n_channels=ear.n_channels,
    )
    print(f"wrote {args.out}")
    unclipped = len(DISTANCES) - 1
    for c in (0, 16, 32, 48, 63):
        print(
            f"channel {c} ({cfs[c]:.0f} Hz), floor 40 dB below L0, by spread ratio {RATIOS.tolist()}: "
            f"offset {np.round(offsets[c, :, unclipped], 2)}, sd {np.round(spreads[c, :, unclipped], 2)}"
        )


if __name__ == "__main__":
    main()

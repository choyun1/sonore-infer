"""Rendering a noise source's waveform from one fixed noise sample (design noise-source U2, U4 (A)).

The paper renders a noise event as pink noise, multiplied in time by the
event's level trajectory, then filtered in the frequency domain by
half-overlapping cosine-shaped bands, one per point of the spectral shape's
grid, each scaled by the shape at that point [App. A.5 of Cusimano et al.,
2024]. The noise is one sample drawn once with a fixed seed ("frozen"), so
the waveform is a differentiable function of the levels and the shape.

Here the bands are cosine-shaped in amplitude on the ERB-number axis, each
reaching from one grid point to the next, so their squares add up to 1
between the first and last grid points: with the shape at 0 dB everywhere
the filter passes that range unchanged in power and tapers to zero over one
grid step beyond each end. The pink sample is scaled so that, through that
flat filter, its RMS over the whole sound is 1; a level trajectory of ``a``
dB then gives a noise whose RMS is ``a`` dB re the model's reference RMS
(1e-6), the definition design noise-source U2 gives. Whether the paper's
code normalizes the same way was not checked (U2).

Each source draws its own sample, seeded from its name, so two noise
sources in one scene are not the same noise.
"""

from __future__ import annotations

import functools
import math
import zlib

import torch

from sonore_infer.erb import freq_to_erb
from sonore_infer.sources import REFERENCE_RMS

# the pink excitation starts here [Hz]; below it the sample is silent
PINK_LOW_HZ = 20.0


def band_power_gains(freqs_hz: torch.Tensor, grid_erb: torch.Tensor, step_erb: float) -> torch.Tensor:
    """The squared gain of each band at each frequency, shape ``(len(freqs_hz), len(grid_erb))``.

    Band ``k`` is ``cos(pi/2 * (e - grid[k]) / step)`` in amplitude for ERB
    numbers ``e`` within one step of its center, and zero beyond, so
    neighboring bands' squares add up to 1 between their centers.
    """
    erbs = freq_to_erb(freqs_hz.clamp_min(1e-3))
    distance = (erbs[:, None] - grid_erb[None, :]) / step_erb
    amplitude = torch.cos(0.5 * math.pi * distance) * (distance.abs() < 1)
    return amplitude**2


# powers and magnitudes below this are treated as exactly 0 by safe_sqrt and safe_divide: far below
# any level the ear reads (its floor is 20 dB re 1e-6), and large enough that the square root's
# second derivative there stays finite in float64, as the Laplace estimate's Hessian needs
NEGLIGIBLE = 1e-30


def safe_sqrt(value: torch.Tensor) -> torch.Tensor:
    """``sqrt(value)``, and 0 with a zero gradient (of every order) where ``value`` is below
    :data:`NEGLIGIBLE`, where the square root's derivatives would overflow."""
    keep = value > NEGLIGIBLE
    return torch.where(keep, torch.where(keep, value, torch.ones_like(value)).sqrt(), torch.zeros_like(value))


def safe_divide(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    """``numerator / denominator``, and 0 with a zero gradient where ``denominator`` is below
    :data:`NEGLIGIBLE`."""
    keep = denominator > NEGLIGIBLE
    safe = torch.where(keep, denominator, torch.ones_like(denominator))
    return torch.where(keep, numerator / safe, torch.zeros_like(numerator))


def power_gain(spectrum_db: torch.Tensor, band_gains: torch.Tensor) -> torch.Tensor:
    """The filter's power gain at each frequency: the bands' squared gains weighted by the
    spectral shape, ``sum_k w_k(f)^2 10^(H_k / 10)``."""
    return band_gains @ 10 ** (spectrum_db / 10)


def pink_power(freqs_hz: torch.Tensor) -> torch.Tensor:
    """The pink excitation's power at each frequency, ``1/f`` from ``PINK_LOW_HZ`` up, 0 below."""
    return torch.where(
        freqs_hz >= PINK_LOW_HZ, 1 / freqs_hz.clamp_min(PINK_LOW_HZ), torch.zeros_like(freqs_hz)
    )


def noise_psd(
    spectrum_db: torch.Tensor, band_gains: torch.Tensor, pink: torch.Tensor, n_samples: int
) -> torch.Tensor:
    """The power spectral density, at the ``n_samples``-point FFT's bins (one-sided), of the
    noise process the renderer draws from, with unit amplitude: pink power times the filter's
    power gain, scaled so that with the shape at 0 dB the per-sample variance is 1 (the
    expected value of what :func:`frozen_excitation` sets exactly for its one sample)."""
    flat = band_gains.sum(-1)
    unit = torch.fft.irfft(pink * flat, n=n_samples)[0]  # per-sample variance of the flat noise
    return pink * power_gain(spectrum_db, band_gains) / unit


@functools.lru_cache(maxsize=16)
def frozen_excitation(
    name: str, n_samples: int, fs: float, grid_key: tuple[float, float, int], step_erb: float
) -> torch.Tensor:
    """The fixed pink noise sample of the source called ``name``, ``n_samples`` long, scaled so
    that through the flat filter (shape 0 dB on the grid ``grid_key`` = (first ERB number,
    step, number of points)) its RMS is 1. Seeded from ``name`` (CRC-32)."""
    generator = torch.Generator().manual_seed(zlib.crc32(name.encode()))
    white = torch.randn(n_samples, generator=generator, dtype=torch.float64)
    freqs = torch.fft.rfftfreq(n_samples, 1 / fs, dtype=torch.float64)
    pink_gain = torch.where(
        freqs >= PINK_LOW_HZ, freqs.clamp_min(PINK_LOW_HZ).rsqrt(), torch.zeros_like(freqs)
    )
    spectrum = torch.fft.rfft(white) * pink_gain
    first, step, count = grid_key
    grid = first + step * torch.arange(count, dtype=torch.float64)
    flat = band_power_gains(freqs, grid, step_erb).sum(-1)
    filtered = torch.fft.irfft(spectrum * flat.sqrt(), n=n_samples)
    rms = filtered.pow(2).mean().sqrt()
    return torch.fft.irfft(spectrum, n=n_samples) / rms


def render_noise(
    excitation: torch.Tensor,
    level_db: torch.Tensor,
    gate: torch.Tensor,
    spectrum_db: torch.Tensor,
    band_gains: torch.Tensor,
) -> torch.Tensor:
    """The noise waveform: ``excitation`` times ``gate * 10^(level_db / 20)`` (per sample) times the
    reference RMS, then filtered by the bands scaled by ``spectrum_db`` (``band_gains`` from
    :func:`band_power_gains` at the excitation's FFT frequencies)."""
    amplitude = gate * REFERENCE_RMS * 10 ** (level_db / 20)
    spectrum = torch.fft.rfft(excitation * amplitude)
    # outside the bands the power gain is exactly 0, where a square root's derivatives are infinite
    gain = safe_sqrt(power_gain(spectrum_db, band_gains))
    return torch.fft.irfft(spectrum * gain, n=excitation.shape[-1])

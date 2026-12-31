"""The expected cochleagram of a scene with noise sources, and its variance (design noise-source U4 (C), (D)).

A noise source's excitation is random, so the cochleagram it gives is
random too. The likelihood the generative model defines for it is the
Gaussian likelihood averaged over noise samples. Option (D) approximates
that average by one Gaussian per cell, whose mean is the cell's expected
reading and whose variance is the observation noise's plus the reading's own
variance over noise samples; option (C) uses the same mean with the
observation noise's variance only. Here both are computed for the FFT ear
(:class:`~sonore_infer.cochleagram.FFTCochleagram`) without drawing a noise
sample:

1. **Expected power in each FFT bin of each window.** The scene's other
   sources (harmonics, whistles) are deterministic: their power in each bin is
   that of their waveform's windowed FFT. A noise source with power spectral
   density ``S(f)`` and amplitude ``a(t)`` puts expected power
   ``a_m^2 K(f)`` into window ``m``, where ``K`` is ``S`` smoothed by the
   window's own spectrum (the FFT of the noise's autocorrelation times the
   window's), and ``a_m^2`` is the amplitude's square averaged over the
   window with the window's weights. That treats the amplitude as constant
   within one 25 ms window, an approximation. Expected powers add, because
   the noise is independent of everything else and has mean zero.
2. **Pooling.** The ear pools magnitudes into channels; here each bin's
   mean magnitude (a Rice distribution's, for a steady component in
   Gaussian noise) is pooled with the same weights, and read in dB: the
   level ``L0`` of each cell.
3. **The mean and spread of the dB reading.** The ear's reading is not
   ``L0``: the log of a random pooled magnitude averages below the log of
   its mean, and the ear clips readings at its floor. All of it depends on the channel (how many FFT
   bins it pools), on how much a tone steadies the reading (a tone well above
   the noise leaves it steady), and on how far ``L0`` is above the floor. How
   much a tone steadies a cell is summarized by its *spread ratio*
   (:func:`spread_ratio`): the reading's approximate SD, from an expansion
   of each bin's magnitude, with the tone, over the same without it. So the
   offset of the mean reading from ``L0``, and its SD ``s``, are read from a
   table measured once by Monte Carlo, per channel, against the spread ratio
   and the distance (``tools/measurements/noise_moment_table.py``;
   the table is ``noise_moments.npz`` beside this module). The cell's mean
   is ``L0`` plus the offset, and the noise's variance is ``s^2``.

Checked against the Monte Carlo marginal in
``tools/measurements/noise_expected_check.py`` (design noise-source U4's
pass rule).
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import torch

from sonore_infer.cochleagram import REFERENCE_RMS, FFTCochleagram
from sonore_infer.noise import safe_divide, safe_sqrt

TABLE_PATH = Path(__file__).with_name("noise_moments.npz")


def window_spectrum(waveform: torch.Tensor, ear: FFTCochleagram) -> torch.Tensor:
    """The complex FFT of each of the ear's Hann windows of ``waveform``, shape
    ``(n_windows, fft_size // 2 + 1)``, in the ear's FFT units."""
    hann = torch.hann_window(ear.win_samples, periodic=False, dtype=waveform.dtype)
    windows = waveform.unfold(-1, ear.win_samples, ear.hop_samples) * hann
    return torch.fft.rfft(windows, n=ear.fft_size)


def window_power(waveform: torch.Tensor, ear: FFTCochleagram) -> torch.Tensor:
    """The power of each FFT bin of each of the ear's windows of ``waveform``, shape
    ``(n_windows, fft_size // 2 + 1)``, in the ear's FFT units."""
    spectrum = window_spectrum(waveform, ear)
    return spectrum.real**2 + spectrum.imag**2


def window_mean_square(amplitude: torch.Tensor, ear: FFTCochleagram) -> torch.Tensor:
    """``a_m^2``: the square of ``amplitude`` (per sample) averaged over each window with the
    window's squared weights, shape ``(n_windows,)``."""
    hann2 = torch.hann_window(ear.win_samples, periodic=False, dtype=amplitude.dtype) ** 2
    windows = (amplitude**2).unfold(-1, ear.win_samples, ear.hop_samples)
    return windows @ hann2 / hann2.sum()


@functools.lru_cache(maxsize=4)
def _window_autocorrelation(win_samples: int) -> torch.Tensor:
    """The Hann window's autocorrelation at lags 0 .. ``win_samples`` - 1."""
    hann = torch.hann_window(win_samples, periodic=False, dtype=torch.float64)
    return torch.stack([(hann[: win_samples - lag] * hann[lag:]).sum() for lag in range(win_samples)])


def windowed_spectrum(psd: torch.Tensor, n_samples: int, ear: FFTCochleagram) -> torch.Tensor:
    """``K(f)``: the expected power in each of the ear's FFT bins of one window of a stationary
    noise with unit amplitude, whose power spectral density at the ``n_samples``-point FFT's bins
    (one-sided, mean over the two-sided spectrum equal to the per-sample variance) is ``psd``.

    It is the FFT of the noise's autocorrelation times the window's, over the lags a window
    spans (the expected periodogram of a windowed stationary signal)."""
    lags = ear.win_samples
    autocorrelation = torch.fft.irfft(psd, n=n_samples)[:lags]  # r[0] = per-sample variance
    window_autocorrelation = _window_autocorrelation(lags).to(psd.dtype)
    product = autocorrelation * window_autocorrelation
    sequence = torch.zeros(ear.fft_size, dtype=psd.dtype)
    sequence = sequence.index_put((torch.arange(lags),), product)
    sequence = sequence.index_put((ear.fft_size - torch.arange(1, lags),), product[1:])
    return torch.fft.rfft(sequence).real.clamp_min(0)


@functools.lru_cache(maxsize=1)
def _table() -> dict[str, np.ndarray]:
    with np.load(TABLE_PATH) as data:
        return {name: data[name] for name in data.files}


def _table_lookup(table: torch.Tensor, ratios: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
    """``table`` (channels, spread ratios, distances) at each cell's spread ratio and distance, shape
    (channels, windows): linear between the table's points on each axis, held at the ends."""
    grid = _table()
    ratio_grid = torch.as_tensor(grid["ratios"], dtype=ratios.dtype)
    distance_grid = torch.as_tensor(grid["distances"], dtype=ratios.dtype)
    ratio = ratios.clamp(0, 1)
    high = torch.searchsorted(ratio_grid, ratio.detach().contiguous()).clamp(1, len(ratio_grid) - 1)
    low = high - 1
    ratio_weight = (ratio - ratio_grid[low]) / (ratio_grid[high] - ratio_grid[low])
    step = float(distance_grid[1] - distance_grid[0])
    position = ((distances - distance_grid[0]) / step).clamp(0, len(distance_grid) - 1 - 1e-9)
    near = position.detach().floor().long()
    distance_weight = position - near
    rows = torch.arange(table.shape[0])[:, None]

    def at(ratio_index: torch.Tensor) -> torch.Tensor:
        return (
            table[rows, ratio_index, near] * (1 - distance_weight)
            + table[rows, ratio_index, near + 1] * distance_weight
        )

    return at(low) * (1 - ratio_weight) + at(high) * ratio_weight


# above this ratio of a bin's steady power to its noise power, the Rice mean and variance are taken
# from their large-ratio expansions, where the exact forms lose their precision to cancellation
RICE_LARGE_RATIO = 1e3


def _rice_ratio(tone_power: torch.Tensor, noise: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``kappa = tone_power / noise`` and whether it is large; where it is, the ratio returned is
    held at :data:`RICE_LARGE_RATIO`, so the exact forms (unused there) keep finite gradients."""
    large = tone_power > RICE_LARGE_RATIO * noise
    kappa = safe_divide(tone_power, noise)
    return torch.where(large, torch.full_like(kappa, RICE_LARGE_RATIO), kappa), large


def rice_mean(tone_power: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """The mean magnitude of an FFT bin holding a steady component of power ``tone_power`` plus
    circular Gaussian noise of expected power ``noise`` (a Rice distribution):
    ``sqrt(noise) sqrt(pi / 4) L_1/2(-kappa)`` with ``kappa = tone_power / noise``, written with
    exponentially scaled Bessel functions. Above :data:`RICE_LARGE_RATIO` it is the expansion
    ``sqrt(tone_power) (1 + 1 / (4 kappa))``, whose error is of order ``1 / kappa^2``."""
    kappa, large = _rice_ratio(tone_power, noise)
    laguerre = (1 + kappa) * torch.special.i0e(kappa / 2) + kappa * torch.special.i1e(kappa / 2)
    exact = safe_sqrt(noise) * (np.pi / 4) ** 0.5 * laguerre
    steady = safe_sqrt(tone_power)
    expansion = steady + safe_divide(noise, 4 * steady)
    return torch.where(large, expansion, exact)


def _rice_variance(tone_power: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """The variance of the same Rice magnitude: its power minus its squared mean, or above
    :data:`RICE_LARGE_RATIO` the expansion ``noise / 2``."""
    _, large = _rice_ratio(tone_power, noise)
    exact = (tone_power + noise - rice_mean(tone_power, noise) ** 2).clamp_min(0)
    return torch.where(large, noise / 2, exact)


def pooled_level(tone: torch.Tensor, noise: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """``L0`` [dB re ``REFERENCE_RMS``], shape ``(windows, channels)``: each bin's mean magnitude
    (:func:`rice_mean`) pooled with the ear's weights. ``tone`` is the deterministic sources'
    complex windowed spectrum and ``noise`` the noise's expected power, shape ``(windows, bins)``."""
    pooled = rice_mean(tone.real**2 + tone.imag**2, noise) @ weights.T
    # clamped far below the ear's floor, where the log's second derivative stays finite
    return 20 * torch.log10(pooled.clamp_min(REFERENCE_RMS * 1e-10) / REFERENCE_RMS)


# offsets between FFT bins over which the noise's spectra in two bins are taken to be correlated
# (the zero-padded Hann window's spectrum is down by more than 40 dB in power beyond them)
CORRELATED_BINS = 8


@functools.lru_cache(maxsize=4)
def _bin_correlation(win_samples: int, fft_size: int) -> torch.Tensor:
    """``g(d)``, d = 0 .. CORRELATED_BINS: the correlation of a white noise's windowed FFT in two bins
    ``d`` apart, for the ear's Hann window and FFT size (the FFT of the window's square at bin d,
    over its value at 0). For a noise whose spectrum is smooth over a few bins, the covariance of
    bins k and k + d is taken as ``sqrt(K_k K_{k+d}) g(d)``."""
    hann = torch.hann_window(win_samples, periodic=False, dtype=torch.float64)
    n = torch.arange(win_samples, dtype=torch.float64)
    d = torch.arange(CORRELATED_BINS + 1, dtype=torch.float64)
    transform = (hann**2 * torch.exp(2j * torch.pi * d[:, None] * n[None, :] / fft_size)).sum(-1)
    return transform / transform[0]


def _approximate_spread(
    tone: torch.Tensor, noise: torch.Tensor, weights: torch.Tensor, ear: FFTCochleagram
) -> torch.Tensor:
    """An approximate SD [dB] of each cell's reading, shape ``(windows, channels)``.

    ``tone`` is the deterministic sources' complex windowed spectrum and ``noise`` the noise's
    expected power, each shape ``(windows, bins)``. A bin's power ``|T + N|^2`` has covariance
    ``|C|^2 + 2 Re(T_k^* T_j C_kj)`` with another bin's (circular Gaussian ``N``, covariance
    ``C``); to first order its magnitude moves by the power's change over twice the magnitude.
    Each bin's variance is then rescaled to the exact variance of a Rice magnitude (power minus the
    squared :func:`rice_mean`), keeping the first-order correlation between bins. The pooled
    magnitude is the weighted sum, and its SD in dB is taken as ``20 / ln 10`` times its relative
    SD. The table corrects what remains."""
    correlation = _bin_correlation(ear.win_samples, ear.fft_size).to(tone.dtype)
    tone_power = tone.real**2 + tone.imag**2
    power = tone_power + noise
    magnitude = safe_sqrt(power)
    linear_variance = safe_divide(noise**2 + 2 * tone_power * noise, 4 * power)
    exact_variance = _rice_variance(tone_power, noise)
    scale = safe_sqrt(safe_divide(exact_variance, linear_variance))  # per bin, exact SD over first-order SD
    n_bins = noise.shape[-1]
    variance = torch.zeros(noise.shape[0], weights.shape[0], dtype=noise.dtype)
    for offset in range(-CORRELATED_BINS, CORRELATED_BINS + 1):
        k = torch.arange(max(0, -offset), min(n_bins, n_bins - offset))
        j = k + offset
        g = correlation[abs(offset)] if offset >= 0 else correlation[abs(offset)].conj()
        noise_product = noise[:, k] * noise[:, j]
        covariance_noise = safe_sqrt(noise_product) * g  # C_kj
        cross = (tone[:, k].conj() * tone[:, j] * covariance_noise).real
        covariance_power = noise_product * g.abs() ** 2 + 2 * cross  # |C_kj|^2 + 2 Re(T_k^* T_j C_kj)
        term = safe_divide(covariance_power, 4 * magnitude[:, k] * magnitude[:, j])
        term = term * scale[:, k] * scale[:, j]
        variance = variance + term @ (weights[:, k] * weights[:, j]).T
    pooled = magnitude @ weights.T
    return (20 / np.log(10)) * safe_divide(safe_sqrt(variance), pooled)


def spread_ratio(
    tone: torch.Tensor, noise: torch.Tensor, weights: torch.Tensor, ear: FFTCochleagram
) -> torch.Tensor:
    """How much the deterministic sources steady each cell, shape ``(windows, channels)``: the
    reading's approximate SD with them (:func:`_approximate_spread`) over the same for the noise alone,
    clipped to [0, 1]; 1 for noise alone, near 0 for a tone well above the noise.

    It indexes the moment table. Two simpler indexes were tried first, the noise's share of the
    channel's expected power and its share of the pooled magnitudes, and both failed the design's
    pass rule in the channels beside a 1 kHz tone (``tools/measurements/noise_expected_check.py``):
    a tone leaking into a channel through the edge of its weights steadies the reading by a
    different amount than a tone at the channel's center that gives the same share. The
    approximate SD follows where in the channel the tone's power falls; with it the check met the
    pass rule on every condition for seeds 0, 1, and 2."""
    with_tone = _approximate_spread(tone, noise, weights, ear)
    alone = _approximate_spread(torch.zeros_like(tone), noise, weights, ear)
    return safe_divide(with_tone, alone).clamp(0, 1)


def check_ear(ear: FFTCochleagram) -> None:
    """Stop unless ``ear`` has the windows and channels the moment table was measured with."""
    table = _table()
    measured = (
        float(table["fs"]),
        int(table["win_samples"]),
        int(table["hop_samples"]),
        int(table["n_channels"]),
    )
    here = (float(ear.fs), ear.win_samples, ear.hop_samples, ear.n_channels)
    if not isinstance(ear, FFTCochleagram) or measured != here:
        raise NotImplementedError(
            "the expected cochleagram of a noise source is written for the FFT ear with the windows and "
            f"channels its moment table was measured with {measured}, not {here} "
            "(design noise-source U4)"
        )


def expected_reading(
    ear: FFTCochleagram,
    deterministic: torch.Tensor,
    noise_power: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """The mean [dB] and variance [dB^2] of each cell's reading, shape ``(n_channels, n_windows)``.

    ``deterministic`` is the waveform of the scene's sources other than noise; each entry of
    ``noise_power`` is a noise source's ``(K, a_m^2)``, from :func:`windowed_spectrum` and
    :func:`window_mean_square`."""
    check_ear(ear)
    dtype = deterministic.dtype
    weights = ear._weights(dtype, deterministic.device)  # (channels, bins)
    tone = window_spectrum(deterministic, ear)  # (windows, bins), complex
    tone_power = tone.real**2 + tone.imag**2
    noise = torch.zeros_like(tone_power)
    for spectrum, mean_square in noise_power:
        noise = noise + mean_square[:, None] * spectrum[None, :]
    level = pooled_level(tone, noise, weights)
    ratio = spread_ratio(tone, noise, weights, ear)
    table = _table()
    floor = torch.as_tensor(ear.channel_floor_db(), dtype=dtype)[:, None]
    distance = level.T - floor
    offset = _table_lookup(torch.as_tensor(table["offset_db"], dtype=dtype), ratio.T, distance)
    spread = _table_lookup(torch.as_tensor(table["sd_db"], dtype=dtype), ratio.T, distance)
    smallest = float(table["distances"][0])
    # within the table: L0 plus the measured offset of the clipped reading; above its largest
    # distance the floor no longer matters and the offset there holds; below its smallest the
    # reading sits at the floor (plus the tiny excess measured at the smallest distance)
    mean = torch.where(
        distance >= smallest,
        level.T + offset,
        floor + (offset + smallest),
    )
    return mean, spread**2

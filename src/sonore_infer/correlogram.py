"""A correlogram for the likelihood: timing that the cochleagram drops (design timing-likelihood, T2).

The gammatone filters of a :class:`~sonore_infer.cochleagram.Cochleagram`
are applied to the waveform. Each channel's output is half-wave rectified (a
crude inner hair cell; ``rectify=False`` gives the linear control of timing-likelihood.md, T3,
which asks whether a gain comes from timing or from the rectification itself). Then,
for every time window of the cochleagram (``win_dur`` long, every
``hop_dur``), one of two measures is computed over lags 0 to ``max_lag``:

- ``"autocorrelation"`` (T2 (A1)): the Hann-weighted autocorrelation
  ``r(tau) = sum_n w[n] h[n] h[n + tau]``, divided by ``r(0)``.
- ``"yin"`` (T2 (A2)): YIN's difference function
  ``d(tau) = sum_n w[n] (h[n] - h[n + tau])**2 = r(0) + e(tau) - 2 r(tau)``
  (``e(tau)`` is the weighted energy of the window shifted by ``tau``),
  divided by its running mean over lags 1 to ``tau``, as in de Cheveigné &
  Kawahara (2002); 1 at lag 0.

``w`` is the Hann window normalized to sum to 1. Both measures carry no
level, which the cochleagram keeps. A window whose power is below that of a
rectified sinusoid at the cochleagram's floor is divided by that floor
instead, so silent windows read near 0 rather than noise over noise.

The lags are computed on the sample grid, by FFT, and then every
``lag_step``-th is kept (YIN's running mean uses all of them first). The
signal is zero-padded by ``max_lag`` at the end, so there are as many time
windows as in the cochleagram.

:class:`WithCorrelogram` joins a cochleagram and a correlogram into one
observation, so that the Gaussian likelihood of
:func:`~sonore_infer.cochleagram.gaussian_log_likelihood` is the sum of the
two terms of T5, each with its own SD.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from sonore_infer.cochleagram import REFERENCE_RMS, Cochleagram

MEASURES = ("autocorrelation", "yin")


@dataclass(frozen=True)
class Correlogram:
    """Settings of the correlogram; call it on a waveform tensor.

    ``cochleagram`` gives the filters and time windows (its floor sets the
    silence floor; its pooling and dB are not used). ``max_lag`` is in
    seconds, ``lag_step`` in samples (5 is 0.25 ms at 20 kHz).
    """

    cochleagram: Cochleagram = field(default_factory=Cochleagram)
    max_lag: float = 0.035
    lag_step: int = 5
    rectify: bool = True
    measure: str = "autocorrelation"

    def __post_init__(self) -> None:
        if self.measure not in MEASURES:
            raise ValueError(f"measure must be one of {MEASURES}, got {self.measure!r}")

    @property
    def max_lag_samples(self) -> int:
        """Largest lag [samples]."""
        return round(self.max_lag * self.cochleagram.fs)

    @property
    def lags(self) -> np.ndarray:
        """The lags kept [s]."""
        return np.arange(0, self.max_lag_samples + 1, self.lag_step) / self.cochleagram.fs

    @property
    def floor_power(self) -> float:
        """Window power below which a window counts as silent: a rectified
        sinusoid's at the cochleagram's floor (half the sinusoid's mean square),
        or the sinusoid's own without rectification."""
        mean_square = (REFERENCE_RMS * 10 ** (self.cochleagram.floor_db / 20)) ** 2
        return mean_square / 2 if self.rectify else mean_square

    def filtered(self, waveform: torch.Tensor) -> torch.Tensor:
        """Real gammatone outputs, rectified if ``rectify``, shape ``(..., n_channels, n_samples)``."""
        coch = self.cochleagram
        pad = coch.pad_samples
        n_samples = waveform.shape[-1]
        padded = torch.nn.functional.pad(waveform, (pad, pad))
        transfer = coch._analytic_transfer(padded.shape[-1], waveform.dtype, waveform.device)
        analytic = torch.fft.ifft(torch.fft.fft(padded).unsqueeze(-2) * transfer)
        output = analytic[..., pad : pad + n_samples].real
        return torch.relu(output) if self.rectify else output

    def _segments(self, signal: torch.Tensor) -> torch.Tensor:
        """Each window's samples plus ``max_lag`` more, shape ``(..., n_windows, win + max_lag)``."""
        coch = self.cochleagram
        lag = self.max_lag_samples
        padded = torch.nn.functional.pad(signal, (0, lag))
        return padded.unfold(-1, coch.win_samples + lag, coch.hop_samples)

    def _weighted_correlation(self, weighted: torch.Tensor, segments: torch.Tensor) -> torch.Tensor:
        """``sum_n weighted[n] segments[n + tau]`` for tau = 0 .. max_lag, by FFT."""
        length = segments.shape[-1]
        n_fft = 2 ** int(np.ceil(np.log2(length + weighted.shape[-1])))
        spectrum = torch.fft.rfft(weighted, n_fft).conj() * torch.fft.rfft(segments, n_fft)
        return torch.fft.irfft(spectrum, n_fft)[..., : self.max_lag_samples + 1]

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        """The correlogram, shape ``(..., n_channels, n_windows, n_lags)``."""
        coch = self.cochleagram
        h = self.filtered(waveform)
        segments = self._segments(h)  # (..., C, M, W + L)
        hann = torch.hann_window(coch.win_samples, periodic=False, dtype=h.dtype, device=h.device)
        hann = hann / hann.sum()
        windowed = segments[..., : coch.win_samples] * hann
        r = self._weighted_correlation(windowed, segments)  # (..., C, M, L + 1)
        r0 = r[..., :1]
        if self.measure == "autocorrelation":
            return (r / r0.clamp_min(self.floor_power))[..., :: self.lag_step]
        energy = self._weighted_correlation(hann.expand_as(windowed), segments.pow(2))
        d = (r0 + energy - 2 * r).clamp_min(0)
        lags = torch.arange(1, d.shape[-1], dtype=d.dtype, device=d.device)
        running_mean = d[..., 1:].cumsum(-1) / lags
        normalized = d[..., 1:] / running_mean.clamp_min(self.floor_power)
        return torch.cat([torch.ones_like(d[..., :1]), normalized], -1)[..., :: self.lag_step]


@dataclass(frozen=True)
class WithCorrelogram:
    """A cochleagram and a correlogram as one observation (design timing-likelihood, T5).

    Calling it on a waveform gives both, flattened and joined, shape
    ``(..., 1, n_values)``. :meth:`sigma` gives the matching SDs, ``sigma_db``
    for the cochleagram's cells and ``sigma_r`` for the correlogram's, so
    that ``gaussian_log_likelihood(observed, predicted, observation.sigma(observed))``
    is the sum of the two Gaussian terms. ``correlogram.cochleagram`` should be
    ``cochleagram``'s filters; it need not be the same object.
    """

    cochleagram: Cochleagram
    correlogram: Correlogram
    sigma_r: float
    sigma_db: float = 10.0

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        levels = self.cochleagram(waveform).flatten(-2)
        timing = self.correlogram(waveform).flatten(-3)
        return torch.cat([levels, timing], -1).unsqueeze(-2)

    def n_levels(self, n_samples: int) -> int:
        """Cochleagram cells for a waveform of ``n_samples``."""
        return self.cochleagram.n_channels * self.cochleagram.n_windows(n_samples)

    def sigma(self, observed: torch.Tensor, n_samples: int) -> torch.Tensor:
        """SD of every value of ``observed``, this observation of a waveform of
        ``n_samples``; shape ``(1, n_values)``."""
        n_levels = self.n_levels(n_samples)
        sigma = torch.full((1, observed.shape[-1]), float(self.sigma_r), dtype=observed.dtype)
        sigma[:, :n_levels] = self.sigma_db
        return sigma

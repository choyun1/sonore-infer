"""The correlogram of design timing-likelihood (T2, T5) against direct sums in numpy."""

import numpy as np
import pytest
import torch

from sonore_infer.cochleagram import Cochleagram, gaussian_log_likelihood
from sonore_infer.correlogram import Correlogram, WithCorrelogram

FS = 20_000
COCH = Cochleagram(fs=FS, n_channels=8, f_lo=100.0, f_hi=4000.0)


def harmonic_complex(f0=200.0, n_harmonics=6, duration=0.12, level_db=60.0):
    t = np.arange(round(duration * FS)) / FS
    amplitude = np.sqrt(2) * 1e-6 * 10 ** (level_db / 20)
    x = sum(amplitude * np.cos(2 * np.pi * k * f0 * t) for k in range(1, n_harmonics + 1))
    return torch.tensor(x, dtype=torch.float64)


def direct(correlogram, waveform):
    """The definition, by loops over windows and lags."""
    h = correlogram.filtered(waveform).numpy()
    lag = correlogram.max_lag_samples
    h = np.pad(h, ((0, 0), (0, lag)))
    win, hop = COCH.win_samples, COCH.hop_samples
    w = np.hanning(win)
    w = w / w.sum()
    n_windows = COCH.n_windows(waveform.shape[-1])
    out = np.empty((h.shape[0], n_windows, lag + 1))
    for m in range(n_windows):
        a = h[:, m * hop : m * hop + win]
        for tau in range(lag + 1):
            b = h[:, m * hop + tau : m * hop + tau + win]
            if correlogram.measure == "autocorrelation":
                out[:, m, tau] = (w * a * b).sum(-1)
            else:
                out[:, m, tau] = (w * (a - b) ** 2).sum(-1)
    if correlogram.measure == "autocorrelation":
        out = out / np.maximum(out[..., :1], correlogram.floor_power)
    else:
        running = np.cumsum(out[..., 1:], -1) / np.arange(1, lag + 1)
        out = np.concatenate(
            [np.ones_like(out[..., :1]), out[..., 1:] / np.maximum(running, correlogram.floor_power)], -1
        )
    return out[..., :: correlogram.lag_step]


@pytest.mark.parametrize("measure", ["autocorrelation", "yin"])
@pytest.mark.parametrize("rectify", [True, False])
def test_matches_direct_sums(measure, rectify):
    correlogram = Correlogram(COCH, max_lag=0.006, lag_step=3, rectify=rectify, measure=measure)
    x = harmonic_complex()
    got = correlogram(x).numpy()
    assert got.shape == (COCH.n_channels, COCH.n_windows(x.shape[-1]), len(correlogram.lags))
    np.testing.assert_allclose(got, direct(correlogram, x), atol=1e-9)


def test_autocorrelation_peaks_at_the_period():
    """In a channel among unresolved harmonics, the rectified envelope repeats at 1/f0."""
    correlogram = Correlogram(COCH, max_lag=0.008, lag_step=1)
    acf = correlogram(harmonic_complex(f0=200.0, n_harmonics=20))
    channel = int(np.argmin(np.abs(COCH.cfs - 3000.0)))
    middle = acf[channel, acf.shape[1] // 2]
    lags = correlogram.lags
    search = (lags > 0.003) & (lags < 0.007)
    assert lags[search][int(torch.argmax(middle[search]))] == pytest.approx(0.005, abs=1e-4)


def test_silence_reads_near_zero():
    correlogram = Correlogram(COCH, max_lag=0.005)
    values = correlogram(torch.zeros(2000, dtype=torch.float64))
    assert values[..., 1:].abs().max() < 1e-12


def test_gradients_are_finite():
    correlogram = Correlogram(COCH, max_lag=0.005, measure="yin")
    x = harmonic_complex(duration=0.06).requires_grad_(True)
    correlogram(x).sum().backward()
    assert torch.isfinite(x.grad).all()


def test_joined_likelihood_is_the_sum_of_both_terms():
    observation = WithCorrelogram(COCH, Correlogram(COCH, max_lag=0.005), sigma_r=0.3)
    x, y = harmonic_complex(), harmonic_complex(f0=205.0)
    observed, predicted = observation(x), observation(y)
    sigma = observation.sigma(observed, x.shape[-1])
    joined = gaussian_log_likelihood(observed, predicted, sigma)
    separate = gaussian_log_likelihood(COCH(x), COCH(y), 10.0) + gaussian_log_likelihood(
        observation.correlogram(x).flatten(-2), observation.correlogram(y).flatten(-2), 0.3
    )
    assert float(joined) == pytest.approx(float(separate), rel=1e-12)

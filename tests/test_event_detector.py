"""event_detector.py (design sound-statistics G5 (B)): the fixed event detector on known tone bursts."""

import numpy as np
import pytest

from sonore_infer.event_detector import DetectorSettings, detect_events, frame_levels, rests, threshold_db

FS = 16000


def bursts(times, total, level_db=-20.0, noise_db=-80.0, seed=0):
    """Tone bursts at 1 kHz with the given (onset, offset) times [s], in white noise."""
    t = np.arange(int(total * FS)) / FS
    x = np.random.default_rng(seed).normal(0, 10 ** (noise_db / 20), len(t))
    for a, b in times:
        on = (t >= a) & (t < b)
        x[on] += np.sqrt(2) * 10 ** (level_db / 20) * np.sin(2 * np.pi * 1000 * t[on])
    return x


def test_frame_level_of_a_sinusoid_is_its_rms_level():
    t = np.arange(FS) / FS
    x = np.sqrt(2) * 0.1 * np.sin(2 * np.pi * 1000 * t)  # RMS 0.1, -20 dB
    assert np.median(frame_levels(x, FS)) == pytest.approx(-20.0, abs=0.05)


def test_finds_bursts_within_a_frame():
    times = [(0.2, 0.3), (0.5, 0.65), (1.0, 1.1)]
    events = detect_events(bursts(times, 1.5), FS)
    assert events.shape == (3, 2)
    assert np.allclose(events, times, atol=0.02)
    assert np.allclose(rests(events), [0.2, 0.35], atol=0.03)


def test_short_gap_is_filled_and_short_burst_dropped():
    # a 40 ms gap is shorter than a 60 ms minimum gap: one event;
    # a 30 ms burst is shorter than a 60 ms minimum event: dropped
    settings = DetectorSettings(min_gap_s=0.06, min_event_s=0.06)
    times = [(0.2, 0.3), (0.34, 0.45), (0.8, 0.83)]
    events = detect_events(bursts(times, 1.2), FS, settings)
    assert events.shape == (1, 2)
    assert events[0] == pytest.approx([0.2, 0.45], abs=0.02)
    assert detect_events(bursts(times, 1.2), FS).shape == (3, 2)


def test_window_smears_a_burst_by_less_than_a_window():
    # the 25 ms window lengthens a burst 30 dB above threshold by about one window, not more
    events = detect_events(bursts([(0.3, 0.4)], 0.8), FS)
    duration = events[0, 1] - events[0, 0]
    assert 0.1 <= duration <= 0.1 + 0.025 + 0.010


def test_does_not_depend_on_gain():
    times = [(0.2, 0.3), (0.5, 0.65)]
    x = bursts(times, 1.0)
    assert np.allclose(detect_events(x, FS), detect_events(1000 * x, FS))


def test_threshold_stays_above_loud_background():
    # background only 15 dB below the bursts: L95 - 30 would be in the noise, so the floor term sets it
    levels = frame_levels(bursts([(0.2, 0.4), (0.6, 0.8)], 1.0, noise_db=-35.0), FS)
    loud, background = np.percentile(levels, [95, 5])
    assert threshold_db(levels) == pytest.approx(background + 10.0)
    assert detect_events(bursts([(0.2, 0.4), (0.6, 0.8)], 1.0, noise_db=-35.0), FS).shape == (2, 2)


def test_settings_change_the_result():
    x = bursts([(0.2, 0.3), (0.36, 0.45)], 0.8)
    assert detect_events(x, FS).shape == (2, 2)
    assert detect_events(x, FS, DetectorSettings(min_gap_s=0.08)).shape == (1, 2)

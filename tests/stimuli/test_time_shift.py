"""Itatani & Klump's (2014) timing and level, checked against a waveform written out with numpy."""

import numpy as np
import pytest

from sonore_infer.stimuli import time_shift as ts

FS = 20_000


def expected(a_freq, semitones, lead=0.0):
    out = np.zeros(62_000)  # 3.1 s
    t = np.arange(800) / FS  # 40 ms tones
    phase = (np.arange(100) + 0.5) / 100  # 5 ms raised-cosine (Hanning) ramps, sampled at midpoints
    gain = np.ones(800)
    gain[:100] = (1 - np.cos(np.pi * phase)) / 2
    gain[-100:] = gain[:100][::-1]
    amplitude = np.sqrt(2) * 1e-6 * 10 ** (65 / 20)
    b_freq = a_freq * 2 ** (semitones / 12)
    for repeat in range(4):
        for slot, freq in enumerate([a_freq, b_freq, a_freq]):  # A B A, then a silent slot
            onset = round(lead * FS) + round((4 * repeat + slot) * 0.080 * FS)
            out[onset : onset + 800] += amplitude * np.cos(2 * np.pi * freq * t) * gain
    return out


def test_set_has_nine_stimuli():
    stimuli = ts.time_shift_set()
    assert {(c["a_freq"], c["semitones"]) for c, _ in stimuli} == {
        (a, s) for a in (500.0, 1000.0, 2000.0) for s in (0, 6, 12)
    }


@pytest.mark.parametrize("a_freq", [500.0, 2000.0])
@pytest.mark.parametrize("semitones", [0, 12])
def test_waveform_matches_study(a_freq, semitones):
    sound = ts.time_shift_stimulus(a_freq, semitones)
    assert sound.fs == FS
    np.testing.assert_allclose(sound.data[:, 0], expected(a_freq, semitones), rtol=0, atol=1e-12)


def test_lead_shifts_every_tone():
    sound = ts.time_shift_stimulus(1000.0, 6, lead=0.05)
    np.testing.assert_allclose(sound.data[:, 0], expected(1000.0, 6, lead=0.05), rtol=0, atol=1e-12)


def test_highest_tone_below_5_khz():
    assert max(ts.A_FREQS) * 2 ** (max(ts.SEMITONES) / 12) < 5000


def test_target_delays_only_its_b_tone():
    delay = 0.016
    sound = ts.time_shift_stimulus(1000.0, 6, target=2, delay=delay)
    regular = ts.time_shift_stimulus(1000.0, 6)
    t = np.arange(800) / FS
    phase = (np.arange(100) + 0.5) / 100
    gain = np.ones(800)
    gain[:100] = (1 - np.cos(np.pi * phase)) / 2
    gain[-100:] = gain[:100][::-1]
    tone = np.sqrt(2) * 1e-6 * 10 ** (65 / 20) * np.cos(2 * np.pi * 1000.0 * 2**0.5 * t) * gain
    expected = regular.data[:, 0].copy()
    on_time, late = round(9 * 0.080 * FS), round((9 * 0.080 + delay) * FS)  # triplet 3's B is slot 9
    expected[on_time : on_time + 800] -= tone
    expected[late : late + 800] += tone
    np.testing.assert_allclose(sound.data[:, 0], expected, rtol=0, atol=1e-12)


def test_onsets_move_only_the_target_b():
    regular = ts.time_shift_onsets(4, 0.05)
    delayed = ts.time_shift_onsets(4, 0.05, target=1, delay=0.036)
    moved = [j for j, (a, b) in enumerate(zip(regular, delayed, strict=True)) if a != b]
    assert moved == [4]
    assert delayed[4] == pytest.approx((regular[4][0] + 0.036, "B"))


@pytest.mark.parametrize("target, delay", [(None, 0.01), (4, 0.01), (0, 0.04), (0, -0.001)])
def test_bad_targets_are_refused(target, delay):
    with pytest.raises(ValueError):
        ts.time_shift_onsets(4, 0.0, target, delay)

"""A 1 kHz tone in broadband white noise, for the masked-threshold test of the noise source
(design noise-source, U4 "Test before choosing").

Listeners' masked threshold for a tone in white noise is usually given as the
**critical ratio**: the tone's level at threshold minus the noise's spectrum
level (its level in a 1 Hz band), in dB. At 1 kHz it is about 18 dB, from
Hawkins & Stevens (1950) as quoted by Scharf (1961, Psychological Bulletin 58,
p. 205-217: "the ratio between the intensity of a 1000-cycle tone (at its
masked threshold) and the intensity per cycle of the masking noise is 63:1 or
18 db"). The original paper has not been read here.

Choices made here, not taken from Hawkins & Stevens (whose noise was
continuous and whose tones were presented by a method of adjustment):

- The noise is white from 20 Hz to 9950 Hz (just below the 10 kHz Nyquist
  frequency of the model's 20 kHz rate), 700 ms long, at an overall level of
  70 dB re the model's reference, so its spectrum level is
  70 - 10 log10(9930 Hz) = 30.0 dB.
- The tone is 300 ms long and starts 200 ms after the noise, so 200 ms of
  noise come before and after it.
- Both have 10 ms raised-cosine ramps; the sound is padded with 50 ms of
  silence on each side, as the paper's stimuli are (App. C).
- The tone's level is given as its critical ratio: the tone is at
  ``spectrum level + tone_ratio_db`` dB.
"""

import math

import numpy as np
import sonore as so

from sonore_infer.stimuli.levels import FS, rms_from_db, sinusoid

NOISE_BAND = (20.0, 9950.0)  # Hz
NOISE_LEVEL_DB = 70.0
NOISE_DURATION = 0.700
TONE_FREQ = 1000.0
TONE_ONSET = 0.200  # s after the noise's onset
TONE_DURATION = 0.300
RAMP = 0.010
PADDING = 0.050
LISTENER_CRITICAL_RATIO_DB = 18.0  # Hawkins & Stevens (1950) at 1 kHz, quoted by Scharf (1961)


def noise_spectrum_level_db(
    level_db: float = NOISE_LEVEL_DB, band: tuple[float, float] = NOISE_BAND
) -> float:
    """The spectrum level [dB in a 1 Hz band] of white noise at ``level_db`` over ``band``."""
    return level_db - 10 * math.log10(band[1] - band[0])


def tone_in_noise_stimulus(
    tone_ratio_db: float,
    *,
    tone: bool = True,
    seed: int = 0,
    noise_level_db: float = NOISE_LEVEL_DB,
    fs: float = FS,
) -> so.Sound:
    """The noise with the tone at ``tone_ratio_db`` dB above the noise's spectrum level, or the
    noise alone with ``tone=False``. ``seed`` picks the noise exemplar."""
    noise = so.gaussian_noise(NOISE_DURATION, fs, band=NOISE_BAND, rng=np.random.default_rng(seed))
    noise = noise * rms_from_db(noise_level_db)  # gaussian_noise returns RMS 1
    noise = noise.ramp(RAMP)
    data = noise.data[:, 0].copy()
    if tone:
        tone_level = noise_spectrum_level_db(noise_level_db) + tone_ratio_db
        sound = sinusoid(TONE_DURATION, fs, TONE_FREQ, tone_level).ramp(RAMP)
        start = round(TONE_ONSET * fs)
        data[start : start + sound.data.shape[0]] += sound.data[:, 0]
    pad = np.zeros(round(PADDING * fs))
    return so.Sound(np.concatenate([pad, data, pad]), fs)

"""ABA- sequences of Itatani & Klump (2014), the starling time-shift task (design other-species N2 (B)).

Itatani, N., & Klump, G. M. (2014). Neural correlates of auditory streaming
in an objective behavioral task. PNAS 111(29), 10738-10743. From its
Materials and Methods: pure tones 40 ms long with 5 ms Hanning ramps; 40 ms
of silence between the tones of a triplet and 120 ms between triplets, so a
tone may start every 80 ms and a triplet lasts 320 ms, the same shape as the
paper's App. C.10 triplets (``stimuli.bistability``) at an 80 ms
onset-to-onset interval; B 0, 6 or 12 semitones above A; 65 dB SPL; A from
0.4 to 7.0 kHz, set by each recording site.

Experiment N01 uses only the regular triplets, without the B tone's delay
that made a target. Assumed or changed, because N01 asks only what the C02
model does with these tones:

- Four triplets padded to 3.1 s, as C02, where the birds heard a continuous
  background (design other-species N7).
- No level rove (the study roved each triplet by ±3 dB so that a shifted gap
  could not be heard as a level change).
- "65 dB SPL" is each tone's steady-state level on the model's scale
  (``stimuli.levels``), as C02 takes the paper's "70 dB".
- A at 0.5, 1 or 2 kHz, so that every B tone stays below 5 kHz, where a
  starling's threshold is still far below 65 dB (Dooling et al. 1986, Fig. 1;
  design other-species N4).
"""

import sonore as so

from sonore_infer.stimuli.bistability import REPEATS, TOTAL_DURATION, bistability_stimulus
from sonore_infer.stimuli.levels import FS

ONSET_INTERVAL = 0.080
TONE_DURATION = 0.040
RAMP = 0.005
TONE_LEVEL_DB = 65.0
SEMITONES = (0, 6, 12)
A_FREQS = (500.0, 1000.0, 2000.0)


def time_shift_stimulus(
    a_freq: float,
    semitones: float,
    *,
    repeats: int = REPEATS,
    total_duration: float = TOTAL_DURATION,
    fs: float = FS,
    lead: float = 0.0,
) -> so.Sound:
    """Regular ABA- triplets with Itatani & Klump's timing and level, A at
    ``a_freq`` [Hz] and B ``semitones`` above it."""
    return bistability_stimulus(
        ONSET_INTERVAL,
        semitones,
        repeats=repeats,
        total_duration=total_duration,
        fs=fs,
        lead=lead,
        a_freq=a_freq,
        tone_duration=TONE_DURATION,
        level_db=TONE_LEVEL_DB,
        ramp=RAMP,
    )


def time_shift_set(**kwargs) -> list[tuple[dict, so.Sound]]:
    """Experiment N01's nine stimuli as (condition, sound) pairs."""
    return [
        ({"a_freq": a_freq, "semitones": semitones}, time_shift_stimulus(a_freq, semitones, **kwargs))
        for a_freq in A_FREQS
        for semitones in SEMITONES
    ]

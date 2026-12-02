"""ABA- sequences of Itatani & Klump (2014), the starling time-shift task (design other-species N2 (B)).

Itatani, N., & Klump, G. M. (2014). Neural correlates of auditory streaming
in an objective behavioral task. PNAS 111(29), 10738-10743. From its
Materials and Methods: pure tones 40 ms long with 5 ms Hanning ramps; 40 ms
of silence between the tones of a triplet and 120 ms between triplets, so a
tone may start every 80 ms and a triplet lasts 320 ms, the same shape as the
paper's App. C.10 triplets (``stimuli.bistability``) at an 80 ms
onset-to-onset interval; B 0, 6 or 12 semitones above A; 65 dB SPL; A from
0.4 to 7.0 kHz, set by each recording site.

Experiment N01 uses only the regular triplets. Experiment N03 (design
other-species §9) adds the target: one triplet whose B tone starts
``delay`` s late, "while the temporal positions of the A tones and the
total triplet duration were kept constant" [Methods], so the A-to-B
silence grows by the delay and the B-to-A silence shrinks by it. The study's
delays were 10, 30, 50, 70 and 90 % of the 40 ms tone (0 % for shams).
Assumed or changed, because these experiments ask only what the model does
with these tones:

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

from sonore_infer.stimuli.bistability import REPEATS, TOTAL_DURATION, bistability_stimulus, tone_onsets
from sonore_infer.stimuli.levels import FS

ONSET_INTERVAL = 0.080
TONE_DURATION = 0.040
RAMP = 0.005
TONE_LEVEL_DB = 65.0
SEMITONES = (0, 6, 12)
A_FREQS = (500.0, 1000.0, 2000.0)
DELAY_FRACTIONS = (0.1, 0.3, 0.5, 0.7, 0.9)  # of the tone duration, the study's test targets


def time_shift_onsets(
    repeats: int = REPEATS, lead: float = 0.0, target: int | None = None, delay: float = 0.0
) -> list[tuple[float, str]]:
    """(onset, "A" or "B") for every tone, the B tone of triplet ``target`` (from 0) ``delay`` s late."""
    onsets = tone_onsets(ONSET_INTERVAL, repeats, lead)
    if target is None:
        if delay:
            raise ValueError("a delay needs a target triplet")
        return onsets
    if not 0 <= target < repeats:
        raise ValueError(f"target triplet {target} is not one of the {repeats}")
    if not 0 <= delay < ONSET_INTERVAL - TONE_DURATION:
        raise ValueError(f"a delay of {delay} s would make the B tone overlap the next A")
    index = 3 * target + 1  # A B A per triplet
    onset, name = onsets[index]
    assert name == "B"
    onsets[index] = (onset + delay, "B")
    return onsets


def time_shift_stimulus(
    a_freq: float,
    semitones: float,
    *,
    repeats: int = REPEATS,
    total_duration: float = TOTAL_DURATION,
    fs: float = FS,
    lead: float = 0.0,
    target: int | None = None,
    delay: float = 0.0,
) -> so.Sound:
    """ABA- triplets with Itatani & Klump's timing and level, A at ``a_freq``
    [Hz] and B ``semitones`` above it; regular, unless the B tone of triplet
    ``target`` (from 0) is ``delay`` s late."""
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
        onsets=time_shift_onsets(repeats, lead, target, delay),
    )


def time_shift_set(**kwargs) -> list[tuple[dict, so.Sound]]:
    """Experiment N01's nine stimuli as (condition, sound) pairs."""
    return [
        ({"a_freq": a_freq, "semitones": semitones}, time_shift_stimulus(a_freq, semitones, **kwargs))
        for a_freq in A_FREQS
        for semitones in SEMITONES
    ]

# P05. One Shepard tone, sparse spectra and a 30 Hz floor

<!-- nav: One tone, sparse spectra -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** (page first committed 2026-10-20) first pass, one seed, all 10 tones.
**Paper target:** none in Cusimano et al.; listeners in Shepard (1964) §I.
**Code:** `src/sonore_infer/stimuli/shepard.py`,
`tools/relative_pitch/one_tone.py`, `tools/relative_pitch/combine_starts.py`.
Design: [relative pitch prior](../docs/design/relative-pitch-prior.md),
decisions P10 to P14.

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).

[P01](P01-shepard-one-tone.md) again, with the two options of the relative
pitch prior design: each harmonic of a harmonic source may be absent
(decisions P10 and P11), and the f0 and whistle-frequency floor is 30 Hz
instead of 87.5 Hz (decision P12). Does the model now hear one Shepard tone
as one tone, as Shepard's listeners do [Shepard §I], and what sets the
octave it reads?

## Setup

As [P01](P01-shepard-one-tone.md), except:

- **Model options.** `Harmonic(sparse_spectrum=True, frequency_floor_hz=30)`
  and `Whistle(frequency_floor_hz=30)`. Each harmonic's level is the
  spectrum GP plus an offset whose prior is a two-part mixture: present,
  N(0, 1 dB), or absent, N(−40, 10 dB), with the label summed out; the
  probability of present is inferred per source, with a Beta(1, 1) prior.
- **Hypotheses.** `harmonic@F` for every component from 30 Hz up to
  350 Hz; `harmonic@F+whistle@F/2`, the search's best structure on P01's
  tone 1, for the same readings; and one whistle per component at or above
  30 dB and 30 Hz (5 or 6 whistles).
- **Two starts per harmonic source.** One puts the spectrum GP through the
  stimulus's levels with the harmonics the stimulus lacks marked absent;
  the other has every harmonic present, as on P01. They reach different
  modes, so each mode gets its own [evidence](README.md#evidence) estimate, and a hypothesis's
  log posterior is the log-sum-exp of its distinct modes
  (`combine_starts.py`; modes whose log joints agree within 1 count once).
  Keeping only the mode with the higher log joint, as a first pass did,
  lost up to 60 (tone 1, `harmonic@38.9`).

Model as B02: FFT cochleagram with BASS's gain, fixed kernels, likelihood SD
10 dB; sonore 0.6.0. One [seed](README.md#seed). Cloud CPU (4-core Xeon, 2.1 GHz), 4 fits at
a time; 130 fits took 189 to 922 s each.

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- Sparse harmonic spectra (§1.4).
- The 30 Hz floor, chosen as an option before it became the default.

Everything else as the default.

## Results

![One tone against whistles, and the reading heard, by tone; P01 and P05](plots/P05-shepard-one-tone.svg)

*Left: the best one-harmonic reading's log posterior minus the whistles' (P05's from `combined.txt`, both starts combined). Right: that reading's f0. Drawn by `tools/results_plots.py`.*

Log posteriors are shifted by 4329.7, as on P01. All per-tone values are in
`data/P05/combined.txt`, made by
`python tools/relative_pitch/combine_starts.py results/data/P05/*.txt`.

| Tone | Best (one harmonic source at) | Its log posterior | Next octave, relative | Best tone + whistle, relative | Whistles, relative |
| --- | --- | --- | --- | --- | --- |
| 1 | 77.8 Hz | −65.4 | −11.3 (38.9 Hz) | −2.1 | −50.6 |
| 2 | 83.4 Hz | −64.2 | −15.2 (41.7 Hz) | −8.1 | −54.6 |
| 3 | 89.4 Hz | −67.3 | −6.0 (44.7 Hz) | −8.3 | −48.4 (ELBO) |
| 4 | 95.8 Hz | −70.2 | −4.8 (47.9 Hz) | −6.0 | −48.6 |
| 5 | 102.7 Hz | −71.9 | −1.2 (51.3 Hz) | −4.4 | −31.8 |
| 6 | 55.0 Hz | −72.9 | −4.3 (110.0 Hz) | −6.2 | −30.0 |
| 7 | 59.0 Hz | −73.6 | −9.0 (117.9 Hz) | −6.3 | −26.4 |
| 8 | 63.2 Hz | −69.8 | −16.8 (126.4 Hz) | −5.8 | −50.1 (ELBO) |
| 9 | 67.7 Hz | −69.9 | −17.1 (33.9 Hz) | −7.1 | −42.9 (ELBO) |
| 10 | 72.6 Hz | −71.8 | −12.5 (36.3 Hz) | −7.8 | −49.8 |

"Next octave" is the best other single reading, an octave below or above.
At every tone the best mode of the best reading is the sparse one (the
start with missing harmonics marked absent); the mode with every harmonic
present is 26 to 42 lower.

The effective sample size of the importance estimates is 1 to 4 for most
fits, as on P01, so margins under about 10 are not resolved.

**The four combinations on tone 1** (`data/P05/tone1-combinations/`, run
before the second start was added: the sparse runs there have the sparse
start only, which is the better mode for every reading on this tone).

| Spectrum prior, floor | Best enumerated | Its log posterior | Best one harmonic source | Whistles |
| --- | --- | --- | --- | --- |
| GP, 87.5 Hz ([P01](P01-shepard-one-tone.md)) | 4 whistles | −116.7 | 155.6 Hz, −126.0 | −116.7 |
| GP, 30 Hz | tone at 311.2 Hz + whistle at 155.6 Hz | −91.4 | 77.8 Hz, −93.6 | −116.0 |
| Sparse, 87.5 Hz | tone at 311.2 Hz + whistle at 155.6 Hz | −94.7 | 155.6 Hz, −108.1 | −116.7 |
| Sparse, 30 Hz | one tone at 77.8 Hz | −65.4 | 77.8 Hz, −65.4 | −116.0 |

P01 had no tone-plus-whistle hypotheses; its search found one at −88.9.

## Listen

Sounds and cochleagrams as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V7). Each cochleagram is the model's own time-frequency
picture of the sound (BASS's FFT cochleagram: 64 channels from 20 to
9423 Hz, 25 ms windows every 10 ms), the representation the likelihood
compares, colored from dark purple at the 20 dB floor (invisible to the
model) to yellow at 76 dB (20 dB above the envelope's 56 dB peak), the
same on every picture. Every sound is a 16-bit FLAC file (lossless
compression: the same samples as a WAV file, about a tenth of the size) at
20 kHz at one fixed gain for all files, so loudness differences are the
model's level differences. On the project website each link has a player.

### Stimuli

The stimuli are [P01's](P01-shepard-one-tone.md#listen): tones 1 to 10 with octave spacing.

### Fits, tone 1

Tone 1's best reading, the best tone plus a whistle, and the whistles, each fitted exactly as on this page (`tools/relative_pitch/one_tone.py --sparse-spectrum`, with `--mixed` for the tone plus whistle, 30 Hz floor). With sparse spectra each harmonic hypothesis has two starts, each fitted and scored on its own; both starts' log posteriors reproduce the modes in `data/P05/combined.txt` to the printed digit. Each fit took 3 to 5 min on one thread of the cloud machine.

There are two posterior draws per hypothesis: two of the [variational](README.md#variational) evidence's 256 importance draws, picked with probability proportional to their weights. The weights' effective sample size (1 / Σ w², how many equally weighted draws they are worth) is given with each hypothesis; where it is near 1, both picks are often the same draw.

#### One harmonic source at 77.8 Hz

The best reading: one harmonic tone at 77.8 Hz with sparse harmonics. Log posterior −65.4 (variational importance plus the structure prior, shifted by 4329.7 as in Results). The other start's mode scores −91.2; the rendered fit is start 1's. Effective sample size 7.0 of 256.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Best fit | ![tone1-harmonic77.8-fit](sounds/P05/tone1-harmonic77.8-fit.svg) | [tone1-harmonic77.8-fit.flac](sounds/P05/tone1-harmonic77.8-fit.flac) |
| Posterior draw 1 | ![tone1-harmonic77.8-posterior-0](sounds/P05/tone1-harmonic77.8-posterior-0.svg) | [tone1-harmonic77.8-posterior-0.flac](sounds/P05/tone1-harmonic77.8-posterior-0.flac) |
| Posterior draw 2 | ![tone1-harmonic77.8-posterior-1](sounds/P05/tone1-harmonic77.8-posterior-1.svg) | [tone1-harmonic77.8-posterior-1.flac](sounds/P05/tone1-harmonic77.8-posterior-1.flac) |

#### A harmonic source at 155.6 Hz plus a whistle at 77.8 Hz

The structure the scene search found best on P01's tone 1; here 2.1 behind the best. Log posterior −67.5 (variational importance plus the structure prior, shifted by 4329.7 as in Results). The other start's mode scores −97.1; the rendered fit is start 1's. Effective sample size 1.0 of 256, both picks the same draw.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Best fit | ![tone1-harmonic155.6-plus-whistle77.8-fit](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-fit.svg) | [tone1-harmonic155.6-plus-whistle77.8-fit.flac](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-fit.flac) |
| Best fit: the harmonic source alone | ![tone1-harmonic155.6-plus-whistle77.8-fit-h0](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-fit-h0.svg) | [tone1-harmonic155.6-plus-whistle77.8-fit-h0.flac](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-fit-h0.flac) |
| Best fit: the whistle alone | ![tone1-harmonic155.6-plus-whistle77.8-fit-w0](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-fit-w0.svg) | [tone1-harmonic155.6-plus-whistle77.8-fit-w0.flac](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-fit-w0.flac) |
| Posterior draw 1 | ![tone1-harmonic155.6-plus-whistle77.8-posterior-0](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-posterior-0.svg) | [tone1-harmonic155.6-plus-whistle77.8-posterior-0.flac](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-posterior-0.flac) |
| Posterior draw 2 | ![tone1-harmonic155.6-plus-whistle77.8-posterior-1](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-posterior-1.svg) | [tone1-harmonic155.6-plus-whistle77.8-posterior-1.flac](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-posterior-1.flac) |

#### Six whistles

One whistle per component at or above 30 dB and above 30 Hz; 50.6 behind the best. Log posterior −116.0 (variational importance plus the structure prior, shifted by 4329.7 as in Results). Effective sample size 1.2 of 256.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Best fit | ![tone1-whistlesx6-fit](sounds/P05/tone1-whistlesx6-fit.svg) | [tone1-whistlesx6-fit.flac](sounds/P05/tone1-whistlesx6-fit.flac) |
| Posterior draw 1 | ![tone1-whistlesx6-posterior-0](sounds/P05/tone1-whistlesx6-posterior-0.svg) | [tone1-whistlesx6-posterior-0.flac](sounds/P05/tone1-whistlesx6-posterior-0.flac) |
| Posterior draw 2 | ![tone1-whistlesx6-posterior-1](sounds/P05/tone1-whistlesx6-posterior-1.svg) | [tone1-whistlesx6-posterior-1.flac](sounds/P05/tone1-whistlesx6-posterior-1.flac) |

### Prior draws

Twelve scenes drawn from the prior of each hypothesis above, with tone 1's sources, seeds 0 to 11, not chosen. Could not be rendered: one harmonic source at 77.8 Hz seed 9; a harmonic source at 155.6 Hz plus a whistle at 77.8 Hz seed 9. The first three of each are given as sounds; turn-downs to avoid clipping are noted.

One harmonic source at 77.8 Hz:

![prior draws, one harmonic source at 77.8 Hz](sounds/P05/prior-harmonic77.8-sheet.svg)

A harmonic source at 155.6 Hz plus a whistle at 77.8 Hz:

![prior draws, a harmonic source at 155.6 Hz plus a whistle at 77.8 Hz](sounds/P05/prior-harmonic155.6-plus-whistle77.8-sheet.svg)

Six whistles:

![prior draws, six whistles](sounds/P05/prior-whistlesx6-sheet.svg)

| Prior draw | One harmonic source at 77.8 Hz | A harmonic source at 155.6 Hz plus a whistle at 77.8 Hz | Six whistles |
| --- | --- | --- | --- |
| Seed 0 | [prior-harmonic77.8-0.flac](sounds/P05/prior-harmonic77.8-0.flac) (turned down 13.3 dB) | [prior-harmonic155.6-plus-whistle77.8-0.flac](sounds/P05/prior-harmonic155.6-plus-whistle77.8-0.flac) | [prior-whistlesx6-0.flac](sounds/P05/prior-whistlesx6-0.flac) (turned down 18.8 dB) |
| Seed 1 | [prior-harmonic77.8-1.flac](sounds/P05/prior-harmonic77.8-1.flac) | [prior-harmonic155.6-plus-whistle77.8-1.flac](sounds/P05/prior-harmonic155.6-plus-whistle77.8-1.flac) | [prior-whistlesx6-1.flac](sounds/P05/prior-whistlesx6-1.flac) (turned down 19.1 dB) |
| Seed 2 | [prior-harmonic77.8-2.flac](sounds/P05/prior-harmonic77.8-2.flac) | [prior-harmonic155.6-plus-whistle77.8-2.flac](sounds/P05/prior-harmonic155.6-plus-whistle77.8-2.flac) | [prior-whistlesx6-2.flac](sounds/P05/prior-whistlesx6-2.flac) (turned down 8.5 dB) |

Made by `tools/samples/shepard_tone_samples.py --sparse-spectrum` (`--priors`, then one process per hypothesis with `--only`, and `--mixed` for the tone plus whistle) and `tools/samples/listen_tables.py P05` for the tables; the files and manifests are in [`sounds/P05/`](sounds/P05/).

## What it says

- **With both options the model hears one tone at every step**, as
  Shepard's listeners do [Shepard §I]. One harmonic source beats the
  whistles by 26 to 55 at all 10 tones (P01: whistles won at 7). A tone plus
  a whistle comes 2 to 8 behind, within the estimates' noise.
- **Both options are needed, at least on tone 1.** Either alone leaves a
  tone plus a whistle best, about 26 to 29 below the one tone that both
  together give.
- **The floor no longer sets the octave.** The reading is the one component
  between 52 and 104 Hz at every tone. Where a lower component lies above
  30 Hz (tones 1 to 5 and 8 to 10), reading it loses by 1.2 to 17. So the reading climbs from 78 Hz at tone 1 to
  103 Hz at tone 5 and then drops an octave to 55 Hz at tone 6. Within one
  octave the circle still has a jump, now between tones 5 and 6 instead of
  between tones 2 and 3. At tones 5 and 6 the two octaves are within 1.2
  and 4.3, not resolved. What sets the 52 to 104 Hz octave is not
  established (not tested).
- **The two starts matter.** For the octave complex the mode with missing
  harmonics marked absent wins by 26 to 42; for the minor-third complex
  ([P06](P06-shepard-minor-third-sparse.md)) the mode with every harmonic
  present wins. Scoring only the mode with the higher log joint would have
  picked the wrong one for some readings.
- **Not checked:** other seeds; the search with the options; whether a
  pair of tones (P03) is heard to move in Shepard's direction, given the
  jump between tones 5 and 6.

## Reproduce

Rebuilt on 2026-11-01 from the settings the outputs' headers and this page's
setup record; the commands themselves were not recorded at the time and
have not been rerun. The committed outputs hold one hypothesis per file
(`--only LABEL --exact`), run four at a time. Files without a suffix come
from an earlier version of the tool that kept only the start with the
higher log joint; the `__s1` files rerun one start (`--start`). Today's
tool fits both starts in one run, so one command per tone gives the same
fits:

```
for n in 1 2 3 4 5 6 7 8 9 10; do
    python tools/relative_pitch/one_tone.py --steps-of-circle $n --sparse-spectrum --floor 30 \
        --mixed --highest 350 > oct$n.txt
done
python tools/relative_pitch/combine_starts.py results/data/P05/*.txt
```

# P02. Octave against minor-third spacing

<!-- nav: Octave or minor third -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Rerun** with sparse spectra and a 30 Hz floor: [P06](P06-shepard-minor-third-sparse.md).
**Status:** (page first committed 2026-10-18) first pass, one seed, tones 1 and 4; search on tone 1.
**Paper target:** none in Cusimano et al.; listeners in Shepard (1964) §V.
**Code:** as [P01](P01-shepard-one-tone.md), with `--minor-third`.
Design: [relative pitch](../docs/design/relative-pitch.md), decisions P3,
P4 and P7.

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).

Shepard's control: the same envelope with components a minor third apart
instead of an octave sounds like a chord, while the octave-spaced tone
sounds like one tone [Shepard §V]. Does the model tell the two apart the
same way?

## Setup

As [P01](P01-shepard-one-tone.md), with 4 components per octave (40, of which
those up to 5 kHz are kept) under the same envelope. Hypotheses: one
harmonic source per component reading from the lowest above 87.5 Hz (up to
1300 Hz at tone 1, 200 Hz at tone 4), and one whistle per component at or
above 30 dB and above 87.5 Hz (17 whistles). Tone 1's harmonic readings
and its whistles ran separately, because a container restart stopped the
first run (`data/P02/step1_harmonics.txt`, `step1_whistles.txt`). The
search ran on tone 1.

Log posteriors are shifted by 4329.7, as on P01. Importance sampling failed
(−inf) for every 17-whistle fit, so the whistles are compared by the [ELBO](README.md#variational),
a lower bound.

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz.

Everything else as the default.

## Results

| Tone | Best harmonic reading (start) | Its log posterior | Next reading, a minor third up, relative | 17 whistles, relative (ELBO) |
| --- | --- | --- | --- | --- |
| 1 | 92.5 Hz | −100.6 | −8.5 | −279.0 |
| 4 | 95.8 Hz | −96.0 | −10.3 | −270.0 |

At tone 1 the whistles fit 727 better at their modes (log joint) than
the best harmonic reading, but their 850 parameters lose about
960 in the [Laplace](README.md#laplace) volume term and 52.5 in the structure prior
(`data/P02/step1_*.txt`). The Laplace estimates give the same margins
within 15.

**Search on tone 1** (`data/P02/search_step1.txt`, 12 hypotheses, 30 min).
Its best is one harmonic tone fitted to 97 Hz alone, log posterior −95.4,
5.2 above the enumerated reading at 92.5 Hz. Two whistles (305 and
113 Hz) came out 99 below it.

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

Tones 1 to 10 with minor-third spacing (4 components per octave), each 0.225 s.

| Tone | Cochleagram | Listen |
| --- | --- | --- |


### Fits, tone 1

Tone 1's best harmonic reading, fitted exactly as on this page (`tools/relative_pitch/one_tone.py --minor-third --paper-floor`). The rerun gives a variational importance estimate of −4428.9 against −4428.4 in `data/P02/step1_harmonics.txt` (ELBO and Laplace the same to the printed digit; the importance estimate rests on about 2 effective draws). The 17 whistles are not fitted here: their importance estimate failed on this page and they lose by about 270. The fit took 4 min on one thread of the cloud machine.

There are two posterior draws per hypothesis: two of the variational [evidence](README.md#evidence)'s 256 importance draws, picked with probability proportional to their weights. The weights' effective sample size (1 / Σ w², how many equally weighted draws they are worth) is given with each hypothesis; where it is near 1, both picks are often the same draw.

#### One harmonic source at 92.5 Hz

The best reading: one harmonic tone at 92.5 Hz, which the model hears for the minor-third complex where listeners hear a chord. Log posterior −101.1 (variational importance plus the structure prior, shifted by 4329.7 as in Results). Effective sample size 1.9 of 256.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Best fit | ![tone1-harmonic92.5-fit](sounds/P02/tone1-harmonic92.5-fit.svg) | [tone1-harmonic92.5-fit.flac](sounds/P02/tone1-harmonic92.5-fit.flac) |
| Posterior draw 1 | ![tone1-harmonic92.5-posterior-0](sounds/P02/tone1-harmonic92.5-posterior-0.svg) | [tone1-harmonic92.5-posterior-0.flac](sounds/P02/tone1-harmonic92.5-posterior-0.flac) |
| Posterior draw 2 | ![tone1-harmonic92.5-posterior-1](sounds/P02/tone1-harmonic92.5-posterior-1.svg) | [tone1-harmonic92.5-posterior-1.flac](sounds/P02/tone1-harmonic92.5-posterior-1.flac) |

### Prior draws

Twelve scenes drawn from the prior of each hypothesis above, with tone 1's sources, [seeds](README.md#seed) 0 to 11, not chosen. Could not be rendered: one harmonic source at 92.5 Hz seed 9. The first three of each are given as sounds; turn-downs to avoid clipping are noted.

One harmonic source at 92.5 Hz:

![prior draws, one harmonic source at 92.5 Hz](sounds/P02/prior-harmonic92.5-sheet.svg)

| Prior draw | One harmonic source at 92.5 Hz |
| --- | --- |
| Seed 0 | [prior-harmonic92.5-0.flac](sounds/P02/prior-harmonic92.5-0.flac) |
| Seed 1 | [prior-harmonic92.5-1.flac](sounds/P02/prior-harmonic92.5-1.flac) (turned down 0.4 dB) |
| Seed 2 | [prior-harmonic92.5-2.flac](sounds/P02/prior-harmonic92.5-2.flac) |

Made by `tools/samples/shepard_tone_samples.py --minor-third --paper-floor` (`--stimuli`, `--priors`, then `--only harmonic@92.5`) and `tools/samples/listen_tables.py P02` for the tables; the files and manifests are in [`sounds/P02/`](sounds/P02/).

## What it says

- **The model gets Shepard's contrast backwards.** It hears the
  minor-third complex as one low tone, by about 270, and the octave
  complex ([P01](P01-shepard-one-tone.md)) as whistles or a tone plus a
  whistle. Listeners hear the octave complex as one tone and the
  minor-third complex as a chord.
- **Why, in the model's terms (inferred).** A harmonic tone at about
  90 Hz puts harmonics in most of the cochleagram channels the dense
  minor-third components excite, and the harmonic spectrum prior
  (σ 11.8 dB, ℓ 4.7 ERB) lets it shape them under the envelope cheaply. An octave-only complex leaves most of a harmonic
  tone's harmonics absent, which that prior penalizes, so whistles compete.
  Each whistle adds its own parameters and source prior, so 17 whistles
  lose.
- **This bears on decision P3.** Decision P3 (A) kept the spectrum prior
  unchanged as a prediction, to be revisited with these numbers. Options
  are (B) sparse harmonic spectra or (C) a shorter spectrum lengthscale;
  the 87.5 Hz floor of the f0 prior is a separate question.
- **Not checked:** other seeds and tones, and whether 17 whistles lose by
  as much when their importance estimate succeeds.

## Reproduce

Rebuilt on 2026-11-01 from the settings the outputs' headers and this page's
setup record; the commands themselves were not recorded at the time and
have not been rerun. Tone 1's readings and whistles ran as two jobs (see Setup):

```
python tools/relative_pitch/one_tone.py --minor-third --steps-of-circle 1 --only harmonic > step1_harmonics.txt
python tools/relative_pitch/one_tone.py --minor-third --steps-of-circle 1 --only whistles > step1_whistles.txt
python tools/relative_pitch/one_tone.py --minor-third --steps-of-circle 4 --highest 200 > step4.txt
python tools/relative_pitch/search_tone.py shepard:1:minor_third > search_step1.txt
```

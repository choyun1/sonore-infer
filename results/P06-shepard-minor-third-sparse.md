# P06. Octave against minor-third spacing, sparse spectra and a 30 Hz floor

<!-- nav: Minor third, sparse spectra -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** (page first committed 2026-10-20) first pass, one seed, tones 1 and 4.
**Paper target:** none in Cusimano et al.; listeners in Shepard (1964) §V.
**Code:** as [P05](P05-shepard-one-tone-sparse.md), with `--minor-third`.
Design: [relative pitch prior](../docs/design/relative-pitch-prior.md),
decisions P10 to P14.

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).

[P02](P02-shepard-minor-third.md) again, with the options of
[P05](P05-shepard-one-tone-sparse.md). With them the model hears the
octave-spaced tone as one tone. Does it now hear the minor-third control
as a chord, as Shepard's listeners do [Shepard §V]?

## Setup

As [P05](P05-shepard-one-tone-sparse.md), with 4 components per octave.
Hypotheses:

- `harmonic@F` for every component from 30 Hz up to 200 Hz (11 readings).
- `chord×4`: a chord of four harmonic sources, one at each of the four
  lowest readings (32.7 to 55.0 Hz at tone 1, 33.9 to 57.0 Hz at tone 4).
  With sparse spectra each can keep only its own octave-spaced components,
  so the four together are four Shepard-like tones a minor third apart.
- One whistle per component at or above 30 dB and 30 Hz (23 whistles).

Each harmonic source has the two starts of P05, and each mode is scored
separately (`combine_starts.py`). 50 fits took 158 to 2046 s each; a
chord took about 30 min per start.

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- Sparse harmonic spectra (§1.4).
- The 30 Hz floor, chosen as an option before it became the default.

Everything else as the default.

## Results

Log posteriors shifted by 4329.7, as on P01. All values in
`data/P06/combined.txt`.

| Tone | Best (one harmonic source at) | Its log posterior | Next best reading, relative | Chord of 4, relative | 23 whistles, relative |
| --- | --- | --- | --- | --- | --- |
| 1 | 92.5 Hz | −105.5 | −0.3 (77.8 Hz) | −101.2 (ELBO) | −453.0 |
| 4 | 95.8 Hz | −98.9 | −4.5 (80.6 Hz) | −113.7 (ELBO) | −420.8 (ELBO) |

Importance sampling failed (−inf) for both chords, so they are compared by
the [ELBO](README.md#variational), a lower bound. Their better mode is the one with every harmonic
present at the start; the other is about 90 lower.

For every single reading from about 46 Hz up, the better mode is the one
with every harmonic present, the reverse of P05; for the two lowest readings
(about 33 and 40 Hz) it is the sparse one. At tone 1 the sparse start alone gives 65.4 Hz
at −140.1 (`data/P06/tone1-combinations/mt_sparse_30.txt`), 35 below the
dense mode's best.

**The four combinations on tone 1** (`data/P06/tone1-combinations/`; the
sparse runs there have the sparse start only):

| Spectrum prior, floor | Best reading | Its log posterior | Whistles |
| --- | --- | --- | --- |
| GP, 87.5 Hz ([P02](P02-shepard-minor-third.md)) | 92.5 Hz | −100.6 | −379.6 (ELBO, 17 whistles) |
| GP, 30 Hz | 92.5 Hz | −99.9 | −558.5 (23 whistles) |
| Sparse, 87.5 Hz | 110.0 Hz | −152.9 | −398.1 (ELBO, 17 whistles) |
| Sparse, 30 Hz | 65.4 Hz | −140.1 | −558.5 (23 whistles) |

The sparse-start-only runs fit the minor-third complex 40 to 52 worse than
the GP, which is what led to the second start.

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

The stimuli are [P02's](P02-shepard-minor-third.md#listen): tones 1 to 10 with minor-third spacing.

### Fits, tone 1

Tone 1's best reading and the chord of four harmonic sources (one per component of an octave, Shepard's listeners' percept for this complex), each fitted exactly as on this page (`tools/relative_pitch/one_tone.py --minor-third --sparse-spectrum`, with `--chord`, 30 Hz floor). Each harmonic hypothesis has two starts, each fitted and scored on its own. The best reading's two starts reproduce the modes in `data/P06/combined.txt` to the printed digit. The chord's first start was scored in a job that was then stopped during the second (log posterior −302.3, as in `combined.txt`), so the second start was run again on its own and is the one rendered; it reproduces its −206.8 (the ELBO, since [importance sampling](README.md#importance-sampling) failed, as there). The best reading took 4 min per start and the chord about 35 min per start on one thread of the cloud machine. The 23 whistles are not fitted here: they lose by 453.

There are two posterior draws per hypothesis: two of the variational [evidence](README.md#evidence)'s 256 importance draws, picked with probability proportional to their weights. The weights' effective sample size (1 / Σ w², how many equally weighted draws they are worth) is given with each hypothesis; where it is near 1, both picks are often the same draw.

#### One harmonic source at 92.5 Hz

The best reading: one harmonic tone at 92.5 Hz with sparse harmonics. Log posterior −105.5 (variational importance plus the structure prior, shifted by 4329.7 as in Results). The other start's mode scores −153.6; the rendered fit is start 2's. Effective sample size 4.1 of 256.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Best fit | ![tone1-harmonic92.5-fit](sounds/P06/tone1-harmonic92.5-fit.svg) | [tone1-harmonic92.5-fit.flac](sounds/P06/tone1-harmonic92.5-fit.flac) |
| Posterior draw 1 | ![tone1-harmonic92.5-posterior-0](sounds/P06/tone1-harmonic92.5-posterior-0.svg) | [tone1-harmonic92.5-posterior-0.flac](sounds/P06/tone1-harmonic92.5-posterior-0.flac) |
| Posterior draw 2 | ![tone1-harmonic92.5-posterior-1](sounds/P06/tone1-harmonic92.5-posterior-1.svg) | [tone1-harmonic92.5-posterior-1.flac](sounds/P06/tone1-harmonic92.5-posterior-1.flac) |

#### A chord of four harmonic sources

Four harmonic sources started at 32.7, 38.9, 46.3 and 55.0 Hz, each taking one octave-spaced series of components; 101.2 behind the best reading. Log posterior −206.8 (the ELBO, since importance sampling failed, plus the structure prior, shifted by 4329.7 as in Results). Importance sampling failed (no draw has a finite weight), so there are no posterior draws.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Best fit | ![tone1-chord4-fit](sounds/P06/tone1-chord4-fit.svg) | [tone1-chord4-fit.flac](sounds/P06/tone1-chord4-fit.flac) |
| Best fit: the source started at 32.7 Hz alone | ![tone1-chord4-fit-h0](sounds/P06/tone1-chord4-fit-h0.svg) | [tone1-chord4-fit-h0.flac](sounds/P06/tone1-chord4-fit-h0.flac) |
| Best fit: the source started at 38.9 Hz alone | ![tone1-chord4-fit-h1](sounds/P06/tone1-chord4-fit-h1.svg) | [tone1-chord4-fit-h1.flac](sounds/P06/tone1-chord4-fit-h1.flac) |
| Best fit: the source started at 46.3 Hz alone | ![tone1-chord4-fit-h2](sounds/P06/tone1-chord4-fit-h2.svg) | [tone1-chord4-fit-h2.flac](sounds/P06/tone1-chord4-fit-h2.flac) |
| Best fit: the source started at 55.0 Hz alone | ![tone1-chord4-fit-h3](sounds/P06/tone1-chord4-fit-h3.svg) | [tone1-chord4-fit-h3.flac](sounds/P06/tone1-chord4-fit-h3.flac) |

### Prior draws

Twelve scenes drawn from the prior of each hypothesis above, with tone 1's sources, [seeds](README.md#seed) 0 to 11, not chosen. Could not be rendered: one harmonic source at 92.5 Hz seed 9; a chord of four harmonic sources seeds 2 and 9. The first three of each are given as sounds; turn-downs to avoid clipping are noted.

One harmonic source at 92.5 Hz:

![prior draws, one harmonic source at 92.5 Hz](sounds/P06/prior-harmonic92.5-sheet.svg)

A chord of four harmonic sources:

![prior draws, a chord of four harmonic sources](sounds/P06/prior-chord4-sheet.svg)

| Prior draw | One harmonic source at 92.5 Hz | A chord of four harmonic sources |
| --- | --- | --- |
| Seed 0 | [prior-harmonic92.5-0.flac](sounds/P06/prior-harmonic92.5-0.flac) (turned down 3.9 dB) | [prior-chord4-0.flac](sounds/P06/prior-chord4-0.flac) (turned down 48.3 dB) |
| Seed 1 | [prior-harmonic92.5-1.flac](sounds/P06/prior-harmonic92.5-1.flac) | [prior-chord4-1.flac](sounds/P06/prior-chord4-1.flac) (turned down 59.7 dB) |
| Seed 2 | [prior-harmonic92.5-2.flac](sounds/P06/prior-harmonic92.5-2.flac) | not rendered |

Made by `tools/samples/shepard_tone_samples.py --minor-third --sparse-spectrum` (`--priors` with `--chord`, then `--only harmonic@92.5`, and `--chord --start 2 --only chord×4@32.7/38.9/46.3/55.0`) and `tools/samples/listen_tables.py P06` for the tables; the files and manifests are in [`sounds/P06/`](sounds/P06/).

## What it says

- **The model still gets Shepard's contrast half backwards.** It now hears
  the octave complex as one tone ([P05](P05-shepard-one-tone-sparse.md)), as
  listeners do, but it still hears the minor-third complex as one low tone,
  by about 100 over a chord of four tones and 420 over whistles. Listeners
  hear a chord [Shepard §V].
- **Why, in the model's terms (inferred, not tested).** One harmonic source
  at about 90 Hz has a harmonic near most of the minor-third components,
  and with every harmonic present its spectrum GP shapes them under the
  envelope cheaply. Four sources pay four source priors and four sets of
  latents for about the same fit. Nothing in the options makes a chord
  cheaper than one dense tone.
- **The sparse prior costs a dense tone little.** At tone 1 the best
  reading is 5.6 lower with the sparse options than with the GP alone
  (−105.5 against −99.9), the price of the presence latents.
- **Not checked:** other seeds and tones; whether a chord of Shepard-like
  tones would win against one tone with a different chord structure (for
  example, three sources); the search with the options.

## Reproduce

Rebuilt on 2026-11-01 from the settings the outputs' headers and this page's
setup record; the commands themselves were not recorded at the time and
have not been rerun. As on [P05](P05-shepard-one-tone-sparse.md), the committed outputs
hold one hypothesis per file:

```
for n in 1 4; do
    python tools/relative_pitch/one_tone.py --minor-third --steps-of-circle $n --sparse-spectrum \
        --floor 30 --chord --highest 200 > mt$n.txt
done
python tools/relative_pitch/combine_starts.py results/data/P06/mt*.txt
# the four combinations on tone 1 (sparse start only, see above)
python tools/relative_pitch/one_tone.py --minor-third --steps-of-circle 1 --floor 30 --highest 200 > mt_gp_30.txt
python tools/relative_pitch/one_tone.py --minor-third --steps-of-circle 1 --sparse-spectrum --floor 30 --highest 200 --start 1 > mt_sparse_30.txt
python tools/relative_pitch/one_tone.py --minor-third --steps-of-circle 1 --sparse-spectrum --highest 200 --start 1 > mt_sparse_87.txt
```

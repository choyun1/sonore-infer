# P08. Shepard pairs: the first tone heard an octave down or up

<!-- nav: Pairs, octave check -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** (page first committed 2026-10-28) first pass, one seed, the 30 pairs 3 to 5 steps apart.
**Paper target:** none in Cusimano et al.; listeners in Shepard (1964)
Fig. 3.
**Code:** `tools/relative_pitch/pair.py` (with `--octave -1` and
`--octave 1`, `--sparse-spectrum --floor 30`),
`tools/relative_pitch/pair_summary.py`.
Design: [relative pitch](../docs/design/relative-pitch.md), experiments P03
and P04, decision P4 (hypotheses: one harmonic source per octave reading).

## Question

On [P03](P03-shepard-pairs.md) every harmonic hypothesis started the first
tone at its component between 52 and 104 Hz, and the point where the model
switched from up to down moved with the starting tone in step with that
range. Is that a property of the model, or of starting every fit at one
reading? Here the first tone may also be heard an octave lower or higher.

## Setup

As P03, with two more readings for the 30 pairs 3, 4 or 5 steps clockwise,
where P03's answers were close or varied with the starting tone:

- `harmonic up` and `harmonic down` again, with the first tone's f0 starting
  at its component an octave below the P03 reading (`--octave -1`, 31.6 to
  51.3 Hz) or above it (`--octave 1`, 104 to 205 Hz). The second event
  starts at the second tone's nearest component above or below, as on P03.
- A start below the 30 Hz floor is left out, since the prior gives it no
  weight. So the octave-down reading has a `down` hypothesis in only 6 of
  the 30 pairs (from tones 3 to 5; elsewhere the step down lands below
  30 Hz), and tones 6 and 7, whose octave-down reading is 27.5 and 29.5 Hz,
  have none. Adding readings from below can therefore add more up than
  down; this is an asymmetry of the floor, which Pressnitzer et al. (2001)
  put at about 30 Hz.
- P(up) is the posterior mass over all of a pair's hypotheses: P03's four
  plus these.

90 fits, one [seed](README.md#seed), cloud CPU, 4 at a time, 404 to 1635 s each; no
importance estimate failed and no fit's shift changed sign.

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- Sparse harmonic spectra (§1.4).
- The 30 Hz floor, chosen as an option before it became the default.

Everything else as the default.

## Results

![P(up) by steps, one reading or three](plots/P08-by-steps.svg)

![P(up) by starting tone at 3 to 5 steps](plots/P08-by-starting-tone.svg)

*P(up) with the first tone read only between 52 and 104 Hz (P03) and also an octave down and up (P08; extra readings at 3 to 5 steps only). Drawn by `tools/results_plots.py`.*

From `data/P08/summary.txt`, made by
`python tools/relative_pitch/pair_summary.py --by-steps results/data/P03/[0-9]*.txt results/data/P08/*.txt`.
P03 is P(up) with the 52 to 104 Hz reading only (the `p_up_band` column),
P08 with all readings (`p_up`); "Best" is the best hypothesis overall.

| Steps | First tone | P03 | P08 | Best |
| --- | --- | --- | --- | --- |
| 3 | 1 | 1.00 | 1.00 | up 77.8→95.8 |
| 3 | 2 | 1.00 | 1.00 | up 83.4→102.7 |
| 3 | 3 | 0.20 | 0.98 | up 44.7→55.0 (octave down) |
| 3 | 4 | 0.00 | 1.00 | up 47.9→59.0 (octave down) |
| 3 | 5 | 0.50 | 1.00 | up 51.3→63.2 (octave down) |
| 3 | 6 to 10 | 1.00 | 1.00 | up, P03's reading |
| 4 | 1 | 0.48 | 0.75 | up 38.9→51.3 (octave down) |
| 4 | 2 | 0.85 | 1.00 | up 41.7→55.0 (octave down) |
| 4 | 3 | 0.00 | 1.00 | up 44.7→59.0 (octave down) |
| 4 | 4 | 0.00 | 1.00 | up 47.9→63.2 (octave down) |
| 4 | 5 | 0.00 | 1.00 | up 51.3→67.7 (octave down) |
| 4 | 6 to 10 | 0.95 to 1.00 | 0.95 to 1.00 | up, P03's reading |
| 5 | 1, 2, 4 | 0.00 | 0.00 to 0.03 | down, P03's reading |
| 5 | 3 | 0.00 | 0.23 | down 89.4→63.2 |
| 5 | 5 | 0.00 | 0.98 | up 51.3→72.6 (octave down) |
| 5 | 6, 7 | 0.96, 1.00 | 0.96, 1.00 | up, P03's reading |
| 5 | 8, 9, 10 | 0.06, 0.38, 0.03 | unchanged | down, P03's reading |

The octave-up reading never wins; its better hypothesis is 7 to 137 behind
the best. The octave-down reading wins for tones 3 to 5 at 3 and 4 steps
(44.7 to 51.3 Hz), tones 1 and 2 at 4 steps (38.9 and 41.7 Hz) and tone 5
at 5 steps; every one of those wins is an up step.

By steps clockwise, P(up) averaged over the 10 starting tones (1, 2 and 6 to
9 steps as on P03):

| Steps clockwise | 3 | 4 | 5 |
| --- | --- | --- | --- |
| P03 (one reading) | 0.77 | 0.63 | 0.24 |
| P08 (three readings) | 1.00 | 0.97 | 0.37 |
| Shepard Group I | 0.89 | 0.75 | 0.53 |
| Shepard Group III | 0.83 | 0.75 | 0.52 |

## Listen

Sounds and cochleagrams as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V7), on the same scale as [P03's](P03-shepard-pairs.md#listen):
BASS's FFT cochleagram (64 channels from 20 to 9423 Hz, 25 ms windows
every 10 ms), colored from dark purple at the 20 dB floor (invisible to
the model) to yellow at 80 dB. Every sound is a 16-bit FLAC file (lossless
compression: the same samples as a WAV file, about a tenth of the size) at
20 kHz at one fixed gain for all files, so loudness differences are the
model's level differences. On the project website each link has a player.

The pair is tone 4 then tone 7, 3 steps clockwise, where the octave-down
reading changed the answer: P03's reading of tone 4 at 95.8 Hz hears the
step as down, and the reading an octave lower, 47.9 Hz, hears it as up and
scores best. Each hypothesis is one harmonic source with two events, fitted
exactly as on this page and P03 (`tools/relative_pitch/pair.py
--sparse-spectrum --floor 30`, with `--octave -1` for the octave-down
reading; Adam to convergence, 2000 [variational](README.md#variational) steps, seed 0). All three
reproduce `data/P03/4-7*.txt` and `data/P08/4-7-octave-1-harmonic-up.txt`
to the printed digit. Each fit took 8 to 14 min on one thread of the cloud
machine.

Posterior draws are two of the variational [evidence](README.md#evidence)'s 256 importance
draws, picked with probability proportional to their weights. The weights'
effective sample size (1 / Σ w², how many equally weighted draws they are
worth) was 1.0 to 3.4 of 256, and for each hypothesis both picks are the
same draw. Prior draws are on [P03](P03-shepard-pairs.md#listen): the
hypotheses have P03's priors.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, tone 4 then tone 7 (3 steps clockwise) | ![4-7-stimulus](sounds/P08/4-7-stimulus.svg) | [4-7-stimulus.flac](sounds/P08/4-7-stimulus.flac) |

#### Down from P03's reading, 95.8 → 59.0 Hz

Log posterior (variational importance plus structure prior) −9603.1; the
best of P03's readings for this pair, as `data/P03/` gave it P(up) 0.00.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Best fit | ![4-7-harmonic-down-fit](sounds/P08/4-7-harmonic-down-fit.svg) | [4-7-harmonic-down-fit.flac](sounds/P08/4-7-harmonic-down-fit.flac) |
| Posterior draw 1 | ![4-7-harmonic-down-posterior-0](sounds/P08/4-7-harmonic-down-posterior-0.svg) | [4-7-harmonic-down-posterior-0.flac](sounds/P08/4-7-harmonic-down-posterior-0.flac) |
| Posterior draw 2 | ![4-7-harmonic-down-posterior-1](sounds/P08/4-7-harmonic-down-posterior-1.svg) | [4-7-harmonic-down-posterior-1.flac](sounds/P08/4-7-harmonic-down-posterior-1.flac) |

#### Up from P03's reading, 95.8 → 117.9 Hz

Log posterior −9609.2, 6.1 behind the step down.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Best fit | ![4-7-harmonic-up-fit](sounds/P08/4-7-harmonic-up-fit.svg) | [4-7-harmonic-up-fit.flac](sounds/P08/4-7-harmonic-up-fit.flac) |
| Posterior draw 1 | ![4-7-harmonic-up-posterior-0](sounds/P08/4-7-harmonic-up-posterior-0.svg) | [4-7-harmonic-up-posterior-0.flac](sounds/P08/4-7-harmonic-up-posterior-0.flac) |
| Posterior draw 2 | ![4-7-harmonic-up-posterior-1](sounds/P08/4-7-harmonic-up-posterior-1.svg) | [4-7-harmonic-up-posterior-1.flac](sounds/P08/4-7-harmonic-up-posterior-1.flac) |

#### Up from the octave-down reading, 47.9 → 59.0 Hz

Log posterior −9590.5, the best of the three by 12.6: with this reading
the pair is heard as up (P(up) 1.00 on this page).

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Best fit | ![4-7-harmonic-up-octave-1-fit](sounds/P08/4-7-harmonic-up-octave-1-fit.svg) | [4-7-harmonic-up-octave-1-fit.flac](sounds/P08/4-7-harmonic-up-octave-1-fit.flac) |
| Posterior draw 1 | ![4-7-harmonic-up-octave-1-posterior-0](sounds/P08/4-7-harmonic-up-octave-1-posterior-0.svg) | [4-7-harmonic-up-octave-1-posterior-0.flac](sounds/P08/4-7-harmonic-up-octave-1-posterior-0.flac) |
| Posterior draw 2 | ![4-7-harmonic-up-octave-1-posterior-1](sounds/P08/4-7-harmonic-up-octave-1-posterior-1.svg) | [4-7-harmonic-up-octave-1-posterior-1.flac](sounds/P08/4-7-harmonic-up-octave-1-posterior-1.flac) |

Made by `tools/samples/shepard_pair_samples.py --first 4 --second 7`
(`--hypothesis "harmonic up"`, `"harmonic down"`, and `"harmonic up"
--octave -1`) into [`sounds/P08/`](sounds/P08/), with a manifest per fit.

## What it says

- **P03's starting-tone effect at 3 and 4 steps came from the single
  reading.** With the first tone free to be heard an octave lower, tones 3
  to 5 go up at 3 and 4 steps like the rest, so every starting tone now says
  up at 1 to 4 steps (P(up) 0.75 or more). P03's statement that the switch
  moves by up to 3 steps with the starting tone does not hold.
- **The half octave still depends on the starting tone**, less than on P03:
  up from tones 5, 6 and 7, down from 1, 2, 4, 8 and 10, graded from 3
  (0.23) and 9 (0.38). Tone 5 changed (down to up). This is experiment P04's
  question; Shepard reports no data by starting tone, so it stays a
  prediction, and the octave-down reading adds more up than down
  (setup), so the balance at 5 steps may still lean on the floor.
- **Against listeners the curve is now too steep the other way:** up with
  near certainty at 3 and 4 steps, where listeners are at 0.89 and 0.75,
  then 0.37 at 5 against 0.53. Overconfidence (P(up) 0 or 1 almost
  everywhere) is unchanged; that is decision P9's question.
- **Not checked:** other readings at 1, 2 and 6 to 9 steps (P03's margins
  there are large but an octave-down up step was not fitted), other seeds,
  and a start an octave down for the second tone alone.

## Reproduce

Rebuilt on 2026-11-01 from the settings the outputs' headers and this page's
setup record; the commands themselves were not recorded at the time and
have not been rerun. One file per pair, octave and direction, harmonic hypotheses
only (`--octave` fits no whistles):

```
python tools/relative_pitch/pair.py --first 1 --seconds 4 --octave -1 --sparse-spectrum --floor 30 --only "harmonic up" > 1-4-octave-1-harmonic-up.txt
python tools/relative_pitch/pair.py --first 1 --seconds 4 --octave 1 --sparse-spectrum --floor 30 --only "harmonic down" > 1-4-octave1-harmonic-down.txt
# and so on for the 30 pairs 3 to 5 steps apart, both octaves and both directions
python tools/relative_pitch/pair_summary.py --by-steps results/data/P03/[0-9]*.txt results/data/P08/*.txt > summary.txt
```

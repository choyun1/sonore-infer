# P03. Shepard pairs: up or down, all 90 pairs

<!-- nav: Shepard pairs -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** (page first committed 2026-10-25) all 90 ordered pairs, one seed.
**Paper target:** none in Cusimano et al.; listeners in Shepard (1964)
Fig. 3.
**Code:** `src/sonore_infer/stimuli/shepard.py`,
`tools/relative_pitch/pair.py` (with `--sparse-spectrum --floor 30`),
`tools/relative_pitch/pair_summary.py`, `tools/results_plots.py`.
Design: [relative pitch](../docs/design/relative-pitch.md), experiments P03
and P04 and decisions P1 (B), P4, P5 and P8; [relative pitch
prior](../docs/design/relative-pitch-prior.md) for the options.

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).

Shepard (1964) played every ordered pair of his 10 octave-complex tones and
asked whether the second was higher or lower. Listeners heard the shorter
way round the circle of 10 steps: up when the second tone was 1 to 4 steps
clockwise, down at 6 to 9, and about even at 5 (Fig. 3). Does the model
hear the same direction, how sure is it, and does its answer depend on the
starting tone (experiment P04, the half octave by starting tone, which
Shepard does not report)?

## Setup

- **Stimuli.** `shepard.pair(i, k)` for every first tone i and second tone
  k ≠ i: tone i, a 0.125 s gap, tone k, 0.125 s each, with 0.05 s of
  silence before and after (0.475 s). Shepard's parameters (decision P6).
  Tones played twice in a row are not in Shepard's set and are not run.
- **Hypotheses** (decision P4, with one reading per pair). Each is one
  scene whose sources have two events, one per tone:
  - `harmonic up` and `harmonic down`: one harmonic source starting at the
    first tone's component between 52 and 104 Hz (the reading
    [P05](P05-shepard-one-tone-sparse.md) found for every tone), whose second
    event starts at the nearest component of the second tone above (up) or
    below (down) it.
  - `whistles up` and `whistles down`: one whistle per component of the
    first tone at or above 30 dB and 30 Hz, each moving to the nearest
    component of the second tone above or below it (those whose target is
    above 30 Hz).
- **Options.** Sparse harmonic spectra and a 30 Hz floor for f0 and whistle
  frequency, as on P05. The harmonic source starts with the harmonics the
  first tone lacks marked absent, the start that won at every tone on P05;
  it gets no dense start.
- **Readout** (decisions P1 (B) and P5). Each hypothesis's direction is read
  at its fitted mode, from the mean f0 (for whistles, the mean whistle
  frequency) over the second tone minus that over the first, in ERB number.
  P(up) is the posterior mass of the hypotheses whose fitted shift is
  upward: [variational](README.md#variational) importance estimate plus structure prior, the ELBO
  where [importance sampling](README.md#importance-sampling) fails (40 of 360 fits). No fit's shift changed
  sign from its start.

Model as P05: FFT cochleagram with BASS's gain, fixed kernels, likelihood SD
10 dB; sonore 0.8.0. One [seed](README.md#seed). Cloud CPU (4-core Xeon, 2.1 GHz), 4 fits at
a time; 360 fits took 398 to 1463 s each, about 17 hours in all, in
2-hour chunks. Tone 1's pairs were run with all four hypotheses per file
(`1-k.txt`), the rest one family per file (`i-k-family.txt`, from pair.py's
`--only`). Pair 1 to 10 was cut off once and rerun in full; its three
repeated fits matched to the printed digits.

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- Sparse harmonic spectra (§1.4).
- The 30 Hz floor, chosen as an option before it became the default.

Everything else as the default.

## Results

![P(up) for each pair, and against Shepard's Fig. 3](plots/P03-shepard-pairs.svg)

All values are in `data/P03/summary.txt`, made by
`python tools/relative_pitch/pair_summary.py --by-steps results/data/P03/[0-9]*.txt`,
and recomputed from the rows' printed log posteriors (one decimal), so
they can differ from pair.py's own P(up) lines in the third decimal.

**By steps clockwise**, P(up) averaged over the 10 starting tones, beside
Shepard's fractions read by eye from his Fig. 3 (pooled over all 90 pairs;
Group I his 26 most accurate listeners on pure tones, Group III his 14
least accurate):

| Steps clockwise | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model, mean P(up) | 1.00 | 1.00 | 0.77 | 0.63 | 0.24 | 0.00 | 0.00 | 0.00 | 0.00 |
| Model, lowest to highest | 1–1 | 1–1 | 0.00–1 | 0.00–1 | 0.00–1.00 | 0.00–0.01 | 0–0 | 0–0 | 0–0 |
| Shepard Group I | 1.00 | 1.00 | 0.89 | 0.75 | 0.53 | 0.25 | 0.09 | 0.02 | 0.02 |
| Shepard Group III | 0.74 | 0.78 | 0.83 | 0.75 | 0.52 | 0.29 | 0.24 | 0.26 | 0.40 |

**By starting tone**: the largest number of steps clockwise at which the
model still says up (P(up) above 0.5), and P(up) at the half octave (5
steps, experiment P04's question):

| First tone | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Its f0 (Hz) | 77.8 | 83.4 | 89.4 | 95.8 | 102.7 | 55.0 | 59.0 | 63.2 | 67.7 | 72.6 |
| Up up to (steps) | 3 | 4 | 2 | 2 | 2 | 5 | 5 | 4 | 4 | 4 |
| P(up) at 5 steps | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.96 | 1.00 | 0.06 | 0.38 | 0.03 |

Tone 1 ties at 4 steps (0.48) and tone 5 at 3 steps (0.50).

Across all 90 pairs the better whistle hypothesis is 67 to 147 behind the
best. P(up) is between 0.01 and 0.99 in 9 pairs, all at 3 to 5 steps, where
up and down are within 3.5 of each other. Effective sample sizes are 1 to 4
of 128, as on P05, so the importance estimates are rough.

## Listen

Sounds and cochleagrams as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V7). Each cochleagram is the model's own time-frequency
picture of the sound (BASS's FFT cochleagram: 64 channels from 20 to
9423 Hz, 25 ms windows every 10 ms), the representation the likelihood
compares, colored from dark purple at the 20 dB floor (invisible to the
model) to yellow at 80 dB (24 dB above the loudest component of a Shepard
tone, 56 dB), the same on every picture. Every sound is a 16-bit FLAC file (lossless)
at 20 kHz at one fixed gain for all files, so loudness differences are the
model's level differences. On the project website each link has a player.

Three pairs from tone 1 (77.8 Hz in the 52 to 104 Hz reading): 1 step
clockwise (tone 1 then tone 2; the model says up, P(up) 1.00), 4 steps
(tone 1 then tone 5; the model's tie, P(up) 0.47) and 8 steps (tone 1
then tone 9; the model says down, P(up) 0.00). The hypotheses are this
page's four: **harmonic up** and **harmonic down** (one harmonic source
whose second event moves to the nearest component of the second tone above
or below 77.8 Hz; the fitted f0s are in each row), and **whistles up** and
**whistles down** (one whistle per component of the first tone, each
moving to the nearest component above or below). Each is fitted exactly as
on this page (until the log joint rises by less than 0.5 over 1000 Adam
steps, variational [evidence](README.md#evidence) with 2000 steps, seed 0) and its best fit
rendered; a whistle hypothesis's 5 or 6 whistles are not written one by
one. **Posterior draws** are two of the variational evidence's 256
importance draws, picked with probability proportional to their weights.
The weights' effective sample size (1 / Σ w², how many equally weighted
draws they are worth) was 1.4 to 3.4 for the harmonic hypotheses, so the
two picks are often the same draw, and 1.0 for every whistle hypothesis,
so both picks are the same draw there. For whistles up at 8 steps every
importance draw has zero probability under the model (its variational
importance estimate is −∞, as in `data/P03/1-9.txt`, where the page uses
its ELBO instead), so it has no posterior draws.

The refits reproduce `data/P03/1-2.txt`, `1-5.txt` and `1-9.txt` to the
printed digits: the same ELBO, variational importance estimate and fitted
shift (in ERB number) for all twelve fits. For example
at 4 steps, harmonic up −9593.9 and harmonic down −9593.8, the tie behind
P(up) 0.47. All numbers are in the manifests in
[`sounds/P03/`](sounds/P03/).

### 1 step: tone 1 then tone 2

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, tone 1 then tone 2 (1 step clockwise) | ![1-2-stimulus](sounds/P03/1-2-stimulus.svg) | [1-2-stimulus.flac](sounds/P03/1-2-stimulus.flac) |
| Best fit, harmonic down f0 77.8 to 41.7 Hz | ![1-2-harmonic-down-fit](sounds/P03/1-2-harmonic-down-fit.svg) | [1-2-harmonic-down-fit.flac](sounds/P03/1-2-harmonic-down-fit.flac) |
| Posterior draw 1, harmonic down f0 77.8 to 41.7 Hz | ![1-2-harmonic-down-posterior-0](sounds/P03/1-2-harmonic-down-posterior-0.svg) | [1-2-harmonic-down-posterior-0.flac](sounds/P03/1-2-harmonic-down-posterior-0.flac) |
| Posterior draw 2, harmonic down f0 77.8 to 41.7 Hz | ![1-2-harmonic-down-posterior-1](sounds/P03/1-2-harmonic-down-posterior-1.svg) | [1-2-harmonic-down-posterior-1.flac](sounds/P03/1-2-harmonic-down-posterior-1.flac) |
| Best fit, harmonic up f0 77.8 to 83.4 Hz | ![1-2-harmonic-up-fit](sounds/P03/1-2-harmonic-up-fit.svg) | [1-2-harmonic-up-fit.flac](sounds/P03/1-2-harmonic-up-fit.flac) |
| Posterior draw 1, harmonic up f0 77.8 to 83.4 Hz | ![1-2-harmonic-up-posterior-0](sounds/P03/1-2-harmonic-up-posterior-0.svg) | [1-2-harmonic-up-posterior-0.flac](sounds/P03/1-2-harmonic-up-posterior-0.flac) |
| Posterior draw 2, harmonic up f0 77.8 to 83.4 Hz | ![1-2-harmonic-up-posterior-1](sounds/P03/1-2-harmonic-up-posterior-1.svg) | [1-2-harmonic-up-posterior-1.flac](sounds/P03/1-2-harmonic-up-posterior-1.flac) |
| Best fit, whistles down (5 whistles) | ![1-2-whistles-down-fit](sounds/P03/1-2-whistles-down-fit.svg) | [1-2-whistles-down-fit.flac](sounds/P03/1-2-whistles-down-fit.flac) |
| Posterior draw 1, whistles down (5 whistles) | ![1-2-whistles-down-posterior-0](sounds/P03/1-2-whistles-down-posterior-0.svg) | [1-2-whistles-down-posterior-0.flac](sounds/P03/1-2-whistles-down-posterior-0.flac) |
| Posterior draw 2, whistles down (5 whistles) | ![1-2-whistles-down-posterior-1](sounds/P03/1-2-whistles-down-posterior-1.svg) | [1-2-whistles-down-posterior-1.flac](sounds/P03/1-2-whistles-down-posterior-1.flac) |
| Best fit, whistles up (6 whistles) | ![1-2-whistles-up-fit](sounds/P03/1-2-whistles-up-fit.svg) | [1-2-whistles-up-fit.flac](sounds/P03/1-2-whistles-up-fit.flac) |
| Posterior draw 1, whistles up (6 whistles) | ![1-2-whistles-up-posterior-0](sounds/P03/1-2-whistles-up-posterior-0.svg) | [1-2-whistles-up-posterior-0.flac](sounds/P03/1-2-whistles-up-posterior-0.flac) |
| Posterior draw 2, whistles up (6 whistles) | ![1-2-whistles-up-posterior-1](sounds/P03/1-2-whistles-up-posterior-1.svg) | [1-2-whistles-up-posterior-1.flac](sounds/P03/1-2-whistles-up-posterior-1.flac) |

### 4 steps: tone 1 then tone 5

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, tone 1 then tone 5 (4 steps clockwise) | ![1-5-stimulus](sounds/P03/1-5-stimulus.svg) | [1-5-stimulus.flac](sounds/P03/1-5-stimulus.flac) |
| Best fit, harmonic down f0 77.8 to 51.3 Hz | ![1-5-harmonic-down-fit](sounds/P03/1-5-harmonic-down-fit.svg) | [1-5-harmonic-down-fit.flac](sounds/P03/1-5-harmonic-down-fit.flac) |
| Posterior draw 1, harmonic down f0 77.8 to 51.3 Hz | ![1-5-harmonic-down-posterior-0](sounds/P03/1-5-harmonic-down-posterior-0.svg) | [1-5-harmonic-down-posterior-0.flac](sounds/P03/1-5-harmonic-down-posterior-0.flac) |
| Posterior draw 2, harmonic down f0 77.8 to 51.3 Hz | ![1-5-harmonic-down-posterior-1](sounds/P03/1-5-harmonic-down-posterior-1.svg) | [1-5-harmonic-down-posterior-1.flac](sounds/P03/1-5-harmonic-down-posterior-1.flac) |
| Best fit, harmonic up f0 77.8 to 102.7 Hz | ![1-5-harmonic-up-fit](sounds/P03/1-5-harmonic-up-fit.svg) | [1-5-harmonic-up-fit.flac](sounds/P03/1-5-harmonic-up-fit.flac) |
| Posterior draw 1, harmonic up f0 77.8 to 102.7 Hz | ![1-5-harmonic-up-posterior-0](sounds/P03/1-5-harmonic-up-posterior-0.svg) | [1-5-harmonic-up-posterior-0.flac](sounds/P03/1-5-harmonic-up-posterior-0.flac) |
| Posterior draw 2, harmonic up f0 77.8 to 102.7 Hz | ![1-5-harmonic-up-posterior-1](sounds/P03/1-5-harmonic-up-posterior-1.svg) | [1-5-harmonic-up-posterior-1.flac](sounds/P03/1-5-harmonic-up-posterior-1.flac) |
| Best fit, whistles down (5 whistles) | ![1-5-whistles-down-fit](sounds/P03/1-5-whistles-down-fit.svg) | [1-5-whistles-down-fit.flac](sounds/P03/1-5-whistles-down-fit.flac) |
| Posterior draw 1, whistles down (5 whistles) | ![1-5-whistles-down-posterior-0](sounds/P03/1-5-whistles-down-posterior-0.svg) | [1-5-whistles-down-posterior-0.flac](sounds/P03/1-5-whistles-down-posterior-0.flac) |
| Posterior draw 2, whistles down (5 whistles) | ![1-5-whistles-down-posterior-1](sounds/P03/1-5-whistles-down-posterior-1.svg) | [1-5-whistles-down-posterior-1.flac](sounds/P03/1-5-whistles-down-posterior-1.flac) |
| Best fit, whistles up (6 whistles) | ![1-5-whistles-up-fit](sounds/P03/1-5-whistles-up-fit.svg) | [1-5-whistles-up-fit.flac](sounds/P03/1-5-whistles-up-fit.flac) |
| Posterior draw 1, whistles up (6 whistles) | ![1-5-whistles-up-posterior-0](sounds/P03/1-5-whistles-up-posterior-0.svg) | [1-5-whistles-up-posterior-0.flac](sounds/P03/1-5-whistles-up-posterior-0.flac) |
| Posterior draw 2, whistles up (6 whistles) | ![1-5-whistles-up-posterior-1](sounds/P03/1-5-whistles-up-posterior-1.svg) | [1-5-whistles-up-posterior-1.flac](sounds/P03/1-5-whistles-up-posterior-1.flac) |

### 8 steps: tone 1 then tone 9

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, tone 1 then tone 9 (8 steps clockwise) | ![1-9-stimulus](sounds/P03/1-9-stimulus.svg) | [1-9-stimulus.flac](sounds/P03/1-9-stimulus.flac) |
| Best fit, harmonic down f0 77.8 to 67.7 Hz | ![1-9-harmonic-down-fit](sounds/P03/1-9-harmonic-down-fit.svg) | [1-9-harmonic-down-fit.flac](sounds/P03/1-9-harmonic-down-fit.flac) |
| Posterior draw 1, harmonic down f0 77.8 to 67.7 Hz | ![1-9-harmonic-down-posterior-0](sounds/P03/1-9-harmonic-down-posterior-0.svg) | [1-9-harmonic-down-posterior-0.flac](sounds/P03/1-9-harmonic-down-posterior-0.flac) |
| Posterior draw 2, harmonic down f0 77.8 to 67.7 Hz | ![1-9-harmonic-down-posterior-1](sounds/P03/1-9-harmonic-down-posterior-1.svg) | [1-9-harmonic-down-posterior-1.flac](sounds/P03/1-9-harmonic-down-posterior-1.flac) |
| Best fit, harmonic up f0 77.8 to 135.5 Hz | ![1-9-harmonic-up-fit](sounds/P03/1-9-harmonic-up-fit.svg) | [1-9-harmonic-up-fit.flac](sounds/P03/1-9-harmonic-up-fit.flac) |
| Posterior draw 1, harmonic up f0 77.8 to 135.5 Hz | ![1-9-harmonic-up-posterior-0](sounds/P03/1-9-harmonic-up-posterior-0.svg) | [1-9-harmonic-up-posterior-0.flac](sounds/P03/1-9-harmonic-up-posterior-0.flac) |
| Posterior draw 2, harmonic up f0 77.8 to 135.5 Hz | ![1-9-harmonic-up-posterior-1](sounds/P03/1-9-harmonic-up-posterior-1.svg) | [1-9-harmonic-up-posterior-1.flac](sounds/P03/1-9-harmonic-up-posterior-1.flac) |
| Best fit, whistles down (6 whistles) | ![1-9-whistles-down-fit](sounds/P03/1-9-whistles-down-fit.svg) | [1-9-whistles-down-fit.flac](sounds/P03/1-9-whistles-down-fit.flac) |
| Posterior draw 1, whistles down (6 whistles) | ![1-9-whistles-down-posterior-0](sounds/P03/1-9-whistles-down-posterior-0.svg) | [1-9-whistles-down-posterior-0.flac](sounds/P03/1-9-whistles-down-posterior-0.flac) |
| Posterior draw 2, whistles down (6 whistles) | ![1-9-whistles-down-posterior-1](sounds/P03/1-9-whistles-down-posterior-1.svg) | [1-9-whistles-down-posterior-1.flac](sounds/P03/1-9-whistles-down-posterior-1.flac) |
| Best fit, whistles up (6 whistles) | ![1-9-whistles-up-fit](sounds/P03/1-9-whistles-up-fit.svg) | [1-9-whistles-up-fit.flac](sounds/P03/1-9-whistles-up-fit.flac) |

### Prior draws

Twelve scenes drawn from the prior of each family, with the sources of
pair 1 to 2 (one harmonic source with two events; 6 whistles with two
events each), seeds 0 to 11, not chosen. Harmonic seed 6 could not be
rendered (its spectrum prior is undefined for that draw's f0, as for the
draws that failed on A05). Of the three written as sounds, harmonic seed 2
was turned down by 4.5 dB to avoid clipping, and whistle seeds 0, 1 and 2
by 22.0, 16.0 and 8.1 dB.

One harmonic source:

![prior draws, harmonic](sounds/P03/prior-harmonic-sheet.svg)

Whistles:

![prior draws, whistles](sounds/P03/prior-whistles-sheet.svg)

| Prior draw | Harmonic | Whistles |
| --- | --- | --- |
| Seed 0 | [prior-harmonic-0.flac](sounds/P03/prior-harmonic-0.flac) | [prior-whistles-0.flac](sounds/P03/prior-whistles-0.flac) (turned down 22.0 dB) |
| Seed 1 | [prior-harmonic-1.flac](sounds/P03/prior-harmonic-1.flac) | [prior-whistles-1.flac](sounds/P03/prior-whistles-1.flac) (turned down 16.0 dB) |
| Seed 2 | [prior-harmonic-2.flac](sounds/P03/prior-harmonic-2.flac) (turned down 4.5 dB) | [prior-whistles-2.flac](sounds/P03/prior-whistles-2.flac) (turned down 8.1 dB) |

Made by `tools/samples/shepard_pair_samples.py` (`--priors`, then one
process per pair and hypothesis family; 13 to 38 min each on one thread of
the cloud machine, several at a time on four cores) and
`tools/samples/listen_tables.py P03` for the tables. 0.6 MB in all.

## What it says

- **The model hears the shorter way round at small and large steps.** At
  1 and 2 steps every starting tone goes up, and at 6 to 9 every one goes
  down, by one harmonic source. So the f0 trajectory prior acts as a
  proximity rule, as the feasibility note expected.
- **Its crossover is early on average.** Averaged over starting tones, P(up)
  is 0.63 at 4 steps and 0.24 at 5, where listeners are at 0.75 and 0.53.
  On tone 1 alone the reason looked like the ERB scale: the same step in
  semitones is smaller in ERB number going down, so down is cheaper.
- **The crossover moves with the starting tone, by up to 3 steps.**
  *(Not confirmed: with the first tone also allowed an octave lower or
  higher, every starting tone says up at 3 and 4 steps;
  see [P08](P08-shepard-pairs-octave-check.md).)* Tones
  3 to 5, whose f0 sits near the top of the 52 to 104 Hz band, turn down
  after 2 steps; tones 6 and 7, near the bottom, still go up at 5. In
  every pair exactly one of the two harmonic hypotheses keeps the second
  tone's f0 inside that band, the band P05 found each tone alone is heard
  in. The model picks that one in 71 of the 89 decided pairs, so leaving
  the band looks costly and pulls the answer toward the in-band reading;
  this is inferred from the pattern, not tested.
- **So the half octave depends on the starting tone** (experiment P04): up
  from tones 6 and 7, down from tones 1 to 5, 8 and 10, graded (0.38) from
  tone 9. The design records this as a prediction; Shepard reports no
  data by starting tone.
- **It is far too sure.** P(up) is 0 or 1 in 81 of 90 pairs, where even
  Group I is graded from 3 to 6 steps and Group III never goes beyond 0.83
  or below 0.24. This is the same overconfidence as for one tone against
  two on [P07](P07-earlier-experiments-sparse.md). Decision P9 plans to model
  listener differences as fitted noise per group; nothing here does that
  yet.
- **Not like for like.** Only one reading of the first tone is tried (the
  component in 52 to 104 Hz), though P05 found the reading an octave down
  only 11 and 15 behind at tones 1 and 2; a hypothesis starting there would compete
  at the band's edges. The interval latent of decision P1 (D) is not built
  yet.
- **Not checked:** other readings, other seeds, the options off, and
  listener data by starting tone (none read; Shepard pools over tones).

## Reproduce

Rebuilt on 2026-11-01 from the settings the outputs' headers and this page's
setup record; the commands themselves were not recorded at the time and
have not been rerun. Tone 1's pairs ran with all hypotheses per file, the rest one
family per file (`--only harmonic`, `--only whistles`, split by direction
as `harmonic-up` and `harmonic-down`), four at a time:

```
python tools/relative_pitch/pair.py --first 1 --seconds 2 --sparse-spectrum --floor 30 > 1-2.txt
python tools/relative_pitch/pair.py --first 2 --seconds 3 --sparse-spectrum --floor 30 --only whistles > 2-3-whistles.txt
# and so on for every first tone 1 to 10 and every other second tone
python tools/relative_pitch/pair_summary.py --by-steps results/data/P03/[0-9]*.txt > summary.txt
python tools/results_plots.py
```

# A05. Full model: trajectories and harmonic timing

<!-- nav: Full model -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** done (2026-10-06); milestone (a) closed 2026-10-07 with the
100 Hz harmonic 1 gap recorded. **Paper target:** Fig. 7D (right).
**Code:** PR [#13](https://github.com/choyun1/sonore-infer/pull/13) (first on main at `ceccaee`); re-run
through the scene module of PR [#15](https://github.com/choyun1/sonore-infer/pull/15) (`393ed82`).

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).


What is left after adding the rest of BASS's harmonic and whistle sources?

## Setup

As A04, plus:
- f0, whistle frequency and both levels as trajectories on a 10 ms grid,
  with the paper's Gaussian-process priors (hyperparameters fixed at the
  medians of Table A.2);
- the harmonic source's own onset and duration inferred.

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz.
- The structure prior without the $n!$ labelings (added 2026-10-11): two sources' [log odds](README.md#log-odds) against one are 0.69 lower than they would be now.

Everything else as the default.

## Results

Thresholds, % of f0 (`data/A05/thresholds.txt`). 48 of 225 rows left out
(a fit stopped at a point that was not a peak, so the [Laplace](README.md#laplace) estimate is
not valid there).

| f0 (Hz) | Harmonic | Paper's model (by eye) | A04 | A05, Laplace | A05, importance sampling | Levels used |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | 1 | about 45 | 23.5 | 26.6 | 26.2 | 25 |
| 100 | 2 | n.m. | n.m. | n.m. | n.m. | 24 |
| 100 | 3 | n.m. | n.m. | n.m. | n.m. | 24 |
| 200 | 1 | about 10 | 7.6 | 8.2 | 8.4 | 22 |
| 200 | 2 | about 20 | 13.6 | 15.7 | 15.0 | 20 |
| 200 | 3 | about 21 | 22.1 | 24.8 | 25.0 | 17 |
| 400 | 1 | about 5 | 4.5 | 4.0 | 4.0 | 17 |
| 400 | 2 | about 10 | 7.7 | 6.8 | 8.5 | 9 |
| 400 | 3 | about 13 | 12.5 | 13.0 | 12.4 | 19 |

The scene module of PR #15 reproduces all 225 rows identically as printed
(both [evidence](README.md#evidence) estimates, both effective sample sizes, both log odds).

## Plots

![A05-full-model](plots/A05-full-model.svg)

*Posterior probability of two sources against mistuning, per condition, from the kept rows in [`data/A05/`](data/A05/) (Laplace estimate). The solid green line is our threshold (Eqn 2); the dashed line is the paper's model, read by eye. Left-out rows are not plotted.*

## Listen

*The first of the listening sections set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V9, accepted 2026-12-04).* Each sound below is paired with its
cochleagram: the model's own time-frequency picture of it (64 channels from
20 to 9423 Hz, 25 ms windows every 10 ms, BASS's FFT version as in this
experiment), which is what the likelihood compares with the stimulus's. Colors
run from dark purple at 20 dB (the cochleagram's floor: anything at or below
it is invisible to the model) to yellow at 80 dB, the same on every picture.
Every sound is a 16-bit FLAC file (lossless compression: the same samples as a WAV file, about a tenth of the size) at the model's 20 kHz sampling rate, written
at one fixed gain, so loudness differences between files are the model's
level differences; a file is turned down only if it would otherwise clip, and
the caption says by how much. On GitHub the links download the files; on the
project website each link has a player.

The two hypotheses are those of A05: **one source** (a harmonic tone with 12
harmonics) and **harmonic plus whistle** (the same tone plus a whistle, a
single frequency-modulated sinusoid). Three kinds of sound are shown for each:

- **Best fit**: the scene at the posterior mode found for the stimulus,
  fitted exactly as A05 fits it, rendered to sound. For harmonic plus whistle,
  each source is also rendered alone. The best fits' log posterior odds below
  match A05's committed values to within 0.1.
- **Posterior draws**: scenes drawn from the approximate posterior that
  A05's importance-sampling evidence uses. The evidence estimate draws 128
  parameter sets from the Laplace Gaussian at the mode and weights each by
  p(stimulus, parameters) divided by the Gaussian's density there; two of
  those 128 are picked with probability proportional to weight. The
  effective sample size of the weights (1 / Σ w², how many equally weighted
  draws they are worth) was 1.1 to 10.6 of 128, so the two picks are often
  the same draw: at 0%, both picks are one draw for each hypothesis, and at
  8% for harmonic plus whistle (counts in the manifest).
- **Prior draws** (one set for all three stimuli, at the end): scenes drawn
  from the prior of each hypothesis, not conditioned on any stimulus.

#### 200 Hz, harmonic 1 mistuned by 0% (in tune: no mistuning)

Log posterior odds of two sources over one, Laplace estimate: −20.6 (the model favors one source).

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus | ![200-h1-0pct-stimulus](sounds/A05/200-h1-0pct-stimulus.svg) | [200-h1-0pct-stimulus.flac](sounds/A05/200-h1-0pct-stimulus.flac) |
| One source: best fit | ![200-h1-0pct-one-fit](sounds/A05/200-h1-0pct-one-fit.svg) | [200-h1-0pct-one-fit.flac](sounds/A05/200-h1-0pct-one-fit.flac) |
| One source: posterior draw 1 | ![200-h1-0pct-one-posterior-0](sounds/A05/200-h1-0pct-one-posterior-0.svg) | [200-h1-0pct-one-posterior-0.flac](sounds/A05/200-h1-0pct-one-posterior-0.flac) |
| One source: posterior draw 2 | ![200-h1-0pct-one-posterior-1](sounds/A05/200-h1-0pct-one-posterior-1.svg) | [200-h1-0pct-one-posterior-1.flac](sounds/A05/200-h1-0pct-one-posterior-1.flac) |
| Harmonic plus whistle: best fit | ![200-h1-0pct-two-fit](sounds/A05/200-h1-0pct-two-fit.svg) | [200-h1-0pct-two-fit.flac](sounds/A05/200-h1-0pct-two-fit.flac) |
| Harmonic plus whistle: the harmonic source alone | ![200-h1-0pct-two-fit-h0](sounds/A05/200-h1-0pct-two-fit-h0.svg) | [200-h1-0pct-two-fit-h0.flac](sounds/A05/200-h1-0pct-two-fit-h0.flac) |
| Harmonic plus whistle: the whistle alone | ![200-h1-0pct-two-fit-w0](sounds/A05/200-h1-0pct-two-fit-w0.svg) | [200-h1-0pct-two-fit-w0.flac](sounds/A05/200-h1-0pct-two-fit-w0.flac) |
| Harmonic plus whistle: posterior draw 1 | ![200-h1-0pct-two-posterior-0](sounds/A05/200-h1-0pct-two-posterior-0.svg) | [200-h1-0pct-two-posterior-0.flac](sounds/A05/200-h1-0pct-two-posterior-0.flac) |
| Harmonic plus whistle: posterior draw 2 | ![200-h1-0pct-two-posterior-1](sounds/A05/200-h1-0pct-two-posterior-1.svg) | [200-h1-0pct-two-posterior-1.flac](sounds/A05/200-h1-0pct-two-posterior-1.flac) |

#### 200 Hz, harmonic 1 mistuned by 8% (8% of f0, at A05's threshold of 8.2%)

Log posterior odds of two sources over one, Laplace estimate: −0.8 (the model favors neither (odds near 0)).

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus | ![200-h1-8pct-stimulus](sounds/A05/200-h1-8pct-stimulus.svg) | [200-h1-8pct-stimulus.flac](sounds/A05/200-h1-8pct-stimulus.flac) |
| One source: best fit | ![200-h1-8pct-one-fit](sounds/A05/200-h1-8pct-one-fit.svg) | [200-h1-8pct-one-fit.flac](sounds/A05/200-h1-8pct-one-fit.flac) |
| One source: posterior draw 1 | ![200-h1-8pct-one-posterior-0](sounds/A05/200-h1-8pct-one-posterior-0.svg) | [200-h1-8pct-one-posterior-0.flac](sounds/A05/200-h1-8pct-one-posterior-0.flac) |
| One source: posterior draw 2 | ![200-h1-8pct-one-posterior-1](sounds/A05/200-h1-8pct-one-posterior-1.svg) | [200-h1-8pct-one-posterior-1.flac](sounds/A05/200-h1-8pct-one-posterior-1.flac) |
| Harmonic plus whistle: best fit | ![200-h1-8pct-two-fit](sounds/A05/200-h1-8pct-two-fit.svg) | [200-h1-8pct-two-fit.flac](sounds/A05/200-h1-8pct-two-fit.flac) |
| Harmonic plus whistle: the harmonic source alone | ![200-h1-8pct-two-fit-h0](sounds/A05/200-h1-8pct-two-fit-h0.svg) | [200-h1-8pct-two-fit-h0.flac](sounds/A05/200-h1-8pct-two-fit-h0.flac) |
| Harmonic plus whistle: the whistle alone | ![200-h1-8pct-two-fit-w0](sounds/A05/200-h1-8pct-two-fit-w0.svg) | [200-h1-8pct-two-fit-w0.flac](sounds/A05/200-h1-8pct-two-fit-w0.flac) |
| Harmonic plus whistle: posterior draw 1 | ![200-h1-8pct-two-posterior-0](sounds/A05/200-h1-8pct-two-posterior-0.svg) | [200-h1-8pct-two-posterior-0.flac](sounds/A05/200-h1-8pct-two-posterior-0.flac) |
| Harmonic plus whistle: posterior draw 2 | ![200-h1-8pct-two-posterior-1](sounds/A05/200-h1-8pct-two-posterior-1.svg) | [200-h1-8pct-two-posterior-1.flac](sounds/A05/200-h1-8pct-two-posterior-1.flac) |

#### 200 Hz, harmonic 1 mistuned by 20% (20% of f0, well above the threshold)

Log posterior odds of two sources over one, Laplace estimate: 117.0 (the model favors two sources).

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus | ![200-h1-20pct-stimulus](sounds/A05/200-h1-20pct-stimulus.svg) | [200-h1-20pct-stimulus.flac](sounds/A05/200-h1-20pct-stimulus.flac) |
| One source: best fit | ![200-h1-20pct-one-fit](sounds/A05/200-h1-20pct-one-fit.svg) | [200-h1-20pct-one-fit.flac](sounds/A05/200-h1-20pct-one-fit.flac) |
| One source: posterior draw 1 | ![200-h1-20pct-one-posterior-0](sounds/A05/200-h1-20pct-one-posterior-0.svg) | [200-h1-20pct-one-posterior-0.flac](sounds/A05/200-h1-20pct-one-posterior-0.flac) |
| One source: posterior draw 2 | ![200-h1-20pct-one-posterior-1](sounds/A05/200-h1-20pct-one-posterior-1.svg) | [200-h1-20pct-one-posterior-1.flac](sounds/A05/200-h1-20pct-one-posterior-1.flac) |
| Harmonic plus whistle: best fit | ![200-h1-20pct-two-fit](sounds/A05/200-h1-20pct-two-fit.svg) | [200-h1-20pct-two-fit.flac](sounds/A05/200-h1-20pct-two-fit.flac) |
| Harmonic plus whistle: the harmonic source alone | ![200-h1-20pct-two-fit-h0](sounds/A05/200-h1-20pct-two-fit-h0.svg) | [200-h1-20pct-two-fit-h0.flac](sounds/A05/200-h1-20pct-two-fit-h0.flac) |
| Harmonic plus whistle: the whistle alone | ![200-h1-20pct-two-fit-w0](sounds/A05/200-h1-20pct-two-fit-w0.svg) | [200-h1-20pct-two-fit-w0.flac](sounds/A05/200-h1-20pct-two-fit-w0.flac) |
| Harmonic plus whistle: posterior draw 1 | ![200-h1-20pct-two-posterior-0](sounds/A05/200-h1-20pct-two-posterior-0.svg) | [200-h1-20pct-two-posterior-0.flac](sounds/A05/200-h1-20pct-two-posterior-0.flac) |
| Harmonic plus whistle: posterior draw 2 | ![200-h1-20pct-two-posterior-1](sounds/A05/200-h1-20pct-two-posterior-1.svg) | [200-h1-20pct-two-posterior-1.flac](sounds/A05/200-h1-20pct-two-posterior-1.flac) |
#### Prior draws

Twelve scenes drawn from the prior of each hypothesis, in the stimulus's
0.5 s window, [seeds](README.md#seed) 0 to 11, none chosen or left out except seed 9, which
could not be rendered: its f0 put the 12th harmonic above the Nyquist
frequency, where the harmonic spectrum's prior is undefined. The same seed
draws the same harmonic source in both hypotheses, so each harmonic plus
whistle draw is the one-source draw with a whistle added. Many draws start
late, are short, or are quiet: over seeds 0 to 299 of the one-source prior, 286
could be rendered; 215 of those had some channel above the 20 dB floor in at
least 5 windows (50 ms), and the median draw had one in 14 of the 48 windows
(`python tools/samples/prior_census.py`, output in
[`sounds/A05/prior_census.txt`](sounds/A05/prior_census.txt)). 112 of the 286
would pass full scale at the fixed gain and would be turned down. The first three of each are given as sounds.
Seed 2 was turned down 45.7 dB to fit full scale: its harmonic source's
level is drawn at 115 dB.

One source:

![prior draws, one source](sounds/A05/prior-one-sheet.svg)

Harmonic plus whistle:

![prior draws, harmonic plus whistle](sounds/A05/prior-two-sheet.svg)

| Prior draw | One source | Harmonic plus whistle |
| --- | --- | --- |
| Seed 0 | [prior-one-0.flac](sounds/A05/prior-one-0.flac) | [prior-two-0.flac](sounds/A05/prior-two-0.flac) |
| Seed 1 | [prior-one-1.flac](sounds/A05/prior-one-1.flac) | [prior-two-1.flac](sounds/A05/prior-two-1.flac) |
| Seed 2 (turned down 45.7 dB) | [prior-one-2.flac](sounds/A05/prior-one-2.flac) | [prior-two-2.flac](sounds/A05/prior-two-2.flac) |

Made by
`python tools/samples/mistuned_harmonic_samples.py` (85 s on a cloud
machine); the files and a manifest with each file's turn-down are in
[`sounds/A05/`](sounds/A05/).

## What it says

The two gaps narrow but do not close: 100 Hz harmonic 1 is 26.6% against
about 45, and 200 Hz harmonic 2 is 15.7% against about 20. 200 Hz harmonic 3
moves past the paper's (24.8 against about 21). The 400 Hz harmonic 2 value
rests on 9 of 25 levels. A06 shows that the 200 Hz harmonic 2 gap comes from
the [threshold](README.md#threshold) rule, and 100 Hz harmonic 1 from the model.

## Reproduce

Re-run on main through the scene module (identical outputs, PR #15). Rechecked
on main on 2026-11-02 at 400 Hz harmonic 1, mistunings 0, 4 and 10%: the Laplace
estimates and the working importance estimates match the committed row to the
printed digit; the failed importance estimate at 4% (ESS 1) moves by 0.3.

```
python tools/bass/scene_mistuned_harmonic.py --f0 100 --harmonic 1 --percents 0 1 2 3 4 5 6 7 8 9 10 12 14 16 18 20 22 24 26 28 30 35 40 45 50
python tools/bass/compare_mistuned_harmonic.py --f0 100 --harmonic 1 --whistle-timing inferred \
    --trajectories --harmonic-timing inferred --percents 0 1 2 3 4 5 6 7 8 9 10 12 14 16 18 20 22 24 26 28 30 35 40 45 50     # the original script
python tools/bass/mistuning_thresholds.py results/data/A05/f0-*.txt
```

Raw outputs: [`data/A05/`](data/A05/).

## Open

- 100 Hz harmonic 1. Untested candidates: BASS infers each source's GP
  variance and lengthscale per sound (we fix them at the medians), and its
  evidence estimate differs from ours (see A06, A07).
- Many fits are left out (48 of 225), most at 400 Hz harmonic 2.

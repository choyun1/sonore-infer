# A03. Whistle onset and duration inferred

<!-- nav: Whistle timing inferred -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** done (2026-10-05). **Paper target:** Fig. 7D (right).
**Code:** PR [#12](https://github.com/choyun1/sonore-infer/pull/12), first on main at `12305f6`.

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).


In the paper every event's onset and duration are unknowns with a prior. In
A01 and A02 the whistle was given the stimulus's timing for free. How much
does paying for it change the [thresholds](README.md#threshold)?

## Setup

As A02 (calibrated FFT cochleagram), plus: the whistle's onset (uniform over
the scene) and log duration (Student-t from the normal-gamma prior of
Table A.1) are inferred. Cosine component phases. Mistuning on a 25-level
grid (0 1 2 3 4 5 6 7 8 9 10 12 14 16 18 20 22 24 26 28 30 35 40 45 50).

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- The FFT cochleagram with each channel calibrated (`bass_gain=False`), not BASS's gain.
- Frequency and level constant over the sound (no trajectories).
- The harmonic source's onset and duration given (the stimulus's), not inferred.
- The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz.
- The structure prior without the $n!$ labelings (added 2026-10-11): two sources' [log odds](README.md#log-odds) against one are 0.69 lower than they would be now.

Everything else as the default.

## Results

Thresholds, % of f0 (`data/A03/thresholds.txt`). 5 rows left out.

| f0 (Hz) | Harmonic | Paper's model (by eye) | A02 | A03, Laplace | A03, importance sampling |
| --- | --- | --- | --- | --- | --- |
| 100 | 1 | about 45 | 12.2 | 15.0 | 14.9 |
| 100 | 2 | n.m. | 39.5 | n.m. | n.m. |
| 100 | 3 | n.m. | 41.6 | n.m. | n.m. |
| 200 | 1 | about 10 | 5.6 | 7.4 | 7.2 |
| 200 | 2 | about 20 | 11.1 | 13.5 | 13.2 |
| 200 | 3 | about 21 | 17.8 | 22.8 | 22.4 |
| 400 | 1 | about 5 | 2.6 | 3.6 | 3.5 |
| 400 | 2 | about 10 | 6.5 | 7.9 | 7.7 |
| 400 | 3 | about 13 | 9.5 | 12.9 | 12.6 |

## Plots

![A03-whistle-timing](plots/A03-whistle-timing.svg)

*Posterior probability of two sources against mistuning, per condition, from the kept rows in [`data/A03/`](data/A03/) (Laplace estimate). The solid green line is our threshold (Eqn 2); the dashed line is the paper's model, read by eye. Left-out rows are not plotted.*

## Listen

Sounds and cochleagrams as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V7). Each picture is the FFT cochleagram with each channel calibrated (a 25 ms spectrogram every 10 ms pooled into 64 gammatone-shaped channels from 20 to 9423 Hz), the one this experiment used, colored from dark
purple at the 20 dB floor (invisible to the model) to yellow at 80 dB
(20 dB above a 60 dB component), the same on every picture. Every sound is a
16-bit FLAC file (lossless) at 20 kHz at one fixed gain for all files, so
loudness differences are the model's level differences. On the project
website each link has a player.

The stimuli are those of [A05](A05-full-model.md)'s Listen section: f0
200 Hz with harmonic 1 mistuned by 0, 8 and 20% of f0, so the five
mistuned-harmonic pages can be compared on the same sounds. This
experiment's threshold there is 7.4% ([Laplace](README.md#laplace); A05's is
8.2%). The hypotheses are this page's: **one source** (a harmonic tone with
12 harmonics, one f0 and one level for the whole sound) and **harmonic plus
whistle** (the same tone plus a whistle, a sinusoid with one frequency and
one level), with the whistle's timing inferred (its onset and duration are unknowns with the paper's prior). Each is fitted
exactly as on this page (300 Adam steps, the two starts for harmonic plus
whistle, [seed](README.md#seed) 0) with `tools/bass/compare_mistuned_harmonic.py`'s model,
and the log odds below reproduce `data/A03/` to the printed digit.

- **Best fit**: the scene at the posterior mode, rendered; for harmonic plus
  whistle, each source alone too. These sources hold their frequency and
  level for the whole sound, unlike A05's.
- **Posterior draws**: two of the importance-sampling [evidence](README.md#evidence)'s 128 draws
  (from the Laplace Gaussian at the mode), picked with probability
  proportional to their weights. The weights' effective sample size (1 /
  Σ w², how many equally weighted draws they are worth) was
  115 to 119 of 128 for one source and
  1.9 to 9.4 for harmonic plus whistle, so at 0% both harmonic plus whistle picks are the same draw.
- **Prior draws** (at the end): scenes from the prior of each hypothesis.

#### 200 Hz, harmonic 1 mistuned by 0% (in tune)

Log posterior odds of two sources over one: −19.3 (Laplace), −18.7 ([importance sampling](README.md#importance-sampling)); the model favors one source.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 0% mistuning | ![200-h1-0pct-stimulus](sounds/A03/200-h1-0pct-stimulus.svg) | [200-h1-0pct-stimulus.flac](sounds/A03/200-h1-0pct-stimulus.flac) |
| Best fit, one source | ![200-h1-0pct-one-fit](sounds/A03/200-h1-0pct-one-fit.svg) | [200-h1-0pct-one-fit.flac](sounds/A03/200-h1-0pct-one-fit.flac) |
| Posterior draw 1, one source | ![200-h1-0pct-one-posterior-0](sounds/A03/200-h1-0pct-one-posterior-0.svg) | [200-h1-0pct-one-posterior-0.flac](sounds/A03/200-h1-0pct-one-posterior-0.flac) |
| Posterior draw 2, one source | ![200-h1-0pct-one-posterior-1](sounds/A03/200-h1-0pct-one-posterior-1.svg) | [200-h1-0pct-one-posterior-1.flac](sounds/A03/200-h1-0pct-one-posterior-1.flac) |
| Best fit, harmonic plus whistle | ![200-h1-0pct-two-fit](sounds/A03/200-h1-0pct-two-fit.svg) | [200-h1-0pct-two-fit.flac](sounds/A03/200-h1-0pct-two-fit.flac) |
| Best fit, harmonic plus whistle: the harmonic source alone | ![200-h1-0pct-two-fit-h0](sounds/A03/200-h1-0pct-two-fit-h0.svg) | [200-h1-0pct-two-fit-h0.flac](sounds/A03/200-h1-0pct-two-fit-h0.flac) |
| Best fit, harmonic plus whistle: the whistle alone | ![200-h1-0pct-two-fit-w0](sounds/A03/200-h1-0pct-two-fit-w0.svg) | [200-h1-0pct-two-fit-w0.flac](sounds/A03/200-h1-0pct-two-fit-w0.flac) |
| Posterior draw 1, harmonic plus whistle | ![200-h1-0pct-two-posterior-0](sounds/A03/200-h1-0pct-two-posterior-0.svg) | [200-h1-0pct-two-posterior-0.flac](sounds/A03/200-h1-0pct-two-posterior-0.flac) |
| Posterior draw 2, harmonic plus whistle | ![200-h1-0pct-two-posterior-1](sounds/A03/200-h1-0pct-two-posterior-1.svg) | [200-h1-0pct-two-posterior-1.flac](sounds/A03/200-h1-0pct-two-posterior-1.flac) |

#### 200 Hz, harmonic 1 mistuned by 8% of f0

Log posterior odds of two sources over one: 7.3 (Laplace), 8.8 (importance sampling); the model favors two sources.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 8% mistuning | ![200-h1-8pct-stimulus](sounds/A03/200-h1-8pct-stimulus.svg) | [200-h1-8pct-stimulus.flac](sounds/A03/200-h1-8pct-stimulus.flac) |
| Best fit, one source | ![200-h1-8pct-one-fit](sounds/A03/200-h1-8pct-one-fit.svg) | [200-h1-8pct-one-fit.flac](sounds/A03/200-h1-8pct-one-fit.flac) |
| Posterior draw 1, one source | ![200-h1-8pct-one-posterior-0](sounds/A03/200-h1-8pct-one-posterior-0.svg) | [200-h1-8pct-one-posterior-0.flac](sounds/A03/200-h1-8pct-one-posterior-0.flac) |
| Posterior draw 2, one source | ![200-h1-8pct-one-posterior-1](sounds/A03/200-h1-8pct-one-posterior-1.svg) | [200-h1-8pct-one-posterior-1.flac](sounds/A03/200-h1-8pct-one-posterior-1.flac) |
| Best fit, harmonic plus whistle | ![200-h1-8pct-two-fit](sounds/A03/200-h1-8pct-two-fit.svg) | [200-h1-8pct-two-fit.flac](sounds/A03/200-h1-8pct-two-fit.flac) |
| Best fit, harmonic plus whistle: the harmonic source alone | ![200-h1-8pct-two-fit-h0](sounds/A03/200-h1-8pct-two-fit-h0.svg) | [200-h1-8pct-two-fit-h0.flac](sounds/A03/200-h1-8pct-two-fit-h0.flac) |
| Best fit, harmonic plus whistle: the whistle alone | ![200-h1-8pct-two-fit-w0](sounds/A03/200-h1-8pct-two-fit-w0.svg) | [200-h1-8pct-two-fit-w0.flac](sounds/A03/200-h1-8pct-two-fit-w0.flac) |
| Posterior draw 1, harmonic plus whistle | ![200-h1-8pct-two-posterior-0](sounds/A03/200-h1-8pct-two-posterior-0.svg) | [200-h1-8pct-two-posterior-0.flac](sounds/A03/200-h1-8pct-two-posterior-0.flac) |
| Posterior draw 2, harmonic plus whistle | ![200-h1-8pct-two-posterior-1](sounds/A03/200-h1-8pct-two-posterior-1.svg) | [200-h1-8pct-two-posterior-1.flac](sounds/A03/200-h1-8pct-two-posterior-1.flac) |

#### 200 Hz, harmonic 1 mistuned by 20% of f0

Log posterior odds of two sources over one: 146.0 (Laplace), 147.8 (importance sampling); the model favors two sources.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 20% mistuning | ![200-h1-20pct-stimulus](sounds/A03/200-h1-20pct-stimulus.svg) | [200-h1-20pct-stimulus.flac](sounds/A03/200-h1-20pct-stimulus.flac) |
| Best fit, one source | ![200-h1-20pct-one-fit](sounds/A03/200-h1-20pct-one-fit.svg) | [200-h1-20pct-one-fit.flac](sounds/A03/200-h1-20pct-one-fit.flac) |
| Posterior draw 1, one source | ![200-h1-20pct-one-posterior-0](sounds/A03/200-h1-20pct-one-posterior-0.svg) | [200-h1-20pct-one-posterior-0.flac](sounds/A03/200-h1-20pct-one-posterior-0.flac) |
| Posterior draw 2, one source | ![200-h1-20pct-one-posterior-1](sounds/A03/200-h1-20pct-one-posterior-1.svg) | [200-h1-20pct-one-posterior-1.flac](sounds/A03/200-h1-20pct-one-posterior-1.flac) |
| Best fit, harmonic plus whistle | ![200-h1-20pct-two-fit](sounds/A03/200-h1-20pct-two-fit.svg) | [200-h1-20pct-two-fit.flac](sounds/A03/200-h1-20pct-two-fit.flac) |
| Best fit, harmonic plus whistle: the harmonic source alone | ![200-h1-20pct-two-fit-h0](sounds/A03/200-h1-20pct-two-fit-h0.svg) | [200-h1-20pct-two-fit-h0.flac](sounds/A03/200-h1-20pct-two-fit-h0.flac) |
| Best fit, harmonic plus whistle: the whistle alone | ![200-h1-20pct-two-fit-w0](sounds/A03/200-h1-20pct-two-fit-w0.svg) | [200-h1-20pct-two-fit-w0.flac](sounds/A03/200-h1-20pct-two-fit-w0.flac) |
| Posterior draw 1, harmonic plus whistle | ![200-h1-20pct-two-posterior-0](sounds/A03/200-h1-20pct-two-posterior-0.svg) | [200-h1-20pct-two-posterior-0.flac](sounds/A03/200-h1-20pct-two-posterior-0.flac) |
| Posterior draw 2, harmonic plus whistle | ![200-h1-20pct-two-posterior-1](sounds/A03/200-h1-20pct-two-posterior-1.svg) | [200-h1-20pct-two-posterior-1.flac](sounds/A03/200-h1-20pct-two-posterior-1.flac) |

#### Prior draws

Twelve scenes drawn from the prior of each hypothesis, seeds 0 to 11, none
chosen: f0 and whistle frequency uniform in ERB number from 3 to 33 (about
87 Hz to 8.7 kHz), levels uniform from 0 to 120 dB, the spectrum from its
GP prior, and the whistle onset uniform over the 0.5 s and its log duration from the paper's Student-t.
All could be rendered. The first three of each are given as sounds;
one source seed 0 was turned down 6.2 dB to fit full scale; harmonic plus whistle seed 0 was turned down 14.6 dB to fit full scale. Many draws are far louder or quieter than the stimulus,
because the level prior spans 0 to 120 dB.

One source:

![prior draws, one source](sounds/A03/prior-one-sheet.svg)

Harmonic plus whistle:

![prior draws, harmonic plus whistle](sounds/A03/prior-two-sheet.svg)

| Prior draw | One source | Harmonic plus whistle |
| --- | --- | --- |
| Seed 0 | [prior-one-0.flac](sounds/A03/prior-one-0.flac) | [prior-two-0.flac](sounds/A03/prior-two-0.flac) |
| Seed 1 | [prior-one-1.flac](sounds/A03/prior-one-1.flac) | [prior-two-1.flac](sounds/A03/prior-two-1.flac) |
| Seed 2 | [prior-one-2.flac](sounds/A03/prior-one-2.flac) | [prior-two-2.flac](sounds/A03/prior-two-2.flac) |

Made by `python tools/samples/constant_mistuned_samples.py A03` and
`tools/samples/listen_tables.py A03` for the tables; the files and a
manifest with each file's turn-down are in [`sounds/A03/`](sounds/A03/).

## What it says

Inferring the whistle's timing lowers the two-source evidence by about 10
log units (median over the 189 rows A02 and A03 share: −10.7 in H2's Laplace
estimate; a direct comparison of the two data folders). Every threshold
rises. 7 of 9 conditions are now within about 3 points of the paper's
model, counting 100 Hz harmonics 2 and 3, which become not measurable as in
the paper. Still off: 100 Hz harmonic 1 (15.0 against about 45) and
200 Hz harmonic 2 (13.5 against about 20).

## Reproduce

Not re-run on today's main.

```
python tools/bass/compare_mistuned_harmonic.py --f0 100 --harmonic 1 --cochleagram fft-calibrated \
    --whistle-timing inferred --percents 0 1 2 3 4 5 6 7 8 9 10 12 14 16 18 20 22 24 26 28 30 35 40 45 50
python tools/bass/mistuning_thresholds.py results/data/A03/f0-*.txt
```

Raw outputs: [`data/A03/`](data/A03/).

## Open

- 100 Hz harmonic 1 and 200 Hz harmonic 2 (taken up in A04 to A06).

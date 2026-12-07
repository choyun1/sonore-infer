# A01. Mistuned harmonic with a gammatone cochleagram

<!-- nav: Gammatone cochleagram -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** done (2026-10-05). **Paper target:** Fig. 7D (right), stimuli
and analysis of App. C.6. **Code:** PRs [#8](https://github.com/choyun1/sonore-infer/pull/8) (priors, evidence)
and [#9](https://github.com/choyun1/sonore-infer/pull/9) (thresholds), first on main at `ce484ce`.

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).


Does a re-implementation built only from the paper show a mistuned-harmonic
effect, and at what [thresholds](README.md#threshold)?

## Setup

- Stimuli as App. C.6: f0 100, 200 and 400 Hz; harmonic 1, 2 or 3 mistuned;
  60 dB components, 400 ms.
- Two hypotheses: one harmonic source (H1), or a harmonic source plus one
  whistle (H2). Fitted by 300 Adam steps from the paper's two starting points.
- Cochleagram: 64 true half-ERB gammatone channels, 20–9423 Hz, 20 dB floor.
- Priors from the paper; GP hyperparameters fixed at the medians of
  Table A.2. Whistle timing given (equal to the stimulus's).
- Evidence by [Laplace](README.md#laplace) and by [importance sampling](README.md#importance-sampling) from it (128 samples).
- Mistuning: the paper's 7 levels (0–50%), plus a 1% grid inside each crossing.

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- The gammatone cochleagram (§1.7), not the FFT cochleagram.
- Frequency and level constant over the sound (no trajectories).
- The harmonic source's and the whistle's onset and duration given (the stimulus's), not inferred.
- The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz.
- The structure prior without the $n!$ labelings (added 2026-10-11): two sources' [log odds](README.md#log-odds) against one are 0.69 lower than they would be now.

Everything else as the default.

## Results

Thresholds, % of f0 (`data/A01/thresholds.txt`). 1 row left out ([unreliable](README.md#unreliable)
[evidence](README.md#evidence) estimate).

| f0 (Hz) | Harmonic | Paper's model (by eye) | Ours, Laplace | Ours, importance sampling | Levels used |
| --- | --- | --- | --- | --- | --- |
| 100 | 1 | about 45 | 6.7 | 6.6 | 11 |
| 100 | 2 | n.m. | 10.1 | 10.1 | 16 |
| 100 | 3 | n.m. | 15.4 | 15.3 | 16 |
| 200 | 1 | about 10 | 3.5 | 3.5 | 11 |
| 200 | 2 | about 20 | 7.4 | 7.3 | 11 |
| 200 | 3 | about 21 | 11.1 | 10.9 | 16 |
| 400 | 1 | about 5 | 2.5 | 2.5 | 10 |
| 400 | 2 | about 10 | 5.1 | 4.9 | 15 |
| 400 | 3 | about 13 | 7.1 | 6.8 | 11 |

## Plots

![A01-gammatone-baseline](plots/A01-gammatone-baseline.svg)

*Posterior probability of two sources against mistuning, per condition, from the kept rows in [`data/A01/`](data/A01/) (Laplace estimate). The solid green line is our threshold (Eqn 2); the dashed line is the paper's model, read by eye. Left-out rows are not plotted.*

## Listen

Sounds and cochleagrams as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V7). Each picture is the gammatone cochleagram (64 gammatone filters from 20 to 9423 Hz, their output pooled in 25 ms windows every 10 ms), the one this experiment used, colored from dark
purple at the 20 dB floor (invisible to the model) to yellow at 80 dB
(20 dB above a 60 dB component), the same on every picture. Every sound is a
16-bit FLAC file (lossless) at 20 kHz at one fixed gain for all files, so
loudness differences are the model's level differences. On the project
website each link has a player.

The stimuli are those of [A05](A05-full-model.md)'s Listen section: f0
200 Hz with harmonic 1 mistuned by 0, 8 and 20% of f0, so the five
mistuned-harmonic pages can be compared on the same sounds. This
experiment's threshold there is 3.5% (Laplace; A05's is
8.2%). The hypotheses are this page's: **one source** (a harmonic tone with
12 harmonics, one f0 and one level for the whole sound) and **harmonic plus
whistle** (the same tone plus a whistle, a sinusoid with one frequency and
one level), with the whistle's timing given (the stimulus's). Each is fitted
exactly as on this page (300 Adam steps, the two starts for harmonic plus
whistle, [seed](README.md#seed) 0) with `tools/bass/compare_mistuned_harmonic.py`'s model,
and the log odds below reproduce `data/A01/coarse/f0-200_h1.txt` to the printed digit at 0 and 20% (A01 did not run 8% at this condition).

- **Best fit**: the scene at the posterior mode, rendered; for harmonic plus
  whistle, each source alone too. These sources hold their frequency and
  level for the whole sound, unlike A05's.
- **Posterior draws**: two of the importance-sampling evidence's 128 draws
  (from the Laplace Gaussian at the mode), picked with probability
  proportional to their weights. The weights' effective sample size (1 /
  Σ w², how many equally weighted draws they are worth) was
  24 to 120 of 128 for one source and
  9.3 to 63.0 for harmonic plus whistle.
- **Prior draws** (at the end): scenes from the prior of each hypothesis.

#### 200 Hz, harmonic 1 mistuned by 0% (in tune)

Log posterior odds of two sources over one: −8.1 (Laplace), −8.5 (importance sampling); the model favors one source.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 0% mistuning | ![200-h1-0pct-stimulus](sounds/A01/200-h1-0pct-stimulus.svg) | [200-h1-0pct-stimulus.flac](sounds/A01/200-h1-0pct-stimulus.flac) |
| Best fit, one source | ![200-h1-0pct-one-fit](sounds/A01/200-h1-0pct-one-fit.svg) | [200-h1-0pct-one-fit.flac](sounds/A01/200-h1-0pct-one-fit.flac) |
| Posterior draw 1, one source | ![200-h1-0pct-one-posterior-0](sounds/A01/200-h1-0pct-one-posterior-0.svg) | [200-h1-0pct-one-posterior-0.flac](sounds/A01/200-h1-0pct-one-posterior-0.flac) |
| Posterior draw 2, one source | ![200-h1-0pct-one-posterior-1](sounds/A01/200-h1-0pct-one-posterior-1.svg) | [200-h1-0pct-one-posterior-1.flac](sounds/A01/200-h1-0pct-one-posterior-1.flac) |
| Best fit, harmonic plus whistle | ![200-h1-0pct-two-fit](sounds/A01/200-h1-0pct-two-fit.svg) | [200-h1-0pct-two-fit.flac](sounds/A01/200-h1-0pct-two-fit.flac) |
| Best fit, harmonic plus whistle: the harmonic source alone | ![200-h1-0pct-two-fit-h0](sounds/A01/200-h1-0pct-two-fit-h0.svg) | [200-h1-0pct-two-fit-h0.flac](sounds/A01/200-h1-0pct-two-fit-h0.flac) |
| Best fit, harmonic plus whistle: the whistle alone | ![200-h1-0pct-two-fit-w0](sounds/A01/200-h1-0pct-two-fit-w0.svg) | [200-h1-0pct-two-fit-w0.flac](sounds/A01/200-h1-0pct-two-fit-w0.flac) |
| Posterior draw 1, harmonic plus whistle | ![200-h1-0pct-two-posterior-0](sounds/A01/200-h1-0pct-two-posterior-0.svg) | [200-h1-0pct-two-posterior-0.flac](sounds/A01/200-h1-0pct-two-posterior-0.flac) |
| Posterior draw 2, harmonic plus whistle | ![200-h1-0pct-two-posterior-1](sounds/A01/200-h1-0pct-two-posterior-1.svg) | [200-h1-0pct-two-posterior-1.flac](sounds/A01/200-h1-0pct-two-posterior-1.flac) |

#### 200 Hz, harmonic 1 mistuned by 8% of f0

Log posterior odds of two sources over one: 60.4 (Laplace), 60.8 (importance sampling); the model favors two sources.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 8% mistuning | ![200-h1-8pct-stimulus](sounds/A01/200-h1-8pct-stimulus.svg) | [200-h1-8pct-stimulus.flac](sounds/A01/200-h1-8pct-stimulus.flac) |
| Best fit, one source | ![200-h1-8pct-one-fit](sounds/A01/200-h1-8pct-one-fit.svg) | [200-h1-8pct-one-fit.flac](sounds/A01/200-h1-8pct-one-fit.flac) |
| Posterior draw 1, one source | ![200-h1-8pct-one-posterior-0](sounds/A01/200-h1-8pct-one-posterior-0.svg) | [200-h1-8pct-one-posterior-0.flac](sounds/A01/200-h1-8pct-one-posterior-0.flac) |
| Posterior draw 2, one source | ![200-h1-8pct-one-posterior-1](sounds/A01/200-h1-8pct-one-posterior-1.svg) | [200-h1-8pct-one-posterior-1.flac](sounds/A01/200-h1-8pct-one-posterior-1.flac) |
| Best fit, harmonic plus whistle | ![200-h1-8pct-two-fit](sounds/A01/200-h1-8pct-two-fit.svg) | [200-h1-8pct-two-fit.flac](sounds/A01/200-h1-8pct-two-fit.flac) |
| Best fit, harmonic plus whistle: the harmonic source alone | ![200-h1-8pct-two-fit-h0](sounds/A01/200-h1-8pct-two-fit-h0.svg) | [200-h1-8pct-two-fit-h0.flac](sounds/A01/200-h1-8pct-two-fit-h0.flac) |
| Best fit, harmonic plus whistle: the whistle alone | ![200-h1-8pct-two-fit-w0](sounds/A01/200-h1-8pct-two-fit-w0.svg) | [200-h1-8pct-two-fit-w0.flac](sounds/A01/200-h1-8pct-two-fit-w0.flac) |
| Posterior draw 1, harmonic plus whistle | ![200-h1-8pct-two-posterior-0](sounds/A01/200-h1-8pct-two-posterior-0.svg) | [200-h1-8pct-two-posterior-0.flac](sounds/A01/200-h1-8pct-two-posterior-0.flac) |
| Posterior draw 2, harmonic plus whistle | ![200-h1-8pct-two-posterior-1](sounds/A01/200-h1-8pct-two-posterior-1.svg) | [200-h1-8pct-two-posterior-1.flac](sounds/A01/200-h1-8pct-two-posterior-1.flac) |

#### 200 Hz, harmonic 1 mistuned by 20% of f0

Log posterior odds of two sources over one: 382.4 (Laplace), 382.6 (importance sampling); the model favors two sources.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 20% mistuning | ![200-h1-20pct-stimulus](sounds/A01/200-h1-20pct-stimulus.svg) | [200-h1-20pct-stimulus.flac](sounds/A01/200-h1-20pct-stimulus.flac) |
| Best fit, one source | ![200-h1-20pct-one-fit](sounds/A01/200-h1-20pct-one-fit.svg) | [200-h1-20pct-one-fit.flac](sounds/A01/200-h1-20pct-one-fit.flac) |
| Posterior draw 1, one source | ![200-h1-20pct-one-posterior-0](sounds/A01/200-h1-20pct-one-posterior-0.svg) | [200-h1-20pct-one-posterior-0.flac](sounds/A01/200-h1-20pct-one-posterior-0.flac) |
| Posterior draw 2, one source | ![200-h1-20pct-one-posterior-1](sounds/A01/200-h1-20pct-one-posterior-1.svg) | [200-h1-20pct-one-posterior-1.flac](sounds/A01/200-h1-20pct-one-posterior-1.flac) |
| Best fit, harmonic plus whistle | ![200-h1-20pct-two-fit](sounds/A01/200-h1-20pct-two-fit.svg) | [200-h1-20pct-two-fit.flac](sounds/A01/200-h1-20pct-two-fit.flac) |
| Best fit, harmonic plus whistle: the harmonic source alone | ![200-h1-20pct-two-fit-h0](sounds/A01/200-h1-20pct-two-fit-h0.svg) | [200-h1-20pct-two-fit-h0.flac](sounds/A01/200-h1-20pct-two-fit-h0.flac) |
| Best fit, harmonic plus whistle: the whistle alone | ![200-h1-20pct-two-fit-w0](sounds/A01/200-h1-20pct-two-fit-w0.svg) | [200-h1-20pct-two-fit-w0.flac](sounds/A01/200-h1-20pct-two-fit-w0.flac) |
| Posterior draw 1, harmonic plus whistle | ![200-h1-20pct-two-posterior-0](sounds/A01/200-h1-20pct-two-posterior-0.svg) | [200-h1-20pct-two-posterior-0.flac](sounds/A01/200-h1-20pct-two-posterior-0.flac) |
| Posterior draw 2, harmonic plus whistle | ![200-h1-20pct-two-posterior-1](sounds/A01/200-h1-20pct-two-posterior-1.svg) | [200-h1-20pct-two-posterior-1.flac](sounds/A01/200-h1-20pct-two-posterior-1.flac) |

#### Prior draws

Twelve scenes drawn from the prior of each hypothesis, seeds 0 to 11, none
chosen: f0 and whistle frequency uniform in ERB number from 3 to 33 (about
87 Hz to 8.7 kHz), levels uniform from 0 to 120 dB, the spectrum from its
GP prior.
All could be rendered. The first three of each are given as sounds;
one source seed 0 was turned down 6.2 dB to fit full scale; harmonic plus whistle seed 0 was turned down 14.6 dB to fit full scale. Many draws are far louder or quieter than the stimulus,
because the level prior spans 0 to 120 dB.

One source:

![prior draws, one source](sounds/A01/prior-one-sheet.svg)

Harmonic plus whistle:

![prior draws, harmonic plus whistle](sounds/A01/prior-two-sheet.svg)

| Prior draw | One source | Harmonic plus whistle |
| --- | --- | --- |
| Seed 0 | [prior-one-0.flac](sounds/A01/prior-one-0.flac) | [prior-two-0.flac](sounds/A01/prior-two-0.flac) |
| Seed 1 | [prior-one-1.flac](sounds/A01/prior-one-1.flac) | [prior-two-1.flac](sounds/A01/prior-two-1.flac) |
| Seed 2 | [prior-one-2.flac](sounds/A01/prior-one-2.flac) | [prior-two-2.flac](sounds/A01/prior-two-2.flac) |

Made by `python tools/samples/constant_mistuned_samples.py A01` and
`tools/samples/listen_tables.py A01` for the tables; the files and a
manifest with each file's turn-down are in [`sounds/A01/`](sounds/A01/).

## What it says

There is a mistuned-harmonic effect, with thresholds that rise with harmonic
number and fall with f0, but they are well below the paper's model
everywhere, and still above listeners (about 1–5%, Fig. 7D left, by eye).
Where the paper's model cannot measure a threshold (100 Hz, harmonics 2 and
3), ours can. A02 to A05 trace the gap.

## Reproduce

On today's main the gammatone cochleagram is no longer the default; select
it with `--cochleagram gammatone`. Not re-run on today's main.

```
python tools/bass/compare_mistuned_harmonic.py --f0 200 --harmonic 3 --cochleagram gammatone > f0-200_h3.txt
python tools/bass/compare_mistuned_harmonic.py --f0 200 --harmonic 3 --cochleagram gammatone \
    --percents 11 12 13 14 15 16 17 18 19 > f0-200_h3_fine.txt
python tools/bass/mistuning_thresholds.py results/data/A01/coarse/f0-*.txt results/data/A01/fine/f0-*.txt
```

Raw outputs: [`data/A01/coarse/`](data/A01//coarse) (7 levels) and
[`data/A01/fine/`](data/A01//fine) (the 1% grids).

## Open

- Importance sampling's effective sample size for H2 ranges from 5 to 112 of 128, so the importance estimate sometimes rests on few samples. The two estimates still agree closely.

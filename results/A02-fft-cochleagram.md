# A02. BASS's FFT cochleagram

<!-- nav: FFT cochleagram -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** done (2026-10-05). **Paper target:** Fig. 7D (right).
**Code:** PR [#11](https://github.com/choyun1/sonore-infer/pull/11), first on main at `40f7da4`.

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).


A01's [thresholds](README.md#threshold) were far below the paper's model. Does the cochleagram
explain it? BASS computes its cochleagram with an FFT approximation (Ellis,
2009): a 25 ms spectrogram pooled into gammatone-shaped channels, rather
than a gammatone filterbank.

## Setup

As A01, with one change: the FFT cochleagram, calibrated per channel (the
calibration is removed in A04). Mistuning on a 22-level grid (0–10% in 1%
steps, then 12–20 in 2s, then 25–50 in 5s).

Measured effect on channel width (`data/A02/bandwidths.txt`, from
`tools/measurements/channel_bandwidths.py`): below about 600 Hz the FFT channels are
2.1–3.6 times wider than true half-ERB channels (64.4 Hz against 18.0 Hz
at 104 Hz; 72.1 Hz against 34.0 Hz at 401 Hz).

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- The FFT cochleagram with each channel calibrated (`bass_gain=False`), not BASS's gain.
- Frequency and level constant over the sound (no trajectories).
- The harmonic source's and the whistle's onset and duration given (the stimulus's), not inferred.
- The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz.
- The structure prior without the $n!$ labelings (added 2026-10-11): two sources' [log odds](README.md#log-odds) against one are 0.69 lower than they would be now.

Everything else as the default.

## Results

Thresholds, % of f0 (`data/A02/thresholds.txt`). 1 row left out.

| f0 (Hz) | Harmonic | Paper's model (by eye) | A01 | A02, Laplace | A02, importance sampling |
| --- | --- | --- | --- | --- | --- |
| 100 | 1 | about 45 | 6.7 | 12.2 | 12.0 |
| 100 | 2 | n.m. | 10.1 | 39.5 | 39.6 |
| 100 | 3 | n.m. | 15.4 | 41.6 | 42.8 |
| 200 | 1 | about 10 | 3.5 | 5.6 | 5.5 |
| 200 | 2 | about 20 | 7.4 | 11.1 | 11.1 |
| 200 | 3 | about 21 | 11.1 | 17.8 | 17.3 |
| 400 | 1 | about 5 | 2.5 | 2.6 | 2.5 |
| 400 | 2 | about 10 | 5.1 | 6.5 | 6.2 |
| 400 | 3 | about 13 | 7.1 | 9.5 | 9.1 |

## Plots

![A02-fft-cochleagram](plots/A02-fft-cochleagram.svg)

*Posterior probability of two sources against mistuning, per condition, from the kept rows in [`data/A02/`](data/A02/) (Laplace estimate). The solid green line is our threshold (Eqn 2); the dashed line is the paper's model, read by eye. Left-out rows are not plotted.*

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
experiment's threshold there is 5.6% ([Laplace](README.md#laplace); A05's is
8.2%). The hypotheses are this page's: **one source** (a harmonic tone with
12 harmonics, one f0 and one level for the whole sound) and **harmonic plus
whistle** (the same tone plus a whistle, a sinusoid with one frequency and
one level), with the whistle's timing given (the stimulus's). Each is fitted
exactly as on this page (300 Adam steps, the two starts for harmonic plus
whistle, [seed](README.md#seed) 0) with `tools/bass/compare_mistuned_harmonic.py`'s model,
and the log odds below reproduce `data/A02/` to the printed digit.

- **Best fit**: the scene at the posterior mode, rendered; for harmonic plus
  whistle, each source alone too. These sources hold their frequency and
  level for the whole sound, unlike A05's.
- **Posterior draws**: two of the importance-sampling [evidence](README.md#evidence)'s 128 draws
  (from the Laplace Gaussian at the mode), picked with probability
  proportional to their weights. The weights' effective sample size (1 /
  Σ w², how many equally weighted draws they are worth) was
  115 to 119 of 128 for one source and
  6.5 to 36.3 for harmonic plus whistle, so at 0% both harmonic plus whistle picks are the same draw.
- **Prior draws** (at the end): scenes from the prior of each hypothesis.

#### 200 Hz, harmonic 1 mistuned by 0% (in tune)

Log posterior odds of two sources over one: −8.4 (Laplace), −8.8 ([importance sampling](README.md#importance-sampling)); the model favors one source.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 0% mistuning | ![200-h1-0pct-stimulus](sounds/A02/200-h1-0pct-stimulus.svg) | [200-h1-0pct-stimulus.flac](sounds/A02/200-h1-0pct-stimulus.flac) |
| Best fit, one source | ![200-h1-0pct-one-fit](sounds/A02/200-h1-0pct-one-fit.svg) | [200-h1-0pct-one-fit.flac](sounds/A02/200-h1-0pct-one-fit.flac) |
| Posterior draw 1, one source | ![200-h1-0pct-one-posterior-0](sounds/A02/200-h1-0pct-one-posterior-0.svg) | [200-h1-0pct-one-posterior-0.flac](sounds/A02/200-h1-0pct-one-posterior-0.flac) |
| Posterior draw 2, one source | ![200-h1-0pct-one-posterior-1](sounds/A02/200-h1-0pct-one-posterior-1.svg) | [200-h1-0pct-one-posterior-1.flac](sounds/A02/200-h1-0pct-one-posterior-1.flac) |
| Best fit, harmonic plus whistle | ![200-h1-0pct-two-fit](sounds/A02/200-h1-0pct-two-fit.svg) | [200-h1-0pct-two-fit.flac](sounds/A02/200-h1-0pct-two-fit.flac) |
| Best fit, harmonic plus whistle: the harmonic source alone | ![200-h1-0pct-two-fit-h0](sounds/A02/200-h1-0pct-two-fit-h0.svg) | [200-h1-0pct-two-fit-h0.flac](sounds/A02/200-h1-0pct-two-fit-h0.flac) |
| Best fit, harmonic plus whistle: the whistle alone | ![200-h1-0pct-two-fit-w0](sounds/A02/200-h1-0pct-two-fit-w0.svg) | [200-h1-0pct-two-fit-w0.flac](sounds/A02/200-h1-0pct-two-fit-w0.flac) |
| Posterior draw 1, harmonic plus whistle | ![200-h1-0pct-two-posterior-0](sounds/A02/200-h1-0pct-two-posterior-0.svg) | [200-h1-0pct-two-posterior-0.flac](sounds/A02/200-h1-0pct-two-posterior-0.flac) |
| Posterior draw 2, harmonic plus whistle | ![200-h1-0pct-two-posterior-1](sounds/A02/200-h1-0pct-two-posterior-1.svg) | [200-h1-0pct-two-posterior-1.flac](sounds/A02/200-h1-0pct-two-posterior-1.flac) |

#### 200 Hz, harmonic 1 mistuned by 8% of f0

Log posterior odds of two sources over one: 18.5 (Laplace), 19.4 (importance sampling); the model favors two sources.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 8% mistuning | ![200-h1-8pct-stimulus](sounds/A02/200-h1-8pct-stimulus.svg) | [200-h1-8pct-stimulus.flac](sounds/A02/200-h1-8pct-stimulus.flac) |
| Best fit, one source | ![200-h1-8pct-one-fit](sounds/A02/200-h1-8pct-one-fit.svg) | [200-h1-8pct-one-fit.flac](sounds/A02/200-h1-8pct-one-fit.flac) |
| Posterior draw 1, one source | ![200-h1-8pct-one-posterior-0](sounds/A02/200-h1-8pct-one-posterior-0.svg) | [200-h1-8pct-one-posterior-0.flac](sounds/A02/200-h1-8pct-one-posterior-0.flac) |
| Posterior draw 2, one source | ![200-h1-8pct-one-posterior-1](sounds/A02/200-h1-8pct-one-posterior-1.svg) | [200-h1-8pct-one-posterior-1.flac](sounds/A02/200-h1-8pct-one-posterior-1.flac) |
| Best fit, harmonic plus whistle | ![200-h1-8pct-two-fit](sounds/A02/200-h1-8pct-two-fit.svg) | [200-h1-8pct-two-fit.flac](sounds/A02/200-h1-8pct-two-fit.flac) |
| Best fit, harmonic plus whistle: the harmonic source alone | ![200-h1-8pct-two-fit-h0](sounds/A02/200-h1-8pct-two-fit-h0.svg) | [200-h1-8pct-two-fit-h0.flac](sounds/A02/200-h1-8pct-two-fit-h0.flac) |
| Best fit, harmonic plus whistle: the whistle alone | ![200-h1-8pct-two-fit-w0](sounds/A02/200-h1-8pct-two-fit-w0.svg) | [200-h1-8pct-two-fit-w0.flac](sounds/A02/200-h1-8pct-two-fit-w0.flac) |
| Posterior draw 1, harmonic plus whistle | ![200-h1-8pct-two-posterior-0](sounds/A02/200-h1-8pct-two-posterior-0.svg) | [200-h1-8pct-two-posterior-0.flac](sounds/A02/200-h1-8pct-two-posterior-0.flac) |
| Posterior draw 2, harmonic plus whistle | ![200-h1-8pct-two-posterior-1](sounds/A02/200-h1-8pct-two-posterior-1.svg) | [200-h1-8pct-two-posterior-1.flac](sounds/A02/200-h1-8pct-two-posterior-1.flac) |

#### 200 Hz, harmonic 1 mistuned by 20% of f0

Log posterior odds of two sources over one: 157.2 (Laplace), 158.1 (importance sampling); the model favors two sources.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 20% mistuning | ![200-h1-20pct-stimulus](sounds/A02/200-h1-20pct-stimulus.svg) | [200-h1-20pct-stimulus.flac](sounds/A02/200-h1-20pct-stimulus.flac) |
| Best fit, one source | ![200-h1-20pct-one-fit](sounds/A02/200-h1-20pct-one-fit.svg) | [200-h1-20pct-one-fit.flac](sounds/A02/200-h1-20pct-one-fit.flac) |
| Posterior draw 1, one source | ![200-h1-20pct-one-posterior-0](sounds/A02/200-h1-20pct-one-posterior-0.svg) | [200-h1-20pct-one-posterior-0.flac](sounds/A02/200-h1-20pct-one-posterior-0.flac) |
| Posterior draw 2, one source | ![200-h1-20pct-one-posterior-1](sounds/A02/200-h1-20pct-one-posterior-1.svg) | [200-h1-20pct-one-posterior-1.flac](sounds/A02/200-h1-20pct-one-posterior-1.flac) |
| Best fit, harmonic plus whistle | ![200-h1-20pct-two-fit](sounds/A02/200-h1-20pct-two-fit.svg) | [200-h1-20pct-two-fit.flac](sounds/A02/200-h1-20pct-two-fit.flac) |
| Best fit, harmonic plus whistle: the harmonic source alone | ![200-h1-20pct-two-fit-h0](sounds/A02/200-h1-20pct-two-fit-h0.svg) | [200-h1-20pct-two-fit-h0.flac](sounds/A02/200-h1-20pct-two-fit-h0.flac) |
| Best fit, harmonic plus whistle: the whistle alone | ![200-h1-20pct-two-fit-w0](sounds/A02/200-h1-20pct-two-fit-w0.svg) | [200-h1-20pct-two-fit-w0.flac](sounds/A02/200-h1-20pct-two-fit-w0.flac) |
| Posterior draw 1, harmonic plus whistle | ![200-h1-20pct-two-posterior-0](sounds/A02/200-h1-20pct-two-posterior-0.svg) | [200-h1-20pct-two-posterior-0.flac](sounds/A02/200-h1-20pct-two-posterior-0.flac) |
| Posterior draw 2, harmonic plus whistle | ![200-h1-20pct-two-posterior-1](sounds/A02/200-h1-20pct-two-posterior-1.svg) | [200-h1-20pct-two-posterior-1.flac](sounds/A02/200-h1-20pct-two-posterior-1.flac) |

#### Prior draws

Twelve scenes drawn from the prior of each hypothesis, seeds 0 to 11, none
chosen: f0 and whistle frequency uniform in ERB number from 3 to 33 (about
87 Hz to 8.7 kHz), levels uniform from 0 to 120 dB, the spectrum from its
GP prior.
All could be rendered. The first three of each are given as sounds;
one source seed 0 was turned down 6.2 dB to fit full scale; harmonic plus whistle seed 0 was turned down 14.6 dB to fit full scale. Many draws are far louder or quieter than the stimulus,
because the level prior spans 0 to 120 dB.

One source:

![prior draws, one source](sounds/A02/prior-one-sheet.svg)

Harmonic plus whistle:

![prior draws, harmonic plus whistle](sounds/A02/prior-two-sheet.svg)

| Prior draw | One source | Harmonic plus whistle |
| --- | --- | --- |
| Seed 0 | [prior-one-0.flac](sounds/A02/prior-one-0.flac) | [prior-two-0.flac](sounds/A02/prior-two-0.flac) |
| Seed 1 | [prior-one-1.flac](sounds/A02/prior-one-1.flac) | [prior-two-1.flac](sounds/A02/prior-two-1.flac) |
| Seed 2 | [prior-one-2.flac](sounds/A02/prior-one-2.flac) | [prior-two-2.flac](sounds/A02/prior-two-2.flac) |

Made by `python tools/samples/constant_mistuned_samples.py A02` and
`tools/samples/listen_tables.py A02` for the tables; the files and a
manifest with each file's turn-down are in [`sounds/A02/`](sounds/A02/).

## What it says

The wider low-frequency channels move every threshold up, most at 100 Hz,
where harmonics 2 and 3 come close to the paper's "not measurable". The
reading of Eqn 2 and the component phases were also checked at this stage
and ruled out as causes (a plain 50% crossing agrees within 0.4%; the
paper's coarser 7-level grid gives the same thresholds within 2% of f0).
Those two checks are recorded in the PR, not in committed outputs here.

## Reproduce

On today's main, `--cochleagram fft-calibrated` selects this cochleagram
(`fft` now means A04's uncalibrated version). Not re-run on today's main.

```
python tools/bass/compare_mistuned_harmonic.py --f0 100 --harmonic 1 --cochleagram fft-calibrated \
    --percents 0 1 2 3 4 5 6 7 8 9 10 12 14 16 18 20 25 30 35 40 45 50
python tools/bass/mistuning_thresholds.py results/data/A02/f0-*.txt
```

Raw outputs: [`data/A02/`](data/A02/). The first run of 400 Hz harmonic 2
stopped at 7% with an error (its traceback is kept in
`f0-400_h2.txt`); `f0-400_h2_rest.txt` is the rerun of the remaining
levels.

## Open

- 100 Hz harmonic 1 is still far below the paper (12.2 against about 45).

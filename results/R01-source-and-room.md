# R01. Source and room (RT60) from one reverberant sound

<!-- nav: Source and room -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** done (2026-10-11). The building blocks, the inference
(step 5) and experiment (a) are merged. Experiment (b), atypical rooms,
is [R02](R02-atypical-rooms.md).

**Paper target:** none in Cusimano et al. (2024), which has no room model;
its §4.3 names reverberation as one of the aspects of sound generation a
model of scenes should include, citing Traer & McDermott (2016). A
comparison with Traer & McDermott's listeners is optional and, if done, will
be labeled a comparison, not a validation. Design:
[source and room](../docs/design/source-reverb.md) (decisions R1–R8, accepted by Cho
2026-10-10).

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).


One source plays in one room. From the single sound that results, can the
model infer the source's spectrotemporal statistics and the room's RT60?
This page is
experiment (a), recovery, from the design (decision R7): sounds the model could have
made, 10 [seeds](README.md#seed) × RT60 in {0.2, 0.4, 0.8} s × three source settings. Success
is the truth falling in the 90% posterior interval in about 90% of runs,
per parameter. Experiment (b) is [R02](R02-atypical-rooms.md).

## Steps

| Step | What | Result | Evidence |
| --- | --- | --- | --- |
| 1 | Source prior (`SpectrogramPrior`), matching sonore's `gaussian_spectrogram` | Whitening sonore's drawn levels gives back its standard normals (to 1e-9, 3 seeds) | PR [#18](https://github.com/choyun1/sonore-infer/pull/18), tests |
| 2 | Room's expected band energy (`RoomGain`) | Mean of 64 rendered noise bursts within 0.1 dB of the model on average (after the fix found in step 3); a single draw is off by −0.7 to −1.6 dB on average, sd 2.8–4.2 dB | PR [#19](https://github.com/choyun1/sonore-infer/pull/19); `data/R01/room_gain_error.txt` (`tools/source_room/room_gain_error.py`) |
| 3 | Block-power likelihood (`BlockPower`) | One render against the model at RT60 0.4 s, DRR 10 dB, all cells: bias −1.3 dB, sd 3.6 dB (the likelihood uses these) | PR [#21](https://github.com/choyun1/sonore-infer/pull/21); `data/R01/block_power_error.txt` (`tools/source_room/block_power_error.py`) |
| 3 | Likelihood slices through the truth, one sound (RT60 0.4 s, DRR 10 dB) | At floors 60 and 40 dB every slice peaks at the truth; at a 20 dB floor (BASS's) RT60 is nearly flat (0.1 s costs 1.3 nats) | `data/R01/likelihood_slices.txt` (`tools/source_room/likelihood_slices.py`) |
| 4 | RT60 prior from Traer & McDermott's survey (270 IRs, run by Cho) | Gamma, shape 1.97, scale 0.220 s (median 0.362 s), better than a lognormal by 18 AIC; typical DRR 9.9 dB | PR [#22](https://github.com/choyun1/sonore-infer/pull/22); constants in `src/sonore_infer/room.py` (`tools/source_room/rt60_prior_fit.py`) |
| 4 | Band RT60s of the 270 survey IRs against sonore's regression (relative to synth_ir rooms) | Median within 0.94–1.06 from 200 Hz to 5 kHz; 1.13–1.21 at 82–158 Hz and 1.14–1.17 at 5.7–7.1 kHz; outdoor rooms deviate most. Matters only for real rooms, not for experiments (a) and (b), whose sounds use synth_ir | Cho's rerun; step record row 18 in the project files (`source-reverb/evaluation.md`) |
| 5 | Inference over RT60 and the source's statistics (`sourceroom.infer`) | Exact Hessian, 3–5 s per RT60 point. The posterior is far narrower than the design's RT60 grid (on one test sound RT60 sd about 1.5%, against 24% between grid points), so the grid is refined around the peak, and the source settings are integrated in closed form plus Laplace. This departs from decision R5. Tests: Hessian and Laplace match autograd and `log_evidence` | PR [#26](https://github.com/choyun1/sonore-infer/pull/26) (merged); `tests/test_sourceroom.py` |
| 5 | Fit fix: the loud setting's 10 sounds returned the prior unchanged on the first run (the fit started so far below the sound's level that the likelihood was flat); fits now start at the sound's overall level, and those 10 were rerun | Two of 180 inferences left out (degenerate interval) | PR [#35](https://github.com/choyun1/sonore-infer/pull/35) (`e3c7fb7`) |

The survey files are not redistributed; the prior fit runs where they are
downloaded, so its raw output is not here.

## Model

The source-and-room model of [methods.md §5](../docs/methods.md#5-the-source-and-room-model), which lists every quantity, its distribution and a dependency diagram. It shares nothing with the default model of §1 to §4 except the ERB scale. No options.

## Likelihood slice

![R01-likelihood-slice](plots/R01-likelihood-slice.svg)

*Likelihood of one rendered sound (RT60 0.4 s, DRR 10 dB) as the model's RT60 varies, everything else at the truth; σ = 3.6 dB. From [`data/R01/likelihood_slices.txt`](data/R01/likelihood_slices.txt). Values below −60 are drawn at the bottom edge.*

## Experiment (a): recovery

Run by `tools/source_room/recovery.py`: 10 seeds × RT60 {0.2, 0.4, 0.8} s × three
source settings (sonore's defaults, and two corners inside the prior box:
fine and slow with a small sd, coarse and fast with a large one), each
400 ms, at a 60 dB floor, and inferred at the measured likelihood sigma
(3.6 dB) and twice it: 90 sounds, 180 inferences, median 305 s each. Two
inferences had a degenerate interval and are left out
(`data/R01/recovery_summary.txt`).

Share of runs whose 90% interval contains the truth, all settings pooled:

| Sigma | RT60 | Band correlation | Time correlation | Level sd |
| --- | --- | --- | --- | --- |
| 3.6 dB (measured) | 66% | 78% | 74% | 78% |
| 7.2 dB (twice) | 90% | 86% | 56% | 79% |

Per setting and RT60 (9 or 10 runs each), the median of posterior median
over truth for RT60 is 0.98 to 1.03, and the 90% interval's width (95% over
5% quantile) is 1.02 to 1.08 at 3.6 dB and 1.04 to 1.18 at 7.2 dB.

## Plots

![R01-interval-coverage](plots/R01-interval-coverage.svg)

*Share of runs whose 90% posterior interval contains the truth, per source setting and true RT60 (s), 9 or 10 runs each, from [`data/R01/recovery_summary.txt`](data/R01/recovery_summary.txt). The dotted line is the nominal 90%.*

## Listen

Sounds and pictures as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V7). This model does not use a cochleagram: its
likelihood compares band energy (`BlockPower`: 39 bands from 20 to
4000 Hz, 10 ms blocks, 1.2 s), so each picture is that band energy, in dB
of sonore's level units, colored from dark purple at −10 dB to yellow at
55 dB, the same on every picture. The three stimuli peak at 39 to 50 dB,
so the scale reaches the model's floor (band energy more than 60 dB below
the sound's peak counts as the floor). Every sound is a 16-bit FLAC file (lossless) at
20 kHz at one fixed gain for all files (an amplitude of 200 in sonore's
units is full scale), so loudness differences are the model's level
differences. On the project website each link has a player.

R01 compares no hypotheses. From one sound it infers the room's RT60 and
the source's statistics: the band correlation length (in ERB), the time
correlation length (in ms) and the sd of the source's cell levels (in dB),
together called theta. The stimuli are the first recovery sound (seed 0)
at each true RT60 (0.2, 0.4 and 0.8 s), with sonore's default source
statistics (band correlation 8.78 ERB, time correlation 154 ms, sd
14.1 dB), each inferred exactly as on this page (likelihood SD 3.6 dB,
60 dB floor). For each:

- **Best fit**: the source's cell levels at the posterior mode, at the RT60
  point with the most posterior mass, rendered on a new noise carrier in a
  new room of that RT60. **The source alone (dry)** is the same cell
  levels without the room, so you can hear what the model thinks the room
  added.
- **Posterior draws**: two scenes, each an RT60 point picked with
  probability proportional to its posterior mass, with cell levels drawn
  from the [Laplace](README.md#laplace) Gaussian at that point (the proposal of this page's
  importance check), rendered on a new carrier in a new room.

A new carrier and a new room are drawn because the model describes only
band energy: two sounds with the same band energy but different noise
samples are the same sound to it, so a fit can match the stimulus's band
energy but not its waveform.

The reruns reproduce the recovery runs to the printed digits: RT60 5%,
50% and 95% posterior quantiles 0.187, 0.195 and 0.203 s (truth 0.2),
0.384, 0.395 and 0.426 s (truth 0.4), and 0.793, 0.805 and 0.818 s (truth
0.8), as in `data/R01/recovery.jsonl` (runs 0, 10 and 20 at 3.6 dB). The
posterior medians of theta are band correlation 6.7 to 6.9 ERB (truth
8.78), time correlation 102 to 218 ms (truth 154) and sd 11.4 to 13.8 dB
(truth 14.1). The 90% posterior intervals contain the true band
correlation in all three runs, the true time correlation only at 0.4 s (at
0.2 s the interval starts at 155 ms, 1 ms above the truth; at 0.8 s it is
74 to 139 ms), and the true sd at 0.2 and 0.4 s (at 0.8 s it is 9.7 to
13.5 dB). These are three runs; the coverage table above gives the rates
over all 90. All numbers are in the manifests in
[`sounds/R01/`](sounds/R01/).

### True RT60 0.2 s

| Sound | Band energy | Listen |
| --- | --- | --- |
| Stimulus, RT60 0.2 s | ![rt0.2-stimulus](sounds/R01/rt0.2-stimulus.svg) | [rt0.2-stimulus.flac](sounds/R01/rt0.2-stimulus.flac) |
| Best fit in a room of RT60 0.195 s | ![rt0.2-fit](sounds/R01/rt0.2-fit.svg) | [rt0.2-fit.flac](sounds/R01/rt0.2-fit.flac) |
| Best fit: the source alone (dry) | ![rt0.2-fit-source](sounds/R01/rt0.2-fit-source.svg) | [rt0.2-fit-source.flac](sounds/R01/rt0.2-fit-source.flac) |
| Posterior draw 1: RT60 point 0.187 s, levels from its Laplace Gaussian | ![rt0.2-posterior-0](sounds/R01/rt0.2-posterior-0.svg) | [rt0.2-posterior-0.flac](sounds/R01/rt0.2-posterior-0.flac) |
| Posterior draw 2: RT60 point 0.191 s, levels from its Laplace Gaussian | ![rt0.2-posterior-1](sounds/R01/rt0.2-posterior-1.svg) | [rt0.2-posterior-1.flac](sounds/R01/rt0.2-posterior-1.flac) |


### True RT60 0.4 s


| Sound | Band energy | Listen |
| --- | --- | --- |
| Stimulus, RT60 0.4 s | ![rt0.4-stimulus](sounds/R01/rt0.4-stimulus.svg) | [rt0.4-stimulus.flac](sounds/R01/rt0.4-stimulus.flac) |
| Best fit in a room of RT60 0.391 s | ![rt0.4-fit](sounds/R01/rt0.4-fit.svg) | [rt0.4-fit.flac](sounds/R01/rt0.4-fit.flac) |
| Best fit: the source alone (dry) | ![rt0.4-fit-source](sounds/R01/rt0.4-fit-source.svg) | [rt0.4-fit-source.flac](sounds/R01/rt0.4-fit-source.flac) |
| Posterior draw 1: RT60 point 0.391 s, levels from its Laplace Gaussian | ![rt0.4-posterior-0](sounds/R01/rt0.4-posterior-0.svg) | [rt0.4-posterior-0.flac](sounds/R01/rt0.4-posterior-0.flac) |
| Posterior draw 2: RT60 point 0.391 s, levels from its Laplace Gaussian | ![rt0.4-posterior-1](sounds/R01/rt0.4-posterior-1.svg) | [rt0.4-posterior-1.flac](sounds/R01/rt0.4-posterior-1.flac) |


### True RT60 0.8 s


| Sound | Band energy | Listen |
| --- | --- | --- |
| Stimulus, RT60 0.8 s | ![rt0.8-stimulus](sounds/R01/rt0.8-stimulus.svg) | [rt0.8-stimulus.flac](sounds/R01/rt0.8-stimulus.flac) |
| Best fit in a room of RT60 0.808 s | ![rt0.8-fit](sounds/R01/rt0.8-fit.svg) | [rt0.8-fit.flac](sounds/R01/rt0.8-fit.flac) |
| Best fit: the source alone (dry) | ![rt0.8-fit-source](sounds/R01/rt0.8-fit-source.svg) | [rt0.8-fit-source.flac](sounds/R01/rt0.8-fit-source.flac) |
| Posterior draw 1: RT60 point 0.795 s, levels from its Laplace Gaussian | ![rt0.8-posterior-0](sounds/R01/rt0.8-posterior-0.svg) | [rt0.8-posterior-0.flac](sounds/R01/rt0.8-posterior-0.flac) |
| Posterior draw 2: RT60 point 0.800 s, levels from its Laplace Gaussian | ![rt0.8-posterior-1](sounds/R01/rt0.8-posterior-1.svg) | [rt0.8-posterior-1.flac](sounds/R01/rt0.8-posterior-1.flac) |

### Prior draws

Twelve scenes drawn from the prior, seeds 0 to 11, not chosen: RT60 from
the gamma prior fitted to Traer and McDermott's survey (median 0.362 s),
theta uniform in log over its box, and the cell levels from the source
prior given theta, each in a room of its RT60 at the typical
direct-to-reverberant ratio (9.9 dB). Each draw's values are in
[`manifest-priors.txt`](sounds/R01/manifest-priors.txt). All could be
rendered; seed 0 (level sd 19.5 dB) was turned down by 8.5 dB to avoid
clipping; the other two sounds were not.

![prior draws](sounds/R01/prior-sheet.svg)

| Prior draw | Listen |
| --- | --- |
| Seed 0: RT60 0.40 s, band correlation 3.1 ERB, time correlation 51 ms, sd 19.5 dB (turned down 8.5 dB) | [prior-0.flac](sounds/R01/prior-0.flac) |
| Seed 1: RT60 0.47 s, band correlation 3.9 ERB, time correlation 433 ms, sd 6.2 dB | [prior-1.flac](sounds/R01/prior-1.flac) |
| Seed 2: RT60 0.42 s, band correlation 18.1 ERB, time correlation 60 ms, sd 11.9 dB | [prior-2.flac](sounds/R01/prior-2.flac) |

Made by `tools/samples/source_room_samples.py` (`--priors`, then `--rt60`
0.2, 0.4 and 0.8; 11 to 12 min each on one thread of the cloud machine)
and `tools/samples/listen_tables.py R01` for the tables. 0.5 MB in all.

## What it says

- RT60 is recovered: the posterior median sits within about 3% of the
  truth for every room and source setting.
- At the measured sigma the intervals are too narrow: they contain the
  truth in 66% of runs, not 90%. At twice the sigma they contain it in
  90%. The design's evaluation predicted this overconfidence from residuals
  that are correlated across cells while the likelihood treats them as
  independent.
- The source's time correlation reads long at twice the sigma: 1.7 to 1.8
  times the truth (median per cell), and coverage 56%. The coarse-fast
  setting's level sd reads 0.8 to 0.95 times the truth.
- Laplace could not be checked by [importance sampling](README.md#importance-sampling) at 1,599
  dimensions: importance sampling minus Laplace at the best RT60 has median
  −3.5 nats (range −96.6 to 5.6), with a median effective sample size of
  1.9 of 128.

## Reproduce

```
python tools/source_room/recovery.py --out recovery.jsonl --shard 0 --shards 4   # and shards 1-3
python tools/source_room/recovery.py --summary recovery.jsonl
```

Raw outputs: `data/R01/recovery.jsonl` (one line per inference) and
`recovery_summary.txt` (the `--summary` output; rerunning it on the
committed file gives the same text).

## Open

- Intervals are overconfident at the measured sigma; a likelihood that
  models correlated residuals, or a larger sigma, would be needed for
  calibrated intervals.
- At BASS's 20 dB floor one sound barely constrains RT60 (see
  [R02](R02-atypical-rooms.md)), which matters for combining this with
  milestone (b)'s model.

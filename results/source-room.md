# Source and room: RT60 from one reverberant sound

<!-- nav: Source and room -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods, and interpretations may change.

The paper has no experiment on this. This page asks whether the model can
tell a room's reverberation time (RT60, the time sound takes to decay by
60 dB) apart from the source, given the single sound that one noise-like
source makes in one room. This
uses a different model from every other results page: the source is a
Gaussian spectrogram (McDermott, Wrobleski & Oxenham, 2011), the room a
band-by-band exponential decay with direct sound, and the likelihood
compares band energy in 10 ms blocks, not a cochleagram
([methods.md §5](../docs/methods.md#5-the-source-and-room-model)).
[R01](#r01) checks that the model recovers sounds it could have made;
[R02](#r02) gives it rooms that break its assumptions. Each keeps its ID
as a section, and its old page now points here. Design:
[source and room](../docs/design/source-reverb.md). How every experiment
is set up is in [how the experiments work](README.md#how-the-experiments-work).

## In short

![The source-and-room model](../docs/figures/model-source-room.svg)

- **Recovery (R01).** On 90 sounds the model could have made (3 rooms ×
  3 source settings × 10 seeds), the posterior median of RT60 is within
  about 3% of the truth for every room and source. But at the measured
  likelihood SD (3.6 dB) the 90% intervals contain the truth in only 66%
  of runs; at twice that SD, in 90%. The cause, predicted by the design,
  is residuals correlated across cells that the likelihood treats as
  independent.
- **Atypical rooms (R02).** Where a room breaks an assumption (a linear
  decay, an inverted RT60 profile across frequency), the model's RT60 is
  biased the same way as a standard measure from the impulse response
  (Schroeder T20 × 3), by a similar amount. A time-reversed room is the
  exception: the model cannot fit it and reads it long. At BASS's 20 dB
  floor one sound barely constrains RT60.

<a id="r01"></a>

## R01. Source and room (RT60) from one reverberant sound

| Record | |
| --- | --- |
| Status | Done 2026-10-11. The building blocks, the inference (step 5), and experiment (a) are merged; experiment (b), atypical rooms, is [R02](#r02) |
| Compared with | None in Cusimano et al. (2024), which has no room model; its §4.3 names reverberation as one of the aspects of sound generation a model of scenes should include, citing Traer & McDermott (2016). A comparison with Traer & McDermott's listeners is optional and, if done, will be labeled a comparison, not a validation |
| Design | [source and room](../docs/design/source-reverb.md) (decisions R1–R8, accepted by Cho 2026-10-10) |

### Question

One source plays in one room. From the single sound that results, can the
model infer the source's spectrotemporal statistics and the room's RT60?
This is
experiment (a), recovery, from the design (decision R7): sounds the model could have
made, 10 [seeds](README.md#seed) × RT60 in {0.2, 0.4, 0.8} s × three source settings. Success
is the truth falling in the 90% posterior interval in about 90% of runs,
per parameter. Experiment (b) is [R02](#r02).

### Steps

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

### Model

The source-and-room model of [methods.md §5](../docs/methods.md#5-the-source-and-room-model), which lists every quantity, its distribution, and a dependency diagram. It shares nothing with the default model of §1 to §4 except the ERB scale. No options. Its diagram is under In short, above.

### Likelihood slice

![R01-likelihood-slice](plots/R01-likelihood-slice.svg)

*Likelihood of one rendered sound (RT60 0.4 s, DRR 10 dB) as the model's RT60 varies, everything else at the truth; σ = 3.6 dB. From [`data/R01/likelihood_slices.txt`](data/R01/likelihood_slices.txt). Values below −60 are drawn at the bottom edge.*

### Experiment (a): recovery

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

### Plots

![R01-interval-coverage](plots/R01-interval-coverage.svg)

*Share of runs whose 90% posterior interval contains the truth, per source setting and true RT60 (s), 9 or 10 runs each, from [`data/R01/recovery_summary.txt`](data/R01/recovery_summary.txt). The dotted line is the nominal 90%.*

### What the results show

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

### Reproduce

```
python tools/source_room/recovery.py --out recovery.jsonl --shard 0 --shards 4   # and shards 1-3
python tools/source_room/recovery.py --summary recovery.jsonl
```

The raw outputs are in `data/R01/recovery.jsonl` (one line per inference) and
`recovery_summary.txt` (the `--summary` output; rerunning it on the
committed file gives the same text).

### Open

- Intervals are overconfident at the measured sigma; a likelihood that
  models correlated residuals, or a larger sigma, would be needed for
  calibrated intervals.
- At BASS's 20 dB floor one sound barely constrains RT60 (see
  [R02](#r02)), which matters for combining this with
  milestone (b)'s model.

<a id="r02"></a>

## R02. Atypical rooms heard by an exponential room model

| Record | |
| --- | --- |
| Status | Done (2026-10-12) |
| Compared with | None in Cusimano et al. (2024); see [R01](#r01). The design's experiment (b) (decision R7), after Traer & McDermott (2016), who found listeners' judgments of reverberation biased by atypical rooms. Listeners are not compared here |
| Code | `tools/source_room/atypical_rooms.py`, PR [#37](https://github.com/choyun1/sonore-infer/pull/37) (`d03e2ef`), using R01's inference |
| Design | [source and room](../docs/design/source-reverb.md) |

### Question

The model assumes rooms decay exponentially with an ecological RT60
profile across frequency. Given a room that breaks one of those
assumptions, what RT60 does it infer, and is that the same reading a
standard acoustic measure gives?

### Setup

The default source (sonore's `gaussian_spectrogram` defaults, 400 ms) in a
`synth_ir` room at the typical DRR (9.9 dB), with one atypical property:

- a decay shape: **time-reversed**, **linear matched at the start**, or
  **linear matched at the end** (of the exponential's decay);
- or an RT60 profile across frequency: **inverted**, **exaggerated**, or
  **reduced**;
- and the normal exponential room as the control.

5 [seeds](README.md#seed) × RT60 {0.4, 0.8} s × 7 rooms × floors of 60, 40, and 20 dB below
the peak = 210 inferences, at the measured sigma (3.6 dB). The source and
room noise are shared across rooms within a seed, so each room hears the
same source. For comparison, each room's RT60 is also measured from its
impulse response by Schroeder T20 × 3 (median over bands).

### Model

The source-and-room model of [methods.md §5](../docs/methods.md#5-the-source-and-room-model), which lists every quantity, its distribution, and a dependency diagram. It shares nothing with the default model of §1 to §4 except the ERB scale. No options. Its diagram is under In short, above.

### Results

Posterior median RT60 over the true RT60, median over 5 seeds
(`data/R02/atypical_rooms_summary.txt`); T20 × 3 of the same rooms in the
last column.

| Room | 0.4 s, floor 60 | 0.4 s, 40 | 0.8 s, 60 | 0.8 s, 40 | T20 × 3, 0.4 and 0.8 s |
| --- | --- | --- | --- | --- | --- |
| Normal (control) | 0.99 | 0.95 | 1.01 | 1.04 | 1.03–1.11 |
| Exaggerated profile | 1.03 | 1.02 | 1.05 | 1.07 | 1.05–1.12 |
| Reduced profile | 0.95 | 0.87 | 0.99 | 1.08 | 1.04–1.07 |
| Linear, matched at end | 1.72 | 2.58 | 2.13 | 2.50 | 1.78–1.84 |
| Linear, matched at start | 0.49 | 0.56 | 0.43 | 0.60 | 0.37–0.39 |
| Inverted profile | 0.40 | 0.36 | 0.35 | 0.41 | 0.35–0.47 |
| Time-reversed | 2.93 | 2.60 | 2.50 | 0.13 | 0.14 |

At the 20 dB floor the posterior median RT60 (median over seeds) is 0.17
to 0.90 s in the 0.4 s rooms and 0.27 to 0.46 s in the 0.8 s rooms, which
all read about half their RT60, close to the prior's median of 0.36 s.
Single seeds scatter widely (0.14 to 1.41 s). Four of the 70 fits at that
floor failed (two returned the prior exactly, two have no finite
posterior) and are left out.

Log marginal likelihood against the control (same seed, RT60, and floor),
at floors 60 and 40: time-reversed −2,141 to −34,458 nats; the other rooms
−1,750 to +368.

### Plots

![R02-atypical-rooms](plots/R02-atypical-rooms.svg)

*Posterior median RT60 over the true RT60, median over 5 seeds, against T20 × 3 measured from the same impulse responses. From [`data/R02/atypical_rooms_summary.txt`](data/R02/atypical_rooms_summary.txt).*

### What the results show

- Where the room breaks an assumption, the model's RT60 is biased the same
  way as T20 × 3, by a similar amount: linear decays matched at the end
  read long (1.7–2.6 against 1.8), matched at the start short (0.43–0.60
  against 0.37–0.39), and the inverted profile short (0.35–0.41 against
  0.35–0.47). The exaggerated and reduced profiles read about right, as
  does the normal room.
- The time-reversed room is the exception: the model reads it long (2.5 to
  2.9) where T20 × 3 reads it very short, except at 0.8 s and floor 40
  (0.13). Its evidence is thousands of nats below the normal room's, so
  the exponential model simply fails to fit it.
- The other rooms' evidence differences are between different sounds, so
  they are not a model comparison.
- At a 20 dB floor (BASS's), one sound leaves about 70 cells above the
  floor and RT60 is poorly identified: the 0.8 s rooms all read about
  0.45 s, whatever their shape.

### Reproduce

```
python tools/source_room/atypical_rooms.py --out atypical_rooms.jsonl --shard 0 --shards 4   # and shards 1-3
python tools/source_room/atypical_rooms.py --summary atypical_rooms.jsonl
```

The raw outputs are in `data/R02/atypical_rooms.jsonl` (one line per inference) and
`atypical_rooms_summary.txt` (rerunning `--summary` on the committed file
gives the same text).

### Open

- One sound per inference. Combining several sounds heard in one room, as
  Traer & McDermott's listeners could not, is not tested.
- The fit fix for the 20 dB floor (fits now start with the audible cells
  raised to their observed level) still left 4 of 70 failures.

<a id="listen"></a>

## Sounds of the stimuli and fits

Sounds and pictures as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V9). This model does not use a cochleagram: its
likelihood compares band energy (`BlockPower`: 39 bands from 20 to
4000 Hz, 10 ms blocks, 1.2 s), so each picture is that band energy, in dB
of sonore's level units, colored from dark purple at −10 dB to yellow at
55 dB, the same on every picture. Every sound is a 16-bit FLAC file
(lossless) at 20 kHz at one fixed gain for all files (an amplitude of 200
in sonore's units is full scale), so loudness differences are the model's
level differences. On the project website each link has a player.

<a id="r01-listen"></a>

### R01. Source and room (RT60) from one reverberant sound

The three stimuli peak at 39 to 50 dB, so the scale reaches the model's floor (band energy more than 60 dB below the sound's peak counts as the floor).

R01 compares no hypotheses. From one sound it infers the room's RT60 and
the source's statistics: the band correlation length (in ERB), the time
correlation length (in ms) and the sd of the source's cell levels (in dB),
together called theta. The stimuli are the first recovery sound (seed 0)
at each true RT60 (0.2, 0.4 and 0.8 s), with sonore's default source
statistics (band correlation 8.78 ERB, time correlation 154 ms, sd
14.1 dB), each inferred exactly as in this experiment (likelihood SD 3.6 dB,
60 dB floor). For each:

- **Best fit**: the source's cell levels at the posterior mode, at the RT60
  point with the most posterior mass, rendered on a new noise carrier in a
  new room of that RT60. **The source alone (dry)** is the same cell
  levels without the room, so you can hear what the model thinks the room
  added.
- **Posterior draws**: two scenes, each an RT60 point picked with
  probability proportional to its posterior mass, with cell levels drawn
  from the [Laplace](README.md#laplace) Gaussian at that point (the proposal of this experiment's
  importance check), rendered on a new carrier in a new room.

A new carrier and a new room are drawn because the model describes only
band energy: two sounds with the same band energy but different noise
samples are the same sound to it, so a fit can match the stimulus's band
energy but not its waveform.

The reruns reproduce the recovery runs to the printed digits: RT60 5%,
50% and 95% posterior quantiles 0.187, 0.195 and 0.203 s (truth 0.2),
0.384, 0.395 and 0.426 s (truth 0.4), and 0.793, 0.805 and 0.818 s (truth
0.8), as in `data/R01/recovery.jsonl` (runs 0, 10, and 20 at 3.6 dB). The
posterior medians of theta are band correlation 6.7 to 6.9 ERB (truth
8.78), time correlation 102 to 218 ms (truth 154) and sd 11.4 to 13.8 dB
(truth 14.1). The 90% posterior intervals contain the true band
correlation in all three runs, the true time correlation only at 0.4 s (at
0.2 s the interval starts at 155 ms, 1 ms above the truth; at 0.8 s it is
74 to 139 ms), and the true sd at 0.2 and 0.4 s (at 0.8 s it is 9.7 to
13.5 dB). These are three runs; the coverage table above gives the rates
over all 90. All numbers are in the manifests in
[`sounds/R01/`](sounds/R01/).

#### True RT60 0.2 s

| Sound | Band energy | Listen |
| --- | --- | --- |
| Stimulus, RT60 0.2 s | ![rt0.2-stimulus](sounds/R01/rt0.2-stimulus.svg) | [rt0.2-stimulus.flac](sounds/R01/rt0.2-stimulus.flac) |
| Best fit in a room of RT60 0.195 s | ![rt0.2-fit](sounds/R01/rt0.2-fit.svg) | [rt0.2-fit.flac](sounds/R01/rt0.2-fit.flac) |
| Best fit: the source alone (dry) | ![rt0.2-fit-source](sounds/R01/rt0.2-fit-source.svg) | [rt0.2-fit-source.flac](sounds/R01/rt0.2-fit-source.flac) |
| Posterior draw 1: RT60 point 0.187 s, levels from its Laplace Gaussian | ![rt0.2-posterior-0](sounds/R01/rt0.2-posterior-0.svg) | [rt0.2-posterior-0.flac](sounds/R01/rt0.2-posterior-0.flac) |
| Posterior draw 2: RT60 point 0.191 s, levels from its Laplace Gaussian | ![rt0.2-posterior-1](sounds/R01/rt0.2-posterior-1.svg) | [rt0.2-posterior-1.flac](sounds/R01/rt0.2-posterior-1.flac) |


#### True RT60 0.4 s


| Sound | Band energy | Listen |
| --- | --- | --- |
| Stimulus, RT60 0.4 s | ![rt0.4-stimulus](sounds/R01/rt0.4-stimulus.svg) | [rt0.4-stimulus.flac](sounds/R01/rt0.4-stimulus.flac) |
| Best fit in a room of RT60 0.391 s | ![rt0.4-fit](sounds/R01/rt0.4-fit.svg) | [rt0.4-fit.flac](sounds/R01/rt0.4-fit.flac) |
| Best fit: the source alone (dry) | ![rt0.4-fit-source](sounds/R01/rt0.4-fit-source.svg) | [rt0.4-fit-source.flac](sounds/R01/rt0.4-fit-source.flac) |
| Posterior draw 1: RT60 point 0.391 s, levels from its Laplace Gaussian | ![rt0.4-posterior-0](sounds/R01/rt0.4-posterior-0.svg) | [rt0.4-posterior-0.flac](sounds/R01/rt0.4-posterior-0.flac) |
| Posterior draw 2: RT60 point 0.391 s, levels from its Laplace Gaussian | ![rt0.4-posterior-1](sounds/R01/rt0.4-posterior-1.svg) | [rt0.4-posterior-1.flac](sounds/R01/rt0.4-posterior-1.flac) |


#### True RT60 0.8 s


| Sound | Band energy | Listen |
| --- | --- | --- |
| Stimulus, RT60 0.8 s | ![rt0.8-stimulus](sounds/R01/rt0.8-stimulus.svg) | [rt0.8-stimulus.flac](sounds/R01/rt0.8-stimulus.flac) |
| Best fit in a room of RT60 0.808 s | ![rt0.8-fit](sounds/R01/rt0.8-fit.svg) | [rt0.8-fit.flac](sounds/R01/rt0.8-fit.flac) |
| Best fit: the source alone (dry) | ![rt0.8-fit-source](sounds/R01/rt0.8-fit-source.svg) | [rt0.8-fit-source.flac](sounds/R01/rt0.8-fit-source.flac) |
| Posterior draw 1: RT60 point 0.795 s, levels from its Laplace Gaussian | ![rt0.8-posterior-0](sounds/R01/rt0.8-posterior-0.svg) | [rt0.8-posterior-0.flac](sounds/R01/rt0.8-posterior-0.flac) |
| Posterior draw 2: RT60 point 0.800 s, levels from its Laplace Gaussian | ![rt0.8-posterior-1](sounds/R01/rt0.8-posterior-1.svg) | [rt0.8-posterior-1.flac](sounds/R01/rt0.8-posterior-1.flac) |

#### Prior draws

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
0.2, 0.4, and 0.8; 11 to 12 min each on one thread of the cloud machine)
and `tools/samples/listen_tables.py R01` for the tables. 0.5 MB in all.

<a id="r02-listen"></a>

### R02. Atypical rooms heard by an exponential room model

These stimuli peak at 56 to 58 dB, so their loudest cells are drawn at the top of the scale.

The stimuli are this experiment's first sound at RT60 0.4 s (seed 0: the same
source in every room) in five of its seven rooms; the exaggerated and
reduced profiles, which the model reads within 5% of the control, are left
out. Each is inferred as in this experiment (likelihood SD 3.6 dB, floor 60 dB
below the peak). The fits are rendered in the model's own rooms
(exponential decay with the typical profile across frequency), so each
best fit is the model's reading of the atypical room: listen for whether
it sounds like the same room. **The source alone (dry)** is the fitted
source without any room. **Posterior draws** are two scenes, each an RT60
point picked by posterior mass with cell levels drawn from the [Laplace](README.md#laplace)
Gaussian there, rendered on a new carrier in a new room.

The posterior RT60 quantiles (5, 50 and 95%) reproduce
`data/R02/atypical_rooms.jsonl` (sound 0, floor 60) to the printed digit:
control 0.379, 0.391, and 0.403 s; linear matched at the start 0.197,
0.209, and 0.222; matched at the end 0.578, 0.599 and 0.620; inverted
profile 0.119, 0.131 and 0.143; time-reversed 0.770, 0.782, and 0.796. T20
× 3 of each room's impulse response is in its stimulus row. The
time-reversed room's fits were turned down 0.4 to 5.5 dB to fit full scale
(its fitted source level sd is 23.3 dB, against 13.6 for the control). All
numbers are in the manifests in [`sounds/R02/`](sounds/R02/).

#### Normal exponential room (control)

| Sound | Band energy | Listen |
| --- | --- | --- |
| Stimulus, control room, RT60 0.4 s (T20 × 3 0.41 s) | ![rt0.4-control-stimulus](sounds/R02/rt0.4-control-stimulus.svg) | [rt0.4-control-stimulus.flac](sounds/R02/rt0.4-control-stimulus.flac) |
| Best fit in a room of RT60 0.391 s | ![rt0.4-control-fit](sounds/R02/rt0.4-control-fit.svg) | [rt0.4-control-fit.flac](sounds/R02/rt0.4-control-fit.flac) |
| Best fit: the source alone (dry) | ![rt0.4-control-fit-source](sounds/R02/rt0.4-control-fit-source.svg) | [rt0.4-control-fit-source.flac](sounds/R02/rt0.4-control-fit-source.flac) |
| Posterior draw 1: RT60 point 0.381 s, levels from its Laplace Gaussian | ![rt0.4-control-posterior-0](sounds/R02/rt0.4-control-posterior-0.svg) | [rt0.4-control-posterior-0.flac](sounds/R02/rt0.4-control-posterior-0.flac) |
| Posterior draw 2: RT60 point 0.386 s, levels from its Laplace Gaussian | ![rt0.4-control-posterior-1](sounds/R02/rt0.4-control-posterior-1.svg) | [rt0.4-control-posterior-1.flac](sounds/R02/rt0.4-control-posterior-1.flac) |

#### Linear decay, matched at the start

| Sound | Band energy | Listen |
| --- | --- | --- |
| Stimulus, linear matched start room, RT60 0.4 s (T20 × 3 0.15 s) | ![rt0.4-linear-matched-start-stimulus](sounds/R02/rt0.4-linear-matched-start-stimulus.svg) | [rt0.4-linear-matched-start-stimulus.flac](sounds/R02/rt0.4-linear-matched-start-stimulus.flac) |
| Best fit in a room of RT60 0.206 s | ![rt0.4-linear-matched-start-fit](sounds/R02/rt0.4-linear-matched-start-fit.svg) | [rt0.4-linear-matched-start-fit.flac](sounds/R02/rt0.4-linear-matched-start-fit.flac) |
| Best fit: the source alone (dry) | ![rt0.4-linear-matched-start-fit-source](sounds/R02/rt0.4-linear-matched-start-fit-source.svg) | [rt0.4-linear-matched-start-fit-source.flac](sounds/R02/rt0.4-linear-matched-start-fit-source.flac) |
| Posterior draw 1: RT60 point 0.198 s, levels from its Laplace Gaussian | ![rt0.4-linear-matched-start-posterior-0](sounds/R02/rt0.4-linear-matched-start-posterior-0.svg) | [rt0.4-linear-matched-start-posterior-0.flac](sounds/R02/rt0.4-linear-matched-start-posterior-0.flac) |
| Posterior draw 2: RT60 point 0.203 s, levels from its Laplace Gaussian | ![rt0.4-linear-matched-start-posterior-1](sounds/R02/rt0.4-linear-matched-start-posterior-1.svg) | [rt0.4-linear-matched-start-posterior-1.flac](sounds/R02/rt0.4-linear-matched-start-posterior-1.flac) |

#### Linear decay, matched at the end

| Sound | Band energy | Listen |
| --- | --- | --- |
| Stimulus, linear matched end room, RT60 0.4 s (T20 × 3 0.70 s) | ![rt0.4-linear-matched-end-stimulus](sounds/R02/rt0.4-linear-matched-end-stimulus.svg) | [rt0.4-linear-matched-end-stimulus.flac](sounds/R02/rt0.4-linear-matched-end-stimulus.flac) |
| Best fit in a room of RT60 0.600 s | ![rt0.4-linear-matched-end-fit](sounds/R02/rt0.4-linear-matched-end-fit.svg) | [rt0.4-linear-matched-end-fit.flac](sounds/R02/rt0.4-linear-matched-end-fit.flac) |
| Best fit: the source alone (dry) | ![rt0.4-linear-matched-end-fit-source](sounds/R02/rt0.4-linear-matched-end-fit-source.svg) | [rt0.4-linear-matched-end-fit-source.flac](sounds/R02/rt0.4-linear-matched-end-fit-source.flac) |
| Posterior draw 1: RT60 point 0.580 s, levels from its Laplace Gaussian | ![rt0.4-linear-matched-end-posterior-0](sounds/R02/rt0.4-linear-matched-end-posterior-0.svg) | [rt0.4-linear-matched-end-posterior-0.flac](sounds/R02/rt0.4-linear-matched-end-posterior-0.flac) |
| Posterior draw 2: RT60 point 0.588 s, levels from its Laplace Gaussian | ![rt0.4-linear-matched-end-posterior-1](sounds/R02/rt0.4-linear-matched-end-posterior-1.svg) | [rt0.4-linear-matched-end-posterior-1.flac](sounds/R02/rt0.4-linear-matched-end-posterior-1.flac) |

#### Inverted RT60 profile across frequency

| Sound | Band energy | Listen |
| --- | --- | --- |
| Stimulus, inverted room, RT60 0.4 s (T20 × 3 0.19 s) | ![rt0.4-inverted-stimulus](sounds/R02/rt0.4-inverted-stimulus.svg) | [rt0.4-inverted-stimulus.flac](sounds/R02/rt0.4-inverted-stimulus.flac) |
| Best fit in a room of RT60 0.131 s | ![rt0.4-inverted-fit](sounds/R02/rt0.4-inverted-fit.svg) | [rt0.4-inverted-fit.flac](sounds/R02/rt0.4-inverted-fit.flac) |
| Best fit: the source alone (dry) | ![rt0.4-inverted-fit-source](sounds/R02/rt0.4-inverted-fit-source.svg) | [rt0.4-inverted-fit-source.flac](sounds/R02/rt0.4-inverted-fit-source.flac) |
| Posterior draw 1: RT60 point 0.121 s, levels from its Laplace Gaussian | ![rt0.4-inverted-posterior-0](sounds/R02/rt0.4-inverted-posterior-0.svg) | [rt0.4-inverted-posterior-0.flac](sounds/R02/rt0.4-inverted-posterior-0.flac) |
| Posterior draw 2: RT60 point 0.126 s, levels from its Laplace Gaussian | ![rt0.4-inverted-posterior-1](sounds/R02/rt0.4-inverted-posterior-1.svg) | [rt0.4-inverted-posterior-1.flac](sounds/R02/rt0.4-inverted-posterior-1.flac) |

#### Time-reversed decay

| Sound | Band energy | Listen |
| --- | --- | --- |
| Stimulus, time reversed room, RT60 0.4 s (T20 × 3 0.06 s) | ![rt0.4-time-reversed-stimulus](sounds/R02/rt0.4-time-reversed-stimulus.svg) | [rt0.4-time-reversed-stimulus.flac](sounds/R02/rt0.4-time-reversed-stimulus.flac) |
| Best fit in a room of RT60 0.779 s (turned down 5.5 dB) | ![rt0.4-time-reversed-fit](sounds/R02/rt0.4-time-reversed-fit.svg) | [rt0.4-time-reversed-fit.flac](sounds/R02/rt0.4-time-reversed-fit.flac) |
| Best fit: the source alone (dry) (turned down 5.4 dB) | ![rt0.4-time-reversed-fit-source](sounds/R02/rt0.4-time-reversed-fit-source.svg) | [rt0.4-time-reversed-fit-source.flac](sounds/R02/rt0.4-time-reversed-fit-source.flac) |
| Posterior draw 1: RT60 point 0.771 s, levels from its Laplace Gaussian (turned down 0.4 dB) | ![rt0.4-time-reversed-posterior-0](sounds/R02/rt0.4-time-reversed-posterior-0.svg) | [rt0.4-time-reversed-posterior-0.flac](sounds/R02/rt0.4-time-reversed-posterior-0.flac) |
| Posterior draw 2: RT60 point 0.776 s, levels from its Laplace Gaussian (turned down 2.4 dB) | ![rt0.4-time-reversed-posterior-1](sounds/R02/rt0.4-time-reversed-posterior-1.svg) | [rt0.4-time-reversed-posterior-1.flac](sounds/R02/rt0.4-time-reversed-posterior-1.flac) |

#### Prior draws

The prior is R01's, so its draws are in
[R01's Listen section](#prior-draws).

Made by `tools/samples/source_room_samples.py --rt60 0.4 --room <room>
--out results/sounds/R02` (7 to 12 min per room on one thread of the cloud
machine) and `tools/samples/listen_tables.py R02`.

# R02. Atypical rooms heard by an exponential room model

<!-- nav: Atypical rooms -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** done (2026-10-12). **Paper target:** none in Cusimano et al.
(2024); see [R01](R01-source-and-room.md). The design's experiment (b) (decision R7),
after Traer & McDermott (2016), who found listeners' judgments of
reverberation biased by atypical rooms. Listeners are not compared here.
**Code:** `tools/source_room/atypical_rooms.py`, PR
[#37](https://github.com/choyun1/sonore-infer/pull/37) (`d03e2ef`), using
R01's inference. Design: [source and room](../docs/design/source-reverb.md).

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).

The model assumes rooms decay exponentially with an ecological RT60
profile across frequency. Given a room that breaks one of those
assumptions, what RT60 does it infer, and is that the same reading a
standard acoustic measure gives?

## Setup

The default source (sonore's `gaussian_spectrogram` defaults, 400 ms) in a
`synth_ir` room at the typical DRR (9.9 dB), with one atypical property:

- a decay shape: **time-reversed**, **linear matched at the start**, or
  **linear matched at the end** (of the exponential's decay);
- or an RT60 profile across frequency: **inverted**, **exaggerated**, or
  **reduced**;
- and the normal exponential room as the control.

5 [seeds](README.md#seed) × RT60 {0.4, 0.8} s × 7 rooms × floors of 60, 40 and 20 dB below
the peak = 210 inferences, at the measured sigma (3.6 dB). The source and
room noise are shared across rooms within a seed, so each room hears the
same source. For comparison, each room's RT60 is also measured from its
impulse response by Schroeder T20 × 3 (median over bands).

## Model

The source-and-room model of [methods.md §5](../docs/methods.md#5-the-source-and-room-model), which lists every quantity, its distribution and a dependency diagram. It shares nothing with the default model of §1 to §4 except the ERB scale. No options.

## Results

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

Log marginal likelihood against the control (same seed, RT60 and floor),
at floors 60 and 40: time-reversed −2,141 to −34,458 nats; the other rooms
−1,750 to +368.

## Plots

![R02-atypical-rooms](plots/R02-atypical-rooms.svg)

*Posterior median RT60 over the true RT60, median over 5 seeds, against T20 × 3 measured from the same impulse responses. From [`data/R02/atypical_rooms_summary.txt`](data/R02/atypical_rooms_summary.txt).*

## Listen

Sounds and pictures as on [R01](R01-source-and-room.md#listen): this model
compares band energy (`BlockPower`: 39 bands from 20 to 4000 Hz, 10 ms
blocks, 1.2 s), so each picture is that band energy in dB of sonore's
level units, from dark purple at −10 dB to yellow at 55 dB (these stimuli
peak at 56 to 58 dB, so their loudest cells are drawn at the top of the
scale); 16-bit FLAC files at 20 kHz at R01's fixed gain. On the project
website each link has a player.

The stimuli are this page's first sound at RT60 0.4 s (seed 0: the same
source in every room) in five of its seven rooms; the exaggerated and
reduced profiles, which the model reads within 5% of the control, are left
out. Each is inferred as on this page (likelihood SD 3.6 dB, floor 60 dB
below the peak). The fits are rendered in the model's own rooms
(exponential decay with the typical profile across frequency), so each
best fit is the model's reading of the atypical room: listen for whether
it sounds like the same room. **The source alone (dry)** is the fitted
source without any room. **Posterior draws** are two scenes, each an RT60
point picked by posterior mass with cell levels drawn from the [Laplace](README.md#laplace)
Gaussian there, rendered on a new carrier in a new room.

The posterior RT60 quantiles (5, 50 and 95%) reproduce
`data/R02/atypical_rooms.jsonl` (sound 0, floor 60) to the printed digit:
control 0.379, 0.391 and 0.403 s; linear matched at the start 0.197,
0.209 and 0.222; matched at the end 0.578, 0.599 and 0.620; inverted
profile 0.119, 0.131 and 0.143; time-reversed 0.770, 0.782 and 0.796. T20
× 3 of each room's impulse response is in its stimulus row. The
time-reversed room's fits were turned down 0.4 to 5.5 dB to fit full scale
(its fitted source level sd is 23.3 dB, against 13.6 for the control). All
numbers are in the manifests in [`sounds/R02/`](sounds/R02/).

### Normal exponential room (control)

| Sound | Band energy | Listen |
| --- | --- | --- |
| Stimulus, control room, RT60 0.4 s (T20 × 3 0.41 s) | ![rt0.4-control-stimulus](sounds/R02/rt0.4-control-stimulus.svg) | [rt0.4-control-stimulus.flac](sounds/R02/rt0.4-control-stimulus.flac) |
| Best fit in a room of RT60 0.391 s | ![rt0.4-control-fit](sounds/R02/rt0.4-control-fit.svg) | [rt0.4-control-fit.flac](sounds/R02/rt0.4-control-fit.flac) |
| Best fit: the source alone (dry) | ![rt0.4-control-fit-source](sounds/R02/rt0.4-control-fit-source.svg) | [rt0.4-control-fit-source.flac](sounds/R02/rt0.4-control-fit-source.flac) |
| Posterior draw 1: RT60 point 0.381 s, levels from its Laplace Gaussian | ![rt0.4-control-posterior-0](sounds/R02/rt0.4-control-posterior-0.svg) | [rt0.4-control-posterior-0.flac](sounds/R02/rt0.4-control-posterior-0.flac) |
| Posterior draw 2: RT60 point 0.386 s, levels from its Laplace Gaussian | ![rt0.4-control-posterior-1](sounds/R02/rt0.4-control-posterior-1.svg) | [rt0.4-control-posterior-1.flac](sounds/R02/rt0.4-control-posterior-1.flac) |

### Linear decay, matched at the start

| Sound | Band energy | Listen |
| --- | --- | --- |
| Stimulus, linear matched start room, RT60 0.4 s (T20 × 3 0.15 s) | ![rt0.4-linear-matched-start-stimulus](sounds/R02/rt0.4-linear-matched-start-stimulus.svg) | [rt0.4-linear-matched-start-stimulus.flac](sounds/R02/rt0.4-linear-matched-start-stimulus.flac) |
| Best fit in a room of RT60 0.206 s | ![rt0.4-linear-matched-start-fit](sounds/R02/rt0.4-linear-matched-start-fit.svg) | [rt0.4-linear-matched-start-fit.flac](sounds/R02/rt0.4-linear-matched-start-fit.flac) |
| Best fit: the source alone (dry) | ![rt0.4-linear-matched-start-fit-source](sounds/R02/rt0.4-linear-matched-start-fit-source.svg) | [rt0.4-linear-matched-start-fit-source.flac](sounds/R02/rt0.4-linear-matched-start-fit-source.flac) |
| Posterior draw 1: RT60 point 0.198 s, levels from its Laplace Gaussian | ![rt0.4-linear-matched-start-posterior-0](sounds/R02/rt0.4-linear-matched-start-posterior-0.svg) | [rt0.4-linear-matched-start-posterior-0.flac](sounds/R02/rt0.4-linear-matched-start-posterior-0.flac) |
| Posterior draw 2: RT60 point 0.203 s, levels from its Laplace Gaussian | ![rt0.4-linear-matched-start-posterior-1](sounds/R02/rt0.4-linear-matched-start-posterior-1.svg) | [rt0.4-linear-matched-start-posterior-1.flac](sounds/R02/rt0.4-linear-matched-start-posterior-1.flac) |

### Linear decay, matched at the end

| Sound | Band energy | Listen |
| --- | --- | --- |
| Stimulus, linear matched end room, RT60 0.4 s (T20 × 3 0.70 s) | ![rt0.4-linear-matched-end-stimulus](sounds/R02/rt0.4-linear-matched-end-stimulus.svg) | [rt0.4-linear-matched-end-stimulus.flac](sounds/R02/rt0.4-linear-matched-end-stimulus.flac) |
| Best fit in a room of RT60 0.600 s | ![rt0.4-linear-matched-end-fit](sounds/R02/rt0.4-linear-matched-end-fit.svg) | [rt0.4-linear-matched-end-fit.flac](sounds/R02/rt0.4-linear-matched-end-fit.flac) |
| Best fit: the source alone (dry) | ![rt0.4-linear-matched-end-fit-source](sounds/R02/rt0.4-linear-matched-end-fit-source.svg) | [rt0.4-linear-matched-end-fit-source.flac](sounds/R02/rt0.4-linear-matched-end-fit-source.flac) |
| Posterior draw 1: RT60 point 0.580 s, levels from its Laplace Gaussian | ![rt0.4-linear-matched-end-posterior-0](sounds/R02/rt0.4-linear-matched-end-posterior-0.svg) | [rt0.4-linear-matched-end-posterior-0.flac](sounds/R02/rt0.4-linear-matched-end-posterior-0.flac) |
| Posterior draw 2: RT60 point 0.588 s, levels from its Laplace Gaussian | ![rt0.4-linear-matched-end-posterior-1](sounds/R02/rt0.4-linear-matched-end-posterior-1.svg) | [rt0.4-linear-matched-end-posterior-1.flac](sounds/R02/rt0.4-linear-matched-end-posterior-1.flac) |

### Inverted RT60 profile across frequency

| Sound | Band energy | Listen |
| --- | --- | --- |
| Stimulus, inverted room, RT60 0.4 s (T20 × 3 0.19 s) | ![rt0.4-inverted-stimulus](sounds/R02/rt0.4-inverted-stimulus.svg) | [rt0.4-inverted-stimulus.flac](sounds/R02/rt0.4-inverted-stimulus.flac) |
| Best fit in a room of RT60 0.131 s | ![rt0.4-inverted-fit](sounds/R02/rt0.4-inverted-fit.svg) | [rt0.4-inverted-fit.flac](sounds/R02/rt0.4-inverted-fit.flac) |
| Best fit: the source alone (dry) | ![rt0.4-inverted-fit-source](sounds/R02/rt0.4-inverted-fit-source.svg) | [rt0.4-inverted-fit-source.flac](sounds/R02/rt0.4-inverted-fit-source.flac) |
| Posterior draw 1: RT60 point 0.121 s, levels from its Laplace Gaussian | ![rt0.4-inverted-posterior-0](sounds/R02/rt0.4-inverted-posterior-0.svg) | [rt0.4-inverted-posterior-0.flac](sounds/R02/rt0.4-inverted-posterior-0.flac) |
| Posterior draw 2: RT60 point 0.126 s, levels from its Laplace Gaussian | ![rt0.4-inverted-posterior-1](sounds/R02/rt0.4-inverted-posterior-1.svg) | [rt0.4-inverted-posterior-1.flac](sounds/R02/rt0.4-inverted-posterior-1.flac) |

### Time-reversed decay

| Sound | Band energy | Listen |
| --- | --- | --- |
| Stimulus, time reversed room, RT60 0.4 s (T20 × 3 0.06 s) | ![rt0.4-time-reversed-stimulus](sounds/R02/rt0.4-time-reversed-stimulus.svg) | [rt0.4-time-reversed-stimulus.flac](sounds/R02/rt0.4-time-reversed-stimulus.flac) |
| Best fit in a room of RT60 0.779 s (turned down 5.5 dB) | ![rt0.4-time-reversed-fit](sounds/R02/rt0.4-time-reversed-fit.svg) | [rt0.4-time-reversed-fit.flac](sounds/R02/rt0.4-time-reversed-fit.flac) |
| Best fit: the source alone (dry) (turned down 5.4 dB) | ![rt0.4-time-reversed-fit-source](sounds/R02/rt0.4-time-reversed-fit-source.svg) | [rt0.4-time-reversed-fit-source.flac](sounds/R02/rt0.4-time-reversed-fit-source.flac) |
| Posterior draw 1: RT60 point 0.771 s, levels from its Laplace Gaussian (turned down 0.4 dB) | ![rt0.4-time-reversed-posterior-0](sounds/R02/rt0.4-time-reversed-posterior-0.svg) | [rt0.4-time-reversed-posterior-0.flac](sounds/R02/rt0.4-time-reversed-posterior-0.flac) |
| Posterior draw 2: RT60 point 0.776 s, levels from its Laplace Gaussian (turned down 2.4 dB) | ![rt0.4-time-reversed-posterior-1](sounds/R02/rt0.4-time-reversed-posterior-1.svg) | [rt0.4-time-reversed-posterior-1.flac](sounds/R02/rt0.4-time-reversed-posterior-1.flac) |

### Prior draws

The prior is R01's, so its draws are in
[R01's Listen section](R01-source-and-room.md#prior-draws).

Made by `tools/samples/source_room_samples.py --rt60 0.4 --room <room>
--out results/sounds/R02` (7 to 12 min per room on one thread of the cloud
machine) and `tools/samples/listen_tables.py R02`.

## What it says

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

## Reproduce

```
python tools/source_room/atypical_rooms.py --out atypical_rooms.jsonl --shard 0 --shards 4   # and shards 1-3
python tools/source_room/atypical_rooms.py --summary atypical_rooms.jsonl
```

Raw outputs: `data/R02/atypical_rooms.jsonl` (one line per inference) and
`atypical_rooms_summary.txt` (rerunning `--summary` on the committed file
gives the same text).

## Open

- One sound per inference. Combining several sounds heard in one room, as
  Traer & McDermott's listeners could not, is not tested.
- The fit fix for the 20 dB floor (fits now start with the audible cells
  raised to their observed level) still left 4 of 70 failures.

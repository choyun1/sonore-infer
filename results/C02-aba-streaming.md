# C02. ABA sequences: one stream or two

<!-- nav: ABA streaming -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** map done (2026-10-14); seeds 0–4 for the two cells under 10
done (2026-10-14). **Paper target:** Fig. 8D (right), App. C.10. **Code:**
`tools/grammar/compare_aba.py`, milestone (c) step 4. Design:
[milestone (c)](../docs/design/milestone-c.md), decision C8.

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).

The first test of the scene grammar. An ABA sequence (A, B, A, silence,
repeated) is heard as one galloping stream when the tones are close in
frequency and as two isochronous streams when they are far apart and fast
(Van Noorden, 1975). Does the model's evidence for two streams over one
follow that pattern across the paper's 30 stimuli? This page is
[reference test 2](README.md#reference-tests).

## Setup

The paper's stimuli (App. C.10): A at 1000 Hz, B 1, 3, 6, 9 or 12 semitones
higher, onset-to-onset intervals of 67 to 150 ms, 50 ms tones at 70 dB with
10 ms ramps, four triplets, 3.1 s in all. Ours start 50 ms into the sound,
because a fit cannot move an onset that starts exactly at 0 s, the edge of
the onset prior.

Two hypotheses, each started from the stimulus's own tone frequencies,
onsets and durations, as the paper did:

- **one stream:** one whistle source with all 12 tones as its events
  (652 parameters);
- **two streams:** one whistle with the 8 A tones, one with the 4 B tones
  (1280 parameters).

Full model as in [C01](C01-kernel-inferred.md): trajectories, all timing
inferred, each GP's sigma and lengthscale inferred.
[Variational](README.md#variational) evidence with 2000 steps,
[seed](README.md#seed) 0. The one-stream fits run until the best log joint
rises by less than 0.5 over 1000 Adam steps (1162 to 9532 steps). The
two-stream fits ran 300 steps, which is enough for them: on all 30 stimuli
they gain 0.2 from 300 to 1000 steps (see "Fit steps" below). All runs on
Cho's PC.

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz (no effect here: every tone is at 1000 Hz or above).
- Each GP's $\sigma$ and $\ell$ inferred (`infer_kernel`), with Table A.2's priors.

Everything else as the default.

## Results

[Log odds](README.md#log-odds) of two streams over one, variational
importance estimate (`data/C02/map.txt`; positive favors two streams):

| Semitones \ interval (ms) | 67 | 83 | 100 | 117 | 134 | 150 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | −23.1 | −18.5 | −18.7 | −16.4 | −17.7 | −17.9 |
| 3 | 11.5 | 7.8 | 13.2 | 10.2 | 10.2 | 9.5 |
| 6 | 93.0 | 92.1 | 97.2 | 94.0 | 25.6 | 17.7 |
| 9 | 216.9 | 66.6 | 48.1 | 41.0 | 34.1 | 33.9 |
| 12 | 136.1 | 83.9 | 62.4 | 50.3 | 42.7 | 39.0 |

The ELBO and [Laplace](README.md#laplace) estimates give the same signs everywhere. The ELBO
is within 6.4 of this table in every cell; Laplace is within 7.1 at 1 and 3
semitones and up to 30 higher at 6 to 12 semitones (`data/C02/map.txt`).

The paper's model, read by eye from Fig. 8D (right), whose color scale
stops at ±20: about −15 to −20 at 1 semitone, slightly negative (about −5)
at 3, slightly positive (about +5) at 6, and +10 to +20 or more at 9 and 12,
with little change across intervals.

### Seeds 0–4 on the two cells under 10

Two cells had margins under 10, so they were rerun with seeds 1 to 4
(`data/C02/seeds/`), as the design asks (milestone-c.md §8). The seed
changes only the draws of the evidence estimates; the fits are the same.
In these reruns the two-stream fit also used the stopping rule (1222
steps); its log joint at the mode is within 0.3 of the 300-step fit and its
Laplace evidence within 0.3.

| Stimulus | Seed 0 | Seeds 1–4 | Mean (SD), seeds 0–4 |
| --- | --- | --- | --- |
| 3 st, 83 ms | 7.8 | 8.5, 8.9, 10.5, 9.7 | 9.1 (1.0) |
| 3 st, 150 ms | 9.5 | 9.0, 7.9, 10.1, 9.1 | 9.1 (0.8) |

Variational log odds. The ELBO gives 7.3 to 9.6 on seeds 1–4, and Laplace
gives 6.0 and 5.4. Every seed prefers two streams, by 8 to 10.5, so the
3-semitone preference for two streams is not seed noise.

## Plots

![C02-aba-streaming](plots/C02-aba-streaming.svg)

*Log odds of two streams over one, variational importance estimate, seed 0, from [`data/C02/`](data/C02/). Top: the map with its color scale stopping at ±20, as in the paper's Fig. 8D, for comparison by eye. Bottom: the same values on their full scale.*

## Listen

Sounds and cochleagrams as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V7). Each cochleagram is the model's own time-frequency
picture of the sound (BASS's FFT cochleagram: 64 channels from 20 to
9423 Hz, 25 ms windows every 10 ms), the representation the likelihood
compares, colored from dark purple at the 20 dB floor (invisible to the
model) to yellow at 90 dB (20 dB above the 70 dB tones), the same on every
picture, and shows the whole 3.1 s. Every sound is a 16-bit FLAC file (lossless compression: the same samples as a WAV file, about a tenth of the size) at
20 kHz at one fixed gain for all files, so loudness differences are the
model's level differences; the 70 dB tones peak 30 dB below full scale.
On the project website each link has a player.

Three stimuli, chosen from the map above: 1 semitone at 100 ms (the model
favors one stream), 3 semitones at 83 ms (the closest call on the map, two
streams by a small margin), and 6 semitones at 100 ms (two streams by a
large margin). The hypotheses are C02's: **one stream** (one whistle
source, a frequency-modulated sinusoid, with all 12 tones as its events)
and **two streams** (one whistle with the 8 A tones, w0, and one with the
4 B tones, w1). Each is fitted exactly as on the map (one stream until the
log joint rises by less than 0.5 over 1000 Adam steps, two streams 300
steps; GP kernels inferred; variational evidence with 2000 steps, seed 0),
and the best fit is rendered, with each stream alone for two streams.
**Posterior draws** are two of the variational evidence's 256 importance
draws, picked with probability proportional to their weights; the weights'
effective sample size (1 / Σ w², how many equally weighted draws they are
worth) was 1.8 to 8.3, so at 6 semitones both two-stream picks are one draw.

The refits reproduce the map: log odds of two streams over one
(variational importance estimate plus structure prior) −19.4 at 1 st
100 ms (map −18.7), 8.6 at 3 st 83 ms (map 7.8), and 96.7 at 6 st 100 ms
(map 97.2); the one-stream fits stopped after 1215, 1919 and 5732 steps
(map 1215, 1924 and 5718). All numbers are in the manifests in
[`sounds/C02/`](sounds/C02/).

### 1 semitone, 100 ms

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 1 st, 100 ms | ![1st-100ms-stimulus](sounds/C02/1st-100ms-stimulus.svg) | [1st-100ms-stimulus.flac](sounds/C02/1st-100ms-stimulus.flac) |
| Best fit, one stream | ![1st-100ms-one-fit](sounds/C02/1st-100ms-one-fit.svg) | [1st-100ms-one-fit.flac](sounds/C02/1st-100ms-one-fit.flac) |
| Posterior draw 1, one stream | ![1st-100ms-one-posterior-0](sounds/C02/1st-100ms-one-posterior-0.svg) | [1st-100ms-one-posterior-0.flac](sounds/C02/1st-100ms-one-posterior-0.flac) |
| Posterior draw 2, one stream | ![1st-100ms-one-posterior-1](sounds/C02/1st-100ms-one-posterior-1.svg) | [1st-100ms-one-posterior-1.flac](sounds/C02/1st-100ms-one-posterior-1.flac) |
| Best fit, two streams | ![1st-100ms-two-fit](sounds/C02/1st-100ms-two-fit.svg) | [1st-100ms-two-fit.flac](sounds/C02/1st-100ms-two-fit.flac) |
| Best fit, two streams: the A stream (w0) alone | ![1st-100ms-two-fit-w0](sounds/C02/1st-100ms-two-fit-w0.svg) | [1st-100ms-two-fit-w0.flac](sounds/C02/1st-100ms-two-fit-w0.flac) |
| Best fit, two streams: the B stream (w1) alone | ![1st-100ms-two-fit-w1](sounds/C02/1st-100ms-two-fit-w1.svg) | [1st-100ms-two-fit-w1.flac](sounds/C02/1st-100ms-two-fit-w1.flac) |
| Posterior draw 1, two streams | ![1st-100ms-two-posterior-0](sounds/C02/1st-100ms-two-posterior-0.svg) | [1st-100ms-two-posterior-0.flac](sounds/C02/1st-100ms-two-posterior-0.flac) |
| Posterior draw 2, two streams | ![1st-100ms-two-posterior-1](sounds/C02/1st-100ms-two-posterior-1.svg) | [1st-100ms-two-posterior-1.flac](sounds/C02/1st-100ms-two-posterior-1.flac) |

### 3 semitones, 83 ms

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 3 st, 83 ms | ![3st-83ms-stimulus](sounds/C02/3st-83ms-stimulus.svg) | [3st-83ms-stimulus.flac](sounds/C02/3st-83ms-stimulus.flac) |
| Best fit, one stream | ![3st-83ms-one-fit](sounds/C02/3st-83ms-one-fit.svg) | [3st-83ms-one-fit.flac](sounds/C02/3st-83ms-one-fit.flac) |
| Posterior draw 1, one stream | ![3st-83ms-one-posterior-0](sounds/C02/3st-83ms-one-posterior-0.svg) | [3st-83ms-one-posterior-0.flac](sounds/C02/3st-83ms-one-posterior-0.flac) |
| Posterior draw 2, one stream | ![3st-83ms-one-posterior-1](sounds/C02/3st-83ms-one-posterior-1.svg) | [3st-83ms-one-posterior-1.flac](sounds/C02/3st-83ms-one-posterior-1.flac) |
| Best fit, two streams | ![3st-83ms-two-fit](sounds/C02/3st-83ms-two-fit.svg) | [3st-83ms-two-fit.flac](sounds/C02/3st-83ms-two-fit.flac) |
| Best fit, two streams: the A stream (w0) alone | ![3st-83ms-two-fit-w0](sounds/C02/3st-83ms-two-fit-w0.svg) | [3st-83ms-two-fit-w0.flac](sounds/C02/3st-83ms-two-fit-w0.flac) |
| Best fit, two streams: the B stream (w1) alone | ![3st-83ms-two-fit-w1](sounds/C02/3st-83ms-two-fit-w1.svg) | [3st-83ms-two-fit-w1.flac](sounds/C02/3st-83ms-two-fit-w1.flac) |
| Posterior draw 1, two streams | ![3st-83ms-two-posterior-0](sounds/C02/3st-83ms-two-posterior-0.svg) | [3st-83ms-two-posterior-0.flac](sounds/C02/3st-83ms-two-posterior-0.flac) |
| Posterior draw 2, two streams | ![3st-83ms-two-posterior-1](sounds/C02/3st-83ms-two-posterior-1.svg) | [3st-83ms-two-posterior-1.flac](sounds/C02/3st-83ms-two-posterior-1.flac) |

### 6 semitones, 100 ms

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 6 st, 100 ms | ![6st-100ms-stimulus](sounds/C02/6st-100ms-stimulus.svg) | [6st-100ms-stimulus.flac](sounds/C02/6st-100ms-stimulus.flac) |
| Best fit, one stream | ![6st-100ms-one-fit](sounds/C02/6st-100ms-one-fit.svg) | [6st-100ms-one-fit.flac](sounds/C02/6st-100ms-one-fit.flac) |
| Posterior draw 1, one stream | ![6st-100ms-one-posterior-0](sounds/C02/6st-100ms-one-posterior-0.svg) | [6st-100ms-one-posterior-0.flac](sounds/C02/6st-100ms-one-posterior-0.flac) |
| Posterior draw 2, one stream | ![6st-100ms-one-posterior-1](sounds/C02/6st-100ms-one-posterior-1.svg) | [6st-100ms-one-posterior-1.flac](sounds/C02/6st-100ms-one-posterior-1.flac) |
| Best fit, two streams | ![6st-100ms-two-fit](sounds/C02/6st-100ms-two-fit.svg) | [6st-100ms-two-fit.flac](sounds/C02/6st-100ms-two-fit.flac) |
| Best fit, two streams: the A stream (w0) alone | ![6st-100ms-two-fit-w0](sounds/C02/6st-100ms-two-fit-w0.svg) | [6st-100ms-two-fit-w0.flac](sounds/C02/6st-100ms-two-fit-w0.flac) |
| Best fit, two streams: the B stream (w1) alone | ![6st-100ms-two-fit-w1](sounds/C02/6st-100ms-two-fit-w1.svg) | [6st-100ms-two-fit-w1.flac](sounds/C02/6st-100ms-two-fit-w1.flac) |
| Posterior draw 1, two streams | ![6st-100ms-two-posterior-0](sounds/C02/6st-100ms-two-posterior-0.svg) | [6st-100ms-two-posterior-0.flac](sounds/C02/6st-100ms-two-posterior-0.flac) |
| Posterior draw 2, two streams | ![6st-100ms-two-posterior-1](sounds/C02/6st-100ms-two-posterior-1.svg) | [6st-100ms-two-posterior-1.flac](sounds/C02/6st-100ms-two-posterior-1.flac) |

### Prior draws

Twelve scenes drawn from the prior of each hypothesis, with the sources of
the 3 semitone, 83 ms stimulus (one whistle with 12 events; two whistles
with 8 and 4 events) and GP kernels drawn too, in the 3.1 s window, seeds 0
to 11, not chosen; all could be rendered and none had to be turned down.

One stream:

![prior draws, one stream](sounds/C02/prior-one-sheet.svg)

Two streams:

![prior draws, two streams](sounds/C02/prior-two-sheet.svg)

| Prior draw | One stream | Two streams |
| --- | --- | --- |
| Seed 0 | [prior-one-0.flac](sounds/C02/prior-one-0.flac) | [prior-two-0.flac](sounds/C02/prior-two-0.flac) |
| Seed 1 | [prior-one-1.flac](sounds/C02/prior-one-1.flac) | [prior-two-1.flac](sounds/C02/prior-two-1.flac) |
| Seed 2 | [prior-one-2.flac](sounds/C02/prior-one-2.flac) | [prior-two-2.flac](sounds/C02/prior-two-2.flac) |

Made by `tools/samples/aba_samples.py` (`--priors`, then one process per
stimulus and hypothesis; 25 to 37 min each on one thread of the cloud
machine, six at a time on four cores) and `tools/samples/listen_tables.py
C02` for the tables. 0.7 MB in all.

## What it says

- The sign follows the expected pattern at 1, 6, 9 and 12 semitones: one
  stream at 1 semitone, two from 6 up. At 3 semitones the model prefers two
  streams by 8 to 13, where the paper's model is slightly negative and
  listeners are below or near Van Noorden's two-stream boundary (about 3 to
  4 semitones).
- Faster sequences favor two streams more at 6 to 12 semitones (6
  semitones drops from about 95 at 67–117 ms to 18–26 at 134–150 ms).
  The paper's model map changes little across intervals.
- Our margins away from the boundary are much larger than the paper's
  color scale shows. The paper averages 10 runs; this is one seed.
- As [reference test 2](README.md#reference-tests) this is a **pass**:
  the pass rule asks for negative log odds at 1 semitone and positive from
  6 semitones up, at every interval, and all 24 of those cells have the
  right sign. 3 semitones is not scored, because listeners are near the
  boundary there. Whether the size of the log odds matches listeners is
  not tested, because the listener data compared (Van Noorden, 1975, as
  shown in paper Fig. 8D) are a boundary, not graded judgments.

## Fit steps

With 300 Adam steps, as milestones (a) and (b) used, the one-stream fit is
far from its mode: at 6 semitones and 100 ms its log joint is −63313,
against −62875 when converged, and the map then read +48 there instead of
+97 (`data/C02/run_300steps/`, `data/C02/fit_steps_check/one_fit_curve.txt`).
At 3 semitones the 300-step map read +5 to +21. The stopping rule
gives the same Laplace evidence as 15000 steps and variational evidence
within 0.6, checked at 3 and 6 semitones, 100 ms
(`data/C02/fit_steps_check/st*_one_*.txt`).

## Reproduce

```
python tools/run_seeds.py --out aba_out --only aba --seeds 0          # both hypotheses, 300 steps
python tools/run_seeds.py --out aba_one --only aba --seeds 0 --hypotheses one --tolerance 0.5
python tools/grammar/aba_map.py aba_one/aba aba_out/aba > map.txt             # one from the rerun, two from the first
python tools/run_seeds.py --out aba_seeds --only aba --seeds 1 2 3 4 --tolerance 0.5 --stimuli 3:0.083 3:0.15
python tools/grammar/aba_fit_steps.py --semitones 6 --interval 0.1 --hypothesis one --steps 15000
```

Each `compare_aba.py` hypothesis takes about 1 to 1.5 h on one thread of
Cho's PC [measured]. `data/C02/cloud_1st/` holds four 1-semitone stimuli
run in the cloud container at 300 steps: the same Laplace evidence as the
PC, variational evidence within 5.

## Open

- The 3-semitone row prefers two streams, under all five seeds where it
  was closest; the paper's model and listeners lean to one.
- 9 semitones at 67 ms (217) stands out from its row.
- Milestones (a) and (b) used 300 Adam steps; whether their one-source fits
  had converged has not been rechecked.

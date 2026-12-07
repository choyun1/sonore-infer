# O01. Buildup of streaming, batch and online

<!-- nav: Buildup, batch and online -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** first pass done; online fits per window to convergence added (2026-10-14); sweeps of lag and window added (2026-10-15). **Paper target:** Fig. 8F (right), App. C.11.
**Code:** `src/sonore_infer/online.py`, `tools/online/online_buildup.py`,
`src/sonore_infer/stimuli/buildup.py`. Design:
[online inference](../docs/design/online.md), step 2.

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).

Listeners hearing a repeated ABA triplet report two streams more often
over time. The paper reproduced this offline, one sequence of 1 to 6
triplets at a time. Can the model update its belief as the sound arrives,
window by window, and give the same curve in one pass (design online,
decisions O1–O9)? This page is [reference test 3](README.md#reference-tests).

## Setup

App. C.11's stimuli: A at 500 Hz, B 4 or 8 semitones (st) higher, 50 ms tones
at 55 dB with 10 ms ramps, 125 ms onset to onset, 1 to 6 triplets, after
50 ms of silence (as C.10's runs). No padding after the last triplet, so the
sequence of n triplets is the first 0.05 + 0.5 n s of the one with 6.
Two hypotheses, as in the paper: one whistle with every tone, or one with
the A tones and one with the B tones, each started from the tones'
frequencies and timings. One seed.

- **Batch** (the reference): Adam on each prefix from the tones, then
  the Laplace estimate, plus the structure prior. Run with 300 and with
  3000 steps, and the 6-triplet one-stream fits to 10,000.
- **Online**: one pass in 50 ms windows; each window adds its grid points
  and any tone that has started, takes 30 or 150 Adam steps on the free
  latents (or, "to convergence", until the fit gains less than 1 over 50
  steps, at most 2000: design decision O9), and adds its term of the
  evidence. The **lag** is how far back the latents are still refitted:
  latents of the sound more than the lag in the past are frozen at their
  fitted values. Lag infinite (nothing frozen) or 1 s; in the sweep below,
  0.5, 1 and 2 s, and windows of 10, 50 and 100 ms. A tone's event enters
  the scene once 20 ms of the tone has arrived (see the sweep).
- **Leaky** (design decision O10, accepted 2026-10-14): the online window
  terms summed with weight $e^{-a/\tau}$, where $a$ is the window's age
  (seconds since it ended) and $\tau$ the decision's memory, from the
  logged terms, no new inference. A smaller $\tau$ forgets the past
  faster.

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz (no effect here: every tone is at 500 Hz or above).

Everything else as the default.

## Results

Log odds of two streams over one at the end of each triplet (`data/O01/`):

| Triplets | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| 4 st, batch 300 steps | 37.3 | 87.1 | 137.7 | 186.8 | 235.3 | 285.1 |
| 4 st, batch 3000 steps | −3.6 | −2.1 | 1.0 | 3.9 | 7.6 | 11.6 |
| 4 st, online, to convergence, lag 1 s | −3.3 | −1.6 | 2.6 | 7.1 | 11.4 | 16.3 |
| 4 st, online, 150 steps, lag 1 s | −2.9 | −1.4 | 6.2 | 13.0 | 18.8 | 24.7 |
| 4 st, online, 30 steps, no lag | 148.4 | 106.8 | 119.8 | 112.0 | 118.0 | 64.0 |
| 4 st, online, 30 steps, lag 1 s | 148.4 | 107.3 | 119.5 | 121.7 | 133.6 | 142.8 |
| 8 st, batch 300 steps | 680.4 | 1470.0 | 2237.4 | 2988.0 | 3721.8 | 4464.2 |
| 8 st, batch 3000 steps | 6.1 | 33.1 | 46.3 | 67.4 | 80.4 | 92.5 |
| 8 st, online, to convergence, lag 1 s | 10.0 | 37.1 | 60.5 | 84.9 | 108.1 | 131.9 |
| 8 st, online, 150 steps, lag 1 s | 135.7 | 95.9 | 157.8 | 204.0 | 255.7 | 295.0 |
| 8 st, online, 30 steps, no lag | 1107.5 | 1534.0 | 1569.8 | 1521.5 | 1578.0 | 1471.9 |
| 8 st, online, 30 steps, lag 1 s | 1107.5 | 1544.5 | 1729.5 | 1832.0 | 1950.9 | 2064.5 |

![O01-online-buildup](plots/O01-online-buildup.svg)

*Log odds of two streams over one after each triplet: batch with 3000
Adam steps (the diamond: the one-stream fit run to 10,000 steps), online
with each window fitted to convergence and a 1 s lag, and the leaky
decision (τ 2.5 s) from the same online run. 50 ms windows.*

At 6 triplets with the one-stream fit run to 10,000 steps, the batch odds
are 11.9 (4 st) and 118.5 (8 st). The one-stream log joint is flat from
step 2,000 at 4 st and from step 5,000 at 8 st, where it gains 5.1 after
step 3,000 but the Laplace estimate moves by 26: the peak's curvature, not
the fit (`data/O01/one_stream_10000_steps_*.txt`).

Leaky log odds (decision O10) from the online runs to convergence (lag
1 s), structure prior included (`data/O01/leaky_p50_lag1.txt`):

| Triplets | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| 4 st, τ 1 s | −3.3 | −1.3 | 1.8 | 4.0 | 5.2 | 6.6 |
| 4 st, τ 2.5 s | −3.3 | −1.5 | 2.3 | 5.7 | 8.2 | 11.1 |
| 4 st, τ 5 s | −3.3 | −1.5 | 2.4 | 6.4 | 9.7 | 13.4 |
| 8 st, τ 1 s | 5.5 | 23.0 | 31.0 | 36.9 | 39.7 | 41.7 |
| 8 st, τ 2.5 s | 8.0 | 30.4 | 45.6 | 59.0 | 68.9 | 77.6 |
| 8 st, τ 5 s | 9.0 | 33.5 | 52.4 | 70.4 | 85.5 | 99.8 |

The same from the 150-step online runs (`data/O01/leaky_s150_lag1.txt`),
whose one-stream fits fall short:

| Triplets | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| 4 st, τ 1 s | −6.4 | −5.6 | −0.5 | 2.4 | 3.7 | 4.1 |
| 4 st, τ 2.5 s | −4.4 | −3.5 | 2.6 | 7.1 | 10.0 | 12.3 |
| 4 st, τ 5 s | −3.6 | −2.5 | 4.2 | 9.6 | 13.7 | 17.4 |
| 8 st, τ 1 s | 58.3 | −24.3 | −7.9 | −10.5 | −11.2 | −19.0 |
| 8 st, τ 2.5 s | 102.7 | 36.2 | 67.7 | 79.0 | 91.9 | 92.3 |
| 8 st, τ 5 s | 118.9 | 63.7 | 107.2 | 131.7 | 158.2 | 171.0 |

### Lag and window

Online, each window fitted to convergence (decision O9), log odds at the
end of each triplet, and the leaky odds (τ 2.5 s) at 6 triplets
(`data/O01/st*_p50_*.txt`):

| Run | 1 | 2 | 3 | 4 | 5 | 6 | leaky at 6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 st, lag 0.5 s | −3.2 | −0.4 | 9.3 | 17.9 | 27.3 | 35.8 | 23.5 |
| 4 st, lag 1 s | −3.3 | −1.6 | 2.6 | 7.1 | 11.4 | 16.3 | 11.1 |
| 4 st, lag 2 s | −3.3 | −1.5 | 1.4 | 5.0 | 9.2 | 5.5 | 1.1 |
| 8 st, lag 0.5 s | 17.6 | 45.3 | 87.5 | 122.5 | 158.7 | 193.8 | 116.7 |
| 8 st, lag 1 s | 10.0 | 37.1 | 60.5 | 84.9 | 108.1 | 131.9 | 77.6 |
| 8 st, lag 2 s | 10.0 | 37.1 | 57.9 | 71.8 | 101.9 | 125.7 | 73.7 |
| 8 st, lag 1 s, 10 ms windows | 29.2 | 40.3 | 64.3 | 88.2 | 111.5 | 135.9 | 76.1 |
| 8 st, lag 1 s, 100 ms windows | 17.0 | 36.6 | 59.1 | 82.4 | 105.5 | 129.2 | 78.3 |

Windows are 50 ms unless named.

![O01-lag-window](plots/O01-lag-window.svg)

*Online log odds after each triplet by lag (50 ms windows) and, at 8 st
with a 1 s lag, by window length.*

- **A shorter lag gives a steeper buildup.** With a 0.5 s lag the odds at
  6 triplets are twice those with 1 s (35.8 against 16.3 at 4 st, 193.8
  against 131.9 at 8 st). The one-stream past is frozen sooner, so each
  new A–B jump is paid for again instead of being absorbed by revising
  the whistle. A 2 s lag is close to 1 s, except where noted below.
- **Window length barely matters after the first triplet.** At 8 st the
  10, 50 and 100 ms runs are within 7 of each other from triplet 2 on,
  and the leaky odds at 6 triplets within 3 (76.1, 77.6, 78.3). They
  differ at triplet 1 (29.2, 10.0, 17.0), where the fits of the first
  tones depend on how much of each tone the first window held.
- **The two drops with a 2 s lag are the Hessian floor.** At 4 st the
  odds fall from 9.2 to 5.5 at 6 triplets: in the last one-stream window
  a direction of the posterior had no curvature and was floored, and
  that window's term came out 8.8 above the 1 s run's. A floored term is
  undone by the next window's, as at 2.60 s (+8.5, then −8.2 at 2.65 s),
  but after the last window there is none. At 8 st the dip at 4 triplets
  (71.8 against 84.9 with 1 s) comes mostly from three floored one-stream
  windows in a row (1.95 to 2.05 s), whose terms add 9.8 to one stream
  over the 1 s run from 1.6 to 2.05 s.
- **Events must not enter on their ramp alone.** First run with 10 ms
  windows, a tone's event entered the scene as soon as its onset had
  arrived, with only its 10 ms ramp heard. The fit then pushed the
  event's timing off the tone (the A whistle's rest became 0.45 s instead
  of 0.2 s) and never pulled it back, and the log odds fell to −413 at 6
  triplets (`data/O01/st8_w10_p50_lag1_ramp_entry.txt`). Lowering the
  stopping tolerance from 1 to 0.2 did not help. Events now enter once
  20 ms of their tone has arrived (`--heard`). The 50 and 100 ms runs are
  unaffected: on these stimuli every event entered with at least 25 ms of
  its tone heard.
- **Time per window** (cloud CPU, s, one stream / two streams): lag
  0.5 s 27 / 26 (4 st), 49 / 26 (8 st); lag 1 s 35 / 42, 50 / 43; lag 2 s
  52 / 74, 69 / 75; at 8 st, lag 1 s, 10 ms windows 28 / 43 (300 windows),
  100 ms 58 / 41 (36 windows, triplet ends included). Per second of sound
  and hypothesis, 10 ms windows cost about 3 to 5 times 50 ms windows, and
  100 ms windows about 30% less: most of the time is each window's
  Hessian, whatever the window's length. The one-stream fit took up to
  1556 Adam steps in a window (8 st, lag 0.5 s), and with 10 ms windows
  reached the cap of 2000 once; two streams took at most 79 with 50 ms
  windows and 210 with 10 ms.

Checks, from the same outputs:

- **The window terms add up.** With no lag, the online odds equal the
  batch Laplace odds at the online run's own values, to 0.01 at every
  triplet (`batch@online` column), as they must by construction.
- **Freezing costs little here.** With a 1 s lag the online odds differ
  from the batch Laplace odds at the same values by at most 2.3 (4 st)
  and 22.5 (8 st).
- **The two-stream fits agree everywhere**: batch at 300 and 3000 steps
  and both online runs are within 3.5 of each other at every triplet.
- **The one-stream fits do not.** At 6 triplets the one-stream log joint
  is −62223 after 300 steps and −61889 after 3000 (4 st), −66464 and
  −61991 (8 st). One whistle has to follow the A–B jumps against a prior
  with a 2.5 s lengthscale, and the fit climbs slowly.
- **Online one-stream fits to convergence**, at 6 triplets: 2 below the
  10,000-step batch at 4 st, 11 below at 8 st; at 1 triplet 0.4 below and
  4 below the 3000-step batch. Windows took 61 Adam steps on average for
  two streams (at most 68) and 179 (4 st) and 378 (8 st) for one stream
  (at most 466 and 1043).
- **Online one-stream fits, 150 steps per window**, at 6 triplets: 11
  below the 3000-step batch at 4 st, 200 below at 8 st (log joint plus structure);
  the two-stream fits are within 3 of the batch.
- **Time** on the cloud CPU (2 threads each, two runs at once), for the
  3.05 s sequence: online no lag 2214 s (one) and 4450 s (two), lag 1 s
  1052 and 2040 s; with 150 steps per window and lag 1 s 1787 and 5368 s;
  to convergence with lag 1 s 2074 (4 st) and 3026 s (8 st) for one,
  2537 and 2572 s for two;
  batch at 6 triplets with 3000 steps 652 and 797 s.
  Most of the online time is the Hessian of each window.

## Listen

Sounds and cochleagrams as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V7). Each cochleagram is the model's own time-frequency
picture of the sound (BASS's FFT cochleagram: 64 channels from 20 to
9423 Hz, 25 ms windows every 10 ms), the representation the likelihood
compares, colored from dark purple at the 20 dB floor (invisible to the
model) to yellow at 75 dB (20 dB above the 55 dB tones), the same on every
picture, and shows the whole 3.05 s. Every sound is a 16-bit FLAC file
(lossless compression: the same samples as a WAV file, about a tenth of
the size) at 20 kHz at one fixed gain for all files, so loudness
differences are the model's level differences; the 55 dB tones peak 45 dB
below full scale. On the project website each link has a player.

The stimuli are the 6-triplet sequences at 4 and 8 semitones. Both
hypotheses (**one stream**: one whistle source, a frequency-modulated
sinusoid, with all 18 tones as its events; **two streams**: one whistle
with the 12 A tones, w0, and one with the 6 B tones, w1) are run online
with **O02's current defaults**, not this page's 50 ms windows: 100 ms
windows, lag 1 s, each window fitted until it gains less than 1 over 50
Adam steps (at most 2000), the evidence every 0.5 s and at each triplet's
end, the past summarized (S4). The scene at the last window is rendered,
and each stream alone for two streams. The reruns give log odds of two
streams over one at 6 triplets of 16.6 (4 st) and 130.3 (8 st), against
16.62 and 130.33 in `data/O02/st4_w100_p50_lag1_e0.5_s4.txt` and
`st8_...`; each log posterior differs from the committed one by 0.06 to
0.11, from the machine. Each run took 3 to 6 min on one thread of the
cloud machine.

There are **no posterior draws** here (decision V4 cannot apply): the
online run's evidence is a Laplace estimate made window by window for the
log odds only, and it keeps no importance draws to pick from.

### 4 semitones

Log odds of two streams over one at 6 triplets: 16.6; the model favors two
streams.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 4 semitones, 6 triplets | ![4st-stimulus](sounds/O01/4st-stimulus.svg) | [4st-stimulus.flac](sounds/O01/4st-stimulus.flac) |
| One stream | ![4st-one-fit](sounds/O01/4st-one-fit.svg) | [4st-one-fit.flac](sounds/O01/4st-one-fit.flac) |
| Two streams | ![4st-two-fit](sounds/O01/4st-two-fit.svg) | [4st-two-fit.flac](sounds/O01/4st-two-fit.flac) |
| Two streams: the A stream (w0) alone | ![4st-two-fit-w0](sounds/O01/4st-two-fit-w0.svg) | [4st-two-fit-w0.flac](sounds/O01/4st-two-fit-w0.flac) |
| Two streams: the B stream (w1) alone | ![4st-two-fit-w1](sounds/O01/4st-two-fit-w1.svg) | [4st-two-fit-w1.flac](sounds/O01/4st-two-fit-w1.flac) |

### 8 semitones

Log odds of two streams over one at 6 triplets: 130.3; the model favors
two streams, by more than at 4 semitones.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 8 semitones, 6 triplets | ![8st-stimulus](sounds/O01/8st-stimulus.svg) | [8st-stimulus.flac](sounds/O01/8st-stimulus.flac) |
| One stream | ![8st-one-fit](sounds/O01/8st-one-fit.svg) | [8st-one-fit.flac](sounds/O01/8st-one-fit.flac) |
| Two streams | ![8st-two-fit](sounds/O01/8st-two-fit.svg) | [8st-two-fit.flac](sounds/O01/8st-two-fit.flac) |
| Two streams: the A stream (w0) alone | ![8st-two-fit-w0](sounds/O01/8st-two-fit-w0.svg) | [8st-two-fit-w0.flac](sounds/O01/8st-two-fit-w0.flac) |
| Two streams: the B stream (w1) alone | ![8st-two-fit-w1](sounds/O01/8st-two-fit-w1.svg) | [8st-two-fit-w1.flac](sounds/O01/8st-two-fit-w1.flac) |

### Prior draws

Twelve scenes drawn from the prior of each hypothesis, with the sources of
the 8 semitone sequence (one whistle with 18 events; two whistles with 12
and 6 events), seeds 0 to 11, not chosen; all could be rendered. Of the
three written as sounds, two-stream seed 1 was turned down by 16.5 dB to
avoid clipping.

One stream:

![prior draws, one stream](sounds/O01/prior-one-sheet.svg)

Two streams:

![prior draws, two streams](sounds/O01/prior-two-sheet.svg)

| Prior draw | One stream | Two streams |
| --- | --- | --- |
| Seed 0 | [prior-one-0.flac](sounds/O01/prior-one-0.flac) | [prior-two-0.flac](sounds/O01/prior-two-0.flac) |
| Seed 1 | [prior-one-1.flac](sounds/O01/prior-one-1.flac) | [prior-two-1.flac](sounds/O01/prior-two-1.flac) (turned down 16.5 dB) |
| Seed 2 | [prior-one-2.flac](sounds/O01/prior-one-2.flac) | [prior-two-2.flac](sounds/O01/prior-two-2.flac) |

Made by `tools/samples/online_samples.py` (`--stimuli`, `--priors`, then
`--semitones 4` and `8` with `--hypothesis one` and `two`) and
`tools/samples/listen_tables.py O01` for the tables. 0.5 MB in all.

## What it says

Odds here are [log odds](README.md#log-odds) of two streams over one.

- With fits run to (near) convergence, the batch odds rise with the number
  of triplets at both separations, faster at 8 st, and start near 0 at
  4 st: the shape of Fig. 8F. With 300 steps the rise was mostly the
  one-stream fit falling further behind on longer sequences.
- Online in one pass, with each window fitted until it stops improving
  and a 1 s lag, reproduces the batch curve: at 4 st −3.3 to 16.3 against
  −3.6 to 12.0, at 8 st 10.0 to 131.9 against 6.1 to 118.5, rising at
  every triplet, faster at 8 st. The differences are within the
  Laplace estimate's own sensitivity (26 at 8 st, 6 triplets) and mostly
  the one-stream fit being 2 to 11 short. With a fixed 30 or 150 steps
  per window, one stream fell far behind at the A–B jumps and the online
  odds were too high.
- The stopping rule puts the effort where the sound is surprising: one
  stream takes up to 1043 steps in a window and two streams never more
  than 68.
- Online is not yet cheaper than batch: 680 to 990 s of computing per
  second of sound per hypothesis with a 1 s lag, most of it in each
  window's Hessian. These are the costs before the speed-ups of
  [O02](O02-online-speed.md), which are now the tool's defaults.
- With the leaky decision (τ 2.5 s), the odds still rise over 6 triplets
  but more slowly each triplet, at 4 st from −3.3 to 11.1 and at 8 st
  from 8.0 to 77.6; with τ 1 s, 8 st levels off near 40.
- The lag, not the window, sets how fast the online odds build up: a
  0.5 s lag doubles the slope of a 1 s lag, while 10, 50 and 100 ms
  windows give the same curve after the first triplet. Online is
  cheapest with long windows, because each window's Hessian costs about
  the same whatever its length.
- The bookkeeping of the evidence over windows is exact, and a 1 s lag
  adds little error on this stimulus, although a toy model shows a lag
  shorter than the kernel's lengthscale can fail badly when the past is
  weakly observed (`tests/test_online.py`).
- Milestone (c)'s ABA map was first run with 300 steps too. The map now
  on [C02](scene-grammar.md#c02) runs the one-stream fits to convergence;
  C02's "Fit steps" section gives the 300-step values (at 6 semitones and
  100 ms, +48 with 300 steps against +97 converged).
- As [reference test 3](README.md#reference-tests) this is a **pass**:
  the pass rule asks for log odds that rise over the first seconds at 4
  and 8 st, and online (to convergence, 1 s lag) they rise at every
  triplet at both. Listeners in paper Fig. 8F report two streams more
  often over the same 3 s; the rule tests only the direction of the rise,
  not its size.

## Reproduce

These runs predate three changes of the tool's defaults: evidence every
0.5 s (since 2026-10-16), and 100 ms windows and the past summarized (both
since 2026-10-18), all from [O02](O02-online-speed.md). To reproduce them,
add `--evidence-every 0 --no-summarize-past`, and `--window 0.05` where no
window is given.

```
python tools/online/online_buildup.py --semitones 4 --triplets 6 --lag inf 1 \
    --batch-steps 300 > st4_w50_s30.txt
python tools/online/online_buildup.py --semitones 4 --triplets 6 --lag \
    --batch-steps 3000 > st4_batch3000.txt
python tools/online/online_buildup.py --semitones 4 --triplets 6 --lag 1 \
    --steps 150 > st4_w50_s150_lag1.txt
python tools/online/online_buildup.py --semitones 4 --triplets 6 --lag 1 \
    --steps 2000 --window-patience 50 > st4_w50_p50_lag1.txt
python tools/online/leaky_odds.py st4_w50_p50_lag1.txt st8_w50_p50_lag1.txt
python tools/online/online_buildup.py --semitones 4 --triplets 6 --lag 0.5 \
    --steps 2000 --window-patience 50 > st4_w50_p50_lag0.5.txt
python tools/online/online_buildup.py --semitones 8 --triplets 6 --lag 1 \
    --window 0.01 --steps 2000 --window-patience 50 > st8_w10_p50_lag1.txt
python tools/results_plots.py
```

and the same with `--semitones 8`, and likewise for the other lags and
windows (lag 2; `--window 0.1`). The run with events entering on their
ramp is `--heard 0`.

The 10,000-step one-stream fits came from a session script (Adam on the
6-triplet one-stream scene, log joint printed at checkpoints, then
Laplace), not committed; `--batch-steps 10000` is the tool's equivalent,
not run here.

## Open

- What makes each window's Hessian cheaper; this decides whether online
  can be cheaper than batch.
- Floored Hessian directions in single windows (the 2 s lag drops): a
  floor that is undone a window later suggests a better treatment of
  near-flat directions.
- With 10 ms windows and a stopping tolerance of 0.2, the one-stream run
  of the first triplet went wrong (window terms near −4000, four floored
  directions); not looked into.
- Whether 20 ms is the right time for an event to enter, and whether a
  real detector (milestone (c), decision C9) gives the same.
- Whether the Laplace estimate's sensitivity to curvature (26 at 8 st
  for a gain of 5) needs importance sampling or variational checks.
- One seed; whether 3000 steps is converged for every prefix (the
  6-triplet one-stream fits gained less than 4 between steps 2000 and 3000).
- Importance sampling and variational estimates are not run here; Laplace only.

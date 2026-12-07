# O02. Faster online inference

<!-- nav: Faster online inference -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** S1 and S2 checked (2026-10-15), S2 the online tool's default since 2026-10-16 (Cho); S3 tried in two forms, both failed its check, dropped; stopping-rule and window sweep run 2026-10-17; 100 ms windows the online tool's default since 2026-10-18 (Cho); S4 checked 2026-10-18 and the online tool's default since (Cho); S5 measured 2026-10-18.
**Paper target:** none; this is about cost, checked against
[O01](O01-online-buildup.md). **Code:** `src/sonore_infer/sources.py`
(`trajectory_event`), `src/sonore_infer/online.py` (`run_online`),
`tools/online/online_buildup.py`, `tools/online/online_cost.py`. Design:
[faster online inference](../docs/design/online-speed.md), decisions S1 to S6.

## Question

O01's online runs took about 1,000 s of computing per second of sound per
hypothesis. Do the speed-ups of the design make them faster without
changing the answer? Decision S6's rule: the online [log odds](README.md#log-odds) stay within 3
of O01's at every triplet, at 8 and then 4 semitones.

## Setup

O01's reference case: App. C.11's ABA sequence of 6 triplets, 8 or 4
semitones, lag 1 s, 50 ms windows, each window fitted until it gains less
than 1 over 50 Adam steps (at most 2000), events entering after 20 ms of
their tone. One [seed](README.md#seed), the cloud CPU (4 threads), as O01.

- **S1**: each event rendered over its own span instead of the whole sound
  so far. The waveform and gradients equal the old ones to rounding, which
  a test checks (`tests/test_sources_and_fit.py`); it is on by default.
- **S2**: the fit still every 50 ms, the [Laplace](README.md#laplace) [evidence](README.md#evidence) only every 0.5 s
  and at each triplet's end (`--evidence-every 0.5`), opt-in when these runs were made and
  the default of `online_buildup.py` since 2026-10-16.
- **S3**: each window fitted by L-BFGS instead of Adam, in two forms, both
  since removed from the code (branch history, commits 5e93e86 to
  the one before this page's): plain L-BFGS stopping once it gains less
  than 1 over 5 iterations, at most 200; then L-BFGS held near the
  window's start by a quadratic pull (radius 100 Adam learning rates),
  followed by the usual Adam fit from its point.

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz (no effect here: every tone is at 500 Hz or above).

Everything else as the default.

## Results

### S1 leaves every answer as it was

One online window of the 8-semitone case, before and after S1, median of 5,
in ms (Hessian in s) [`data/O02/online_cost_st8_before_s1.txt`,
`data/O02/online_cost_st8.txt`]:

| Sound so far | Hypothesis | Render | Adam step | Hessian |
|---|---|---|---|---|
| 1.05 s | one | 8.7 → 2.1 | 39 → 14 | 8.6 → 3.7 |
| 3.05 s | one | 52.9 → 6.8 | 184 → 36 | 49 → 12 |
| 3.05 s | two | 54.0 → 9.5 | 197 → 48 | 98 → 26 |

The O01 case rerun with S1 gives the same window terms as O01 to 0.01, and
log odds within 0.09 at every triplet (131.85 against 131.94 at 6
triplets) [`data/O02/st8_w50_p50_lag1.txt`]. Its windows took 2,592 s in all
against O01's 5,598 s; a test run shared the machine for part of it, so the
gain is if anything larger.

One cheap case of each earlier milestone, old and new code side by side on
the same machine [`data/O02/rerun/`]: the Laplace estimates are identical in
all three; the importance-sampling estimates differ by up to 4 log units,
as their sampling does from run to run.

| Case | Laplace log odds, old → new | Importance, old → new |
|---|---|---|
| (a) f0 200 Hz, harmonic 2, 8 % | −34.1 → −34.2 | −28.3 → −29.4 |
| (b) octave, 120 ms | −3.3 → −3.3 | −27.5 → −27.5 |
| (c) ABA, 6 semitones, 100 ms | 181.9 → 181.9 | unusable in both (one stream: ESS 1) |

The first run of (c) with S1 crashed: an importance sample drew an
infinite event duration, and the new span's end overflowed. Fixed in PR
#64 before any result was made with it.

### S2 passes S6 and takes a seventh of the time

![O02 speed agreement](plots/O02-speed-agreement.svg)

| Triplets | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| 8 st, O01 | 9.97 | 37.06 | 60.53 | 84.92 | 108.11 | 131.94 |
| 8 st, S1 and S2 | 9.97 | 37.03 | 60.91 | 85.63 | 108.97 | 132.98 |
| 4 st, O01 | −3.27 | −1.58 | 2.56 | 7.09 | 11.36 | 16.31 |
| 4 st, S1 and S2 | −3.27 | −1.60 | 2.91 | 7.84 | 12.45 | 17.52 |

[`data/O02/st8_w50_p50_lag1_e0.5.txt`, `data/O02/st4_w50_p50_lag1_e0.5.txt`]

The difference is at most 1.04 at 8 semitones and 1.21 at 4, inside S6's
3. It grows by about 0.2 to 0.4 per triplet, so longer sequences need the
check again. The windows took 835 s in all at 8 semitones (O01: 5,598) and
559 s at 4 (O01: 4,611), six to eight times less; the whole run took
1,108 and 833 s.

### S3 fails S6, in both forms

**Plain L-BFGS.** The online log odds at 6 triplets were −1.4 million
against O01's 132 [`data/O02/st8_w50_lbfgs_p5_lag1.txt`]. Tracing the first
windows of the one-stream run shows why. Each window's fit moves far along
directions that the sound heard so far hardly constrains: in the first
window, the event's log duration rose by 2.0 (its duration seven times) for
a gain of 1.5 in the log joint; later windows moved level deviations by 10
to 16 dB. When the next 50 ms arrive, the fit starts far from the tones
(log joint −16,969 at 0.2 s against −2,680 at the end of the window before)
and does not find its way back. Adam's small steps avoid this.

**L-BFGS held near the window's start, then Adam.** The pull stops the
drift, and Adam finishes on the true log joint, so each window ends at a
real mode. With S2 at 8 semitones [`data/O02/st8_w50_lbfgs_p50_lag1_e0.5.txt`]:

| Triplets | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| O01 | 9.97 | 37.06 | 60.53 | 84.92 | 108.11 | 131.94 |
| S1, S2 and S3 | 12.74 | 34.73 | 89.60 | 117.34 | 139.07 | 167.49 |

Off by up to 36. The two-stream fit is the same as with Adam alone (log
joint at the mode within 0.05 at every triplet's end); the one-stream fit
is worse (−62,054 against −61,998 at 3.05 s, and −31,346 against −31,316
at 1.55 s), so the odds for two streams are too high. L-BFGS lands the
one-stream whistle in a worse basin of the rugged timing landscape, which
Adam from the same start avoids. The time saved was 6% (1,043 s against
1,108 s): the one-stream fit took 19,772 evaluations of the log joint and
its gradient against Adam's 22,737, and the two-stream fit 7,065 against
3,756, because each L-BFGS iteration costs 3 to 5 evaluations in its line
search and the 50-step Adam floor still follows.

On one window from a fixed start, L-BFGS does fit better and in fewer
evaluations (on the test's toy window, log joint −5,824 after 10 iterations
and 31 evaluations against Adam's −5,837 after 40 steps), so the failure is
of fitting a sound that keeps arriving, where the one-stream whistle has to
jump to each B tone, not of the optimizer. Dropped (design S3's fallback
options (C) and (D) remain).

### Where the time goes now

With S1 and S2 at 8 semitones, the two-stream fit stops at the 50-step
floor of the stopping rule in nearly every window (3,696 steps over 60
windows), and the one-stream fit spends hundreds of steps at each B tone's
arrival (22,677 steps). The 12 Hessians per hypothesis take about 150 to
250 s of the 835 s. So the next levers are a stopping rule that can stop
below 50 steps (design S3 (D)), 100 ms windows (O01 found the window barely
matters, and it halves the floor), and S4.

### Shorter look-backs barely save time; 100 ms windows save a sixth

The stopping rule of O9 ends a window's fit once it gains less than 1 over
the last 50 Adam steps. Design S3 (D) and the end of the section above
asked whether a shorter look-back, at the same gain per step (tolerance
look-back/50), saves time without changing the answer, and whether 100 ms
windows do. Each run had S1 and S2, one at a time on the cloud CPU
[`data/O02/st{4,8}_w{50,100}_p{50,20,10,5}_lag1_e0.5.txt`; the look-back
50, 50 ms runs are the S2 runs above].
Each is `online_buildup.py --semitones S --triplets 6 --lag 1 --steps 2000
--window W --window-patience P --window-tolerance P/50`, plus
`--no-summarize-past` since S4 became the default.

Largest difference from O01's log odds over the 6 triplets, the log odds at
6 triplets minus the 10,000-step batch fit's (11.9 at 4 st, 118.5 at
8 st, from O01), and wall time:

| Window | Look-back | 4 st: max diff | 4 st: minus batch | 4 st: wall | 8 st: max diff | 8 st: minus batch | 8 st: wall |
|---|---|---|---|---|---|---|---|
| 50 ms | 50 | 1.21 | 5.6 | 833 s | 1.04 | 14.5 | 1,108 s |
| 50 ms | 20 | 1.46 | 5.9 | 889 s | **7.11** (1 triplet; else 1.09) | 14.5 | 1,020 s |
| 50 ms | 10 | 1.27 | 5.7 | 764 s | **9.70** | 19.4 | 983 s |
| 50 ms | 5 | **8.13** | 12.5 | 735 s | **39.73** | 29.3 | 984 s |
| 100 ms | 50 | 0.41 | 4.8 | 717 s | **7.06** (1 triplet; else 1.87) | 11.8 | 956 s |
| 100 ms | 20 | 0.75 | 4.4 | 687 s | **7.04** (1 triplet; else 1.52) | 12.2 | 931 s |
| 100 ms | 10 | **8.18** | 6.0 | 668 s | **10.61** | 17.7 | 879 s |
| 100 ms | 5 | **6.37** | 7.5 | 666 s | **11.24** | 24.7 | 833 s |

Bold: outside S6's 3.

- **The 7 at 1 triplet, 8 st, is a second basin, not the change.** Those
  runs give log odds of 17.0 to 17.1 at 1 triplet, where O01 gives 10.0;
  O01's own 100 ms run gives 17.0 there too
  [`data/O01/st8_w100_p50_lag1.txt`]. Against that run, 100 ms with
  look-back 50 is within 1.12 at every triplet, and with look-back 20
  within 1.53. It is the window-length effect O01 reported, up to 7.
- **Look-backs of 10 and 5 fail**, at 8 st with both windows and at 4 st
  with 100 ms windows (and look-back 5 with 50 ms).
- **The error, where it is large, mostly favors two streams**: the
  one-stream fit, stopped sooner, falls further behind each B tone. That is
  the direction design E7 of [order effects](../docs/design/order-effects.md)
  inferred: less compute, faster buildup. Exceptions are 100 ms with
  look-back 10 and 5 at 4 st, whose first triplet is 6 to 8 lower.
- **The 4 st crossing does not move**: the log odds turn positive at the
  third triplet in every run but 100 ms with look-back 5 (the second).
- **Every run sits above the 10,000-step batch fit**, as O01 did; the
  passing runs by 4 to 6 at 4 st and 12 to 15 at 8 st.

The look-back saves little because it is not where the time goes. With
look-back 5 the two-stream fit takes 300 Adam steps in all (look-back 50:
3,693) and still takes 175 s against 255 s: most of that is its 12
Laplace estimates. The one-stream fit's steps hardly fall (10,755 to
9,001 at 4 st, 22,677 to 20,474 at 8 st): it stops because it has
stopped gaining, not at the floor. 100 ms windows save 14 to 18% of the
wall time, from fewer windows. So the cheapest runs that pass S6 (against
O01's own 100 ms run at 8 st) are 100 ms windows with look-back 50 or 20,
about a sixth faster than now.

### S4 changes no answer and saves a sixth more, growing with the sound

With S4 (`--summarize-past`), the likelihood of the cochleagram's time
windows that only frozen latents and the trajectory means reach is
replaced by its second-order expansion in the means, taken when each
window joins that past; each step renders and compares only the rest, from
about the lag on (`run_online(summarize_past=True)`). The O01 case, 100 ms
windows, look-back 50, against the same runs without it from the sweep
above [`data/O02/st{8,4}_w100_p50_lag1_e0.5{,_s4}.txt`]:

| | Max diff from the run without S4 | Window time, without → with | Wall time, without → with |
|---|---|---|---|
| 8 st | 0.05 | 687 → 527 s | 956 → 803 s |
| 4 st | 0.07 | 452 → 369 s | 717 → 643 s |

The fits land at the same modes (one-stream log joint at 3.05 s within
0.02 of the run without S4). So S4 passes S6 wherever the runs without it
did. The gain grows with the sound: per Adam step of the one-stream fit at
8 st, including its share of the Laplace estimates, the time rose from 9
to 41 ms between 0.5 and 3 s without S4, and from 10 to 24 ms with it.
What still grows is, I infer, the prior, whose trajectories cover the whole
sound so far; I have not timed it separately.

### S5: Cho's GPU is slower than its CPU, in float64

Design S5 (B): the same code on Cho's PC (Ryzen 5 7600X3D, 6 threads; RTX
2070 SUPER), with `--device cuda` or `cpu` [`data/O02/s5/`]. One window of
the 8-semitone case, median of 5, ms (Hessian in s), next to the cloud
CPU's (4 threads, `data/O02/online_cost_st8.txt`):

| Sound so far | Hypothesis | Adam step: GPU / PC CPU / cloud | Hessian: GPU / PC CPU / cloud |
|---|---|---|---|
| 0.55 s | one | 23 / 8 / 59 | 2.5 / 0.7 / 1.4 |
| 1.05 s | two | 57 / 13 / 16 | 18 / 5.0 / 9.7 |
| 3.05 s | one | 98 / 27 / 36 | 19 / 6.6 / 12 |
| 3.05 s | two | 86 / 34 / 48 | 41 / 16 / 26 |

(The cloud's 59 ms at 0.55 s is likely a first-call cost; the other
cloud rows follow the PC CPU's.) The GPU is 2.5 to 4.5 times slower than the
PC's CPU at every size, and the PC's CPU 1.3 to 2 times faster than the
cloud's. The whole 8-semitone run with S4 on the GPU gives the same answer
(log odds within 0.15 of the cloud run at every triplet, the same modes)
in 1,288 s of windows against the cloud CPU's 528 s.

Why, I infer: each Adam step is many small operations on vectors of a few
thousand samples, each a separate GPU launch, and the fit reads the log
joint back every step; the 2070 also runs float64 at a small fraction of
its float32 rate. Design S5 (C), float32 for the fit, might change the
second but not the first; not tried. So the online runs stay on CPUs, and
the PC's CPU is the faster one for long jobs [inferred from the window
costs; no full run on the PC's CPU yet].

### The 4 and 8 st runs at a larger budget (2026-11-05)

O03 found that at Cusack et al.'s 4 st the usual budget (2000 steps,
patience 50) stops the one-stream fit short. The S4 runs above, rerun
with 6000 steps and patience 200 [`data/O02/budget/`], stay within 0.7 of
them at 4 st and 2.3 at 8 st at every triplet, inside S6's 3, so these
stimuli are not affected. Table in
[O03](O03-order-effects.md), section "Checked: 6 st, Beauvois & Meddis and O02 at the same budget".

## Listen

This page changes how fast the online runs are, not what they hear: its
stimuli are [O01](O01-online-buildup.md)'s, and its current defaults
(100 ms windows, each window fitted until it gains less than 1 over 50 Adam
steps, evidence every 0.5 s, the past summarized) are the ones O01's
Listen section runs. The stimuli, the online fits at 4 and 8 semitones
with each stream alone, and the prior draws are in
[O01's Listen section](O01-online-buildup.md#listen); its reruns reproduce
this page's `data/O02/st4_w100_p50_lag1_e0.5_s4.txt` and `st8_...` (log
odds 16.6 and 130.3 at 6 triplets).

## What is open

- What still grows with the sound under S4 (the prior, inferred). S3 (D)
  is answered above and dropped; S5 (C), float32 on the GPU, not tried.

## Reproduce

Rebuilt on 2026-11-01 from the settings the outputs' headers and this page's
setup record; the commands themselves were not recorded at the time and
have not been rerun. The runs predate today's defaults: S2 (evidence every 0.5 s) since
2026-10-16, 100 ms windows and S4 since 2026-10-18. The runs before S1
(`online_cost_st8_before_s1.txt`) and with L-BFGS (S3, dropped) need the
code of their time and cannot be made with today's tools.

```
# look-back and window sweep (S = 4, 8; W = 0.05, 0.1; P = 50, 20, 10, 5)
python tools/online/online_buildup.py --semitones 8 --triplets 6 --lag 1 --steps 2000 \
    --window 0.1 --window-patience 50 --window-tolerance 1 --no-summarize-past > st8_w100_p50_lag1_e0.5.txt
# S4 (today's default)
python tools/online/online_buildup.py --semitones 8 --triplets 6 --lag 1 --steps 2000 \
    --window-patience 50 > st8_w100_p50_lag1_e0.5_s4.txt
# before S2: evidence at every window
python tools/online/online_buildup.py --semitones 8 --triplets 6 --lag 1 --steps 2000 \
    --window 0.05 --window-patience 50 --evidence-every 0 --no-summarize-past > st8_w50_p50_lag1.txt
# cost per step and per Hessian; S5 adds --device cuda
python tools/online/online_cost.py --semitones 8 > online_cost_st8.txt
```

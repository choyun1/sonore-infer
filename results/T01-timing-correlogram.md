# T01. Mistuned harmonic with a correlogram term in the likelihood

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** first pass, one seed (2026-12-03). **Paper target:** none; the
reference is the listeners of Fig. 7D (left, Moore et al., 1986). **Design:**
[timing-likelihood.md](../docs/design/timing-likelihood.md), decisions T1 to
T7, §5 steps 2 to 4 (P06 not yet run). **Code:** PR
[#103](https://github.com/choyun1/sonore-infer/pull/103) (correlogram option),
PR [#117](https://github.com/choyun1/sonore-infer/pull/117) (warm start).

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).

The cochleagram keeps no timing. If the likelihood also compares a
correlogram (the per-channel autocorrelation of the half-wave rectified
gammatone output), does the model hear a mistuned harmonic as separate
at listeners' thresholds, about 1–5% of f0? And is the gain from timing,
or only from finer frequency, which the linear (unrectified) correlogram
also carries (T3)?

## Setup

- Stimuli and hypotheses as [A01](A01-gammatone-baseline.md): f0 100,
  200 and 400 Hz; harmonic 1, 2 or 3 mistuned; one harmonic source, or
  one plus a whistle. Today's main: whistle timing, trajectories and
  harmonic timing inferred, 30 Hz f0 floor.
- **Baseline** (step 2): the gammatone cochleagram alone (`--cochleagram
  gammatone`), A01's fitting (300 Adam steps), mistunings 0–30%.
- **Correlogram term** (T2 (A1)): lags 0–35 ms every 0.25 ms, 25 ms Hann
  windows every 10 ms, each window divided by its lag-0 value. A second
  Gaussian term with its own SD σ_r is added to the cochleagram's (10 dB).
  **Linear control** (T3): the same without rectification.
- **Calibration** (step 3, T5): σ_r chosen so that 200 Hz harmonic 1 lands
  at the listeners' threshold there (2.2%, geometric mean of 4). Run at
  σ_r 4, 6 and 9 for each term, 1–5%. Rectified: σ_r 4. Linear: σ_r 8,
  interpolated between 6 and 9 (not run at 8).
- **Held out** (step 4): the other 8 conditions with each calibrated term,
  at 1, 2, 3, 5 and 10%.
- Fits with a correlogram term: a warm start on the cochleagram alone,
  then both terms, Adam up to 6000 steps, stopping at a rise under 0.5 over
  1000 (`--tolerance 0.5 --steps 6000`). Evidence by Laplace and
  importance sampling (128). One job per mistuning, 8 at a time, on
  Cho's PC (1.0–2.8 h each).
- Listeners: Fig. 7D (left), read by pixel off the log axis, 3 or 4
  listeners per condition (values in `tools/results_plots.py`,
  `T01_LISTENERS`).

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- The gammatone cochleagram (§1.7), not the FFT cochleagram.
- The correlogram term added to the likelihood (§1.6): rectified with $\sigma_r$ = 4, or linear with $\sigma_r$ = 8; the baseline runs have no correlogram term.

Everything else as the default.

## Results

Thresholds, % of f0, Eqn 2 on the Laplace log odds. Rows with a floored
Hessian eigenvalue are **kept** here (`--keep-floored`), unlike the other
pages: 29 of the 80 held-out rows have one, mostly in the two-source fit
at the larger mistunings, where the sign is not in doubt. Importance
sampling is unusable in those rows (ESS 1, ±inf, or off by up to 10⁷);
elsewhere it agrees with Laplace. On the 1, 2, 3, 5, 10% grid Eqn 2 lands
on half steps (1.5, 2.5, 4.0, 7.5), so the thresholds are coarse.

| f0 (Hz) | Harmonic | Listeners (geometric mean) | Baseline | + rectified, σ_r 4 | + linear, σ_r 8 |
| --- | --- | --- | --- | --- | --- |
| 100 | 1 | 4.6 | 8.5 | 4.0 | 7.5 |
| 100 | 2 | 2.7 | 12.5 | 8.4 | over 10 |
| 100 | 3 | 2.3 | 21.1 | over 10 | 7.5 |
| 200 | 1 (fitted) | 2.2 | 5.4 | 2.5 | not run (σ_r 6: 1.5; 9: 2.5) |
| 200 | 2 | 1.9 | 8.5 | 2.5 | 2.5 |
| 200 | 3 | 1.6 | 13.4 | 4.0 | 4.0 |
| 400 | 1 | 1.7 | 4.0 | 1.0 (at the grid's floor) | 1.5 |
| 400 | 2 | 1.3 | 6.0 | 1.5 | 1.5 |
| 400 | 3 | 1.4 | 10.0 | 2.7 | 2.5 |

"Over 10": two sources never preferred on the grid. The calibration
used the interpolated zero crossing (rectified σ_r 4: 2.15%; linear σ_r 6:
1.72%, σ_r 9: 2.46%); Eqn 2 on the same rows gives 2.5, 1.5 and 2.5.

Calibration sweep at 200 Hz harmonic 1, Laplace log odds (two sources
minus one):

| Term | σ_r | 1% | 2% | 3% | 5% |
| --- | --- | --- | --- | --- | --- |
| none (baseline) | – | −15.0 | −27.5 | −20.9 | −0.9 |
| rectified | 4 | −40.4* | −8.6 | +50.7 | +207.8* |
| rectified | 6 | −21.0 | −25.7 | +3.8 | +89.5* |
| rectified | 9 | −18.0 | −24.0* | −12.1 | +39.4* |
| linear | 4 | −61.1 | +86.3 | +276.6 | +751.0 |
| linear | 6 | −23.6 | +9.3 | +93.5 | +327.4 |
| linear | 9 | −47.4 | −19.3 | +22.7 | +137.7 |

\* floored Hessian eigenvalue.

### In-tune control (0%)

Run afterwards (2026-12-04, 18 jobs, same settings) to check that the
model does not prefer two sources when nothing is mistuned. Laplace log
odds of two sources over one; a negative value means one source is
preferred, as it should be at 0%. The 1% value is repeated for comparison.

| f0 (Hz) | Harmonic | Rectified, 0% | Rectified, 1% | Linear, 0% | Linear, 1% | Baseline, 0% |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | 1 | −8.3 | −45.1* | +4.1* | −30.0 | −15.8 |
| 100 | 2 | −7.6 | −26.4 | −7.6 | −23.3 | −20.8 |
| 100 | 3 | −10.0 | −22.6 | −3.0* | −21.2 | −20.9 |
| 200 | 1 | −12.9 | −40.4* | −10.9 | not run | −17.7 |
| 200 | 2 | +2.5* | −19.8 | −4.7 | −20.2 | −12.1 |
| 200 | 3 | −8.3 | −22.7 | −6.4 | −22.6 | −20.5 |
| 400 | 1 | −18.5 | +4.5* | −9.3 | −5.7 | −7.0 |
| 400 | 2 | +9.7* | −25.2 | −6.1 | −24.1 | −11.5 |
| 400 | 3 | +10.1* | −45.7 | −4.1 | −38.9 | +5.8 |

\* floored Hessian eigenvalue.

- 14 of the 18 in-tune rows prefer one source. The 4 that prefer two
  sources (+2.5 to +10.1) all have a floored Hessian in the two-source fit,
  and their importance-sampling estimate is −inf or off by 10⁴ or more, so
  their Laplace value is not reliable. The baseline has one such row too
  (400/3, +5.8). These rows are not used for the thresholds above, which
  use 1–10% only; adding them would lower 200/2, 400/1, 400/2 and 400/3 by
  0.5 each, from rows we do not trust.
- At 400 Hz harmonic 1 with the rectified term, the only condition where
  two sources are preferred at 1%, the in-tune row is −18.5. So the +4.5 at
  1% is a rise caused by the mistuning, not a bias that is there at 0%;
  but the 1% row itself has a floored Hessian.
- **The log odds are not monotonic in mistuning.** In 15 of the 17
  condition and term pairs with both rows, the 1% row prefers one source
  more strongly than the 0% row, by 13 to 56 (the two exceptions are 400 Hz
  harmonic 1 with either term). The log evidence of two sources
  (logZ2) drops more from 0 to 1% than that of one source (logZ1): at
  100 Hz harmonic 1, rectified, logZ1 falls by 19 and logZ2 by 56.
  Two explanations were possible: (a) the Laplace estimate's width term
  changes between 0 and 1%, or (b) the two-source fit misses the whistle at
  small mistunings, so logZ2 is too low and the thresholds too high.

### Check of the dip (2026-12-05)

Run on 4 condition and term pairs (100 Hz harmonics 1 and 2 with the
rectified term, 200 Hz harmonic 2 and 400 Hz harmonic 3 with the linear
term), at 0 and 1%, each twice: with the usual warm start, and with the
two-source fits started directly with both terms, the whistle at the
mistuned frequency (`--two-source-start direct`). Each fit's whistle was
printed (`--report-fits`). Outputs in [`data/T01/dip-check/`](data/T01/dip-check).

- **The fit is not the cause.** Starting the whistle at the mistuned
  frequency never raised the Laplace logZ2: it was equal (within 0.2) or
  lower (by 4.8 to 20.7) in all 8 pairs. At 1% every fit put a whistle of 32 to
  63 dB near the mistuned component (100 Hz harmonic 1: 100.4 to 101.1 Hz,
  component at 101 Hz; 400 Hz harmonic 3: 1200.5 to 1210.2 Hz, component at
  1212 Hz). At 0% the whistle sat on the in-tune harmonic, at 2 to 18 dB
  after a warm start.
- **The dip comes from the Laplace width term (a).** Laplace log evidence
  = log joint at the mode + a term from the Hessian's determinant (the
  width of the posterior). At 100 Hz harmonic 1, rectified, warm start, the
  log joint at the mode is 206.5 higher for two sources than for one at 0%,
  and 212.2 higher at 1%: the fit advantage of two sources grows a little.
  But the two-source width term falls by 33 from 0 to 1%, while the
  one-source width term rises by 10, so the log odds fall from −8.3 to
  −45.1. A weak whistle on the harmonic (0%) leaves its frequency and level
  loosely determined, so its posterior is wide and the width term costs
  little; a loud whistle at a separate frequency (1%) is tightly
  determined, so its posterior is narrow and the width term costs more.
- **What this means for the thresholds.** They are not raised by failed
  fits. But every log odds in T01 is a difference of about +200 (the two
  sources' advantage in log joint at the mode) and about −210 (the
  difference in width terms), and the width term comes from the Laplace
  Hessian alone. Where that Hessian is floored (29 of 80 held-out rows),
  importance sampling disagrees with it. So the 1–4% thresholds are only as
  accurate as the Laplace width term, which has not been checked against an
  estimate that does not use the Hessian.

## Plots

![T01-thresholds](plots/T01-thresholds.svg)

*Thresholds per condition on a log axis, from [`data/T01/`](data/T01/)
(Laplace, floored rows kept). Points past 10% were never two sources on
the grid. Diamonds: listeners' geometric mean.*

## What it says

- **Both terms bring 200 and 400 Hz to the listeners.** Held out, all five
  conditions fall at 1–4%, within about a factor of 2 of the listeners
  (1.3–1.9%), where the cochleagram alone gave 4–13%.
- **100 Hz is still wrong.** Harmonics 2 and 3 need 7.5% or more (listeners
  2–3%), and the thresholds still rise with harmonic number, where the
  listeners' are flat. Only 100/1 with the rectified term (4.0%) is near
  the listeners (4.6%).
- **Timing is not shown to matter.** The rectified term and the linear
  control give the same thresholds at 200 and 400 Hz and split 100 Hz
  between them (rectified better at h1, linear at h3). So most of the
  gain can be had from finer frequency resolution alone (T3), as the
  probe suggested ([design §3](../docs/design/timing-likelihood.md#3-probe-how-much-each-representation-can-see-a-mistuned-harmonic)).
- One σ_r fitted at one condition carries to the other 200 and 400 Hz
  conditions without refitting, for both terms.

## Reproduce

```
python tools/bass/scene_mistuned_harmonic.py --f0 100 --harmonic 2 --cochleagram gammatone \
    --percents 0 1 2 3 5 7 10 15 20 30 > f0-100_h2.txt
python tools/bass/scene_mistuned_harmonic.py --f0 100 --harmonic 2 --cochleagram gammatone \
    --correlogram autocorrelation --sigma-r 4 --tolerance 0.5 --steps 6000 --percents 3 > p3.txt
python tools/bass/scene_mistuned_harmonic.py --f0 100 --harmonic 2 --cochleagram gammatone \
    --correlogram linear --sigma-r 8 --tolerance 0.5 --steps 6000 --percents 3 > p3_linear.txt
python tools/bass/mistuning_thresholds.py --keep-floored results/data/T01/heldout/*_autocorrelation_*.txt
```

Raw outputs: [`data/T01/baseline/`](data/T01/baseline) (step 2),
[`data/T01/sweep/`](data/T01/sweep) (step 3) and
[`data/T01/heldout/`](data/T01/heldout) (step 4) and
[`data/T01/in-tune/`](data/T01/in-tune) (the 0% control) and
[`data/T01/dip-check/`](data/T01/dip-check) (the check of the dip), transcribed from the PC's
outputs, one file per condition and term with the mistunings merged.

## Open

- The baseline was fitted with 300 Adam steps, the correlogram runs to
  convergence (up to 6000). A converged baseline was too slow to run on all
  9 conditions; the calibration's baseline row at 200/1 is from the same
  300-step fits.
- Many two-source fits have a flat direction (floored Hessian), more with
  the rectified term (22 of 40 rows) than the linear (7 of 40). Variational
  evidence was not run (too slow here).
- One seed, a coarse grid, and listener values read off a figure.
- The thresholds rest on the Laplace width term (Check of the dip, above).
  An evidence estimate that does not use the Hessian (variational, as in
  [A07](A07-variational-evidence.md), at reduced cost) on a few conditions
  would check it.
- Not yet run: P06's minor-third complex and P05's single Shepard tone as
  a no-harm check (§5 step 4; T6 needs a sine start phase in the renderer).

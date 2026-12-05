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
[`data/T01/heldout/`](data/T01/heldout) (step 4), transcribed from the PC's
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
- Not yet run: P06's minor-third complex and P05's single Shepard tone as
  a no-harm check (§5 step 4; T6 needs a sine start phase in the renderer).

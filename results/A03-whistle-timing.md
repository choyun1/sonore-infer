# A03. Whistle onset and duration inferred

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** done (2026-10-05). **Paper target:** Fig. 7D (right).
**Code:** PR [#12](https://github.com/choyun1/sonore-infer/pull/12), first on main at `12305f6`.

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).


In the paper every event's onset and duration are unknowns with a prior. In
A01 and A02 the whistle was given the stimulus's timing for free. How much
does paying for it change the thresholds?

## Setup

As A02 (calibrated FFT cochleagram), plus: the whistle's onset (uniform over
the scene) and log duration (Student-t from the normal-gamma prior of
Table A.1) are inferred. Cosine component phases. Mistuning on a 25-level
grid (0 1 2 3 4 5 6 7 8 9 10 12 14 16 18 20 22 24 26 28 30 35 40 45 50).

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- The FFT cochleagram with each channel calibrated (`bass_gain=False`), not BASS's gain.
- Frequency and level constant over the sound (no trajectories).
- The harmonic source's onset and duration given (the stimulus's), not inferred.
- The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz.
- The structure prior without the $n!$ labelings (added 2026-10-11): two sources' log odds against one are 0.69 lower than they would be now.

Everything else as the default.

## Results

Thresholds, % of f0 (`data/A03/thresholds.txt`). 5 rows left out.

| f0 (Hz) | Harmonic | Paper's model (by eye) | A02 | A03, Laplace | A03, importance sampling |
| --- | --- | --- | --- | --- | --- |
| 100 | 1 | about 45 | 12.2 | 15.0 | 14.9 |
| 100 | 2 | n.m. | 39.5 | n.m. | n.m. |
| 100 | 3 | n.m. | 41.6 | n.m. | n.m. |
| 200 | 1 | about 10 | 5.6 | 7.4 | 7.2 |
| 200 | 2 | about 20 | 11.1 | 13.5 | 13.2 |
| 200 | 3 | about 21 | 17.8 | 22.8 | 22.4 |
| 400 | 1 | about 5 | 2.6 | 3.6 | 3.5 |
| 400 | 2 | about 10 | 6.5 | 7.9 | 7.7 |
| 400 | 3 | about 13 | 9.5 | 12.9 | 12.6 |

## Plots

![A03-whistle-timing](plots/A03-whistle-timing.svg)

*Posterior probability of two sources against mistuning, per condition, from the kept rows in [`data/A03/`](data/A03/) (Laplace estimate). The solid green line is our threshold (Eqn 2); the dashed line is the paper's model, read by eye. Left-out rows are not plotted.*

## What it says

Inferring the whistle's timing lowers the two-source evidence by about 10
log units (median over the 189 rows A02 and A03 share: −10.7 in H2's Laplace
estimate; a direct comparison of the two data folders). Every threshold
rises. 7 of 9 conditions are now within about 3 points of the paper's
model, counting 100 Hz harmonics 2 and 3, which become not measurable as in
the paper. Still off: 100 Hz harmonic 1 (15.0 against about 45) and
200 Hz harmonic 2 (13.5 against about 20).

## Reproduce

Not re-run on today's main.

```
python tools/bass/compare_mistuned_harmonic.py --f0 100 --harmonic 1 --cochleagram fft-calibrated \
    --whistle-timing inferred --percents 0 1 2 3 4 5 6 7 8 9 10 12 14 16 18 20 22 24 26 28 30 35 40 45 50
python tools/bass/mistuning_thresholds.py results/data/A03/f0-*.txt
```

Raw outputs: [`data/A03/`](data/A03/).

## Open

- 100 Hz harmonic 1 and 200 Hz harmonic 2 (taken up in A04 to A06).

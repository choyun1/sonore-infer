# A04. BASS's uncalibrated channel gain

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** done (2026-10-06). **Paper target:** Fig. 7D (right).
**Code:** PR [#13](https://github.com/choyun1/sonore-infer/pull/13), first on main at `ceccaee`.

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).


BASS's FFT cochleagram divides magnitudes by the FFT length and does not
calibrate each channel. Run through BASS's own code, a 60 dB tone reads
about 47 dB at 100 Hz and about 56 dB at 3 kHz, closer to the 20 dB floor at
low frequencies. Does matching that change the thresholds?

## Setup

As A03, with the FFT cochleagram's gain left uncalibrated, as in BASS. This
became the default on 2026-10-06 (Cho's choice).

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- Frequency and level constant over the sound (no trajectories).
- The harmonic source's onset and duration given (the stimulus's), not inferred.
- The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz.
- The structure prior without the $n!$ labelings (added 2026-10-11): two sources' log odds against one are 0.69 lower than they would be now.

Everything else as the default.

## Results

Thresholds, % of f0 (`data/A04/thresholds.txt`). 7 rows left out.

| f0 (Hz) | Harmonic | Paper's model (by eye) | A03 | A04, Laplace | A04, importance sampling |
| --- | --- | --- | --- | --- | --- |
| 100 | 1 | about 45 | 15.0 | 23.5 | 22.9 |
| 100 | 2 | n.m. | n.m. | n.m. | n.m. |
| 100 | 3 | n.m. | n.m. | n.m. | n.m. |
| 200 | 1 | about 10 | 7.4 | 7.6 | 7.4 |
| 200 | 2 | about 20 | 13.5 | 13.6 | 13.2 |
| 200 | 3 | about 21 | 22.8 | 22.1 | 22.0 |
| 400 | 1 | about 5 | 3.6 | 4.5 | 4.4 |
| 400 | 2 | about 10 | 7.9 | 7.7 | 7.6 |
| 400 | 3 | about 13 | 12.9 | 12.5 | 11.6 |

## Plots

![A04-bass-gain](plots/A04-bass-gain.svg)

*Posterior probability of two sources against mistuning, per condition, from the kept rows in [`data/A04/`](data/A04/) (Laplace estimate). The solid green line is our threshold (Eqn 2); the dashed line is the paper's model, read by eye. Left-out rows are not plotted.*

## What it says

The gain moves 100 Hz harmonic 1 from 15.0% to 23.5% and barely changes the
rest. The 47 and 56 dB readings were measured with BASS's code on Cho's
machine and are recorded in PR #13, not in committed outputs here.

## Reproduce

`--cochleagram fft` (the default) is this cochleagram. Not re-run on
today's main.

```
python tools/bass/compare_mistuned_harmonic.py --f0 100 --harmonic 1 --whistle-timing inferred --percents 0 1 2 3 4 5 6 7 8 9 10 12 14 16 18 20 22 24 26 28 30 35 40 45 50
python tools/bass/mistuning_thresholds.py results/data/A04/f0-*.txt
```

Raw outputs: [`data/A04/`](data/A04/).

## Open

- 100 Hz harmonic 1 still about 20 points below the paper.

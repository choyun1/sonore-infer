# A08. Mistuned harmonic over ten seeds

<!-- nav: Ten seeds -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** done (2026-10-12). **Paper target:** Fig. 7D (right); the paper
averaged its model over 10 seeds. **Code:** `tools/run_seeds.py`, PRs
[#30](https://github.com/choyun1/sonore-infer/pull/30) and
[#33](https://github.com/choyun1/sonore-infer/pull/33); its comment
on the grid fixed in PR [#36](https://github.com/choyun1/sonore-infer/pull/36).
The same run covers milestone (b) in [B04](B04-two-notes-seeds.md).

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).

A07's [thresholds](README.md#threshold) come from one
[seed](README.md#seed). Do ten seeds change them, and is the gap at
[100 Hz h1](README.md#condition) (A07: 25%, against about 45% in the
paper and 40% from BASS's own code, [A06](A06-bass-own-code.md)) seed
noise? This page is [reference test 1](README.md#reference-tests): its
thresholds are the model's answer for the mistuned harmonic.

## Setup

A07's model and settings (300 Adam steps, [variational](README.md#variational)
evidence with 2000 steps, likelihood SD 10 dB), on A07's four conditions, seeds 0 to 9, all on
Cho's PC. The fits are deterministic, so the seed changes only the
sampling in the evidence estimates.

The run used mistunings of 0 to 30% in steps of 5, not the paper's grid
(0, 5, 10, 20, 30, 40, 50); `run_seeds.py` wrongly called it the paper's
until PR #36. Every condition has crossed well before 30% (mean
[log odds](README.md#log-odds) of two sources, a harmonic source plus a
whistle at the mistuned component, over one harmonic source: +8 to +106
there), so thresholds can also be read on the paper's points up to 30%.

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz.

Everything else as the default.

## Results

Thresholds (% of f0) from the mean log odds over ten seeds, variational
importance estimate (`data/A08/summary.txt`; the thresholds from the ELBO
agree within 0.5). [BASS's rule](README.md#bass-rule) is from the local
averaging script, as in A06. "5% grid" uses all of this run's mistunings
(0 to 30% in steps of 5); "paper's points to 30%" uses only those that are
also on the paper's grid (0, 5, 10, 20, 30).

| Condition | 5% grid, Eqn 2 | Per seed, Eqn 2 | Paper's points to 30%, Eqn 2 / BASS's rule | A07 (one seed) | BASS's code (A06) | Paper (Fig. 7D, by eye) |
| --- | --- | --- | --- | --- | --- | --- |
| 100 Hz h1 | 27.4 | 24.5–27.5 | 25 / 30 | 25 / 30 | 39.6 / 40 | about 45 |
| 200 Hz h2 | 12.6 | 12.5–14.1 | 15 / 20 | 15 / 20 | 14.8 / 20 | about 20 |
| 200 Hz h3 | 22.5 | 20.7–22.5 | 24.9 / 30 | 25 / 30 | | about 21 |
| 400 Hz h3 | 12.5 | 12.5 | 15 / 20 | 15 / 20 | | about 13 |

Per mistuning, the log odds vary by an SD of 0.4 to 3.7 between seeds,
with one 7.8 (100 Hz h1 at 0%, far below zero).

## Plots

![A08-ten-seeds](plots/A08-ten-seeds.svg)

*Log odds of two sources over one against mistuning, from [`data/A08/summary.txt`](data/A08/summary.txt) and [`data/A07/`](data/A07/). Bars are ± 1 SD over seeds. Above zero favors two sources.*

## Listen

This page has no sounds of its own. It reruns [A07](A07-variational-evidence.md)
with seeds 0 to 9, and the fits are deterministic: the seed changes only
which draws the evidence estimates sample. So every seed has the same best
fits as A07's seed 0, and those, with their stimuli, posterior draws (from
seed 0's variational importance draws) and prior draws, are in
[A07's Listen section](A07-variational-evidence.md#listen) (100 Hz with
harmonic 1 mistuned by 0, 20 and 30% of f0). Another seed's two posterior
draws would be two other draws from the same posterior approximation.

## What it says

- On the paper's points, the ten-seed thresholds equal A07's one-seed
  thresholds in all four conditions, by both rules. On the 5% grid they
  differ from A07's by up to 2.4 points (100 Hz h1: 27.4 against 25).
- Between seeds, a threshold on the 5% grid ranges by at most 3 points
  (24.5 to 27.5 at 100 Hz h1), less than one step of the paper's grid
  (5 to 10 points). So the grid, not the seed, limits how precisely the
  threshold is known.
- The 100 Hz h1 gap to the paper's model (25–30% against 40 in BASS's code
  and about 45 in the paper) is larger than the seed range, so it is not
  seed noise.
- Against listeners, whose thresholds are about 1–5% of f0 across these
  conditions (Moore, Glasberg & Peters, 1986, as shown in paper Fig. 7D,
  by eye), every threshold here is at least 2.5 times higher (the lowest,
  12.5%, against 5%). As reference test 1 this is a **miss**: the pass
  rule asks for 100 Hz h1 within 2x of listeners' value, and 27.4% is
  more than 5 times the highest listener value.

## Reproduce

```
python tools/run_seeds.py --out seeds_out --seeds 0 1 2 3 4 5 6 7 8 9
```

`data/A08/summary.txt` is made by a local averaging script (`average.py`,
in the project files with the 550 raw outputs, 2.2 MB), not committed
because it also computes BASS's threshold rule.

## Open

- Same seed, same code on two machines differs by more than the seed noise
  in a few cells (in (a): 200 Hz h3 at 10%, 400 Hz h3 at 5% and 20%, where
  the variational log odds move by 1 to 7). See [B04](B04-two-notes-seeds.md).
  The determinism measurement of design model-library K4 (PR #138) found
  the same: reruns on one machine are bit-identical, reruns on two
  machines are not, and the difference grows where an eigenvalue of the
  Hessian is floored or the importance sample is small.
- Mistunings above 30% were not rerun.

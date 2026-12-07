# A06. BASS's own code on two conditions

<!-- nav: BASS's own code -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** done (2026-10-07). **Paper target:** Fig. 7D (right).
**Code:** BASS (github.com/mcusi/bass at `48e3755`), run locally on Cho's
PC. BASS has no license, so none of its code, or our local fixes to it, is
in this repository; only its printed results are.

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).


A05 leaves two gaps: 100 Hz harmonic 1 and 200 Hz harmonic 2. Which come from
our model, and which from how the paper turned [evidence](README.md#evidence) into a [threshold](README.md#threshold)?

## Setup

- BASS's `full_enumerative` configuration (8000 [variational](README.md#variational) steps per
  hypothesis), [seed](README.md#seed) 0, one job at a time on an RTX 2070 SUPER; all 42 jobs
  finished (about 23 h).
- Stimuli: 100 Hz harmonic 1 and 200 Hz harmonic 2, the paper's 7 mistuning
  levels; hypotheses h, hw and hwq (harmonic; harmonic plus whistle; harmonic
  plus whistle plus noise).
- Log odds as in BASS's analysis: max(ELBO hw, ELBO hwq) − ELBO h.
- Thresholds by two rules: Eqn 2 as we read it, and the rule in BASS's
  analysis code, which snaps the threshold to a level or the midpoint between
  two levels.

## Model

Not this project's model: BASS's own code and model (`full_enumerative`), with its sigmoid ramps, noise sources, inferred GP $\sigma$ and $\ell$, and its own count of sources. See [methods.md](../docs/methods.md#the-model-at-a-glance) for how ours differs.

## Results

Thresholds, % of f0 (`data/A06/thresholds.txt`, which also lists every
ELBO). Ours is A05's full model on the same 7 levels.

| Condition | Paper's model (by eye) | BASS run, BASS's rule | BASS run, Eqn 2 | Ours, BASS's rule | Ours, Eqn 2 |
| --- | --- | --- | --- | --- | --- |
| 100 Hz, harmonic 1 | about 45 | 40 | 39.6 | 30 | 25.0 |
| 200 Hz, harmonic 2 | about 20 | 20 | 14.8 | 20 | 15.0 |

Ours by [BASS's rule](README.md#bass-rule) on all 9 conditions, 7 levels:
`data/A06/ours_bass_rule.txt`.

## Plots

![A06-bass-own-code](plots/A06-bass-own-code.svg)

*Log odds of two sources over one at the paper's 7 levels, from [`data/A06/thresholds.txt`](data/A06/thresholds.txt). Above zero favors two sources.*

## Listen

This page has no sounds of its own. Its fits were made by BASS's own code,
which has no license, so neither it nor sounds rendered by it are kept in
this repository (see the license note in [results/README.md](README.md)).
The same stimuli and hypotheses through our model are on two pages:
100 Hz with harmonic 1 mistuned by 0, 20 and 30% of f0 (stimulus, best
fits, each source alone, posterior and prior draws) in
[A07's Listen section](A07-variational-evidence.md#listen), and 200 Hz
harmonic 1 at 0, 8 and 20% in [A05's](A05-full-model.md#listen). Our
model's harmonic plus whistle hypothesis matches BASS's hw; BASS's hwq adds
a noise source that our model does not have.

## What it says

At 200 Hz harmonic 2, BASS's run and ours agree by both rules, and BASS's
rule gives the paper's value. So that gap was the threshold rule, not the
model. At 100 Hz harmonic 1, BASS's run gives 40 and ours 30 by the same
rule: that one is a real difference between the models.

## How the numbers were made

The ELBOs are BASS's `metrics.json` outputs. The Eqn 2 values apply
`sonore_infer.thresholds` to the [log odds](README.md#log-odds). The BASS-rule values come
from a local script in the project's files that re-implements BASS's
analysis rule; it is not committed, for the license reason above.

## Open

- One seed against the paper's 10. At 100 Hz harmonic 1 the 50% level swings
  back to one source (log odds −9.0), so more seeds would show whether 40
  holds.
- Which rule made the paper's figure: BASS's code suggests its own rule.
- Candidate causes of the 100 Hz harmonic 1 difference, untested: BASS
  infers the GP variance and lengthscale per sound, and its evidence is the
  log-mean-exp of all importance scores seen during training.

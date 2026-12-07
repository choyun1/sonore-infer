# A07. Variational evidence on the full model

<!-- nav: Variational evidence -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** done (2026-10-10). **Paper target:** Fig. 7D (right); the
paper's inference is variational (App. B). **Code:** PR [#20](https://github.com/choyun1/sonore-infer/pull/20),
first on main at `73da5f7`.

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).


Milestone (b) needed a more robust [evidence](README.md#evidence) estimate than [Laplace](README.md#laplace) (see B01).
Before using it there: does [variational](README.md#variational) evidence, as the paper estimates
it, change milestone (a)'s [thresholds](README.md#threshold)?

## Setup

A05's full model through the scene module, plus a variational fit: a
diagonal Gaussian in Laplace-whitened coordinates, fitted by the ELBO
(Adam, learning rate 0.01, 10 draws per step, 2000 steps), then importance
sampling from it. Four conditions at the paper's 7 levels.

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz.
- The structure prior without the $n!$ labelings (added 2026-10-11): two sources' [log odds](README.md#log-odds) against one are 0.69 lower than they would be now.

Everything else as the default.

## Results

Thresholds, % of f0, by four evidence estimates. All four agree in every
condition.

| Condition | Paper's model (by eye) | Eqn 2 | BASS's rule |
| --- | --- | --- | --- |
| 100 Hz, harmonic 1 | about 45 | 25 | 30 |
| 200 Hz, harmonic 2 | about 20 | 15 | 20 |
| 200 Hz, harmonic 3 | about 21 | 25 | 30 |
| 400 Hz, harmonic 3 | about 13 | 15 | 20 |

The four estimates are Laplace, [importance sampling](README.md#importance-sampling) from Laplace, the ELBO,
and importance sampling from the variational fit (the four log-odds
columns of each output in [`data/A07/`](data/A07/)). All 7 levels are used,
including 3 rows where a Laplace Hessian was floored. The Eqn 2 values are
`sonore_infer.thresholds` applied to those four columns (checked again
for this page). The BASS-rule values come from a local script in the
project's files that re-implements [BASS's rule](README.md#bass-rule), so it is not committed.
`tools/bass/mistuning_thresholds.py` does not read the extra columns and drops
floored rows, so it is not used here.

## Plots

![A07-variational-evidence](plots/A07-variational-evidence.svg)

*p(two) by four evidence estimates at the paper's 7 levels, from [`data/A07/`](data/A07/). The four lines mostly lie on top of each other.*

## Listen

Sounds and cochleagrams as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V7), made as on [A05](A05-full-model.md#listen) (the same
model and pictures: BASS's FFT cochleagram, 64 channels from 20 to
9423 Hz, 25 ms windows every 10 ms, colored from dark purple at the 20 dB
floor to yellow at 80 dB; 16-bit FLAC files at 20 kHz at one fixed gain,
so loudness differences are the model's level differences). On the project
website each link has a player.

The stimuli are 100 Hz with harmonic 1 mistuned by 0, 20 and 30% of f0:
the condition with the largest gap to the paper (A07's threshold 25%, the
paper's model about 45%), on two sides of A07's threshold. The hypotheses
are A05's, **one source** (a harmonic tone with 12 harmonics) and
**harmonic plus whistle**, fitted as on this page (300 Adam steps, then the
variational fit with 2000 steps, [seed](README.md#seed) 0). **Posterior draws** are two of
the variational evidence's 256 importance draws, picked with probability
proportional to their weights: this page's evidence estimate, so its draws
come from the variational fit rather than from the Laplace Gaussian as on
A05. The weights' effective sample size (1 / Σ w²) was 6.5 to 9.1 for one
source and 1.4 to 3.2 for harmonic plus whistle, so at 0 and 20% both
harmonic plus whistle picks are the same draw.

The refit's Laplace log odds match `data/A07/f0-100_h1.txt` within 0.1
(−17.3, −9.5 and 6.5 against −17.2, −9.5 and 6.6). Its variational log
odds (−17.3, −8.8 and 9.1) differ from the committed ones (−21.7, −12.8 and
9.9) by up to 4.4. That is within the seed-to-seed spread
[A08](A08-ten-seeds.md) measured for these log odds (SD over ten seeds 0.4
to 3.7 per mistuning, and 7.8 for this condition at 0%); the signs, and so the threshold between 20 and 30%, are the
same. The refit also runs with the current default 30 Hz floor of the
mean f0, where A07 used 87.5 Hz; neither 100 Hz fit is near either floor.

#### 100 Hz, harmonic 1 mistuned by 0% (in tune)

Log posterior odds of two sources over one: −17.3 (Laplace), −17.3 (variational importance); the model favors one source.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 0% mistuning | ![100-h1-0pct-stimulus](sounds/A07/100-h1-0pct-stimulus.svg) | [100-h1-0pct-stimulus.flac](sounds/A07/100-h1-0pct-stimulus.flac) |
| Best fit, one source | ![100-h1-0pct-one-fit](sounds/A07/100-h1-0pct-one-fit.svg) | [100-h1-0pct-one-fit.flac](sounds/A07/100-h1-0pct-one-fit.flac) |
| Posterior draw 1, one source | ![100-h1-0pct-one-posterior-0](sounds/A07/100-h1-0pct-one-posterior-0.svg) | [100-h1-0pct-one-posterior-0.flac](sounds/A07/100-h1-0pct-one-posterior-0.flac) |
| Posterior draw 2, one source | ![100-h1-0pct-one-posterior-1](sounds/A07/100-h1-0pct-one-posterior-1.svg) | [100-h1-0pct-one-posterior-1.flac](sounds/A07/100-h1-0pct-one-posterior-1.flac) |
| Best fit, harmonic plus whistle | ![100-h1-0pct-two-fit](sounds/A07/100-h1-0pct-two-fit.svg) | [100-h1-0pct-two-fit.flac](sounds/A07/100-h1-0pct-two-fit.flac) |
| Best fit, harmonic plus whistle: the harmonic source alone | ![100-h1-0pct-two-fit-h0](sounds/A07/100-h1-0pct-two-fit-h0.svg) | [100-h1-0pct-two-fit-h0.flac](sounds/A07/100-h1-0pct-two-fit-h0.flac) |
| Best fit, harmonic plus whistle: the whistle alone | ![100-h1-0pct-two-fit-w0](sounds/A07/100-h1-0pct-two-fit-w0.svg) | [100-h1-0pct-two-fit-w0.flac](sounds/A07/100-h1-0pct-two-fit-w0.flac) |
| Posterior draw 1, harmonic plus whistle | ![100-h1-0pct-two-posterior-0](sounds/A07/100-h1-0pct-two-posterior-0.svg) | [100-h1-0pct-two-posterior-0.flac](sounds/A07/100-h1-0pct-two-posterior-0.flac) |
| Posterior draw 2, harmonic plus whistle | ![100-h1-0pct-two-posterior-1](sounds/A07/100-h1-0pct-two-posterior-1.svg) | [100-h1-0pct-two-posterior-1.flac](sounds/A07/100-h1-0pct-two-posterior-1.flac) |

#### 100 Hz, harmonic 1 mistuned by 20% of f0 (below A07's threshold of 25%)

Log posterior odds of two sources over one: −9.5 (Laplace), −8.8 (variational importance); the model favors one source.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 20% mistuning | ![100-h1-20pct-stimulus](sounds/A07/100-h1-20pct-stimulus.svg) | [100-h1-20pct-stimulus.flac](sounds/A07/100-h1-20pct-stimulus.flac) |
| Best fit, one source | ![100-h1-20pct-one-fit](sounds/A07/100-h1-20pct-one-fit.svg) | [100-h1-20pct-one-fit.flac](sounds/A07/100-h1-20pct-one-fit.flac) |
| Posterior draw 1, one source | ![100-h1-20pct-one-posterior-0](sounds/A07/100-h1-20pct-one-posterior-0.svg) | [100-h1-20pct-one-posterior-0.flac](sounds/A07/100-h1-20pct-one-posterior-0.flac) |
| Posterior draw 2, one source | ![100-h1-20pct-one-posterior-1](sounds/A07/100-h1-20pct-one-posterior-1.svg) | [100-h1-20pct-one-posterior-1.flac](sounds/A07/100-h1-20pct-one-posterior-1.flac) |
| Best fit, harmonic plus whistle | ![100-h1-20pct-two-fit](sounds/A07/100-h1-20pct-two-fit.svg) | [100-h1-20pct-two-fit.flac](sounds/A07/100-h1-20pct-two-fit.flac) |
| Best fit, harmonic plus whistle: the harmonic source alone | ![100-h1-20pct-two-fit-h0](sounds/A07/100-h1-20pct-two-fit-h0.svg) | [100-h1-20pct-two-fit-h0.flac](sounds/A07/100-h1-20pct-two-fit-h0.flac) |
| Best fit, harmonic plus whistle: the whistle alone | ![100-h1-20pct-two-fit-w0](sounds/A07/100-h1-20pct-two-fit-w0.svg) | [100-h1-20pct-two-fit-w0.flac](sounds/A07/100-h1-20pct-two-fit-w0.flac) |
| Posterior draw 1, harmonic plus whistle | ![100-h1-20pct-two-posterior-0](sounds/A07/100-h1-20pct-two-posterior-0.svg) | [100-h1-20pct-two-posterior-0.flac](sounds/A07/100-h1-20pct-two-posterior-0.flac) |
| Posterior draw 2, harmonic plus whistle | ![100-h1-20pct-two-posterior-1](sounds/A07/100-h1-20pct-two-posterior-1.svg) | [100-h1-20pct-two-posterior-1.flac](sounds/A07/100-h1-20pct-two-posterior-1.flac) |

#### 100 Hz, harmonic 1 mistuned by 30% of f0 (above the threshold)

Log posterior odds of two sources over one: 6.5 (Laplace), 9.1 (variational importance); the model favors two sources.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 30% mistuning | ![100-h1-30pct-stimulus](sounds/A07/100-h1-30pct-stimulus.svg) | [100-h1-30pct-stimulus.flac](sounds/A07/100-h1-30pct-stimulus.flac) |
| Best fit, one source | ![100-h1-30pct-one-fit](sounds/A07/100-h1-30pct-one-fit.svg) | [100-h1-30pct-one-fit.flac](sounds/A07/100-h1-30pct-one-fit.flac) |
| Posterior draw 1, one source | ![100-h1-30pct-one-posterior-0](sounds/A07/100-h1-30pct-one-posterior-0.svg) | [100-h1-30pct-one-posterior-0.flac](sounds/A07/100-h1-30pct-one-posterior-0.flac) |
| Posterior draw 2, one source | ![100-h1-30pct-one-posterior-1](sounds/A07/100-h1-30pct-one-posterior-1.svg) | [100-h1-30pct-one-posterior-1.flac](sounds/A07/100-h1-30pct-one-posterior-1.flac) |
| Best fit, harmonic plus whistle | ![100-h1-30pct-two-fit](sounds/A07/100-h1-30pct-two-fit.svg) | [100-h1-30pct-two-fit.flac](sounds/A07/100-h1-30pct-two-fit.flac) |
| Best fit, harmonic plus whistle: the harmonic source alone | ![100-h1-30pct-two-fit-h0](sounds/A07/100-h1-30pct-two-fit-h0.svg) | [100-h1-30pct-two-fit-h0.flac](sounds/A07/100-h1-30pct-two-fit-h0.flac) |
| Best fit, harmonic plus whistle: the whistle alone | ![100-h1-30pct-two-fit-w0](sounds/A07/100-h1-30pct-two-fit-w0.svg) | [100-h1-30pct-two-fit-w0.flac](sounds/A07/100-h1-30pct-two-fit-w0.flac) |
| Posterior draw 1, harmonic plus whistle | ![100-h1-30pct-two-posterior-0](sounds/A07/100-h1-30pct-two-posterior-0.svg) | [100-h1-30pct-two-posterior-0.flac](sounds/A07/100-h1-30pct-two-posterior-0.flac) |
| Posterior draw 2, harmonic plus whistle | ![100-h1-30pct-two-posterior-1](sounds/A07/100-h1-30pct-two-posterior-1.svg) | [100-h1-30pct-two-posterior-1.flac](sounds/A07/100-h1-30pct-two-posterior-1.flac) |

#### Prior draws

Twelve scenes drawn from the prior of each hypothesis, with A05's sources
for 100 Hz (12 harmonics), seeds 0 to 11, none chosen. Seed 9 could not be
rendered (its f0 put the 12th harmonic above the Nyquist frequency, where
the spectrum prior is undefined). Of the three given as sounds, seed 2 was
turned down 45.7 dB to fit full scale (its harmonic source's level is drawn
at 115 dB).

One source:

![prior draws, one source](sounds/A07/prior-one-sheet.svg)

Harmonic plus whistle:

![prior draws, harmonic plus whistle](sounds/A07/prior-two-sheet.svg)

| Prior draw | One source | Harmonic plus whistle |
| --- | --- | --- |
| Seed 0 | [prior-one-0.flac](sounds/A07/prior-one-0.flac) | [prior-two-0.flac](sounds/A07/prior-two-0.flac) |
| Seed 1 | [prior-one-1.flac](sounds/A07/prior-one-1.flac) | [prior-two-1.flac](sounds/A07/prior-two-1.flac) |
| Seed 2 | [prior-one-2.flac](sounds/A07/prior-one-2.flac) (turned down 45.7 dB) | [prior-two-2.flac](sounds/A07/prior-two-2.flac) (turned down 45.7 dB) |

Made by `python tools/samples/mistuned_harmonic_samples.py --f0 100
--percents 0 20 30 --variational-steps 2000 --out results/sounds/A07` and
`tools/samples/listen_tables.py A07` for the tables; the files and a
manifest are in [`sounds/A07/`](sounds/A07/).

## What it says

The variational estimates give the same thresholds as Laplace here, so the
switch to variational evidence made for milestone (b) (two notes) does not
move milestone (a)'s results. The log odds differ most
where Laplace was invalid or large (200 Hz harmonic 3 at 50%: importance
sampling from Laplace +22578, from the variational fit +59).

## Fits run to convergence (2026-10-15)

The fits above stop after 300 Adam steps. In [C02](C02-aba-streaming.md) that
left an ABA one-stream fit far from its mode, so the same conditions were
rerun with each fit continuing until its log joint rose by less than 0.5 over
1000 steps (at most 15000), seed 0, on the same cloud machine, on a 0-30%
grid in steps of 5 (`data/A07/converged/`, `tools/run_seeds.py --seeds 0
--tolerance 0.5`, commit c3a2968).

Eqn 2 thresholds (%), Laplace / variational:

| Condition | 300 steps, shared points | Converged, shared points | Converged, 0-30% in 5s |
| --- | --- | --- | --- |
| 100 Hz, harmonic 1 | 25.0 / 25.0 | 25.0 / 25.2 | 27.4 / 25.2 |
| 200 Hz, harmonic 2 | 15.0 / 15.0 | 15.0 / 15.0 | 17.5 / 12.5 |
| 200 Hz, harmonic 3 | 25.0 / 25.0 | 25.0 / 24.9 | 22.8 / 22.5 |
| 400 Hz, harmonic 3 | 15.0 / 15.0 | 15.0 / 12.8 | 12.5 / 11.1 |

"Shared points" are the mistunings both runs have: 0, 5, 10, 20 and 30%.
On them only 400 Hz harmonic 3's variational threshold moves (by 2.2); the
finer grid moves the others by up to 2.5, the size of its step. Every log
odds at a shared point has the same sign as with 300 steps. Two values moved
by more than seed noise: 100 Hz harmonic 1 at 10%, variational −13.9 to
−28.9 (still one source), and at 25% the variational estimate failed (−inf;
Laplace −3.9). Milestone (a)'s conclusions do not depend on the 300-step
fits.

## Reproduce

```
python tools/bass/scene_mistuned_harmonic.py --f0 100 --harmonic 1 --variational-steps 2000
```

## Open

- Importance sampling's effective sample size stays low (mostly 1–8 of 128).
- GP variance and lengthscale are still fixed, not inferred as in the paper.
- Ten seeds of the same run: [A08](A08-ten-seeds.md). Kernel hyperparameters inferred: [C01](C01-kernel-inferred.md).

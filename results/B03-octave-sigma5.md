# B03. Octave with the likelihood SD at 5 dB

<!-- nav: Likelihood SD 5 dB -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** done (2026-10-10). **Paper target:** none (see
[B01](B01-two-notes-laplace.md)). **Code:** `tools/bass/compare_two_notes.py --sigma`,
PR [#24](https://github.com/choyun1/sonore-infer/pull/24) (`2ee4996`).
Design: [milestone (b)](../docs/design/milestone-b.md).

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).

In [B02](B02-two-notes-variational.md) the octave stays one source up to
240 ms. Is that because the likelihood's 10 dB SD (BASS's value) makes the
upper note's late +6 dB on the shared harmonics cheap to explain with one
source?

## Setup

As B02 (300 Adam steps, [variational](README.md#variational) [evidence](README.md#evidence) with 2000 steps, one [seed](README.md#seed)),
with the likelihood SD at 5 dB instead of 10 dB, for the octave at all 8
asynchronies and the 4 one-note controls.

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz.
- The structure prior without the $n!$ labelings (added 2026-10-11): two sources' [log odds](README.md#log-odds) against one are 0.69 lower than they would be now.
- Likelihood SD $\sigma_y$ = 5 dB, not 10 dB.
- $K$: every harmonic up to 2400 Hz.

Everything else as the default.

## Results

Log odds of two sources over the best one source, variational estimate,
ELBO in brackets (`data/B03/`, by `tools/bass/two_notes_summary.py`):

| Asynchrony (ms) | 0 | 10 | 20 | 40 | 80 | 120 | 160 | 240 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SD 10 dB (B02) | −33.6 | −33.1 | −28.3 | −27.0 | −26.3 | −23.4 | −25.4 | −21.9 |
| SD 5 dB | −65.0 (−80.0) | −57.5 (−73.5) | −54.7 (−70.7) | −45.2 (−72.4) | −20.2 (−44.2) | −12.6 (−36.7) | −12.3 (−26.5) | −8.2 (−17.2) |

Controls at 5 dB: 200 Hz −25.6, 282.8 Hz −19.0, 300 Hz −21.7, 400 Hz
−19.5; all one source, as at 10 dB.

## Plots

![B03-octave-sigma5](plots/B03-octave-sigma5.svg)

*Octave: log odds of two sources over the best one source, recomputed from [`data/B02/`](data/B02/) and [`data/B03/`](data/B03/) by `tools/bass/two_notes_summary.py`. Below zero is one source.*

## Listen

Sounds and cochleagrams as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V7), made as on [B04](B04-two-notes-seeds.md#listen): BASS's
FFT cochleagram (64 channels from 20 to 9423 Hz, 25 ms windows every 10 ms),
colored from dark purple at the 20 dB floor to yellow at 80 dB; 16-bit FLAC
files at 20 kHz at one fixed gain, so loudness differences are the model's
level differences. On the project website each link has a player.

Two stimuli: the octave with both notes together and with the upper note
240 ms late, the two ends of this page's asynchronies. The hypotheses are
**one note** (one harmonic source started at 200 Hz, the start that wins)
and **two notes**, fitted as on this page (300 Adam steps, variational
evidence with 2000 steps, likelihood SD 5 dB, seed 0) with `--sigma 5`.
**Posterior draws** are two of the variational evidence's 256 importance
draws, picked with probability proportional to their weights (effective
sample size 1.2 to 11.6).

The refit reproduces `data/B03/octave_0.txt` and `octave_0.24.txt`: log odds
of two notes over one, [Laplace](README.md#laplace) 22.8 and 36.8 against 22.2 and 35.2, and
variational −63.9 and −8.6 against −65.0 and −8.2 (the structure prior now
counts the labelings of two sources, 0.69 more for two notes). The
estimates disagree in sign here, as on the page: the Laplace estimate
favors two notes and the variational estimate one, so the sounds show the
fitted modes of both hypotheses rather than a single answer. All numbers
are in the manifests in [`sounds/B03/`](sounds/B03/).

### Octave, both notes together (0 ms)

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, octave, upper note 0 ms late | ![octave-0-stimulus](sounds/B03/octave-0-stimulus.svg) | [octave-0-stimulus.flac](sounds/B03/octave-0-stimulus.flac) |
| Best fit, one note (started at 200 Hz) | ![octave-0-one200-fit](sounds/B03/octave-0-one200-fit.svg) | [octave-0-one200-fit.flac](sounds/B03/octave-0-one200-fit.flac) |
| Posterior draw 1, one note | ![octave-0-one200-posterior-0](sounds/B03/octave-0-one200-posterior-0.svg) | [octave-0-one200-posterior-0.flac](sounds/B03/octave-0-one200-posterior-0.flac) |
| Posterior draw 2, one note | ![octave-0-one200-posterior-1](sounds/B03/octave-0-one200-posterior-1.svg) | [octave-0-one200-posterior-1.flac](sounds/B03/octave-0-one200-posterior-1.flac) |
| Best fit, two notes | ![octave-0-two-fit](sounds/B03/octave-0-two-fit.svg) | [octave-0-two-fit.flac](sounds/B03/octave-0-two-fit.flac) |
| Best fit, two notes: the lower note (h0) alone | ![octave-0-two-fit-h0](sounds/B03/octave-0-two-fit-h0.svg) | [octave-0-two-fit-h0.flac](sounds/B03/octave-0-two-fit-h0.flac) |
| Best fit, two notes: the upper note (h1) alone | ![octave-0-two-fit-h1](sounds/B03/octave-0-two-fit-h1.svg) | [octave-0-two-fit-h1.flac](sounds/B03/octave-0-two-fit-h1.flac) |
| Posterior draw 1, two notes | ![octave-0-two-posterior-0](sounds/B03/octave-0-two-posterior-0.svg) | [octave-0-two-posterior-0.flac](sounds/B03/octave-0-two-posterior-0.flac) |
| Posterior draw 2, two notes | ![octave-0-two-posterior-1](sounds/B03/octave-0-two-posterior-1.svg) | [octave-0-two-posterior-1.flac](sounds/B03/octave-0-two-posterior-1.flac) |

### Octave, upper note 240 ms late

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, octave, upper note 240 ms late | ![octave-240-stimulus](sounds/B03/octave-240-stimulus.svg) | [octave-240-stimulus.flac](sounds/B03/octave-240-stimulus.flac) |
| Best fit, one note (started at 200 Hz) | ![octave-240-one200-fit](sounds/B03/octave-240-one200-fit.svg) | [octave-240-one200-fit.flac](sounds/B03/octave-240-one200-fit.flac) |
| Posterior draw 1, one note | ![octave-240-one200-posterior-0](sounds/B03/octave-240-one200-posterior-0.svg) | [octave-240-one200-posterior-0.flac](sounds/B03/octave-240-one200-posterior-0.flac) |
| Posterior draw 2, one note | ![octave-240-one200-posterior-1](sounds/B03/octave-240-one200-posterior-1.svg) | [octave-240-one200-posterior-1.flac](sounds/B03/octave-240-one200-posterior-1.flac) |
| Best fit, two notes | ![octave-240-two-fit](sounds/B03/octave-240-two-fit.svg) | [octave-240-two-fit.flac](sounds/B03/octave-240-two-fit.flac) |
| Best fit, two notes: the lower note (h0) alone | ![octave-240-two-fit-h0](sounds/B03/octave-240-two-fit-h0.svg) | [octave-240-two-fit-h0.flac](sounds/B03/octave-240-two-fit-h0.flac) |
| Best fit, two notes: the upper note (h1) alone | ![octave-240-two-fit-h1](sounds/B03/octave-240-two-fit-h1.svg) | [octave-240-two-fit-h1.flac](sounds/B03/octave-240-two-fit-h1.flac) |
| Posterior draw 1, two notes | ![octave-240-two-posterior-0](sounds/B03/octave-240-two-posterior-0.svg) | [octave-240-two-posterior-0.flac](sounds/B03/octave-240-two-posterior-0.flac) |
| Posterior draw 2, two notes | ![octave-240-two-posterior-1](sounds/B03/octave-240-two-posterior-1.svg) | [octave-240-two-posterior-1.flac](sounds/B03/octave-240-two-posterior-1.flac) |

### Prior draws

The priors are the same as B04's (the likelihood and the fitting do not
change them), so the prior sheets and sounds are in
[B04's Listen section](B04-two-notes-seeds.md#prior-draws).

Made by `tools/samples/two_notes_samples.py --sigma 5 --out
results/sounds/B03` (one process per stimulus; 6 to 8 min per hypothesis)
and `tools/samples/listen_tables.py B03`.

## What it says

- At 5 dB the octave is still one source at every asynchrony up to 240 ms.
  The odds rise faster with asynchrony than at 10 dB (by 57 against 12
  over 0 to 240 ms) but do not cross zero.
- Halving the SD raises both sides of the trade. Two sources fit better at
  the mode by about 51 to 65 (13 to 20 at 10 dB), but the cost of the
  second source's parameters grows too: from mode to evidence two sources
  lose about 145 to 200 and one source about 85 to 89 (at 10 dB, 87 to 103
  and 53 to 55). So the 10 dB SD alone does not explain the octave.
- Looking inside single fits (`decompose.txt`, `channels.txt`): one source
  misfits by about 1 dB RMS over the cochleagram at 0 ms as at 240 ms. At
  240 ms it follows about half the 6 dB step with its level trajectory. At
  0 ms its misfit comes from the spectrum prior, which penalizes the
  alternating +6 dB even harmonics. These are readings of one fit each.

## Reproduce

```
for a in 0 0.01 0.02 0.04 0.08 0.12 0.16 0.24; do
  python tools/bass/compare_two_notes.py --variational-steps 2000 --sigma 5 \
      --interval octave --asynchronies $a > octave_$a.txt
done
python tools/bass/compare_two_notes.py --variational-steps 2000 --sigma 5 --controls > controls.txt
python tools/bass/two_notes_summary.py results/data/B03/octave_*.txt results/data/B03/controls.txt
```

The decomposition scripts (`decompose.py`, `channels.py`) are local, in the
project files next to the raw outputs; their outputs are in `data/B03/`.

## Open

- One seed, one fit per hypothesis; two-source fits start at the truth.
- Effective sample sizes are 1 to 7 of 256, so the ELBO is the safer
  guide; it agrees in sign everywhere.

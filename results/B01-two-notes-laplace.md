# B01. Two simultaneous notes, Laplace evidence (first pass)

<!-- nav: Laplace evidence -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** done (2026-10-07), **superseded by [B02](B02-two-notes-variational.md)**:
the octave's margins here are within Laplace's own run-to-run noise.
**Paper target:** none. The paper has no two-note experiment; the closest
are its simultaneous-grouping illusions (§3.1.2, Fig. 7) and onset
asynchrony (Fig. 7E–F, App. C.7), which use different stimuli, so no values
are compared. **Code:** stimuli PR [#16](https://github.com/choyun1/sonore-infer/pull/16), scene module
PR [#15](https://github.com/choyun1/sonore-infer/pull/15), tool `tools/bass/compare_two_notes.py` (on main since
PR [#23](https://github.com/choyun1/sonore-infer/pull/23), `121aab4`). Design: [milestone (b)](../docs/design/milestone-b.md).

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).


Can the model tell two harmonic notes sounding together from one note, and
how does that depend on the interval and on onset asynchrony?

## Setup

- Lower note 200 Hz; upper note at a tritone (282.8 Hz) with a falling
  spectrum (−6 dB per octave of harmonic number), a tritone with flat
  spectra, a just fifth (300 Hz) and an octave (400 Hz). Every harmonic up to
  2400 Hz at 60 dB; coinciding components add in phase.
- The upper note starts 0, 10, 20, 40 or 80 ms late and ends with the lower
  one (assumed; lower note 400 ms). Four controls play one note alone.
- Three hypotheses: one harmonic source (started at 200 Hz, at the upper f0
  and at 100 Hz; the best is kept), two harmonic sources, and one harmonic
  source plus a whistle for each upper component that is not a harmonic of
  200 Hz (8 at the tritones, 4 at the fifth, none at the octave).
- A05's full model (FFT cochleagram with BASS's gain, trajectories, all timing
  inferred). 3000 Adam steps per fit; [Laplace](README.md#laplace) and importance-sampling [evidence](README.md#evidence).

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz.
- The structure prior without the $n!$ labelings (added 2026-10-11): two sources' [log odds](README.md#log-odds) against one are 0.69 lower than they would be now.
- $K$: every harmonic up to 2400 Hz.

Everything else as the default.

## Results

Log posterior odds over the best one-source fit; positive favors the
alternative (`data/B01/summary.txt`, Laplace). `*` marks a value resting
on a fit with no true peak (floored Hessian), where Laplace is not valid.

Two sources vs one:

| Interval | 0 ms | 10 ms | 20 ms | 40 ms | 80 ms |
| --- | --- | --- | --- | --- | --- |
| Tritone, different spectra | 36.2 | 46.9* | 40.4 | 60.5* | 58.7* |
| Tritone | 26.9 | 31.4 | 32.7 | 40.0 | 52.6 |
| Just fifth | 70.2 | 70.6 | 75.9 | 84.0 | 77.3 |
| Octave | −4.9 | −6.6 | −15.7* | −7.4 | −5.7 |

Controls (one note split into two sources an octave apart, vs one): 200 Hz
−14.1, 282.8 Hz −1.5*, 300 Hz −19.7, 400 Hz +7.6*.

Harmonic plus whistles vs one: −104 to −179 at the tritones; −8.7 to +21.5
at the fifth, all but one resting on fits with no true peak.

## Plots

![B01-two-notes-laplace](plots/B01-two-notes-laplace.svg)

*Log odds of two sources over the best one-source fit (Laplace estimate), from [`data/B01/summary.txt`](data/B01/summary.txt). Above zero favors two notes.*

## Listen

Sounds and cochleagrams as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V7), made as on [B04](B04-two-notes-seeds.md#listen): BASS's
FFT cochleagram (64 channels from 20 to 9423 Hz, 25 ms windows every 10 ms),
colored from dark purple at the 20 dB floor to yellow at 80 dB; 16-bit FLAC
files at 20 kHz at one fixed gain, so loudness differences are the model's
level differences. On the project website each link has a player.

Three stimuli: the octave with both notes together and with the upper note
80 ms late (this page's longest asynchrony), and the just fifth with both
together. The hypotheses are this page's, keeping for **one note** only the
start that wins here (200 Hz for the octave, 100 Hz for the fifth); **two
notes** is two harmonic sources, and **note plus whistles** (fifth only) a
200 Hz harmonic source plus one whistle at each upper component that is not
a harmonic of 200 Hz. Each is fitted as on this page (3000 Adam steps, [seed](README.md#seed)
0), with `--steps 3000 --variational-steps 0`. **Posterior draws** are two
of the importance-sampling evidence's 128 draws from the Laplace Gaussian at
the mode, picked with probability proportional to their weights; the
weights' effective sample size (1 / Σ w²) was 1.0 to 6.9, so in every case
both picks are the same draw. For note plus whistles every weight but one is
negligible (its importance estimate is −19962434, as the page's own run
failed there too), so its posterior draws should be read as one draw near
the mode.

Laplace log odds against one note, refit against `data/B01/`: octave 0 ms,
two notes −4.4 against −4.9; octave 80 ms, −5.1 against −5.7; fifth 0 ms,
two notes 71.1 against 70.2, and note plus whistles 36.3 against 20.4. The
first three differ by the structure prior alone (it now counts the
labelings of sources, n!, added on 2026-10-11 after this page ran: 0.69 more
for two notes) plus 0.2 or less from the fits. Note plus whistles gains 3.18
from the same change (four whistles) and 12.4 from a better fit (Laplace
−10017.2 against −10029.6): its 542 parameters do not reach the same mode
on this run. All numbers are in the manifests in [`sounds/B01/`](sounds/B01/).

### Octave, both notes together (0 ms)

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, octave, upper note 0 ms late | ![octave-0-stimulus](sounds/B01/octave-0-stimulus.svg) | [octave-0-stimulus.flac](sounds/B01/octave-0-stimulus.flac) |
| Best fit, one note (started at 200 Hz) | ![octave-0-one200-fit](sounds/B01/octave-0-one200-fit.svg) | [octave-0-one200-fit.flac](sounds/B01/octave-0-one200-fit.flac) |
| Posterior draw 1, one note | ![octave-0-one200-posterior-0](sounds/B01/octave-0-one200-posterior-0.svg) | [octave-0-one200-posterior-0.flac](sounds/B01/octave-0-one200-posterior-0.flac) |
| Posterior draw 2, one note | ![octave-0-one200-posterior-1](sounds/B01/octave-0-one200-posterior-1.svg) | [octave-0-one200-posterior-1.flac](sounds/B01/octave-0-one200-posterior-1.flac) |
| Best fit, two notes | ![octave-0-two-fit](sounds/B01/octave-0-two-fit.svg) | [octave-0-two-fit.flac](sounds/B01/octave-0-two-fit.flac) |
| Best fit, two notes: the lower note (h0) alone | ![octave-0-two-fit-h0](sounds/B01/octave-0-two-fit-h0.svg) | [octave-0-two-fit-h0.flac](sounds/B01/octave-0-two-fit-h0.flac) |
| Best fit, two notes: the upper note (h1) alone | ![octave-0-two-fit-h1](sounds/B01/octave-0-two-fit-h1.svg) | [octave-0-two-fit-h1.flac](sounds/B01/octave-0-two-fit-h1.flac) |
| Posterior draw 1, two notes | ![octave-0-two-posterior-0](sounds/B01/octave-0-two-posterior-0.svg) | [octave-0-two-posterior-0.flac](sounds/B01/octave-0-two-posterior-0.flac) |
| Posterior draw 2, two notes | ![octave-0-two-posterior-1](sounds/B01/octave-0-two-posterior-1.svg) | [octave-0-two-posterior-1.flac](sounds/B01/octave-0-two-posterior-1.flac) |

### Octave, upper note 80 ms late

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, octave, upper note 80 ms late | ![octave-80-stimulus](sounds/B01/octave-80-stimulus.svg) | [octave-80-stimulus.flac](sounds/B01/octave-80-stimulus.flac) |
| Best fit, one note (started at 200 Hz) | ![octave-80-one200-fit](sounds/B01/octave-80-one200-fit.svg) | [octave-80-one200-fit.flac](sounds/B01/octave-80-one200-fit.flac) |
| Posterior draw 1, one note | ![octave-80-one200-posterior-0](sounds/B01/octave-80-one200-posterior-0.svg) | [octave-80-one200-posterior-0.flac](sounds/B01/octave-80-one200-posterior-0.flac) |
| Posterior draw 2, one note | ![octave-80-one200-posterior-1](sounds/B01/octave-80-one200-posterior-1.svg) | [octave-80-one200-posterior-1.flac](sounds/B01/octave-80-one200-posterior-1.flac) |
| Best fit, two notes | ![octave-80-two-fit](sounds/B01/octave-80-two-fit.svg) | [octave-80-two-fit.flac](sounds/B01/octave-80-two-fit.flac) |
| Best fit, two notes: the lower note (h0) alone | ![octave-80-two-fit-h0](sounds/B01/octave-80-two-fit-h0.svg) | [octave-80-two-fit-h0.flac](sounds/B01/octave-80-two-fit-h0.flac) |
| Best fit, two notes: the upper note (h1) alone | ![octave-80-two-fit-h1](sounds/B01/octave-80-two-fit-h1.svg) | [octave-80-two-fit-h1.flac](sounds/B01/octave-80-two-fit-h1.flac) |
| Posterior draw 1, two notes | ![octave-80-two-posterior-0](sounds/B01/octave-80-two-posterior-0.svg) | [octave-80-two-posterior-0.flac](sounds/B01/octave-80-two-posterior-0.flac) |
| Posterior draw 2, two notes | ![octave-80-two-posterior-1](sounds/B01/octave-80-two-posterior-1.svg) | [octave-80-two-posterior-1.flac](sounds/B01/octave-80-two-posterior-1.flac) |

### Just fifth, both notes together (0 ms)

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, just fifth, upper note 0 ms late | ![fifth-0-stimulus](sounds/B01/fifth-0-stimulus.svg) | [fifth-0-stimulus.flac](sounds/B01/fifth-0-stimulus.flac) |
| Best fit, one note (started at 100 Hz) | ![fifth-0-one100-fit](sounds/B01/fifth-0-one100-fit.svg) | [fifth-0-one100-fit.flac](sounds/B01/fifth-0-one100-fit.flac) |
| Posterior draw 1, one note | ![fifth-0-one100-posterior-0](sounds/B01/fifth-0-one100-posterior-0.svg) | [fifth-0-one100-posterior-0.flac](sounds/B01/fifth-0-one100-posterior-0.flac) |
| Posterior draw 2, one note | ![fifth-0-one100-posterior-1](sounds/B01/fifth-0-one100-posterior-1.svg) | [fifth-0-one100-posterior-1.flac](sounds/B01/fifth-0-one100-posterior-1.flac) |
| Best fit, two notes | ![fifth-0-two-fit](sounds/B01/fifth-0-two-fit.svg) | [fifth-0-two-fit.flac](sounds/B01/fifth-0-two-fit.flac) |
| Best fit, two notes: the lower note (h0) alone | ![fifth-0-two-fit-h0](sounds/B01/fifth-0-two-fit-h0.svg) | [fifth-0-two-fit-h0.flac](sounds/B01/fifth-0-two-fit-h0.flac) |
| Best fit, two notes: the upper note (h1) alone | ![fifth-0-two-fit-h1](sounds/B01/fifth-0-two-fit-h1.svg) | [fifth-0-two-fit-h1.flac](sounds/B01/fifth-0-two-fit-h1.flac) |
| Posterior draw 1, two notes | ![fifth-0-two-posterior-0](sounds/B01/fifth-0-two-posterior-0.svg) | [fifth-0-two-posterior-0.flac](sounds/B01/fifth-0-two-posterior-0.flac) |
| Posterior draw 2, two notes | ![fifth-0-two-posterior-1](sounds/B01/fifth-0-two-posterior-1.svg) | [fifth-0-two-posterior-1.flac](sounds/B01/fifth-0-two-posterior-1.flac) |
| Best fit, note plus whistles | ![fifth-0-whistles-fit](sounds/B01/fifth-0-whistles-fit.svg) | [fifth-0-whistles-fit.flac](sounds/B01/fifth-0-whistles-fit.flac) |
| Best fit, note plus whistles: the note (h0) alone | ![fifth-0-whistles-fit-h0](sounds/B01/fifth-0-whistles-fit-h0.svg) | [fifth-0-whistles-fit-h0.flac](sounds/B01/fifth-0-whistles-fit-h0.flac) |
| Best fit, note plus whistles: whistle w0 alone | ![fifth-0-whistles-fit-w0](sounds/B01/fifth-0-whistles-fit-w0.svg) | [fifth-0-whistles-fit-w0.flac](sounds/B01/fifth-0-whistles-fit-w0.flac) |
| Best fit, note plus whistles: whistle w1 alone | ![fifth-0-whistles-fit-w1](sounds/B01/fifth-0-whistles-fit-w1.svg) | [fifth-0-whistles-fit-w1.flac](sounds/B01/fifth-0-whistles-fit-w1.flac) |
| Best fit, note plus whistles: whistle w2 alone | ![fifth-0-whistles-fit-w2](sounds/B01/fifth-0-whistles-fit-w2.svg) | [fifth-0-whistles-fit-w2.flac](sounds/B01/fifth-0-whistles-fit-w2.flac) |
| Best fit, note plus whistles: whistle w3 alone | ![fifth-0-whistles-fit-w3](sounds/B01/fifth-0-whistles-fit-w3.svg) | [fifth-0-whistles-fit-w3.flac](sounds/B01/fifth-0-whistles-fit-w3.flac) |
| Posterior draw 1, note plus whistles | ![fifth-0-whistles-posterior-0](sounds/B01/fifth-0-whistles-posterior-0.svg) | [fifth-0-whistles-posterior-0.flac](sounds/B01/fifth-0-whistles-posterior-0.flac) |
| Posterior draw 2, note plus whistles | ![fifth-0-whistles-posterior-1](sounds/B01/fifth-0-whistles-posterior-1.svg) | [fifth-0-whistles-posterior-1.flac](sounds/B01/fifth-0-whistles-posterior-1.flac) |

### Prior draws

The priors are the same as B04's (the likelihood and the fitting do not
change them), so the prior sheets and sounds are in
[B04's Listen section](B04-two-notes-seeds.md#prior-draws).

Made by `tools/samples/two_notes_samples.py --steps 3000 --variational-steps 0
--out results/sounds/B01` (one process per stimulus, `--stimulus octave-0`,
`octave-80`, `fifth-0`; 2 to 5 min per hypothesis) and
`tools/samples/listen_tables.py B01`.

## What it says

Tritones and the fifth come out as two sources at every asynchrony,
synchronous included. The octave comes out as one source up to 80 ms, but
by margins (5 to 16) no larger than the Laplace estimate's own movement
between 300 and 3000 steps (up to about 15 for the same start). Many fits
had no true peak even after 3000 steps; the cause found was a rugged
likelihood in the f0 trajectory. This is why B02 switched to variational
evidence (Cho's choice, 2026-10-10).

## Reproduce

```
python tools/bass/compare_two_notes.py --interval octave --steps 3000 > octave.txt
python tools/bass/compare_two_notes.py --controls --steps 3000 > controls.txt
python tools/bass/two_notes_summary.py results/data/B01/*.txt
```

Raw outputs: [`data/B01/`](data/B01/). The 300-step pass is in the project's
files, not here.

## Open

- Superseded by B02.

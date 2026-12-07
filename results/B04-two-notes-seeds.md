# B04. Two notes over seeds

<!-- nav: Over seeds -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** done (2026-10-12). **Paper target:** none (see
[B01](B01-two-notes-laplace.md)); the paper averaged its model over 10 seeds.
**Code:** `--seed` in `tools/bass/compare_two_notes.py`, PR
[#28](https://github.com/choyun1/sonore-infer/pull/28) (`5e840c2`);
`tools/run_seeds.py`, PRs [#30](https://github.com/choyun1/sonore-infer/pull/30)
and [#33](https://github.com/choyun1/sonore-infer/pull/33); the n!
structure prior, PR [#31](https://github.com/choyun1/sonore-infer/pull/31).
The same ten-seed run covers milestone (a) in [A08](mistuned-harmonic.md#a08).

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).

B02 used one [seed](README.md#seed). How much do its
[log odds](README.md#log-odds) (of two notes, or of one note plus
whistles, over one harmonic source) move with the seed, and does any
conclusion change? This page is [reference test 7](README.md#reference-tests).

## Setup

The Adam fits start from fixed points and are deterministic, so the seed
changes only the sampling in the evidence estimates: the spread is the
estimates' own noise for the same mode.

1. **Close cases, 5 seeds (2026-10-11).** The octave at 0 and 240 ms (two
   vs one@200), and the just fifth's harmonic plus whistles at 10 and 80 ms,
   seeds 1 to 4 in the container; seed 0 is B02.
2. **All stimuli, 10 seeds (2026-10-12).** Every B02 stimulus and control,
   seeds 0 to 9, all on Cho's PC with `tools/run_seeds.py`, with the n!
   structure prior of milestone (c) (which adds 0.69 to two notes' log
   odds and 3.2 to 10.6 to the whistles' against B02).

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz.
- The structure prior without the $n!$ labelings in part 1 (2026-10-11), with them in part 2.
- $K$: every harmonic up to 2400 Hz.

Everything else as the default.

## Results

Ten seeds, log odds over the best one source, variational estimate, mean ±
SD (`data/A08/summary.txt`; ELBO and min-max there too):

| Interval | 0 ms | 10 | 20 | 40 | 80 | 120 | 160 | 240 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tritone, different spectra | 41.6 ± 2.7 | 43.1 ± 3.1 | 49.9 ± 2.2 | 56.0 ± 2.6 | 53.2 ± 1.8 | | | |
| Tritone | 34.3 ± 2.7 | 40.0 ± 2.5 | 40.9 ± 2.3 | 48.0 ± 2.3 | 58.1 ± 1.9 | | | |
| Just fifth | 69.3 ± 2.3 | 59.3 ± 1.7 | 62.5 ± 2.5 | 67.0 ± 2.0 | 59.1 ± 1.6 | | | |
| Just fifth, whistles | 14.4 ± 1.6 | 6.1 ± 1.7 | 11.4 ± 4.3 | 16.5 ± 4.1 | 7.8 ± 3.0 | | | |
| Octave | −32.1 ± 4.6 | −30.8 ± 1.1 | −29.8 ± 1.4 | −27.4 ± 1.7 | −25.6 ± 2.1 | −24.5 ± 1.3 | −22.7 ± 2.6 | −20.9 ± 1.9 |

Controls: 200 Hz −20.4 ± 2.4, 282.8 Hz −17.9 ± 1.5, 300 Hz −19.8 ± 1.6,
400 Hz −29.4 ± 2.2. The tritones' whistles lose to one source (means −56 to −109).

Five seeds on the close cases (`data/B04/`, seed 0 from `data/B02/`): octave
0 ms −34.4 ± 2.6, octave 240 ms −22.0 ± 2.1; fifth whistles at 10 ms
4.1 ± 4.6 (ELBO −1.2 ± 1.6), at 80 ms 2.3 ± 3.6 (ELBO 0.2 ± 0.6).

## Plots

![B04-two-notes-seeds](plots/B04-two-notes-seeds.svg)

*Mean log odds over 10 seeds (Cho's PC, variational estimate) ± 1 SD, from [`data/A08/summary.txt`](data/A08/summary.txt): two notes against the best one source, and for the fifth also harmonic plus whistles.*

## Listen

Sounds and cochleagrams as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V7). Each cochleagram is the model's own time-frequency
picture of the sound (BASS's FFT cochleagram: 64 channels from 20 to
9423 Hz, 25 ms windows every 10 ms), the representation the likelihood
compares, colored from dark purple at the 20 dB floor (invisible to the
model) to yellow at 80 dB, the same on every picture. Every sound is a 16-bit
FLAC file (lossless) at 20 kHz, at one fixed gain for all files, so loudness
differences are the model's level differences. On the project website each
link has a player.

Three stimuli: the octave (200 and 400 Hz notes) with both notes together and
with the upper note 240 ms late, where the model favors one note at every
asynchrony, and the just fifth (200 and 300 Hz) with both together, where it
favors two. The hypotheses are B04's:

- **one note**: one harmonic source. Of B02's three starts, only the one
  that wins for that stimulus is fitted here (200 Hz for the octave, 100 Hz
  for the fifth, whose components are all harmonics of 100 Hz);
- **two notes**: two harmonic sources, started at the two notes;
- **note plus whistles** (fifth only): a 200 Hz harmonic source plus one
  whistle (a frequency-modulated sinusoid) at each upper-note component that
  is not a harmonic of 200 Hz (300, 900, 1500 and 2100 Hz).

Each is fitted exactly as in B02 and B04's seed 0
(`compare_two_notes.py --variational-steps 2000 --seed 0`), and the best fit
is rendered, with each source alone where there are several. **Posterior
draws** are two of the variational evidence's 256 importance draws, picked
with probability proportional to their weights; the weights' effective
sample size (1 / Σ w², how many equally weighted draws they are worth) was
1.8 to 7.5, so the two picks are sometimes the same draw (once for each
hypothesis at 0 ms on the octave, and for two notes at 240 ms).

Log odds of these refits against B04's 10-seed means (variational
importance estimate plus structure prior; positive favors the alternative
over one note): octave 0 ms, two notes −28.6 against −32.1 ± 4.6; octave
240 ms, −18.9 against −20.9 ± 1.9; fifth 0 ms, two notes 66.2 against
69.3 ± 2.3, and note plus whistles 21.0 against 14.4 ± 1.6. The first three
are within 1.5 SD of the 10-seed means. The last is 4 SD above it because
this run's variational estimate for one note on the fifth is 9.8 below
B02's seed-0 value for the same fit (−10075.7 against −10065.9), while its
Laplace estimate is within 0.9; the two runs differ only in machine, and
the variational estimate rests on an effective sample size of 3.4. The
sounds are those of the same fitted modes either way (all numbers in the
manifests in [`sounds/B04/`](sounds/B04/)).

### Octave, both notes together (0 ms)

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, octave 0 ms | ![octave-0-stimulus](sounds/B04/octave-0-stimulus.svg) | [octave-0-stimulus.flac](sounds/B04/octave-0-stimulus.flac) |
| Best fit, one note (start at 200 Hz) | ![octave-0-one200-fit](sounds/B04/octave-0-one200-fit.svg) | [octave-0-one200-fit.flac](sounds/B04/octave-0-one200-fit.flac) |
| Posterior draw 1, one note (start at 200 Hz) | ![octave-0-one200-posterior-0](sounds/B04/octave-0-one200-posterior-0.svg) | [octave-0-one200-posterior-0.flac](sounds/B04/octave-0-one200-posterior-0.flac) |
| Posterior draw 2, one note (start at 200 Hz) | ![octave-0-one200-posterior-1](sounds/B04/octave-0-one200-posterior-1.svg) | [octave-0-one200-posterior-1.flac](sounds/B04/octave-0-one200-posterior-1.flac) |
| Best fit, two notes | ![octave-0-two-fit](sounds/B04/octave-0-two-fit.svg) | [octave-0-two-fit.flac](sounds/B04/octave-0-two-fit.flac) |
| Best fit, two notes: the lower note (h0) alone | ![octave-0-two-fit-h0](sounds/B04/octave-0-two-fit-h0.svg) | [octave-0-two-fit-h0.flac](sounds/B04/octave-0-two-fit-h0.flac) |
| Best fit, two notes: the upper note (h1) alone | ![octave-0-two-fit-h1](sounds/B04/octave-0-two-fit-h1.svg) | [octave-0-two-fit-h1.flac](sounds/B04/octave-0-two-fit-h1.flac) |
| Posterior draw 1, two notes | ![octave-0-two-posterior-0](sounds/B04/octave-0-two-posterior-0.svg) | [octave-0-two-posterior-0.flac](sounds/B04/octave-0-two-posterior-0.flac) |
| Posterior draw 2, two notes | ![octave-0-two-posterior-1](sounds/B04/octave-0-two-posterior-1.svg) | [octave-0-two-posterior-1.flac](sounds/B04/octave-0-two-posterior-1.flac) |

### Octave, upper note 240 ms late

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, octave 240 ms | ![octave-240-stimulus](sounds/B04/octave-240-stimulus.svg) | [octave-240-stimulus.flac](sounds/B04/octave-240-stimulus.flac) |
| Best fit, one note (start at 200 Hz) | ![octave-240-one200-fit](sounds/B04/octave-240-one200-fit.svg) | [octave-240-one200-fit.flac](sounds/B04/octave-240-one200-fit.flac) |
| Posterior draw 1, one note (start at 200 Hz) | ![octave-240-one200-posterior-0](sounds/B04/octave-240-one200-posterior-0.svg) | [octave-240-one200-posterior-0.flac](sounds/B04/octave-240-one200-posterior-0.flac) |
| Posterior draw 2, one note (start at 200 Hz) | ![octave-240-one200-posterior-1](sounds/B04/octave-240-one200-posterior-1.svg) | [octave-240-one200-posterior-1.flac](sounds/B04/octave-240-one200-posterior-1.flac) |
| Best fit, two notes | ![octave-240-two-fit](sounds/B04/octave-240-two-fit.svg) | [octave-240-two-fit.flac](sounds/B04/octave-240-two-fit.flac) |
| Best fit, two notes: the lower note (h0) alone | ![octave-240-two-fit-h0](sounds/B04/octave-240-two-fit-h0.svg) | [octave-240-two-fit-h0.flac](sounds/B04/octave-240-two-fit-h0.flac) |
| Best fit, two notes: the upper note (h1) alone | ![octave-240-two-fit-h1](sounds/B04/octave-240-two-fit-h1.svg) | [octave-240-two-fit-h1.flac](sounds/B04/octave-240-two-fit-h1.flac) |
| Posterior draw 1, two notes | ![octave-240-two-posterior-0](sounds/B04/octave-240-two-posterior-0.svg) | [octave-240-two-posterior-0.flac](sounds/B04/octave-240-two-posterior-0.flac) |
| Posterior draw 2, two notes | ![octave-240-two-posterior-1](sounds/B04/octave-240-two-posterior-1.svg) | [octave-240-two-posterior-1.flac](sounds/B04/octave-240-two-posterior-1.flac) |

### Just fifth, both notes together (0 ms)

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, just_fifth 0 ms | ![fifth-0-stimulus](sounds/B04/fifth-0-stimulus.svg) | [fifth-0-stimulus.flac](sounds/B04/fifth-0-stimulus.flac) |
| Best fit, one note (start at 100 Hz) | ![fifth-0-one100-fit](sounds/B04/fifth-0-one100-fit.svg) | [fifth-0-one100-fit.flac](sounds/B04/fifth-0-one100-fit.flac) |
| Posterior draw 1, one note (start at 100 Hz) | ![fifth-0-one100-posterior-0](sounds/B04/fifth-0-one100-posterior-0.svg) | [fifth-0-one100-posterior-0.flac](sounds/B04/fifth-0-one100-posterior-0.flac) |
| Posterior draw 2, one note (start at 100 Hz) | ![fifth-0-one100-posterior-1](sounds/B04/fifth-0-one100-posterior-1.svg) | [fifth-0-one100-posterior-1.flac](sounds/B04/fifth-0-one100-posterior-1.flac) |
| Best fit, two notes | ![fifth-0-two-fit](sounds/B04/fifth-0-two-fit.svg) | [fifth-0-two-fit.flac](sounds/B04/fifth-0-two-fit.flac) |
| Best fit, two notes: the lower note (h0) alone | ![fifth-0-two-fit-h0](sounds/B04/fifth-0-two-fit-h0.svg) | [fifth-0-two-fit-h0.flac](sounds/B04/fifth-0-two-fit-h0.flac) |
| Best fit, two notes: the upper note (h1) alone | ![fifth-0-two-fit-h1](sounds/B04/fifth-0-two-fit-h1.svg) | [fifth-0-two-fit-h1.flac](sounds/B04/fifth-0-two-fit-h1.flac) |
| Posterior draw 1, two notes | ![fifth-0-two-posterior-0](sounds/B04/fifth-0-two-posterior-0.svg) | [fifth-0-two-posterior-0.flac](sounds/B04/fifth-0-two-posterior-0.flac) |
| Posterior draw 2, two notes | ![fifth-0-two-posterior-1](sounds/B04/fifth-0-two-posterior-1.svg) | [fifth-0-two-posterior-1.flac](sounds/B04/fifth-0-two-posterior-1.flac) |
| Best fit, note plus whistles | ![fifth-0-whistles-fit](sounds/B04/fifth-0-whistles-fit.svg) | [fifth-0-whistles-fit.flac](sounds/B04/fifth-0-whistles-fit.flac) |
| Best fit, note plus whistles: the 200 Hz note (h0) alone | ![fifth-0-whistles-fit-h0](sounds/B04/fifth-0-whistles-fit-h0.svg) | [fifth-0-whistles-fit-h0.flac](sounds/B04/fifth-0-whistles-fit-h0.flac) |
| Best fit, note plus whistles: whistle w0 alone | ![fifth-0-whistles-fit-w0](sounds/B04/fifth-0-whistles-fit-w0.svg) | [fifth-0-whistles-fit-w0.flac](sounds/B04/fifth-0-whistles-fit-w0.flac) |
| Best fit, note plus whistles: whistle w1 alone | ![fifth-0-whistles-fit-w1](sounds/B04/fifth-0-whistles-fit-w1.svg) | [fifth-0-whistles-fit-w1.flac](sounds/B04/fifth-0-whistles-fit-w1.flac) |
| Best fit, note plus whistles: whistle w2 alone | ![fifth-0-whistles-fit-w2](sounds/B04/fifth-0-whistles-fit-w2.svg) | [fifth-0-whistles-fit-w2.flac](sounds/B04/fifth-0-whistles-fit-w2.flac) |
| Best fit, note plus whistles: whistle w3 alone | ![fifth-0-whistles-fit-w3](sounds/B04/fifth-0-whistles-fit-w3.svg) | [fifth-0-whistles-fit-w3.flac](sounds/B04/fifth-0-whistles-fit-w3.flac) |
| Posterior draw 1, note plus whistles | ![fifth-0-whistles-posterior-0](sounds/B04/fifth-0-whistles-posterior-0.svg) | [fifth-0-whistles-posterior-0.flac](sounds/B04/fifth-0-whistles-posterior-0.flac) |
| Posterior draw 2, note plus whistles | ![fifth-0-whistles-posterior-1](sounds/B04/fifth-0-whistles-posterior-1.svg) | [fifth-0-whistles-posterior-1.flac](sounds/B04/fifth-0-whistles-posterior-1.flac) |

### Prior draws

Twelve scenes drawn from the prior of each hypothesis, in the stimulus's
0.5 s window, seeds 0 to 11, not chosen. Seed 9 could not be rendered in any
hypothesis (its f0 puts the top harmonic above the 10 kHz Nyquist
frequency, where the harmonic spectrum's prior is undefined). Seed 2 was
turned down 45.7 dB to fit full scale (its harmonic source's level is
drawn at 115 dB), and seed 0 of note plus whistles 12.5 dB (its fourth whistle's level is
drawn at 111 dB). The same seed draws the same first harmonic source in
every hypothesis.

One note (12 harmonics, as the 200 Hz start):

![prior draws, one note](sounds/B04/prior-one-sheet.svg)

Two notes:

![prior draws, two notes](sounds/B04/prior-two-sheet.svg)

Note plus four whistles:

![prior draws, note plus whistles](sounds/B04/prior-whistles-sheet.svg)

| Prior draw | One note | Two notes | Note plus whistles |
| --- | --- | --- | --- |
| Seed 0 | [prior-one-0.flac](sounds/B04/prior-one-0.flac) | [prior-two-0.flac](sounds/B04/prior-two-0.flac) | [prior-whistles-0.flac](sounds/B04/prior-whistles-0.flac) (turned down 12.5 dB) |
| Seed 1 | [prior-one-1.flac](sounds/B04/prior-one-1.flac) | [prior-two-1.flac](sounds/B04/prior-two-1.flac) | [prior-whistles-1.flac](sounds/B04/prior-whistles-1.flac) |
| Seed 2 (turned down 45.7 dB) | [prior-one-2.flac](sounds/B04/prior-one-2.flac) | [prior-two-2.flac](sounds/B04/prior-two-2.flac) | [prior-whistles-2.flac](sounds/B04/prior-whistles-2.flac) |

Made by `tools/samples/two_notes_samples.py` (`--priors`, then one process
per stimulus, `--stimulus octave-0`, `octave-240`, `fifth-0`; 6 to 14 min
per hypothesis on one thread of the cloud machine) and
`tools/samples/listen_tables.py B04` for the tables. 0.7 MB in all.

## What it says

- Every sign is the same as with one seed. The tritones and the fifth are
  two notes at every asynchrony; the octave is one source up to 240 ms,
  rising by about 11 over 0 to 240 ms without crossing.
- Two notes' log odds move by an SD of 1.1 to 4.6 between seeds, small
  next to margins of 20 or more.
- The fifth's whistles beat one source by 6 to 17 with ten seeds (a tie in
  the five-seed container run), but two notes beat the whistles by 50 to 55
  either way.
- The machine matters for a few stimuli. Same seed, same code, Cho's PC
  against the container: most cells agree to within about 1, but the fifth
  at 0 ms differs by 10 (56.0 against 66.1) and the octave at 0 ms by 5.
  The mode is the same, the Hessian comes out differently, and the
  variational fit starts from Laplace-whitened coordinates. So runs from
  different machines are not pooled here. The determinism measurement
  of design model-library K4 (PR #138) found the same on this stimulus:
  reruns on one machine are bit-identical, on two machines they are not.
- As [reference test 7](README.md#reference-tests) this is a **pass**:
  the pass rule asks for two notes for the just fifth and the tritones
  starting together and one source for the octave, as above. It is a
  check that the model is sensible, not a comparison with listener data:
  no listener study with graded judgments of these stimuli was found
  (B01).

## Reproduce

```
python tools/run_seeds.py --out seeds_out --seeds 0 1 2 3 4 5 6 7 8 9
python tools/bass/compare_two_notes.py --seed 1 --variational-steps 2000 \
    --interval octave --asynchronies 0 0.24 --only one@200 two > octave_seed1.txt
python tools/bass/compare_two_notes.py --seed 1 --variational-steps 2000 \
    --interval just_fifth --asynchronies 0.01 0.08 --only one@100 one@200 whistles > fifth_seed1.txt
```

`data/A08/summary.txt` is made by a local averaging script (`average.py`,
in the project files with the 550 raw outputs, 2.2 MB), not committed
because it also computes BASS's threshold rule.

## Open

- Two-source fits start at the truth.
- Importance sampling's effective sample sizes stay low (mostly 1 to 10 of
  256).

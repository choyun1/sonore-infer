# P07. Mistuned harmonic and two notes, sparse spectra and a 30 Hz floor

<!-- nav: Earlier results, sparse spectra -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** (page first committed 2026-10-24) first pass, one seed, 2 mistuning conditions and 2 intervals.
**Paper target:** Fig. 7D (mistuned harmonic); none for two notes (closest
§3.1.2).
**Code:** `tools/bass/scene_mistuned_harmonic.py`,
`tools/bass/compare_two_notes.py` (both with `--sparse-spectrum --floor 30`),
`tools/bass/sparse_options.py`, `tools/bass/variational_thresholds.py`,
`tools/bass/two_notes_summary.py`.
Design: [relative pitch prior](../docs/design/relative-pitch-prior.md),
decision P14, second check.

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).

With sparse spectra and a 30 Hz floor the model hears an octave Shepard tone
as one tone ([P05](P05-shepard-one-tone-sparse.md)). Before either option
could become a default (decision P13), decision P14 asked what they do to
earlier results:

- **The mistuned harmonic**, at the two conditions that differ from the
  paper: 100 Hz harmonic 1 and 200 Hz harmonic 2
  ([A07](A07-variational-evidence.md); "Against the paper" in the
  [index](README.md#against-the-paper)). A sparse spectrum makes "a tone with
  that harmonic missing, plus a whistle" cheaper, which should lower the
  [thresholds](README.md#threshold) (design, P14).
- **Two simultaneous notes**, the octave and the just fifth with no
  asynchrony ([B02](B02-two-notes-variational.md)).

## Setup

As [A07](A07-variational-evidence.md)'s converged runs (0 to 30% in steps of
5) and [B02](B02-two-notes-variational.md)'s converged runs at 0 ms, with
every source given the options of P05:

- Each start with a harmonic 30 dB down also gets a twin with that harmonic
  marked absent. For the mistuned harmonic, the one-source hypothesis also
  gets a start with the mistuned harmonic 30 dB down, so it too can drop it.
  For two notes, `one@100` starts with the harmonics of 100 Hz that the
  stimulus lacks 30 dB down, so it gets a sparse twin; `one@200`, `one@300`,
  `one@400` and `two` have no missing harmonics in their starts.
- Each start is fitted and scored on its own, and a hypothesis's [evidence](README.md#evidence)
  is the log-sum-exp over its distinct modes (`sparse_options.py`; the raw
  outputs list each mode). Where a mode's importance estimate fails, its
  [ELBO](README.md#variational) stands in.

Model as B02: FFT cochleagram with BASS's gain, fixed kernels, likelihood SD
10 dB. sonore 0.8.0 (A07 and B02 used 0.6.0). The same 23 fits without the
options were rerun on sonore 0.8.0 as a baseline (`data/P07/baseline-0.8.0/`,
same commands without `--sparse-spectrum --floor 30`). One [seed](README.md#seed). Cloud CPU, 4 jobs at a
time: 28 to 37 min per mistuning level, 5 to 17 min per two-note hypothesis.

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- Sparse harmonic spectra (§1.4).
- The 30 Hz floor, chosen as an option before it became the default.
- The baseline runs: dense spectra and the 87.5 Hz (BASS's 3 Cams), not 30 Hz.

Everything else as the default.

## Results

### Mistuned harmonic

![Log odds against mistuning at 100 Hz harmonic 1 and 200 Hz harmonic 2, P07 and P10](plots/P10-earlier-experiments-hearing.svg)

*Log odds of two sources over one by variational importance, with and without P07's options, and with P10's. Drawn by `tools/results_plots.py`.*

Eqn 2 thresholds (%), 0 to 30% in steps of 5, by the four estimates
(`data/P07/thresholds.txt`; the baseline's, `thresholds_baseline.txt`; A07's
from the same tool on its converged outputs, `thresholds_A7.txt`):

| Condition | A07 (sonore 0.6.0): Laplace / variational | Baseline (0.8.0) | Options (0.8.0) |
| --- | --- | --- | --- |
| 100 Hz, harmonic 1 | 27.4 / 25.2 | 27.4 / 25.4 | 22.1 / 22.4 |
| 200 Hz, harmonic 2 | 17.5 / 12.5 | 17.5 / 12.5 | 12.5 / 12.5 |

Log odds of two sources over one, variational ([importance sampling](README.md#importance-sampling) from the
variational fit):

| Mistuning (%) | 0 | 5 | 10 | 15 | 20 | 25 | 30 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100/1, A07 | −23.5 | −12.7 | −28.9 | −14.2 | −15.1 | −inf | 3.1 |
| 100/1, baseline | −20.3 | −12.1 | −27.6 | −14.1 | −14.2 | −inf | 2.5 |
| 100/1, options | −20.5 | −12.5 | −17.2 | −9.8 | −4.3 | 5.8 | 17.5 |
| 200/2, A07 | −18.2 | −14.2 | −17.7 | 5.9 | 28.6 | 56.6 | 79.6 |
| 200/2, baseline | −18.9 | −14.3 | −19.2 | 5.1 | 29.6 | 56.1 | 79.5 |
| 200/2, options | −17.0 | −21.7 | −5.5 | 16.6 | 43.1 | 77.3 | 105.5 |

### Two notes, 0 ms

Log odds against the best one-source reading, variational
(`data/P07/two_notes_summary.txt`, `two_notes_summary_baseline.txt`; B02 from
`data/B02/converged/`). The best one-source reading is `one@200` at the octave
and `one@100` at the fifth in every run.

| Interval | B02 (0.6.0): two / whistles | Baseline (0.8.0): two / whistles | Options (0.8.0): two / whistles |
| --- | --- | --- | --- |
| Octave | −33.1 / | −34.9 / | −38.9 / |
| Just fifth | **+54.5** / +7.8 | **+54.1** / +2.4 | **−12.7** / −57.0 |

The baseline matches A07 and B02 within 2 (thresholds within 0.2%), so the
sonore version does not account for any of the changes; the options do.

At the fifth, `one@100` has two modes. With its missing harmonics present
but quiet it scores −10053.2 (baseline −10064.0); with them marked absent
it scores −9999.8, 54 higher, and wins
(`data/P07/two_notes/just_fifth_0ms_one@100.txt`).

## Listen

Sounds and cochleagrams as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V7). Each picture is BASS's FFT cochleagram (64 channels from 20 to 9423 Hz, 25 ms windows every 10 ms), the one these fits compare, colored from dark purple at
the 20 dB floor to yellow at 80 dB (20 dB above a 60 dB component), the
same on every picture. Every sound is a 16-bit FLAC file (lossless
compression: the same samples as a WAV file, about a tenth of the size) at
20 kHz at one fixed gain for all files, so loudness differences are the
model's level differences. On the project website each link has a player.

The stimulus is f0 200 Hz with harmonic 2 mistuned by 15% of f0, one of
this page's two conditions, where the baseline's two estimates disagree in
sign (−12.1 [Laplace](README.md#laplace), 5.1 variational importance, `data/P07/baseline-0.8.0/`). The
hypotheses (**one source**: a harmonic tone; **harmonic plus whistle**: the
same tone plus a whistle) have this page's options: sparse harmonic spectra
and a 30 Hz floor. Each is fitted exactly as on this page
(`tools/bass/scene_mistuned_harmonic.py --sparse-spectrum --floor 30
--steps 15000 --tolerance 0.5 --variational-steps 2000`, seed 0). With
sparse spectra each start is fitted and scored on its own; each hypothesis
reached two modes, and the one with the higher variational log posterior
is rendered (one source: −10007.8 against −10008.4; harmonic plus whistle:
−9990.7 against −10000.9). The rerun reproduces
`data/P07/mistuned/f0-200_h2_p15.txt` to the printed digit: [log odds](README.md#log-odds) of
harmonic plus whistle over one source 9.4 (Laplace) and 16.6 (variational
importance), so the model favors harmonic plus whistle. The run took
29 min on one thread of the cloud machine.

- **Best fit**: the scene at the posterior mode, rendered; for harmonic plus
  whistle, each source alone too.
- **Posterior draws**: two of the variational evidence's 256 importance
  draws, picked with probability proportional to their weights. The weights' effective sample size (1 / Σ w², how many equally weighted draws they are worth) was 4.3 for one source and 11.9 for harmonic plus whistle, whose two picks are the same draw.

Prior draws: the dense-spectrum hypotheses' are on [A05](A05-full-model.md#listen), and draws of a sparse harmonic source's prior on [P05](P05-shepard-one-tone-sparse.md#listen).

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 15% mistuning | ![200-h2-15pct-stimulus](sounds/P07/200-h2-15pct-stimulus.svg) | [200-h2-15pct-stimulus.flac](sounds/P07/200-h2-15pct-stimulus.flac) |
| Best fit, one source | ![200-h2-15pct-one-fit](sounds/P07/200-h2-15pct-one-fit.svg) | [200-h2-15pct-one-fit.flac](sounds/P07/200-h2-15pct-one-fit.flac) |
| Posterior draw 1, one source | ![200-h2-15pct-one-posterior-0](sounds/P07/200-h2-15pct-one-posterior-0.svg) | [200-h2-15pct-one-posterior-0.flac](sounds/P07/200-h2-15pct-one-posterior-0.flac) |
| Posterior draw 2, one source | ![200-h2-15pct-one-posterior-1](sounds/P07/200-h2-15pct-one-posterior-1.svg) | [200-h2-15pct-one-posterior-1.flac](sounds/P07/200-h2-15pct-one-posterior-1.flac) |
| Best fit, harmonic plus whistle | ![200-h2-15pct-two-fit](sounds/P07/200-h2-15pct-two-fit.svg) | [200-h2-15pct-two-fit.flac](sounds/P07/200-h2-15pct-two-fit.flac) |
| Best fit, harmonic plus whistle: the harmonic source alone | ![200-h2-15pct-two-fit-h0](sounds/P07/200-h2-15pct-two-fit-h0.svg) | [200-h2-15pct-two-fit-h0.flac](sounds/P07/200-h2-15pct-two-fit-h0.flac) |
| Best fit, harmonic plus whistle: the whistle alone | ![200-h2-15pct-two-fit-w0](sounds/P07/200-h2-15pct-two-fit-w0.svg) | [200-h2-15pct-two-fit-w0.flac](sounds/P07/200-h2-15pct-two-fit-w0.flac) |
| Posterior draw 1, harmonic plus whistle | ![200-h2-15pct-two-posterior-0](sounds/P07/200-h2-15pct-two-posterior-0.svg) | [200-h2-15pct-two-posterior-0.flac](sounds/P07/200-h2-15pct-two-posterior-0.flac) |
| Posterior draw 2, harmonic plus whistle | ![200-h2-15pct-two-posterior-1](sounds/P07/200-h2-15pct-two-posterior-1.svg) | [200-h2-15pct-two-posterior-1.flac](sounds/P07/200-h2-15pct-two-posterior-1.flac) |

Made by `tools/samples/option_mistuned_samples.py --f0 200 --harmonic 2 --percent 15 --sparse-spectrum --floor 30` and `tools/samples/listen_tables.py P07` for the table; the files and manifest are in [`sounds/P07/`](sounds/P07/).

## What it says

- **The mistuned harmonic moves as expected, a little.** At 100 Hz
  harmonic 1 the threshold drops from about 25% to 22%, and the log odds
  rise by 4 to 14 from 10% up. At 200 Hz harmonic 2 the variational
  threshold stays at 12.5%; the log odds rise by 11 to 26 from 10% up.
  Listeners' thresholds are about 1 to 5% (index, "Against the paper", from
  Moore, Glasberg & Peters 1986),
  so the options do not close that gap. The paper's 100/1 value (about
  45%) moves further away.
- **The just fifth flips from two notes to one.** With a sparse spectrum,
  one harmonic source at 100 Hz can drop the harmonics of 100 Hz the fifth
  lacks (the fifth's components are the harmonics of 200 and 300 Hz, all
  harmonics of 100 Hz) at little cost, and it then beats two notes by
  12.7. Without the options two notes win by 54.1. This changes milestone (b)'s result
  for the fifth, if the options become defaults.
- **The octave is unchanged:** one source, by 39 (baseline 35).
- **Listeners (DeWitt & Crowder 1987, read by eye from their Figs. 1, 2
  and 4).** Asked whether one tone or two sounded, listeners called an
  octave "one tone" on about 23% of trials (their Experiment 1) or 33%
  (Experiment 2, with a warning tone an octave below), a perfect fifth on
  about 6% or 19%, and a tritone on about 3 to 6%. Stumpf's introspective
  data, which they reproduce from Apel (1972), give about 75% for the
  octave and 50% for the fifth. So listeners fuse the octave most, then the
  fifth, then the rest, but mostly hear both as two tones. With the options
  the model gets the order right (octave and fifth one source, tritones two
  in B02) but is certain where listeners are not: log odds of 13 to 39 for
  one source, against "one tone" on a third of trials at most. The octave
  was already like this without the options. Their tones were square
  waves of 262 to 988 Hz from a Commodore 64, heard until the listener
  responded, so the comparison is loose.
- **Not checked:** the fifth at other asynchronies and the tritones, other
  seeds, and the other two mistuning conditions.

## Reproduce

Rebuilt on 2026-11-01 from the settings the outputs' headers and this page's
setup record; the commands themselves were not recorded at the time and
have not been rerun. One job per mistuning level and per two-note hypothesis, as on
[P10](P10-earlier-experiments-hearing.md), which used the same commands
plus its two options. The baseline (`data/P07/baseline-0.8.0/`) is the same
commands with `--paper-floor` in place of `--sparse-spectrum --floor 30`
(before 2026-11-06 the paper's floor was the default).

```
O="--steps 15000 --tolerance 0.5 --variational-steps 2000 --sparse-spectrum --floor 30"
for p in 0 5 10 15 20 25 30; do
    python tools/bass/scene_mistuned_harmonic.py --f0 100 --harmonic 1 --percents $p $O > f0-100_h1_p$p.txt
    python tools/bass/scene_mistuned_harmonic.py --f0 200 --harmonic 2 --percents $p $O > f0-200_h2_p$p.txt
done
python tools/bass/compare_two_notes.py --interval octave --asynchronies 0 --only two $O > octave_0ms_two.txt
python tools/bass/compare_two_notes.py --interval octave --asynchronies 0 --only one@200 $O > octave_0ms_one@200.txt
# likewise one@100 and one@400 for the octave; one@100, one@200, one@300, two and whistles for just_fifth
python tools/bass/variational_thresholds.py results/data/P07/mistuned/*.txt
python tools/bass/two_notes_summary.py results/data/P07/two_notes/*.txt
```

# Relative-pitch options on earlier experiments

<!-- nav: Options on earlier experiments -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods, and interpretations may change.

Four options were built for Shepard tones: sparse harmonic spectra, a
30 Hz floor on f0 (BASS's is 87.5 Hz), a threshold of hearing, and
spectral dominance. Before any of them could become a default (decision
P13), these experiments ran them on earlier results they were not built
for: the mistuned harmonic, two simultaneous notes, and ABA streaming.
[P07](#p07) runs sparse spectra with the 30 Hz floor, [P10](#p10) adds the
threshold of hearing and dominance, and [P13](#p13) runs the 30 Hz floor
and the threshold of hearing each alone. Each keeps its ID as a section,
and its old page now points here. Since then, the 30 Hz floor is the
default (Cho, 2026-11-06) and the other three stay off. The Shepard
experiments themselves are on [Shepard tones](shepard-one-tone.md) and
[Shepard pairs](shepard-pairs.md).

## In short

- **Sparse spectra and the 30 Hz floor (P07).** The 100 Hz harmonic 1
  threshold drops from about 25% to 22%, and 200 Hz harmonic 2 stays at
  12.5%. The just fifth with no asynchrony flips from two notes to one,
  because one harmonic source at 100 Hz can drop the harmonics the fifth
  lacks. The octave is unchanged: one source, by 39 in
  [log odds](README.md#log-odds).
- **Adding the threshold of hearing and dominance (P10).** ABA and two
  notes change by at most 4, and the 200 Hz harmonic 2 threshold stays at
  12.5%. At 100 Hz harmonic 1 the model no longer hears the mistuned
  fundamental as separate up to 30% mistuning, where listeners' thresholds
  are about 1 to 5%; dominance alone does this.
- **Each alone (P13).** The 30 Hz floor changes nothing: every fit reaches
  the same mode and the Laplace estimates agree within 0.1. The threshold
  of hearing changes only 100 Hz harmonic 1, where the log odds fall by
  about 10 from 10% mistuning up.

<a id="p07"></a>

## P07. Mistuned harmonic and two notes, sparse spectra and a 30 Hz floor

| Record | |
| --- | --- |
| Status | (page first committed 2026-10-24) first pass, one seed, 2 mistuning conditions, and 2 intervals |
| Compared with | Fig. 7D (mistuned harmonic); none for two notes (closest §3.1.2) |
| Code | `tools/bass/scene_mistuned_harmonic.py`, `tools/bass/compare_two_notes.py` (both with `--sparse-spectrum --floor 30`), `tools/bass/sparse_options.py`, `tools/bass/variational_thresholds.py`, `tools/bass/two_notes_summary.py` |
| Design | [relative pitch prior](../docs/design/relative-pitch-prior.md), decision P14, second check |

### Question

With sparse spectra and a 30 Hz floor the model hears an octave Shepard tone
as one tone ([P05](shepard-one-tone.md#p05)). Before either option
could become a default (decision P13), decision P14 asked what they do to
earlier results:

- **The mistuned harmonic**, at the two conditions that differ from the
  paper: 100 Hz harmonic 1 and 200 Hz harmonic 2
  ([A07](mistuned-harmonic.md#a07); "Against the paper" in the
  [index](README.md#against-the-paper)). A sparse spectrum makes "a tone with
  that harmonic missing, plus a whistle" cheaper, which should lower the
  [thresholds](README.md#threshold) (design, P14).
- **Two simultaneous notes**, the octave and the just fifth with no
  asynchrony ([B02](two-notes.md#b02)).

### Setup

As [A07](mistuned-harmonic.md#a07)'s converged runs (0 to 30% in steps of
5) and [B02](two-notes.md#b02)'s converged runs at 0 ms, with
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

### Model

![P07: the model, with its differences from the default marked](plots/models/P07.svg)

How the model differs from the default (every quantity, its distribution, and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- Sparse harmonic spectra (§1.4).
- The 30 Hz floor, chosen as an option before it became the default.
- The baseline runs: dense spectra and the 87.5 Hz (BASS's 3 Cams), not 30 Hz.

Everything else is as in the default model.

### Results

#### Mistuned harmonic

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

#### Two notes, 0 ms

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

### What the results show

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

### Reproduce

Rebuilt on 2026-11-01 from the settings the outputs' headers and this experiment's
setup record; the commands themselves were not recorded at the time and
have not been rerun. One job per mistuning level and per two-note hypothesis, as on
[P10](#p10), which used the same commands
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

<a id="p10"></a>

## P10. Mistuned harmonic, two notes and ABA with a hearing threshold and spectral dominance

| Record | |
| --- | --- |
| Status | (page first committed 2026-10-30) first pass, one seed, 2 mistuning conditions, 2 intervals, 3 ABA stimuli |
| Compared with | Fig. 7D (mistuned harmonic); Fig. 8D (ABA); none for two notes (closest §3.1.2) |
| Code | `tools/bass/scene_mistuned_harmonic.py`, `tools/bass/compare_two_notes.py` and `tools/grammar/compare_aba.py`, each with `--threshold-floor --dominance`; `tools/bass/variational_thresholds.py`, `tools/bass/two_notes_summary.py` |
| Design | [relative-pitch-dominance.md](../docs/design/relative-pitch-dominance.md), decisions P22 and P23 |

### Question

On Shepard pairs, a threshold of hearing (P19) and spectral dominance (P20)
bring the model's crossover close to listeners'
([P09](shepard-pairs.md#p09)). Before either could become a default
(decision P13), what do they do to results they were not designed for? As
[P07](#p07) did for the sparse spectrum and the
30 Hz floor.

### Setup

P07's runs repeated with both options added, and C02's ABA runs at 1, 3, and
6 semitones, 100 ms, repeated with both options added:

- **Mistuned harmonic** (100 Hz harmonic 1, 200 Hz harmonic 2, 0 to 30% in
  steps of 5) and **two notes** (octave and just fifth at 0 ms): as P07,
  with sparse spectra and a 30 Hz floor. P07's own runs are the comparison.
- **ABA**: as [C02](scene-grammar.md#c02), kernels inferred, one stream run
  to the stopping rule, two streams 300 steps. The hypotheses are whistles
  only, so the sparse spectrum and the f0 floor do not apply, and C02's runs
  are the comparison.

The threshold floor clips each channel at the threshold of hearing
[Terhardt et al. 1982, Eq. 8]; in the cochleagram's units it is above the
flat 20 dB floor only below 67 Hz (73 dB at 20 Hz, 25 at 51 Hz)
[measured, `Cochleagram.channel_floor_db`]. Dominance sets each channel's
likelihood SD to 10 dB / √w(f), with w 0.48 at 100 Hz, 0.76 at 200 Hz, 1
at 700 Hz and 0.83 at 2 kHz [Terhardt Eq. 12, computed]. Variational
[evidence](README.md#evidence) with 2000 steps, [seed](README.md#seed) 0. sonore 0.8.0 (the stimuli are
bit-identical in 0.10.0, measured in PR #89). Cloud CPU, 4 jobs at a
time, one thread each: 26 to 40 min per mistuning level and per ABA
hypothesis, 5 to 16 min per two-note hypothesis.

### Model

![P10: the model, with its differences from the default marked](plots/models/P10.svg)

How the model differs from the default (every quantity, its distribution, and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- Mistuned harmonic and two notes: sparse harmonic spectra (§1.4) and the 30 Hz floor, chosen as options before it became the default.
- ABA: each GP's $\sigma$ and $\ell$ inferred (`infer_kernel`), and the f0 floor at 87.5 Hz (BASS's 3 Cams), not 30 Hz (no effect: whistles at 1000 Hz or above).
- All runs: the threshold floor and dominance (§1.6).

Everything else is as in the default model.

### Results

#### Mistuned harmonic

![Log odds against mistuning at 100 Hz harmonic 1 and 200 Hz harmonic 2, P07 and P10](plots/P10-earlier-experiments-hearing.svg)

*Log odds of two sources over one by variational importance: P07's baseline and P07, then with the threshold of hearing and dominance (both), and dominance alone (100/1 only). Drawn by `tools/results_plots.py`.*

Eqn 2 thresholds (%), [variational](README.md#variational) importance estimate
(`data/P10/thresholds.txt`; dominance only, run after the rest at Cho's
request, `data/P10/thresholds_dominance_only.txt` from
`data/P10/dominance_only/`; P07's from `data/P07/thresholds.txt`):

| Condition | P07 (sparse, 30 Hz floor) | With both options | Dominance only |
| --- | --- | --- | --- |
| 100 Hz, harmonic 1 | 22.4 | 30.0 (two sources never preferred) | 30.0 (two sources never preferred) |
| 200 Hz, harmonic 2 | 12.5 | 12.5 | not run |

The other three estimates agree (100/1: 29.7 to 30.0; 200/2: 12.5).
Eqn 2's threshold is the area under p(one source) over the range, so 30.0
is the top of the range, not a crossing.

Log odds of two sources over one, variational importance estimate:

| Mistuning (%) | 0 | 5 | 10 | 15 | 20 | 25 | 30 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100/1, P07 | −20.5 | −12.5 | −17.2 | −9.8 | −4.3 | 5.8 | 17.5 |
| 100/1, both options | −12.3 | −13.1 | −16.2 | −26.2 | −18.2 | −11.6 | −11.3 |
| 100/1, dominance only | −14.0 | −15.1 | −17.2 | −12.4 | −14.2 | −10.0 | −8.2 |
| 200/2, P07 | −17.0 | −21.7 | −5.5 | 16.6 | 43.1 | 77.3 | 105.5 |
| 200/2, both options | −19.3 | −20.6 | −6.4 | 14.3 | 40.9 | 72.3 | 100.1 |

At 100/1, 30%, the two-source modes still fit better than the one-source
modes (log joint at the mode −10518.5 against −10633.4), but their evidence
is lower (−10679.6 against −10670.7): the better fit no longer pays for
the extra parameters (`data/P10/mistuned/f0-100_h1_p30.txt`).

#### Two notes, 0 ms

Log odds against the best one-source reading, variational
(`data/P10/two_notes_summary.txt`). The best one-source reading is
`one@200` at the octave and `one@100` at the fifth, as in P07.

| Interval | P07: two / whistles | With both options: two / whistles |
| --- | --- | --- |
| Octave | −38.9 / | −35.2 / |
| Just fifth | −12.7 / −57.0 | −10.3 / −57.5 |

#### ABA, 100 ms

Log odds of two streams over one, variational importance estimate
(`data/P10/aba/`; C02 from `data/C02/one_converged/` and
`data/C02/run_300steps/`, as C02's map):

| Semitones | C02 | With both options |
| --- | --- | --- |
| 1 | −18.7 | −18.5 |
| 3 | 13.2 | 13.5 |
| 6 | 97.2 | 96.0 |

### What the results show

- **ABA and two notes are unchanged** (within 4). ABA's tones are at 1000
  Hz and above, where the threshold floor does nothing and dominance is
  0.83 to 1. The two-note log odds change by at most 3.7, and every winner is the same.
- **The 200 Hz harmonic 2 threshold is unchanged** at 12.5%; the log odds
  move by at most 5.4.
- **At 100 Hz harmonic 1 the model no longer hears the mistuned
  fundamental as separate**, up to 30%: the log odds stay between −11 and
  −26, where P07 crossed zero between 20 and 25%. Listeners' thresholds for
  mistuned harmonics are about 1 to 5% (Moore, Glasberg & Peters 1986, as in
  the index's "Against the paper"), so this moves the model further from
  listeners. It moves toward the paper's model (about 45%), which by the
  project's rule is not the reference.
- **Dominance alone does it.** With dominance and no threshold floor the
  log odds at 100/1 stay between −8 and −17 and two sources are never
  preferred, as with both options (P23 (B) for this condition; the
  threshold floor alone was not run). The floor changes no channel at 67 Hz
  and above, and the mistuned component is at 100 to 130 Hz, where dominance
  is about 0.5. Why the halved weight costs the whistle its win is
  inferred, not checked: its gain in fit is counted at about half, and no
  longer pays for its parameters. (2026-11-05: the threshold floor alone,
  run later as [P13](#p13), also keeps two
  sources from being preferred at 100/1 up to 30% (log odds −2 to −27), so
  dominance is not the only cause.)
- **For decision P13:** the two options help on Shepard pairs and change
  nothing measurable on two notes, streaming, or 200/2, but they widen the
  existing gap with listeners at 100/1. Dominance as a fixed per-channel
  weight treats a resolved low component as weak evidence everywhere, which
  Terhardt's weight was not built for (it scores the pitch salience of a
  component, design P20), so the 100/1 result is a reason not to make it a
  default as it stands.
- **Not checked:** other seeds, the threshold floor alone, dominance alone
  outside 100/1, the fifth at other
  asynchronies, the other mistuning conditions, and ABA at other intervals
  and 9 and 12 semitones.

### Reproduce

```
O="--threshold-floor --dominance --variational-steps 2000"
python tools/bass/scene_mistuned_harmonic.py --f0 100 --harmonic 1 --percents 0 --steps 15000 --tolerance 0.5 --sparse-spectrum --floor 30 $O
python tools/bass/compare_two_notes.py --interval octave --asynchronies 0 --only two --steps 15000 --tolerance 0.5 --sparse-spectrum --floor 30 $O
python tools/grammar/compare_aba.py --semitones 3 --intervals 0.1 --hypotheses one --steps 15000 --tolerance 0.5 --infer-kernel $O
python tools/grammar/compare_aba.py --semitones 3 --intervals 0.1 --hypotheses two --steps 300 --infer-kernel $O
python tools/bass/variational_thresholds.py results/data/P10/mistuned/*.txt
python tools/bass/scene_mistuned_harmonic.py --f0 100 --harmonic 1 --percents 0 --steps 15000 --tolerance 0.5 --sparse-spectrum --floor 30 --dominance --variational-steps 2000
python tools/bass/two_notes_summary.py results/data/P10/two_notes/*.txt
```

One run per mistuning level, two-note hypothesis, and ABA hypothesis, as
in `data/P10/`.

<a id="p13"></a>

## P13. Mistuned harmonic, two notes and ABA with the 30 Hz floor or the threshold of hearing alone

| Record | |
| --- | --- |
| Status | (page first committed 2026-11-05) first pass, one seed, 2 mistuning conditions, 2 intervals, 3 ABA stimuli (threshold only) |
| Compared with | Fig. 7D (mistuned harmonic); Fig. 8D (ABA); none for two notes (closest §3.1.2) |
| Code | `tools/bass/scene_mistuned_harmonic.py`, `tools/bass/compare_two_notes.py` and `tools/grammar/compare_aba.py`, with `--floor 30` or `--threshold-floor`; `tools/bass/variational_thresholds.py`, `tools/bass/two_notes_summary.py` |
| Design | [relative-pitch-prior.md §4](../docs/design/relative-pitch-prior.md#4-chos-answers) (decision P13, 2026-11-05) |

### Question

Decision P13 keeps the relative-pitch options off by default. Sparse
spectra and dominance were turned down on [P07](#p07)
and [P10](#p10). The 30 Hz f0 floor (P12)
and the threshold of hearing (P19) were only ever run together with one of
those. Does either one change earlier results on its own?

### Setup

P07's baseline runs (dense spectra, 87.5 Hz floor, `data/P07/baseline-0.8.0/`)
repeated twice, once with each option added:

- **Mistuned harmonic:** 100 Hz harmonic 1 and 200 Hz harmonic 2, 0 to 30% in
  steps of 5.
- **Two notes:** the octave and the just fifth at 0 ms, every hypothesis.
- **ABA, threshold only:** as P10, C02's runs at 1, 3, and 6 semitones,
  100 ms, kernels inferred. One stream is run to the stopping rule and two
  streams for 300 steps. C02 is the comparison. The floor is not run here:
  `compare_aba.py` has no `--floor` flag, and every ABA tone is 400 Hz or
  higher.

Variational [evidence](README.md#evidence) with 2000 steps, [seed](README.md#seed) 0, sonore 0.10.0. The baseline
used 0.8.0, whose stimuli are bit-identical (PR #89). Cloud CPU, 4 jobs at a
time with one thread each, 52 jobs in 2.9 h. Each job took 9 to 14 min per
mistuning level, 4.5 to 10 min per two-note hypothesis, and 31 to 45 min per
ABA hypothesis.

### Model

![P13: the model, with its differences from the default marked](plots/models/P13.svg)

How the model differs from the default (every quantity, its distribution, and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- Baseline: dense spectra and the f0 floor at 87.5 Hz (BASS's 3 Cams), not 30 Hz.
- Then each option alone: the 30 Hz floor, or the threshold floor (§1.6).
- ABA: each GP's $\sigma$ and $\ell$ inferred (`infer_kernel`); the threshold floor only.

Everything else is as in the default model.

### Results

![P13: mistuned harmonic, each option alone](plots/P13-earlier-experiments-alone.svg)

*Variational importance estimate, as the P07 and P10 plots. Drawn by `tools/results_plots.py`.*

#### Mistuned harmonic

Log odds of two sources over one, [Laplace](README.md#laplace) estimate / [variational](README.md#variational) importance
estimate (`data/P13/*/mistuned/`, baseline `data/P07/baseline-0.8.0/`):

| Mistuning (%) | 0 | 5 | 10 | 15 | 20 | 25 | 30 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100/1, baseline | −13.4 / −20.3 | −14.8 / −12.1 | −26.4 / −27.6 | −14.1 / −14.1 | −9.1 / −14.2 | −3.9 / −inf | 7.3 / 2.5 |
| 100/1, 30 Hz floor | −13.4 / −17.6 | −14.9 / −14.3 | −26.4 / −26.5 | −14.2 / −17.0 | −9.1 / −11.9 | −4.0 / −7.3 | 7.3 / 6.9 |
| 100/1, threshold | −12.9 / −14.7 | −13.5 / −13.0 | −16.2 / −16.0 | −23.2 / −26.6 | −16.9 / −17.2 | −8.6 / −10.8 | −4.1 / −2.2 |
| 200/2, baseline | −20.6 / −18.9 | −13.9 / −14.3 | −31.2 / −19.2 | −12.1 / 5.1 | 21.7 / 29.6 | 59.9 / 56.1 | 79.4 / 79.5 |
| 200/2, 30 Hz floor | −20.7 / −19.1 | −14.0 / −14.8 | −31.3 / −18.1 | −12.2 / 5.3 | 21.6 / 32.2 | 59.9 / 55.3 | 79.3 / 80.2 |
| 200/2, threshold | −20.6 / −18.9 | −13.9 / −14.3 | −31.2 / −19.2 | −12.1 / 5.1 | 21.7 / 29.6 | 59.9 / 56.1 | 79.4 / 79.5 |

Thresholds (Eqn 2, % of f0; `data/P13/thresholds_*.txt`, baseline
`data/P07/thresholds_baseline.txt`):

| Condition | Laplace | Variational importance |
| --- | --- | --- |
| 100/1, baseline | 27.4 | 25.4 (25% left out) |
| 100/1, 30 Hz floor | 27.4 | 27.5 |
| 100/1, threshold | 30.0 | 29.8 |
| 200/2, all three | 17.5 | 12.5 |

#### Two notes, 0 ms

Log odds of two notes (and whistles) against the best one-source reading,
variational importance estimate / ELBO (`data/P13/two_notes_summary_*.txt`,
baseline `data/P07/two_notes_summary_baseline.txt`):

| Interval | Baseline | 30 Hz floor | Threshold |
| --- | --- | --- | --- |
| Octave, two | −34.9 / −42.2 | −28.5 / −40.0 | −34.9 / −42.2 |
| Just fifth, two | +54.1 / +53.4 | +54.6 / +53.2 | +54.1 / +53.4 |
| Just fifth, whistles | +2.4 / +3.5 | +1.2 / +1.8 | +2.4 / +3.5 |

#### ABA, 100 ms, threshold

Log odds of two streams over one, variational importance estimate plus the
structure prior, as P10 (`data/P13/threshold/aba/`):

| Semitones | C02 | P10 (both options) | Threshold alone |
| --- | --- | --- | --- |
| 1 | −18.7 | −18.5 | −19.3 |
| 3 | 13.2 | 13.5 | 12.1 |
| 6 | 97.2 | 96.0 | 96.7 |

### What the results show

- **The 30 Hz floor changes nothing.** Every fit reaches the same mode as
  the baseline. Laplace estimates are within 0.1 everywhere, so the only
  change is the prior's density, 0.06 nats per source. The differences in
  the importance estimates (up to 6.4, on the octave) are estimator noise:
  effective sample sizes are 1 to 9, and the ELBO moves by at most 2.2.
- **The threshold of hearing changes only 100 Hz harmonic 1.** At 200/2, on
  both two-note intervals and on ABA (within 1.1 of C02), it gives the same
  numbers as the baseline. At 200/2 and two notes they match to 0.1. At
  100/1 the log odds fall by about 10 from 10% mistuning up (Laplace), and two
  sources are never preferred up to 30%. P10 found the same with dominance
  alone (−8 to −17), and said only dominance did it, because "the
  threshold floor alone was not run". So both options push 100/1 the same
  way, away from listeners (about 1–5%).
- **Why only 100/1:** the threshold floor rises above the flat 20 dB floor
  only below 67 Hz (P10, Setup). It is inferred, not checked, that only at
  100 Hz does the two-source fit of the lowest component reach those
  channels.
- **For decision P13:** the 30 Hz floor could become a default without
  changing any result checked here. Cho made it the default on 2026-11-06,
  so the threshold runs below now need `--paper-floor` to reproduce exactly. It lets f0 go down to the lower limit
  of pitch (P12). The threshold of hearing widens the 100/1 gap with
  listeners, as dominance does, so it should not become a default as it
  stands.
- **Not checked:** other seeds, the other mistuning conditions, two notes
  at other asynchronies, and the floor on ABA.

### Reproduce

```
V="--steps 15000 --tolerance 0.5 --variational-steps 2000"
for opt in "--floor 30" "--threshold-floor --paper-floor"; do
  for p in 0 5 10 15 20 25 30; do
    python tools/bass/scene_mistuned_harmonic.py --f0 100 --harmonic 1 --percents $p $V $opt
    python tools/bass/scene_mistuned_harmonic.py --f0 200 --harmonic 2 --percents $p $V $opt
  done
  python tools/bass/compare_two_notes.py --interval octave --asynchronies 0 --only two $V $opt
  # likewise one@100, one@200, one@400 for the octave; two, one@100, one@200, one@300, whistles for just_fifth
done
for st in 1 3 6; do
  # compare_aba.py has no --paper-floor; since 2026-11-06 its whistles get the 30 Hz floor
  python tools/grammar/compare_aba.py --semitones $st --intervals 0.1 --hypotheses one --steps 15000 --tolerance 0.5 --infer-kernel --variational-steps 2000 --threshold-floor
  python tools/grammar/compare_aba.py --semitones $st --intervals 0.1 --hypotheses two --steps 300 --infer-kernel --variational-steps 2000 --threshold-floor
done
python tools/bass/variational_thresholds.py results/data/P13/floor30/mistuned/*.txt
python tools/bass/two_notes_summary.py results/data/P13/floor30/two_notes/*.txt
```

Each command's output is one file under `results/data/P13/<option>/`, and
`data/P13/jobs.tsv` lists all 52 jobs. Each ran with `OMP_NUM_THREADS=1`.

<a id="listen"></a>

## Sounds of the stimuli and fits

Sounds and cochleagrams as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V9). Each cochleagram is the model's own time-frequency
picture of the sound (BASS's FFT cochleagram: 64 channels from 20 to
9423 Hz, 25 ms windows every 10 ms), the representation the likelihood
compares, colored from dark purple at the 20 dB floor (invisible to the
model) to yellow at the level each subsection gives, the same within each
subsection. Every sound is a 16-bit FLAC file (lossless) at 20 kHz at one
fixed gain for all files, so loudness differences are the model's level
differences. On the project website each link has a player.

<a id="p07-listen"></a>

### P07. Mistuned harmonic and two notes, sparse spectra and a 30 Hz floor

The cochleagrams are colored up to 80 dB, 20 dB above a 60 dB component.

The stimulus is f0 200 Hz with harmonic 2 mistuned by 15% of f0, one of
this experiment's two conditions, where the baseline's two estimates disagree in
sign (−12.1 [Laplace](README.md#laplace), 5.1 variational importance, `data/P07/baseline-0.8.0/`). The
hypotheses (**one source**: a harmonic tone; **harmonic plus whistle**: the
same tone plus a whistle) have this experiment's options: sparse harmonic spectra
and a 30 Hz floor. Each is fitted exactly as in this experiment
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

Prior draws: the dense-spectrum hypotheses' are on [A05](mistuned-harmonic.md#listen), and draws of a sparse harmonic source's prior on [P05](shepard-one-tone.md#p05-listen).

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

<a id="p10-listen"></a>

### P10. Mistuned harmonic, two notes and ABA with a hearing threshold and spectral dominance

Each picture is the cochleagram these fits compare, with each channel floored at the threshold of hearing, colored up to 80 dB (20 dB above a 60 dB component).

The stimulus is [P07's](#p07-listen): f0
200 Hz with harmonic 2 mistuned by 15% of f0. The hypotheses (**one
source** and **harmonic plus whistle**) have this experiment's options: sparse
spectra, the 30 Hz floor, the threshold of hearing and spectral dominance.
Each is fitted exactly as in this experiment (`tools/bass/scene_mistuned_harmonic.py
--sparse-spectrum --floor 30 --threshold-floor --dominance --steps 15000
--tolerance 0.5 --variational-steps 2000`, seed 0). Each hypothesis
reached two modes, and the one with the higher variational log posterior
is rendered (one source: −10702.2 against −10703.5; harmonic plus whistle:
−10687.6 against −10699.5). The rerun reproduces
`data/P10/mistuned/f0-200_h2_p15.txt` to the printed digit: [log odds](README.md#log-odds) 9.8
([Laplace](README.md#laplace)) and 14.3 (variational importance), so the model favors harmonic
plus whistle, as with P07's options alone (16.6). The run took 29 min on
one thread of the cloud machine.

- **Best fit**: the scene at the posterior mode, rendered; for harmonic plus
  whistle, each source alone too.
- **Posterior draws**: two of the variational evidence's 256 importance
  draws, picked with probability proportional to their weights. The weights' effective sample size was 5.7 for one source and 4.0 for harmonic plus whistle; for each, both picks are the same draw.

Prior draws: the options change the likelihood, not the prior, so they are those of [P07](#p07-listen)'s hypotheses.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 15% mistuning | ![200-h2-15pct-stimulus](sounds/P10/200-h2-15pct-stimulus.svg) | [200-h2-15pct-stimulus.flac](sounds/P10/200-h2-15pct-stimulus.flac) |
| Best fit, one source | ![200-h2-15pct-one-fit](sounds/P10/200-h2-15pct-one-fit.svg) | [200-h2-15pct-one-fit.flac](sounds/P10/200-h2-15pct-one-fit.flac) |
| Posterior draw 1, one source | ![200-h2-15pct-one-posterior-0](sounds/P10/200-h2-15pct-one-posterior-0.svg) | [200-h2-15pct-one-posterior-0.flac](sounds/P10/200-h2-15pct-one-posterior-0.flac) |
| Posterior draw 2, one source | ![200-h2-15pct-one-posterior-1](sounds/P10/200-h2-15pct-one-posterior-1.svg) | [200-h2-15pct-one-posterior-1.flac](sounds/P10/200-h2-15pct-one-posterior-1.flac) |
| Best fit, harmonic plus whistle | ![200-h2-15pct-two-fit](sounds/P10/200-h2-15pct-two-fit.svg) | [200-h2-15pct-two-fit.flac](sounds/P10/200-h2-15pct-two-fit.flac) |
| Best fit, harmonic plus whistle: the harmonic source alone | ![200-h2-15pct-two-fit-h0](sounds/P10/200-h2-15pct-two-fit-h0.svg) | [200-h2-15pct-two-fit-h0.flac](sounds/P10/200-h2-15pct-two-fit-h0.flac) |
| Best fit, harmonic plus whistle: the whistle alone | ![200-h2-15pct-two-fit-w0](sounds/P10/200-h2-15pct-two-fit-w0.svg) | [200-h2-15pct-two-fit-w0.flac](sounds/P10/200-h2-15pct-two-fit-w0.flac) |
| Posterior draw 1, harmonic plus whistle | ![200-h2-15pct-two-posterior-0](sounds/P10/200-h2-15pct-two-posterior-0.svg) | [200-h2-15pct-two-posterior-0.flac](sounds/P10/200-h2-15pct-two-posterior-0.flac) |
| Posterior draw 2, harmonic plus whistle | ![200-h2-15pct-two-posterior-1](sounds/P10/200-h2-15pct-two-posterior-1.svg) | [200-h2-15pct-two-posterior-1.flac](sounds/P10/200-h2-15pct-two-posterior-1.flac) |

Made by `tools/samples/option_mistuned_samples.py --f0 200 --harmonic 2 --percent 15 --sparse-spectrum --floor 30 --threshold-floor --dominance` and `tools/samples/listen_tables.py P10` for the table; the files and manifest are in [`sounds/P10/`](sounds/P10/).

<a id="p13-listen"></a>

### P13. Mistuned harmonic, two notes and ABA with the 30 Hz floor or the threshold of hearing alone

Each picture is the cochleagram these fits compare, with each channel floored at the threshold of hearing, colored up to 80 dB (20 dB above a 60 dB component).

The stimulus is f0 100 Hz with harmonic 1 mistuned by 10% of f0, where the
threshold of hearing alone moves the Laplace [log odds](README.md#log-odds) by 10.2 (−26.4 in
the baseline, −16.2 with it). The hypotheses (**one source** and **harmonic
plus whistle**) have the threshold of hearing alone, with the paper's
87.5 Hz floor and dense spectra, as in this experiment. Each is fitted exactly
as here (`tools/bass/scene_mistuned_harmonic.py --threshold-floor
--paper-floor --steps 15000 --tolerance 0.5 --variational-steps 2000`,
seed 0), and the rerun reproduces
`data/P13/threshold/mistuned/f0-100_h1_p10.txt` to the printed digit: log
odds −16.2 (Laplace) and −16.0 (variational importance), so the model
favors one source. The run took 8 min on one thread of the cloud machine.

- **Best fit**: the scene at the posterior mode, rendered; for harmonic plus
  whistle, each source alone too.
- **Posterior draws**: two of the variational evidence's 256 importance
  draws, picked with probability proportional to their weights. The weights' effective sample size was 1.1 for one source and 1.7 for harmonic plus whistle; for each, both picks are the same draw.

Prior draws are on [A05](mistuned-harmonic.md#listen): the threshold changes the likelihood, not the prior (A05's draws use the 30 Hz floor, this experiment's fits 87.5 Hz).

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 10% mistuning | ![100-h1-10pct-stimulus](sounds/P13/100-h1-10pct-stimulus.svg) | [100-h1-10pct-stimulus.flac](sounds/P13/100-h1-10pct-stimulus.flac) |
| Best fit, one source | ![100-h1-10pct-one-fit](sounds/P13/100-h1-10pct-one-fit.svg) | [100-h1-10pct-one-fit.flac](sounds/P13/100-h1-10pct-one-fit.flac) |
| Posterior draw 1, one source | ![100-h1-10pct-one-posterior-0](sounds/P13/100-h1-10pct-one-posterior-0.svg) | [100-h1-10pct-one-posterior-0.flac](sounds/P13/100-h1-10pct-one-posterior-0.flac) |
| Posterior draw 2, one source | ![100-h1-10pct-one-posterior-1](sounds/P13/100-h1-10pct-one-posterior-1.svg) | [100-h1-10pct-one-posterior-1.flac](sounds/P13/100-h1-10pct-one-posterior-1.flac) |
| Best fit, harmonic plus whistle | ![100-h1-10pct-two-fit](sounds/P13/100-h1-10pct-two-fit.svg) | [100-h1-10pct-two-fit.flac](sounds/P13/100-h1-10pct-two-fit.flac) |
| Best fit, harmonic plus whistle: the harmonic source alone | ![100-h1-10pct-two-fit-h0](sounds/P13/100-h1-10pct-two-fit-h0.svg) | [100-h1-10pct-two-fit-h0.flac](sounds/P13/100-h1-10pct-two-fit-h0.flac) |
| Best fit, harmonic plus whistle: the whistle alone | ![100-h1-10pct-two-fit-w0](sounds/P13/100-h1-10pct-two-fit-w0.svg) | [100-h1-10pct-two-fit-w0.flac](sounds/P13/100-h1-10pct-two-fit-w0.flac) |
| Posterior draw 1, harmonic plus whistle | ![100-h1-10pct-two-posterior-0](sounds/P13/100-h1-10pct-two-posterior-0.svg) | [100-h1-10pct-two-posterior-0.flac](sounds/P13/100-h1-10pct-two-posterior-0.flac) |
| Posterior draw 2, harmonic plus whistle | ![100-h1-10pct-two-posterior-1](sounds/P13/100-h1-10pct-two-posterior-1.svg) | [100-h1-10pct-two-posterior-1.flac](sounds/P13/100-h1-10pct-two-posterior-1.flac) |

Made by `tools/samples/option_mistuned_samples.py --f0 100 --harmonic 1 --percent 10 --threshold-floor --paper-floor` and `tools/samples/listen_tables.py P13` for the table; the files and manifest are in [`sounds/P13/`](sounds/P13/).

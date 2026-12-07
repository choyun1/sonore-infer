# P01. One Shepard tone alone

<!-- nav: One Shepard tone -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Rerun** with sparse spectra and a 30 Hz floor: [P05](P05-shepard-one-tone-sparse.md).
**Status:** (page first committed 2026-10-18) first pass, one seed, all 10 tones; search on tone 1.
**Paper target:** none in Cusimano et al.; listeners in Shepard (1964) §I.
**Code:** `src/sonore_infer/stimuli/shepard.py`,
`tools/relative_pitch/one_tone.py`, `tools/relative_pitch/search_tone.py`.
Design: [relative pitch](../docs/design/relative-pitch.md), decisions P3,
P4 and P7.

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).

How does the unchanged model hear one Shepard tone: as one harmonic tone
(and at which octave), as a set of whistles, or as a mix? Shepard's
listeners hear one tone, not a chord [Shepard §I]. This decides what the
pair experiments (P03, P04) compare, and whether the spectrum prior has to
change first (decision P3). This page is
[reference test 8](README.md#reference-tests).

## Setup

- **Stimuli.** Shepard's Eqs. 1–3 with his experiment's values: 10
  components an octave apart under a raised-cosine envelope in dB over log
  frequency, 22 to 56 dB, peak at 155.6 Hz; tones 1 to 10 step through the
  octave in tenths. 125 ms, 10 ms ramps, 50 ms of silence each side
  (0.225 s). Components above 5 kHz left out. Assumptions and departures
  are listed in `shepard.py` (decision P6).
- **Hypotheses** (decision P4), each fitted from a start built from the
  stimulus:
  - `harmonic@F`: one harmonic source with f0 started at component F, one
    per octave reading from the lowest component above 87.5 Hz up to
    1300 Hz. Its harmonics start at the stimulus's component levels, and
    the harmonics the stimulus lacks 30 dB below the loudest.
  - `whistles×N`: one whistle per component at or above 30 dB and above
    87.5 Hz (4 or 5 whistles).
- **The prior floor.** The f0 and whistle-frequency prior is uniform on 3
  to 33.19 ERB number, 87.5 Hz to 8.0 kHz (Table A.2's range, as
  everywhere else). No hypothesis can explain a component below 87.5 Hz.
  The cochleagram reaches down to 20 Hz, so the tone's components between
  20 and 87.5 Hz (2 or 3 per tone, up to 53 dB) are left unexplained by
  every hypothesis. A first pass that started readings below the floor
  gave −inf for them.
- **Evidence.** Adam to convergence (up to 15000 steps, stop when the log
  joint rises by less than 0.5 over 1000 steps), then 2000 [variational](README.md#variational)
  steps and 128 importance samples; ranked by the variational importance
  estimate plus the structure prior, as in
  [B02](B02-two-notes-variational.md). Where [importance sampling](README.md#importance-sampling) failed
  (−inf), the ELBO is used and marked.
- **Search.** The C03 search (`tools/grammar/search_scene.py`, unchanged,
  wrapped to build Shepard tones) on tone 1, as a check that the
  enumerated set is not missing a better structure.

Model as B02: FFT cochleagram with BASS's gain, fixed kernels, likelihood SD
10 dB. One [seed](README.md#seed). Cloud CPU (4-core Xeon, 2.1 GHz); several runs shared it,
so the times are rough.

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz.

Everything else as the default.

## Results

![One tone against whistles, and the reading heard, by tone; P01 and P05](plots/P05-shepard-one-tone.svg)

*Left: the best one-harmonic reading's log posterior minus the whistles' (variational importance plus structure prior; the ELBO where importance failed). Right: that reading's f0. P05's line is the same with sparse spectra and a 30 Hz floor. Drawn by `tools/results_plots.py`.*

Log posteriors are shifted by the likelihood's normalizing term, 4329.7
for a 0.225 s tone (64 channels × 21 windows × 3.222), as on
[C03](C03-search.md); raw outputs in `data/P01/` are not shifted.

| Tone | Best harmonic reading (start) | Its log posterior | Next octave up, relative | Whistles | Whistles, relative to the best harmonic |
| --- | --- | --- | --- | --- | --- |
| 1 | 155.6 Hz | −126.0 | −137.6 | 4 | **+9.3** |
| 2 | 166.8 Hz | −136.8 | −140.7 | 4 | **+20.1** |
| 3 | 89.4 Hz | −95.3 | −51.6 | 5 | −7.3 |
| 4 | 95.8 Hz | −99.0 | −50.4 | 5 | −4.5 |
| 5 | 102.7 Hz | −96.2 | −80.5 | 4 | −0.1 |
| 6 | 110.0 Hz | −107.3 | −76.2 | 4 | **+9.1** |
| 7 | 117.9 Hz | −109.7 | −89.9 | 4 | **+13.6** |
| 8 | 126.4 Hz | −112.2 | −99.7 | 4 | **+14.5** |
| 9 | 135.5 Hz | −118.7 | −114.0 | 4 | **+14.5** (ELBO) |
| 10 | 145.2 Hz | −124.3 | −122.5 | 4 | **+10.1** |

The effective sample size of the importance estimate is 1 to 4 for every
best reading and every whistle set, and the ELBO differs from it by up to
10, so margins under about 10 are not resolved. The [Laplace](README.md#laplace) estimates
agree in sign at 8 of 10 tones (`data/P01/step*.txt`).

**Search on tone 1** (`data/P01/search_step1.txt`, 17 hypotheses, 29 min).
The detector offered whistles at the four components and harmonic tones at
155, 309 and 77 Hz. Its best is a harmonic tone fitted to 310 Hz plus a
whistle at 111 Hz, log posterior −88.9: 37 above the best enumerated
reading (one tone at 155.6 Hz) and 28 above the four whistles.

**Time per hypothesis**, fitted to convergence plus the variational fit:
86 to 247 s; 11 to 15 min per tone for 4 or 5 hypotheses.

## Listen

Sounds and cochleagrams as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V7). Each cochleagram is the model's own time-frequency
picture of the sound (BASS's FFT cochleagram: 64 channels from 20 to
9423 Hz, 25 ms windows every 10 ms), the representation the likelihood
compares, colored from dark purple at the 20 dB floor (invisible to the
model) to yellow at 76 dB (20 dB above the envelope's 56 dB peak), the
same on every picture. Every sound is a 16-bit FLAC file (lossless
compression: the same samples as a WAV file, about a tenth of the size) at
20 kHz at one fixed gain for all files, so loudness differences are the
model's level differences. On the project website each link has a player.

### Stimuli

Shepard's tones 1 to 10 with octave spacing, each 0.225 s (125 ms tone, 50 ms of silence each side).

| Tone | Cochleagram | Listen |
| --- | --- | --- |


### Fits, tone 1

Tone 1's best harmonic reading and its whistles, fitted exactly as on this page (`tools/relative_pitch/one_tone.py --paper-floor`: Adam to convergence, 2000 variational steps, seed 0). Both reproduce `data/P01/step1.txt` to the printed digit. Each fit took about 3 min on one thread of the cloud machine.

There are two posterior draws per hypothesis: two of the variational [evidence](README.md#evidence)'s 256 importance draws, picked with probability proportional to their weights. The weights' effective sample size (1 / Σ w², how many equally weighted draws they are worth) is given with each hypothesis; where it is near 1, both picks are often the same draw.

#### One harmonic source at 155.6 Hz

The best harmonic reading: one harmonic tone, f0 started at the component at 155.6 Hz. Log posterior −126.0 (variational importance plus the structure prior, shifted by 4329.7 as in Results). Effective sample size 2.2 of 256, both picks the same draw.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Best fit | ![tone1-harmonic155.6-fit](sounds/P01/tone1-harmonic155.6-fit.svg) | [tone1-harmonic155.6-fit.flac](sounds/P01/tone1-harmonic155.6-fit.flac) |
| Posterior draw 1 | ![tone1-harmonic155.6-posterior-0](sounds/P01/tone1-harmonic155.6-posterior-0.svg) | [tone1-harmonic155.6-posterior-0.flac](sounds/P01/tone1-harmonic155.6-posterior-0.flac) |
| Posterior draw 2 | ![tone1-harmonic155.6-posterior-1](sounds/P01/tone1-harmonic155.6-posterior-1.svg) | [tone1-harmonic155.6-posterior-1.flac](sounds/P01/tone1-harmonic155.6-posterior-1.flac) |

#### Four whistles

One whistle per component at or above 30 dB and above 87.5 Hz; the model's best on tone 1, by 9.3. Log posterior −116.7 (variational importance plus the structure prior, shifted by 4329.7 as in Results). Effective sample size 1.0 of 256, both picks the same draw.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Best fit | ![tone1-whistlesx4-fit](sounds/P01/tone1-whistlesx4-fit.svg) | [tone1-whistlesx4-fit.flac](sounds/P01/tone1-whistlesx4-fit.flac) |
| Best fit: w0 alone | ![tone1-whistlesx4-fit-w0](sounds/P01/tone1-whistlesx4-fit-w0.svg) | [tone1-whistlesx4-fit-w0.flac](sounds/P01/tone1-whistlesx4-fit-w0.flac) |
| Best fit: w1 alone | ![tone1-whistlesx4-fit-w1](sounds/P01/tone1-whistlesx4-fit-w1.svg) | [tone1-whistlesx4-fit-w1.flac](sounds/P01/tone1-whistlesx4-fit-w1.flac) |
| Best fit: w2 alone | ![tone1-whistlesx4-fit-w2](sounds/P01/tone1-whistlesx4-fit-w2.svg) | [tone1-whistlesx4-fit-w2.flac](sounds/P01/tone1-whistlesx4-fit-w2.flac) |
| Best fit: w3 alone | ![tone1-whistlesx4-fit-w3](sounds/P01/tone1-whistlesx4-fit-w3.svg) | [tone1-whistlesx4-fit-w3.flac](sounds/P01/tone1-whistlesx4-fit-w3.flac) |
| Posterior draw 1 | ![tone1-whistlesx4-posterior-0](sounds/P01/tone1-whistlesx4-posterior-0.svg) | [tone1-whistlesx4-posterior-0.flac](sounds/P01/tone1-whistlesx4-posterior-0.flac) |
| Posterior draw 2 | ![tone1-whistlesx4-posterior-1](sounds/P01/tone1-whistlesx4-posterior-1.svg) | [tone1-whistlesx4-posterior-1.flac](sounds/P01/tone1-whistlesx4-posterior-1.flac) |

### Prior draws

Twelve scenes drawn from the prior of each hypothesis above, with tone 1's sources, seeds 0 to 11, not chosen. Could not be rendered: one harmonic source at 155.6 Hz seed 9. The first three of each are given as sounds; turn-downs to avoid clipping are noted.

One harmonic source at 155.6 Hz:

![prior draws, one harmonic source at 155.6 Hz](sounds/P01/prior-harmonic155.6-sheet.svg)

Four whistles:

![prior draws, four whistles](sounds/P01/prior-whistlesx4-sheet.svg)

| Prior draw | One harmonic source at 155.6 Hz | Four whistles |
| --- | --- | --- |
| Seed 0 | [prior-harmonic155.6-0.flac](sounds/P01/prior-harmonic155.6-0.flac) | [prior-whistlesx4-0.flac](sounds/P01/prior-whistlesx4-0.flac) (turned down 18.7 dB) |
| Seed 1 | [prior-harmonic155.6-1.flac](sounds/P01/prior-harmonic155.6-1.flac) | [prior-whistlesx4-1.flac](sounds/P01/prior-whistlesx4-1.flac) (turned down 19.1 dB) |
| Seed 2 | [prior-harmonic155.6-2.flac](sounds/P01/prior-harmonic155.6-2.flac) | [prior-whistlesx4-2.flac](sounds/P01/prior-whistlesx4-2.flac) |

Made by `tools/samples/shepard_tone_samples.py --paper-floor` (`--stimuli`, `--priors`, then one process per hypothesis with `--only`) and `tools/samples/listen_tables.py P01` for the tables; the files and manifests are in [`sounds/P01/`](sounds/P01/).

## What it says

- **The octave the model hears is set by the prior floor, not by
  Shepard's envelope.** The best reading is always the lowest component
  above 87.5 Hz, 50 to 140 ahead of the next octave up in log posterior
  (natural log; the [log odds](README.md#log-odds) of the two readings). It climbs from
  89 Hz at tone 3 to 167 Hz at tone 2 and then drops an octave. Its log
  posterior is best at tones 3 to 5 and worst at tones 1 and 2. Probably
  (inferred, not tested) because at tones 1 and 2 a 53 dB component sits
  just below the floor, unexplained, while at tones 3 to 5 the strongest
  unexplained one is an octave lower and 5 to 7 dB weaker.
- **One harmonic tone is not clearly preferred.** Whistles (one whistle
  per component) win by 9 to 20 in log odds at 7 of 10 tones, and the two are within the estimates' noise at tones 3
  to 5. Shepard's listeners hear one tone at every step.
- **The search finds a better mix than either.** On tone 1, a tone at
  310 Hz plus a whistle at 111 Hz beats both enumerated hypotheses by about
  30. So decision P4's enumerated set misses the model's preferred reading,
  at least on tone 1.
- **Energy below 87.5 Hz is unexplained by construction.** It costs every
  hypothesis about equally on a tone, so it does not change the rankings
  within a tone, but it changes which octave is read and makes tones
  differ from each other. A pair experiment (P03) would inherit this.
- **Not checked here:** other seeds and other tones in the search. A lower
  prior floor (30 Hz) and a sparse-spectrum prior (decision P3 (B))
  together were run as [P05](P05-shepard-one-tone-sparse.md): one tone
  then wins at all 10 tones. The 30 Hz floor alone, which is the default
  since 2026-11-06, has not been run on one Shepard tone.
- As [reference test 8](README.md#reference-tests) this is a **miss**:
  the pass rule asks for one harmonic source preferred over separate
  whistles, as Shepard's listeners hear one tone, and here whistles win at
  7 of 10 tones. The test is still to be rerun on today's default model
  (30 Hz floor, no sparse spectra; design model-library K3).

## Reproduce

Rebuilt on 2026-11-01 from the settings the outputs' headers and this page's
setup record; the commands themselves were not recorded at the time and
have not been rerun. One tone per output file:

```
for n in 1 2 3 4 5 6 7 8 9 10; do
    python tools/relative_pitch/one_tone.py --steps-of-circle $n > step$n.txt
done
python tools/relative_pitch/search_tone.py shepard:1 > search_step1.txt
```

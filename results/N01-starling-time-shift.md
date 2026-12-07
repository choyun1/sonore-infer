# N01. Starlings' ABA stimuli, human front end

<!-- nav: Starling stimuli, human ear -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** first pass, seed 0 (2026-12-01); a baseline for N02 and N03, not a prediction. **Target:** none in
Cusimano et al.; the birds' data are Itatani & Klump (2014), *PNAS*
111(29), Fig. 1B. **Code:** `tools/grammar/compare_aba.py --stimulus
time-shift`, `src/sonore_infer/stimuli/time_shift.py`. Design:
[other species](../docs/design/other-species.md), decisions N2 and N7, and
the N01 settings in its §8.

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).

The first experiment with another species as the observer. Itatani &
Klump trained European starlings to detect a delayed B tone in a run of
regular ABA- triplets. The delay a bird needed rose with the frequency gap
between A and B, which they read as the birds hearing A and B in separate
streams, where timing across streams is harder to judge. Before changing
anything for the bird, what does the C02 model, with its human front end
and the paper's priors, make of the birds' stimuli? This experiment asks
only that; N02 swaps in a starling front end and N03 maps the [log odds](README.md#log-odds) to
the birds' task (decision N7).

## Setup

The birds' regular triplets (`stimuli.time_shift`, IK14 Methods): 40 ms
tones with 5 ms raised-cosine ramps, a tone slot every 80 ms (A B A
silence), 65 dB with no level rove (the birds' ±3 dB rove is left out),
B 0, 6 or 12 semitones above A. A at 0.5, 1 and 2 kHz, so every tone stays
below 5 kHz, where the starling audiogram is still well below 65 dB
(decision N4). Otherwise as [C02](C02-aba-streaming.md): four triplets in
3.1 s starting 50 ms in, the same two hypotheses (one whistle with all 12
tones, 652 parameters; one whistle for the A tones and one for the B
tones, 1280), each started from the stimulus's own tones, trajectories and
all timing inferred, each GP's sigma and lengthscale inferred, the
human-ERB FFT cochleagram with BASS's gain. Both hypotheses are fitted
until the best log joint rises by less than 0.5 over 1000 Adam steps (at
most 15 000): the one-stream fits took 1165 to 8374 steps, the two-stream
fits 1222 to 1225. Variational [evidence](README.md#evidence) with 2000 steps, [seed](README.md#seed) 0. All 18
fits on Cho's PC, five at a time; each took 1272 to 2230 s
(`seconds` column in `data/N01/fits/`).

The 0-semitone stimulus is a run of identical tones; the birds heard it as
the baseline condition.

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- Each GP's $\sigma$ and $\ell$ inferred (`infer_kernel`), with Table A.2's priors.
- The cochleagram is the human one (ERB-spaced channels), though the listener is a starling.

Everything else as the default.

## Results

Log odds of two streams over one, [variational](README.md#variational) importance estimate
(`data/N01/map.txt`; positive favors two streams):

| Semitones \ A frequency | 500 Hz | 1000 Hz | 2000 Hz |
| --- | --- | --- | --- |
| 0 | −23.7 | −24.5 | −27.1 |
| 6 | 50.5 | 76.0 | 98.9 |
| 12 | 61.7 | 76.2 | 78.5 |

The ELBO and [Laplace](README.md#laplace) estimates give the same signs everywhere. The ELBO is
within 9.1 of this table in every cell; Laplace is within 12.6 at 0 and 6
semitones and 24 to 28 higher at 12 semitones (`data/N01/map.txt`).

No margin is under 10, so no cell is rerun on seeds 1 to 4 (decision N8).

The birds (Itatani & Klump, Fig. 1B, read by eye): the delay threshold was
about 28, 34 and 40.5 % of the 40 ms tone, that is about 11, 14 and 16 ms,
at 0, 6 and 12 semitones.

For comparison, C02's nearest cell (A at 1000 Hz, 83 ms, but 50 ms tones at
70 dB): +92.1 at 6 semitones and +83.9 at 12 [C02, `data/C02/map.txt`].

## Plots

![N01-starling-time-shift](plots/N01-starling-time-shift.svg)

*Left: log odds of two streams over one, variational importance estimate,
seed 0, from [`data/N01/`](data/N01/), by semitones for each A frequency.
Right: the starlings' delay thresholds read by eye from Itatani & Klump's
Fig. 1B. The two panels are different measures; N03 is the experiment
that maps one to the other.*

## Listen

Sounds and cochleagrams as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V7): BASS's FFT cochleagram (64 channels from 20 to
9423 Hz, 25 ms windows every 10 ms), colored from dark purple at the 20 dB
floor to yellow at 85 dB, the same on every picture; 16-bit FLAC files
at 20 kHz at one fixed gain, so loudness differences are the model's level
differences. On the project website each link has a player. The 65 dB tones peak 35 dB below full scale.

The stimuli are the birds' regular triplets with A at 1000 Hz and B 0, 6
and 12 semitones above (the middle column of the table above; at 0
semitones every tone is the same). The hypotheses are C02's: **one
stream** (one whistle with all 12 tones) and **two streams** (one whistle
for the 8 A tones, w0, and one for the 4 B tones, w1), fitted as on this
page (both until the log joint rises by less than 0.5 over 1000 Adam
steps, kernels inferred, variational evidence with 2000 steps, seed 0) by
`aba_samples.py --a-freq 1000`. **Posterior draws** are two of the
variational evidence's 256 importance draws, picked with probability
proportional to their weights (effective sample size 1.4 to 13.3).

Refit against `data/N01/map.txt` (variational log odds of two streams over
one): −26.2 at 0 semitones (map −24.5), 75.7 at 6 (map 76.0) and 81.4 at 12
(map 76.2). The one-stream fits stopped after 1166, 6213 and 7496 steps
(the page's range is 1165 to 8374). The 12-semitone value is 5.2 higher,
within the spread of these variational estimates between runs on
different machines seen on [C02](C02-aba-streaming.md#listen) and
[B04](B04-two-notes-seeds.md#listen); every sign is the same. All numbers
are in the manifests in [`sounds/N01/`](sounds/N01/).

### Same tones (0 semitones)

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, A 1000 Hz, B 0 semitones above | ![1000hz-0st-stimulus](sounds/N01/1000hz-0st-stimulus.svg) | [1000hz-0st-stimulus.flac](sounds/N01/1000hz-0st-stimulus.flac) |
| Best fit, one stream | ![1000hz-0st-one-fit](sounds/N01/1000hz-0st-one-fit.svg) | [1000hz-0st-one-fit.flac](sounds/N01/1000hz-0st-one-fit.flac) |
| Posterior draw 1, one stream | ![1000hz-0st-one-posterior-0](sounds/N01/1000hz-0st-one-posterior-0.svg) | [1000hz-0st-one-posterior-0.flac](sounds/N01/1000hz-0st-one-posterior-0.flac) |
| Posterior draw 2, one stream | ![1000hz-0st-one-posterior-1](sounds/N01/1000hz-0st-one-posterior-1.svg) | [1000hz-0st-one-posterior-1.flac](sounds/N01/1000hz-0st-one-posterior-1.flac) |
| Best fit, two streams | ![1000hz-0st-two-fit](sounds/N01/1000hz-0st-two-fit.svg) | [1000hz-0st-two-fit.flac](sounds/N01/1000hz-0st-two-fit.flac) |
| Best fit, two streams: the A stream (w0) alone | ![1000hz-0st-two-fit-w0](sounds/N01/1000hz-0st-two-fit-w0.svg) | [1000hz-0st-two-fit-w0.flac](sounds/N01/1000hz-0st-two-fit-w0.flac) |
| Best fit, two streams: the B stream (w1) alone | ![1000hz-0st-two-fit-w1](sounds/N01/1000hz-0st-two-fit-w1.svg) | [1000hz-0st-two-fit-w1.flac](sounds/N01/1000hz-0st-two-fit-w1.flac) |
| Posterior draw 1, two streams | ![1000hz-0st-two-posterior-0](sounds/N01/1000hz-0st-two-posterior-0.svg) | [1000hz-0st-two-posterior-0.flac](sounds/N01/1000hz-0st-two-posterior-0.flac) |
| Posterior draw 2, two streams | ![1000hz-0st-two-posterior-1](sounds/N01/1000hz-0st-two-posterior-1.svg) | [1000hz-0st-two-posterior-1.flac](sounds/N01/1000hz-0st-two-posterior-1.flac) |

### B 6 semitones above A

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, A 1000 Hz, B 6 semitones above | ![1000hz-6st-stimulus](sounds/N01/1000hz-6st-stimulus.svg) | [1000hz-6st-stimulus.flac](sounds/N01/1000hz-6st-stimulus.flac) |
| Best fit, one stream | ![1000hz-6st-one-fit](sounds/N01/1000hz-6st-one-fit.svg) | [1000hz-6st-one-fit.flac](sounds/N01/1000hz-6st-one-fit.flac) |
| Posterior draw 1, one stream | ![1000hz-6st-one-posterior-0](sounds/N01/1000hz-6st-one-posterior-0.svg) | [1000hz-6st-one-posterior-0.flac](sounds/N01/1000hz-6st-one-posterior-0.flac) |
| Posterior draw 2, one stream | ![1000hz-6st-one-posterior-1](sounds/N01/1000hz-6st-one-posterior-1.svg) | [1000hz-6st-one-posterior-1.flac](sounds/N01/1000hz-6st-one-posterior-1.flac) |
| Best fit, two streams | ![1000hz-6st-two-fit](sounds/N01/1000hz-6st-two-fit.svg) | [1000hz-6st-two-fit.flac](sounds/N01/1000hz-6st-two-fit.flac) |
| Best fit, two streams: the A stream (w0) alone | ![1000hz-6st-two-fit-w0](sounds/N01/1000hz-6st-two-fit-w0.svg) | [1000hz-6st-two-fit-w0.flac](sounds/N01/1000hz-6st-two-fit-w0.flac) |
| Best fit, two streams: the B stream (w1) alone | ![1000hz-6st-two-fit-w1](sounds/N01/1000hz-6st-two-fit-w1.svg) | [1000hz-6st-two-fit-w1.flac](sounds/N01/1000hz-6st-two-fit-w1.flac) |
| Posterior draw 1, two streams | ![1000hz-6st-two-posterior-0](sounds/N01/1000hz-6st-two-posterior-0.svg) | [1000hz-6st-two-posterior-0.flac](sounds/N01/1000hz-6st-two-posterior-0.flac) |
| Posterior draw 2, two streams | ![1000hz-6st-two-posterior-1](sounds/N01/1000hz-6st-two-posterior-1.svg) | [1000hz-6st-two-posterior-1.flac](sounds/N01/1000hz-6st-two-posterior-1.flac) |

### B 12 semitones above A

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, A 1000 Hz, B 12 semitones above | ![1000hz-12st-stimulus](sounds/N01/1000hz-12st-stimulus.svg) | [1000hz-12st-stimulus.flac](sounds/N01/1000hz-12st-stimulus.flac) |
| Best fit, one stream | ![1000hz-12st-one-fit](sounds/N01/1000hz-12st-one-fit.svg) | [1000hz-12st-one-fit.flac](sounds/N01/1000hz-12st-one-fit.flac) |
| Posterior draw 1, one stream | ![1000hz-12st-one-posterior-0](sounds/N01/1000hz-12st-one-posterior-0.svg) | [1000hz-12st-one-posterior-0.flac](sounds/N01/1000hz-12st-one-posterior-0.flac) |
| Posterior draw 2, one stream | ![1000hz-12st-one-posterior-1](sounds/N01/1000hz-12st-one-posterior-1.svg) | [1000hz-12st-one-posterior-1.flac](sounds/N01/1000hz-12st-one-posterior-1.flac) |
| Best fit, two streams | ![1000hz-12st-two-fit](sounds/N01/1000hz-12st-two-fit.svg) | [1000hz-12st-two-fit.flac](sounds/N01/1000hz-12st-two-fit.flac) |
| Best fit, two streams: the A stream (w0) alone | ![1000hz-12st-two-fit-w0](sounds/N01/1000hz-12st-two-fit-w0.svg) | [1000hz-12st-two-fit-w0.flac](sounds/N01/1000hz-12st-two-fit-w0.flac) |
| Best fit, two streams: the B stream (w1) alone | ![1000hz-12st-two-fit-w1](sounds/N01/1000hz-12st-two-fit-w1.svg) | [1000hz-12st-two-fit-w1.flac](sounds/N01/1000hz-12st-two-fit-w1.flac) |
| Posterior draw 1, two streams | ![1000hz-12st-two-posterior-0](sounds/N01/1000hz-12st-two-posterior-0.svg) | [1000hz-12st-two-posterior-0.flac](sounds/N01/1000hz-12st-two-posterior-0.flac) |
| Posterior draw 2, two streams | ![1000hz-12st-two-posterior-1](sounds/N01/1000hz-12st-two-posterior-1.svg) | [1000hz-12st-two-posterior-1.flac](sounds/N01/1000hz-12st-two-posterior-1.flac) |

### Prior draws

Twelve scenes drawn from the prior of each hypothesis, with the sources of
the 6 semitone stimulus (one whistle with 12 events; two whistles with 8
and 4 events) and kernels drawn too, in the 3.1 s window, seeds 0 to 11,
none chosen; all could be rendered and none had to be turned down.

One stream:

![prior draws, one stream](sounds/N01/prior-one-sheet.svg)

Two streams:

![prior draws, two streams](sounds/N01/prior-two-sheet.svg)

| Prior draw | One stream | Two streams |
| --- | --- | --- |
| Seed 0 | [prior-one-0.flac](sounds/N01/prior-one-0.flac) | [prior-two-0.flac](sounds/N01/prior-two-0.flac) |
| Seed 1 | [prior-one-1.flac](sounds/N01/prior-one-1.flac) | [prior-two-1.flac](sounds/N01/prior-two-1.flac) |
| Seed 2 | [prior-one-2.flac](sounds/N01/prior-one-2.flac) | [prior-two-2.flac](sounds/N01/prior-two-2.flac) |

Made by `tools/samples/aba_samples.py --a-freq 1000 --out results/sounds/N01`
(`--priors --semitones 6`, then one process per stimulus and hypothesis;
18 to 29 min each on one thread of the cloud machine, four at a time) and
`tools/samples/listen_tables.py N01`.

## What it says

- **This is a baseline, not a prediction.** The model's output is
  evidence for one stream against two; the birds' data are delay
  thresholds in ms, so nothing here is compared number for number, and
  nothing in the model is a starling's yet. A prediction the birds' data
  could refute needs the task model (N03, decision N6 (A)).
- **Sign:** one stream at 0 semitones and two at 6 and 12, at every A
  frequency, by 23 or more. This was expected before the run: at 0
  semitones every tone is the same, and C02 already gave two streams at 6
  and 12 semitones on similar stimuli. It shows the stimuli and the runner
  work, and agrees in direction with the birds' rising thresholds.
- **Grading between 6 and 12 semitones:** the birds' threshold rises by
  about 2.6 ms from 6 to 12 semitones. The model's log odds rise from 6 to
  12 at 500 Hz (50.5 to 61.7), stay flat at 1000 Hz (76.0, 76.2) and fall at
  2000 Hz (98.9 to 78.5). These differences (11 to 20) are larger than
  C02's seed-to-seed spread (SD about 1), though the seed there changed
  only the evidence draws, not the fits, and the fits have not been
  started elsewhere. So the log odds alone do not carry the birds'
  6-to-12 difference in a consistent way, as the design suspected from
  C02 (other-species.md §5.1). Whether a task model (decision N6 (A)) would
  carry it is N03's question.
- **A frequency:** at 6 semitones the log odds grow with A frequency (50.5,
  76.0, 98.9). Part of this may be the filters: on the Glasberg & Moore ERB
  scale a 6-semitone gap spans about 2.3, 2.7 and 2.9 ERBs at A = 0.5, 1
  and 2 kHz [estimate, calculated from the formula, not from the run],
  because human filters are relatively wider at low frequencies. The 12
  semitone row does not follow the same order, so this is not checked.
  The birds' thresholds read here (Fig. 1B) are given by separation only,
  so this cannot yet be compared with the birds.
- **Front end:** these are human filters. The starling's are wider
  (Dooling et al.'s critical ratios are 3.5 to 8 dB above human, §5.3 of
  the design), which should push towards one stream at 6 semitones. N02
  tests that, first with the human filters widened 2, 3 and 4 times.

## Reproduce

```
python tools/run_seeds.py --out n01 --only n01 --seeds 0 --tolerance 0.5 --jobs 5
python tools/grammar/aba_map.py n01/n01 > map.txt
python tools/results_plots.py
```

On Cho's PC with `CUDA_VISIBLE_DEVICES=-1`; each fit runs on one thread.
The outputs are in [`data/N01/fits/`](data/N01/fits/), one file per
stimulus.

## Open

- The variational importance estimates rest on few effective samples
  (`vi_ess` 1 to 15), as in C02.
- The level rove and the birds' long background before each target are
  left out; the design notes the second may matter through buildup (O01).
- Why the log odds at 6 semitones grow with A frequency, and why 12
  semitones at 2 kHz is below 6.

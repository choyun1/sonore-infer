# N03. The starlings' time-shift task in the model, online

<!-- nav: Starlings' time-shift task -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** first pass, online check on 6 stimuli (2026-12-02); the
prediction for a whole session is the closed form. **Target:** Itatani &
Klump (2014), *PNAS* 111(29), Fig. 1B. **Code:**
`tools/other_species/time_shift_online.py`, `tools/other_species/n03_summary.py`,
`tools/other_species/rhythm_surprise.py`. Design:
[other species](../docs/design/other-species.md) §9, decisions N9 to N12.

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).

Itatani & Klump's starlings heard regular ABA- triplets all session and
left a perch when a target triplet's B tone came late. Their threshold
delay rose with the gap between A and B: about 11, 14 and 16 ms at 0, 6
and 12 semitones [Fig. 1B, read by eye]. [N01](N01-starling-time-shift.md)
showed only that the model hears one stream at 0 semitones and two at 6
and 12. Does the model, given the birds' task, predict their thresholds?
This page is [reference test 9](README.md#reference-tests).

Decision N9 reads the task as an ideal observer: the sound is scored as a
sham (B on time) against a delayed target. In this model the two differ in
the rhythm prior, the normal-gamma prior on each source's log rests, so the
task variable is how much less probable the target makes the timing of the
B tone's source, mixed over one and two streams by their posterior. N10
sets one criterion, the value at the birds' 0-semitone threshold, and
predicts the rest with nothing else fitted. The **closed form** (§9.2 of
the design) computes the task variable directly from the rhythm prior's
formula at the stimulus's own onsets, with no fitting; N11 checks it
against online runs (which fit the onsets) on short stretches; N12 counts all
the rhythm history the model keeps.

## Setup

Itatani & Klump's triplets (`stimuli.time_shift`): 40 ms tones, 5 ms
ramps, a tone slot every 80 ms, 65 dB, no level rove; A at 1000 Hz; B 0 or
6 semitones above. 22 regular triplets, then a target whose B tone is 0
(sham), 16 or 36 ms late, after a 50 ms lead: 7.41 s in all, about the
longest of the birds' waits (7 s).

Each of the paper's two hypotheses is run online, in one pass, with O02's
defaults (`run_online`: 100 ms windows, 1 s lag, at most 2000 Adam steps
per window with patience 50, evidence every 0.5 s, past summarized),
started from the stimulus's own tones. At the end of the sound the tool
prints each structure's log posterior and the task variable: the drop in
the rhythm prior of the B tone's source from the target B on time (the
fitted first A of the triplet plus 80 ms) to where it was fitted, with the
fitted durations, and the same at the stimulus's own onsets. Twelve runs
on Cho's PC, one thread each, six at a time (`tools/run_seeds.py --only
n03`); each took 0.6 to 3.3 h (`data/N03/summary.txt`).

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- The cochleagram is the human one (ERB-spaced channels), though the listener is a starling.
- The task variable is read from the timing prior of §1.2 (the drop in the B source's rhythm prior); this is a readout, not a change to the model.

Everything else as the default.

## Results

From `data/N03/summary.txt` (`n03_summary.py`); drops in nats:

| Semitones | Delay (ms) | Log odds, two vs one | Drop, one stream (fitted / stimulus) | Drop, two streams (fitted / stimulus) | Task variable (mixed) |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | −48.4 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 |
| 0 | 16 | −47.6 | 0.826 / 0.836 | 0.015 / 0.015 | 0.826 |
| 0 | 36 | −40.0 | 9.125 / 10.082 | 0.083 / 0.083 | 9.125 |
| 6 | 0 | 562.7 | 0.019 / 0.000 | 0.000 / 0.000 | 0.000 |
| 6 | 16 | 581.7 | 1.719 / 0.836 | 0.016 / 0.015 | 0.016 |
| 6 | 36 | 564.5 | 8.609 / 10.082 | 0.084 / 0.083 | 0.084 |

- **The fits find the tones.** Where a structure wins, its drop at the
  fitted onsets is within 0.001 of the closed form at the stimulus's onsets
  (two streams at 6 semitones), within 0.01 at 16 ms and 1.0 below at 36 ms
  (one stream at 0 semitones). The one-stream fit at 6 semitones, which
  loses by over 500, strays further (1.72 against 0.84).
- **The structure is all or none.** The log odds are −40 to −48 at 0
  semitones and +563 to +582 at 6, so the mix is pure in both. The 36 ms
  delay moves the 0-semitone odds by 8 towards two streams. The 6-semitone
  margin is far larger than N01's batch value at 1000 Hz (+76); the online
  one-stream fit took up to 3913 Adam steps a window there, and at this
  budget online one-stream fits have been found short of their maximum
  before (O03), so the margin is overstated; its sign is not in doubt.
- **The prediction.** With N10's criterion, the drop with one stream at
  11.2 ms and the background going on (0.385 nats; `rhythm_surprise.py
  --triplets 24 --target 23`), two streams reach it only at about 46 ms
  (0.230 at 36 ms, 0.447 at 50 ms, same command) [estimate: closed form,
  interpolated]. So with about 7 s of history the model predicts a
  threshold of about 46 ms at 6 semitones, beyond the birds' largest delay
  (36 ms), where the birds' is about 14 ms. 12 semitones would give the
  same, since its structure is as firmly two streams [N01].
- **With the whole session's history** (N12 (A)), the closed form reverses
  the order: two streams sharpen with every triplet and pass one stream's
  drop by about 1000 triplets, so the predicted thresholds at 6 and 12
  semitones fall below the 0-semitone one (design §9.2). The online runs
  cannot reach that length; they check only that the fits behave as the
  closed form assumes over the first 7 s.

**A setup error in these runs.** Each sound ends with the target triplet,
so the B source has no B after the target, and only one of the two rests
the delay changes is scored. The birds' background went on. For the
winning structure at 0 semitones this hardly matters (0.836 against 0.839
at 16 ms), but for two streams it makes the drop about three times too
small (0.015 against 0.045 at 16 ms; 0.083 against 0.230 at 36 ms;
`n03_summary.py`'s closed-form columns). The online check is unaffected,
since it compares fitted with stimulus onsets on the same sounds; the
prediction above uses the closed form with the background going on.

## Plots

![N03-task-variable](plots/N03-task-variable.svg)

*The task variable against the B tone's delay: the online runs (mixed over
structures, from [`data/N03/runs/`](data/N03/runs/)), the closed form with
the target last (as the runs) and with one more triplet after it (as the
birds heard it), and N10's criterion. Left, 0 semitones (one stream wins);
right, 6 semitones (two streams win), on a scale fifty times finer.*

## Listen

Sounds and cochleagrams as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V7). Each cochleagram is the model's own time-frequency
picture of the sound (BASS's FFT cochleagram: 64 channels from 20 to
9423 Hz, 25 ms windows every 10 ms), the representation the likelihood
compares, colored from dark purple at the 20 dB floor (invisible to the
model) to yellow at 85 dB (20 dB above the 65 dB tones), the same on every
picture, and shows the whole 7.41 s. Every sound is a 16-bit FLAC file (lossless compression: the same samples as a WAV file, about a tenth of the size) at
20 kHz at one fixed gain for all files, so loudness differences are the
model's level differences; the 65 dB tones peak 35 dB below full scale. On
the project website each link has a player. The delay is in the last
triplet: the target's B tone is due at 7.170 s and comes at 7.206 s when
36 ms late.

### Stimuli

The four corners of the table above: 0 and 6 semitones, with the target's
B tone on time (sham) and 36 ms late.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| 0 semitones, target B 0 ms late | ![0st-0ms-stimulus](sounds/N03/0st-0ms-stimulus.svg) | [0st-0ms-stimulus.flac](sounds/N03/0st-0ms-stimulus.flac) |
| 0 semitones, target B 36 ms late | ![0st-36ms-stimulus](sounds/N03/0st-36ms-stimulus.svg) | [0st-36ms-stimulus.flac](sounds/N03/0st-36ms-stimulus.flac) |
| 6 semitones, target B 0 ms late | ![6st-0ms-stimulus](sounds/N03/6st-0ms-stimulus.svg) | [6st-0ms-stimulus.flac](sounds/N03/6st-0ms-stimulus.flac) |
| 6 semitones, target B 36 ms late | ![6st-36ms-stimulus](sounds/N03/6st-36ms-stimulus.svg) | [6st-36ms-stimulus.flac](sounds/N03/6st-36ms-stimulus.flac) |

### Online fits, 6 semitones, 36 ms

The two hypotheses (**one stream**: one whistle source, a
frequency-modulated sinusoid, with all 69 tones as its events; **two
streams**: one whistle with the 46 A tones, w0, and one with the 23 B
tones, w1) run online on the 6 semitone, 36 ms stimulus exactly as above
(`tools/other_species/time_shift_online.py`'s defaults), with each
structure's scene at the last window rendered, and each stream alone for
two streams. The rerun gives log posteriors −153627.4 (one stream) and
−153062.6 (two streams), so log odds of two streams over one of 564.8,
against 564.5 on Cho's PC (`data/N03/runs/a1000_st6_d36_*_seed0.txt`; each
log posterior differs by 0.1 to 0.4, from the machine). The one-stream run
took 69 min and the two-stream run 33 min on one thread of the cloud
machine.

There are **no posterior draws** here (decision V4 cannot apply): the
online run's evidence is a Laplace estimate made window by window for the
log odds only, and it keeps no importance draws to pick from.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| One stream | ![6st-36ms-one-fit](sounds/N03/6st-36ms-one-fit.svg) | [6st-36ms-one-fit.flac](sounds/N03/6st-36ms-one-fit.flac) |
| Two streams | ![6st-36ms-two-fit](sounds/N03/6st-36ms-two-fit.svg) | [6st-36ms-two-fit.flac](sounds/N03/6st-36ms-two-fit.flac) |
| Two streams: the A stream (w0) alone | ![6st-36ms-two-fit-w0](sounds/N03/6st-36ms-two-fit-w0.svg) | [6st-36ms-two-fit-w0.flac](sounds/N03/6st-36ms-two-fit-w0.flac) |
| Two streams: the B stream (w1) alone | ![6st-36ms-two-fit-w1](sounds/N03/6st-36ms-two-fit-w1.svg) | [6st-36ms-two-fit-w1.flac](sounds/N03/6st-36ms-two-fit-w1.flac) |

### Prior draws

Twelve scenes drawn from the prior of each hypothesis, with the sources of
the 6 semitone, 36 ms stimulus (one whistle with 69 events; two whistles
with 46 and 23 events), seeds 0 to 11, not chosen; all could be rendered.
Of the three written as sounds, one-stream seed 2 was turned down by
8.7 dB and two-stream seed 1 by 18.9 dB to avoid clipping.

One stream:

![prior draws, one stream](sounds/N03/prior-one-sheet.svg)

Two streams:

![prior draws, two streams](sounds/N03/prior-two-sheet.svg)

| Prior draw | One stream | Two streams |
| --- | --- | --- |
| Seed 0 | [prior-one-0.flac](sounds/N03/prior-one-0.flac) | [prior-two-0.flac](sounds/N03/prior-two-0.flac) |
| Seed 1 | [prior-one-1.flac](sounds/N03/prior-one-1.flac) | [prior-two-1.flac](sounds/N03/prior-two-1.flac) (turned down 18.9 dB) |
| Seed 2 | [prior-one-2.flac](sounds/N03/prior-one-2.flac) (turned down 8.7 dB) | [prior-two-2.flac](sounds/N03/prior-two-2.flac) |

Made by `tools/samples/time_shift_samples.py` (`--stimuli`, `--priors`,
then `--hypothesis one` and `two`) and `tools/samples/listen_tables.py
N03` for the tables. 0.9 MB in all.

## What it says

- The model, read through the birds' task, fails against them, and in the
  way the design estimated before any run: with a few seconds of history,
  separating the tones into two streams makes the delay far harder to
  detect (about 46 ms against the birds' 14), and with a whole session's
  history it makes it easier. Neither gives the birds' modest rise from 11
  to 16 ms, and 6 and 12 semitones come out alike.
- The cause is the rhythm prior. It treats a source's rests as draws from
  one distribution whose mean and spread it learns from the rests so far,
  in any order (it has no notion of a period), and it keeps every rest.
  With one stream the rests alternate (40, 40, 120 ms), so the learned
  spread stays wide and a late tone is little surprise. With two streams
  each source's rests are all equal, so the learned spread shrinks with
  every rest heard and a late tone becomes ever more surprising. So the
  more history the model keeps, the more two streams favor detection, and
  how much history counts decides the sign of the result.
- What this does not test: whether the likelihood terms cancel between
  sham and delayed hypotheses, as N9 (C) assumes (the runs score the
  rhythm prior at the fitted onsets, not both hypotheses through the whole
  model); the level rove; frequencies other than 1000 Hz; 12 semitones
  online.
- As [reference test 9](README.md#reference-tests) this is a **miss**:
  the pass rule asks for a 6-semitone threshold within 2x of the birds'
  14 ms, with the criterion set at 0 semitones (N10), and the model gives
  about 46 ms, more than 3 times.

## Reproduce

```
.venv\Scripts\python.exe tools/run_seeds.py --out n03 --only n03 --seeds 0 --jobs 6   # Cho's PC, about 4 h
python tools/other_species/n03_summary.py n03/n03 > summary.txt
python tools/other_species/rhythm_surprise.py --triplets 24 --target 23 --delays-ms 11.2 36 50
python tools/results_plots.py
```

The twelve outputs are in [`data/N03/runs/`](data/N03/runs/).

## Open

- Fix the setup error: rerun with at least one triplet after the target,
  if the online check is worth repeating; it does not change the
  prediction, which comes from the closed form.
- The rhythm prior's form and memory (design §9.3): a periodic or
  metrical prior, or a finite memory, would change the core model for
  humans too, and O03 already traced its reset failure to the same prior.
- N02 (starling filters) can only move the structure posterior; with the
  structures this firmly decided, it would not change N03's prediction
  unless 6 semitones becomes ambiguous.

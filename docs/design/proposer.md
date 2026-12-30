# Proposing candidate events on natural recordings — design

<!-- nav: Proposals on natural sound; group: Scene grammar -->

This design is tracked in GitHub issue [#202](https://github.com/choyun1/sonore-infer/issues/202).

Status: **F1 to F7 accepted by Cho on 2026-12-30, as recommended** (see
§4). Written
2026-12-12 at Cho's request (thread "Make the search work on natural
recordings"), after the pilot recorded in sound-statistics G18 (PR #180,
open) found that the structure search cannot run on natural recordings.
Revised 2026-12-30 after an adversarial review by a second Claude (see the
pull request): F1 now states that a proposer also sets the fits' starting
values and which hypotheses are fitted at all; F2 keeps the search's
residual pass and octave alternatives; F3 now recommends the whole sound
for the search, with the causal variant measured; F5 adds a test of the
search's final log posterior; F6 drops its one-hour target. AI-assisted
(Claude); code as of `6a57c69`. Design only: no code changes until Cho has
answered the decisions below. The letter F is used because D, B, T, C, O,
S, E, L, R, P, N, G, V, M, K, W, and X are taken, and H and Q already name a
hypothesis and the Hessian in [methods.md](../methods.md).

**In short.** *The problem:* the search (`search.py`, design C9 and C10)
builds hypotheses only from the candidate events that the detector
(`detect.py`) proposes, and starts every fit from those candidates' values.
On a 1.3 s cello cut holding two notes, the detector proposed 20 onsets,
offered no harmonic candidate at either note's f0 (123 Hz and 185 Hz), and
the search had fitted 7 of its 20 rounds after 20 minutes. A second pilot
on the same cut, given the two correct note onsets by hand, still did not
reach the notes' f0s from one start and took 26 minutes for one fit, so a
better proposer is needed but is not enough on its own. *What is
proposed:* replace the hand-built detector's candidates with those of a
small network trained on sounds sampled from our own generative model
(F1). It outputs per-frame maps that a fixed decoder turns into the same
onset groups the search takes now (F2). For the search it sees the whole
sound, as the detector does now, and a causal variant is measured
alongside for later online use (F3). It is trained with every source prior
parameter drawn from a wide uniform range (F4), and is judged before use
by fixed criteria on model samples, on the search's existing stimuli, on
URMP's annotated notes, and on whether the search's final answer stays
where a slower reference search puts it (F5). Speed work waits until the
new proposer is measured (F6). F7 sets the order of work and how this
meets the noise source being designed in another thread.

## Terms

- **Candidate event** (`Candidate` in `detect.py`): a proposed event with a
  kind (whistle or harmonic source), onset, duration, f0 or frequency,
  level, spectrum, and a salience. The search builds hypotheses from
  candidates and starts each fit from their values.
- **Onset group** (`OnsetGroup`): the candidates that start at one onset,
  arranged as alternative explanations (all peaks as whistles, or one or
  two harmonic sources with whistles for any peaks left over). A
  hypothesis takes one explanation per group.
- **Proposer**: whatever produces the onset groups; today the detector,
  `detect.detect`.
- **Salience**: a number from 0 to 1 for how strongly the cochleagram
  supports a candidate. The search uses it to rank which hypotheses fit
  within its per-round cap (`max_per_round`). Here, for the network, it is
  the network's output probability.
- **Domain randomization**: training on simulated data whose generating
  parameters are drawn from ranges wider than those of the real data, so
  that the trained network does not depend on the simulator matching the
  real data closely. BASS used it for its proposal network [App. B.2.1].
- **Recall** and **candidates per event**: defined in F5.
- **Causal**: an output at time t depends only on the sound up to t (here,
  up to t plus a fixed lookahead).
- **Reference search**: the search run with more candidates and more
  starts than the normal one (F5, test 4), used only to check that the
  normal search's answer does not depend on which proposer it was given.

## Decisions at a glance

| Decision | Recommended | Alternatives |
| --- | --- | --- |
| F1. What proposes candidate events | (A) A network trained on samples from our generative model; this reverses C1 | (B) A hand-built proposer that looks at longer stretches (pitch tracks); (C) An existing pitch and onset network trained on labeled music |
| F2. What the network outputs | (A) Per-frame maps (onset probability per kind, f0 salience, whistle-frequency salience) and a fixed decoder into today's onset groups, with octave alternatives, on the whole sound and on the residual | (B) Whole events as image masks with their variables, as BASS's Mask R-CNN |
| F3. How much of the sound it sees | (B) The whole sound, as BASS and today's detector, for the search; the causal variant (A) trained and measured alongside for online use | (A) The past and 50 ms ahead (causal) for the search too |
| F4. Training sounds | (A) Model samples only, every source prior parameter uniform over a wide range, random room reverberation; (C) as the fallback if test 3 misses | (B) Model samples at the fitted priors; (C) (A) plus URMP fit-half notes |
| F5. How the proposer is judged | (A) Four fixed tests, written before training: model samples, the search's C03 stimuli (structures and log posteriors), URMP test-half notes, and the final answer against a reference search | (B) Judge only by whether the search's final answers look right |
| F6. Speed | (A) Add timing records to the search now; choose speed work only after the new proposer is measured | (B) Start speed work now (parallel fits, warm starts) |
| F7. Order of work, and noise | (A) Train without noise first; retrain when the noise source is merged | (B) Wait for the noise source before training |

**How sources are marked.** [measured]: from a script, results page or raw
output named next to it. [estimate]: not measured, with its basis.

## 1. What went wrong, and what the paper did

**The first pilot (sound-statistics G18, PR #180, open, 2026-12-12).** The
search was run on two cuts from the corpus listening sheet: URMP piece 01,
cello, 33.3 to 34.6 s (two bowed notes, f0 123 Hz and 185 Hz from URMP's
annotation), and LibriSpeech talker 2, 0.9 to 1.35 s (a fricative and the
start of "four"). It was stopped because:

1. **Too many onsets.** The detector marks an onset wherever the summed
   rise in level across channels, from one 10 ms window to the next,
   peaks above 40 dB (`detect.onset_windows`). On the cello cut this
   happened 20 times for 2 notes. Bow noise, vibrato, and level changes
   within a note each raise many channels at once, which is exactly what
   the rule counts as a new event. The search runs one round per onset
   (search.py step 1), so 20 onsets mean 20 rounds.
2. **Wrong candidates.** At each onset, the detector reads which channels
   rose and offers a whistle at each peak and a harmonic source at the f0
   whose harmonics best explain the peaks (subharmonic summation), with
   the octaves above and below. It reads only the rise over the one
   window before the onset. At a bowed onset that rise is dominated by
   bow noise, and within a note it is dominated by whatever changed
   (one harmonic moving with vibrato). Neither note's f0 was offered; most
   candidates were whistles and harmonic sources at other f0s.
3. **Too slow.** Each round fits up to 20 hypotheses by MAP (up to 15,000
   Adam steps each) on the sound up to the next onset. 7 of 20 rounds took
   20 minutes on a 4-core cloud machine. On the search's own test stimuli
   ([C03](../../results/scene-grammar.md)), a 0.5 s two-note sound took 20
   to 74 minutes on one cloud CPU, and a 12-tone ABA sequence 5.7 to 9.2
   hours on Cho's PC [measured: results/scene-grammar.md, "Cost"].

**The second pilot (sound-statistics G18, PR #180, open, 2026-12-12).**
The model was given the two notes' correct onsets (33.462 and 34.092 s,
from the G15 to G17 onset rule, which match URMP's annotation) and one
harmonic source was fitted with one, two or three events, from one start
each. Neither fit reached the notes: the one-event fit sat near 146 Hz
throughout, and the two-event fit's second note stopped near 165 Hz
instead of 185 Hz. The two-event fit took 26 minutes for 1.16 s of sound
[measured: PR #180, sound-statistics.md, "Second pilot"]. So, on the cut
that motivated this design, correct onsets alone did not give the notes,
and one fit's cost already takes a large part of an hour. Fewer onsets
reduce the number of rounds (problem 1), but they do not by themselves
make each fit cheaper or make it reach the right mode. This design
addresses problems 1 and 2 (which events are proposed, and with which
starting values); fit cost and multiple starts are left to F5's test 4 and
F6. The other two obstacles G18 names, the missing noise source and speed,
are F7 and F6.

**What BASS did** [Cusimano et al., 2024, App. B.2.1, B.2.5, §4.2.2].
BASS proposes candidate events with a segmentation network (Detectron2's
Mask R-CNN) on the cochleagram. It was trained on 100,000 sounds sampled
from the generative model (0.5 to 4 s long), for 100,000 steps of 20
sounds, with no human labels: each sampled sound comes with the events
that made it. The training used "uniform priors over all source prior
parameters" rather than the values fitted to recordings, "to increase
data diversity and thereby improve transfer" (domain randomization). The
network outputs, for each event, a mask over the cochleagram, the sound
type, and the event's variables (onset, offset, f0 as the nearest
cochleagram channel, amplitude, spectrum). Proposals were then thinned
by confidence thresholds per type (harmonic 0.7, whistle and noise 0.1,
because harmonic proposals were more often wrong) and by removing
near-duplicates. The proposals "initialize the means of the guide
distribution" [App. B.1.1, B.2.2], so they set where each fit starts, not
only which hypotheses exist. BASS ran this full search on 50 two-second
mixtures of everyday sounds (FUSS). It reports that each hypothesis took
2 minutes to an hour on a GPU, and that sequential inference for one sound
"could potentially take on the order of tens or hundreds of GPU hours"
[App. B.2.5]. It also reports that "variational inference sometimes could
not recover when the event proposals from the neural network were far
from correct", including proposals of the wrong sound type and a missed
whistle in noise [§4.2.2]. BASS's code has no license, so only these
published facts are used here.

**Design C1** (accepted 2026-10-11, [milestone-c.md](milestone-c.md)) left
a learned proposer out for two reasons: the paper's network still failed
when it proposed the wrong sound type [§4.2.2], and training it "would need
100,000 sampled scenes", which looked out of proportion to our compute. C1
also noted that "the search in (B) takes its candidate events through one
interface, so a learned proposer could replace the hand-built one later."

- *The compute reason.* Generating the data is cheap: sampling a 2 s
  scene from `Scene.sample`, rendering it, and computing its FFT
  cochleagram takes 0.028 s with 10 harmonics and 0.156 s with 266
  harmonics (every harmonic below 8 kHz at the 30 Hz f0 floor), on one
  thread of the cloud machine [measured:
  `tools/measurements/proposer_sample_cost.py`, 20 scenes, 2026-12-30].
  Training cost is not measured; F2 gives an estimate.
- *The wrong-sound-type reason* still applies to any proposer, ours
  included. It is answered in two ways, neither of which removes it:
  F5's tests 1 and 3 count a candidate as a match only if its kind is
  right, so a proposer that confuses kinds scores low before it is used;
  and F5's test 4 checks whether the search's final answer moves when
  more candidates of every kind are offered, which is how a wrong-kind
  proposal would show up in the result.

## 2. Decisions

### F1. What proposes candidate events

**What a proposer changes.** Three things in the search depend on the
proposer:

1. *Which hypotheses exist.* A hypothesis is built from one explanation per
   onset group; an event that is never proposed is never fitted.
2. *Where each fit starts.* `search.build` takes each event's starting f0,
   level, onset, duration, and spectrum from its candidate.
3. *Which hypotheses are fitted within the cap.* `capped` ranks plans by
   their candidates' salience and fits at most `max_per_round`.

Which of the fitted hypotheses wins is decided by the model's evidence, as
now (design C10). But because the evidence is estimated around the mode
each fit reaches, the start points can change the answer: on the C03 just
fifth, starting the notes 0.7% off their true f0s cost 4 to 9 in log
evidence, and "the evidence, estimated around one mode, depends on which
mode the fit reaches, by up to 15" [measured: results/scene-grammar.md,
"The just fifth's two-note fit"]. That difference was enough to turn the
fifth's answer from two notes into a note plus a whistle. So a proposer
can bias the result through its starting values even when it offers the
right events. The register in methods.md marks the detector as part of the
search, which should not change what the model believes (model-testing
G12); F5's test 4 is what checks that the proposer meets this.

**Options.**

- **(A) A network trained on sounds sampled from our generative model**,
  as BASS did. Each training sound is drawn from the model's prior, so
  its true events (kind, onset, duration, f0 or frequency, level) are
  known without labeling. This reverses C1.
- **(B) A hand-built proposer that looks at longer stretches.** Track
  f0 over the whole cut with a pitch tracker (for example subharmonic
  summation on every frame, joined into tracks), propose one harmonic
  event per stable stretch of a track, and merge rises that fall inside
  one track.
- **(C) An existing network trained on labeled music**, such as a
  note-transcription network that outputs note onsets and pitches.

**Recommendation: (A).**

- (B) adds more hand-set thresholds (how stable a track must be, how far
  apart two tracks may be, how much a rise must exceed vibrato). The
  current detector already has two thresholds that no record explains
  (3 dB and 0.3 ERB, `detect.py` docstring). Each failure on a new kind
  of sound would add another rule, which is the ad hoc engineering that
  the method reframe (model-testing G1) is meant to stop.
- (A) has no thresholds of its own except in the decoder (F2), which are
  set on model samples by a rule fixed in advance (F5). It is trained to
  recover the model's own events, so it proposes events in the model's
  vocabulary (whistle, harmonic source, and noise once it exists) with
  the model's variables, and can be retrained when the model gains a kind.
- (C), in its strongest form, would add a transcription network's notes
  to our candidates, which could give good starting f0s for pitched
  music. Against it: it proposes nothing for whistles or (later) noise, so
  it cannot replace the detector on speech or everyday sounds, and it
  adds an outside model whose training data we do not control and whose
  errors F5's test 1 (model samples) cannot measure, because model samples
  are not music. As an extra source of candidates it could be tried later
  through the same interface, if test 3 shows pitched notes are still
  missed.

What (A) cannot do: a sound unlike anything the model can generate (bow
noise, before the noise source exists) gets whatever proposals the
network maps it to. The search then explains it as well as the model
allows, as it would with any proposer.

### F2. What the network outputs

**What the search takes now.** The search calls `detect.detect` twice: on
the whole sound's cochleagram, and, after the main rounds, on the
residual (observed minus the best hypothesis's rendering, `search.py`
lines 449 to 450), from which it takes the two most salient groups for
extra rounds (design C9 (B)). Each call returns onset groups, each with
alternative explanations. For every harmonic candidate the detector also
offers its octave above and below, "since octave errors are local minima a
fit cannot leave" (`detect.py`, citing §4.2.2).

**Options.**

- **(A) Per-frame maps and a fixed decoder.** A small convolutional
  network takes the cochleagram the model already computes (64 channels,
  10 ms frames) and outputs, for every frame:
  - the probability that an event of each kind (whistle, harmonic, later
    noise) starts in that frame;
  - an f0 salience map: for each f0 on a grid of 1/6 semitone over the
    model's f0 range, the probability that a harmonic source with that f0
    is sounding;
  - a whistle salience map: for each frequency on the same kind of grid
    up to the top channel, the probability that a whistle at that
    frequency is sounding.

  A decoder written by hand turns the maps into onset groups: onsets at
  peaks of the onset probability; at each onset, harmonic candidates at
  the f0 salience peaks in the frames after the onset, each with its
  octave above and below as further candidates, as now; whistle
  candidates at the whistle salience peaks; each candidate's duration
  until its salience falls; its level and spectrum from the cochleagram,
  as `detect.py` reads them now; its salience from the network's
  probabilities. The explanations of a group are formed as `detect.py`
  forms them now (all whistles, or one or two harmonic sources plus
  whistles). The same network and decoder are run on the residual
  cochleagram for the residual pass. The search changes in one place:
  `search.search` takes the proposer as an argument (default: the
  detector), so the detector stays available as the baseline.
- **(B) Whole events as masks**, as BASS's Mask R-CNN: one output per
  event with a mask, a type and the event's variables. Torchvision has a
  Mask R-CNN, so this needs torchvision rather than Detectron2.

**Recommendation: (A).** Its network is small [estimate: on the order of
10^5 weights, from a few convolutional layers over a 64-channel input;
training time is not measured and is to be timed on a small run before the
full one] and needs no new dependency (torch is used already). Its outputs
map directly onto what the search takes now, so the search's residual
pass and octave alternatives stay as they are. Its cost is that grouping
frames into events is done by the decoder, which has a few thresholds (F5
fixes how they are set). (B) adds torchvision and a far larger network
than our 64-channel input needs, and BASS still had to add its own
thresholds and duplicate removal after it.

Two things are not settled by this design and are measured instead: how
the network does on residual cochleagrams, which look unlike model samples
(F5, test 2 runs the residual pass), and whether octave alternatives are
still needed with a learned f0 map (F5, test 2 includes the octave
stimulus).

The trained weights are committed to the repository with the training
script, seed, and machine record (K4, K5): training is bit-identical only
on the same machine, so the committed weights are what makes results
reproducible elsewhere.

### F3. How much of the sound the network sees

**How the search uses the sound now.** The search is not causal: it runs
the detector on the whole sound, it fits round j on the sound up to the
next onset, and it ranks the final answers on the whole sound. The
detector itself reads durations forward (`_duration` looks at the windows
after the onset until the level drops). Online inference
(`online.py`) does not use the search or the detector at all.

**Options.**

- **(A) Causal with 50 ms lookahead:** the maps at time t depend only on
  the cochleagram up to t + 50 ms, and the decoder reads durations only
  as far as the search's current round reaches.
- **(B) The whole sound**, as BASS and as today's detector.

**Recommendation: (B) for the search, with (A) trained and measured
alongside.** This changes the recommendation of the 2026-12-12 draft,
which was (A). The reason given then was that a causal proposer keeps the
model's answer at time t from depending on sound a listener has not yet
heard. That holds for online inference, but online inference does not use
the search, and the search as used now already looks at the whole sound
in three places. A causal network inside it would buy nothing for any
current result, and it would change two things at once in F5's test 2
(the proposer and its causality), which could then not be told apart.
The causal variant is still trained (same architecture, with the
convolutions masked to the past plus 50 ms), and F5's test 1 reports
recall for both, so the cost of causality is measured for the online and
live-input work (design L1 to L3), where it would be needed.

### F4. Training sounds

**Options.**

- **(A) Model samples with wide uniform priors and random reverberation.**
  Scenes from `Scene.sample`, 0.5 to 4 s long. Every source parameter of
  the paper's Table A.2 (the GP sigmas and lengthscales, the mean ranges)
  is drawn uniformly between the 1st and 99th percentiles of its prior
  there, as BASS drew them uniformly [App. B.2.1]; the number of sources
  and of events per source is drawn uniformly over the range the structure
  prior allows. The percentile rule is a choice made here, not the
  paper's, which does not state its ranges in B.2.1. Every harmonic below 8 kHz is generated, which
  needs one change: `Scene.sample` takes one fixed harmonic count per
  call, so the generator sets it per sound from the lowest f0 the drawn
  prior allows. Half of the sounds are convolved with a room impulse
  response from sonore's `synth_ir` (the rooms of the source-room
  experiments, R01), with RT60 uniform from 0.1 to 1 s. The training
  targets are the dry events, so the network learns to propose the
  source's events and not the room's echoes. 200,000 sounds [estimate:
  about 10 CPU-core hours, or about 2.5 hours on 4 cores, from 0.156 s per
  2 s scene with 266 harmonics on one thread
  (`proposer_sample_cost.py`) scaled to the mean length of 2.25 s;
  reverberation not included].

  *Sampling failures.* `Scene.sample` raises an error (the spectrum
  covariance is not positive definite) on some seeds: 1 of 40 at 2 s and
  at 3 s, 3 of 40 at 4 s [measured: `proposer_sample_cost.py`]. Dropping
  those seeds would remove long scenes more often than short ones. Before
  training, the cause is found and fixed in `Scene.sample`; until then the
  generator records every failure, and the failure rate by length is
  reported with the training set.
- **(B) Model samples at the fitted priors**, no reverberation.
- **(C) (A) plus annotated recordings**: URMP's note annotations from the
  fit half only (65 tracks, split by composition in
  `corpora/urmp_tracks.csv`), as extra training pairs for harmonic
  events. F5's test 3 uses the test half (84 tracks), so this leaves the
  test untouched.

**Recommendation: (A) first, with (C) as the fallback fixed now.**
Recordings differ from the model's prior in many ways at once
(reverberation, levels, more harmonics, vibrato deeper than the GP's
medians). A network trained only at the fitted priors (B) sees none of
that and its outputs on recordings are unpredictable; BASS chose wide
priors for this reason. Reverberation is not part of the default model,
but every corpus recording has some, so it is in the training sounds and
not in the targets. (A) needs no labels and covers every kind the model
has. (C) covers only pitched instrument notes, and annotators' onsets
need not be the model's events (a bowed note's onset may hold a noise
burst the annotation does not mark), so its labels would teach the network
something other than the model's events. But it would likely help recall
on pitched recordings. So, decided here before training: if (A) misses
F5's test 3 target, the next run is (C) with the fit half, and test 3 is
run once more on the unchanged test half.

### F5. How the proposer is judged

Every criterion is written here before training, so it is not adjusted
after seeing how the proposer does. A candidate **matches** a true event
if it has the same kind, its onset is within 30 ms of the event's
onset, and its f0 (harmonic) or frequency (whistle) is within half a
semitone of the event's mean value. **Recall** is the fraction of true
events matched by at least one candidate; **candidates per event** is
the number of candidates divided by the number of true events. Half a
semitone (about 2.9%) is coarser than the 0.7% start error that changed
the fifth's answer, so tests 1 and 3 say whether the right events are
offered, not whether the fits start close enough. Tests 2 and 4 check
the latter through the search's results.

**Options.**

- **(A) Four fixed tests**, each run on the current detector first,
  which gives the baseline:
  1. *Model samples*: 2,000 held-out samples (seeds not used in
     training). The decoder's thresholds are chosen on 1,000 further
     samples, as those that maximize recall with at most 3 candidates
     per event; nothing else is tuned. Reported for F3's (A) and (B),
     and also with the f0 error of each matched candidate (median and
     95th percentile, in percent).
  2. *The search's own stimuli*: the seven stimuli of results C03 (four
     two-note sounds, three ABA sequences), with the search's settings of
     the 2026-10-18 rerun (five f0 starts, `f0_scales`), under which all
     four two-note sounds end on the same structure as enumerative
     inference. The search with the new proposer must end on the same
     structure as C03's search on every stimulus, and its best log
     posterior must be within 3 of C03's (the agreement limit of
     evidence-check X6). This includes the residual pass and the octave
     stimulus.
  3. *URMP test half* (84 single-instrument tracks, split by composition
     in `corpora/urmp_tracks.csv`): note recall against URMP's note
     annotations (onset, pitch) and candidates per note, on 2 s cuts.
     URMP's annotations are a reference only for "was the note offered";
     what the model then infers is judged by its evidence. Target:
     recall of at least 0.9 with at most 3 candidates per note. If the
     target is missed, the result is reported and the next step is F4's
     fallback (C), fixed above, not a retuning on the test half.
  4. *Final answer against a reference search*: on the C03 stimuli and
     on the two pilot cuts, the search is also run with a reference
     proposer that offers the network's candidates and the detector's
     together, with five f0 starts per harmonic candidate. The normal
     search's best structure and log posterior are compared with the
     reference search's. The test passes if the structure is the same
     and the log posterior is within 3. A failure means the proposer
     changes the result through what it offers or where fits start, and
     is reported per stimulus.
- **(B) Judge only by the search's final answers** on natural clips.
  This mixes the proposer's errors with the model's.

**Recommendation: (A).** Tests 1 and 3 measure what the proposer offers;
tests 2 and 4 measure whether the search's answer depends on it. The
reference search in test 4 is slower (two proposers' candidates, five
starts each), which is why it is a check and not the default. Speech has
no f0 annotation in our corpora (LibriSpeech), so speech is covered by
test 1 and by test 4's run on the talker 2 cut.

### F6. Speed

**Options.**

- **(A) Measure first.** Add timing records to `search.py` now (time
  and Adam steps per fit, fits per round). Rerun the two pilot cuts
  with the new proposer, then choose speed work from where the time
  goes. The candidates are: fitting several hypotheses of a round in
  parallel, one per CPU core (whether one fit already uses every core is
  among what the timing records measure); starting each
  round's fits from the previous round's fit instead of from the
  candidates (an open item from milestone C); taking several onsets per
  round, as BASS's rounds take every candidate within a time interval
  (at most 5).
- **(B) Start speed work now.**

**Recommendation: (A).** The number of rounds and hypotheses is set by
the proposer, so a speed-up measured with today's detector may not hold
after F1. The 2026-12-12 draft set a target of a 2 s clip with up to four
sources searched within one hour on Cho's PC; it is dropped, because no
estimate supported it: one fit on 1.16 s of cello took 26 minutes in the
second pilot, so a search with tens of fits on 2 s would take hours with
today's fits whatever the proposer. A target is set once the timing
records give the time per fit and the fits per clip.

### F7. Order of work, and the noise source

The thread "Add a noise source to the model" designs a noise source,
which the model lacks (design C5). The proposer must propose noise
events once it exists, and the training sounds must include them.

**Options.**

- **(A) Train without noise first**, judge by F5, then retrain with noise
  once the noise source is merged [estimate: generating the sounds takes
  hours (F4); training time is measured in step 2 below].
- **(B) Wait for the noise source** before training.

**Recommendation: (A).** Tests 2 and 3 of F5 involve no noise source, and
the cello cut's problem (onsets from bow noise and vibrato) can be
checked before noise is modeled. Order:

1. Run F5's four tests on the current detector (baseline) and add the
   timing records (F6).
2. Fix `Scene.sample`'s failures; training-sound generator (F4); the
   network and decoder (F2, F3), with a short timed training run first.
3. F5's tests on the new proposer; results page.
4. Rerun the pilot cuts; choose speed work (F6).
5. Retrain with noise when the noise source is merged; rerun F5.

## 3. What this changes elsewhere

- **Design C1** becomes "a learned proposer trained on model samples,
  behind the same candidate interface", dated, once F1 is accepted.
- **methods.md** gains a section on the proposer, marked as added (not
  BASS's network); the model's quantities and evidence do not change.
- **Results pages** that use the search (C03) note which proposer they
  used; their numbers are rerun if F5's test 2 or test 4 shows a change in
  structure or a log posterior more than 3 away.

## 4. Cho's answers

- 2026-12-30: F1 to F7 accepted as recommended, after the adversarial
  review and its revision.

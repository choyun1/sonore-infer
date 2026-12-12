# Proposing candidate events on natural recordings — design

<!-- nav: Proposals on natural sound; group: Our own scene grammar -->

Status: **proposed**, F1 to F7 for Cho to accept or change. Written
2026-12-12 at Cho's request (thread "Make the search work on natural
recordings"), after the pilot recorded in sound-statistics G18 (PR #180)
found that the structure search cannot run on natural recordings.
AI-assisted (Claude); code as of `6a57c69`. Design only: no code changes
until Cho has answered the decisions below. The letter F is used because
D, B, T, C, O, S, E, L, R, P, N, G, V, M, K, W and X are taken, and H and
Q already name a hypothesis and the Hessian in [methods.md](../methods.md).

**In short.** *The problem:* the search (`search.py`, design C9 and C10)
builds hypotheses only from the candidate events that the detector
(`detect.py`) proposes. On a 1.3 s cello cut holding two notes, the
detector proposed 20 onsets, offered no harmonic candidate at either
note's f0 (123 Hz and 185 Hz), and the search had fitted 7 of its 20
rounds after 20 minutes. *What is proposed:* replace the hand-built
detector with a small network trained on sounds sampled from our own
generative model (F1), which outputs per-frame maps that a fixed decoder
turns into the same candidate events the search takes now (F2), sees
only the sound up to the present plus 50 ms (F3), is trained with every
prior parameter drawn from a wide uniform range (F4), and is judged
before use by fixed criteria on model samples, on the search's existing
stimuli and on URMP's annotated notes (F5). Speed work waits until the
new proposer is measured (F6). F7 sets the order of work and how this
meets the noise source being designed in another thread.

## Decisions at a glance

| Decision | Recommended | Alternatives |
| --- | --- | --- |
| F1. What proposes candidate events | (A) A network trained on samples from our generative model; this reverses C1 | (B) A hand-built proposer that looks at longer stretches (pitch tracks); (C) An existing pitch and onset network trained on labelled music |
| F2. What the network outputs | (A) Per-frame maps (onset probability per kind, f0 salience, whistle-frequency salience) and a fixed decoder into today's `Candidate` | (B) Whole events as image masks with their variables, as BASS's Mask R-CNN |
| F3. How much of the sound it sees | (A) The past and 50 ms ahead (causal) | (B) The whole sound, as BASS |
| F4. Training sounds | (A) Model samples only, every prior parameter uniform over a wide range, random room reverberation | (B) Model samples at the fitted priors; (C) Model samples plus annotated recordings |
| F5. How the proposer is judged | (A) Three fixed tests, written before training: model samples, the search's C03 stimuli, URMP test-half notes | (B) Judge only by whether the search's final answers look right |
| F6. Speed | (A) Add timing records to the search now; choose speed work only after the new proposer is measured | (B) Start speed work now (parallel fits, warm starts) |
| F7. Order of work, and noise | (A) Train without noise first; retrain when the noise source is merged | (B) Wait for the noise source before training |

## 1. What went wrong, and what the paper did

**The pilot (sound-statistics G18, PR #180, 2026-12-12).** The search was
run on two cuts from the corpus listening sheet: URMP piece 01, cello,
33.3 to 34.6 s (two bowed notes, f0 123 Hz and 185 Hz from URMP's
annotation), and LibriSpeech talker 2, 0.9 to 1.35 s (a fricative and the
start of "four"). It was stopped because:

1. **Too many onsets.** The detector marks an onset wherever the summed
   rise in level across channels, from one 10 ms window to the next,
   peaks above 40 dB (`detect.onset_windows`). On the cello cut this
   happened 20 times for 2 notes. Bow noise, vibrato and level changes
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
   (results C03), a two-note sound took 20 to 74 minutes and a 12-tone ABA
   sequence 5.7 to 9.2 hours on Cho's PC.

Problem 3 follows largely from problem 1: fewer, better onsets mean fewer
rounds and fewer hypotheses per round.

**What BASS did** [Cusimano et al., 2024, App. B.2.1, B.2.5, §4.2.2].
BASS proposes candidate events with a segmentation network (Detectron2's
Mask R-CNN) on the cochleagram. It was trained on 100,000 sounds sampled
from the generative model (0.5 to 4 s long), for 100,000 steps of 20
sounds, with no human labels: each sampled sound comes with the events
that made it. The priors' own parameters were drawn uniformly over their
whole ranges rather than at the values fitted to recordings, "to increase
data diversity and thereby improve transfer" (domain randomization). The
network outputs, for each event, a mask over the cochleagram, the sound
type, and the event's variables (onset, offset, f0 as the nearest
cochleagram channel, amplitude, spectrum). Proposals were then thinned
by confidence thresholds per type (harmonic 0.7, whistle and noise 0.1,
because harmonic proposals were more often wrong) and by removing
near-duplicates. BASS ran this full search on 50 two-second mixtures of
everyday sounds (FUSS), and reports two costs: each hypothesis took 2
minutes to an hour on a GPU, and one sound "tens or hundreds of GPU
hours". It also reports that inference failed when the network proposed
the wrong sound type or missed a whistle in noise. BASS's code has no
license, so only these published facts are used here.

Design C1 (accepted 2026-10-11) left a learned proposer out for two
reasons: the paper's network still failed on some sounds, and 100,000
sampled scenes looked out of proportion to our compute. The second
reason no longer holds: sampling a 2 s scene from `Scene.sample`,
rendering it and computing its cochleagram takes 0.09 s on the 4-core
cloud machine (20 scenes timed, 2026-12-12), so 100,000 take about 2.5
hours.

## 2. Decisions

### F1. What proposes candidate events

**What a proposer may change.** A proposer decides only which hypotheses
the search fits. Which hypothesis wins is decided by the model's
evidence, as now (design C10). A proposal that does not help a
hypothesis lowers its evidence and is dropped. A missed proposal, though,
means the right hypothesis is never fitted, and the model then reports a
wrong answer that comes from the search, not from the model's
assumptions. So the proposer's job is to offer the right events among
few wrong ones.

**Options.**

- **(A) A network trained on sounds sampled from our generative model**,
  as BASS did. Each training sound is drawn from the model's prior, so
  its true events (kind, onset, duration, f0 or frequency, level) are
  known without labelling. This reverses C1.
- **(B) A hand-built proposer that looks at longer stretches.** Track
  f0 over the whole cut with a pitch tracker (for example subharmonic
  summation on every frame, joined into tracks), propose one harmonic
  event per stable stretch of a track, and merge rises that fall inside
  one track.
- **(C) An existing network trained on labelled music**, such as a
  note-transcription network that outputs note onsets and pitches.

**Recommendation: (A).**

- (B) adds more hand-set thresholds (how stable a track must be, how far
  apart two tracks may be, how much a rise must exceed vibrato). The
  current detector already has two thresholds that no record explains
  (3 dB and 0.3 ERB, `detect.py` docstring). Each failure on a new kind
  of sound would add another rule, which is the ad hoc engineering that
  the method reframe (model-testing G1) is meant to stop.
- (A) has no thresholds of its own except in the decoder (F2), which are
  set on model samples by a rule fixed in advance (F5). What the network
  learns is set by the generative model: it is trained to recover the
  model's own events, so it proposes events in the model's vocabulary
  (whistle, harmonic source, and noise once it exists) with the model's
  variables.
- (C) covers only pitched notes, proposes nothing for whistles or noise,
  and was trained on annotators' notes. Sound-statistics G18 (proposed)
  defines events as the model's own inferred events, not annotators',
  and (C) would import the annotators' definition.

What (A) cannot do: a sound unlike anything the model can generate (bow
noise, before the noise source exists) gets whatever proposals the
network maps it to. The search then explains it as well as the model
allows, as it would with any proposer.

### F2. What the network outputs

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

  A decoder written by hand turns the maps into `Candidate` values, the
  type the search takes now: onsets at peaks of the onset probability;
  each candidate's f0 or frequency at the salience peak in the frames
  after the onset; its duration until the salience falls; its level and
  spectrum from the cochleagram, as `detect.py` reads them now; its
  salience from the network's probabilities. The search code does not
  change.
- **(B) Whole events as masks**, as BASS's Mask R-CNN: one output per
  event with a mask, a type and the event's variables.

**Recommendation: (A).** It is small (on the order of 10^5 weights,
trainable on a CPU or Cho's RTX 2070 in hours), needs no new dependency
(the network is written in torch, which the package uses already), and
keeps the search unchanged, as C1 foresaw ("the search takes its
candidate events through one interface"). Its cost is that grouping
frames into events is done by the decoder, which has a few thresholds
(F5 fixes how they are set). (B) would add Detectron2, an image library
much larger than our network needs, and BASS still had to add its own
thresholds and duplicate removal after it.

The trained weights are committed to the repository with the training
script, seed and machine record (K4, K5): training is bit-identical only
on the same machine, so the committed weights are what makes results
reproducible elsewhere.

### F3. How much of the sound the network sees

**Options.**

- **(A) Causal with 50 ms lookahead:** the maps at time t depend only on
  the cochleagram up to t + 50 ms.
- **(B) The whole sound**, as BASS: at round j of the search, candidates
  found with knowledge of everything that comes later.

**Recommendation: (A).** The project's goal is a model of listeners,
including order effects (E-series) and online inference (O-series),
where the model hears the sound as it unfolds. With (B), what the search
considers at round j would depend on sound the listener has not yet
heard, so the model's answer at that time would no longer be the answer
of a listener at that time. (A) also suits the live-input app later
(design L1-L3). 50 ms is enough to see that an onset is followed by a
stable f0 (5 frames). F5's first test reports recall with (A) and with
(B) on the same model samples, so the cost of (A) is measured, not
assumed.

### F4. Training sounds

**Options.**

- **(A) Model samples with wide uniform priors and random reverberation.**
  Scenes from `Scene.sample`, 0.5 to 4 s long, with every prior
  parameter (number of sources, events per source, f0 range, GP sigma and
  lengthscale, levels, timing) drawn uniformly over a range wider than
  the fitted prior, as BASS did (domain randomization). Every harmonic
  below 8 kHz is generated (`Scene.sample` now draws 10, a
  simplification). Half of the sounds are convolved with a room impulse response from
  sonore's `synth_ir` (the rooms of the source-room experiments, R01),
  with RT60 uniform from 0.1 to 1 s. The training targets are the
  dry events, so the network learns to propose the source's events and
  not the room's echoes. 200,000 sounds (about 5 hours to generate on
  the cloud machine).
- **(B) Model samples at the fitted priors**, no reverberation.
- **(C) (A) plus annotated recordings** (URMP notes), as extra training
  pairs.

**Recommendation: (A).** Recordings differ from the model's prior in
many ways at once (reverberation, levels, more harmonics, vibrato
deeper than the GP's medians). A network trained only at the fitted
priors (B) sees none of that and its outputs on recordings are
unpredictable; BASS chose wide priors for this reason. Reverberation is
not part of the default model, but every corpus recording has some, so
it is in the training sounds and not in the targets. (C) would make the
proposer depend on the recordings it is tested on (F5's third test), so
no annotated recording is used for training.

### F5. How the proposer is judged

Every criterion is written here before training, so it is not adjusted
after seeing how the proposer does. A candidate **matches** a true event
if it has the same kind, its onset is within 30 ms of the event's
onset, and its f0 (harmonic) or frequency (whistle) is within half a
semitone of the event's mean value. **Recall** is the fraction of true
events matched by at least one candidate; **candidates per event** is
the number of candidates divided by the number of true events.

**Options.**

- **(A) Three fixed tests**, each run on the current detector first,
  which gives the baseline:
  1. *Model samples*: 2,000 held-out samples (seeds not used in
     training). The decoder's thresholds are chosen on 1,000 further
     samples, as those that maximize recall with at most 3 candidates
     per event; nothing else is tuned. Reported for F3's (A) and (B).
  2. *The search's own stimuli*: the seven stimuli of results C03 (four
     two-note sounds, three ABA sequences). The search with the new
     proposer must end on the same structure as enumerative inference
     wherever the current search does (all but the just fifth at 0 ms).
     This checks that the proposer does not break what works.
  3. *URMP test half* (84 single-instrument tracks, split by composition
     in `corpora/urmp_tracks.csv`): note recall against URMP's note
     annotations (onset, pitch) and candidates per note, on 2 s cuts.
     URMP's annotations are a reference only for "was the note offered";
     what the model then infers is judged by its evidence. Target:
     recall of at least 0.9 with at most 3 candidates per note. If the
     target is missed, the result is reported and the next step is a new
     decision, not a retuning on the test half.
- **(B) Judge only by the search's final answers** on natural clips.
  This mixes the proposer's errors with the model's.

**Recommendation: (A).** The three tests separate what the proposer
does (tests 1 and 3) from what the search does with it (test 2).
Speech has no f0 annotation in our corpora (LibriSpeech), so speech is
covered by test 1 and by running the search on the talker 2 cut as a
qualitative check.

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
after F1. The target is a 2 s natural clip with up to four sources
searched within one hour on Cho's PC (BASS reports tens to hundreds of
GPU hours per 2 s sound). If the new proposer alone meets it, no speed
work is done.

### F7. Order of work, and the noise source

The thread "Add a noise source to the model" designs a noise source,
which the model lacks (design C5). The proposer must propose noise
events once it exists, and the training sounds must include them.

**Options.**

- **(A) Train without noise first**, judge by F5, then retrain with noise
  once the noise source is merged. Generating and training take hours,
  so a retrain is cheap.
- **(B) Wait for the noise source** before training.

**Recommendation: (A).** Tests 2 and 3 of F5 involve no noise source, and
the cello cut's problem (onsets from bow noise and vibrato) can be
checked before noise is modelled. Order:

1. Run F5's three tests on the current detector (baseline) and add the
   timing records (F6).
2. Training-sound generator (F4) and the network and decoder (F2, F3).
3. F5's tests on the new proposer; results page.
4. Rerun the pilot cuts; choose speed work (F6).
5. Retrain with noise when the noise source is merged; rerun F5.

## 3. What this changes elsewhere

- **Design C1** becomes "a learned proposer trained on model samples,
  behind the same candidate interface", dated, once F1 is accepted.
- **methods.md** gains a section on the proposer, marked as added (not
  BASS's network, and causal); the model's quantities and evidence do not
  change.
- **Results pages** that use the search (C03) note which proposer they
  used; their numbers are not rerun unless F5's test 2 shows a change.

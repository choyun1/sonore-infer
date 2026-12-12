# Event detector: check against labels

Step 3 of the corpus pilot ([sound-statistics.md](../docs/design/sound-statistics.md),
§4; decision G5 (B)). Written 2026-12-05. AI-assisted (Claude).

**What the detector is for.** The timing prior (methods.md §1.2) is a
prior over how long a source's events last and how long the rests between
them are. To measure it from a recording of one source, the recording is
cut into events. G5 (B) chose one rule for every corpus, with settings
fixed before any rest statistic is looked at, and with corpus labels used
only to check the rule, not to choose its settings.

**The rule** (`src/sonore_infer/event_detector.py`). The level of each
25 ms window, every 10 ms (the model's cochleagram frame), in dB. A frame
is *sounding* when its level is at least 30 dB below the recording's 95th
percentile level, and at least 10 dB above its 5th percentile. Quiet runs
shorter than 20 ms are filled in; sounding runs shorter than 20 ms are
dropped. An event is a sounding run; a rest is the time between one
event's end and the next one's start. The four numbers (30 dB, 10 dB,
20 ms, 20 ms) were set on 2026-12-05 before any recording was analyzed.

## Check 1: LibriSpeech dev-clean against forced-aligned words

Data: all 2703 files of LibriSpeech `dev-clean` (5.39 h, 40 talkers,
CC BY 4.0), read from the `openslr/librispeech_asr` Parquet copy on
Hugging Face because openslr.org refused connections from this session;
it holds the same FLAC files. Labels: the Montreal Forced Aligner word
timings of Lugosch et al. (2019), Zenodo 2619474, CC BY 4.0. The aligner
marks silences as intervals with no word; a **label event** is a run of
words with no silence between them, and a **label rest** is one of those
silences. Output: [`checks/librispeech_dev_clean.txt`](checks/librispeech_dev_clean.txt),
from `tools/corpora/check_detector_librispeech.py` (11 s).

| Measure | Labels | Detector (30 dB, the setting) |
|---|---|---|
| Events per second | 0.45 | 1.67 |
| Median rest | 180 ms (quartiles 40 and 340 ms) | 50 ms (quartiles 30 and 89 ms) |
| Median event duration | 1.62 s | 0.31 s |
| Label rests the detector also finds (no detected event spans the whole silence, give or take 10 ms) | | 92.8% |
| Detector onset minus label onset, median (10th and 90th percentiles) | | +52 ms (+22, +102) |
| Detector onsets within 50 ms of the onset of some word | | 37.5% |

What this means:

- **The detector finds the pauses the aligner marks.** 93% of the
  aligner's silences between words are quiet stretches for the detector
  too; the other 7% are bridged by a detected event.
- **The detector also finds many shorter quiet gaps that the aligner
  does not mark as silence**: 3.7 times as many events, and a median rest
  of 50 ms against the labels' 180 ms. These are dips of 20 to 100 ms that
  fall 30 dB below the loud parts of the speech: most plausibly stop
  closures (the silent part of /p t k b d g/) and soft word boundaries
  [not checked one by one]. The aligner counts these as part of a word.
- **The detector's onsets come about 50 ms after the aligner's.** Two
  causes are possible and not separated here: the aligner's boundaries
  have 10 ms steps and tend to start a word early, and word-initial
  consonants (such as /s/ or /h/) are quiet and can stay below the
  threshold for their first tens of milliseconds. A tolerance of 50 ms is
  therefore too tight to count matches, which is why onset precision and
  recall (0.11 and 0.40 in the output file) are low; the "rests found"
  measure does not depend on the tolerance.
- **The two disagree on what an event is, not on where the pauses
  are.** The aligner's events are phrases between pauses. The detector's
  are stretches of sound between any quiet gap of 20 ms or more, closer
  to syllables or short words. G5 said that if (A) labels and (B) the
  detector gave similar rest distributions, the detector could be trusted
  where there are no labels. They do not: the medians differ by a factor
  of 3.6. So the speech rest distribution depends on this choice, and the
  choice has to be made deliberately (question below), not by tuning a
  setting until the two agree.

**How much the 30 dB setting matters** (information only; the setting
was not chosen from this). At 20 dB: 2.48 events per second, median rest
60 ms, 97.9% of label rests found. At 40 dB: 1.41 per second, median rest
50 ms, 87.7% found. The median rest stays at 50 to 60 ms: the short gaps
are deep dips, not a threshold artifact.

## Check 2: URMP notes

Run 2026-12-12 on all 149 single-instrument tracks (4.60 h), in a cloud
session, from copies of the audio and note files taken read-only from
Cho's PC. Output: [`checks/urmp.txt`](checks/urmp.txt), from
`tools/corpora/check_detector_urmp.py` (12 s). Six file names in
`urmp_tracks.csv` had been guessed wrongly from URMP's README and were
corrected from the files: track 3 of piece 15 is a trumpet, not a
trombone, and piece 44's folder and track 5 are a cello, not a double bass.

Here a **label event** is a run of notes in which each note starts less
than 20 ms after the previous one ends, since no level rule can split
those; a **label rest** is a gap of 20 ms or more between notes.

| Measure | Labels | Detector |
|---|---|---|
| Notes that start less than 20 ms after the previous note ends (legato) | 14137 of 29481 (48%) | |
| Events per second | 0.93 | 1.35 |
| Median rest | 75 ms | 70 ms |
| Median event duration | 408 ms | 230 ms |
| Label rests the detector also finds | | 79.4% |
| Detector onsets within 50 ms of a label event's onset (precision) | | 50.8% |
| Label event onsets with a detector onset within 50 ms (recall) | | 74.2% |

What this means:

- **Nearly half of all notes in URMP follow the previous note with no
  silence.** The fixed detector, which ends an event only at a quiet gap,
  cannot mark them by construction. Of these legato note onsets, 28% get
  a detector onset anyway (within 50 ms), from a dip in level at the note
  change; 72% do not.
- **Where there are silences, the rests agree.** The median rest is 75 ms
  in the labels and 70 ms from the detector, and the quartiles of log
  rest agree within 0.05 log10 units (`checks/urmp.txt`).
- **The detector also splits some notes in two.** It finds 1.35 events
  per second against 0.93 label events. 31% of its onsets are more than
  50 ms from any note onset: dips inside a note (bow changes, breaths,
  tonguing), not note changes [inferred from strings and woodwinds having
  the most such onsets; not checked one by one].
- **Brass agrees best, strings worst**: precision 0.75 and 0.39.

## Check 3: a prototype onset rule for notes without silence (G16 (A))

`tools/corpora/check_onset_rises_urmp.py`, output
[`checks/urmp_onset_rises.txt`](checks/urmp_onset_rises.txt). This tests
the option proposed for decision G16 (A): besides silences, start a new
event where the sound gets suddenly louder in some cochleagram channels,
as when a new note's harmonics appear.

- **Rise**: for each 10 ms frame of the model's cochleagram (64 channels,
  dB), the mean over channels of how much each channel's level rose over
  the last 30 ms (falls count as zero).
- **Rise onset**: a peak of the rise at least θ dB high, at most one per
  50 ms. An event of the fixed detector is split at each rise onset more
  than 50 ms from its start and its end.
- θ was chosen from {1, 1.5, 2, 3, 4, 6} dB as the best F score on the
  fit half (65 tracks): 4 dB. It was then scored once on the test half
  (84 tracks). The other settings (30 ms, a floor 60 dB below the loudest
  cells, 50 ms spacing) were set before scoring.
- Scores compare detected onsets with **every note onset** in the labels
  (legato notes included), within 50 ms. Precision is the share of
  detected onsets that land on a note onset; recall is the share of note
  onsets that get a detected onset; F is their harmonic mean.

Test half (84 tracks):

| | Precision | Recall | F | Legato note onsets found |
|---|---|---|---|---|
| Fixed detector only | 0.658 | 0.508 | 0.573 | 28% |
| Fixed detector + rise onsets (θ = 4 dB) | 0.675 | 0.831 | 0.745 | 75% |

By family, recall rises from 0.41 to 0.75 (strings), 0.57 to 0.86
(woodwinds) and 0.54 to 0.90 (brass), and precision changes by between
-0.05 (woodwinds) and +0.09 (strings).

What this means: on music held out from the choice of θ, adding rise
onsets finds 83% of note onsets instead of 51%, without more false
onsets per detected onset. It has not yet been run on speech, birdsong
or everyday sounds, where no note labels exist; there it would be judged
by listening and against LibriSpeech's word onsets.

## Question for Cho: what counts as an event in speech?

*Superseded 2026-12-12 by decisions G15 to G17 (what ends an event, how
to find an onset without a silence, the time resolution), proposed in
the thread "Settle the sound event detector". The text below is kept as
written on 2026-12-05.*

- **(A) Keep the detector as fixed:** an event is sound between quiet
  gaps of 20 ms or more, at least 30 dB down. The rests of speech are
  then mostly 30 to 90 ms. This is what the model's cochleagram itself
  can separate (its frames are 10 ms), and it is the same rule for every
  corpus, as G5 (B) asked.
- **(B) Phrases:** an event is speech between pauses, as the aligner
  marks them. This needs a longer minimum gap (about 100 ms), which would
  be a setting chosen after seeing this check, against G5 (B).
- **(C) Both, reported side by side:** fit the timing prior to each, and
  report which one predicts the held-out rests better in each corpus
  (G7's score). Costs twice the fits.

**Recommendation: (A), with the phrase-level version reported only as a
check.** The point of the pilot is a prior measured by one rule fixed in
advance; (A) is that rule. Whether listeners treat a 50 ms closure as a
rest between two events of one source is a separate question, which the
model itself can answer later (G5 (C)).

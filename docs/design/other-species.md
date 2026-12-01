# Other species: design document

Status: **accepted by Cho on 2026-12-01** (§8). Written 2026-11-30. AI-assisted
(Claude), from a conversation with Cho on the same date, the repository at
9e00cfc, and a first literature search. No library code, tools or runs until
Cho accepts this. The papers in §5 have not been read in full: every claim
about their methods or numbers is marked **[to read]** and is to be checked
against the paper before anything rests on it. Updated 2026-12-01: Itatani &
Klump (2014) read (§5.1); the other papers are still unread.

**How numbers and claims are marked.**

- **[code]**: read in this repository at 9e00cfc.
- **[C02]**, **[O03]**, ...: from that experiment's results page.
- **[search]**: from an abstract, snippet or citing paper found by web
  search on 2026-11-30, not from the paper itself.
- **[to read]**: a claim about a paper that must be checked in the paper.
- **[IK14 §, Fig.]**: read in Itatani & Klump (2014), PNAS 111(29),
  doi 10.1073/pnas.1321487111, at the section or figure named (read
  2026-12-01; notes in §5.1).
- **[IK14 Fig. 1B, read off]**: a value read by eye from the paper's
  figure, which gives no numbers in its text; good to about ±1 % shift.
- **[estimate]**: my estimate, with its basis next to it.

## Decisions at a glance

All eight accepted by Cho on 2026-12-01, as recommended. The options and
reasons are in §4; Cho's answers, with what each leaves open, are in §8.

| Decision | Recommended | Accepted |
|---|---|---|
| N1. Aim and naming | Broaden the README's aim from human perception to auditory perception tested on humans and other species; the direction is "Other species", decisions N, experiments N01... | Accepted 2026-12-01 |
| N2. First species and data | European starling, ABA streaming, compared with the bird's behavioural data; read the papers before choosing which data set leads | Accepted 2026-12-01: Itatani & Klump (2014) leads |
| N3. Front end | Run the human cochleagram first, then a starling one; the difference between the two is itself a result | Accepted 2026-12-01: (C) |
| N4. Threshold of hearing | Off at first, as now (P13); a starling audiogram as a later option, never Terhardt's human curve | Accepted 2026-12-01 |
| N5. Priors | The paper's priors unchanged at first; species priors only after N01 and N02, one change at a time | Accepted 2026-12-01: (C) |
| N6. From log odds to the bird's task | Model the birds' own task where it can be done; otherwise decision noise and lapse on the log odds, as in P09 | Accepted 2026-12-01: (C) |
| N7. Experiments | N01 human front end on the birds' stimuli; N02 starling front end; N03 the task model against the birds' data | Accepted 2026-12-01 |
| N8. What counts as agreement | The birds' data are the reference, as listeners are elsewhere; the same seed rules as C02 and B04 | Accepted 2026-12-01 |

---

## 1. Problem and scope

sonore-infer infers what is in a scene by inverting a generative model of
sound. Nothing in that requires the observer to be human: the observer is a
front end (what the ear passes on), a likelihood, and priors (what the
observer expects scenes to contain). Changing those is how the same engine
would model another species.

This direction asks whether the model, given another species' hearing,
reproduces that species' behaviour in a scene-analysis task. The first case
is the European starling hearing ABA sequences, because:

- the project already has the human version, with full maps of log odds
  across frequency separation and tempo [C02] and the buildup over time
  [O01];
- starlings are the songbird in which ABA streaming has been studied, both
  behaviourally and in the forebrain [search; §5];
- starling frequency and temporal resolution are reported to be similar to
  humans' [search], so the human cochleagram is a reasonable first
  approximation and a clean baseline (N3).

Out of scope for now: field recordings and counting callers (Cho's plan for
a separate repository, §7), other species, neural data as a target (the
forebrain studies are context, not data the model is fitted to), and
absolute pitch in songbirds (noted in §7 as a later link to the relative
pitch direction).

## 2. Already settled with Cho (2026-11-30)

| # | Question | Answer |
|---|---|---|
| S1 | Tool for field monitoring, or a model of the animal's hearing? | The model of the animal's hearing first. Field counting later, in its own repository, depending on this one. |
| S2 | Here or a separate repository? | Here. sonore-infer is an inference engine, and "the inferer does not have to be human" (Cho). |
| S3 | First case | Starling ABA streaming, building on C02 and O01. |

## 3. What the model has now that matters here

- **Front end** [code]: `Cochleagram`, 64 gammatone channels from 20 to
  9423 Hz, equally spaced in ERB number on the human (Glasberg & Moore)
  scale in `erb.py`, half-ERB bandwidths, 25 ms windows every 10 ms, a
  20 dB floor. From A02 on the experiments use BASS's FFT approximation of
  it. A starling front end means a different bandwidth-against-frequency
  function and, possibly, frequency range; the class already takes the
  range and bandwidth factor as arguments, but the ERB scale itself is fixed.
- **Threshold of hearing** [code]: `hearing.py` has Terhardt, Stoll &
  Seewann's (1982) human curve as an option, off by default since decision
  P13.
- **Rhythm prior** [O03]: each source's log rests between events share one
  mean and precision, integrated out (`priors.NormalGammaMarginal`). O03
  found it drives the model's response to timing changes. This matters for
  N6: the starling's behavioural measure (as found by search) is detecting a
  shift in the B tone's timing, which is a rhythm question.
- **ABA hypotheses** [C02]: one stream (one whistle source with every tone
  as an event) against two (one whistle with the A tones, one with the B
  tones), each fitted from the stimulus's own tones, variational evidence.

## 4. Decisions for Cho

### N1. Aim and naming

The README says the aim is "a model of human auditory perception". With
this direction it is a model of auditory perception tested on humans and
other species.

**Recommendation:** change that sentence and add the direction to the
README's list and to `docs/README.md`. Decision letter **N** (not used
yet; S is online-speed); experiment IDs N01, N02, ... in `results/`.

### N2. First species and data

**Options.**
- **(A) Starling ABA, generalization data.** MacDougall-Shackleton, Hulse,
  Gentner & White (1998), JASA 103, 3581-3587. As described by a citing
  review, birds learned a rhythm discrimination and were then tested on
  triplets whose middle tone differed in frequency, and generalization fell
  as the frequency separation grew [search; method and numbers to read].
  For: the first and best-known study, close to Van Noorden's paradigm.
  Against: generalization is a step removed from "one stream or two", so
  the mapping (N6) carries more assumptions.
- **(B) Starling ABA, objective task.** Itatani & Klump (2014) measured
  the threshold for detecting a delay of the B tone in one ABA- triplet
  within a continuous background of regular triplets, as an objective
  measure of streaming, while recording from field L [IK14 Results,
  Methods]. Separations were 0, 6 and 12 semitones only, at one tempo
  (80 ms onset to onset), and the threshold rose with separation: about
  28 %, 34 % and 40.5 % of the 40 ms tone duration [IK14 Fig. 1B, read
  off], all three pairwise differences significant [IK14 Results]. Details
  in §5.1. For: an objective threshold, with psychometric functions (d′
  at five shifts, Fig. 1A), which the model can be asked to predict
  directly (N6 (A)). Against: needs the model to do a timing task it has
  not done before; only three separations and one tempo, so it gives three
  points, not a map like C02's.
- **(C) Another species** (frogs, budgerigars, ferrets). Later; starlings
  connect to the existing work most directly.

**Recommendation: starlings, with (B) as the lead data set if the paper
gives thresholds by frequency separation, and (A) as a second check.**
Cho to obtain the papers in §5; I read them before N6 and N7 are settled.

### N3. Front end

**Options.**
- **(A) Human cochleagram unchanged.** For: a baseline on which only the
  stimuli differ from C02; starling resolution is reported to be similar to
  humans' [search]. Against: "similar" is not "the same", and the human
  range reaches below the starling's hearing.
- **(B) Starling cochleagram.** Bandwidths from starling notched-noise
  auditory filters (Langemann et al., 1995) or critical ratios (Dooling,
  Okanoya, Downing et al., 1986; critical ratios rise about 3 dB per
  octave [search]), and a range set by the starling audiogram [to read].
  Needs a species bandwidth function alongside `erb.py`'s human one.
- **(C) Both, in that order.**

**Recommendation: (C).** N01 runs (A), N02 runs (B). If the two give the
same streaming pattern, the result says that the periphery is not where
the species differ in this task, which is worth knowing on its own.

Open for (B): which data set sets the bandwidths, and whether channels stay
equally spaced on the human ERB scale or on the starling's own.

### N4. Threshold of hearing

Terhardt's curve is human. The ABA tones (1000 Hz upwards at 70 dB in
C02) are far above any plausible threshold [estimate: starling audiograms
are typically most sensitive in the low kHz range; to read], so a threshold
should change little for these stimuli.

**Recommendation:** off, as now. A starling audiogram as an option only if
a stimulus approaches threshold or a later species needs it.

### N5. Priors

The paper's priors (Tables A.1 and A.2) describe a human's expectations of
sound sources. A starling's expectations (song frequency range, call and
note rhythms) may differ, and that may be where the species really differ.

**Options.** (A) Paper priors unchanged. (B) Species priors from starling
song statistics. (C) (A) first, then (B) as its own experiment.

**Recommendation: (C).** Change one thing at a time, as milestone (a) did
(A01 to A05). Species priors need their own design document, with a source
for every number.

### N6. From log odds to the bird's task

The model gives log odds of two streams over one. Birds do not report
streams; in Itatani & Klump's Go/NoGo task they leave a perch when they
detect a target [IK14 Methods]. Something must connect the two.

**Options.**
- **(A) Model the task.** For a time-shift task: the B tone is shifted by
  some amount; under each hypothesis the model's posterior on the B tone's
  timing, through the rhythm prior of the source it belongs to, gives the
  evidence that it was shifted; the two are mixed by the posterior on the
  hypotheses. If B is in its own stream, the shift is no longer heard
  against the A tones' rhythm and detection should get harder as frequency
  separation grows, which is the logic of the objective task, as Itatani &
  Klump state it, citing Micheyl & Oxenham (2010) in humans [IK14
  Introduction, Discussion]. Their shift delays the B tone only; the A
  tones and the triplet's length stay fixed, so the A-to-B gap grows and
  the B-to-A gap shrinks [IK14 Methods]. For: the model predicts the bird's threshold, not a fitted stand-in
  for it. Against: new code, and the rhythm prior's shape matters a great
  deal [O03].
- **(B) Decision noise and lapse on the log odds**, fitted to the birds'
  data, as P09 did for Shepard's listeners. For: exists, cheap. Against:
  fitted parameters can hide a mismatch; P09 found that a curve in the
  stimulus alone could beat the model.
- **(C) Both:** (A) as the prediction, (B) as the fallback, with P09's
  guards against overfitting.

**Recommendation: (C), settled in detail after the papers are read.**

### N7. Experiments

- **N01.** The birds' stimuli (N2), human front end and priors, the C02
  hypotheses and settings. The question is only what the C02 model does
  on these stimuli.
- **N02.** N01 with the starling front end (N3 (B)).
- **N03.** N6's mapping against the birds' data, on N01 and N02.
- Later, each with its own decisions: species priors (N5 (B)); buildup
  online (the forebrain buildup study, §5, is neural, so a behavioural
  data set would be needed first); a second species.

### N8. What counts as agreement

As in "Against the paper": the animals are the reference, not the human
model. Seeds as in C02 and B04: any log-odds margin under 10 is rerun on
seeds 1 to 4. Everything on the results pages comes from a committed
output and a `tools/` script, or is marked as an estimate.

## 5. Reading list (for Cho to obtain)

| Paper | Why | Status |
|---|---|---|
| MacDougall-Shackleton, Hulse, Gentner & White (1998), Auditory scene analysis by European starlings (Sturnus vulgaris): perceptual segregation of tone sequences, JASA 103(6), 3581-3587 | N2 (A): the first starling ABA data | citation checked in IK14's references; not in hand (Cho, 2026-12-01), content unverified |
| Itatani & Klump (2014), Neural correlates of auditory streaming in an objective behavioral task, PNAS 111(29), 10738-10743 (PMC4115563) | N2 (B), N6 (A) | read 2026-12-01 (§5.1); supporting information (Figs. S1, S2) not in hand |
| Bee, Micheyl, Oxenham & Klump (2010), J Comp Physiol A 196, 543-557 | Neural buildup in the starling forebrain; context for a later buildup experiment | citation checked [search] |
| Starling ABA with amplitude-modulated tones (PMC3440405) | A second stimulus set | authors and year to confirm |
| Langemann et al. (1995), starling auditory filters | N3 (B) | citation to confirm; content to read |
| Dooling, Okanoya, Downing et al. (1986), Bull. Psychon. Soc. 24, 462-464 | Starling absolute thresholds and critical ratios; N3, N4 | citation checked [search]; content to read |
| Bee & Micheyl (2008), The cocktail party problem: what is it? How can it be solved? And why should animal behaviorists study it? J Comp Psychol 122(3), 235-251 | Background | citation checked in IK14's references; to read |
| Review chapter on perceptual organization in starlings (Springer, doi 10.1007/978-3-319-48690-1_3) | Background and further data sets | author and year to confirm; to read |

### 5.1 Reading notes: Itatani & Klump (2014)

Read from the PDF Cho supplied on 2026-12-01. The first page number,
10738, is inferred from the article running to 10743 with its second page
numbered 10739.

- **Subjects and task** [Methods]: four wild-caught adult starlings
  (1 male, 3 females), operant Go/NoGo. Regular ABA- triplets play
  continuously as a background; after a random 2-7 s wait a target triplet
  has its B tone delayed; a Go response is leaving the upper perch within
  2 s of the target's end. Hits are rewarded with a mealworm.
- **Stimuli** [Methods]: pure tones, 40 ms with 5 ms Hanning ramps;
  40 ms silences within a triplet and 120 ms between triplets, so a
  triplet lasts 320 ms and tones start every 80 ms; 65 dB SPL per triplet,
  roved ±3 dB. B is always above A, by 0, 6 or 12 semitones. A and B are
  placed equally far (in semitones) either side of the recording site's
  characteristic frequency, so the frequencies change from site to site,
  from 0.4 to 7.0 kHz [Results].
- **Shifts and sessions** [Methods]: B delayed by 0 % (sham, 37.5 % of
  targets) or 10, 30, 50, 70 or 90 % of the tone duration (12.5 % each).
  88 trials per session in 11 blocks of 8; the first block (90 % shifts)
  is warm-up and dropped. Two sessions per separation per recording site;
  64 sites (sets of experiments) over the four birds.
- **Analysis** [Methods]: hit rates fitted with a logistic
  α + (β − α)/(1 + e^−(X−M)/S), threshold at 50 % response; d′ from test
  and sham response rates. Subjects did not differ, so data are pooled
  [Results].
- **Results** [Results, Fig. 1]: d′ rises with shift and falls with
  separation, with shallower functions at larger separations (shift ×
  separation interaction, F(10, 1091) = 12.5). Thresholds rise with
  separation, F(2, 126) = 46.8, every pair different (P < 0.001); about
  28, 34 and 40.5 % of 40 ms, i.e. about 11, 14 and 16 ms [Fig. 1B, read
  off]. d′ at 90 % shift is about 3.7, 3.5 and 3.1 [Fig. 1A, read off].
  False alarms average 4.1 %; almost no Go responses at 10 % and nearly
  100 % hits at 90 % [Results].
- **About MacDougall-Shackleton et al. (1998)**, as Itatani & Klump
  describe it [Discussion]: starlings "perceive segregated streams in a
  subjective behavioral task at a Δf of 9 semitones and above" and have a
  one-stream percept at half a semitone. This is their summary, not a
  reading of that paper, which is still not in hand.
- **What it means for the model** (my reading, to settle with Cho): the
  task runs on a long continuous background, so the bird has heard many
  regular triplets before each target; the C02 setup (four triplets,
  3.1 s) is short by comparison, and O01's buildup may matter. The tempo,
  80 ms onset to onset, lies inside C02's range (67 to 150 ms) [C02]. The
  lowest A frequencies (0.4 kHz) are well below C02's 1000 Hz. In C02's
  nearest cell (83 ms) the log odds are +92.1 at 6 semitones and +83.9 at
  12 [C02, `data/C02/map.txt`]: the human-front-end model hears both as
  firmly two streams, while the birds' thresholds still differ between
  them. C02's stimuli differ (1000 Hz, 50 ms tones, four triplets), so
  this is only a hint that log odds alone (N6 (B)) may not carry the
  6-to-12 difference; N01 would say.

## 6. Order of work

1. Cho answers N1 to N8 (§8), and obtains the papers.
2. I read them and update N2, N3 and N6 with what they say, marked by
   source.
3. N1: README and index changes (one PR).
4. N01 (one PR: tool, outputs, results page).
5. N3 (B): the starling bandwidth function and its tests, then N02.
6. N6 (A) design detail, then N03.

## 7. Later, noted here so they are not lost

- **Absolute pitch in songbirds.** Songbirds are reported to rely more on
  absolute pitch than humans do when recognizing tone sequences [search].
  The relative pitch direction (P) has the machinery to ask whether
  different priors reproduce that difference.
- **Field recordings and counting callers.** Planned as a separate
  repository that depends on sonore-infer; it needs sonore-infer to keep a
  stable public interface for scenes, search and evidence. That would be a
  decision in its own right when the time comes.

## 8. Accepted

- **N1** accepted as recommended on 2026-12-01: the README's aim becomes
  auditory perception tested on humans and other species; the direction is
  "Other species", decisions N, experiments N01, N02, ...
- **N2** accepted as recommended on 2026-12-01: starlings first. The
  condition in the recommendation is met (Itatani & Klump give thresholds
  at 0, 6 and 12 semitones, §5.1), so their time-shift data lead;
  MacDougall-Shackleton et al. (1998) is the second check once in hand.
- **N3** accepted as recommended on 2026-12-01: (C), the human cochleagram
  in N01, then a starling one in N02. Which data set sets the starling
  bandwidths, and the channel spacing, stay open until Langemann et al.
  (1995) or Dooling et al. (1986) is in hand.
- **N4** accepted as recommended on 2026-12-01: no threshold of hearing in
  N01 or N02; a starling audiogram only as a later option if a stimulus
  nears threshold; Terhardt's human curve never. Whether Itatani & Klump's
  lowest tones (0.4 kHz, 65 dB SPL) are near a starling's threshold stays
  unchecked until an audiogram is in hand.
- **N5** accepted as recommended on 2026-12-01: (C), the priors as they are
  on main for N01 to N03, starling priors later as their own experiment
  with their own design document. "As they are on main" includes the 30 Hz
  f0 floor made the default by decision P13 (PR #108), which does not
  touch whistles, the only sources in the ABA hypotheses [C02].
- **N6** accepted as recommended on 2026-12-01: (C). (A), a model of
  Itatani & Klump's time-shift task, is the prediction and gets its own
  design detail before N03; (B), decision noise and lapse on the log odds,
  is the fallback, with P09's guards against overfitting.
- **N7** accepted as recommended on 2026-12-01: N01, N02, N03 in that
  order. N01's exact stimuli (which A frequencies from Itatani & Klump's
  0.4 to 7 kHz, how many triplets stand in for their continuous
  background) and its run time are proposed to Cho before anything runs.
- **N8** accepted as recommended on 2026-12-01: the birds' data are the
  reference, not the human model; any log-odds margin under 10 is rerun on
  seeds 1 to 4, as in C02 and B04; every number on a results page comes
  from a committed output and a `tools/` script, or is marked as an
  estimate.

Cho answered N1 to N8 one at a time on 2026-12-01, each as recommended.

# Other species: design document

<!-- nav: Starlings; group: Other species -->

Open work on this design is tracked in GitHub issues [#215](https://github.com/choyun1/sonore-infer/issues/215) and [#216](https://github.com/choyun1/sonore-infer/issues/216).

Status: **N1 to N8 accepted by Cho on 2026-12-01** (§8); N9 to N12 (§9)
accepted on 2026-12-02. Written 2026-11-30. AI-assisted
(Claude), from a conversation with Cho on the same date, the repository at
9e00cfc, and a first literature search. No library code, tools, or runs until
Cho accepts this. The papers in §5 have not been read in full: every claim
about their methods or numbers is marked **[to read]** and is to be checked
against the paper before anything rests on it. Updated 2026-12-01: Itatani &
Klump (2014) read (§5.1); MacDougall-Shackleton et al. (1998), Dooling et
al. (1986), Bee et al. (2010), and Dolležal et al. (2012) read (§5.2 to
§5.5). Bee & Micheyl (2008) read (§5.6). Still unread: Langemann et al. (1995),
Buus et al. (1995) and the Springer chapter.

This is the document rewritten on 2026-12-07 to the
[writing rule](../README.md#writing-rule-every-claim-says-what-it-means);
no decision, option, or number changed. The text as accepted, with its
later answers, is kept at
[commit 753953c](https://github.com/choyun1/sonore-infer/blob/753953c/docs/design/other-species.md).

## In short

**The problem.** Nothing in the model requires the listener to be human:
it is a front end (what the ear passes on), a likelihood, and priors (what
the listener expects scenes to contain). Can the same model, given another
species' hearing, reproduce that species' behavior in a scene-analysis
task? The first case is the European starling hearing ABA sequences,
where the project already has the human version
([C02](../../results/scene-grammar.md#c02)) and the birds have
behavioral data.

**What was decided.** Broaden the project's aim to auditory perception
tested on humans and other species (N1). Start with starlings and
Itatani & Klump's (2014) time-shift task, in which birds detect a delay of
the B tone in an ABA sequence and their thresholds rise with the
frequency difference, read as a sign of streaming (N2). Run the human
front end first, then a starling one (N3); no threshold of hearing at
first (N4); the paper's priors unchanged (N5); model the birds' own task
(N6); three experiments, N01 to N03 (N7); and the birds' data as the
reference (N8). For N03, the decision variable is an ideal observer's log
likelihood ratio of "B delayed" against "no delay", which in closed form
is the drop in the rhythm prior (N9); one criterion set from the birds'
0-semitone threshold (N10); checked online on short stretches (N11), with
the whole session's rhythm history counted (N12).

**What came of it.** [N01](../../results/starlings.md#n01), a
baseline with the human front end, hears one stream at 0 semitones and
two at 6 and 12, but its log odds do not rise from 6 to 12 as the birds'
thresholds do. [N03](../../results/starlings.md#n03), the task model,
gives a delay threshold of about 46 ms at 6 semitones against the birds'
14 ms, a miss recorded as a finding; it is reference test 9 of
[model-testing.md](model-testing.md). The online fits match the closed
form. The starling front end (N02) has not been run.

## Terms

- **ABA streaming**, **one stream, two streams**: as in
  [order-effects.md, Terms](order-effects.md#terms).
- **Time-shift task**: the birds hear a regular ABA– background, and at
  some point a B tone comes late; they peck (a Go response) when they
  detect it. The **delay threshold** is the delay detected on a set
  fraction of trials. If A and B tones form two streams, a B delay is
  harder to hear against the A tones, so thresholds rise with the
  frequency difference.
- **Front end**: the part of the model that turns sound into what the
  likelihood compares (here a cochleagram, human, or starling).
- **Audiogram**: the threshold of hearing against frequency.
- **Log likelihood ratio**: log p(sound | B delayed) − log p(sound | no
  delay); an ideal observer answers Go when it exceeds a criterion.
- **Rhythm prior**: as in [order-effects.md, Terms](order-effects.md#terms);
  its **drop** is how much less probable a delayed B tone makes the
  rests of its source.
- **Closed form**: a formula evaluated directly, without fitting.
- **Criterion**: the value of the decision variable above which the
  model answers Go.

**How numbers and claims are marked.**

- **[code]**: read in this repository at 9e00cfc.
- **[C02]**, **[O03]**, ...: from that experiment's results page.
- **[search]**: from an abstract, snippet, or citing paper found by web
  search on 2026-11-30, not from the paper itself.
- **[to read]**: a claim about a paper that must be checked in the paper.
- **[IK14 §, Fig.]**: read in Itatani & Klump (2014), PNAS 111(29),
  doi 10.1073/pnas.1321487111, at the section or figure named (read
  2026-12-01; notes in §5.1).
- **[IK14 Fig. 1B, read off]**: a value read by eye from the paper's
  figure, which gives no numbers in its text; good to about ±1 % shift.
- **[MS98]**, **[D86]**, **[B10]**, **[DBK12]**: read in
  MacDougall-Shackleton et al. (1998), Dooling et al. (1986), Bee et al.
  (2010) and Dolležal et al. (2012), at the section or figure named (read
  2026-12-01; notes in §5.2 to §5.5). "Read off" again means by eye from a
  figure: about ±1 dB for D86, about ±2 % for MS98.
- **[estimate]**: my estimate, with its basis next to it.

## Decisions at a glance

N1 to N8 accepted by Cho on 2026-12-01, as recommended. The options and
reasons are in §4; Cho's answers, with what each leaves open, are in §8.
N9 to N12, the detail of N6 (A) for N03, are in §9, accepted by Cho on
2026-12-02 as recommended.

| Decision | Recommended | Accepted | What came of it |
|---|---|---|---|
| N1. Aim and naming | Broaden the README's aim from human perception to auditory perception tested on humans and other species; the direction is "Other species", decisions N, experiments N01... | Accepted 2026-12-01 | README aim broadened (PR #110) |
| N2. First species and data | European starling, ABA streaming, compared with the bird's behavioral data; read the papers before choosing which data set leads | Accepted 2026-12-01: Itatani & Klump (2014) leads | Itatani & Klump (2014) leads |
| N3. Front end | Run the human cochleagram first, then a starling one; the difference between the two is itself a result | Accepted 2026-12-01: (C) | N01 with the human front end; the starling front end (N02) not run |
| N4. Threshold of hearing | Off at first, as now (P13); a starling audiogram as a later option, never Terhardt's human curve | Accepted 2026-12-01 | Off throughout |
| N5. Priors | The paper's priors unchanged at first; species priors only after N01 and N02, one change at a time | Accepted 2026-12-01: (C) | Unchanged throughout |
| N6. From log odds to the bird's task | Model the birds' own task where it can be done; otherwise decision noise and lapse on the log odds, as in P09 | Accepted 2026-12-01: (C) | The task model, N03 |
| N7. Experiments | N01 human front end on the birds' stimuli; N02 starling front end; N03 the task model against the birds' data | Accepted 2026-12-01 | N01 and N03 run; N02 not run |
| N8. What counts as agreement | The birds' data are the reference, as listeners are elsewhere; the same seed rules as C02 and B04 | Accepted 2026-12-01 | N03 is a miss against the birds (46 ms against 14 at 6 semitones) |
| N9. N03's decision variable | An ideal observer for the task: the log likelihood ratio of "B delayed" to "sham" under the whole model, mixed over structures; in closed form it is the rhythm prior's drop | Accepted 2026-12-02 (§9) | Used on N03 |
| N10. From that variable to Go responses | One criterion, set from the birds' 0-semitone threshold alone; 6 and 12 semitones predicted | Accepted 2026-12-02 (§9) | Used on N03; 6 and 12 semitones predicted |
| N11. How the model hears the session | Online, as the sound arrives (O01's machinery), on short stretches to check the closed form; the closed form for the whole session | Accepted 2026-12-02 (§9) | The online fits match the closed form on 6 stimuli |
| N12. How much rhythm history counts | All of it, as the model is now: the whole session's background | Accepted 2026-12-02 (§9) | 7 s of history on N03 |

---

## 1. Problem and scope

sonore-infer infers what is in a scene by inverting a generative model of
sound. Nothing in that requires the observer to be human: the observer is a
front end (what the ear passes on), a likelihood, and priors (what the
observer expects scenes to contain). Changing those is how the same engine
would model another species.

This direction asks whether the model, given another species' hearing,
reproduces that species' behavior in a scene-analysis task. The first case
is the European starling hearing ABA sequences, because:

- the project already has the human version, with full maps of log odds
  across frequency separation and tempo [C02] and the buildup over time
  [O01];
- starlings are the songbird in which ABA streaming has been studied, both
  behaviorally [MS98; IK14] and in the forebrain [B10; IK14];
- starling frequency and temporal resolution are said to be similar to
  humans' (Dolležal et al. 2012, citing Klump, Langemann & Gleich 2000,
  which is not in hand) [DBK12 Introduction], so the human cochleagram is a
  reasonable first approximation and a clean baseline (N3). Dooling et al.'s
  critical ratios qualify "similar": the same 3 dB per octave slope as
  humans', but 3.5 to 8 dB higher at matching frequencies [D86 Fig. 2, read
  off; §5.3].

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
  N6: the starling's behavioral measure (as found by search) is detecting a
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
  Gentner & White (1998), JASA 103, 3581-3587. Seven birds learned to peck
  one key for a galloping rhythm and another for either of two isochronous
  rhythms, all at one frequency; unrewarded galloping probes then had
  their middle tone at 1000 Hz and the outer tones at 1050, 1710, or
  4538 Hz (0.8, 9.3 and 26.2 semitones). "Isochronous" responses rose
  from about 25 % to 61 % and 67 % [MS98 Fig. 3, read off]; the 0.8
  semitone probe did not differ from the galloping baseline, and the two
  larger ones did not differ from the isochronous baseline [MS98 §III].
  Details in §5.2. For: the first study, close to Van Noorden's paradigm,
  and a response that is about rhythm, as streaming is. Against: three
  separations, one slow tempo (100 ms tones, triplets every 400 ms), and
  a generalization measure, so the mapping (N6) carries more assumptions.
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
  stimuli differ from C02; starling resolution is said to be similar to
  humans' [DBK12, citing a chapter not in hand]. Against: "similar" is not
  "the same": starling critical ratios are 3.5 to 8 dB above humans' [D86
  Fig. 2, read off], which, if critical ratios track filter widths, would
  mean filters about 2 to 6 times wider [estimate: 10^(3.5/10) to
  10^(8/10)]; and the human range reaches below the starling's hearing,
  measured from about 0.25 kHz [D86 Fig. 1].
- **(B) Starling cochleagram.** Bandwidths from starling notched-noise
  auditory filters (Langemann et al., 1995, not in hand) or critical ratios
  (Dooling, Okanoya, Downing et al., 1986: one bird, six frequencies from
  0.5 to 5.7 kHz, rising about 3 dB per octave [D86 Results, Fig. 2]),
  and a range set by the starling audiogram (about 0.25 to 7.5 kHz
  measured [D86 Fig. 1]). Critical ratios give bandwidths only through an
  assumed efficiency, so notched-noise filters are the better source if
  Langemann et al. can be had. Needs a species bandwidth function alongside
  `erb.py`'s human one.
- **(C) Both, in that order.**

**Recommendation: (C).** N01 runs (A), N02 runs (B). If the two give the
same streaming pattern, the result says that the periphery is not where
the species differ in this task, which is worth knowing on its own.

Open for (B): which data set sets the bandwidths, and whether channels stay
equally spaced on the human ERB scale or on the starling's own.

### N4. Threshold of hearing

Terhardt's curve is human. The ABA tones (1000 Hz upwards at 70 dB in
C02) are far above any plausible threshold [estimate when written:
starling audiograms are typically most sensitive in the low kHz range;
since confirmed for 1 to 2 kHz, 12 to 18 dB SPL, D86 Fig. 1, read off],
so a threshold should change little for these stimuli.

**Recommendation:** off, as now. A starling audiogram as an option only if
a stimulus approaches threshold or a later species needs it.

*Checked after acceptance (2026-12-01).* Dooling et al.'s starling
thresholds are about 36 dB SPL at 0.27 kHz, 25 at 0.5, 18 at 1, 12 at 2,
9 at 2.8 (the lowest), 16 at 4, 26 at 5.6 and 60 at about 7.5 kHz [D86
Fig. 1, read off]. So the estimate holds for C02's tones (1 to 2 kHz at
70 dB), but not for all of Itatani & Klump's: their tones run up to
7 kHz at 65 dB ±3 [IK14 Methods], which is near threshold at the top.
N01 should pick A frequencies whose B tones stay below about 5 kHz, or
this decision should be reopened.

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
  online (the forebrain buildup study, §5, is neural, so a behavioral
  data set would be needed first); a second species.

### N8. What counts as agreement

As in "Against the paper": the animals are the reference, not the human
model. Seeds as in C02 and B04: any log-odds margin under 10 is rerun on
seeds 1 to 4. Everything on the results pages comes from a committed
output and a `tools/` script, or is marked as an estimate.

## 5. Reading list (for Cho to obtain)

| Paper | Why | Status |
|---|---|---|
| MacDougall-Shackleton, Hulse, Gentner & White (1998), Auditory scene analysis by European starlings (Sturnus vulgaris): perceptual segregation of tone sequences, JASA 103(6), 3581-3587 | N2 (A): the first starling ABA data | read 2026-12-01 (§5.2) |
| Itatani & Klump (2014), Neural correlates of auditory streaming in an objective behavioral task, PNAS 111(29), 10738-10743 (PMC4115563) | N2 (B), N6 (A) | read 2026-12-01 (§5.1); supporting information (Figs. S1, S2) not in hand |
| Bee, Micheyl, Oxenham & Klump (2010), Neural adaptation to tone sequences in the songbird forebrain: patterns, determinants, and relation to the build-up of auditory streaming, J Comp Physiol A 196(8), 543-557, doi 10.1007/s00359-010-0542-4 | Neural adaptation in field L2; context for a later buildup experiment | read 2026-12-01 (§5.4), author manuscript |
| Dolležal, Beutelmann & Klump (2012), Stream segregation in the perception of sinusoidally amplitude-modulated tones, PLoS One 7(9), e43615 (PMC3440405) | Was listed as a starling study; it is a human one (§5.5) | read 2026-12-01 from Europe PMC's open-access text |
| Langemann, Klump & Dooling (1995), Critical bands and critical-ratio bandwidth in the European starling, Hear Res 84, 167-176 | N3 (B) | citation checked in Europe PMC 2026-12-01; not in hand |
| Buus, Klump, Gleich & Langemann (1995), An excitation-pattern model for the starling (Sturnus vulgaris), JASA 98, 112-124 | N3 (B): possibly a ready-made starling front end | found and citation checked in Europe PMC 2026-12-01; not in hand |
| Dooling, Okanoya, Downing & Hulse (1986), Hearing in the starling (Sturnus vulgaris): absolute thresholds and critical ratios, Bull. Psychon. Soc. 24(6), 462-464 | Starling audiogram and critical ratios; N3, N4 | read 2026-12-01 (§5.3) |
| Bee & Micheyl (2008), The cocktail party problem: what is it? How can it be solved? And why should animal behaviorists study it? J Comp Psychol 122(3), 235-251 | Background | read 2026-12-01, author manuscript (§5.6) |
| Klump (2016), Perceptual and neural mechanisms of auditory scene analysis in the European starling, in Psychological Mechanisms in Animal Communication (Springer), doi 10.1007/978-3-319-48690-1_3 | Background and further data sets | citation checked in Crossref 2026-12-01; not in hand |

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
  28, 34 and 40.5 % of 40 ms, i.e. about 11, 14, and 16 ms [Fig. 1B, read
  off]. d′ at 90 % shift is about 3.7, 3.5, and 3.1 [Fig. 1A, read off].
  False alarms average 4.1 %; almost no Go responses at 10 % and nearly
  100 % hits at 90 % [Results].
- **About MacDougall-Shackleton et al. (1998)**, as Itatani & Klump
  describe it [Discussion]: starlings "perceive segregated streams in a
  subjective behavioral task at a Δf of 9 semitones and above" and have a
  one-stream percept at half a semitone. Against that paper itself (§5.2):
  the separations were 0.8, 9.3 and 26.2 semitones, so "9 and above" is
  right and "half a semitone" is in fact 0.8.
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

### 5.2 Reading notes: MacDougall-Shackleton et al. (1998)

From the PDF Cho supplied on 2026-12-01.

- **Subjects** [§II.A]: ten wild-caught adult male starlings; seven
  completed (one died, two never reached criterion).
- **Stimuli** [§II.C, Fig. 2]: 100 ms sine tones with 10 ms linear ramps,
  at 1000, 1050, 1710 or 4538 Hz, 69 dB SPL, in 10 s sequences with 2 s
  ramps. Galloping: three tones back to back, then 100 ms of silence
  (tones every 100 ms within a triplet, a triplet every 400 ms).
  Isochronous 1: a tone every 400 ms. Isochronous 2: a tone every 200 ms.
  Training used one frequency per sequence. Probes are galloping with the
  middle tone at 1000 Hz and the outer tones at 1050, 1710, or 4538 Hz, so
  the outer tones alone form isochronous 2 and the middle tones
  isochronous 1. (Fig. 2's "4358 Hz" is a misprint for 4538: the
  difference it gives, 3538 Hz, fits 4538.)
- **Task** [§II.D]: two-alternative keys, galloping versus isochronous;
  training to 80 % correct took 5368 to 13 459 trials (mean 8296)
  [§III]. Probes were 10 or 20 % of trials, unrewarded (or both keys
  rewarded in the first group of two birds); 20 to 100+ responses per
  probe per bird.
- **Results** [§III, Fig. 3, read off]: isochronous responses about 85 %
  to isochronous and 15 to 18 % to galloping baselines; to probes about
  25 % (50 Hz, 0.8 semitones), 61 % (710 Hz, 9.3) and 67 % (3538 Hz,
  26.2). One-way ANOVA F(4,24) = 24.6; 0.8 semitones not different from
  the galloping baseline; 9.3 and 26.2 not different from the isochronous
  baseline, and both above 0.8 (P < 0.001).
- **For the model**: the tempo (triplets every 400 ms, tones abutting) is
  outside C02's grid and much slower per triplet than Itatani & Klump's;
  the outer tones are the higher ones, the opposite of C02's and Itatani &
  Klump's B-above-A; the response is "which rhythm", which is close to
  asking which of the two hypotheses' rhythms the bird hears. With only
  three points and the two upper ones not different, it can check a sign
  (0.8 one stream, 9.3 and 26.2 two) more than a threshold.

### 5.3 Reading notes: Dooling et al. (1986)

From the PDF Cho supplied on 2026-12-01.

- **Method** [Method]: one male starling (from Hulse's laboratory),
  operant key-pecking with an up-down tracking procedure; critical ratios
  at six frequencies from 0.5 to 5.7 kHz in white noise.
- **Audiogram** [Fig. 1, read off]: about 36 dB SPL at 0.27 kHz, 25 at
  0.5, 18 at 1, 12 at 2, 9 at 2.8 (lowest), 16 at 4, 26 at 5.6, 60 at
  about 7.5 kHz. Agrees with earlier heart-rate and classical-conditioning
  thresholds except at very low frequencies [Results].
- **Critical ratios** [Results, Fig. 2, read off]: starling about 20 dB at
  0.5 kHz, 22.5 at 1, 25.5 at 2, 28 at 4, 33 at 5.7; human (Hawkins &
  Stevens 1950, replotted) about 16.5, 17, 20.5, and 24.5 at 0.5, 1, 2 and
  5.7 kHz. The text gives only the slope, "about 3 dB per octave", like
  most vertebrates including humans [Abstract, Discussion].
- **Absolute pitch** [Discussion]: cites Hulse, Cynx & Humpal (1984a, b)
  for starlings' "overwhelming bias for relying on absolute frequency or
  pitch cues", and argues from the critical ratios that the difference
  from humans is central, not peripheral. Relevant to §7.

### 5.4 Reading notes: Bee et al. (2010)

From the author manuscript Cho supplied on 2026-12-01. Neural only; no
behavior.

- **Method** [Materials and methods]: four awake starlings, 46 multi-unit
  sites in field L2; ABA- triplets with A at the site's CF, B 0 to 12
  semitones away in steps of 2; tone durations 25, 40 or 100 ms; onset to
  onset 100 to 800 % of the tone duration; 29 triplets per sequence at
  70 dB SPL, at least 7 s between sequences.
- **Results** [Abstract]: responses adapt over several seconds; onset to
  onset interval affects adaptation more than frequency separation or
  tone duration in the range tested; a signal-detection model (after
  Micheyl et al. 2005) turns this into predictions for buildup.
- **For this design**: in 2010 it was "presently unknown whether starlings
  (or any other nonhuman animals) experience the perceptual build-up"
  [Introduction]. A buildup experiment (N7, later) still needs a
  behavioral data set; this paper is not one.

### 5.5 Reading notes: Dolležal et al. (2012)

Read from Europe PMC's open-access full text on 2026-12-01 (PMC3440405;
Cho thought it was the Itatani & Klump paper, but PubMed Central gives
Dolležal, Beutelmann & Klump, PLoS One 2012).

- It is a **human** study: ABA- sequences of amplitude-modulated tones
  (carriers 1 and 4 kHz), listeners reporting one or two streams,
  compared with Itatani & Klump's (2009) starling forebrain recordings
  [Abstract]. It has no starling behavior, so it is not a second starling
  stimulus set, as §5's first version said.
- Its use here is the claim that starling and human temporal and spectral
  resolution are similar, which it takes from Klump, Langemann & Gleich
  (2000), a book chapter not in hand [Introduction].

### 5.6 Reading notes: Bee & Micheyl (2008)

From the author manuscript Cho supplied on 2026-12-01. A review; no new
data.

- **Animal streaming data it lists** [section "Integrating and segregating
  sequential sounds", subsection on non-human animals]: starlings
  (MacDougall-Shackleton et al. 1998, behavior; Bee & Klump 2004, 2005,
  field L2), goldfish (Fay 1998, 2000, classical conditioning), Japanese
  macaques (Izumi 2001, interleaved melodies), and suggestive work in a
  katydid and in frogs. These are the candidates for a second species
  (N7, later); none is read here.
- **Its account of MacDougall-Shackleton et al.** calls the stimuli ABA-
  triplets and the response a report of galloping or isochronous; the
  paper's own probes are three abutting tones then a gap, with the middle
  tone at 1000 Hz and the outer ones higher (§5.2). Close, but a model
  run should follow the paper, not the review.
- **Frogs** that interdigitate calls (Kassina kuvangensis) are offered as
  a natural ABA-like case [same section]. Noted for §7 only.

## 6. Order of work

1. Cho answers N1 to N8 (§8), and obtains the papers.
2. I read them and update N2, N3, and N6 with what they say, marked by
   source.
3. N1: README and index changes (one PR).
4. N01 (one PR: tool, outputs, results page).
5. N6 (A) design detail (§9), then N03.
6. N3 (B): the starling bandwidth function and its tests, then N02.

Steps 5 and 6 were swapped on 2026-12-01 (§8, amendment to N7).

## 7. Later, noted here so they are not lost

- **Absolute pitch in songbirds.** Starlings rely more on absolute pitch
  than humans do when discriminating tone sequences (Hulse, Cynx & Humpal
  1984, as cited by Dooling et al. [D86 Discussion]; not read here).
  The relative pitch direction (P) has the machinery to ask whether
  different priors reproduce that difference.
- **Field recordings and counting callers.** Planned as a separate
  repository that depends on sonore-infer; it needs sonore-infer to keep a
  stable public interface for scenes, search, and evidence. That would be a
  decision in its own right when the time comes. Papers Cho supplied on
  2026-12-01 for it (read for their bearing only, not in full): BioCPPNet
  (Bermant 2021, Sci Rep 11, 23502), supervised U-Net separation of two
  or three same-species callers, trained on synthetic mixtures with the
  number of sources fixed and known, and noting that real-world mixtures
  and unsupervised training are open; Bermant et al. (2019), CNN and RNN
  detection and classification of sperm whale clicks and codas; AVES
  (Hagiwara 2022), a self-supervised encoder for animal vocalizations;
  BEANS (Hagiwara et al. 2022), a benchmark of classification and
  detection on 12 datasets. None infers the number of callers or gives a
  posterior over call-to-caller assignment, the niche named in the
  handoff. AVES or BEANS-trained detectors could serve as proposals, and
  BEANS's detection sets as test data. NatureLM-audio 2.0 (Earth Species
  Project, announcement of 2026-11-30, read from that page only; no model
  paper, benchmark numbers, or license given there; weights and code
  promised "in the coming months") is an audio language model (BEATs
  encoder and a spectrogram read by Qwen3.5's vision encoder, into
  Qwen3.5-9B) that turns recordings into annotations: event detection in
  time and frequency, species, call type, and the units of a song, with
  pitch contours and query by example as experimental. It names birds as
  its best-supported taxa. It does not list counting callers, caller
  identity, or source separation, and says nothing on how animals hear, so
  it changes neither N1-N8 nor the niche; once released it would be the
  strongest candidate for proposals (detections and species labels to
  start the search from).
- **Analysis by synthesis of animal sounds.** Hagiwara, Cusimano & Liu
  (2022, arXiv 2210.10857) fit a 78-parameter differentiable synthesizer
  (TorchSynth) to single animal sounds from ESC-50 and found gradient
  methods poor and evolutionary search best (their Table 1). It is one
  source, no scene and no priors over sources, but its failure of
  gradients on a synthesizer is worth comparing with our gradient fits if
  animal-call source types are ever added.
- **Other species and tasks.** Kastelein et al. (2023, JASA 154, 81-94)
  measured masking release by amplitude-modulated noise in two harbor
  seals at 4 and 32 kHz. Detection in modulated noise is a scene question
  for this model (is a tone source present beside a noise source?), but
  starlings have the same kind of data from the same group (Klump &
  Langemann 1995, comodulation masking release, Hear Res 87; Langemann &
  Klump 2007, Eur J Neurosci 26; citations from Europe PMC, not read), so a
  starling masking experiment would come before a second species.
- **Not relevant here.** Hoffman et al. (2023), a benchmark for
  accelerometer and other bio-logger data, with no audio.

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

**Amendment, 2026-12-01 (after the merge of PR #110): N3 (B)'s source.**
Langemann et al. (1995), Buus et al. (1995) and Klump (2016) cannot be
obtained for now (Cho; Buus et al.'s repository copy at the University of
Regensburg refused access). Cho accepted both stand-ins:

- **Starling bandwidths from Dooling et al.'s critical ratios** (§5.3),
  converted to bandwidths with an assumed detection efficiency, as the
  human critical-ratio bandwidth relates to the ERB. The efficiency is an
  assumption, so the bandwidths are marked [estimate] wherever they
  appear, with their dependence on it shown.
- **N02 run first as a sensitivity test**: N01's stimuli with the human
  filters widened by factors of 2, 3, and 4 (`bandwidth_factor`, already an
  argument of the cochleagram), to learn whether filter width moves the
  pattern at 0, 6 and 12 semitones before a starling value is fixed.

If Langemann et al. or Buus et al. become available, they replace the
critical-ratio estimate.

**N01's stimuli and run, accepted by Cho on 2026-12-01.** Itatani & Klump's
regular triplets (`stimuli.time_shift`): 40 ms tones with 5 ms raised-cosine
ramps, a tone slot every 80 ms, 65 dB, no level rove; B 0, 6 or 12
semitones above A; A at 0.5, 1 and 2 kHz, so every tone stays below 5 kHz
(N4). Otherwise as C02: four triplets in 3.1 s with a 50 ms lead, the same
two hypotheses, GP kernels inferred, fits to the 0.5-per-1000-steps rule
(at most 15 000 steps), variational evidence, seed 0, and seeds 1 to 4 for
any margin under 10 (N8). Nine stimuli, 18 fits, on Cho's PC
(`tools/run_seeds.py --only n01`); about 4 to 6 h at four at a time
[estimate: C02's fits took 5000 to 6700 s each on the cloud CPU,
`results/data/C02/seeds/`, and the PC CPU is 1.3 to 2 times faster].

**Amendment to N7, 2026-12-01 (after N01, PR #113): N03 before N02.**
N01 only checked that the model gives the expected sign; it predicts
nothing the birds could refute, because its output is evidence for one
stream against two and the birds' data are delay thresholds. N03 with the
task model (N6 (A)) is the first result that can fail against the birds,
so Cho chose to do it before N02. N02 then asks whether starling filters
move N03's prediction towards the birds.

**N9 to N12 accepted by Cho on 2026-12-02**, all as recommended (§9),
after PR #115 merged: N9 (C), an ideal observer for the task with the
rhythm prior's drop as its closed form; N10 (A), one criterion from the
birds' 0-semitone threshold; N11 (C), online runs on short stretches to
check the closed form, which covers the whole session; N12 (A), all the
rhythm history counts. Next: a stimulus with a delayed target, the task
scoring in an online tool, and one stimulus timed before the rest run.

## 9. N03: the birds' task in the model (N6 (A) in detail)

Proposed 2026-12-01, revised 2026-12-02 after Cho's questions (the readout
should come from the task, not from a feature we pick; and the task is
really about how the rhythm prior builds up over the background).
**Accepted by Cho on 2026-12-02**, N9 to N12 all as recommended (§8).

### 9.1 The task and what the model has

**The birds** [IK14 Methods, §5.1]: "Triplets without a time shift were
presented as a background during the entire experimental session." When
the bird sits on the upper perch, a target triplet follows after a random
2 to 7 s; in it the B tone is delayed by 10 to 90 % of its 40 ms (4 to
36 ms), "while the temporal positions of the A tones and the total
triplet duration were kept constant". 37.5 % of targets are shams (no
delay). The bird responds (Go) by leaving the perch within 2 s of the
target's end. A session has 88 targets (one warm-up block of eight at
90 %, then 10 blocks of eight), one separation per session; the triplet
level is roved by ±3 dB. The threshold is the delay at 50 % Go on a
fitted logistic; false alarms average 4.1 %. Thresholds are about 11, 14
and 16 ms at 0, 6 and 12 semitones [IK14 Fig. 1B, read off].

So a target is judged against a background that has run since the start
of the session, several minutes of regular triplets [estimate: 88 targets
each preceded by 2 to 7 s, plus the response windows, is about 6 to 13
min, so roughly 1000 to 2500 triplets; the paper gives no session
length].

**The model** [code]: each hypothesis is a set of whistle sources; each
source's events have log durations and log rests (the silence from one
event's end to the next onset) drawn from one normal-gamma family per
source (`NormalGammaMarginal`, App. A.2), so a source whose rests are
alike is more probable. The rests are exchangeable: the prior has a
shared mean and spread but no period or meter. It is conjugate, so every
rest heard updates what the source's rhythm is believed to be; the online
code keeps every past rest of a source in that prior (`online.py`, the
rests carried from window to window), so the rhythm has unlimited memory.
O10's leak acts on the decision variable only, and E12's reset needs a
silence of 0.5 s, which this background never has.

With one stream the source's rests are 40, 40 and 120 ms in turn and a
delay d makes the target's first two 40 + d and 40 − d. With two streams
the B source's rests are all 280 ms and the target's become 280 + d and
280 − d; the A source is unchanged.

### 9.2 What the model already says, before any run

Drop in the rhythm prior's log density from the sham to the delayed
target, at the stimulus's own onsets, target at the end of a regular
background of n triplets [estimate: `tools/other_species/rhythm_surprise.py
--triplets n --target n-1`, closed form, no fits]:

| Background (triplets) | One stream, 11.2 ms | Two streams, 8 ms | Two streams, 16.2 ms | Two streams, 36 ms |
| --- | --- | --- | --- | --- |
| 4 | 0.28 | 0.003 | 0.014 | 0.07 |
| 23 (about 7 s) | 0.38 | 0.011 | 0.045 | 0.22 |
| 50 (16 s) | 0.41 | 0.022 | 0.089 | 0.44 |
| 200 (64 s) | 0.42 | 0.082 | 0.34 | 1.67 |
| 1000 (5.3 min) | 0.43 | 0.40 | 1.65 | 8.2 |
| 2000 (10.7 min) | 0.43 | 0.80 | 3.30 | 16.4 |

- **One stream levels off.** Its rests alternate 40, 40, and 120 ms; an
  exchangeable prior learns that spread and gets no sharper.
- **Two streams keep sharpening.** The B source's rests are all alike, so
  the learned spread keeps shrinking with every triplet.
- **So the prediction is set by how much rhythm history counts.** With
  one criterion set at the birds' 0-semitone threshold (N10), the
  predicted 6- and 12-semitone threshold is beyond the task's range after
  4 triplets (about 70 ms), about 34 ms after 50, about 18 ms after 200,
  about 8 ms after 1000 and about 6 ms after 2000, below the
  0-semitone threshold.
- **With the model's unlimited memory and the session-long background**
  (N12 (A)), the model predicts the reverse of the birds: thresholds at 6
  and 12 semitones below the 0-semitone one, and alike, where the birds'
  are 1.2 and 1.45 times it.
- The estimate leaves out the earlier targets' delayed B tones, about 50
  among some 1000 to 2500 background triplets, which would widen the
  learned spread and blunt the two-stream sharpening; how much is not
  computed.

### N9. Decision variable

- **(A) The drop in the rhythm prior's log density** from sham to target,
  per structure, mixed by the posterior on structures. For: closed form.
  Against: it names the feature the observer uses.
- **(B) The posterior predictive of the target's rests given the
  background.** The same information read in order; equal to (A) for a
  conjugate prior.
- **(C) An ideal observer for the task.** The task, not us, defines two
  hypotheses about the target triplet: sham (B on time) and delayed (B
  late by the amounts the birds heard). The model scores the sound under
  each through the whole generative model (likelihood, every prior,
  inferred structure); the decision variable is the log likelihood ratio,
  mixed over one and two streams by their posterior. No feature is
  chosen. In this model the two differ, as far as can be seen, only in
  the rhythm prior, because a moved tone fits the cochleagram as well as
  an unmoved one; if the fits bear that out, (C) reduces to (A).

**Recommendation: (C)**, with (A) as its closed-form approximation and the
fits (N11) checking that the likelihood terms indeed cancel. None of the
three is taken from a paper: the rhythm prior is the paper's (App. A.2)
and the task's logic is Itatani & Klump's, but reading the bird's
judgment this way is our proposal. The literature on models of
time-shift detection in streaming has not been searched.

### N10. From the variable to Go responses

- **(A) One criterion, set from the birds' 0-semitone threshold**: the
  delay where a structure's variable equals its value at 11.2 ms with one
  stream is that structure's predicted threshold, and 6 and 12 semitones
  are predicted with no further fitting. Decision noise is needed only for
  slopes and false alarms (set from the birds' 4.1 %); it does not move
  the 50 % threshold.
- **(B) Criterion and noise fitted to all three thresholds**: this is
  N6 (B), the fallback, with P09's guards.
- **(C) No number from the birds**: predict only the order of the three
  thresholds.

**Recommendation: (A)**, with (C) read off the same numbers.

### N11. How the model hears the session

- **(A) Closed form only**, at the stimulus's own onsets (§9.2). For: no
  fits, any background length. Against: assumes the fits find the onsets,
  that the likelihood terms cancel (N9 (C)), and that the structure
  posterior is N01's.
- **(B) Online, as the sound arrives**, with O01's machinery (the paper's
  two hypotheses, events entering at their onsets, S4's summary of the
  past), on a background followed by a sham or delayed target, scoring
  both task hypotheses (N9 (C)). A whole session (minutes) is out of reach:
  O02's 8-semitone online run took 803 s of wall time for 3.05 s of sound
  with S4 on, and its time per Adam step grew from 10 to 24 ms between 0.5
  and 3 s of sound [O02]. Feasible stretches are seconds long.
- **(C) Both:** (B) on short stretches, where it checks (A); (A) for the
  whole session.

**Recommendation: (C).** Proposed for (B): A at 1000 Hz, 0 and 6
semitones, 23 triplets of background (about 7 s, the longest of the
birds' waits) then a target delayed by 0, 16, or 36 ms: 6 stimuli, each
with both structures and both task hypotheses [estimate of cost: at least
803 s × 7.4 / 3.05, about 33 min, per stimulus, and more because the time
per step grows with the sound, so perhaps 1 to 2 h each on the cloud CPU
and somewhat less on Cho's PC; to be measured on one stimulus first]. Needs a stimulus function with
a delayed target (small code change with tests) and the task hypotheses
in the online tool.

### N12. How much rhythm history counts

- **(A) All of it, as the model is now**: the background since the start
  of the session (§9.1's estimate of 1000 to 2500 triplets). For: no
  choice of ours; it is what the model does. Against: the result rests on
  a session length the paper does not give, though it changes little
  past about 1000 triplets.
- **(B) Only since the bird sat on the perch** (2 to 7 s). Nothing in the
  model or the procedure resets there: the background never stops.
- **(C) A finite rhythm memory** (a leak on the normal-gamma's sufficient
  statistics, like O10's on the decision). A change to the core model,
  for humans too, which would need its own design and its own evidence,
  not these data.

**Recommendation: (A)** as the prediction, reported with §9.2's curve over
background length so the dependence is in view.

### 9.3 If it fails as expected

Each would be a decision of its own, not chosen now:

- **A rhythm prior without a period, with unlimited memory.** Exchangeable
  rests make an isochronous stream sharpen without limit while a
  patterned one (40, 40, 120 ms) cannot. A periodic or metrical prior, or
  a finite memory, would change the core model for humans too; O03
  already found the rhythm prior behind its reset failure.
- **All-or-none mixing.** 6 and 12 semitones come out alike because both
  are firmly two streams. N02's wider filters may bring 6 semitones
  towards ambiguity; N02 then tests that.
- **Timing across streams.** The task's logic is that timing across
  streams is harder to judge [IK14 Introduction, Discussion], not that it
  is impossible; the model, with independent sources, cannot compare A and
  B at all once they are in separate streams.

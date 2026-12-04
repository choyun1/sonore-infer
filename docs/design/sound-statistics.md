# Priors from natural sound statistics — design

Status: **G1 to G3 accepted by Cho on 2026-12-04, as recommended; G4 to
G12 proposed.** Written 2026-12-03 at Cho's request,
after the project chat of that day. Revised 2026-12-04, also at Cho's
request: the first version used terms it did not define. Each claim now
says what was measured, what it was compared with, which test was used, and
what the result means for this project. Decisions are numbered G1 to G12
(G for grounding). AI-assisted (Claude); code as of `9d2dcc5`. This is a
design only. Nothing here is built or run.

**Why this note.** Until now the model's priors (its built-in beliefs about
what sound sources are like) have been set by hand, and changed after a
result missed: first a timing likelihood, then a new rhythm prior (PR #119,
decisions M1 to M8, not accepted). When the model is changed after each miss until it fits, the fit says
nothing about whether the model is right, because the change was chosen
to produce it. This note
proposes a rule for when the model may change, a set of reference tests (nine
existing results) every change is judged on, and a pilot that sets one prior, event timing,
from recordings of natural sounds.

**How sources are marked.**

- **[paper §x]**: Cusimano, Hewitt & McDermott (2024), *Listening with
  generative models*, Cognition 253, 105874, in the project files. For
  this note I read in full: §2.5 to §2.6 (how the paper compares its model
  with listeners), §3.2.1 (lesions), §4.3.4 (learning), §4.3.6 (time),
  App. A.2 (temporal priors), App. A's part on fitting priors to natural
  sounds, Table A.2, and App. D (the comparison measure and its
  statistics).
- **[abstract]**: I read only the abstract or a summary of it.
- **[measured]**: from a script or results page in this repository.
- **[license page]**: the license as stated on the provider's own page or
  registry entry, seen on 2026-12-03 through a web search summary; to be
  read on the page itself before any download.
- **[from memory]**: not checked for this note.
- **[inference]**: my reasoning, with its basis next to it.

**Terms used throughout.**

- **Log odds** (of two streams, or two sources): the natural log of how
  much more probable the model finds the two-source explanation than the
  one-source explanation, given the sound. Positive means it hears two.
  +3 is about 20 to 1; +10 about 22 000 to 1.
- **Rest**: the silence between the end of one event (one tone, one
  syllable) and the start of the next event from the same source [paper
  Eqns A.11 to A.12].
- **st**: semitones, the frequency gap between the A and B tones in an
  ABA sequence.
- **Closed form**: computed directly from a formula at the stimulus's
  known tone times, with no fitting of the model to the sound. Runs in
  seconds. The tool `tools/rhythm/rhythm_prior_candidates.py` (on PR
  #119's branch) does this for the timing prior.

## Decisions at a glance

| Decision | Recommendation | Status |
|---|---|---|
| G1. What may justify a change to the model | (A) Three kinds of change (structure, priors, listener settings), each with one allowed reason (§2); never because one result missed; expected results written down before each test | Accepted 2026-12-04 |
| G2. The reference tests | (A) Nine existing results, used as reference tests: rerun after every change to the model (the other results stay as recorded), each with its listener data and a pass rule written now, including the four that miss today | Accepted 2026-12-04 |
| G3. How a change is judged | (A) Pass or miss on each of the nine reference tests, with the numbers. A change that turns any pass into a miss is not kept | Accepted 2026-12-04 |
| G4. Which prior first | (A) Event timing: the prior on how long a source's events and rests are and how regular they are. The paper never fitted it to sound, and it causes three of our misses | Proposed |
| G5. How to find events in a recording | (B) One fixed detector, the same for every corpus; corpus labels only to check it | Proposed |
| G6. Which recordings | (A) Four kinds (speech, music, everyday sounds, birdsong), one open corpus each, licenses recorded, no audio committed | Proposed |
| G7. How to fit the timing prior, and test its form | (A) Fit on half of each corpus; compare forms by how well they predict the rests in the other half | Proposed |
| G8. The sampling problem | (A) Fit each corpus separately. A prediction counts only if it comes out the same with every corpus | Proposed |
| G9. Whose sound exposure | (B) Later: long recordings at fixed sites, reweighted by the animal's behavior, and recordings from microphones the listener wears | Proposed |
| G10. Current work | Timing likelihood runs go on unchanged. PR #119 stays on hold. The starlings' next step is a starling corpus. N03's miss stays recorded as it is | Proposed |
| G11. Order of work | Accept this note, freeze the nine reference tests, gather corpora, fit, check in closed form, then rerun | Proposed |
| G12. What "the model" is | (A) The default configuration. One table lists every component, marked BASS or added by us, with its kind, its reason and when that reason was written, and its status; added parts stay marked as added after they become default | Proposed |

## 1. What the paper already measured from sound, and what it showed

### 1.1 Which priors the paper fitted to recordings

The paper's model describes a sound as a few sources. Each source makes
events (a tone, a syllable). Within an event, the f0 and the level follow
smooth curves over time, and the spectrum is a smooth curve over
frequency. These curves are drawn from Gaussian processes (GPs). Each GP
has two numbers per source that matter here [paper App. A, Table A.2]:

- **σ (variance)**: how far the curve wanders from its mean. For f0, a
  small σ is a steady pitch, a large σ a pitch that moves a lot.
- **ℓ (lengthscale)**: how quickly the curve changes. For f0, ℓ of 0.3 s
  means the pitch can change within a third of a second; 5 s means it
  drifts slowly.

Each new source draws its own σ and ℓ from a prior, so the model expects
some sources to be steady and others to wobble. That prior is what the
paper fitted to recordings: it inferred scenes for about one minute of
two-second clips, with one source per clip, and chose the prior that made
those clips most probable [paper App. A, "Gaussian process source
priors"]. The clips were speech (PTDB-TUG), music (URMP), birdsong
(SynthBirdsDB) and noise textures (McDermott & Simoncelli's set). The
result is concentrated. For example, the fitted prior puts the f0
lengthscale's middle half between 0.31 and 5.5 s, with median 2.5 s
[paper Table A.2, Q1 to Q3 from 5000 samples].

The paper did **not** fit the timing prior. That prior says how long a
source's events and rests are and how regular they are. Its settings
(written μ0 −1, λ0 0.5, α0 2.5, β0 1) were set by hand [paper Table A.1].
§4 explains it.

### 1.2 What the paper's lesions showed

A lesion here is a changed copy of the model, rerun on the same
experiments to see whether the change matters [paper §2.6, §3.2.1].

**The measure.** The paper ran 12 listening experiments from its Figs. 6
to 8 [paper App. D.1 to D.12]: the continuity illusion, homophonic
continuity, spectral completion, co-modulation masking release, frequency
modulation, the mistuned harmonic, onset asynchrony, cancelled harmonics,
frequency proximity, ABA bistability, buildup of streaming, and two
effects of context. For each experiment it computes how far the model's
results are from the listeners' [paper Eqn 3, App. D]:

1. Correlate model and listener results across the experiment's
   conditions, giving r. For threshold experiments this is a Spearman
   (rank) correlation of thresholds. For experiments that report an
   average judgment it is a Pearson correlation. For the few judged by
   eye it is a Pearson correlation between cochleagrams.
2. Compute the same correlation for a dummy model that just returns the
   stimulus, as if it heard one source identical to the sound. Call it
   r_baseline.
3. Dissimilarity = (1 − r) / (1 − r_baseline), or 1 if r is not above
   r_baseline. So 0 means the model matches listeners perfectly, and 1
   means it does no better than the dummy.

The "aggregate match" is this dissimilarity averaged over the 12
experiments, with equal weight [paper App. D.13].

**The test.** The paper resampled each experiment's data points 1000
times (bootstrap), recomputed the average dissimilarity for the full model
and for the lesioned model each time, and looked at the distribution of
the difference between them [paper App. D.13]. The p-value asks whether
the lesioned model is further from listeners than the full model by more
than that resampling noise.

**Lesion "Uniform".** For each GP (f0, level, spectrum), the prior on σ
and ℓ was made uniform, instead of the shape fitted to recordings [paper
App. D.14]. So a new source was as likely to have a slowly drifting pitch
as a fast-wobbling one, anywhere within the allowed range. (The allowed
range is presumably Table A.2's bounds, such as 0.1 to 10 s for the f0
lengthscale; App. D.14 does not say [inference].) Result: the average
dissimilarity did not increase; p = 0.30, so no evidence of a difference
[paper §3.2.1.2]. The bar heights are in Fig. 9A, which I cannot read from
the text.

**Lesion "Fixed".** Every source was given the same settings: the most
probable value of each prior, for timing and for the GPs [paper App.
D.14]. So all sources had the same typical event length, the same
regularity, and the same pitch and level wobble. Result: the average
dissimilarity rose, p < 0.01, notably for grouping by frequency modulation
and for the context effects in sequential grouping [paper §3.2.1.1, Fig.
E.1].

**What the paper concludes** [paper §3.2.1.2]: the match to listeners
comes "more by the model's overall structure (e.g., events with discrete
onsets/offsets, smooth amplitude trajectories) than by the fine-tuning of
the source priors to everyday sounds". In plain terms: what matters is
*what kinds of things* the model believes in (sounds come from sources,
sources make separate events, curves within an event are smooth, different
sources can differ). The exact distribution of how smooth, fitted from
recordings, did not matter on these 12 experiments.

**What it means for this project** [inference from the above]:

- Refitting the GP priors to new corpora is unlikely to move our results,
  because a flat prior did as well as a fitted one on experiments much
  like ours (several are the same: mistuned harmonic, ABA, buildup).
- Two limits on that reading. "No evidence of a difference" over 12
  experiments of simple synthetic tones is not proof of no difference;
  natural sounds could separate the two. And the Fixed lesion fixed the
  timing prior together with the GP priors, so its effect cannot be put
  down to timing alone.
- The timing prior was never fitted, and never lesioned on its own. It is
  where measuring from sound has not been tried, and where our misses
  are (§4, G4).

### 1.3 What is set by hand now

| Setting | Value | What it does | Set by |
|---|---|---|---|
| Timing prior (normal-gamma on log rests and log durations) | μ0 −1, λ0 0.5, α0 2.5, β0 1 | How long a source's rests and events are expected to be, and how regular (§4) | The paper, by hand |
| Number of sources | Poisson, 1 per second | How many sources a scene is expected to have | The paper, by hand |
| Events per source | Geometric, p 0.5 | How many events a source is expected to make | The paper, by hand |
| GP means | Uniform, bounds by hand | The range of average f0, level | The paper, by hand |
| Likelihood SD | 10 dB | How far the cochleagram may differ from the rendered scene before a fit is penalized: the listener's internal noise | BASS's code |
| f0 floor | 30 Hz | The lowest f0 a harmonic source may have | This project (decision P13) |
| Reset after silence | 0.5 s | After this much silence, the online model forgets its current scene | This project (decision E12) |
| Rhythm memory τ_m | 2 s, proposed | How long past rests count when predicting the next | PR #119 (M6), a placeholder |
| Correlogram SD σ_r | Fitted to one listener threshold | Like the likelihood SD, for the timing likelihood | This project (decision T5) |

Some rows are beliefs about sound sources (timing prior, number of
sources, f0 floor). Others describe the listener's own noise or decision
rule (likelihood SD, σ_r, P09's decision noise, N03's criterion from
decision N10). Recordings of sound cannot be used to set the second kind,
because they describe the listener, not the sources. G1 sets them a
different way.

## 2. The rule (G1)

### G1. What may justify a change to the model

A change to the model means any edit to its structure (what kinds of
things it believes exist), its priors (the numbers in its beliefs about
sources, such as the rhythm prior's settings), or its listener settings
(internal noise, decision criterion). G1 says which reasons for such an
edit are allowed.

- **(A) Three kinds of change, each with one allowed route:**
  1. *Structure*, what the model believes exists (sources, events,
     smooth curves, a shared beat): changed only for a reason about how
     sounds are made, written before the change is tested. Where possible
     the reason is checked on recordings (G7). Example: "sources often
     repeat a pattern of rests" is a claim about sound that a corpus can
     support or not.
  2. *Priors on sources*, the numbers inside the structure: set only from
     recordings, by a procedure fixed before the numbers are seen (G5 to
     G8).
  3. *Listener parameters* (internal noise, decision criterion): set once
     from one named listener result, with every other result left out of
     the setting and used only to test it. T5 already does this for σ_r
     (set on one mistuned-harmonic threshold, tested on the other eight
     conditions), and N10 for N03's criterion (set on the birds' 0 st
     threshold, tested at 6 and 12 st). Then frozen.

  For all three: never changed because one result missed. Before each
  test, the model is frozen at a commit, and the PR states what it is
  expected to give on each of the nine reference tests of G2, before any run.
- **(B) As (A), but priors may also be fitted to listener data** when no
  recordings are available.

**Recommendation: (A).** Under (B), priors would again be adjusted until
listener results come out right, which is what this note is meant to
stop. Where no
recordings exist, a prior stays at the paper's value and the gap is
reported. Existing hand-set values stay until recordings replace them, and
are labeled as hand-set on the Methods page. None is refitted to past
results.

**What it means for us:** a result that misses is reported as a miss.
The model is changed only when a value measured from sound, or a
structural reason written before the test, calls for the change; the
result is then rerun.

## 3. The reference tests (G2, G3)

### G2. The reference tests

The **reference tests** are a small set of existing results, each with
listener data and a pass rule, that are rerun after every change to the
model, as a regression test suite is run after every change to a
program. They show at once whether a change fixed or broke something.

A **pass rule** is a yes-or-no test, written before any run, that says
whether the model reproduced the reference listeners on that
result. For example, ABA streaming passes if the log odds favor one
stream at 1 st and two streams from 6 st up, as van Noorden's listeners
heard. The rule is written before the run so that the threshold for
agreement cannot be chosen after the model's result is known. For example,
if the model's starling threshold came out at 30 ms against the birds' 14
ms, it would be tempting to then call a factor of 2.5 acceptable; with the
rule fixed in advance at a factor of 2, it is a miss.

- **(A) Nine results already in the repository**, spread over unrelated
  effects, each with its reference data and a pass rule written now:

| # | Result (page) | Reference data | Pass rule | Today |
|---|---|---|---|---|
| 1 | Mistuned harmonic, 9 conditions: how far a harmonic must be mistuned before it is heard as a separate tone ([A08](../../results/A08-ten-seeds.md)) | Moore, Glasberg & Peters (1986), as shown in paper Fig. 7D: about 1–5% of f0 | Thresholds in the same rank order as listeners' (Spearman correlation, as the paper uses), and the 100 Hz, harmonic 1 threshold within 2x of listeners' | Rank order near the paper's model; **100 Hz harmonic 1 at 25% against about 1–5%: miss** |
| 2 | ABA streaming: one stream or two by tone gap and rate ([C02](../../results/C02-aba-streaming.md)) | van Noorden (1975), as shown in paper Fig. 8D | Log odds negative (one stream) at 1 st, positive (two) from 6 st. 3 st not scored: listeners are near the boundary there | Pass |
| 3 | Buildup: two streams become more likely as an ABA sequence goes on ([O01](../../results/O01-online-buildup.md)) | Listeners in paper Fig. 8F | Log odds rise over the first seconds at 4 and 8 st | Pass |
| 4 | Reset: after a silence, buildup starts again ([O03](../../results/O03-order-effects.md)) | Cusack et al. (2004), Exp. 3; Beauvois & Meddis (1997) | After 1 s of silence, the log odds start again from where a fresh sequence starts | Pass only with E12's reset rule; without it, miss |
| 5 | Identical tones (ABA at 0 st) stay one stream | Common sense, and Bendixen et al. (2010) [abstract]: a regular rhythm does not by itself split a sequence | Log odds negative at 60 triplets (about 19 s) | **Projected miss**: the timing prior alone gives +228 for two streams at 60 triplets, and the full model is projected to flip to two streams after about 30 s (PR #119 §2, an estimate) |
| 6 | Shepard pairs: is the step between two Shepard tones heard as up or down ([P12](../../results/P12-shepard-seeds.md)) | Shepard (1964), Group I listeners | P(up) at 5 steps within 0.1 of listeners' 0.53, and at most half of the 90 pairs with P(up) exactly 0 or 1 | P(up) 0.40–0.43, and **too certain (most pairs 0 or 1): miss** |
| 7 | Two simultaneous notes ([B04](../../results/B04-two-notes-seeds.md)) | No graded listener data; common sense | Two notes for the fifth and the tritones starting together; one for the octave | Pass (a sanity check, not a listener comparison) |
| 8 | One Shepard tone alone ([P01](../../results/P01-shepard-one-tone.md)) | Shepard (1964) §I: heard as one tone | One harmonic source preferred over separate whistles | **Miss**: whistles win at 7 of 10 tones |
| 9 | Starlings' time-shift task ([N03](../../results/N03-starling-task.md)) | Itatani & Klump (2014), Fig. 1B: delay thresholds about 11, 14, 16 ms at 0, 6, 12 st | 6 st threshold within 2x of 14 ms, with the criterion set at 0 st (N10) | **46 ms: miss** |

  Results that are not reference tests are kept as they are. Each page stays in
  `results/`, with the commit of the model it was run with. They are
  simply not rerun automatically after every change to the model; one is
  rerun when someone wants to know how a change affects it.

  Left out: R01 and R02 (source and room). They use a different model and
  are compared with the true reverberation time, not with listeners.
- **(B) Every results page.** More coverage, but several pages are steps
  toward a later one (A01 to A04 build up to A05), and each page adds
  rerun cost.

**Recommendation: (A).** A result is added to the set only with its pass
rule and the model's expected outcome written before it is run.

### G3. How a change is judged

- **(A) The table above, rerun:** pass or miss on each of the nine reference tests, with
  the numbers. A change is kept only if no pass becomes a miss. If a
  change turns one miss into a pass but one pass into a miss, it is not
  kept.
- **(B) One average score**: the paper's dissimilarity (§1.2) averaged
  over the nine.

**Recommendation: (A).** An average needs weights, which is another free
choice, and a single number does not show which results changed. The paper's average can be shown
beside the table.

Rerun cost is not known yet. The first full rerun records the PC hours for
each result. Results 5 and 9 have closed forms and can be checked in
seconds for any timing prior [measured: PR #119 §2 and §4].

## 4. The timing prior pilot (G4 to G9)

### 4.1 The timing prior, in plain terms

Each source in the model has two hidden numbers for its rests (and,
separately, two for its event durations) [paper App. A.2, Eqns A.9 to
A.10]:

- a **typical rest**, on a log scale (μ): whether the source's events come
  quickly or slowly;
- a **regularity** (λ, the inverse of the spread of log rests): whether
  every rest is about the same, as in a metronome, or they vary, as in
  speech.

Each rest is drawn around the source's typical value with that spread.
The prior over the two numbers is a normal-gamma with four settings:

- μ0 = −1: across sources, the typical rest is centered on e^−1 = 0.37 s.
- α0 = 2.5, β0 = 1: how regular sources are expected to be, and how
  variable that is across sources.
- λ0 = 0.5: how widely typical rests spread around 0.37 s. In this prior
  that spread also shrinks as regularity grows, so a source with very
  regular short rests (such as 40 ms, far from 0.37 s) is judged less
  likely than its regularity alone would say. PR #119 (M3) calls this
  "the mean coupled to the precision".

Three things follow from this prior, all relevant to the misses
[measured: PR #119 §1 and §2]:

- Only the set of rests counts, not their order. A source whose rests go
  40, 40, 120, 40, 40, 120 ms (a gallop) is scored as irregular, however
  long it repeats.
- All past rests count forever. A long, perfectly regular sequence makes
  the model ever more certain about that source.
- The two together push ABA toward two streams with time even at 0 st,
  where the A and B tones are identical (result 5): two metronomes become
  very certain; one galloping source never does.

### G4. Which prior first

- **(A) The timing prior.** The paper never fitted it (§1.1). It is the
  cause of three misses or near-misses: the reset (result 4, found as the
  cause by decision E8), identical tones (result 5) and the starlings
  (result 9) [measured: N03 page; PR #119 §2].
- **(B) The GP priors**, refitted to our own corpora. The paper's
  Uniform lesion suggests this would change little (§1.2).
- **(C) The number of sources** (the Poisson rate).

**Recommendation: (A).**

### G5. How to find events in a recording

To measure rests, a recording must be cut into events: where each starts
and stops. This must happen for one source at a time, since rests belong
to a source.

- **(A) Each corpus's own labels**: note times for music, syllables for
  birdsong, syllables or words for speech. But each corpus then defines an
  event its own way (is a speech event a syllable or a word?), a free
  choice per corpus that can shift the statistics.
- **(B) One detector for every corpus**: on a recording of one source,
  mark an onset when the level rises above a threshold and an offset when
  it falls below, with a minimum gap. Its two or three settings are fixed
  once, before any rest statistic is looked at. Labels, where a corpus has
  them, are only used to check the detector.
- **(C) The model itself**: run the scene model on each recording and
  take the events it infers. Closest to what a listener does (nobody
  gives a listener labels), but slow, and circular until checked.

**Recommendation: (B) for the pilot**, checked against (A) where labels
exist, and (C) later (G9).

**What a result means:** if (B) and (A) give similar rest distributions on
the corpora that have labels, the detector can be trusted on corpora that
do not.

### G6. Which recordings

One open corpus of single sources per kind. Licenses from the providers'
pages where marked; the rest to check before any download.

| Kind | Candidate | License | Why |
|---|---|---|---|
| Speech | LibriSpeech, a subset (one talker per file) | CC BY 4.0 [from memory: OpenSLR]. Word and phone timings made with the Montreal Forced Aligner exist (Zenodo 2619474; one mirror states CC BY 4.0) | Read speech, with timings to check the detector. Conversation would differ; noted, not in the pilot |
| Music | URMP: each instrument recorded separately, with note times. The paper used it | **Not found.** The site asks for a registration form and a citation [license page] | One instrument per file is one source. If its terms do not allow publishing numbers derived from it, MAESTRO instead (piano, with aligned note times, CC BY-NC-SA 4.0 [from memory]) |
| Everyday sounds | FSD50K clips with one label each: footsteps, knocking, dripping, hammering | Per clip CC0, CC BY or CC BY-NC [from memory] | Everyday sources with a rhythm |
| Birdsong | xeno-canto, one species at a time, focal recordings (2184 *Sturnus* recordings listed [xeno-canto genus page]) | Per recording, mostly CC BY-NC-SA [from memory] | Also the starling corpus (G10) |

Rules, as for BASS's code (license check, 2026-10-16): no audio is
committed. The repository holds a list of recordings (IDs, URLs, the
license of each), the scripts, and the numbers derived from them. Prefer
CC0 and CC BY. For non-commercial (NC) corpora, only derived numbers are
published, and the list says so. Whether numbers derived from NC
recordings may sit in an MIT-licensed repository is for Cho to decide
[inference: they describe the recordings and are not copies of them; not
legal advice].

### G7. How to fit the timing prior, and test its form

The fit and the test both use the same quantity: **how probable the prior
makes the rests actually observed.** For one source, multiply together
the probability the prior gives each rest, averaged over the source's
unknown typical rest and regularity. This is the marginal likelihood. Its
log, divided by the number of rests, is the average log probability per
rest. Higher means the prior predicts real rests better.

- **(A) Fit on one half, test on the other.** Split each corpus into two
  halves by recording (and by talker or bird, so that no talker is in
  both).
  - *Fit:* on the first half, choose each candidate form's settings (μ0,
    the spreads, α0, β0, and τ_m where the form has one) to make the
    observed rests most probable. This is how the paper fitted its GP
    priors [paper App. A].
  - *Test:* on the second half, compute the average log probability per
    rest under each fitted form. The form with the higher value predicts
    unseen natural rests better. A bootstrap over recordings gives the
    uncertainty of each setting and of each difference between forms.
  - *Candidate forms*, from PR #119:
    - order ignored (now) against a repeating pattern of up to 3 rest
      lengths (M2), which would let a gallop count as regular;
    - typical rest tied to regularity (now) against independent of it
      (M3);
    - all past rests counting forever (now) against old rests fading
      with time constant τ_m (M4): a rest τ_m seconds old counts e^−1 =
      0.37 as much as the latest one.
- **(B) Averages only:** take the mean and spread of log rests in each
  corpus and set the prior from them, with no test of which form fits.

**Recommendation: (A).** It turns PR #119's structural ideas into claims
about natural sound that the recordings can support or reject, instead of
choosing them by how they change our own results.

**What a result means for us:**

- If the repeating-pattern form predicts held-out rests better than
  order-ignored, sources in nature do repeat rest patterns, which is the
  structural reason G1 asks for.
- τ_m is then a property of sound: how long a natural source's rhythm
  stays predictable. Listeners' own averaging window can be compared
  with it but is not used to set it. McWalter & McDermott (2018)
  [abstract] found listeners average texture statistics over several
  seconds, and longer for more variable textures.
- The fitted forms go into the closed-form checks of results 5 and 9.

**What the corpora may show** [abstract-level sources; the expectations
are my inference from them]: speech level fluctuates fastest near 5 Hz and
Western music near 2 Hz, with speech similar across 9 languages (Ding et
al., 2017), so typical rests should differ between speech and music.
Rhythms in music and in nightingale song cluster at small integer ratios
(1:1, 1:2), but not in zebra finch song (Roeske et al., 2020), so the
repeating-pattern form may fit music and some birdsong better than speech.
Listeners' own rhythm priors peak at integer ratios and differ between US
listeners and the Tsimane in a way that matches each group's music (Jacoby
& McDermott, 2017), which is direct evidence that this prior is learned
from what one hears.

### G8. The sampling problem

No one has the full set of sounds a listener hears in a lifetime, and the
listener's brain also learned from a limited, biased sample. So no corpus
can be shown to be the correct one. What can be checked is whether the
model's predictions change when the corpus changes.

- **(A) Fit each corpus separately**, and also a pool with equal weight
  per corpus. Run the closed-form checks (results 5 and 9) with each
  fitted prior. A prediction counts only if it comes out the same (same
  pass or miss, same sign of log odds) with all four. If it differs
  between corpora, the result depends on what the listener has heard.
  That is then a prediction for listeners with different histories:
  musicians, speakers of tonal languages, other species.
- **(B) One pooled corpus** treated as "natural sound".

**Recommendation: (A).** A pool has to weight its corpora somehow, and
that weighting is another free choice. With (A), each corpus's result is
reported, so the reader can see whether the weighting matters.

### G9. Whose sound exposure

Cho first raised long recordings at one place over weeks to a year, then
pointed out the catch (2026-12-03): no animal sits at one point round the
clock. What it hears is the place's sound filtered by its behavior: where
it goes, when it is active, how close it gets to each source, and its own
calls and its group's. Each kind of recording available misses part of
this, in a different way:

| Kind | Example | Access and license | What it gets wrong |
|---|---|---|---|
| Fixed site | Australian Acoustic Observatory (A2O): continuous recordings at fixed sites across Australia, in two-hour files | CC BY 4.0 [license page] | No behavior: every hour and every distance weighted alike. The habitat, not the listener |
| | MBARI Pacific Ocean Sound (AWS Open Data): continuous hydrophone, Monterey Bay | CC BY 4.0 [license page] | The same; a marine habitat |
| Worn by a human | HomeBank: daylong recordings worn by children, mostly on LENA recorders | Raw audio for members of its consortium only; a redacted set is public [HomeBank site; VanDam et al., 2016, abstract] | Mostly children at home; restricted |
| | Ego4D: head-worn video, part with audio | Ego4D license agreement, by application [secondary pages; agreement not read] | Chosen activities; not daylong |
| Worn by a bird | Microphone backpacks of 0.75 g on small songbirds (Gill et al., 2016, *Methods Ecol. Evol.*, zebra finches) and on free-living jackdaws (Stowell, Benetos & Gill, arXiv 1612.05489) [abstract] | Some data on Dryad; licenses not checked | Dominated by the wearer's own calls and body sounds; few species; none on starlings found |
| Curated clips | G6's corpora | G6 | Chosen by people for being clean single sources |

All the fixed-site and worn recordings are mixtures: nothing says which
sound came from which source.

- **(A) Use them in the pilot**, with a detector or a source separator.
- **(B) A second stage.** The model infers the scenes in these recordings
  (G5 (C)), the timing prior is refitted from the inferred events, and
  the two steps repeat until the prior stops changing. (This is called
  empirical Bayes; it is how a listener who only ever hears mixtures could
  learn.) Run it on (i) a fixed site, (ii) the same site reweighted by
  the animal's behavior, with weights for activity hours and for distance
  to sources taken in advance from published behavior of the species,
  and (iii) worn recordings where they exist. As in G8, a prediction
  counts only if it comes out the same on all three. Where it does not,
  the animal's behavior changes the prediction, and the result is
  reported as depending on it.

**Recommendation: (B).** A fixed site records the sounds present at one
place; an animal hears only the part of them its movements and activity
expose it to. Starlings are introduced and widespread in
south-east Australia [from memory], so A2O sites there are candidates for
a starling's habitat. Which sites record starlings is still to be checked,
and I found no recordings from starling-worn microphones.

## 5. What happens to current work (G10)

### G10. Current work

- **Timing likelihood (T1 to T7):** no change. The held-out runs
  (`queue_step3.ps1`, sent 2026-12-02) go on. σ_r is a listener parameter
  set on one threshold with the others left out, which G1 (A) allows.
- **Rhythm prior (PR #119, M1 to M8):** on hold, left open. Its forms M2
  to M4 become G7's candidates. M6's τ_m comes from G7, not from listener
  data. M1's four checks become results 4, 5 and 9 and G7's held-out
  test. Its tool scores any fitted prior in closed form.
- **Starlings:** N03's miss stays recorded as it is. The next step is the
  same model with the timing prior fitted to starling song (xeno-canto,
  then A2O), not more modeling of the birds' task.
  **Expected outcome, written now: still a miss.** The reason, from PR
  #119 §4: in the birds' task the B tone comes late by a few ms. Heard as
  one stream, B's rest before it is 40 ms, so a 14 ms delay changes that
  rest by about a third (log(54/40) = 0.30). Heard as two streams, B's
  rest is 280 ms, and the same delay changes it by 5% (log(294/280) =
  0.049), about 6 times less. Any timing prior that judges each source's
  rests on their own therefore needs a delay several times longer once
  the tones form two streams. The birds' threshold rises only 1.2-fold
  from 0 to 6 st. A prior fitted to starling song changes the numbers but
  not this ratio [inference]. If the corpora show that sources in a scene
  share a beat (likely in music, unknown in a dawn chorus), that is the
  structural reason G1 asks for to try timing judged across sources (PR
  #119's M2 (D)).
- **Other hand-set values** (likelihood SD, number of sources, reset
  rule): not touched by this pilot. Each is a later candidate under G1.

## 6. What "the model" is (G12)

There is one code base. Changes to it have gone two ways
([methods.md](../methods.md)): some were made the default, so every later
run has them (BASS's FFT cochleagram from A02, the 30 Hz f0 floor since
2026-11-06); others are options, off by default, switched on only for the
experiments that used them (sparse spectra, the threshold of hearing, the
correlogram term). Each results page says which options it used. So
"the model" has not been one fixed thing across the results pages.

### G12. What "the model" is

- **(A) The default configuration, with a register of its parts.** "The
  model" is the default configuration at a named commit. The reference
  tests (G2) are run on it, with no options on. A test that passes only
  with an option on (O03, with the reset rule) is reported as a miss for
  the model and a pass for that option. An option becomes part of the
  default only by G1's route, after which all nine reference tests are
  rerun with it.

  One table (below; moved to `methods.md` once accepted) lists every
  part of the model and every option, with:
  - **Origin:** *BASS* (in the paper or BASS's code) or *added* (ours).
    An added part stays marked *added* after it becomes default, so the
    model can always be read as BASS plus a listed set of additions (Cho,
    2026-12-04).
  - **Kind:** *sound* (a claim about how sounds are made, which
    recordings could check), *listener* (a claim about the ear or the
    decision, from physiology or psychophysics), *search* (how the answer
    is found or approximated; it should not change what the model
    believes), or *implementation* (a difference in how BASS's model is
    coded).
  - **Reason and when written:** the stated reason, and whether it was
    written before or after a result it was meant to fix had missed.
  - **Status:** default, option, or proposed.
- **(B) Each experiment's own configuration**, as now.

**Recommendation: (A).** Under (B), each result is from a different
model, and no single model is being tested.

**Draft register.** From `methods.md` and the design documents. "Before"
or "after" a miss is my reading of each design document's history; Cho
should check it.

| Part | Origin | Kind | Reason, and when written | Status |
|---|---|---|---|---|
| Sources, events, GP trajectories, harmonic and whistle types, timing prior, Poisson number of sources, likelihood SD 10 dB | BASS | sound and listener | The paper's model | Default |
| FFT cochleagram and its uncalibrated channel gain | BASS (code) | implementation | Each moved our thresholds toward the paper's (A02, A04); not a claim about the ear (methods.md §1.7) | Default |
| Number of sources scored per the paper, not BASS's code | BASS (paper) | implementation | Follow the paper where it and the code differ | Default |
| Noise sources not implemented | BASS, missing | implementation | Not needed for the stimuli so far (design C5) | Default |
| Smooth onset and offset gates instead of sigmoid ramps | added | implementation | So timing can be fitted by gradient | Default |
| GP kernel σ and ℓ fixed at Table A.2's medians | added (a simplification of BASS) | implementation | Cost; BASS infers them | Default |
| GP kernel σ and ℓ inferred (`infer_kernel`) | BASS | sound | The paper's own model (C01, C02) | Option |
| Number of harmonics K set per experiment | added | implementation | Cost | Default |
| f0 floor 30 Hz instead of 87.5 Hz | added | listener (near the lower limit of pitch) | After P01's miss (one Shepard tone); P13 found no change elsewhere | Default since 2026-11-06 |
| Evidence by Laplace and by a variational fit from the posterior mode | added | search | The paper's variational fits are from its proposals; A07 found the same thresholds | Default |
| Search over structures from a hand-built detector | added | search | No trained proposal network (design C9, C10) | Default where search is used |
| Several f0 starts | added | search | After C03's fifth came out as a note and a whistle | Option |
| Online inference, window by window | added | listener (sound heard as it arrives) | Before any miss (design O1 to O10, 2026-10-13) | Default for online runs |
| Summarizing the past (S4) | added | search | Speed; checked to move odds by 0.07 or less | Default for online runs |
| Leaky decision, τ_D 2.5 s (O10) | added | listener (memory fades) | Before any miss (2026-10-14) | Reported beside the full sum |
| Reset after 0.5 s of silence (E12), applied in O03's analysis | added | sound (a source has usually ended after 0.5 s of quiet) | After O03's miss | Analysis rule, not in the model code |
| Sparse harmonic spectra | added | sound (harmonics can be missing) | After P01's miss | Option, off (decision P13) |
| Threshold of hearing | added | listener | After P09's miss | Option, off (decision P13) |
| Spectral dominance | added | listener | After P09's miss | Option, off (decision P13) |
| Correlogram term in the likelihood | added | listener (the ear keeps periodicity) | Planned 2026-10-18 for a physiological reason; also aimed at misses (100 Hz harmonic 1, P06) | Option |
| Rhythm prior: periodic, independent mean, fading memory (PR #119) | added | sound | After O03's and N03's misses | Proposed, on hold (G10) |

Rows marked "after a miss" are candidates under G1 even where they are
already the default (the 30 Hz floor): their reason was written after
the result they changed, so they have not yet been tested by the route
G1 asks for.

## 7. Order of work (G11)

1. Cho accepts or changes G1 to G12. The nine reference tests (§3) are frozen at
   that commit, with the "Today" column checked against their pages.
2. Lists of recordings, with each license read on the provider's page.
   Downloads go to Cho's PC and are not committed.
3. The event detector (G5 (B)), its settings fixed, checked against
   LibriSpeech's word and phone timings and URMP's or MAESTRO's note
   times.
4. Fits and held-out comparison of forms (G7), per corpus, with
   bootstraps. A results page, its ID to be assigned.
5. Closed-form checks of results 5 and 9 with each corpus's prior,
   expected outcomes written first.
6. Code: the fitted prior as an option, off by default (as PR #119's M7
   (B)); then reruns of results 2, 3 and 4 on the PC, expected outcomes
   written first.
7. The starling corpus, then G9's second stage.

## 8. Literature read for this note

- Cusimano, Hewitt & McDermott (2024): the sections listed at the top, in
  full.
- Młynarski & McDermott (2019), *PNAS* 116(50):25355 [abstract]. They
  learned local spectro-temporal features from natural sounds, measured
  which features occur together, and derived grouping cues from that:
  some known (harmonicity, common onset) and some new. Listeners relied on
  each cue in proportion to how informative it is in natural sound.
- McDermott & Simoncelli (2011), *Neuron* 71(5):926: implemented in
  sonore (`sonore.texture`); not reread for this note.
- McWalter & McDermott (2018), *Current Biology* 28(9):1405 [abstract].
- Jacoby & McDermott (2017), *Current Biology* 27(3):359 [abstract].
- Ding et al. (2017), *Neurosci. Biobehav. Rev.* 81:181 [abstract].
- Roeske, Tchernichovski, Poeppel & Jacoby (2020), *Current Biology*
  30(18):3544 [abstract].
- Bendixen et al. (2010), JASA 128(6):3658 [abstract, via PR #119].

sonore already measures several statistics of this kind: texture
statistics, modulation spectra (after Singh & Theunissen, 2003), room
statistics (after Traer & McDermott, 2016), and random spectrograms (after
McDermott, Wrobleski & Oxenham, 2011). It has nothing on event timing.

## 9. Cho's answers

- 2026-12-04: G1, G2 and G3 accepted as recommended (option (A) each).

## 10. Questions for Cho

1. G4 to G12 as recommended, or changes?
2. G12's register: is each "before" or "after" a miss right?
3. The pass rules in §3: is each the right bar? They are fixed once
   accepted.
4. Non-commercial corpora (MAESTRO, much of xeno-canto): publish numbers
   derived from them, or keep to CC0 and CC BY only?

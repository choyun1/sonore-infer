# Priors from natural sound statistics — design

Status: **proposed, not accepted.** Written 2026-12-03 at Cho's request,
after the project chat of that day: the model's priors have been chosen by
hand and changed after misses (the timing likelihood, then the rhythm prior
of PR #119), which is model engineering, not a test. Decisions are
numbered G1 to G11 (G for grounding). AI-assisted (Claude); code as of
`9d2dcc5`. Design only: nothing here is built or run.

**How numbers and sources are marked.**

- **[paper §x]**: Cusimano, Hewitt & McDermott (2024), *Listening with
  generative models*, Cognition 253, 105874. For this note I read in full
  §2.6, §3.2.1, §4.3.4, §4.3.6, App. A.2 (temporal priors) and App. A's
  section on fitting source priors to natural sounds.
- **[abstract]**: read only the abstract or a summary of it, not the
  full text.
- **[measured]**: from a script or results page in this repository.
- **[licence page]**: the licence as stated on the data provider's own
  page or registry entry, seen on 2026-12-03 through a web search summary;
  to be checked on the page itself before any download.
- **[from memory]**: not checked for this note; to be checked before it is
  relied on.
- **[inference]**: mine, with its basis next to it.

## Decisions at a glance

| Decision | Recommendation |
|---|---|
| G1. When the model may change | (A) Only for a stated structural reason, or a value measured from sound corpora by a fixed procedure; observer parameters calibrated once on a named datum; never to rescue one result; predictions written before each test |
| G2. The benchmark set | (A) Nine items from existing results (§3), each with its listener or animal reference and a pass criterion stated now, known misses included |
| G3. How a change is judged | (A) On all nine items, reported as a table of pass or miss with the numbers; no single weighted score |
| G4. Which prior first | (A) Event timing (rests and durations): the one prior the paper set by hand that drives our misses |
| G5. What counts as an event in a corpus | (B) One fixed onset and offset detector on recordings of one source, the same for every corpus; corpus annotations only as a check |
| G6. Corpora for the pilot | (A) Four kinds (speech, music, environmental, birdsong), one open corpus each, licences recorded; no audio committed |
| G7. Fitting and testing the form | (A) Fit each candidate form by marginal likelihood on half of each corpus and compare forms on the other half; PR #119's M2 to M4 become hypotheses tested this way |
| G8. The sampling problem | (A) Report every corpus separately; a prediction counts only if it holds for all four; a difference between corpora is a prediction about experience |
| G9. Whose exposure | (B) A second stage: fixed-site archives as the habitat, resampled by behaviour, and worn recordings where they exist; all unlabelled, so the model's own inference finds the events; robustness across the three is the test |
| G10. Current work | Timing likelihood runs go on unchanged; PR #119 stays on hold; the starlings' next step is a starling corpus; N03's miss stays recorded as it is |
| G11. Order of work | Accept this note; freeze the benchmark; corpora and event detector; fits; closed-form checks; then reruns |

## 1. The principle, and what is hand-set now

The model rests on one assumption: hearing infers the sources most likely
to have made a sound, under a generative model of how sources make sound
[paper §1]. The paper's position is that the model's structure stands in
for "ecological adaptation to natural scene statistics" (citing Młynarski &
McDermott, 2019) and that sequence and spectral priors "could be learned
from data" [paper §4.3.4]. This note takes that literally: the model's
beliefs about sources should be measured from sound, not set to make an
experiment come out.

The paper already did this for part of the model. Its Gaussian-process
priors (the spread and lengthscale of f0, amplitude and spectrum
trajectories) were fitted by variational inference to about one minute of
two-second clips: speech (PTDB-TUG), music (URMP), birdsong (SynthBirdsDB)
and McDermott & Simoncelli's textures, conditioning on annotated onsets,
offsets and f0 [paper App. A, "Gaussian process source priors"]. Two of
its lesions bear on this note [paper §3.2.1]:

- **Uniform instead of fitted** GP priors did not change the aggregate
  match to listeners (p = 0.30). The paper reads this as structure (events
  with onsets and offsets, smooth trajectories) mattering more than the
  fitted shapes.
- **Fixed source parameters** (every source the same) made the match
  worse (p < 0.01), including the context effects in sequential grouping.

So a fitted prior may change little where the structure already does the
work. That is a reason to start where it does not, which is timing.

What is set by hand now [paper Table A.1; results/README.md; design
documents]:

| Parameter | Value | Set by |
|---|---|---|
| Event timing: normal-gamma on each source's log rests and log durations | μ0 −1, λ0 0.5, α0 2.5, β0 1 | the paper, by hand; never fitted to sound |
| Number of sources | Poisson, 1 per second | the paper, by hand |
| Events per source | Geometric, p 0.5 | the paper, by hand |
| GP means | uniform, bounds by hand | the paper |
| Likelihood SD | 10 dB | BASS's code |
| f0 floor | 30 Hz | this project (decision P13, 2026-11-06) |
| Reset after silence | 0.5 s | this project (decision E12) |
| Rhythm prior memory | 2 s (proposed, PR #119 M6) | this project, a placeholder |
| Correlogram term's SD σ_r | fitted to one listener threshold | this project (decision T5) |

Not every row is a belief about the world. The likelihood SD, σ_r, the
decision noise of P09 and N03's criterion (decision N10) describe the
listener's noise or decision, not sound sources, and no corpus can supply
them. G1 treats them as their own class.

## 2. The rule (G1)

### G1. When the model may change

- **(A) Three classes, each with its own route:**
  1. *Structure* (what a source, an event or a scene is): changed only for
     a reason stated in terms of how sounds are made, before the change is
     tested, and preferably checked against corpora (G7).
  2. *Priors on sources* (beliefs about the world): set only from
     corpus statistics by a procedure fixed in advance (G5 to G8).
  3. *Observer parameters* (noise, criterion): calibrated once on one
     named datum, with every other item held out (as T5 and N10 already
     do), then frozen.

  In every class: never changed because one result missed. Before each
  test the model is frozen at a commit, and the expected result on every
  benchmark item (G2) is written in the PR before any run.
- **(B) As (A), but priors may also be fitted to listener data** when no
  corpus is available.

**Recommendation: (A).** (B) is how the project drifted. Where no corpus
exists, the prior stays at the paper's value and the gap is reported.

Existing hand-set values stay until a corpus replaces them, labelled as
hand-set on the Methods page. None is refitted to past results.

## 3. The benchmark set (G2, G3)

### G2. The benchmark set

- **(A) Nine items**, from results already in the repository, spread over
  unrelated phenomena, with the reference and a pass criterion fixed now:

| # | Item (results) | Reference | Pass criterion | Now |
|---|---|---|---|---|
| 1 | Mistuned harmonic, 9 conditions ([A08](../../results/A08-ten-seeds.md)) | Moore, Glasberg & Peters (1986), via paper Fig. 7D: about 1–5% of f0 | Thresholds rank like listeners' across f0 (Spearman, as the paper does), and 100 Hz harmonic 1 within 2x of listeners | Ranks near the paper's; **100/1 at 25%: miss** |
| 2 | ABA streaming map ([C02](../../results/C02-aba-streaming.md)) | van Noorden (1975) via paper Fig. 8D | One stream at 1 st, two from 6 st (3 st not scored: listeners are near the boundary) | Pass |
| 3 | Buildup of streaming ([O01](../../results/O01-online-buildup.md)) | Paper Fig. 8F listeners | Log odds rise over the first seconds at 4 and 8 st | Pass |
| 4 | Reset after silence ([O03](../../results/O03-order-effects.md)) | Cusack et al. (2004) Exp. 3; Beauvois & Meddis (1997) | After 1 s of silence, buildup restarts | Pass only with the E12 reset rule; without it, miss |
| 5 | Identical tones stay one stream | Sense, and Bendixen et al. (2010) [abstract]: regularity does not by itself segregate | 0-semitone ABA one stream at 60 triplets | Rhythm prior alone +228 at 60 triplets (PR #119 §2): **projected miss** after about 30 s [estimate in PR #119] |
| 6 | Shepard pairs ([P12](../../results/P12-shepard-seeds.md)) | Shepard (1964) Group I | P(up) at 5 steps within 0.1 of 0.53, and no more than half the pairs at P(up) 0 or 1 | 0.40–0.43, and **overconfident: miss** |
| 7 | Two simultaneous notes ([B04](../../results/B04-two-notes-seeds.md)) | None graded; sense | Fifth and tritones two notes at 0 ms; octave one | Pass (a sense check, not a listener comparison) |
| 8 | One Shepard tone ([P01](../../results/P01-shepard-one-tone.md)) | Shepard (1964) §I: one tone | One harmonic source preferred | **Miss** with default options (whistles win at 7 of 10) |
| 9 | Starlings' time shift ([N03](../../results/N03-starling-task.md)) | Itatani & Klump (2014) Fig. 1B: about 11, 14, 16 ms | 6 st within 2x of 14 ms, with the criterion from 0 st (N10) | **46 ms: miss** |

  R01 and R02 (source and room) use a different model and compare with
  the true RT60, not listeners; they are left out.
- **(B) Every results page.** More coverage, but several pages are steps
  toward another page (A01 to A04), and the cost of a full rerun grows
  with each.

**Recommendation: (A).** Items are added only with their criterion and the
model's predicted result written before the run.

### G3. How a change is judged

- **(A) The table above, rerun:** pass or miss per item, with the number.
  A change is kept if it turns no pass into a miss; a gain on one item does
  not pay for a loss on another.
- **(B) One aggregate score**, the paper's dissimilarity averaged over
  items [paper §2.5, Eqn 3].

**Recommendation: (A).** An aggregate needs weights, another free choice,
and hides which item moved. The paper's score can be reported beside it.

Cost is not known yet: the first full rerun records the PC hours for each
item. Items 5 and 9 have closed forms (PR #119's tool) and can be checked
in seconds for any rhythm prior [measured: PR #119 §2 and §4].

## 4. The rhythm prior pilot (G4 to G9)

### G4. Which prior first

- **(A) Event timing:** the normal-gamma on log rests and log durations.
  The paper never fitted it (§1), and it decides items 4, 5 and 9: it is
  the cause in O03 (decision E8) and sets N03 [measured: N03 page; PR #119
  §2].
- **(B) The GP priors**, refitted to our own corpora. The paper found
  fitted against uniform made no difference to its aggregate (§1).
- **(C) The number of sources** (Poisson rate).

**Recommendation: (A).**

### G5. What counts as an event in a corpus

The model's event is a stretch of sound from one source between an onset
and an offset; the rest is the silence before the next onset [paper
Eqns A.9–A.12]. A corpus has to be cut into such events.

- **(A) Each corpus's own annotations**: notes for music, syllables for
  birdsong, syllables or words for speech. Each corpus then brings its own
  unit, a free choice per corpus.
- **(B) One detector for every corpus**: onsets and offsets from the
  cochleagram envelope of a single-source recording, with its threshold
  and minimum gap fixed once, before any statistic is seen.
  Annotations, where they exist, only check it.
- **(C) The model's own inference**: run the scene model on each
  recording and read the events it infers. The most faithful (a listener
  never gets labels), but costly, and circular until checked.

**Recommendation: (B) for the pilot**, checked against (A) where a corpus
has annotations, and (C) as the second stage (G9).

### G6. Corpora for the pilot

One open corpus of single sources per kind. Licences from the providers'
pages where marked; the rest to check before download.

| Kind | Candidate | Licence | Why |
|---|---|---|---|
| Speech | LibriSpeech, a subset (one talker per file) | CC BY 4.0 [from memory: OpenSLR]; MFA word and phone alignments exist (Zenodo 2619474; a mirror states CC BY 4.0) | Read speech; alignments check the detector. Conversational speech would differ; noted, not in the pilot |
| Music | URMP (one instrument per stem, note annotations), used by the paper | **Not found**: the site asks for a registration form and a citation [licence page] | Separate stems give one source per file. If its terms do not allow derived statistics to be published, MAESTRO (piano, aligned MIDI, CC BY-NC-SA 4.0 [from memory]) instead |
| Environmental | Single-label clips from FSD50K (footsteps, knocking, dripping, hammering) | Per clip CC0, CC BY or CC BY-NC [from memory] | Rhythmic everyday sources |
| Birdsong | xeno-canto, one species at a time, focal recordings (2184 *Sturnus* recordings listed [xeno-canto genus page]) | Per recording, mostly CC BY-NC-SA [from memory] | Also the starling corpus (G10) |

Rules, as for BASS's code (licence check, 2026-10-16): no audio is
committed. The repository holds a manifest (recording IDs, URLs, licence
of each), the scripts, and the derived statistics. Prefer CC0 and CC BY;
where a corpus is non-commercial, only derived numbers are published, and
the manifest says so. Whether summary statistics of NC recordings may sit
in an MIT repository is for Cho to decide [inference: they are numbers
about the recordings, not copies of them; not legal advice].

### G7. Fitting and testing the form

- **(A) Marginal likelihood, held out.** Split each corpus by recording
  (and talker or bird) into halves. On the first, fit each candidate
  timing prior's hyperparameters by maximizing the marginal likelihood of
  its event sequences, as the paper fitted its GP priors [paper App. A].
  On the second, compare forms by log likelihood per rest. The candidates
  are PR #119's:
  - exchangeable (now) against periodic with up to 3 positions (M2);
  - mean coupled to the precision (now) against independent (M3);
  - unlimited memory against discounted with time constant τ_m (M4).

  Each fit gives μ0, the spreads, α0, β0 and τ_m with intervals from a
  bootstrap over recordings.
- **(B) Moments only:** take the mean and spread of log rests per corpus
  and set the normal-gamma from them, with no test of form.

**Recommendation: (A).** It makes PR #119's structural choices testable on
sound instead of on our own results. τ_m then means how long a natural
source's rhythm stays predictable, a property of sources. Listeners' own
integration window, several seconds for texture statistics and longer for
variable textures (McWalter & McDermott, 2018 [abstract]), becomes a
check, not a fit.

What corpora are expected to show [abstract-level sources]: speech
envelopes peak near 5 Hz and Western music near 2 Hz, with speech
consistent across 9 languages (Ding et al., 2017); rhythms in music and
in nightingale song cluster at small integer ratios, but not in zebra
finches (Roeske et al., 2020); listeners' rhythm priors peak at integer
ratios and differ between US listeners and the Tsimane, matching their
music (Jacoby & McDermott, 2017). So μ0 is likely to differ between corpora
and periodic forms to fit music and some birdsong better than speech
[inference from these abstracts].

### G8. The sampling problem

No one has the distribution of sounds over a lifetime, the listener
included: a brain also learns from a finite, biased sample.

- **(A) Robust statistics, sensitivity as a test, differences as
  predictions.** Fit every corpus separately and an equal-weight pool. A
  benchmark prediction counts only if it holds with every corpus's prior.
  Where it flips between corpora, the experiment depends on experience,
  and that dependence is a prediction to test on listeners with different
  histories (musicians, speakers of tonal languages, other species).
- **(B) One pooled corpus** as "natural sound".

**Recommendation: (A).** The pool's weights are themselves a choice; (A)
reports them rather than hiding them.

### G9. Whose exposure: fixed sites, wearers, and behaviour

Cho raised continuous recordings at one place over weeks to a year, and
then the catch (2026-12-03): no animal sits at one point round the clock.
What it hears is the habitat's soundscape filtered by its behaviour: where
it goes, when it is active, how close it gets to each source, and its own
and its group's calls. So there are three kinds of sample, each wrong in a
different way:

| Kind | Example | Access and licence | What it gets wrong |
|---|---|---|---|
| Fixed site | Australian Acoustic Observatory (A2O): continuous recordings at fixed sites across Australia, two-hour FLAC files | CC BY 4.0 [licence page] | No behaviour: every hour and every distance weighted alike. The habitat, not the listener |
| | MBARI Pacific Ocean Sound (AWS Open Data): continuous hydrophone, Monterey Bay | CC BY 4.0 [licence page] | As above; a marine habitat |
| Carried by the listener (humans) | HomeBank: daylong child-worn audio, mostly LENA recorders | Raw audio for consortium members only; a redacted set is public [HomeBank site and VanDam et al., 2016, abstract-level] | Children in homes, mostly; restricted |
| | Ego4D: head-worn video, part with audio | Ego4D licence agreement, by application [secondary pages; agreement not read] | Selected activities; not daylong |
| Carried by the listener (birds) | Microphone backpacks, 0.75 g, on small songbirds (Gill et al., 2016, *Methods Ecol. Evol.*; on zebra finches) and on free-living jackdaws (Stowell, Benetos & Gill, arXiv 1612.05489) [abstract-level] | Some data on Dryad; licences per dataset, not checked | Dominated by the wearer's own calls and body sounds; few species; none on starlings found |
| Curated clips | G6's corpora | G6 | Chosen by people for being clean single sources |

All the fixed-site and worn recordings are mixtures: nothing labels which
sound came from which source.

- **(A) Use them in the pilot**, with a detector or separator.
- **(B) A second stage, with robustness across kinds as the test.** The
  model infers the scenes (G5 (C)), the priors are refitted from the
  inferred events, and the loop repeats until it settles (empirical
  Bayes); listeners also learn from mixtures only. Run it on (i) a fixed
  site, (ii) the same site resampled by a behavioural weighting (activity
  hours, and level scaled by a distance distribution), stated in advance
  from the species' published behaviour, and (iii) worn recordings where
  they exist. As in G8, a prediction counts only if it holds across the
  three; where it does not, behaviour is part of the answer.

**Recommendation: (B).** A fixed site is a bound on the habitat, not the
listener's sample. For starlings, introduced and widespread in south-east
Australia [from memory], A2O sites there are the candidate habitat; which
sites hear starlings is to be checked, and no starling-borne recordings
were found.

## 5. What happens to current work (G10)

### G10. Current work

- **Timing likelihood (T1 to T7):** no change. The held-out runs
  (`queue_step3.ps1`, sent 2026-12-02) go on. σ_r is an observer
  parameter calibrated on one threshold with the rest held out, which G1
  (A) allows.
- **Rhythm prior (PR #119, M1 to M8):** on hold, left open. Its form
  choices M2 to M4 become G7's candidates; M6's τ_m comes from G7, not
  from listeners; M1's four checks become benchmark items 4, 5 and 9 plus
  G7's held-out test. Its tool `tools/rhythm/rhythm_prior_candidates.py`
  scores any fitted prior in closed form and is reused for the checks.
- **Starlings:** N03's miss stays recorded as it is. The next step is the
  same model with timing priors from starling song (xeno-canto *Sturnus
  vulgaris*, then A2O), not more task modelling. Expected outcome, stated
  now: still a miss. PR #119 §4 found that no per-source rhythm prior with
  bounded memory brings the 6-semitone threshold near 14 ms, because a
  delay moves the B stream's long rests about 7 times less in log terms
  than one stream's short rests. A corpus prior cannot change that scale
  [inference from PR #119 §4]. If the corpora show sources in a scene
  sharing a beat (likely in music, uncertain in a dawn chorus), that
  becomes the structural reason G1 asks for to try a shared beat (M2
  (D)).
- **Other hand-set values** (likelihood SD, source rate, reset rule):
  not touched by this pilot; each is a later candidate under G1.

## 6. Order of work (G11)

1. Cho accepts or changes G1 to G11. Benchmark (§3) frozen at that
   commit, with the "Now" column checked against the results pages.
2. Corpus manifests with licences checked on each provider's page;
   downloads to Cho's PC, not committed.
3. The event detector (G5 B), its settings fixed, checked against
   LibriSpeech alignments and URMP or MAESTRO notes.
4. Fits and held-out form comparison (G7) per corpus, with bootstraps.
   A results page, ID to be assigned.
5. Closed-form checks of benchmark items 5 and 9 with each corpus's
   prior, predictions written first.
6. Code: the fitted prior as an option, off by default (as M7 (B)); then
   reruns of items 2, 3 and 4 on the PC, predictions written first.
7. Starling corpus, then G9's second stage.

## 7. Literature read for this note

- Cusimano, Hewitt & McDermott (2024): the sections listed at the top, in
  full.
- Młynarski & McDermott (2019), *PNAS* 116(50):25355, grouping cues
  derived from co-occurrence of features in natural sounds; humans weight
  cues by how informative they are in natural sound [abstract].
- McDermott & Simoncelli (2011), *Neuron* 71(5):926: implemented in
  sonore (`sonore.texture`); not reread for this note.
- McWalter & McDermott (2018), *Current Biology* 28(9):1405 [abstract].
- Jacoby & McDermott (2017), *Current Biology* 27(3):359 [abstract].
- Ding et al. (2017), *Neurosci. Biobehav. Rev.* 81:181 [abstract].
- Roeske, Tchernichovski, Poeppel & Jacoby (2020), *Current Biology*
  30(18):3544 [abstract].
- Bendixen et al. (2010), JASA 128(6):3658 [abstract, via PR #119].

sonore already has tools for several statistics in this line (texture
statistics, modulation spectra after Singh & Theunissen 2003, room
statistics after Traer & McDermott 2016, random spectrograms after
McDermott, Wrobleski & Oxenham 2011), but nothing on event timing.

## 8. Questions for Cho

1. G1 to G11 as recommended, or changes?
2. The benchmark's pass criteria (§3): are they the right bar, item by
   item? They are fixed once accepted.
3. Non-commercial corpora (MAESTRO, much of xeno-canto): publish derived
   statistics from them, or keep to CC0 and CC BY only?

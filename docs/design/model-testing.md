# Testing and changing the model — design

Status: **accepted by Cho on 2026-12-04** (G1, G2, G3 and G12, each as
recommended; see §5). Written 2026-12-03 and 2026-12-04 at Cho's request.
Split out of the design note on priors from natural sound statistics,
whose remaining decisions (G4 to G11: fitting the event-timing prior to
recordings) follow as their own design. Decision numbers are kept from
that note, so they are not consecutive here. AI-assisted (Claude); code
as of `9d2dcc5`. Design only.

**Why.** Until now parts of the model have been changed after a result
missed: first a timing likelihood, then a proposed new rhythm prior (PR
#119, decisions M1 to M8, on hold). When a model is changed after each
miss until it fits, the fit says nothing about whether the model is right,
because the change was chosen to produce it. Different experiments also
ran with different options switched on, so no single model was being
tested. This document says what "the model" is (G12), what may justify
changing it (G1), which results every change is checked on (G2), and how
a change is judged (G3).

**How sources are marked.** [paper §x]: Cusimano, Hewitt & McDermott
(2024), *Listening with generative models*, Cognition 253, 105874.
[measured]: from a script or results page in this repository.
[abstract]: only the abstract was read. [inference]: my reasoning, with
its basis next to it.

**Terms.**

- **Log odds** (of two streams, or two sources): the natural log of how
  much more probable the model finds the two-source explanation than the
  one-source explanation, given the sound. Positive means it hears two.
- **st**: semitones, the gap between the A and B tones of an ABA
  sequence.
- **Default configuration**: the model with every option at its default
  value, at a named commit.
- **Option**: a part of the model that is off by default and switched on
  for particular experiments (listed in §1).

## Decisions at a glance

| Decision | Accepted (2026-12-04) |
|---|---|
| G12. What "the model" is | (A) The default configuration at a named commit. A register lists every part, marked BASS or added by us, with its kind, its reason and whether that reason was written before or after a miss, and its status; an added part stays marked as added after it becomes default |
| G1. What may justify a change to the model | (A) Three kinds of change (structure, priors, listener settings), each with one allowed reason; never because one result missed; expected results written down before each test |
| G2. The reference tests | (A) Nine existing results, rerun after every change to the model (other results stay as recorded), each with its listener data and a pass rule written in advance, including the four that miss today |
| G3. How a change is judged | (A) Pass or miss on each of the nine, with the numbers. A change that turns any pass into a miss is not kept |

## 1. What "the model" is (G12)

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

  One table (below; to be moved to `methods.md`) lists every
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
| Rhythm prior: periodic, independent mean, fading memory (PR #119) | added | sound | After O03's and N03's misses | Proposed, on hold (PR closed unmerged 2026-12-05; forms are candidates in sound-statistics G7) |

Rows marked "after a miss" are candidates under G1 even where they are
already the default (the 30 Hz floor): their reason was written after
the result they changed, so they have not yet been tested by the route
G1 asks for.

## 2. What may justify a change (G1)

What is set by hand now [paper Table A.1; results/README.md; design
documents]:

| Setting | Value | What it does | Set by |
|---|---|---|---|
| Timing prior (normal-gamma on log rests and log durations) | μ0 −1, λ0 0.5, α0 2.5, β0 1 | How long a source's rests and events are expected to be, and how regular | The paper, by hand |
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
     the reason is checked on recordings. Example: "sources often
     repeat a pattern of rests" is a claim about sound that a corpus can
     support or not.
  2. *Priors on sources*, the numbers inside the structure: set only from
     recordings, by a procedure fixed before the numbers are seen (the corpus
     pilot, a separate design to follow).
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
listener results come out right, which is what this rule is meant to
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

| # | Result (page) | Reference data | Pass rule | Today (to be rechecked on the default configuration, G12) |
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
- **(B) One average score**: the paper's dissimilarity averaged over
  the nine. For each experiment the paper correlates model and listener
  results across conditions (r), and scales 1 − r by the same quantity
  for a dummy model that returns the stimulus; 0 is a perfect match, 1 no
  better than the dummy [paper Eqn 3, App. D].

**Recommendation: (A).** An average needs weights, which is another free
choice, and a single number does not show which results changed. The paper's average can be shown
beside the table.

Rerun cost is not known yet. The first full rerun records the PC hours for
each result. Results 5 and 9 can also be computed in closed form (directly from
the timing prior at the stimulus's tone times, without fitting), in
seconds [measured: PR #119 §2 and §4; `tools/rhythm/rhythm_prior_candidates.py`].

## 4. Next steps

1. Recheck the "Today" column of §3 on the default configuration (G12):
   some pages used options (P12 with sparse spectra, threshold of hearing
   and dominance; O03 with the reset rule). Where a result has no run on
   the default configuration, the column says so.
2. Move the register of §1 to `methods.md`.
3. The corpus pilot (G4 to G11) as its own design document.

## 5. Cho's answers

- 2026-12-04: G1, G2 and G3 accepted as recommended (option (A) each);
  then G12 accepted as recommended. Cho asked that parts added to BASS
  stay marked as added even after they pass G1's route into the default.

# Comparing with Larigaldie, Yates & Beierholm (2025): ABA streaming and order effects — design

<!-- nav: Comparison with Larigaldie et al.; group: Model and testing -->

Status: **proposed, 2026-12-12; W1 to W7 wait for Cho's answers.** Written
at Cho's request (2026-12-12, a follow-up of the other-senses literature
survey, its sections 8a and 8b). AI-assisted (Claude); repository as of
`ddb7d07`. Design only: no code in the repository and no model runs until
Cho has answered. The letter W is used because the letters of the other
design documents are taken (docs/README.md, "Names used across the code").

**The paper.** Larigaldie N, Yates T, Beierholm U (2025), "Perceptual
clustering in auditory streaming", *PLoS Comput Biol* 21(7):e1013189
([PMC12273984](https://pmc.ncbi.nlm.nih.gov/articles/PMC12273984), CC BY).
Its listener data and MATLAB code are on OSF
([osf.io/ys94d](https://osf.io/ys94d/)). Below, "the paper" means this
paper and "BASS" means Cusimano et al. (2024), whose model ours rebuilds.

**How sources are marked.** [measured]: from a script or file, named next
to it. [paper]: stated in the paper, with its section or figure.
[their code]: read in their OSF code (reading is allowed; their code is not
copied here, see W5). [inference]: my reasoning, with its basis.

## In short

- **Their model** assigns each tone of a sequence to a source. The prior
  over assignments is a Chinese restaurant process (CRP): a prior over
  ways of splitting the tones into groups that allows any number of
  groups, makes a tone more likely to join a group the more tones it
  already has, and has one parameter, α, for how readily a new group
  starts. Within a source, the step from one tone to the next is likely
  when the rate of pitch change (semitones per second across the silent
  gap between them) is small. The input is each tone's frequency, onset
  and offset, given exactly, not a sound. Three parameters are fitted to
  each listener: α, the width σ of the pitch-rate term, and a response
  slope β.
- **Their Experiment 1 uses our C02 stimuli.** A at 1000 Hz, B 3 to 15
  semitones (st) higher, 50 ms tones with 10 ms ramps, onset-to-onset
  intervals 67, 83, 100 and 117 ms, ABA- triplets. 16 of their 20 cells
  are cells of C02's grid. The differences: they play 10 triplets, C02
  plays 4; they add 15 st; C02 adds 1 st and 134 and 150 ms. 15 listeners
  reported "one stream" or "two streams" at the end of each sequence,
  5,980 trials in all [measured]. These are the **graded listener data**
  (a proportion of "two streams" answers per cell, not only a boundary)
  that results/README.md lists as missing for judging the size of C02's
  log odds.
- **A first look, with no new model runs, says C02's default model
  streams far too readily and misses the effect of tempo.** Over the 16
  shared cells, C02's log odds (4 triplets) rank the cells in nearly the
  same order as the listeners' proportions of "two streams" (Spearman
  rank correlation 0.85), but that order comes from the frequency
  separation alone. The model favors two streams in all 16 cells;
  listeners answer "two" in most trials in only 8. At 3 st listeners
  answer "two" in 2% to 7% of trials, and the model prefers two streams
  by 8 to 13. Listeners' "two" answers fall as the tones slow down, in
  every row; the model's log odds do not. Reference test 2 still passes,
  because its rule asks only for the sign at 1 st and from 6 st up.
- **Their model has no term that acts across a silence** other than the
  pitch-rate term, which makes any step cheap after a long gap, and its
  memory (the last 30 tones) carries the group counts over the gap. So I
  expect it to miss the reset after silence (reference test 4) as our
  model does without the reset rule [inference, to be checked under W4].
  The paper names "build-up and resetting of segregation" as future work
  [paper, Discussion].
- **Proposed** (W1 to W7, recommendations in the table): compare both
  models with Experiment 1's listeners on their own 20 cells; rerun our
  model on their exact 10-triplet stimuli after timing one cell; write
  our own implementation of their model from the paper's equations and
  run it on our other reference stimuli; keep their unlicensed data out
  of the repository; and add Experiment 1 as a reference test with a
  graded pass rule written now, before the runs.

## Decisions at a glance

| Decision | Recommended | Main alternative |
|---|---|---|
| W1. Which of their experiments to compare with | (A) Experiment 1 now; Experiment 2 later, after W3's cost is known | (B) Both now |
| W2. How the model's log odds become a listener's answer | (C) Both: rank order and boundary with no fitted parameter as the main result; a two-parameter logistic readout, fitted per listener, for a likelihood comparison with their model | (A) Rank order only; (B) fitted readout only |
| W3. Which runs of our model | (A) Batch runs of their exact stimuli (10 triplets, 20 cells, two hypotheses, default model), after timing the longest cell | (B) Online runs, one per cell, giving every triplet; (C) C02's 4-triplet values only |
| W4. Running their model ourselves | (A) Our own Python implementation from the paper's equations, checked by refitting Experiment 1 and recovering their parameter means; then run on our other reference stimuli | (B) Their MATLAB code; (C) their published numbers only |
| W5. Their data and code, which have no licence | (A) A download script in the repository; only derived per-cell summaries committed, with citation; raw files in project files | (B) Ask the authors for a licence first |
| W6. Where it goes | (A) A new experiment C04 on the scene-grammar page, and reference test 10 with the pass rule below | (B) An experiment page only, no reference test |
| W7. Experiment 2 (three streams) | (A) Deferred; this document says what it would take | (B) Plan it now |

## 1. Their model

**Input.** A sequence of tones $i = 1, 2, \dots$, each given as its
frequency $f_i$ (in semitones, a log scale), onset $t^\text{on}_i$ and
offset $t^\text{off}_i$, with no noise [paper, Model]. There is no sound,
no cochlea and no level: the model sees the stimulus's own parameters.

**Hidden variables.** One source label $S_i$ per tone. Labels are only
names: the first tone is source 1, and tone $i$ can join any source used
so far or start the next new one.

**Prior on labels (the CRP).** If $n_s$ earlier tones have label $s$,

$$p(S_i = s \mid S_{1:i-1}) = \frac{n_s}{i - 1 + \alpha} \text{ if } n_s > 0, \qquad
p(S_i = \text{new}) = \frac{\alpha}{i - 1 + \alpha}.$$

For two tones, the prior probability that both come from one source is
$P(11) = 1/(1+\alpha)$. The fitted mean over Experiment 1's listeners was
$\alpha = 4.68 \pm 0.23$ (mean ± SEM), so $P(11) = 0.18$ [paper,
Experiment 1]: before hearing anything, a second tone is about four times
as likely to start a new source as to continue the first.

**Likelihood of a tone joining a source.** Only the step from the source's
latest tone $j$ to the new tone $i$ counts:

$$p(f_i, t^\text{on}_i \mid S_i = S_j) \propto \exp\!\left(-\frac{(\Delta f / \Delta t)^2}{2\sigma^2}\right),
\quad \Delta f = f_i - f_j \text{ (semitones)}, \quad \Delta t = t^\text{on}_i - t^\text{off}_j \text{ (s)}.$$

$\sigma$ is in semitones per second; the fitted mean was $107.4 \pm 6.8$
[paper]. Example, from the formula: in one stream, a 6 st step across a
17 ms gap is a pitch rate of 353 st/s, 3.3σ, a likelihood factor of
$e^{-5.4} \approx 0.005$; across a 67 ms gap it is 90 st/s, 0.8σ, a
factor of 0.71. A tone that starts a new source gets a likelihood that does
not depend on earlier tones.

**Two differences between the paper's text and their code** [their code,
`gen_bayes_tp.m`]. (1) The paper writes both likelihoods as normalized
Gaussians (its Eqs. 1 and 6); the code uses the unnormalized exponential
above with amplitude 1 for joining a source, and the constant 1 for a new
source. (2) The paper's Eq. 6 has a broad Gaussian around the middle of
the tone range for a new source; the code does not use it. The code is
what produced the published fits, so W4 follows the code and records the
difference.

**Inference.** Exact Bayes over label sequences, tone by tone: after each
tone, every kept sequence is extended by every possible label of the new
tone. Two approximations keep this finite [paper, Methods]: only sequences
with posterior probability above 0.001 are kept, and only the last 30
tones are remembered (Experiment 1's sequences have exactly 30).

**Response rule.** From the posterior, the model computes for every pair
of tones the probability that they share a source, sums those over all
pairs, and compares that sum with the sum of the probabilities that they
do not (paper Eq. 10). The probability of answering "one stream" is a
softmax of the two sums with slope $\beta$ (Eq. 11), fitted per listener.
So the model's answer is graded by construction, and its free parameters
per listener are α, σ and β.

**Fitting and comparison** [paper]. Per listener, by variational Bayesian
Monte Carlo (VBMC, a MATLAB toolbox), with a weak prior on the parameters;
models compared by the evidence lower bound (ELBO) of each listener's
responses. Three alternatives with at most two sources (A: CRP until two
sources exist, then proportions; B: a fixed probability $P_1$ of source 1;
C: 0.5 each) all fit worse than the CRP for every listener.

## 2. Their data

**Experiment 1** [paper, Methods; files measured with
`/mnt/project-files/larigaldie/exp1_first_look.py`]. 15 listeners,
LHL- triplets: L = A at 1000 Hz, H = B at 3, 6, 9, 12 or 15 st above,
50 ms tones including 10 ms raised-cosine ramps, offset-to-onset gaps of
16.7, 33.3, 50 and 66.7 ms (onset-to-onset 66.7 to 116.7 ms), the silent
slot ("-") one tone plus one gap long, 10 triplets (30 tones). Level given
only as "comfortable" (the files store a digital amplitude, 0.005, not a
level in dB SPL). Listeners answered at the end of each sequence whether
the percept was most like one stream (a galloping rhythm) or two. 16 to 26
trials per listener and cell, 5,980 in all.

**Experiment 2** [paper]. 24 listeners kept (of 26), L-M1-H-M2
quadruplets, 100 ms tones, 16.7 ms gaps, L at 440 Hz, M2 3 st above M1,
gaps L–M1 and M2–H of 3, 9 or 15 st. A sequence of 22 quadruplets, 2 s of
silence, then 11 quadruplets in which M1 and M2 may have swapped; the
listener says "same" or "different". If M1 and M2 form a stream of their
own, the swap is hard to hear. Result: sensitivity d′ (how well "different"
trials are told from "same" ones, from hit and false-alarm rates) is
1.48 at 3-3 and falls to 0.75 to 0.98 when both gaps are at least 9 st,
which the authors read as evidence for a third stream (one-way repeated
measures ANOVA over the six conditions, F(5,115) = 6.66, p < .001).

**Availability.** Experiment 1's raw responses (one file per listener and
run), Experiment 2's per-listener results and stimuli, and the model code
are on OSF. The OSF project has **no licence** (OSF API, `node_license`
empty, checked 2026-12-12). W5 says what follows.

## 3. How it lines up with our work

| | Larigaldie et al. (2025) | sonore-infer |
|---|---|---|
| Input | Each tone's frequency, onset and offset, exact | The sound, through a cochleagram (64 channels); timing and frequency inferred |
| Sources | Any number, CRP prior with parameter α | A fixed list of hypotheses per experiment (C02: one stream or two), each with BASS's structure prior |
| Within a source | Step to the next tone scored by pitch rate across the gap (σ) | Whistle source with a Gaussian-process frequency trajectory, and the rhythm prior on rests between events |
| Inference | Exact over label sequences, pruned at 0.001, 30-tone memory | Fits of each hypothesis (Adam), evidence by Laplace or variational importance sampling |
| Answer | Probability of "one stream", graded, with fitted slope β | Log odds of two streams over one; no response model for ABA so far |
| Fitted to listeners | α, σ, β per listener | Nothing: default model, fixed before the test (model-testing G1) |

| Our result | Their counterpart | Overlap |
|---|---|---|
| C02, ABA streaming, reference test 2 ([scene-grammar.md](../../results/scene-grammar.md#c02)) | Experiment 1 and its listener data | Same tones, same A frequency, same 4 rates; 16 of their 20 cells; 4 vs 10 triplets |
| O01, buildup, reference test 3 ([online.md](../../results/online.md#o01)) | Fig. 4a–b: 2 vs 8 repetitions of 7 st at 26.6 ms gaps, model only | No listener time course in the paper; their listeners answered only at the end |
| O03, reset after silence, reference test 4 ([online.md](../../results/online.md#o03)) | None; named as future work | Their model can be run on Cusack et al. (2004) and Beauvois & Meddis (1997) stimuli (W4) |
| Reference test 5, identical tones stay one stream | None | Their model can be run on it (W4) |
| N03, starlings' time-shift task ([starlings.md](../../results/starlings.md#n03)) | None | Out of scope here |
| (none yet) | Experiment 2, three streams | Needs a task model for "same or different" (W7) |

### 3.1 A first look at C02 against Experiment 1 (no new runs)

Listeners' proportion of "two streams" answers, mean over the 15
listeners (standard deviation over listeners in brackets) [measured:
`/mnt/project-files/larigaldie/exp1_first_look.txt`]:

| Semitones \ onset-to-onset | 67 ms | 83 ms | 100 ms | 117 ms |
|---|---|---|---|---|
| 3 | 0.07 (0.09) | 0.04 (0.09) | 0.03 (0.07) | 0.02 (0.03) |
| 6 | 0.54 (0.26) | 0.43 (0.24) | 0.30 (0.26) | 0.18 (0.20) |
| 9 | 0.86 (0.15) | 0.85 (0.14) | 0.66 (0.25) | 0.45 (0.33) |
| 12 | 0.95 (0.08) | 0.97 (0.06) | 0.82 (0.18) | 0.56 (0.27) |
| 15 | 0.96 (0.06) | 0.98 (0.04) | 0.96 (0.06) | 0.83 (0.19) |

C02's log odds of two streams over one on the same cells (recipe run of
2026-12-08/09, default model, seed 0, **4 triplets**; scene-grammar.md):
3 st +7.6 to +12.6; 6 st +90 to +97; 9 st +214 to +227; 12 st +374 to
+386.

Three comparisons, each over the 16 shared cells:

1. **Rank order.** Spearman rank correlation between the model's log odds
   and the listeners' mean proportion: 0.85 (p = 3×10⁻⁵ for the null
   hypothesis of no monotonic relation). The model orders the cells mainly
   by frequency separation, and so do listeners, so this number is high
   even though the model gets the tempo effect wrong (point 3).
2. **Which answer is the majority.** Listeners answer "two" in more than
   half the trials in 8 cells; the model's log odds are positive in all
   16. The 8 disagreements are all 3 st and 6 st cells except 6 st at
   67 ms, and 9 st at 117 ms. The listeners' 50% point lies at about 6 st
   at 67 ms and between 9 and 12 st at 117 ms; the model's sign changes
   between 1 st (C02's 1 st row is negative at every rate) and 3 st, at
   every rate.
3. **Tempo.** Within each row, listeners' proportion falls as the tones
   slow down (Spearman of proportion against onset interval −1.0 at 3, 6
   and 9 st, −0.8 at 12 st). The model's log odds do not (−0.2 at 3 st,
   +0.4 at 6, 9 and 12 st). The October run of C02, whose Gaussian-process
   settings were inferred rather than fixed, did fall with slower rates at
   6 to 12 st (scene-grammar.md, "The October run").

**What this means, and its limits.** The model passes reference test 2
because that rule asks only for the sign at 1 st and from 6 st up. Against
graded data on the same tones, its boundary between one and two streams
is in the wrong place (below 3 st instead of 6 to 12 st) and does not move
with tempo. The comparison is unequal in one way that matters: listeners
heard 10 triplets and the model 4. In O01 the model's log odds rise with
every triplet (at 4 st, from +3.9 after 4 triplets to +11.6 after 6), so a
10-triplet run is expected to move further toward two streams, not less
[inference from O01's batch runs at 500 Hz], which would not remove the
disagreement. W3 settles this with runs on the exact stimuli.

## 4. Decisions

### W1. Which of their experiments to compare with

- **(A) Experiment 1 now, Experiment 2 later.** Experiment 1 has the
  graded data on our own stimuli, 6,000 trials, and a two-answer task we
  can read from our log odds. Experiment 2's trials are 17.4 s of sound
  (22 quadruplets of 466.7 ms, 2 s of silence, 11 more), and our prior's
  cost grows with the cube of the sound's length (online.md, O03 "Cost");
  it also needs a model of the "same or different" task (W7).
- **(B) Both now.**

**Recommendation: (A).**

### W2. How the model's log odds become a listener's answer

Our model gives a log odds per cell; listeners give a proportion of "two
streams" answers. Their model has a fitted slope β for this step; ours has
no response model for ABA.

- **(A) No fitted readout.** Report (1) the Spearman rank correlation
  between log odds and listeners' proportions over the 20 cells, and
  (2) the number of cells where the sign of the log odds agrees with the
  listeners' majority answer. Nothing is fitted.
- **(B) A fitted readout.** $P(\text{two}) = 1 / (1 + e^{-(b \cdot L + c)})$,
  where $L$ is the log odds, and slope $b$ and offset $c$ are fitted to
  each listener's answers by maximum likelihood. This is a response model,
  not a change to the perception model, as with the decision noise and
  lapse fitted to Shepard's listener groups (relative-pitch-listeners.md,
  P15 to P18). It allows a like-for-like comparison with their model:
  the log likelihood of each listener's 320 to 520 answers under each
  model, computed on cells left out of the fit (each cell left out in
  turn and predicted from a fit to the other 19), so that their three
  parameters and our two are not compared on the data they were fitted to.
- **(C) Both, with (A) as the main result.**

**Recommendation: (C).** (A) cannot be tuned; (B) answers the question
that matters for a competitor comparison: which model predicts what a
given listener will answer on a cell it was not fitted to. One limit of
(B): a single logistic in $L$ cannot turn a model that ignores tempo into
one that follows it, so it will not hide the tempo miss.

### W3. Which runs of our model

- **(A) Batch runs on their exact stimuli.** 10 triplets, 4 onset
  intervals × 5 separations = 20 cells, one stream and two streams, the
  default model, seed 0, as the C02 recipe runs (to convergence, 128
  importance samples, 2000 variational steps). Level 70 dB as in C02,
  since theirs is not given. First time the longest cell (15 st, 117 ms,
  4.73 s with the 50 ms lead) on Cho's PC, then decide on the grid. Cost
  estimate: the C02 recipe took about a day on the PC for 30 sounds of
  3.1 s; sounds of 2.7 to 4.7 s, with the prior's cost growing with the
  cube of the length, make 20 cells take roughly 1 to 4 days [estimate,
  from those two facts only]. This is a new recipe (C04) on the existing
  C02 code with `repeats=10` and the new cells, not new model code.
- **(B) Online runs, one per cell.** Each gives the log odds after every
  triplet (1 to 10), so the 4-triplet and 10-triplet values come from one
  run, and the buildup is visible. Online runs took hours each in O01 and
  O03 at the default budget, which O03 showed overstates some fresh leans
  by about 2× (online.md, 2026-11-05 checks), so their numbers need more
  care than batch.
- **(C) No new runs.** Use C02's 4-triplet values on 16 cells only.

**Recommendation: (A).** The listeners answered once, at the end of the
sequence, which is what a batch fit of the whole sequence gives. (C) is
already done above and is not a fair test because of the triplet count.
The PC is busy (online runs O01 and N03, then the MCMC pilot), so (A)
starts when it is free; nothing in this comparison needs the PC before
then.

### W4. Running their model ourselves

- **(A) Our own implementation in Python** from the paper's equations and
  the two code differences in §1, about a hundred lines (tones in,
  posterior over label sequences out), in `tools/larigaldie/`. Checked
  in two steps: (1) a test that, on three tones, the pruned tone-by-tone
  posterior equals a full enumeration of the five label sequences;
  (2) refit Experiment 1 per listener by maximum likelihood and compare
  the means of α and σ with the paper's 4.68 ± 0.23 and 107.4 ± 6.8
  (a match within two SEMs, written now as the criterion; their VBMC
  reports posterior means, ours maximum likelihood, so a small difference
  is expected). Then run it, with the Experiment 1 mean parameters and no
  refitting, on our reference stimuli: C02's 1 st row, O01's buildup
  sequences, O03's Cusack et al. and Beauvois & Meddis sequences, and the
  0 st ABA of reference test 5. Each run takes seconds [inference: the
  pruned posterior for 30 tones has at most a few thousand sequences].
- **(B) Their MATLAB code.** No licence, MATLAB is not installed here, and
  it needs the BADS and VBMC toolboxes.
- **(C) Their published numbers only.** Then their model cannot be run on
  our other stimuli.

**Recommendation: (A).** **Predictions, written before any run**
[inference from §1's equations]: (i) reference test 5 (0 st): pass, since
a step of 0 st costs nothing and the CRP favors few sources; (ii) reference
test 4 (reset after 1 s of silence): miss, since nothing in the model ends
a source or empties the counts over a gap, and across a long gap any step
has a pitch rate near 0, so the tones after the gap join the existing
sources as readily as they did before; (iii) buildup (O01): the probability
of two streams rises over the first triplets, as in their Fig. 4a–b.

### W5. Their data and code, which have no licence

The OSF project has no licence, so, as with BASS's code (project rule of
2026-10-16), we do not copy their files into the repository.

- **(A) A download script, and derived summaries only.** The repository
  gets a script that downloads Experiment 1's files from OSF into an
  untracked folder and computes per-cell proportions and per-listener
  fits. Committed: per-cell counts and proportions (as in the table in
  §3.1), cited to the paper and OSF; these are summary facts, like a
  threshold read from a figure. Raw files stay in project files
  (`/mnt/project-files/larigaldie/`). Their code is read to check details
  and never copied.
- **(B) Ask the authors to add a licence first.** That is a message from
  you to them, so yours to send; it is not needed for (A).

**Recommendation: (A).**

### W6. Where it goes

- **(A) New experiment C04 and reference test 10.** C04, "ABA streaming
  against graded listener data (Larigaldie et al. 2025, Experiment 1)", as
  a section of [scene-grammar.md](../../results/scene-grammar.md), with
  both models' numbers and the comparisons of W2. Reference test 10, with
  the pass rule written now:
  - **Pass rule.** Over the 20 cells, with 10 triplets: (1) the sign of
    the log odds agrees with the listeners' majority answer in at least
    16 of 20 cells; and (2) in at least 4 of the 5 rows (separations),
    the log odds fall from 67 ms to 117 ms (Spearman correlation with the
    onset interval below 0).
  - **Expected outcome** [inference from §3.1]: **miss** on both parts.

  Reference test 2 stays as it is: it tests the 1 st row and the 134 and
  150 ms columns, which Experiment 1 does not have.
- **(B) Experiment page only**, no reference test.

**Recommendation: (A).** These are the only graded listener data we have
on the stimulus behind reference test 2, and model-testing G2 asks that a
reference test have listener data and a pass rule written before the run.

### W7. Experiment 2 (three streams)

**(A) Deferred.** What it would take, for later: our model would need
hypotheses with three sources (L, M1+M2, H) besides one and two; runs on
17.4 s trials, or on the first sequence only (10.3 s); and a rule from the
posterior over structures to "same" or "different" (for example the
probability that M1 and M2 share a source with L or H, as their model
uses). Worth doing because it is the only data in the paper that tests
more than two sources, which is the point of their CRP prior and a gap in
our ABA work, but its cost should be measured first (W3's timing gives the
basis).

**(B) Plan it now.**

**Recommendation: (A).**

## 5. Order of work, if accepted as recommended

1. W5's download script and per-cell table; W4's implementation and its
   two checks (cloud, minutes).
2. Their model on our reference stimuli (W4 predictions i to iii).
3. W3's timing of the longest cell on the PC, when it is free; then the
   20-cell C04 run.
4. W2's comparisons and the C04 section; reference test 10 added to
   model-testing.md and results/README.md.

## 6. Questions for Cho

1. W1 to W7: accept as recommended?
2. W5 (B): do you want to ask the authors for a licence? Not needed for
   the plan.

# Comparing with Larigaldie, Yates & Beierholm (2025): ABA streaming and order effects — design

<!-- nav: Comparison with Larigaldie et al.; group: Model and testing -->

This design is tracked in GitHub issue [#203](https://github.com/choyun1/sonore-infer/issues/203).

Status: **W1 to W7 accepted by Cho on 2026-12-30, as recommended** (see
§6). Proposed 2026-12-12; revised 2026-12-30 after an adversarial review
(see the pull request). Written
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
  gap between them) is small. The input is each tone's frequency, onset,
  and offset, given exactly, not a sound. Three parameters are fitted to
  each listener: α, the width σ of the pitch-rate term, and a response
  slope β. Its answer "two streams" is not the posterior probability of a
  two-source split: it compares, over all pairs of tones, the summed
  probability that the pair shares a source with the summed probability
  that it does not (§1, "Response rule"). On a 10-triplet sequence a
  clean split into an A stream and a B stream has more same-source pairs
  (235) than different-source pairs (200), so by that rule it reads as
  "one stream".
- **Their Experiment 1 matches our C02 stimuli.** Both are independent
  replicas of van Noorden's ABA- sequence. A at 1000 Hz, B 3 to 15
  semitones (st) higher, 50 ms tones with 10 ms ramps, onset-to-onset
  intervals 67, 83, 100, and 117 ms, ABA- triplets. 16 of their 20 cells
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
  our own implementation of their model, following their published code
  where it differs from the paper, check it against their code run under
  GNU Octave, and run it on our other reference stimuli; keep their
  unlicensed data out of the repository; and add Experiment 1 as a
  reference test with a graded pass rule written now, before the runs.

## Decisions at a glance

| Decision | Recommended | Main alternative |
|---|---|---|
| W1. Which of their experiments to compare with | (A) Experiment 1 now; Experiment 2 later, after W3's cost is known | (B) Both now |
| W2. How the model's log odds become a listener's answer | (C) Both: rank order and boundary with no fitted parameter as the main result; a two-parameter logistic readout, fitted per listener, for a likelihood comparison with their model. Their model's own readout is reported as the summed same-source and different-source pair probabilities, not as a probability of two streams | (A) Rank order only; (B) fitted readout only |
| W3. Which runs of our model | (A) Batch runs of their exact stimuli (10 triplets, 20 cells, two hypotheses, default model), after timing the longest cell | (B) Online runs, one per cell, giving every triplet; (C) C02's 4-triplet values only |
| W4. Running their model ourselves | (A) Our own Python implementation following their published code, checked against an exact enumeration on 10 tones, against their code run under GNU Octave at fixed parameters, and by refitting Experiment 1; then run on our other reference stimuli under both pruning settings | (B) Their code under GNU Octave alone; (C) their published numbers only |
| W5. Their data and code, which have no license | (A) A download script in the repository; only derived per-cell summaries committed, with citation; raw files in project files | (B) Ask the authors for a license first |
| W6. Where it goes | (A) A new experiment C04 on the scene-grammar page, and reference test 10 with the pass rule below; this amends accepted G2 (nine reference tests) | (B) An experiment page only, no reference test |
| W7. Experiment 2 (three streams) | (A) Deferred; this document says what it would take | (B) Plan it now |

## 1. Their model

**Input.** A sequence of tones $i = 1, 2, \dots$, each given as its
frequency $f_i$ (in semitones, a log scale), onset $t^\text{on}_i$ and
offset $t^\text{off}_i$, with no noise [paper, Model]. There is no sound,
no cochlea, and no level: the model sees the stimulus's own parameters.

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
[paper]. Their fitting code adds 10 ms to every gap (difference 3 below),
so σ = 107.4 was fitted with $\Delta t$ = gap + 10 ms. Example, with that
convention: in one stream, a 6 st step across a 16.7 ms gap is counted
across 26.7 ms, a pitch rate of 225 st/s, 2.09σ, a likelihood factor of
0.11; without the 10 ms it would be 359 st/s, 3.35σ, a factor of 0.004
[measured: `tools/larigaldie/response_rule.py`, item 3]. A tone that
starts a new source gets a likelihood that does not depend on earlier
tones.

**Five differences between the paper's text and their code** [their code,
as downloaded from OSF; file names as in the OSF folder]. (1) The paper
writes both likelihoods as normalized Gaussians (its Eqs. 1 and 6); the
code (`gen_bayes_tp.m`) uses the unnormalized exponential above with
amplitude 1 for joining a source, and the constant 1 for a new source.
(2) The paper's Eq. 6 has a broad Gaussian around the middle of the tone
range for a new source; the code does not use it. (3) The fitting code
adds 10 ms to every gap before the model sees it, with the comment that
each tone has 5 ms of onset and offset ramp to count (`get_data` in the
Experiment 1 fitting script; the default gaps in `loop_gen_exp1` are
also 10 ms + (1000/60)·[1, 2, 3, 4] ms). (4) The response rule is a power
form, not Eq. 11 (see "Response rule" below). (5) Pruning keeps
sequences above $10^{-7}$, not 0.001 (the code's comment says 0.001 is
the standard value), and keeps at most the 1,000 most probable
(`min_prior_prob` and `max_prior_size` in `gen_bayes_tp.m`). We have only
the code on OSF, so the published fits are taken to have come from it,
and W4 implements the code's version, with the paper's version as a
second setting for differences 4 and 5.

**Inference.** Exact Bayes over label sequences, tone by tone: after each
tone, every kept sequence is extended by every possible label of the new
tone. Two approximations keep this finite [paper, Methods]: only sequences
with posterior probability above 0.001 are kept (the code: above $10^{-7}$
and at most 1,000, difference 5), and only the last 30 tones are
remembered (Experiment 1's sequences have exactly 30). The pruning is not
a small correction. For identical tones, where the pitch-rate term is 1
for every step, the posterior equals the CRP prior, under which any two
tones share a source with probability $1/(1+\alpha) = 0.18$ and 30 tones
use 9.8 sources on average [measured: `response_rule.py`, item 2]. The
reviewer's reimplementation (not in the repository) finds that pruning
moves this case's summed same-source probability from 77 to about 380 of
435 pairs, which reverses the answer (W4, prediction i).

**Response rule.** From the posterior, the model computes for every pair
of tones the probability that they share a source. Write $S$ for the sum
of those probabilities over all pairs and $D$ for the sum of the
probabilities that they do not share one ($S + D$ is the number of pairs,
435 for 30 tones). Paper Eq. 10 answers "one stream" if $S > D$, and
Eq. 11 gives the probability of "one stream" as a softmax of the two sums
with slope $\beta$, $e^{\beta S}/(e^{\beta S} + e^{\beta D})$. Their code
(`loop_gen_exp1`) uses instead $P(\text{two}) = D^\beta / (S^\beta +
D^\beta)$, a logistic in $\beta \ln(D/S)$ rather than in $\beta (D - S)$,
so a β fitted with one rule cannot be used with the other. The answer is
graded by construction, and the free parameters per listener are α, σ,
and β.

What $S$ and $D$ measure matters for any comparison with our model. Put
the whole posterior on the clean two-stream split of a 10-triplet ABA-
sequence (all 20 A tones in one source, all 10 B tones in another). Then
$S = \binom{20}{2} + \binom{10}{2} = 235$ and $D = 20 \times 10 = 200$, so
Eq. 10 answers "one stream", and the code's rule gives $P(\text{two})$
below 0.5 for every $\beta > 0$ (0.46 at $\beta = 1$) [measured:
`response_rule.py`, item 1]. Their model can answer "two streams" only
when much of its posterior is on splits with more than two sources. So
its "two streams" is a statement about how few pairs of tones share a
source, not the posterior probability of the two-source scene that our
model's log odds compare with one source. The reviewer's reimplementation
puts the most probable split at the paper's mean parameters, at 12 st
and 67 ms, on "every B tone its own source", which would conflict with the
paper's Discussion ("the maximum a posteriori (MAP) for all participants
was always located at either 111-111... or 121-121..."). That is not
confirmed here: it rests on one reading of their code, and W4's oracle
check settles it.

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
16.7, 33.3, 50, and 66.7 ms (onset-to-onset 66.7 to 116.7 ms), the silent
slot ("-") one tone plus one gap long, 10 triplets (30 tones). Level given
only as "comfortable" (the files store a digital amplitude, 0.005, not a
level in dB SPL). Listeners answered at the end of each sequence whether
the percept was most like one stream (a galloping rhythm) or two. 16 to 26
trials per listener and cell, 5,980 in all.

**Experiment 2** [paper]. 24 listeners kept (of 26), L-M1-H-M2
quadruplets, 100 ms tones, 16.7 ms gaps, L at 440 Hz, M2 3 st above M1,
gaps L–M1 and M2–H of 3, 9, or 15 st. A sequence of 22 quadruplets, 2 s of
silence, then 11 quadruplets in which M1 and M2 may have swapped; the
listener says "same" or "different". If M1 and M2 form a stream of their
own, the swap is hard to hear. Result: sensitivity d′ (how well "different"
trials are told from "same" ones, from hit and false-alarm rates) is
1.48 at 3-3 and falls to 0.75 to 0.98 when both gaps are at least 9 st,
which the authors read as evidence for a third stream (one-way repeated
measures ANOVA over the six conditions, F(5,115) = 6.66, p < .001).

**Availability.** Experiment 1's raw responses (one file per listener and
run), Experiment 2's per-listener results and stimuli, and the model code
are on OSF. The OSF project has **no license** (OSF API, `node_license`
empty, checked 2026-12-12 and again 2026-12-30). W5 says what follows.

## 3. How it lines up with our work

| | Larigaldie et al. (2025) | sonore-infer |
|---|---|---|
| Input | Each tone's frequency, onset, and offset, exact | The sound, through a cochleagram (64 channels); timing and frequency inferred |
| Sources | Any number, CRP prior with parameter α | A fixed list of hypotheses per experiment (C02: one stream or two), each with BASS's structure prior |
| Within a source | Step to the next tone scored by pitch rate across the gap (σ) | Whistle source with a Gaussian-process frequency trajectory, and the rhythm prior on rests between events |
| Inference | Exact over label sequences, pruned at 0.001, 30-tone memory | Fits of each hypothesis (Adam), evidence by Laplace or variational importance sampling |
| Answer | Probability of "one stream" from the summed pair probabilities S and D (§1), graded, with fitted slope β | Log odds of two streams over one; no response model for ABA so far |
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
3 st +7.6 to +12.6; 6 st +90 to +97; 9 st +214 to +227; 12 st +378 to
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
   9 and 12 st over the shared cells (Spearman −1.0 each), but not at 6 st
   (93.0, 92.1, 97.2, 94.0, Spearman +0.6; its 6 st drop comes at 134 and
   150 ms, which Experiment 1 does not have) (scene-grammar.md, "The
   October run").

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
  graded data on our own stimuli, 5,980 trials, and a two-answer task we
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

What the comparison can and cannot say. Both models are scored as
predictors of listeners' answers. It does not say whether the two models
agree on the scene: our log odds compare a one-source with a two-source
explanation, while their answer counts same-source pairs over all
splits (§1, "Response rule"). So their model is reported with its own
quantities, $S$ and $D$ per cell, and its $P(\text{two})$ under the
code's rule, and never described as a probability of two streams.

### W3. Which runs of our model

- **(A) Batch runs on their exact stimuli.** 10 triplets, 4 onset
  intervals × 5 separations = 20 cells, one stream and two streams, the
  default model, seed 0, as the C02 recipe runs (to convergence, 128
  importance samples, 2000 variational steps). Level 70 dB as in C02,
  since theirs is not given. First time the longest cell (15 st, 117 ms,
  4.73 s with the 50 ms lead) on Cho's PC, then decide on the grid. Cost
  estimate: the C02 recipe took about a day on the PC for 30 sounds of
  3.1 s; sounds of 2.7 to 4.7 s, with the prior's cost growing with the
  cube of the length, make 20 cells take about 1.3 days [estimate, from
  those two facts only: the 20 sounds are 2.72, 3.38, 4.05 and 4.72 s
  long, five of each, and $5 \sum (L/3.1\,\text{s})^3 / 30 \approx 1.3$
  days]. This is a new recipe (C04) on the existing
  C02 code with `repeats=10` and the new cells, not new model code.
- **(B) Online runs, one per cell.** Each gives the log odds after every
  triplet (1 to 10), so the 4-triplet and 10-triplet values come from one
  run, and the buildup is visible. Online runs took hours each in O01 and
  O03 at the default budget, which O03 showed overstates some fresh leans
  by about 2× (online.md, 2026-11-05 checks), so their numbers need more
  care than batch.
- **(C) No new runs.** Use C02's 4-triplet values on 16 cells only.

**Recommendation: (A).** The listeners answered once per sequence, so one
number per cell is what is compared; a batch fit of the whole sequence
gives one, and an online run's last value is cumulative over the whole
sequence too (O01's log odds sum the evidence from the start), so (B)
adds the time course but not a closer match to the question. A limit
that neither run removes: listeners were asked "whether the percept at
the end of the sequence was most like a single stream (a galloping
rhythm) or two separate streams of notes" [paper, Methods, Experiment 1]. If
streaming builds up within the 2.7 to 4.7 s sequence (reference test 3),
the percept at the end is not the label of the whole sequence. Neither
our two hypotheses nor their model, which also scores the whole
sequence, has an explanation that changes partway. A third hypothesis
(one stream, then two from some triplet on) would answer the question
asked, but it is a change to the hypotheses of the C02 recipe and is
left for after this comparison. (C) is already done above and is not a
fair test because of the triplet count.
The PC is busy (online runs O01 and N03, then the MCMC pilot), so (A)
starts when it is free; nothing in this comparison needs the PC before
then.

### W4. Running their model ourselves

- **(A) Our own implementation in Python**, following their code where
  it differs from the paper (§1, differences 1 to 5; the paper's response
  rule and pruning as a second setting), about a hundred lines (tones in,
  posterior over label sequences out), in `tools/larigaldie/`. Checked in
  three steps: (1) on 10 tones, the pruned tone-by-tone posterior under
  each pruning setting against a full enumeration of all 115,975 ways of
  splitting 10 tones (the Bell number), reporting how far $S$ moves, so
  the size of the pruning's effect is known before it is used on 30
  tones; (2) against their own code run under GNU Octave (below), per
  cell at fixed parameters, which must agree to $10^{-6}$ in
  $P(\text{two})$; (3) refit Experiment 1 per listener by maximum
  likelihood and compare the means of α and σ with the paper's
  4.68 ± 0.23 and 107.4 ± 6.8 (a match within two SEMs, written now as
  the criterion; their VBMC reports posterior means, ours maximum
  likelihood, so a small difference is expected). Then run it, with the
  Experiment 1 mean parameters and no refitting, on our reference
  stimuli: C02's 1 st row, O01's buildup sequences, O03's Cusack et al.
  and Beauvois & Meddis sequences, and the 0 st ABA of reference test 5,
  each under both pruning settings.
- **(B) Their code under GNU Octave.** Running their code copies nothing
  into this project, as with BASS's code (design-v1, "Running BASS's
  code to compare outputs copies nothing into this project"). The
  forward model (`gen_bayes_tp.m`, `loop_gen_exp1`) needs only `linkage`
  from Octave's statistics package; the BADS and VBMC toolboxes are needed
  only for fitting. Octave is not installed here, and no run of it has
  been tried. Alone, (B) cannot easily be run on our other stimuli or
  inside our tests.
- **(C) Their published numbers only.** Then their model cannot be run on
  our other stimuli.

**Recommendation: (A), with (B) as its oracle** (check 2). The oracle
settles which reading of their code is right, including the reviewer's
finding that their most probable split at the paper's mean parameters
has more than two sources (§1), which disagrees with the paper's
Discussion.

**Readouts on our reference stimuli.** For each stimulus: $S$, $D$, the
code's $P(\text{two})$ at the Experiment 1 mean β, and the three most
probable splits with their posterior probabilities. A pass rule written
for our log odds ("log odds negative") is read for their model as
$P(\text{two}) < 0.5$, that is $S > D$. Reference test 5 has 60 triplets
(180 tones), so their 30-tone memory applies there; the run reports it.

**Cost.** The reviewer's reimplementation (not in the repository) takes
about 0.8 s per cell, so about 16 s per likelihood of one listener's 20
cells; a maximum-likelihood refit of 15 listeners with a few hundred
evaluations each is hours on the cloud machine [estimate from that
timing].

**Predictions, written before any run** [inference from §1's equations
and code]: (i) reference test 5 (0 st): without pruning, a **miss**. At
the fitted α the CRP does not favor few sources: each pair shares a
source with probability 0.18, so $S = 76.6 < D = 358.4$ over 30 tones and
the model answers "two" [measured: `response_rule.py`, item 2]. With
pruning, a pass is expected, because pruning drops the many-source splits
(the reviewer's reimplementation: $S$ about 380); if so, the pass comes
from the approximation, not from the CRP, and the page says so.
(ii) reference test 4 (reset after 1 s of silence): miss, since nothing
in the model ends a source or empties the counts over a gap, and across a
long gap any step has a pitch rate near 0, so the tones after the gap
join the existing sources as readily as they did before; (iii) buildup
(O01): $D$ relative to $S$ rises over the first triplets, as their
Fig. 4a–b shows for the probability of two streams.

### W5. Their data and code, which have no license

The OSF project has no license, so, as with BASS's code (project rule of
2026-10-16), we do not copy their files into the repository.

- **(A) A download script, and derived summaries only.** The repository
  gets a script that downloads Experiment 1's files from OSF into an
  untracked folder and computes per-cell proportions and per-listener
  fits. Committed: per-cell counts and proportions (as in the table in
  §3.1), cited to the paper and OSF; these are summary facts, like a
  threshold read from a figure. Raw files stay in project files
  (`/mnt/project-files/larigaldie/`). Their code is read to check details
  and never copied.
- **(B) Ask the authors to add a license first.** That is a message from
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
    the log odds fall from 67 ms to 117 ms, with a Spearman correlation
    with the onset interval of −0.8 or lower (with 4 cells per row the
    possible values are −1, −0.8, −0.6 and so on).
  - **Why these numbers.** Part (1): each of the 15 listeners agrees with
    the group's majority in 16 to 19 of the 20 cells, so 16 asks the
    model to agree with the group as well as the least typical listener
    does. Part (2): the group's mean proportions meet it in all 5 rows
    (Spearman −1.0, −1.0, −1.0, −0.8, −0.8), and 4 of the 15 listeners,
    with 16 to 26 trials per cell, meet it on their own [measured:
    `tools/larigaldie/exp1_listeners.py`]. A model with no tempo effect,
    whose cells fall in random order within a row, meets it with
    probability 0.003; the rule first drafted (Spearman below 0 in 4 of 5
    rows) it would meet with probability 0.14 [measured:
    `response_rule.py`, item 4].
  - **Expected outcome** [inference from §3.1]: **miss** on both parts.

  Reference test 2 stays as it is: it tests the 1 st row and the 134 and
  150 ms columns, which Experiment 1 does not have.
- **(B) Experiment page only**, no reference test.

**Recommendation: (A).** These are the only graded listener data we have
on the stimulus behind reference test 2, and model-testing G2 asks that a
reference test have listener data and a pass rule written before the run.
Accepting (A) amends G2, which Cho accepted on 2026-12-04 as "nine
existing results": the set becomes ten, and every later change to the
model is rerun on test 10 too. G3 does not stop this: test 10 is
expected to miss today, and G3 only refuses a change that turns a pass
into a miss.

### W7. Experiment 2 (three streams)

**(A) Deferred.** What it would take, for later: our model would need
hypotheses with three sources (L, M1+M2, H) besides one and two; runs on
17.4 s trials, or on the first sequence only (10.3 s); and a rule from the
posterior over structures to "same" or "different" (for example the
probability that M1 and M2 share a source with L or H, as their model
uses; with the caveat of §1 that their model's "streams" are counted
through same-source pairs, not through the posterior of a three-source
scene). Worth doing because it is the only data in the paper that tests
more than two sources, which is the point of their CRP prior and a gap in
our ABA work, but its cost should be measured first (W3's timing gives the
basis).

**(B) Plan it now.**

**Recommendation: (A).**

## 5. Order of work, if accepted as recommended

1. W5's download script and per-cell table; W4's implementation and its
   checks 1 and 2 (cloud, minutes; check 2 needs Octave installed), then
   the refit, check 3 (cloud, hours, see W4 "Cost").
2. Their model on our reference stimuli (W4 predictions i to iii).
3. W3's timing of the longest cell on the PC, when it is free; then the
   20-cell C04 run.
4. W2's comparisons and the C04 section; reference test 10 added to
   model-testing.md and results/README.md.

## 6. Cho's answers

- 2026-12-30: W1 to W7 accepted as recommended, after the adversarial
  review and its revision. W5 (B), asking the authors for a license, was
  not chosen; the plan does not need it.

# Computational experiments

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

Each experiment has an ID. The experiments on one phenomenon share one
page, each experiment a section with its ID as anchor:
[Mistuned harmonic](mistuned-harmonic.md) (A01 to A08 and T01),
[Two notes](two-notes.md) (B01 to B04 and C01),
[Scene grammar](scene-grammar.md) (C02 and C03),
[Online inference](online.md) (O01 to O03),
[Shepard tones](shepard-one-tone.md) (P01, P02, P05, P06),
[Shepard pairs](shepard-pairs.md) (P03, P08, P09, P11, P12),
[Relative-pitch options](relative-pitch-options.md) (P07, P10, P13),
[Starlings](starlings.md) (N01, N03) and
[Source and room](source-room.md) (R01, R02). Each experiment's old page
stays as a short page that links to its section.
For each experiment the page states what it asks, which part of Cusimano, Hewitt & McDermott (2024),
*Listening with generative models* (Cognition 253, 105874, CC BY 4.0), it is
compared with, the paper's values as we read them, ours, the code and
command that made them, and what is still open.

Conventions on every page:

- **Every claim says what it means**, as the
  [writing rule](../docs/README.md#writing-rule-every-claim-says-what-it-means)
  sets out: it defines its quantities, names what was compared with what
  and by which test, and says what the result means for this project.
- **Model.** Every experiment says how its model differs from the
  default (on a page per phenomenon, as the default model's diagram with
  the differences marked): options turned on, settings changed, and
  defaults that changed since the run. Every quantity of the default, its
  distribution and a dependency diagram are in
  [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance).
- **Paper values are read by eye** from the paper's figures, unless a page
  says otherwise. No figures are copied here; see the paper for them.
- **Thresholds** are in % of f0 and use Eqn 2 of the paper, read as
  threshold = lowest level + area under p(one source)
  ([`thresholds.py`](../src/sonore_infer/thresholds.py)).
  Some pages also give the value by the rule in BASS's analysis code; those
  numbers come from a local analysis that is not in this repository,
  because BASS's code has no license.
- **One seed** for our runs and for the BASS run, except A08 and B04, which
  average 10 seeds as the paper did, and where a page says otherwise (C02
  adds seeds 1 to 4 on its two closest cells; C03 checks the just fifth's
  fits over five seeds).
- Every number comes from a committed output under [`data/`](data/) and a
  script under `tools/`, or is marked as an estimate.
- **f0 floor.** Runs before 2026-11-06 used Table A.2's floor of the f0
  and whistle-frequency prior (87.5 Hz) unless a page says 30 Hz; since
  then 30 Hz is the default ([P13](relative-pitch-options.md#p13),
  decision P13). P13 found the same modes with either floor, the only
  change being 0.06 nats per source, so earlier pages are not rerun. Their
  Reproduce commands need `--paper-floor` where a tool has it.
- **Plots** in [`plots/`](plots/) are drawn from those outputs by
  `tools/results_plots.py`; rerun it after changing any output.
- **Listen.** A page has a Listen section
  ([listening-samples](../docs/design/listening-samples.md), V1 to V8): for
  two or three of its stimuli, the stimulus, each hypothesis's best fit
  (and each source alone), two posterior draws per hypothesis, and 12 prior
  draws per hypothesis, each as a FLAC file (lossless) with its cochleagram. Files are
  in [`sounds/`](sounds/), one folder per experiment, made by a script in
  `tools/samples/`, at one fixed gain, so loudness differences are the
  model's level differences.

**Experiment IDs and decision numbers.** Experiment IDs have two digits
(B01, P10), so file names list in order. The design documents number their
decisions with the same letters and no leading zero (decision B1 is in
milestone-b.md, decision C1 in milestone-c.md, decision R1 in
source-reverb.md). On these pages a bare ID such as B01 is an experiment; a decision is always written "decision B1".
Inside a design document a bare number is one of its decisions; elsewhere
both are written with their word.

## How the experiments work

### The main idea

The paper treats hearing as inference in a generative model. The model
says how a scene is made: a few sound sources, each of a type (harmonic
tone, whistle, noise), each with its own unknowns (f0, level, spectrum,
onset, duration, and how these change over time), each with a prior. A
renderer turns a scene into a waveform, and a cochleagram turns the
waveform into a time-frequency picture. Hearing a sound means finding the
scenes that could have made it.

To ask "one source or two?", each answer is a separate hypothesis with its
own set of sources. For each hypothesis we find the best-fitting scene and
estimate its **marginal likelihood** (the evidence): how well the
hypothesis explains the sound, averaged over its unknowns. Extra sources
fit better but cost prior probability, so the evidence includes an Occam
penalty. The **log posterior odds** of two sources over one is the
difference of the two log evidences plus the log prior of each structure.
Positive favors two sources.

Sweeping a stimulus parameter (mistuning, onset asynchrony) gives a curve
of odds, and the paper's Eqn 2 turns that curve into a **threshold**: the
point where the model switches from hearing one source to two. These
thresholds are what the paper compares with listeners, and what we
compare with the paper's model.

The paper's own code is BASS (github.com/mcusi/bass). We write our own
code from the paper and read BASS's code only to check details. BASS has no
license, so none of its code is in this repository; we ran it only locally,
as a check (A06).

### Terms

Terms used on the results pages, each defined in full in
[methods.md](../docs/methods.md). A page links a term here the first time
it uses it.

- <a id="evidence"></a>**Evidence** (marginal likelihood) of a hypothesis
  $H$: the probability of the observed cochleagram under $H$, averaged
  over all of $H$'s unknowns, $Z_H = p(\mathbf{y} \mid H)$. Higher means
  $H$ explains the sound better, after its Occam penalty.
- <a id="log-odds"></a>**Log odds** of hypothesis $H_1$ over $H_0$: the
  natural log of their posterior odds,
  $\log Z_{H_1} - \log Z_{H_0} + \log p(H_1) - \log p(H_0)$
  ([methods.md §4.1](../docs/methods.md#41-posterior-over-hypotheses)).
  Each page says which two hypotheses; above zero favors $H_1$. A log
  odds of 2.2 is odds of 9 to 1, of 4.6 odds of 100 to 1.
- <a id="laplace"></a>**Laplace estimate** of the evidence: a Gaussian
  fitted at the posterior mode from its curvature (the Hessian)
  ([methods.md §3.2](../docs/methods.md#32-laplace-estimate)).
  <a id="unreliable"></a>It is marked **unreliable**, and left out, when
  the mode is not a true peak (an eigenvalue of the Hessian had to be
  floored).
- <a id="importance-sampling"></a>**Importance sampling** estimate: the
  evidence averaged over draws from a Gaussian proposal (the Laplace
  Gaussian, or the variational fit), each weighted by how much more
  probable the draw is under the posterior than under the proposal
  ([methods.md §3.3](../docs/methods.md#33-importance-sampling)).
- <a id="variational"></a>**Variational estimate** and **ELBO**: a Gaussian
  fitted to the posterior by maximizing the evidence lower bound (ELBO),
  which is never above the log evidence; the variational importance
  estimate uses that Gaussian as the proposal
  ([methods.md §3.4](../docs/methods.md#34-variational-estimate)).
- <a id="threshold"></a>**Threshold** (Eqn 2): see "Thresholds" below; in
  % of f0 for mistuning. "n.m." (not measurable) means one source wins
  over the whole range run. <a id="bass-rule"></a>**BASS's rule** is the
  threshold rule in BASS's analysis code, which snaps the threshold to a
  level run or the midpoint between two levels
  ([A06](mistuned-harmonic.md#a06)).
- <a id="condition"></a>**100 Hz h1** (and so on): the mistuned-harmonic
  condition with f0 100 Hz and harmonic 1 mistuned.
- <a id="seed"></a>**Seed**: the random seed of a run. It sets the draws
  of the evidence estimates (and, where a page says so, starting points);
  the posterior-mode fits themselves are deterministic.

### The common setup

What every experiment here shares unless its page says otherwise:

- **Representation.** A cochleagram of 64 channels from 20 to 9423 Hz, in
  dB with a 20 dB floor, 25 ms time windows every 10 ms. A01 uses true
  gammatone filters. From A02 on it is BASS's FFT approximation, and from
  A04 on with BASS's uncalibrated channel gain.
- **Likelihood.** Each cochleagram cell is Gaussian around the rendered
  scene's value, with an SD of 10 dB (BASS's value).
- **Priors.** The paper's (Tables A.1 and A.2): the number of sources
  (Poisson, 1 per second, at least one), source types, frequencies, levels
  and the harmonic spectrum. Gaussian-process hyperparameters are fixed at
  the medians of Table A.2, where the paper infers them per sound.
- **Fitting.** For each hypothesis, Adam gradient ascent on the log
  posterior from the starting points the paper gives (App. C), keeping the
  best mode. The question is the evidence for each hypothesis, not whether
  a blind search finds it.
- **Evidence.** Laplace (a Gaussian at the mode, from the Hessian) and
  importance sampling from that Gaussian. From A07 on, also a variational
  fit, as the paper does (App. B), and importance sampling from it. A
  Laplace estimate is left out where the fit has no true peak (the Hessian
  had to be floored).
- **Thresholds.** Eqn 2 as we read it: the lowest stimulus value run plus
  the area under the posterior probability of one source, over the range
  run ([methods.md §4.2](../docs/methods.md#42-thresholds)):

  $$
  \tau = v_{\min} + \int_{v_{\min}}^{v_{\max}} p(\text{one source} \mid \mathbf{y}(v))\, dv,
  $$

  where $v$ is the stimulus parameter swept (mistuning in % of f0, or
  onset asynchrony in ms) and $\mathbf{y}(v)$ the cochleagram of the
  stimulus at $v$. When one source wins everywhere, $\tau = v_{\max}$,
  reported as not measurable ("n.m."). Where noted, also the rule in
  BASS's analysis code.

### The groups

- **A, mistuned harmonic (milestone (a)).** Reproduce the paper's Fig. 7D.
  A complex tone (f0 100, 200 or 400 Hz, equal 60 dB harmonics, 400 ms)
  with harmonic 1, 2 or 3 mistuned by 0 to 50% of f0. Hypotheses: one
  harmonic source, or a harmonic source plus a whistle at the mistuned
  component. A01 to A05 add BASS's details one at a time, to find what makes
  the thresholds match. A06 runs BASS itself, A07 checks the evidence
  method, and A08 repeats A07 over ten seeds. All of them, with T01, are on
  one page, [Mistuned harmonic](mistuned-harmonic.md), with every step's
  thresholds in one table and one plot.
- **B, two simultaneous notes (milestone (b)).** Not in the paper. A
  200 Hz note with a second note a tritone, a just fifth or an octave
  above, starting 0 to 240 ms later. Hypotheses: one harmonic source, two,
  or one plus whistles. The question is whether the model hears two notes
  and how much onset asynchrony it needs. All on one page, [Two notes](two-notes.md).
- **R, source and room.** Not in the paper. One noise-like source in one
  room. A different model: the source is a Gaussian spectrogram
  (McDermott, Wrobleski & Oxenham, 2011), the room is a band-by-band
  exponential decay (RT60) with direct sound, and the likelihood is on band
  power in 10 ms blocks. The question is whether RT60 and the source can
  be told apart from one sound (R01), and what the model hears in rooms
  that break its assumptions (R02). Both on one page,
  [Source and room](source-room.md).
- **C, scene grammar (milestone (c)).** The model grows toward the
  paper's full grammar (several events per source, inferred
  Gaussian-process hyperparameters) and is rerun on A and B, then on the
  paper's further experiments, starting with ABA streaming. C01 (inferred
  Gaussian-process settings) is on the [Two notes](two-notes.md#c01) page;
  C02 (ABA streaming) and C03 (search over structures) are on one page,
  [Scene grammar](scene-grammar.md).
- **O, online inference.** The same scene model, with the evidence
  accumulated window by window as the sound arrives, as a listener hears
  it. O01 checks it against batch fits on the buildup of streaming
  (Fig. 8F), O02 makes it faster, and O03 asks whether streaming resets
  after a silence, as it does for listeners. All on one page,
  [Online inference](online.md).
- **P, relative pitch.** Not in the paper. Shepard (1964) tones, whose
  components are an octave apart: what one tone is heard as (P01, P05, P02,
  P06), and whether the step between two is heard as up or down (P03, P08),
  compared with Shepard's listeners (P09, P11, P12). The options these
  needed are rechecked on earlier experiments (P07, P10, P13). On three
  pages: [Shepard tones](shepard-one-tone.md),
  [Shepard pairs](shepard-pairs.md) and
  [Relative-pitch options](relative-pitch-options.md).
- **N, other species.** Not in the paper. The same engine with another
  species as the listener, starting with European starlings: Itatani &
  Klump's (2014) ABA stimuli heard through the human front end (N01, a
  baseline), and the birds' time-shift task, where a delayed B tone must be
  detected after a regular background (N03). Both on one page,
  [Starlings](starlings.md).
- **T, timing in the likelihood.** Not in the paper. A correlogram term
  added to the cochleagram's likelihood, and a linear control that carries
  fine frequency but no timing, on the mistuned harmonic against listeners
  (T01, on the [Mistuned harmonic](mistuned-harmonic.md#t01) page).

## Reference tests

Nine of these results are the model's **reference tests**
([model-testing.md, decision G2](../docs/design/model-testing.md#3-the-reference-tests-g2-g3)):
each has listener data and a pass rule written before any rerun, and all
nine are rerun after every change to the model (design G3: a change is
kept only if no pass becomes a miss). "Today" is the
verdict of `python -m sonore_infer analyze <ID>` on the latest full run of
the test's recipe on the default model (design model-library K3); the run's
outputs and analysis are in `results/data/<ID>/full/`. Rows not yet rerun
as recipes keep model-testing.md's reading of the older result, marked
"(older run)".

| # | Result | Pass rule (in short) | Today |
| --- | --- | --- | --- |
| 1 | Mistuned harmonic, 4 conditions ([A08](mistuned-harmonic.md#a08)) | Thresholds in listeners' rank order (Spearman), and 100 Hz harmonic 1 within 2x of listeners' 1–5% | **Miss** (2026-12-09: 100 Hz harmonic 1 at 27.1%; rank correlation 0.80; [analysis](data/A08/full/analysis.md)) |
| 2 | ABA streaming ([C02](scene-grammar.md#c02)) | One stream at 1 semitone, two from 6 up | Pass (2026-12-08: log odds −17 to −21 at 1 semitone, +90 to +98 at 6; [analysis](data/C02/full/analysis.md)) |
| 3 | Buildup of streaming ([O01](online.md#o01)) | Log odds rise over the first seconds at 4 and 8 semitones | Pass (older run) |
| 4 | Reset after silence ([O03](online.md#o03)) | After 1 s of silence, the log odds start again from where a fresh sequence starts | **Miss** for the model; pass only with E12's reset rule, an option (older run) |
| 5 | ABA at 0 semitones stays one stream (no page yet) | Log odds negative after 60 triplets (about 19 s) | **Projected miss** (an estimate from the timing prior alone; not yet run) |
| 6 | Shepard pairs ([P12](shepard-pairs.md#p12)) | P(up) at 5 steps within 0.1 of Group I's 0.53, and at most half of the 90 pairs at exactly 0 or 1 | **Miss** (2026-12-11: P(up) at 5 steps 0.40; 62 of 90 pairs at 0 or 1; [analysis](data/P12/full/analysis.md)) |
| 7 | Two notes ([B04](two-notes.md#b04)) | Two notes for the fifth and tritones starting together, one for the octave | Pass (2026-12-09, all 10 seeds; a sanity check: no graded listener data; [analysis](data/B04/full/analysis.md)) |
| 8 | One Shepard tone ([P01](shepard-one-tone.md#p01)) | One harmonic source preferred over separate whistles | **Miss** (2026-12-08: whistles win at 2 of 10 tones, 6 and 7; [analysis](data/P01/full/analysis.md)) |
| 9 | Starlings' time-shift task ([N03](starlings.md#n03)) | 6-semitone threshold within 2x of the birds' 14 ms | **Miss** (46 ms) (older run) |

## Experiments

| ID | Experiment | Paper target | Status | Result in one line |
| --- | --- | --- | --- | --- |
| [A01](mistuned-harmonic.md#a01) | Mistuned harmonic, gammatone cochleagram | Fig. 7D, App. C.6 | done | Thresholds 2.5–15.4%, below the paper's model |
| [A02](mistuned-harmonic.md#a02) | + BASS's FFT cochleagram | Fig. 7D | done | Most of the gap closes; 100 Hz h2/h3 near 40% |
| [A03](mistuned-harmonic.md#a03) | + whistle onset and duration inferred | Fig. 7D | done | 7 of 9 conditions near the paper; 100/1 and 200/2 still low |
| [A04](mistuned-harmonic.md#a04) | + BASS's uncalibrated channel gain | Fig. 7D | done | 100/1 rises from 15.0 to 23.5% |
| [A05](mistuned-harmonic.md#a05) | + f0 and level trajectories, harmonic timing (full model) | Fig. 7D | done | 100/1 26.6% (paper about 45), 200/2 15.7% (about 20) |
| [A06](mistuned-harmonic.md#a06) | BASS's own code on two conditions | Fig. 7D | done | 200/2 gap was the threshold rule; 100/1 is a model gap |
| [A07](mistuned-harmonic.md#a07) | Variational evidence on the full model | Fig. 7D, App. B | done | Same thresholds as Laplace on 4 conditions |
| [A08](mistuned-harmonic.md#a08) | A07 over ten seeds | Fig. 7D | done | No threshold changes; 100/1 gap is not seed noise |
| [B01](two-notes.md#b01) | Two simultaneous notes, Laplace evidence | none (closest: §3.1.2) | superseded by B02 | Octave margins within Laplace's own noise |
| [B02](two-notes.md#b02) | Two simultaneous notes, variational evidence | none (closest: §3.1.2) | done | Tritones and fifth: two notes; octave: one, up to 240 ms |
| [B03](two-notes.md#b03) | Octave with likelihood SD 5 dB | none | done | Still one source up to 240 ms; odds rise faster |
| [B04](two-notes.md#b04) | B02 over seeds (5 on close cases, then 10 on all) | none | done | Every sign unchanged; seed SD 1–5 |
| [C01](two-notes.md#c01) | GP sigma and lengthscale inferred (100/1 and octave) | Fig. 7D, Table A.2 | done | 100/1 still 25%; octave still one source |
| [C02](scene-grammar.md#c02) | ABA sequences, one stream or two (30 stimuli) | Fig. 8D, App. C.10 | map done; seeds 0–4 on the 2 cells under 10 | One stream at 1 semitone, two from 3 up (paper: from about 6) |
| [C03](scene-grammar.md#c03) | Search over structures from detected events | App. B.2 | first pass on 4 (b) and 3 ABA stimuli; five f0 starts added | Same structure as enumeration on 7 of 7 stimuli with five f0 starts; with one start, the just fifth at 0 ms came out as a note and a whistle |
| [N01](starlings.md#n01) | Starlings' ABA stimuli (Itatani & Klump 2014), human front end, A at 0.5, 1 and 2 kHz | none (Itatani & Klump 2014, Fig. 1B) | first pass, seed 0; a baseline, not a prediction | One stream at 0 semitones, two at 6 and 12 at every A (margins 23 or more), as expected; the log odds do not rise consistently from 6 to 12 as the birds' thresholds do |
| [N03](starlings.md#n03) | Starlings' time-shift task (Itatani & Klump 2014): a regular background, then a delayed B tone, scored online by the rhythm prior | none (Itatani & Klump 2014, Fig. 1B) | first pass, online check on 6 stimuli | With 7 s of history, the model's delay threshold at 6 semitones is about 46 ms against the birds' 14 ms (a miss); the online fits match the closed form |
| [O01](online.md#o01) | Buildup of streaming, batch and online | Fig. 8F, App. C.11 | first pass, sweeps | Converged batch odds rise with triplets; online with per-window convergence reproduces them in one pass; the lag, not the window, sets the slope |
| [O02](online.md#o02) | Faster online inference | none (cost; checked against O01) | S1, S2, S4 checked; S3 dropped; S5 measured; stopping-rule sweep run | Rendering each event over its span (S1) and the evidence every 0.5 s (S2) keep the log odds within 1.2 of O01 in a seventh of the time, and summarizing the past (S4) changes no answer; L-BFGS (S3) failed online and was dropped |
| [O03](online.md#o03) | Reset of streaming after silence (Beauvois & Meddis 1997; Cusack et al. 2004, Exp. 3), online | none (listening studies) | first pass, one run each; Cusack 10 s gaps not run | Without a reset, both studies come out wrong, because the rhythm prior carries the lean of the first sequence across the silence; with E12's reset rule (decision and sources cleared after 0.5 s of silence) the second sequence builds up as a fresh one does at 6 semitones, and at 4 semitones within 3.5 of a fresh one once both are fitted with 6000 Adam steps |
| [P01](shepard-one-tone.md#p01) | One Shepard tone alone: one tone or whistles, which octave | none (Shepard 1964 §I) | first pass, one seed | Whistles win by 9–20 at 7 of 10 tones, within noise at the other 3; the octave read is set by the 87.5 Hz f0 prior floor; search finds a tone plus a whistle better still |
| [P02](shepard-one-tone.md#p02) | Octave against minor-third spacing | none (Shepard 1964 §V) | first pass, one seed, 2 tones | Minor-third complex heard as one low tone by about 270: Shepard's contrast backwards |
| [P03](shepard-pairs.md#p03) | All 90 pairs of Shepard tones: P(up) against steps clockwise and by starting tone, sparse spectra and a 30 Hz floor | none (Shepard 1964 Fig. 3) | first pass, one seed | Shorter way round at 1–2 and 6–9 steps; crossover early on average (P(up) 0.24 at 5 steps vs listeners 0.53) and moves with the starting tone (after 2 to 5 steps); P(up) 0 or 1 in 81 of 90 pairs |
| [P05](shepard-one-tone.md#p05) | P01 with sparse harmonic spectra and a 30 Hz floor | none (Shepard 1964 §I) | first pass, one seed | One tone at all 10 tones, whistles 26–55 behind; the octave read is the component between 52 and 104 Hz, so it drops an octave between tones 5 and 6 |
| [P06](shepard-one-tone.md#p06) | P02 with sparse harmonic spectra and a 30 Hz floor | none (Shepard 1964 §V) | first pass, one seed, 2 tones | Minor-third complex still one low tone, about 100 ahead of a chord of four tones |
| [P07](relative-pitch-options.md#p07) | Mistuned harmonic (100/1, 200/2) and two notes (octave, fifth at 0 ms) with sparse spectra and a 30 Hz floor | Fig. 7D; none for two notes | first pass, one seed | Thresholds 25 to 22% (100/1), 12.5% unchanged (200/2); the just fifth flips to one tone at 100 Hz, by 12.7; octave unchanged |
| [P08](shepard-pairs.md#p08) | P03's 30 pairs 3–5 steps apart with the first tone also heard an octave down or up | none (Shepard 1964 Fig. 3) | first pass, one seed | P03's starting-tone effect at 3–4 steps came from the single reading: every tone now goes up at 1–4 steps; the half octave still varies by starting tone (up from tones 5–7); mean P(up) at 5 steps 0.37 vs listeners 0.53 |
| [P09](shepard-pairs.md#p09) | Decision noise and lapse on the model's log odds, fitted to Shepard's Groups I and III, with guards against overfitting | none (Shepard 1964 Fig. 3, §IV) | first pass, one seed | For Group I, a curve in steps alone fits better than the model's log odds with decision noise (by 46 in log likelihood, 64 held out): the model's crossover is too sharp, set by faint energy in the lowest channels (20 to 51 Hz); Group III is mostly guessing |
| [P10](relative-pitch-options.md#p10) | P07's mistuned harmonic and two notes, and ABA at 1, 3 and 6 semitones, with a hearing threshold and spectral dominance | Fig. 7D, Fig. 8D; none for two notes | first pass, one seed | ABA, two notes and 200/2 unchanged (within 5.4); at 100/1 two sources are never preferred up to 30% (P07: 22.4%), further from listeners; dominance alone does the same |
| [P11](shepard-pairs.md#p11) | Group III's errors at small steps (and its rise at 9 steps) as noise on the heard interval, after the scene model | none (Shepard 1964 Fig. 3, §IV) | first pass, seed 0, rechecked on seeds 0 to 2 (P12) | Noise on the heard interval, SD 1.95 steps (about 2.3 semitones) and no scene model, fits Group III best (held-out log likelihood −738.3 against P09's −749.7) and gives its dip at 1 step and rise at 9; Group I has no such noise |
| [P12](shepard-pairs.md#p12) | P09's 90 pairs with both options, on seeds 0 to 2 (PC), and P09's and P11's fits again | none (Shepard 1964 Fig. 3, §IV) | done, three seeds | Log odds vary by about 3 per pair across seeds (up to 9.6); Group I's model fit is 13 to 26 behind the curve in steps (P09's seed: 12), crossover early on every seed (0.40 to 0.43 at 5 steps); Group III and P11's finding unchanged |
| [P13](relative-pitch-options.md#p13) | P07's mistuned harmonic and two notes, and ABA at 1, 3 and 6 semitones, with the 30 Hz floor or the threshold of hearing alone | Fig. 7D, Fig. 8D; none for two notes | first pass, one seed | The 30 Hz floor changes nothing (same modes; Laplace within 0.1); the threshold of hearing changes only 100/1, where two sources are never preferred up to 30%, as with dominance |
| [R01](source-room.md#r01) | Source and room (RT60) from one sound | none in this paper | done | RT60 within 3%; 90% intervals cover 66% (overconfident) |
| [R02](source-room.md#r02) | Atypical rooms, exponential room model | none in this paper | done | Biased like T20 × 3; time-reversed rooms do not fit |
| [T01](mistuned-harmonic.md#t01) | Mistuned harmonic with a correlogram term (rectified, and linear control), σ_r fitted at 200/1 | none (listeners of Fig. 7D) | first pass, one seed; P06 not run | Both correlogram terms bring the held-out 200 and 400 Hz thresholds to 1–4% of f0 (listeners 1.3–1.9%; cochleagram alone 4–13%) but not 100 Hz harmonics 2 and 3 (7.5% or more against 2–3%); the linear control does as well, so the gain is not shown to come from timing, and variational evidence on 4 conditions keeps every sign but one unreliable in-tune row |

## Planned

Experiments agreed on but not yet run. Each has, or gets, a design
document with its decisions for Cho before any run.

- **Order effects in streaming** (design accepted 2026-10-28, decisions
  E1 to E7: [order-effects.md](../docs/design/order-effects.md)). Reset
  after silence done as [O03](online.md#o03), first pass. Next: the
  context of the previous trial, which the model is expected to get wrong
  (assimilation where listeners show contrast), once Snyder et al. (2008)
  can be obtained. Later: attention as a gate on what is integrated
  (E7 (D)), tested on Carlyon et al. (2001), Experiment 1.
- **Relative pitch from Shepard tones** (design
  [relative-pitch.md](../docs/design/relative-pitch.md) and its five
  follow-ups, decisions P1 to P27; done as P01 to P13). Next: the
  crossover of P(up) that comes too early, P(up) 0.40 to 0.43 at 5 steps
  on every seed against Group I's 0.53 ([P12](shepard-pairs.md#p12);
  reference test 6). The sparse-spectra, threshold-of-hearing and
  dominance options stay off by default (decision P13, 2026-11-05): each
  makes an earlier result worse (P07, P10, P13). The 30 Hz floor is the
  default since 2026-11-06.
- **ABA margins against graded listener data.** C02's log odds are far
  larger than the paper's (up to +217); whether that matters is deferred
  until graded listener data are compared (the "Against the paper"
  section below).
- **Timing in the likelihood** (Cho, 2026-10-18; design accepted
  2026-12-01, decisions T1 to T7:
  [timing-likelihood.md](../docs/design/timing-likelihood.md)). First
  pass on the mistuned harmonic done as [T01](mistuned-harmonic.md#t01);
  next: P06's minor-third complex and P05 as a no-harm check. The likelihood compares
  BASS's cochleagram: 64 half-ERB channels from a magnitude spectrum,
  25 ms windows every 10 ms. It keeps no phase, so no phase locking,
  temporal fine structure or interaural time differences, and it smooths
  envelope modulation above a few tens of Hz. The paper lowered a
  modulation cutoff from 50 to 10 Hz for this reason [App. C.4] and puts
  periodic notes heard as noise down to the cochleagram's poor
  periodicity resolution [Fig. G.7]. The question is whether a likelihood
  that keeps periodicity changes what the model hears.
  - *Candidates:* a correlogram (per-channel autocorrelation), envelope
    modulation channels, or fine structure itself. Only the last makes each
    harmonic's phase a latent to infer.
  - *Likely test cases:* pitch from unresolved harmonics; the 100 Hz
    mistuned-harmonic gap of A05 to A08 (whether it is related is not
    checked); co-modulation masking release at the original 50 Hz cutoff;
    interaural time differences.

- **Priors from natural sound: the corpus pilot** (design accepted
  2026-12-05, decisions G4 to G11 and G13:
  [sound-statistics.md](../docs/design/sound-statistics.md)). Measure the
  prior on event timing (how long a source's events and rests are, and how
  regular) from four corpora (speech, music, everyday sounds, birdsong),
  fitted on half of each and tested on the other half, then rerun the
  reference tests with it. Next after that (G13): the number of sources
  and how long each lasts.
- **Reference tests as recipes** (design accepted 2026-12-05, decisions
  K1 to K10: [model-library.md](../docs/design/model-library.md), §3
  steps 5 and 6). Each of the nine reference tests above becomes a recipe
  that reruns it on the default model and checks its pass rule, starting
  with B04.

## Against the paper

Where our results match Cusimano et al. (2024), where they differ, and
which differences we chose not to chase. Our code, seeds and machines
differ from the paper's, and BASS's code cannot be copied, so matching the
paper is not a goal in itself; listeners are the reference. A difference
is chased only if it is larger than seed and machine noise (seed SD 1–5 in
[B04](two-notes.md#b04) and [A08](mistuned-harmonic.md#a08), a few more between
machines) and either suggests our own inference is not doing what we claim,
or changes how the model compares with listeners.

| Comparison | Paper | Ours | Status |
| --- | --- | --- | --- |
| Mistuned harmonic thresholds, 8 of 9 conditions (Fig. 7D) | by eye | within one grid step ([A05](mistuned-harmonic.md#a05)–[A08](mistuned-harmonic.md#a08)) | **matches** |
| Mistuned harmonic, 100 Hz harmonic 1 | about 45% (BASS's code, one seed: 40%) | 25% Eqn 2, 30% BASS's rule ([A08](mistuned-harmonic.md#a08), [C01](two-notes.md#c01)) | **differs, not chased**: listeners are about 1–5%, closer to ours; the cause is in BASS's code, which we cannot copy. With spectral dominance or the threshold of hearing (P19/P20 options, off by default), each alone, two sources are never preferred up to 30% ([P10](relative-pitch-options.md#p10), [P13](relative-pitch-options.md#p13)), further from listeners |
| Threshold rule (Eqn 2) | Eqn 2 as printed; BASS's analysis code uses another rule ([A06](mistuned-harmonic.md#a06)) | both reported | **differs by method**; both kept on every page |
| Evidence method | variational, 250 steps per hypothesis then full fits for the top 5 | Laplace and variational importance ([A07](mistuned-harmonic.md#a07)) | **differs by method**; A07 found the same thresholds by both |
| Gaussian-process sigma and lengthscale inferred (Table A.2) | inferred per sound | inferred in C01 and C02, fixed at Table A.2's medians elsewhere | **matches where inferred**; Table A.2's quartiles imply an f0 lengthscale bound of 0.01 s, not the 0.1 s printed ([C01](two-notes.md#c01)) |
| ABA streaming, sign at 1 and 6–12 semitones (Fig. 8D) | one stream at 1, two from about 6 | the same ([C02](scene-grammar.md#c02)) | **matches** |
| ABA streaming, 3 semitones | slightly one stream (about −5) | two streams (+8 to +13, seeds 0–4) | **differs, not chased**: listeners are near the two-stream boundary there, so neither sign is evidence |
| ABA streaming, size of the log odds and its fall with slower rates | changes little across intervals (its color scale stops at ±20) | up to +217, falling with slower rates | **differs, deferred**: matters only once graded listener data are compared |
| Buildup of streaming (Fig. 8F) | odds rise with triplets | see [O01](online.md#o01) | see that section |
| Search over structures (App. B.2) | learned proposals, no per-stimulus results reported | hand-built detector ([C03](scene-grammar.md#c03)) | **not applicable**: no paper numbers to compare; the test is against our own enumeration |
| Two simultaneous notes (B), source and room (R), order effects (O03) | not in the paper | | **not applicable** |

One check is of our own inference, not of the paper: milestones (a) and (b)
fitted each hypothesis with 300 Adam steps, which in C02 left the one-stream
fit far from its mode. Rerun with fits to convergence (2026-10-15), every
sign and every threshold on the shared grid is unchanged, except 400 Hz
harmonic 3's variational threshold (15.0 to 12.8%); see
[A07](mistuned-harmonic.md#a07) and
[B02](two-notes.md#b02).

## Design documents

The decisions behind these experiments are in the design documents, listed
by direction with their decision numbers in the [design index](../docs/README.md).
Each results page links the ones it follows.

### Paths cited in the design documents

The design documents were written before these pages were in the repository
and cite outputs by their path in the project's working folder. This table
says where each one is now.

| Path cited | Now in |
|---|---|
| `results/two_notes/README.md` | [B01](two-notes.md#b01), [B02](two-notes.md#b02) |
| `results/two_notes/variational/tritone.txt` | [`data/B02/tritone.txt`](data/B02/tritone.txt) |
| `results/two_notes/sigma5/README.md` | [B03](two-notes.md#b03) |
| `results/two_notes/seeds/` | [B04](two-notes.md#b04) |
| `source-reverb/results/recovery_summary.txt` | [`data/R01/recovery_summary.txt`](data/R01/recovery_summary.txt) |
| `source-reverb/results/atypical_rooms_summary.txt` | [`data/R02/atypical_rooms_summary.txt`](data/R02/atypical_rooms_summary.txt) |
| `results/aba/raw/` | [C02](scene-grammar.md#c02), [`data/C02/`](data/C02/) |

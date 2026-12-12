# A noise source for the model — design

<!-- nav: Noise source; group: Model and testing -->

Status: **proposed** (2026-12-12). Decisions U1 to U8 below wait for Cho's
answers; no model code changes until then. The only code in this pull
request is a measurement script, `tools/measurements/noise_fluctuation.py`,
whose numbers decision U4 uses. AI-assisted (Claude); code as of `6a57c69`.
The letter U ("unpitched") is used because D, B, T, C, O, S, E, L, R, P, N,
G, V, M, K, X and W are taken, and H and Q already name a hypothesis and
the Hessian in [methods.md](../methods.md).

**Why.** The model's scenes are built from two kinds of source:
**harmonic** sources (an f0 and its harmonics) and **whistles** (one pure
tone). The paper's model has a third kind, the **noise** source, an
aperiodic sound with a fixed spectral shape and a level that changes over
time [Cusimano et al. 2024, App. A.2, A.5]. Milestone (c) left it out
because none of its stimuli contained noise
([milestone-c C5](milestone-c.md#c5-the-noise-type)). The sound event
detector thread (design sound-statistics G18, PR #180) now runs the
model's search on natural recordings, and there the missing type shows:
the "s" in a LibriSpeech talker's clip, and footsteps, can only be
explained as whistles or harmonic sources, so the scenes the model infers
for them are wrong in kind, and every event count taken from those scenes
inherits the error. Cho asked for the noise source (2026-12-12).

This document says what a noise source is in this model (U1 to U3), how it
is compared with the observation (U4), what it is called in the code (U5),
how the search offers it (U6), and how the nine reference tests are checked
after it is added (U7, U8). The search's onset proposer firing too often on
natural sounds, its wrong f0 candidates and its speed are separate jobs; U6
touches the proposer only where a noise source needs it.

Terms used throughout:

- **Cochleagram**: the model's ear. The sound is cut into 25 ms windows
  every 10 ms, and in each window the level in each of 64 frequency
  channels (20 Hz to 9.4 kHz, spaced 0.54 ERB apart) is read in dB
  (methods.md §1.7). One **cell** is one channel in one window.
- **Likelihood**: how probable the observed cochleagram is given the
  cochleagram the hypothesis renders. Each cell's observed reading is the
  rendered reading plus Gaussian noise with SD $\sigma_y = 10$ dB
  (methods.md §1.6). This "observation noise" is a different thing from a
  noise source.
- **Evidence** of a hypothesis: the probability of the observed
  cochleagram under it, with all its continuous parameters integrated out;
  **log odds** of one hypothesis over another: the difference of their log
  evidences plus the difference of their structure log priors
  (methods.md §3), in nats (natural log units).
- **ERB number**: the frequency scale of the auditory filters; 1 ERB is
  about one auditory filter's width.

## Decisions at a glance

| Decision | Recommended | Alternatives |
|---|---|---|
| U1. Scope of this job | (A) The noise source as the paper defines it, through the model, the hand-written hypotheses, the search and the checks below. No composite sources, no proposer or speed work beyond U6 | (B) Also sources that emit noise and harmonics together (breath on a flute note, a voiced "z") |
| U2. What a noise source is | (A) The paper's: per event, a level trajectory over time; per source, one spectral shape on a 0.3 ERB grid, shared by its events; timing as for the other kinds | (B) The spectral shape on the 64 cochleagram channels instead of the 0.3 ERB grid |
| U3. The numbers of its prior | (A) Table A.2's noise rows, which the paper fitted to recorded sound textures, as part of the "BASS" prior; refitted later by the corpus pilot | (B) Fit our own from corpora before building; (C) set by hand |
| U4. How a noise source enters the likelihood | (C) Render its expected cochleagram (the mean over noise samples), not one fixed noise sample. The paper's fixed sample stays as an option and for listening | (A) One fixed ("frozen") noise sample, as the paper; (B) the average of 8 fixed samples' cochleagrams |
| U5. Its name in the code | (B) Kind `"noise"`; its switches in a new group `model.noise_source`; `model.noise` stays the likelihood's group | (A) Rename `model.noise` to `model.likelihood` and use `model.noise` for the source |
| U6. How the search offers noise | (B) As the paper: one quiet background noise over the whole sound in the first round, and one more explanation per onset: "a noise event" | (A) Hand-written hypotheses only; (C) a new noise detector with its own threshold |
| U7. Checking the nine reference tests | (B) Check that every stored quick result is unchanged, then fit noise alternatives at the quick budget for each test; rerun a test in full only if a noise alternative wins or comes within 3 nats | (A) The unchanged-results check only; (C) full reruns of all nine with noise hypotheses added |
| U8. First checks of the noise source itself | (A) Three synthetic checks with written pass rules, then the motivating natural clips (the "s", footsteps), reported and not used to set any number | (B) Natural clips only |

## U1. Scope of this job

**Options.** (A) Build the paper's noise source and everything needed to
use it: its renderer, its prior, its switches in the `Model` value, its
rows in methods.md, its place in hand-written hypotheses and in the
search, and the checks of U7 and U8. (B) Also build **composite sources**,
one source that emits a noise and a harmonic sound together, which the
paper proposes for breath noise on a flute note [paper §4.3.1, Fig. G.2]
and which a voiced fricative such as "z" would need.

**Recommendation: (A).** The paper's three kinds are what the reference
tests and the paper's own comparisons assume; composite sources are a new
part of the model with no fitted prior and no listener data chosen to test
them yet, so under model-testing G1 they need their own design and their
own reason. Without them a voiced "z" is explained as a harmonic source
plus a separate noise source, which is the paper's behaviour too.

## U2. What a noise source is

A noise source, as the paper defines it [App. A.2, A.5, Table A.2]:

- **Events and timing.** Like the other kinds: $m_i$ events, each with an
  onset and a duration, under the same normal-gamma timing prior
  (methods.md §1.2).
- **Level trajectory** $a_{ij}(t)$, in dB, per event: a Gaussian process
  over time on the 10 ms grid, with the squared-exponential kernel plus
  the non-stationary term that lets each event of a source differ
  (paper Eqn A.17), as for the other kinds' levels. Its mean
  $\mu_a$ is uniform over 0 to 80 dB.
- **Spectral shape** $H_i(\omega)$, in dB, per source, shared by all its
  events: a Gaussian process over frequency $\omega$ in ERB number, sampled
  on a grid 0.3 ERB apart, with mean 0 dB and an **Ornstein-Uhlenbeck
  (OU) kernel**, $k(\omega_1, \omega_2) = \sigma_H^2 \exp(-|\omega_1 -
  \omega_2| / \ell_H)$. The paper chose the OU kernel because it, unlike
  the squared-exponential kernel of a harmonic source's spectrum, allows
  sharp edges, and band-limited noises with sharp cut-offs are common
  [App. A.2]. Over our cochleagram's range (0.78 to 35.2 ERB number) the
  grid has 115 points.
- **Waveform.** Pink noise (power falling by 3 dB per octave), multiplied
  in each 10 ms step by the level trajectory, then filtered in the
  frequency domain by half-overlapping cosine-shaped bands, one per grid
  point, each scaled by $H_i$ at its point [App. A.5]. The paper's noise
  sample is fixed by a seed so the waveform is a differentiable function
  of $a$ and $H$ ("frozen"). With $H = 0$ dB everywhere, we define the
  level so that the waveform's RMS is $a(t)$ in dB re the model's
  reference RMS ($10^{-6}$, as for the other kinds). Whether the paper's
  code normalizes the same way is not checked: it would change only which
  levels the uniform 0 to 80 dB range of $\mu_a$ covers.

**Options.** (A) The above. (B) Sample $H_i$ on the 64 cochleagram
channels' center frequencies (0.54 ERB apart) instead of every 0.3 ERB.
A Gaussian process sampled at fewer points is the same prior restricted to
those points, so (B) changes no prior probability, only the spectral
detail the renderer can draw (an edge would be spread over about 0.5 ERB
more) and the number of parameters (64 instead of 115 per source).

**Recommendation: (A).** It is the paper's, and the saving of (B) is
small next to the other costs: a one-second noise event adds 115 spectrum
values and 100 level values, about 215 parameters, to a hypothesis; a
harmonic source at 200 Hz has about 224 (methods.md "What inference
actually does"). If the Hessians these add make Laplace or the variational
fit too slow, (B) is the first saving to measure.

## U3. The numbers of its prior

The noise rows of Table A.2. Each kernel parameter has a truncated prior
on its inverse softplus, read as in decision C3 and checked by
`tools/measurements/table_a2_quartiles.py` (which reproduces the table's
quartiles for these rows under the softplus reading):

| Quantity | Kernel | Prior (normal on inverse softplus, mean and scale) | Bounds | Table's quartiles Q1 / Q2 / Q3 | Fixed value when not inferred (Q2) |
|---|---|---|---|---|---|
| Level SD $\sigma_a$ | SE + non-stationary | 1.0, 0.81 | 0.1–50 dB | 0.80 / 1.3 / 2.0 dB | 1.3 dB |
| Level lengthscale $\ell_a$ | | −5.1, 2.4 | 0.01–10 s | 0.022 / 0.05 / 0.16 s | 0.05 s |
| Non-stationary weight $\beta_a$ | | set by hand to 1.0 (the textures had one event each) | | | 1.0 |
| Spectrum SD $\sigma_H$ | OU | 8.4, 1.3 | 0.1–50 dB | 7.4 / 8.4 / 9.5 dB | 8.4 dB |
| Spectrum lengthscale $\ell_H$ | | 16, 6e-3 | 0.1–33 ERB | 16.0 / 16.5 / 17.0 ERB | 16.5 ERB |
| Diagonal jitter $\epsilon$ | | 0.5 (both) | | | |

The paper fitted these to about one minute of two-second clips from the
sound-texture set of McDermott & Simoncelli (2011), choosing clips that
were plainly aperiodic, by variational inference with one noise source
per clip [App. A.3]. The type prior needs no change: it is already
uniform over noise, harmonic and whistle, so every existing hypothesis's
structure prior already includes the factor 1/3 per source that a world
with three kinds gives (`priors.log_prior_structure`, methods.md §1.1).

**Options.** (A) Use Table A.2's numbers now, in the "BASS (Tables
A.1-A.2)" `Priors` value, and refit them in the corpus pilot, from noises
in FSD50K and the fricatives of LibriSpeech (design sound-statistics G4 to
G11). (B) Fit our own from corpora first, then build. (C) Set them by
hand.

**Recommendation: (A).** They were fitted to recorded sounds, which is
what model-testing G1 asks of a prior; (B) would hold up the first use by
the whole corpus pilot; (C) is what G1 rules out. Two things the numbers
may get wrong are listed under "Foreseen problems" and are questions for
the refit, not reasons to change the numbers now.

## U4. How a noise source enters the likelihood

**The problem.** A recorded noise is a random signal: two noises with the
same spectrum and level give cochleagrams that differ cell by cell,
because each cell is the level of a random signal in one channel over 25
ms. A renderer built on one fixed noise sample, as the paper's is, can
match the observed noise's spectrum and level but never its particular
fluctuations, so the likelihood charges every noise hypothesis for a
mismatch that no setting of its parameters can remove. A harmonic source
or a whistle has no such charge, because its rendered cochleagram is the
same for every sample.

**Measured** with `tools/measurements/noise_fluctuation.py` (default ear,
`Model.default()`; 1 s noises at 70 dB; 340 independent noise samples;
likelihood SD 10 dB). The table gives the root mean square over channels
of the SD, over cells, of the difference in dB between one sample's
cochleagram and a prediction, and the average log likelihood that
difference costs per second of noise ($d^2 / (2 \sigma_y^2)$ per cell,
summed over 64 channels and 100 windows):

| Prediction of a pink noise's cochleagram | Mismatch SD | Log-likelihood cost per second |
|---|---|---|
| Another frozen sample (the paper's renderer) | 4.27 dB | 584 nats |
| Mean, cell by cell, of 2 / 4 / 8 / 16 other samples | 3.70 / 3.38 / 3.20 / 3.11 dB | 438 / 365 / 329 / 309 nats |
| The mean cochleagram (over all 340 samples) | 3.02 dB | 291 nats |

The 291 nats are the part no deterministic prediction can avoid (the
observed noise's own fluctuation). The frozen sample costs 293 nats more
per second of broadband noise, so it lowers the log odds of a noise
hypothesis against a hypothesis without noise by about that much. The
excess is largest in the low channels (7.9 dB against 5.6 dB at 20 Hz;
1.7 against 1.2 at 9.4 kHz), where each channel is narrow relative to the
25 ms window. For a high-pass noise above 3 kHz, a stand-in for "s", the
costs are 52 against 26 nats per second, so a 100 ms "s" carries about 3
nats of excess. Where both hypotheses being compared contain the same
noise (a tone in noise, present or absent), the excess is about the same
on both sides and mostly cancels; where a noise source competes with
tones for the same sound (the "s" as noise or as whistles; footsteps), it
does not cancel.

**Options.**

- (A) **One frozen sample**, as the paper. Matches the paper; carries the
  excess above.
- (B) **Average of $K$ frozen samples**: render the scene $K$ times with
  $K$ fixed noise samples and compare the observation with the mean of the
  $K$ cochleagrams. With $K = 8$, the excess falls from 293 to 38 nats per
  second of pink noise (table above); every hypothesis with a noise source
  costs about $K$ times as much to render and pass through the ear.
- (C) **Expected cochleagram**: compute the noise source's contribution as
  the expected power its spectrum and level put into each FFT bin of each
  window, add it to the power of the scene's tones in the same bins, and
  pool as the ear does; then add a fixed correction per channel, measured
  once, from the level of the mean power to the mean of the dB readings.
  No noise sample is drawn, so there is nothing to mismatch beyond the
  observed noise's own fluctuation. It is about as cheap as rendering a
  whistle. It is a departure from the paper, and adding powers ignores how
  a tone and a noise in the same bin interfere, which averages to zero
  over noise samples but not in one window; it is written for the FFT ear
  only, so with the gammatone ear or the correlogram term the code stops
  with an error until those are written (rather than falling back to
  another renderer without saying so).

**Recommendation: (C)**, with (A) kept as the option
`model.noise_source.render = "frozen"`, set by `Model.bass()`, and used to
make sounds to listen to. Under the paper-matching rule (results/README.md,
"Against the paper"), this difference changes how we compare with
listeners wherever noise and tones compete for one sound, which is the
case the detector needs. (C) is used only after it passes this check,
written now: for pink and high-pass noise at 70 dB, and for a 1 kHz tone at
−10, 0 and +10 dB relative to pink noise, the cost of (C)'s prediction
against 340 sampled noises must be at most the mean cochleagram's cost
plus 10% of the frozen sample's excess (for pink noise alone: at most 291
+ 29 = 320 nats per second). If (C) fails, (B) with $K = 8$ is the
fallback, and I come back to you before using it.

## U5. Its name in the code

`Model.noise` already exists: it is the group of the likelihood's switches
(`sigma_db`, `dominance`, `correlogram`, `sigma_r`), named for the
observation noise.

**Options.** (A) Rename that group to `model.likelihood` and use
`model.noise` for the noise source. (B) Keep `model.noise`; name the
source kind `"noise"` (as the paper and `priors.SOURCE_TYPES` already do),
its class `Noise` in `scene.py`, and its switches a new group
`model.noise_source` (fields `render` and `infer_kernel`), with
`Model.make_noise_source(...)` building it as `harmonic_source` and
`whistle_source` do.

**Recommendation: (B).** Every stored run's record (the `# run:` line of
model-library K5) writes the model's fields by group name, so renaming
`model.noise` would make every stored record name a group that no longer
exists, and `verify` would need a translation. The cost of (B) is two
meanings of "noise" in the code; methods.md and the docstrings will say
"observation noise" and "noise source" every time.

## U6. How the search offers noise

The search (methods.md §3, design C9) builds hypotheses from candidate
events that `detect.py` reads off the cochleagram: at each onset it offers
alternative explanations, all peaks as whistles or one or two harmonic
sources. Today no explanation contains noise.

**Options.**

- (A) Offer no noise in the search; noise only in hand-written
  hypotheses.
- (B) As the paper's search [App. B.2.2]: in the first round add one
  candidate **background noise**, quiet, lasting the whole sound; and at
  each onset add one more explanation, "a noise event", lasting the onset
  group's duration, its starting spectrum the group's rise pattern (the
  level each channel rises by at the onset, which `detect.py` already
  computes). Cleanup's "change a source's kind" then includes noise.
- (C) A new detector of noise-like onsets (for example, a flatness rule
  on the rise pattern) that offers noise only there.

**Recommendation: (B).** It adds no threshold: every onset gets the noise
explanation and the evidence decides, so nothing new needs to be chosen
by hand (model-testing G1). It costs more fits: one more explanation per
onset group raises the number of hypotheses each round by up to the share
that explanation adds (for an onset with three explanations today, a
third more). The search is already too slow on natural sounds; that is the
speed job's problem, and (B) makes its measurements include noise. (C)
would add a hand-set rule of the kind the corpus work is trying to retire.

## U7. Checking the nine reference tests

Adding a source kind changes no number of an existing hypothesis: the
structure prior already counts three kinds (U3), and the reference tests'
hypotheses are written by hand (recipes) and contain no noise. What it
can change is the verdict, if a hypothesis with noise, which the model now
allows, explains a test stimulus better than the hypotheses the test
compares.

**Options.**

- (A) Check only that nothing changed: `python -m sonore_infer verify
  --quick` on all nine recipes, against the stored quick references,
  must be identical on the machine that made them (the cloud).
- (B) (A), then, for each test, fit **noise alternatives** at the quick
  budget on a fixed sample of its conditions (both ends of each sweep and
  one in the middle, as for Stimuli sections): (i) the whole stimulus as
  one noise source; (ii) each hypothesis of the test with each whistle
  replaced by a noise event of the same timing (the mistuned harmonic
  heard out as a narrow noise instead of a tone, for example). Report each
  alternative's log odds against the best hypothesis the test compares.
  If one wins, or comes within 3 nats (the agreement limit of
  evidence-check X6), rerun that test in full with the alternative added,
  on Cho's PC when it is free, and record the verdict as changed or not on
  model-testing.md's table.
- (C) Add noise hypotheses to all nine recipes and rerun everything in
  full: days of the PC's time, most of it to confirm that a noise
  explanation of a pure tone loses.

**Recommendation: (B).** (A) shows the code change is clean but not that
the tests' answers survive a model with more kinds of explanation; (C)
spends days where (B) will show which tests, if any, need it. The 3 nats
limit is the one evidence-check X6 already set for an estimate to count
as agreeing, so it is not a new number.

## U8. First checks of the noise source itself

**Options.** (A) Before any natural sound, three synthetic checks, each
with a pass rule written now, then the motivating natural clips:

1. **Noise alone.** A 300 ms pink noise burst at 70 dB: one noise source
   must beat the best explanation without noise (whistles or a harmonic
   source found by the search) by log odds above 0.
2. **Tone alone.** A 300 ms 1 kHz tone at 70 dB: one whistle must beat
   one noise source by log odds above 0 (a narrowband noise must not take
   over pure tones).
3. **Tone in noise.** The 1 kHz tone 20 dB above the noise's level in
   the tone's channel, inside a longer noise: "noise plus whistle" must
   beat "noise alone".

Then the clips that motivated this job, from the detector thread's
listening sheet: talker 2's "s" (LibriSpeech, 0.6 to 1.6 s of the clip)
and a footsteps clip (FSD50K). Their inferred scenes are reported (does
the "s" become a noise source; how many events the footsteps give), and
no number of the model or the search is set from them.

(B) Go straight to the natural clips.

**Recommendation: (A).** The synthetic checks separate "the noise source
works" from "natural sounds are hard"; the natural clips alone would mix
the two. Following listening-samples V9, the three synthetic stimuli are
made with `tools/samples/preview_stimulus.py` and put in this document for
Cho to listen to before they are run.

## Foreseen problems

- **Fricative spectra against the OU prior.** An "s" has little energy
  below about 3 kHz. With the level trajectory free, the spectrum must
  still fall by tens of dB from the high channels to the low ones, and the
  OU prior with $\sigma_H = 8.4$ dB makes deviations of more than about
  $2\sigma_H$ (17 dB) from its 0 dB mean improbable. The noise source may
  fit an "s" poorly, or prefer to leave the low channels unexplained at the
  ear's 20 dB floor. That would be a finding about Table A.2's textures
  as a prior for speech, for the corpus refit (U3), not a reason to set
  $\sigma_H$ by hand.
- **The level and the spectrum's mean trade off.** Raising $a$ by some dB
  and lowering $H$ everywhere by the same amount gives the same sound.
  Only the priors (the uniform 0 to 80 dB on $\mu_a$, the 0 dB mean of $H$)
  separate them, so the posterior is long and thin in that direction,
  which is where Laplace's Gaussian and the variational fit have done
  worst before (the floored Hessian eigenvalues of methods.md "What
  inference actually does"). U7 and U8 will show whether it matters.
- **Two textures heard as two.** The paper's model explained a mixture of
  two overlapping textures (running water and brushing teeth) as one noise
  source where listeners hear two [paper §4.3.2]. This model will do the
  same; nothing here addresses it.
- **Online inference and the MCMC check.** The online code renders only
  from a start sample onwards (online-speed S4) and the MCMC check uses
  `Scene.model()`; both must handle the new kind. The expected cochleagram
  of U4 (C) must be computable from a start sample too.

## What changes where, once accepted

1. `priors.py`: the noise rows of Table A.2 in `Priors`, and the OU
   spectrum distribution.
2. `scene.py`: a `Noise` source kind (renderer for U4 (A), events and
   level trajectory shared with the other kinds), and `Scene.sample`
   drawing noise sources (today it conditions on having none).
3. The expected-cochleagram path of U4 (C) in the FFT ear, its check
   against `noise_fluctuation.py`'s Monte Carlo numbers, and
   `model.noise_source` in `model.py` (U5), each field with its methods.md
   Options row.
4. methods.md: the new quantities ($a_{ij}$, $H_i$, $\sigma_a$, $\ell_a$,
   $\sigma_H$, $\ell_H$) in "The model at a glance" and the diagram; the
   "Noise sources not implemented" departure removed; U4 (C) recorded as a
   departure from the paper.
5. The U8 synthetic checks (stimuli first, for listening), then the U7
   checks, then U6 in the search and the U8 natural clips.

## Cho's answers

None yet.

## References

- Cusimano, M., Hewitt, L. B., & McDermott, J. H. (2024). Listening with
  generative models. *Cognition*, 253, 105874. App. A.2 (sources, the OU
  kernel), A.3 (fitting the source priors), A.5 (rendering, the frozen
  pink noise), B.2.2 (the background noise candidate), §4.3 (composite
  sources, textures), Table A.2.
- McDermott, J. H., & Simoncelli, E. P. (2011). Sound texture perception
  via statistics of the auditory periphery. *Neuron*, 71, 926–940.

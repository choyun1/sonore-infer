# A noise source for the model — design

<!-- nav: Noise source; group: Model and testing -->

This design is tracked in GitHub issue [#201](https://github.com/choyun1/sonore-infer/issues/201).

Status: **U1 to U8 accepted by Cho on 2026-12-30** (U4 as (D), after
the check under U4; see "Cho's answers"). Proposed 2026-12-12;
revised 2026-12-30 after an adversarial review, which changed the
recommendations of U4 and U7 and the reasons of U5 and U6 (the pull
request lists what the review found). The model code comes in a later
pull request. The only code in this pull request is three measurement
scripts, `tools/measurements/noise_fluctuation.py`,
`tools/measurements/noise_likelihood.py`, and
`tools/measurements/tone_in_noise_gain.py`, whose numbers decision U4
uses, and the stimulus module `sonore_infer.stimuli.tone_in_noise`.
AI-assisted (Claude); code as of `6a57c69`.
The letter U ("unpitched") is used because D, B, T, C, O, S, E, L, R, P, N,
G, V, M, K, X, and W are taken, and H and Q already name a hypothesis and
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
| U1. Scope of this job | (A) The noise source as the paper defines it, through the model, the hand-written hypotheses, the search, and the checks below. No composite sources, no proposer or speed work beyond U6 | (B) Also sources that emit noise and harmonics together (breath on a flute note, a voiced "z") |
| U2. What a noise source is | (A) The paper's: per event, a level trajectory over time; per source, one spectral shape on a 0.3 ERB grid, shared by its events; timing as for the other kinds | (B) The spectral shape on the 64 cochleagram channels instead of the 0.3 ERB grid |
| U3. The numbers of its prior | (A) Table A.2's noise rows, which the paper fitted to recorded sound textures, as part of the "BASS" prior; refitted later by the corpus pilot | (B) Fit our own from corpora before building; (C) set by hand |
| U4. How a noise source enters the likelihood | (D) Approximate the likelihood averaged over noise samples by a Gaussian per cell: mean the expected cochleagram, variance the observation noise's plus the noise's own fluctuation. The paper's fixed sample stays as an option and for listening | (A) One fixed ("frozen") noise sample, as the paper; (B) the average of 8 fixed samples' cochleagrams; (C) the expected cochleagram with the observation noise's variance only |
| U5. Its name in the code | (B) Kind `"noise"`; its switches in a new group `model.noise_source`; `model.noise` stays the likelihood's group | (A) Rename `model.noise` to `model.likelihood` and use `model.noise` for the source |
| U6. How the search offers noise | (B) The paper's quiet background noise over the whole sound in the first round, and (ours, in place of the paper's typed network proposals) one more explanation per onset: "a noise event" | (A) Hand-written hypotheses only; (C) a new noise detector with its own threshold |
| U7. Checking the nine reference tests | (B) Check that every stored quick result is unchanged; write each test's expected outcome; then fit noise alternatives at the full budget on three conditions per test; rerun a test in full only if a noise alternative wins or comes within 3 nats. An exception to G2's "rerun after every change", argued in U7 | (A) The unchanged-results check only; (C) full reruns of all eight recipes with noise hypotheses added |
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
plus a separate noise source, which is the paper's behavior too.

## U2. What a noise source is

A noise source, as the paper defines it [App. A.2, A.5, Table A.2]:

- **Events and timing.** Like the other kinds: $m_i$ events, each with an
  onset and a duration, under the same normal-gamma timing prior
  (methods.md §1.2).
- **Level trajectory** $a_{ij}(t)$, in dB, per event: a Gaussian process
  over time on the 10 ms grid (the paper used 10 ms for its illusion
  stimuli and 20 ms for its everyday sounds, to save memory [App. A.5];
  20 ms is the first saving to try on long natural clips), with the squared-exponential kernel plus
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
  [App. A.2]. Over our cochleagram's channel centers (20 Hz to 9.4 kHz,
  0.78 to 34.67 ERB number, `freq_to_erb` of `Model.default()`'s channel
  centers) the grid has 113 points.
- **Waveform.** Pink noise (power falling by 3 dB per octave), multiplied
  in each 10 ms step by the level trajectory, then filtered in the
  frequency domain by half-overlapping cosine-shaped bands, one per grid
  point, each scaled by $H_i$ at its point [App. A.5]. The paper's noise
  sample is fixed by a seed so the waveform is a differentiable function
  of $a$ and $H$ ("frozen"). With $H = 0$ dB everywhere, we define the
  level so that the waveform's RMS is $a(t)$ in dB re the model's
  reference RMS ($10^{-6}$, as for the other kinds). Whether the paper's
  code normalizes the same way is not checked. The paper gives $H$ in
  dB/Hz for noise sources [App. A.5; Table A.2, "N Spec. (dB/Hz)"], a
  spectrum level, where we give the total level; the two differ by a
  constant (10 log10 of the bandwidth), so the choice changes only which
  levels the uniform 0 to 80 dB range of $\mu_a$ covers.

**Options.** (A) The above. (B) Sample $H_i$ on the 64 cochleagram
channels' center frequencies (0.54 ERB apart) instead of every 0.3 ERB.
A Gaussian process sampled at fewer points is the same prior restricted to
those points, so (B) changes no prior probability, only the spectral
detail the renderer can draw (an edge would be spread over about 0.5 ERB
more) and the number of parameters (64 instead of 113 per source).

**Recommendation: (A).** It is the paper's, and the saving of (B) is
small next to the other costs: a noise source with one one-second event
adds 113 spectrum values and 100 level values, about 213 parameters, to a
hypothesis; a harmonic source in a 0.5 s stimulus has 118 (methods.md
"What inference actually does"). If the Hessians these add make Laplace or the variational
fit too slow, (B) is the first saving to measure.

## U3. The numbers of its prior

The noise rows of Table A.2. Each kernel parameter has a truncated prior
on its inverse softplus, read as in decision C3 and checked by
`tools/measurements/table_a2_quartiles.py`. Under the softplus reading
that tool reproduces the table's quartiles for the two SDs. For the two
lengthscales it does not, as the table's rounded means stand: the
spectrum lengthscale's mean is 16.5546 in BASS's configuration
(`full_enumerative.yaml`, the file `priors.py` already cites for the f0
bound; the table prints 16), which gives quartiles 16.08 / 16.55 / 17.02
and matches the table, so the prior uses 16.55; the level lengthscale's
gives 0.020 / 0.044 / 0.128 s against the table's 0.022 / 0.05 / 0.16 s,
and the configuration's −5.119, 2.360 does not close the gap at Q3. That
gap is not resolved; the configuration's values are used.

| Quantity | Kernel | Prior (normal on inverse softplus, mean and scale) | Bounds | Table's quartiles Q1 / Q2 / Q3 | Fixed value when not inferred (Q2) |
|---|---|---|---|---|---|
| Level SD $\sigma_a$ | SE + non-stationary | 1.02, 0.81 | 0.1–50 dB | 0.80 / 1.3 / 2.0 dB | 1.3 dB |
| Level lengthscale $\ell_a$ | | −5.1, 2.4 | 0.01–10 s | 0.022 / 0.05 / 0.16 s | 0.05 s |
| Non-stationary weight $\beta_a$ | | set by hand to 1.0 (the textures had one event each) | | | 1.0 |
| Spectrum SD $\sigma_H$ | OU | 8.4, 1.3 | 0.1–50 dB | 7.4 / 8.4 / 9.5 dB | 8.4 dB |
| Spectrum lengthscale $\ell_H$ | | 16.55, 6e-3 | 0.1–33 ERB | 16.0 / 16.5 / 17.0 ERB | 16.5 ERB |
| Diagonal jitter $\epsilon$ | | 0.5 (both) | | | |

The paper fitted these to about one minute of two-second clips from the
sound-texture set of McDermott & Simoncelli (2011), choosing clips that
were plainly aperiodic, by variational inference with one noise source
per clip [App. A.3]. The type prior needs no change: it is already
uniform over noise, harmonic, and whistle, so every existing hypothesis's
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
summed over 64 channels and the 100 windows of each second of a long sound;
a 1 s sample has 98 whole windows, so the per-cell mean is scaled to 100):

| Prediction of a pink noise's cochleagram | Mismatch SD | Log-likelihood cost per second |
|---|---|---|
| Another frozen sample (the paper's renderer) | 4.27 dB | 584 nats |
| Mean, cell by cell, of 2 / 4 / 8 / 16 other samples | 3.70 / 3.38 / 3.20 / 3.11 dB | 438 / 365 / 329 / 309 nats |
| The mean cochleagram (over all 340 samples) | 3.02 dB | 291 nats |

These costs are all measured against one yardstick, the Gaussian
likelihood of SD 10 dB around a prediction. That yardstick is the right
one for a source whose cochleagram is the same for every sample. For a
noise source whose excitation is random, the likelihood the model defines
is the average over noise samples of that Gaussian likelihood around each
sample's cochleagram (the **marginal** likelihood). It is the target every
option below approximates.

**Measured against the marginal** with
`tools/measurements/noise_likelihood.py` (same ear, 1 s noises at 70 dB,
340 samples). The marginal is computed by Monte Carlo cell by cell (the
log of the mean over 339 other samples of each cell's Gaussian density),
summed over cells; treating cells as independent is an approximation that
all the options share. Each entry is an option's log likelihood minus the
marginal's, in nats per second of noise, averaged over 20 observed noises;
negative means the option charges a noise hypothesis more than the model's
own likelihood does, positive means it favors noise more. "Recording" is a
noise's cochleagram as it is, which is what a recorded noise gives;
"model" adds Gaussian noise of SD 10 dB to each cell, which is what data
drawn from the model itself look like.

| Noise, data | (A) frozen sample | (C) mean cochleagram, variance $\sigma_y^2$ | (D) mean cochleagram, variance $\sigma_y^2 + s^2$ |
|---|---|---|---|
| Pink, recording | −45.5 | +229.5 | −1.8 |
| Pink, model | −299.9 | −17.0 | +0.1 |
| High-pass above 3 kHz, recording | −0.2 | +24.5 | −0.1 |
| High-pass above 3 kHz, model | −28.0 | −0.6 | 0.0 |

Here $s^2$ is the variance over noise samples of the reading in that cell.
On data drawn from the model, the frozen sample charges a noise hypothesis
about 300 nats per second more than the model's own likelihood; on
recording-like data, the mean cochleagram with the observation noise's
variance alone favors noise by about 230 nats per second more than it,
because it treats the noise's own fluctuation as if the observation noise
had to explain it and then uses a narrower Gaussian than the model's.
Only (D) is within 2 nats per second of the marginal on all four. The
earlier text of this section measured the frozen sample's excess against
the mean cochleagram's cost and called the latter unavoidable; against
the marginal, the excess of (A) is about 45 nats per second on recordings
and 300 on model data, and the earlier recommendation, (C), is itself off
by 230 nats per second on recordings.

Where both hypotheses being compared contain the same noise (a tone in
noise, present or absent), the error of any option is about the same on
both sides and mostly cancels; where a noise source competes with tones
for the same sound (the "s" as noise or as whistles; footsteps), it does
not cancel, and there the size of the error decides the answer.

**Options.**

- (A) **One frozen sample**, as the paper.
- (B) **Average of $K$ frozen samples**: render the scene $K$ times with
  $K$ fixed noise samples and compare the observation with the mean of the
  $K$ cochleagrams. On `noise_fluctuation.py`'s yardstick (the Gaussian of SD 10 dB around
  the prediction) it costs 329 nats per second with $K = 8$, between (A)'s
  584 and (C)'s 291; against the marginal it was not measured;
  every hypothesis with a noise source costs about $K$ times as much to
  render and pass through the ear.
- (C) **Expected cochleagram, observation variance only**: the noise
  source's contribution is the expected power its spectrum and level put
  into each FFT bin of each window. No noise sample is drawn.
- (D) **Expected cochleagram with the noise's own variance**: as (C) for
  the mean, and in each cell the Gaussian's variance is $\sigma_y^2 +
  s^2$, where $s^2$ is the variance of that cell's reading over noise
  samples. $s^2$ depends on the cell's noise level relative to the other
  sources' power in the same channel (a tone well above the noise leaves
  little fluctuation) and on how close the reading is to the ear's 20 dB
  floor (readings clipped at the floor do not fluctuate). It would be read
  from a table measured once by Monte Carlo against those two quantities,
  per channel. It costs as much as (C) plus a table lookup per cell
  (an estimate; neither is built or timed).

**How the mean is computed, for (C) and (D).** Add the expected noise
power to the tones' power in each FFT bin, take magnitudes, and pool as
the FFT ear pools magnitudes (`cochleagram.py`: "magnitudes, not powers,
are pooled"), then correct for the difference between the dB of the mean
and the mean of the dB readings. Two details change the result, measured
with `noise_likelihood.py` (1 kHz tone, levels relative to the noise's
total RMS):

- The correction must be applied to the noise's power before the tone's
  power is added. Applied after, as this document first wrote it, the
  prediction in the tone's channel is 0.80, 1.37, and 1.50 dB low for tones
  at −10, 0, and +10 dB; applied before, 0.27, 0.05, and 0.01 dB.
- A correction measured at 70 dB does not hold near the floor: for pink
  noise alone, the largest bias over channels is 0.07 dB at 70 dB, 0.51
  dB at 50 dB, 0.87 dB at 40 dB and 0.47 dB at 35 dB. The correction must
  depend on the expected level relative to the floor, measured on the same
  grid as $s^2$.

Both (C) and (D) are written for the FFT ear only: with the gammatone ear
or the correlogram term the code stops with an error until those are
written (rather than falling back to another renderer without saying
so).

**Recommendation: (D)**, with (A) kept as the option
`model.noise_source.render = "frozen"`, set by `Model.bass()`, and used to
make sounds to listen to. (D) is a departure from the paper's renderer,
but it approximates the likelihood the paper's generative model defines
for a random noise more closely than the paper's own frozen sample does,
on the measurements above. Under the paper-matching rule (results/README.md,
"Against the paper"), the difference changes how we compare with
listeners wherever noise and tones compete for one sound, which is the
case the detector needs. (D) is used only after it passes this check,
written now: for pink and high-pass noise at 35, 40, 50 and 70 dB, and
for a 1 kHz tone at −10, 0 and +10 dB relative to the pink noise's total
RMS at 70 dB, on both kinds of data, (D)'s log likelihood must be within
5 nats per second of the Monte Carlo marginal, and its mean must be within
0.3 dB of the Monte Carlo mean reading in every channel. Both limits are
chosen here from the measurements above (2 nats per second, 0.27 dB at
most with the correction applied before the tone). If (D) fails, (B) with
$K = 8$ is the fallback, and I come back to you before using it.

**Test before choosing (Cho, 2026-12-30).** Cho asked that the options
be tested against listeners before one is chosen. The noise source is
built with U4 as a switch holding (A), (C) and (D) (with (B) only if it
costs little extra), and each option is run on the masked threshold of a
1 kHz tone in a long broadband noise: the tone's level is stepped, the log
odds of "noise plus whistle" against "noise alone" is computed at each
level, and the option's threshold is the level where the log odds crosses
0. That threshold, as a tone-to-noise ratio in the tone's critical band,
is compared with listeners' masked thresholds (the critical ratio near 1
kHz, Hawkins & Stevens 1950; the value is to be read from the paper before
the test is written, not taken from memory). The test suits U4 because how
an option scores the noise's own fluctuation sets how faint a tone it can
separate from the noise, so the options are expected to differ there,
while U8's checks sit 20 dB above threshold, where they may all pass. As
model-testing G1 requires, the stimuli, the level steps, the expected
result for each option and the pass rule are written down, and the stimuli
given to Cho to listen to (V9), before any run. U4 is then chosen from the
results.

**Rough check before building (2026-12-30).** Before building, I checked
whether this test can tell the options apart. Listeners' critical ratio
at 1 kHz is 18 dB: Hawkins & Stevens (1950), quoted by Scharf (1961,
*Psychological Bulletin* 58, 205–217: "63:1 or 18 db"); the original
paper has not been read. The stimuli are in
`sonore_infer.stimuli.tone_in_noise`: white noise from 20 Hz to 9950 Hz,
700 ms long at 70 dB (spectrum level 30.0 dB), and a 1 kHz tone of 300 ms
starting 200 ms into the noise. `tools/measurements/tone_in_noise_gain.py`
computes, without fits or priors, how much each option's likelihood gains
when its prediction includes the tone, averaged over 10 observed noise
exemplars. The predictions are Monte Carlo cochleagrams of 60 other
exemplars, or one fixed exemplar for (A).

| Tone ratio (dB above spectrum level) | 0 | 6 | 12 | 18 | 24 | 30 | 36 |
|---|---|---|---|---|---|---|---|
| (A) frozen sample, gain in nats | 0.2 | 0.3 | 0.4 | 0.8 | 3.7 | 22.0 | 62.0 |
| (C) expected cochleagram | 0.0 | 0.0 | 0.1 | 0.6 | 4.8 | 21.2 | 59.9 |
| (D) expected cochleagram with the noise's variance | 0.0 | 0.0 | 0.0 | 0.7 | 5.3 | 22.2 | 59.6 |

At every tone level the three options' gains are within 1.1 nats of each
other. A hypothesis with a whistle has to pay for the whistle's prior, so
each option's threshold is roughly where its gain reaches that cost. I
have not measured the cost; if it is 5 to 20 nats (my estimate), the
thresholds fall between about 24 and 29 dB for all three options, against
listeners' 18 dB. The options then differ by less than one 3 dB step. The
reason is that the options differ in how they score the noise's own
fluctuation, and that part is nearly the same in "noise alone" and "noise
plus whistle", so it cancels in this comparison. It does not cancel where
a noise source competes with tones for the same sound (see the table of
log likelihoods against the marginal above). This check leaves out the
fitted noise spectrum, which could rise near 1 kHz to absorb part of the
tone. That would raise every option's threshold by about the same amount,
so on this estimate the test measures the model's masked threshold and
says little about which option to choose. The question goes back to Cho
(2026-12-30).

**What came of it (2026-12-31):** (D) is built and is the default, with
(A) and (C) as `model.noise_source.render = "frozen"` and
`"expected_mean_only"`. Its first form, a moment table indexed by the
noise's share of each channel's expected power, met the pass rule for
noise alone but not with the tone: (D)'s log likelihood was 5.5 nats per
second below the Monte Carlo marginal at tone ratios −10 and 0 dB, and its
mean 0.57 dB off at +10 dB, both in the channels beside the tone. A share
of pooled magnitudes did worse (10.1 nats per second at +10 dB, the SD in
the channel next to the tone 85% too large). The table is now
indexed by a *spread ratio* instead: an approximate SD of each cell's
reading (each FFT bin's magnitude as a Rice variable, with the
correlation between neighboring bins to first order), with the steady
sources over the same without them; and $L_0$ is the pooled mean of the
bins' Rice magnitudes rather than the pooled root of their expected power
(`sonore_infer.expected_noise`, table measured by
`tools/measurements/noise_moment_table.py`). With these,
`tools/measurements/noise_expected_check.py` met the pass rule on all 11
conditions for seeds 0, 1, and 2: the largest gap to the marginal was 4.6
nats per second (pink noise at 50 dB, recording data) and the largest mean
bias 0.25 dB. The (B) fallback was not needed. One likelihood evaluation
of a 1 s scene takes about 0.3 s against 0.03 s for (A) (measured once in
the cloud container, not a benchmark).

## U5. Its name in the code

`Model.noise` already exists: it is the group of the likelihood's switches
(`sigma_db`, `dominance`, `correlogram`, `sigma_r`), named for the
observation noise.

**Options.** (A) Rename that group to `model.likelihood` and use
`model.noise` for the noise source. (B) Keep `model.noise`; name the
source kind `"noise"` (as the paper and `priors.SOURCE_TYPES` already do),
its class `NoiseSource` in `scene.py` (`model.py` already has a class
`Noise`, the likelihood's group), and its switches a new group
`model.noise_source` (fields `render` and `infer_kernel`), with
`Model.make_noise_source(...)` building it as `harmonic_source` and
`whistle_source` do.

**Recommendation: (B).** Every stored run's record (the `# run:` line of
model-library K5) writes the model's fields by group name, so after (A)
every stored record would call the likelihood's group `noise`, the name
the noise source would then have, and a reader of an old record would
have to know the date of the rename. `verify` would not be affected: it
compares only the `# values:` lines and the machine fields, and never
reads the stored model record (`__main__._verify`). (A) also touches
about 30 lines of code that use `model.noise` (counted with grep). The
cost of (B) is two meanings of "noise" in the code; methods.md and the
docstrings will say "observation noise" and "noise source" every time.

## U6. How the search offers noise

The search (methods.md §3, design C9) builds hypotheses from candidate
events that `detect.py` reads off the cochleagram: at each onset it offers
alternative explanations, all peaks as whistles or one or two harmonic
sources. Today no explanation contains noise.

**Options.**

- (A) Offer no noise in the search; noise only in hand-written
  hypotheses.
- (B) As the paper's search [App. B.2.2]: in the first round add one
  candidate **background noise**, quiet, lasting the whole sound [the
  paper does this "for the everyday sounds", App. B.2.2; BASS's
  configuration for the illusions also sets
  `add_background_noise_proposal: true`]; and at each onset add one more
  explanation, "a noise event", lasting the onset group's duration. The
  per-onset explanation is ours, not the paper's: the paper's noise
  candidates come typed from its segmentation network [App. B.2.1], which
  we do not have, and the per-onset explanation stands in for it. Each
  noise event's starting spectrum is the group's rise pattern (the
  level each channel rises by at the onset, which `detect.py` already
  computes). Cleanup's "change a source's kind" then includes noise.
- (C) A new detector of noise-like onsets (for example, a flatness rule
  on the rise pattern) that offers noise only there.

**Recommendation: (B).** It adds no detection threshold: every onset gets
the noise explanation and the evidence decides. It adds one number chosen
by hand, the background noise's starting level, which the paper calls
"quiet" without a value; it is a starting value for the fit, not a prior,
so it changes where the search starts and not what the model believes:
20 dB above the ear's floor in every channel, chosen here. It costs more fits: one more explanation per
onset group raises the number of hypotheses each round by up to the share
that explanation adds (for an onset with three explanations today, a
third more). The search is already too slow on natural sounds; that is the
speed job's problem, and (B) makes its measurements include noise. (C)
would add a hand-set rule of the kind the corpus work is trying to retire.

## U7. Checking the nine reference tests

Adding a source kind changes no number of an existing hypothesis: the
structure prior already counts three kinds (U3), and the reference tests'
hypotheses are written by hand (eight recipes: A08, C02, O01, O03, P01,
P12, N03, B04, in `recipes/__init__.py`; test 5 is computed in closed form
from the timing prior, which a noise source does not touch) and contain no
noise. What it can change is the verdict, if a hypothesis with noise,
which the model now allows, explains a test stimulus better than the
hypotheses the test compares.

**Expected outcome, written before any run (model-testing G1).** No
verdict changes. Every stimulus is made of pure tones or harmonic
complexes in silence, and a noise source renders a broadband or
band-limited fluctuating sound, so on each test the noise alternatives of
(B) below are expected to lose to the best hypothesis the test compares
by more than 3 nats. The one where this is least sure is A08 (the
mistuned harmonic), where a narrow noise in place of the mistuned
component is a near rival; O03's long silences and N03's time shifts give
noise no foothold, and test 5 cannot change.

**Options.**

- (A) Check only that nothing changed: `python -m sonore_infer verify
  --quick` on all eight recipes, against the stored quick references,
  must be identical on the machine that made them (the cloud).
- (B) (A), then, for each test, fit **noise alternatives** at the full
  budget on three of its conditions (both ends of each sweep and one in
  the middle, as for Stimuli sections): (i) the whole stimulus as one
  noise source; (ii) each hypothesis of the test with each whistle
  replaced by a noise event of the same timing (the mistuned harmonic
  heard out as a narrow noise instead of a tone, for example). Report each
  alternative's log odds against the best hypothesis the test compares.
  If one wins, or comes within 3 nats, rerun that test in full with the
  alternative added, on Cho's PC when it is free, and record the verdict
  as changed or not on model-testing.md's table.
- (C) Add noise hypotheses to all eight recipes and rerun everything in
  full. Its cost is not measured (model-testing G3 says the first full
  rerun will record it).

**Why the full budget.** The stored quick and full outputs of the same job
differ by much more than 3 nats in Laplace log evidence for the
hypotheses that lose: quick minus full is +129.7 for B04 octave 0 ms's
one source at 400 Hz, +29.9 for B04 just fifth 10 ms's one source at 200
Hz, +75.9 for A08 200 Hz h3 10%'s two sources, and −2616.9 for C02 6 st
100 ms's one stream (the `# values:` lines of
`results/data/{B04,A08,C02}/{quick,full}/`). A quick-budget screen cannot
place an alternative within 3 nats, so the earlier text's quick screen is
replaced by a full-budget one on few conditions.

**Why 3 nats.** It is evidence-check X6's limit for two estimates of the
same evidence to count as agreeing. It is used here for a different
purpose, how close two rival hypotheses are, on this reasoning: when two
hypotheses' log evidences differ by less than the disagreement between
our own estimates of one evidence, our estimates cannot say which is
larger, so the test is rerun in full.

**Online tests.** O01, O03, and N03 are online recipes, and the online code
holds only whistles (`recipes/steps.py`: `OnlineHypothesis.sources:
tuple[WhistleSpec, ...]`). Their noise alternatives need the noise source
in the online code first ("What changes where", step 6); until then they
are checked by (A) only and their screen is reported as not yet done.

**When a noise alternative wins.** Each test's pass rule is written as log
odds between named hypotheses. It stays scored as written; the table gets
a note that a noise explanation beats both, and the test comes back to Cho,
since whether the comparison itself must change is a question about the
test, not a number.

**Recommendation: (B).** It departs from model-testing G2, which reruns
the reference tests after every change to the model. The departure is
argued here: no recipe's hypotheses or numbers change, so a full rerun of
the existing hypotheses would reproduce the stored results (bit-identical
on the same machine, model-library K4, which (A) checks at the quick
budget), and the only new information a rerun could give comes from the
noise alternatives, which (B) fits at the full budget. If Cho prefers G2
as written, (C) is the option that follows it. (A) shows the code change
is clean but not that the tests' answers survive a model with more kinds
of explanation.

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
  from a start sample onwards (online-speed S4) and holds only whistles,
  and the MCMC check uses `Scene.model()`; both must handle the new kind.
  The expected cochleagram and variance of U4 (D) must be computable from
  a start sample too.

## Tone-in-noise test of the noise source (plan, 2026-12-31, not yet run)

Cho chose on 2026-12-30 to run the tone-in-noise test as a test of the
noise source itself (U4). This section is the plan, written before any
run as model-testing G1 asks: the stimuli, the level steps, what each
run computes, the expected result, and the pass rule. Nothing below has
been run except the one timing fit named under "Cost".

**What it measures.** The model's masked threshold for a 1 kHz tone in
broadband noise, as a critical ratio: the tone's level at threshold minus
the noise's spectrum level (its level in a 1 Hz band), in dB. Listeners'
critical ratio at 1 kHz is 18 dB (Hawkins & Stevens 1950, as quoted by
Scharf 1961; see "Rough check before building" under U4).

**Stimuli** (`sonore_infer.stimuli.tone_in_noise`, unchanged). White noise
from 20 Hz to 9950 Hz, 700 ms long at 70 dB, so its spectrum level is
30.0 dB. A 1 kHz tone of 300 ms starts 200 ms into the noise. Both have
10 ms ramps, and the sound has 50 ms of silence on each side. The tone's
level is given as its critical ratio (dB above the spectrum level).

- **Levels, first pass:** tone ratios 12, 18, 24, 30, and 36 dB, and the
  noise without the tone as a control.
- **Levels, second pass:** 3 dB steps on each side of where the first
  pass's mean log odds crosses 0 (two more levels).
- **Noise exemplars:** seeds 0, 1, and 2 at every level, so each threshold
  is not one noise sample's.

For listening (V9), seed 0 at every 6 dB from 6 to 36 dB and the noise
alone are in the thread as FLAC files. Listen for whether the tone is
heard at each level: a listener's threshold of 18 dB means the tone at
18 dB should be just audible and the tone at 12 dB not.

**Hypotheses** (default model, so option (D) of U4):

- *Noise alone*: one noise source with one event.
- *Noise plus whistle*: the same noise source and one whistle with one
  event.

Each fit starts from the stimulus's own values: the noise at 70 dB with a
flat shape over its true onset and duration, and the whistle at 1 kHz at
the tone's level over the tone's onset and duration. Starting from the
truth is a choice made here, so the test measures the scoring and not the
search (the search is U6).

**What each run computes.** Each hypothesis is fitted with Adam (up to
3000 steps, stopping at a rise under 0.5 over 1000 steps; `scene.evaluate`).
Its evidence is estimated by Laplace and by importance sampling with 128
samples. The log odds is the log posterior of "noise plus whistle" minus
that of "noise alone", each the evidence plus the structure prior (which
charges the whistle as a second source, 2.0 nats by the 30 dB fit below).
The model's threshold is the tone ratio at which the mean log odds over
the three exemplars crosses 0, interpolated linearly in dB. The Laplace
estimate gives the threshold; the importance estimate is reported beside
it, and where the two disagree on the sign at a level, that level is
flagged rather than used.

**Checks that the run works** (a failure here is a fault to fix, not a
result):

1. On the noise alone, the log odds is below 0 for every exemplar.
2. At 36 dB, the log odds is above 0 for every exemplar, and the fitted
   whistle is within 1% of 1 kHz.
3. For "noise alone" on the noise alone, the fitted noise level is within
   1 dB of 70 dB.
4. Raising the step limit to 6000 at 24 and 30 dB (one exemplar) moves
   the log odds by less than 3 nats.

**Expected result.** The model's threshold is above listeners'. The rough
check under U4, which scored fixed predictions without fits, put it at
about 24 to 29 dB, assuming a whistle costs 5 to 20 nats (an estimate).
One unconverged pilot fit at 30 dB (seed 1, 300 steps, timing only)
gave "noise alone" ahead by 4.1 nats, which would put the threshold above
30 dB. Neither number is a result: the fits were short, and the noise's
fitted spectrum can rise near 1 kHz to absorb part of the tone, which
pushes the threshold up.

**Pass rule.** The model passes if its threshold is within 3 dB of
listeners' 18 dB (15 to 21 dB). The 3 dB is the step size, chosen here.
A threshold outside it is recorded as a miss with its size, and no number
of the model is changed to close it (model-testing G1). If the threshold
is above 36 dB, it is reported as above 36 dB.

**Cost.** The one timing run in the cloud container took 170 to 470 s
per hypothesis for 300 steps, while other work shared the machine. At
3000 steps that is about 0.5 to 1.3 h per fit, an estimate. The first
pass is 36 fits (6 conditions, 3 exemplars, 2 hypotheses) and the second
12, so about 25 to 60 h in one cloud process; on Cho's PC with 6 jobs at
once, about 4 to 10 h (an estimate from the PC being 1.3 to 2 times
faster per job). Cloud runs longer than 2 h are stopped, so this runs on
the PC once the B05 rerun is done, with Cho's go-ahead.

**How it is run (2026-12-31).** The first pass is recipe U01
(`src/sonore_infer/recipes/tone_in_noise.py`): 18 jobs, one per level and
noise exemplar, and the two jobs of check 4, each job one output file
with its `# run:` record, so a stopped run continues where it stopped
(`python -m sonore_infer run U01 --out runs/U01 --jobs 6`, then
`python -m sonore_infer analyze U01 --out runs/U01`). The noise exemplar
is part of each job's condition rather than the recipe's seed, so that
check 4 runs on exemplar 0 only. The analysis applies the threshold
rule, the pass rule, and checks 1 to 4 as written above. The second pass is
a new recipe value with its two levels once the first pass has crossed,
so that U01 stays the run it was. The quick version (one job at 36 dB,
20 Adam steps, 16 importance samples) took 285 s in the cloud container
and is checked in CI with the other recipes.

**Check 3 fixed (2027-01-01).** The first PC run of U01 (all 20 jobs,
commit 3d5f020) failed check 3 as first written: the noise source's
fitted `level_mean` was 67.4 to 68.2 dB. That number is not the noise's
level. A refit of the noise alone (exemplar 0, in the cloud, with the
same Laplace estimate as on the PC, −16509.8) gave `level_mean` 68.1 dB
and a spectral shape that rises from −13.8 dB at 20 Hz to +8.7 dB at
8 kHz; the waveform rendered from those values has a level of 70.2 dB,
because the shape's mean power gain is above its mean in dB. Check 3
now reads that rendered level (`noise_level_db`; `level_mean` is kept as
`noise_level_mean_db`). The three noise-alone jobs are rerun to apply
it; no other job's numbers depend on this change.

**First pass, result (2027-01-02).** All 20 jobs of U01 ran on Cho's PC
(stored in `results/data/U01/full`, with `analysis.md`). Every fit
stopped at the tolerance before 3000 steps, so the 6000-step jobs gave
the same numbers and the whole run took about 25 minutes, not the 4 to
10 hours estimated above. The mean log odds of "noise plus whistle" over
"noise alone" by the Laplace estimate (evidence plus structure prior,
over exemplars 0 to 2) was:

| Tone ratio (dB) | none | 12 | 18 | 24 | 30 | 36 |
|---|---|---|---|---|---|---|
| Laplace | −10.8 | −10.2 | −12.4 | −11.8 | −3.4 | +17.5 |
| Importance | −7.2 | −6.7 | −9.5 | −10.1 | −2.7 | +17.8 |

- The model's threshold is 31.0 dB, interpolated between 30 and 36 dB.
  Against listeners' 18 dB that is a miss by 13 dB, outside the pass
  band of 15 to 21 dB. No number of the model is changed because of it.
- All four run checks pass: the noise alone gives negative log odds for
  every exemplar (−11.0 to −10.7); at 36 dB every exemplar is positive
  and the fitted whistle is at 998.4 to 1000.3 Hz; the fitted noise
  renders at 70.2 to 70.3 dB; and 6000 steps move no log odds at all.
- The Laplace and importance estimates agree in sign at every level.
  The importance estimate for "noise plus whistle" rests on an effective
  sample size of 2 to 6 of 128 at 18 dB and below, so its value there is
  rough.
- Up to 24 dB the log odds is no higher than with no tone at all (−10.2
  to −12.4 against −10.8), and at 12 dB and with no tone the fitted
  whistle drifts 29 to 54 Hz from 1 kHz. So below 30 dB the whistle is
  scored as if the tone were not there. Why is not checked: one
  possibility, named in the expected result above, is that the noise's
  fitted spectral shape takes up the tone's energy near 1 kHz.
- Cho listened informally to the stimuli (2026-12-31, not over
  headphones in a quiet room) and heard the tone only from about 30 dB,
  perhaps 24 dB in a proper test. That listen is not the reference; the
  published 18 dB is.

The second pass adds 27 and 33 dB, 3 dB on each side of the crossing,
as recipe U02, which runs every first-pass level again with them so that
its threshold comes from one run (24 jobs). Since 24 dB is negative
in every exemplar, it can move the threshold
only within 24 to 36 dB, so it cannot change the miss.

## What changes where, once accepted

1. `priors.py`: the noise rows of Table A.2 in `Priors`, and the OU
   spectrum distribution.
2. `scene.py`: a `Noise` source kind (renderer for U4 (A), events and
   level trajectory shared with the other kinds), and `Scene.sample`
   drawing noise sources (today it conditions on having none).
3. The expected-cochleagram and variance path of U4 (D) in the FFT ear
   (the measured tables of $s^2$ and of the correction), its check
   against `noise_likelihood.py`'s Monte Carlo marginal, and
   `model.noise_source` in `model.py` (U5), each field with its methods.md
   Options row.
4. methods.md: the new quantities ($a_{ij}$, $H_i$, $\sigma_a$, $\ell_a$,
   $\sigma_H$, $\ell_H$) in "The model at a glance" and the diagram; the
   "Noise sources not implemented" departure removed; U4 (D) recorded as a
   departure from the paper.
5. The U8 synthetic checks (stimuli first, for listening), then the U7
   checks, then U6 in the search and the U8 natural clips.
6. The noise source in the online code (`OnlineHypothesis`, the online
   renderer), then U7's screen of O01, O03, and N03.

## Cho's answers

- 2026-12-30: U1, U2, U3, U5, U6, U7 and U8 accepted as recommended. U4
  left open: Cho asked whether the options should be tested before one is
  chosen, and then chose (decision card, same day) to test them against
  listeners' tone-in-noise thresholds ("Test before choosing" under U4). Cho also asked whether a noise source should be scored by its
  texture statistics (McDermott & Simoncelli 2011) rather than cell by
  cell; that is recorded for later in issue #250, since this design
  follows the paper's noise source (U1).
- 2026-12-30, later: U4 (D), chosen on a decision card after the rough
  check under U4 showed that the tone-in-noise test cannot tell the
  options apart. (A) and (C) are built as switches beside it
  (`model.noise_source.render`), and the tone-in-noise test runs as a
  test of the noise source itself.

## References

- Cusimano, M., Hewitt, L. B., & McDermott, J. H. (2024). Listening with
  generative models. *Cognition*, 253, 105874. App. A.2 (sources, the OU
  kernel), A.3 (fitting the source priors), A.5 (rendering, the frozen
  pink noise), B.2.2 (the background noise candidate), §4.3 (composite
  sources, textures), Table A.2.
- McDermott, J. H., & Simoncelli, E. P. (2011). Sound texture perception
  via statistics of the auditory periphery. *Neuron*, 71, 926–940.

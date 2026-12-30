# Priors from natural sound statistics — design

<!-- nav: Priors from natural sound; group: Model and testing -->

Status: **G4 to G11 and G13 accepted 2026-12-05** (Cho, all as recommended). **G15 to G17 accepted 2026-12-12.** G18 proposed 2026-12-12, revised 2026-12-30 after an adversarial review. Decisions G4 to G11, split from the
note whose G1 to G3 and G12 were accepted on 2026-12-04 and are now
[model-testing.md](model-testing.md) (PR #120). Numbers are kept from that
note. Written 2026-12-03 and 2026-12-04 at Cho's request. AI-assisted
(Claude); code as of `9d2dcc5`. Design only: nothing here is built or run.

This is the document rewritten on 2026-12-07 to the
[writing rule](../README.md#writing-rule-every-claim-says-what-it-means);
no decision, option or number changed. The text as accepted, with its
later answers, is kept at
[commit 753953c](https://github.com/choyun1/sonore-infer/blob/753953c/docs/design/sound-statistics.md).

**In short.** *The problem:* the model's prior on event timing (how long
a source's events and rests are, and how regular) was never fitted to
sound, by the paper or by us, and it causes three of the reference-test
misses. Model-testing G1 allows a prior to be set only from recordings,
by a procedure fixed before the numbers are seen. *What was decided:*
fit the timing prior first (G4), with one fixed event detector for every
corpus (G5), on four kinds of open recordings, speech, music, everyday
sounds and birdsong (G6); fit on half of each corpus and compare forms of
the prior by how well they predict the other half (G7); fit each corpus
separately and count a prediction only if every corpus gives it (G8);
the listener's own exposure later (G9); current work unchanged (G10); and
the order of work (G11). G13 adds a second candidate, the prior on the
number of sources and how long each lasts. *What came of it:* the
recording lists are committed (`corpora/`, made by `tools/corpora/`). The
event detector is settled by G15 to G17 (2026-12-12): an event ends at a
silence or at a sudden rise in level across the cochleagram's channels,
measured with the model's own 25 ms window. One open item remains: the
rise rule splits noisy sounds such as footsteps. No prior has been fitted
yet.

"Result N" below means reference test N in
[model-testing.md §3](model-testing.md#3-the-reference-tests-g2-g3).

**Why this note.** [model-testing.md](model-testing.md) (G1) allows the
model's priors (its built-in beliefs about what sound sources are like) to
be set only from recordings, by a procedure fixed before the numbers are
seen. This note proposes that procedure for one prior, event timing, and
says what it means for current work. The hand-set values, the reference
tests and the register of the model's parts are in model-testing.md.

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
  seconds. The tool `tools/rhythm/rhythm_prior_candidates.py` does this
  for the timing prior.

## Decisions at a glance

| Decision | Accepted (2026-12-05) | What came of it |
|---|---|---|
| G4. Which prior first | (A) Event timing: the prior on how long a source's events and rests are and how regular they are. The paper never fitted it to sound, and it causes three of our misses | Not fitted yet |
| G5. How to find events in a recording | (B) One fixed detector, the same for every corpus; corpus labels only to check it | Detector settled by G15 to G17 (2026-12-12); checked on LibriSpeech and all 149 URMP tracks (`corpora/detector-check.md`) |
| G6. Which recordings | (A) Four kinds (speech, music, everyday sounds, birdsong), one open corpus each, licenses recorded, no audio committed | Recording lists in `corpora/`: LibriSpeech, URMP, FSD50K, xeno-canto starlings |
| G7. How to fit the timing prior, and test its form | (A) Fit on half of each corpus; compare forms by how well they predict the rests in the other half | Not started |
| G8. The sampling problem | (A) Fit each corpus separately. A prediction counts only if it comes out the same with every corpus | Not started |
| G9. Whose sound exposure | (B) Later: long recordings at fixed sites, reweighted by the animal's behavior, and recordings from microphones the listener wears | Later, as accepted |
| G10. Current work | Timing likelihood runs go on unchanged. PR #119 stays on hold. The starlings' next step is a starling corpus. N03's miss stays recorded as it is | As accepted |
| G11. Order of work | Accept this note, freeze the nine reference tests, gather corpora, fit, check in closed form, then rerun | Corpora gathered; detector settled; fits next |
| G13. Second candidate: number of sources and how long each lasts (added 2026-12-05) | (A) Measure the arrival rate of new sources, events per source and lifetimes in scenes labeled by source, after the timing fits; compare today's form with a birth-and-death form | Waits for the timing fits |
| G15. What ends an event (added and accepted 2026-12-12) | (B) A silence, or a new onset (a new note, syllable, or re-attack) with no silence before it; the rest before such an onset is recorded as one 10 ms frame | Built with G16 |
| G16. How to find an onset with no silence before it (added and accepted 2026-12-12) | (A) A sudden rise in level across the cochleagram's channels, threshold 4 dB chosen on the fit half of URMP | Prototype: URMP test-half note onsets found 0.51 to 0.83; over-splits noisy sounds (open item) |
| G17. The shortest gap and event the detector resolves (added and accepted 2026-12-12) | (A) Keep the model's own 25 ms window and 10 ms step | As accepted |
| G18. What counts as an event (added 2026-12-12; proposed, not accepted) | Recommended (revised 2026-12-30): keep G5 (B) and G15 to G17 for the first fit; take up the model's own inferred events as the reference, an amendment of G5 (B), only once a noise source and a natural-sound proposer exist and a simulation check recovers a known prior | Pilots 2026-12-12: the search cannot yet label natural recordings; with events proposed, neither the one-event nor the two-event fit found the cello's two notes, so the pilot does not say which the model prefers |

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
§2.1 explains it.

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
  are (§2, G4).

## 2. The timing prior pilot (G4 to G9)

### 2.1 The timing prior, in plain terms

Each source in the model has two hidden numbers for its rests (and,
separately, two for its event durations) [paper App. A.2, Eqns A.9 to
A.10]:

- a **typical rest**, on a log scale (μ): whether the source's events come
  quickly or slowly;
- a **regularity** (τ, the precision of log rests: one over their variance): whether
  every rest is about the same, as in a metronome, or they vary, as in
  speech.

Each of a source's rests is then drawn independently: its log is normal,
with mean μ and standard deviation 1/√τ [paper Eqn A.9]. For example, with
μ = log(0.2 s) and 1/√τ = 0.1, most rests fall between about 0.16 and
0.24 s (within two standard deviations, e^±0.2); with 1/√τ = 0.5, between
about 0.07 and 0.54 s.
The prior over the two numbers is a normal-gamma with four settings:

- μ0 = −1: across sources, the typical rest is centered on e^−1 = 0.37 s.
- α0 = 2.5, β0 = 1: how regular sources are expected to be, and how
  variable that is across sources.
- λ0 = 0.5: how widely typical rests spread around 0.37 s. In this prior
  that spread also shrinks as regularity grows, so a source with very
  regular short rests (such as 40 ms, far from 0.37 s) is judged less
  likely than its regularity alone would say. PR #119 (M3) calls this
  "the mean coupled to the precision".

In equations (the same as [methods.md §1.2](../methods.md), and
`priors.NormalGammaMarginal`), for one source with log rests
$x_j = \log r_j$, $j = 1, \dots, k$:

$$
\tau \sim \mathrm{Gamma}(\alpha_0, \text{rate } \beta_0), \qquad
\mu \mid \tau \sim \mathcal{N}\!\left(\mu_0,\ \frac{1}{\lambda_0 \tau}\right), \qquad
x_j \mid \mu, \tau \sim \mathcal{N}\!\left(\mu,\ \frac{1}{\tau}\right) \text{ independently.}
$$

Here $\mathcal{N}(m, v)$ is a normal with mean $m$ and variance $v$. The
variance of $\mu$ is $1/(\lambda_0 \tau)$: it shrinks as $\tau$ grows,
which is the coupling just described. $\lambda_0$ acts as a number of
pseudo-rests: the prior counts as much as $\lambda_0 = 0.5$ observed
rests at $\mu_0$. Under the prior the mean of $\tau$ is
$\alpha_0 / \beta_0 = 2.5$, a typical standard deviation of log rests of
about $1/\sqrt{2.5} = 0.63$.

After $k$ rests with mean $\bar x$ and sum of squared deviations
$S = \sum_j (x_j - \bar x)^2$, the posterior over $(\mu, \tau)$ is again
normal-gamma, with

$$
\lambda_k = \lambda_0 + k, \qquad
\mu_k = \frac{\lambda_0 \mu_0 + k \bar x}{\lambda_k}, \qquad
\alpha_k = \alpha_0 + \frac{k}{2}, \qquad
\beta_k = \beta_0 + \frac{S}{2} + \frac{\lambda_0 k (\bar x - \mu_0)^2}{2 \lambda_k}.
$$

$\mu_k$ is the estimate of the typical log rest: a weighted average of
$\mu_0$ (weight $\lambda_0$) and the observed mean (weight $k$). The
estimate of the regularity is $\alpha_k / \beta_k$. These formulas
contain only $k$, $\bar x$ and $S$, so the order of the rests does not
change them (the first point below), and every rest counts with weight
1 however old it is (the second point).

Three things follow from this prior, all relevant to the misses
[measured: PR #119 §1 and §2]:

- Only the set of rests counts, not their order. A source whose rests go
  40, 40, 120, 40, 40, 120 ms (a gallop) is scored as irregular, however
  long it repeats.
- All past rests count forever. A long, perfectly regular sequence makes
  the model ever more certain about that source.
- The two together push ABA toward two streams as the sequence goes on,
  even at 0 st, where the A and B tones are identical (result 5). In an
  ABA- sequence with 80 ms slots and 40 ms tones (Itatani & Klump's):
  - *Heard as two streams*, the A tones alone have every rest 120 ms, and
    the B tones alone every rest 280 ms. Each stream is perfectly regular.
    By the second point, each new identical rest raises the model's
    estimate of that stream's regularity (τ: $\alpha_k/\beta_k$ grows because
    $S$ stays 0 while $k$ grows), so it predicts the next rest
    ever more sharply, and the probability it gives each new rest keeps
    rising.
  - *Heard as one stream*, the rests are 40, 40, 120 ms, repeating. By the
    first point, the model sees only a set of rests whose logs differ by
    log 3 = 1.1, so its estimate of the spread settles at a fixed value and
    the probability it gives each new rest stops rising.

  So with every triplet the two-stream explanation gains a little more
  over the one-stream explanation, from timing alone: +5.6 log odds after
  4 triplets, +61 after 23, +228 after 60 [measured: PR #119 §2,
  `rhythm_prior_candidates.py aba`].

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
published, and the list says so. Cho decided on 2026-12-04 that numbers derived
from NC recordings may be published here (§6).

### G7. How to fit the timing prior, and test its form

The fit and the test both use one score: **how well the prior predicts
each rest of a recorded source from the rests before it.** Step by step,
for one source in a recording, with rests r1, r2, ..., rn (from G5's
detector):

1. Before any rest is heard, the prior gives a probability density for
   r1. With the paper's settings it is centered on 0.37 s and broad.
2. After r1 is heard, the model updates its estimate of this source's
   typical rest μ and regularity τ, and gives a density for r2. After r1
   and r2, a density for r3; and so on. Each is a Student-t on the log
   rest, in closed form [paper Eqns A.9 to A.10; `priors.NormalGammaMarginal`]:

   $$
   x_{k+1} \mid x_{1:k} \sim t_{2\alpha_k}\!\left(\mu_k,\ \frac{\beta_k (\lambda_k + 1)}{\alpha_k \lambda_k}\right),
   $$

   a Student-t with $2\alpha_k$ degrees of freedom, location $\mu_k$ and
   squared scale $\beta_k (\lambda_k + 1)/(\alpha_k \lambda_k)$, with
   $\lambda_k, \mu_k, \alpha_k, \beta_k$ from §2.1 after the first $k$
   rests ($k = 0$ gives the prior's own settings). Its log density at $x$ is

   $$
   \log\Gamma\!\left(\alpha_k + \tfrac12\right) - \log\Gamma(\alpha_k)
   - \tfrac12 \log(2\pi\alpha_k s_k^2)
   - \left(\alpha_k + \tfrac12\right) \log\!\left(1 + \frac{(x - \mu_k)^2}{2\alpha_k s_k^2}\right),
   \qquad s_k^2 = \frac{\beta_k (\lambda_k + 1)}{\alpha_k \lambda_k}.
   $$

3. The score of the source is the sum of the logs of these densities at
   the rests actually observed: log p(r1) + log p(r2 | r1) + ... +
   log p(rn | r1, ..., rn−1). In symbols, with $x_j = \log r_j$,

   $$
   L(\text{source}) = \sum_{j=1}^{n} \log p(x_j \mid x_{1:j-1})
   = \log p(x_{1:n}),
   $$

   the log of the marginal likelihood: the probability density of all n
   log rests, averaged over every possible μ and τ, weighted by the prior.
   It has the closed form of methods.md §1.2:

   $$
   \log p(x_{1:n}) = \log\Gamma(\alpha_n) - \log\Gamma(\alpha_0) + \alpha_0 \log\beta_0
   - \alpha_n \log\beta_n + \tfrac12 \log\frac{\lambda_0}{\lambda_n} - \tfrac{n}{2}\log 2\pi.
   $$

4. The score of a corpus is the sum over its sources, divided by the
   total number of rests: the average log density per rest, in nats,

   $$
   \bar L(\text{corpus}; \theta) = \frac{\sum_{s} L(s)}{\sum_{s} n_s},
   \qquad \theta = (\mu_0, \lambda_0, \alpha_0, \beta_0),
   $$

   where the sums run over the corpus's sources $s$, source $s$ has $n_s$
   rests, and $L(s)$ is computed with settings $\theta$.

A prior whose predictions are close to the rests that actually come next
scores higher. A difference of 0.1 nats per rest means one prior gives
the observed rests, on average, e^0.1 = 1.1 times the density the other
gives.

The settings fitted are θ = (μ0, λ0, α0, β0) (§2.1), and τ_m where a
form has one: the fit chooses the values that maximize $\bar L$ on the
fitting half.

- **(A) Fit on one half, test on the other.** Split each corpus into two
  halves by recording (and by talker or bird, so that no talker is in
  both).
  - *Fit:* on the first half, choose each candidate form's settings to
    give the highest score (above). The paper fitted its GP priors the
    same way, by maximizing the marginal likelihood of its clips [paper
    App. A].
  - *Test:* on the second half, compute each fitted form's score. The form with the higher value predicts
    unseen natural rests better. A bootstrap over recordings gives the
    uncertainty of each setting and of each difference between forms.
  - *Candidate forms*, from PR #119:
    - order ignored (now) against a repeating pattern of up to 3 rest
      lengths (M2), which would let a gallop count as regular;
    - typical rest tied to regularity (now) against independent of it
      (M3);
    - all past rests counting forever (now) against old rests fading
      with time constant τ_m (M4): a rest τ_m seconds old counts e^−1 =
      0.37 as much as the latest one. In the §2.1 updates, each past rest
      $j$ gets weight $w_j = e^{-(t - t_j)/\tau_m}$, where $t_j$ is when
      it ended and $t$ is now; $k$ becomes $\sum_j w_j$, $\bar x$ the
      weighted mean and $S$ the weighted sum of squared deviations. The
      score in step 3 is still the sum of the log predictive densities,
      but it no longer equals a single closed-form marginal likelihood.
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

### G13. A second candidate: how many sources a scene has, and how long each lasts

Added 2026-12-05 at Cho's request; accepted the same day. G4 chose
event timing as the first prior to measure; this is a candidate for the
second.

**The prior today** ([methods.md §1.1](../methods.md), `priors.log_prior_structure`;
paper Table A.1). For a sound of duration $T$ seconds:

- the number of sources $n$ is Poisson with mean $\lambda T$, with
  $\lambda = 1$ source per second, conditioned on $n \ge 1$. BASS's code
  uses Poisson with mean 1 whatever the duration; we follow the paper;
- each source's first onset is uniform over $(0, T)$;
- each source makes $m$ events, with $m$ Geometric(1/2) on $1, 2, \dots$
  (mean 2), spaced by the timing prior of §2.1. After its last event the
  source is silent until the end of the sound.

Neither $\lambda$ nor the Geometric's 1/2 was measured from sound; both
were set by hand, like the timing prior's settings.

**Does $n$ grow without limit as $T$ grows?** Yes: the expected number
of sources is $\lambda T / (1 - e^{-\lambda T})$, which is 3.2 for a
3.1 s sound and 19 for a 19 s sound. But $n$ counts every source that
sounds at some time in the clip, not the sources sounding at once.
Sources do leave: each makes about 2 events and then stops. With the
timing prior's typical event and rest of $e^{-1} = 0.37$ s, a source with
2 events lasts about 1.1 s (a rough figure from typical values, not a
mean, since the timing prior has heavy tails). Sources then arrive at
1 per second and each lasts about a second, so about one source sounds
at any moment, however long the clip. So the prior describes a scene in
which new sources keep arriving at a fixed rate and each leaves soon,
not one in which sources pile up. Whether real scenes have that rate,
and sources that short-lived, is what G13 would measure.

**What it does to splitting a sequence into sources.** The prior on the
events, summed over sources, is $(1/2)^{\text{total events}}$, whatever
the split, so it does not favor one source or several. The rest of the
structure prior (Poisson, the $n!$ labelings, the factor 1/3 per source
for its kind) multiplies by $\lambda T / 3$ for each source added. For
a 3.1 s ABA sequence (C02) that is 1.03, a gain of 0.03 nats per extra
source. For 19 s (60 triplets, reference test 5) it is 6.3, a gain of
1.8 nats per extra source. So in long sounds the structure prior alone
favors more sources. This is the structure prior only: each added source
also brings its own continuous latents (mean frequency, mean level,
onset, trajectories), whose prior densities cost several nats each and
usually outweigh it [not measured here]. Whether this matters for
reference tests 3 and 5 would be checked in closed form, as G11 step 5
does for the timing prior.

**What to measure.** From recordings in which each event is labeled with
the source that made it:

- the **arrival rate**: new sources per second;
- each source's **number of events** and **lifetime** (first onset to
  last offset). A source that is still sounding when the recording ends
  has its lifetime cut short, so these are estimated as survival times
  (censored data), not as plain averages.

Single-source corpora (LibriSpeech files, URMP stems) cannot give an
arrival rate, since each file has one source by construction, and their
file boundaries cut sources at arbitrary points. G13 needs scenes with
several sources and labels saying which source made each event:
candidates are meeting recordings with talker turns, such as the AMI
corpus (license to check), and annotated fixed-site soundscapes (G9).

- **(A) Candidate for later, two forms compared.** Measure the arrival
  rate, events per source and lifetimes on held-out data as in G7, and
  compare two forms:
  - *now*: Poisson arrivals over the whole clip, Geometric number of
    events;
  - *birth and death*: sources already present at the start of the
    clip plus Poisson arrivals, each living a time drawn from the
    measured lifetime distribution. Then the number sounding at once
    stays near arrival rate × mean lifetime, and only the arrivals grow
    with $T$.

  Measured after the timing pilot's fits (G11 step 4), with the same
  rules as G5 to G8. Nothing in the model changes before then.
- **(B) Change the prior now**, for example to Poisson(1) per scene as
  in BASS's code. Rejected: that is a hand-set choice made because of
  how it might change our results, which G1 does not allow.

**Recommendation: (A).**

**What a result means for us:**

- If real scenes have far fewer than 1 new source per second, the prior
  expects too many sources in long sounds, and its push toward splitting
  long sequences (the factor $\lambda T/3$ per source) is larger than
  sound justifies.
- If sources in real scenes last much longer than about a second, the
  Geometric(1/2) number of events is too small, and a long, steady
  source (one ABA stream over 19 s) is less likely under the prior than
  it should be.
- If the birth-and-death form predicts held-out scenes better, the
  number of sources should be modeled as sources present at once, not
  as a count that grows with the clip.

### G15. What ends an event (added 2026-12-12)

The fixed detector of G5 (B) ends an event only at a quiet gap: at least
20 ms with the level 30 dB or more below the recording's loud parts.
The URMP check ([corpora/detector-check.md](../../corpora/detector-check.md),
Check 2) showed what that misses: 48% of URMP's notes (14137 of 29481)
start less than 20 ms after the previous note ends, so a legato phrase
or a slurred run comes out as one long event. The same happens to
syllables joined without a stop closure in speech, and to fast trills in
birdsong.

Why it matters for the model: within one event, the model's frequency
follows a smooth curve (the frequency GP, lengthscale 2.5 s; methods.md
§1.3), so a step from one note to the next fits poorly inside a single
event. The model can only follow a melody played legato by starting a
new event at each note, with a very short rest between them [reasoning
from the model's definition, not yet tested by running the model]. A
timing prior measured with silence-only events would say that rests of
about 10 ms are rare, and so would count against that reading.

- **(A) Silence only**, as the detector stands.
- **(B) Silence, or a new onset.** An event also ends where a new note,
  syllable or re-attack starts with no silence before it. The rest
  before such an onset is recorded as one 10 ms frame, the shortest the
  model's cochleagram can represent (the model's rests are log-normal,
  so a rest of zero is not allowed).
- **(C) Decide after a model check:** run the model on a few legato
  clips and see whether it prefers one event or one per note.

**Accepted 2026-12-12: (B)** (Cho). The model check of (C) is still
worth running once G16 is settled, to confirm the reasoning above.

### G16. How to find an onset with no silence before it (added 2026-12-12)

- **(A) A rise across cochleagram channels.** For each 10 ms frame of
  the model's cochleagram, take the mean over channels of how much each
  channel's level rose over the previous 30 ms (falls count as zero). A
  peak of at least θ dB, at most one per 50 ms, is an onset; an event is
  split there if the onset is more than 50 ms from the event's start and
  end. θ is chosen once, on the fit half of URMP, and checked on the
  test half. Works for any sound, pitched or not.
- **(B) A jump in a pitch tracker's output.** Only works for pitched
  sounds, so it would treat footsteps, knocks, and noisy bird calls
  differently from notes and vowels, against G5's one rule for every
  corpus.

Prototype of (A) (detector-check.md, Check 3): θ = 4 dB was the best of
1 to 6 dB on the fit half (65 tracks). On the test half (84 tracks),
the share of note onsets with a detected onset within 50 ms rose from
0.51 to 0.83, the share of detected onsets within 50 ms of a note onset
went from 0.66 to 0.68, and the share of legato note onsets found rose
from 28% to 75%. Not yet run on speech, birdsong or everyday sounds.

**Recommendation: (A)**, with θ = 4 dB fixed from the URMP fit half,
then listened to on the other corpora before any rest statistic is
computed.

**Accepted 2026-12-12: (A)** (Cho). Open item: on the listening sheet,
θ = 4 dB splits noisy sounds. Each footstep gets 2 to 5 added onsets
from small flickers in the scuff noise, and talker 1 gets about 6 onsets
per second. Any change to the rule for noisy sounds will be proposed as
its own decision, not made by retuning θ.

### G17. The shortest gap and event the detector resolves (added 2026-12-12)

The detector measures level in 25 ms windows every 10 ms, the model's
own cochleagram frame. A gap much shorter than the window is smeared,
so it reads shallower than it is. On the listening sheet (2026-12-05)
the chaffinch's trill syllables merge into events 2 to 4 s long: the
level dips by only about 10 dB between syllables, which does not reach
the threshold. How much of that shallowness is the window, and how much
is background noise filling the gaps, was not measured. G16's rise
onsets may split some of these syllables anyway.

- **(A) Keep the model's window.** The prior then describes events the
  model can separate; events closer together than the window are ones
  the model's cochleagram cannot separate either.
- **(B) A finer window** (for example 5 ms), so trills split. The prior
  would then describe rests the model cannot resolve in its input.

**Recommendation: (A).**

**Accepted 2026-12-12: (A)** (Cho).

### G18. What counts as an event (added 2026-12-12; revised 2026-12-30)

G18 asks whether to amend accepted decision G5 (B). G5 (B) fixed one
detector's settings before any rest statistic is looked at, used corpus
labels only to check it, and put the model's own events, option G5 (C),
off until later (G9). G18 (A) would make the model's events the reference
the detector is scored against. The text below was revised on
2026-12-30 after an adversarial review (a fresh Claude reviewer given
only this document, its sources and the code); the version proposed on
2026-12-12 is at commit `82ca4c2`.

**Why this decision.** Looking at the listening sheet, Cho found
boundaries he could see in the cochleagram that the G15 to G17 rule
misses or places doubtfully. Examples are the "s" between "was" and
"four" in talker 2 near 1 s, and legato notes in the cello. What I
measured for those two, on 2026-12-12, with scratch scripts that were
not committed (the audio is not on the machine used for the 2026-12-30
revision, so these numbers have not been reproduced):

- In talker 2, the rule does put an onset at 1.05 s, where the top 16
  channels rise from 50 to 76 dB as the fricative starts.
- In the cello, legato note changes give rises of 3.5 to 4.5 dB, right
  at the 4 dB threshold, so some are missed. A pitch change with no new
  attack raises some channels and lowers others, and the rule counts only
  the rises.

I also tried a rule that counts change in both directions: the mean over
channels of the absolute level change over 30 ms, with its threshold,
6 dB, chosen on URMP's fit half. On the test half it was not better on
both measures at once: it found 0.85 of note onsets against 0.83 for the
rise rule (recall), but 0.63 of its onsets were at a labeled note against
0.68 (precision), and it found 80% of legato onsets against 75%. These
numbers are from the same uncommitted scratch run of 2026-12-12 and have
not been reproduced.

The literature has no agreed definition of an event. Four families of
definition are in use:

- **A discontinuity in the signal.** In music research, an onset is a
  burst of energy, a sudden spectral change, or a change in the signal's
  statistics (Bello et al. 2005, *IEEE Trans. Speech Audio Process.*
  13(5):1035 [abstract]). In speech, Stevens' acoustic landmarks are
  abrupt spectral changes (Stevens 2002, *JASA* 111(4):1872 [abstract]).
- **A point where prediction fails.** Event segmentation theory puts
  boundaries where prediction error rises (Zacks et al. 2007, *Psychol.
  Bull.* 133(2):273 [abstract]). Listeners place boundaries at notes with
  high surprisal in melodies (Pearce, Müllensiefen & Wiggins 2010,
  *Perception* 39 [from memory, not checked]), and infants place word
  boundaries at high-surprisal syllables (Saffran, Aslin & Newport 1996,
  *Science* 274:1926 [from memory, not checked]).
- **Scene-analysis heuristics.** Bregman's continuity and old-plus-new
  principles: an abrupt change signals a new sound [from memory].
- **A hidden variable of a generative model.** In BASS, an event is a
  stretch during which a source is on [paper §2].

Each of these depends on an observer. A musician marks notes, a
phonetician marks phones, and a starling may mark something else. The
prior this pilot fits is the prior over the model's own event variables,
so the events that the prior describes are the ones the model would infer
for the recording. The rule of G15 to G17 is a stand-in for that.

- **(A) The model's inferred events as the reference, the rule as a
  fast stand-in.**
  1. Run the model's structure search (`search.py`, design C9 and C10)
     on a sample of short clips from each corpus. Its inferred events are
     the reference.
  2. Score the rule against the reference on half the sample. Any change
     to the rule is chosen on that half and checked on the other half.
  3. Apply the rule to the whole corpus, and report its measured
     disagreement with the reference next to every fitted number.
  4. Fit the timing prior's parameters by the marginal likelihood of the
     sample: the probability of the recordings with the event variables
     integrated out, not fixed at the best explanation. This is the
     paper's route for its Gaussian-process priors: "The meta-source
     parameters ... were inferred by variational inference, along with
     the source parameters and unconditioned event variables, to maximize
     the marginal likelihood of the full set of sounds" (App. A, p. 34).
     In practice the refit uses draws of the events from their posterior
     (or a variational fit), not the single best explanation.
  5. Before step 4 is run on recordings, check that it recovers a known
     prior: draw scenes from the model with known timing-prior
     parameters, run steps 1 and 4, and compare the fitted parameters
     with the true ones.

  Why step 4 is not "infer with a broad prior, refit to the best
  explanation, repeat until it stops changing", as proposed on
  2026-12-12. That loop is a plug-in (hard) expectation-maximization,
  not empirical Bayes, and it is biased toward a prior that is too
  regular. In a toy model (`tools/measurements/prior_refit_toy.py`;
  log durations with spread 0.5, observed with inference noise of
  spread e), the loop converges, from all six starting priors, to a
  spread of 0.450 when e = 0.2 and to 0 when e = 0.5. Refitting to
  posterior draws gives 0.499 and 0.505, and the marginal likelihood
  gives 0.501 and 0.505. The loop's fixed point does not depend on the
  starting prior, so the check proposed on 2026-12-12 ("the result does
  not depend on the starting prior") passes while the spread is wrong.
  The spread is the regularity term that G7's candidate forms are
  compared on. The same bias can act on the number of events: a prior
  that favors few events makes the search merge events, and a refit to
  those merged events favors longer events. Step 5 is there to measure
  that on scenes where the truth is known.

- **(B) The rule alone, with labels as a check**, as G5 (B) and G15 to
  G17 stand. The detector's settings stay fixed before rest statistics
  are seen, and URMP notes and LibriSpeech words and phones are used to
  measure how often it misses or adds an event. This is cheap, does not
  depend on the timing prior it feeds, and the paper itself relied on
  annotations where it fitted priors to natural sound: "We conditioned
  the model on the annotated secondary event variables to facilitate
  stable inference" (App. A, pp. 33 to 34). Its weakness is that labels
  are other observers' events (a musician's notes, a phonetician's
  phones), so a disagreement with them does not say whether the rule or
  the labels match the model's event variables.
- **(C) The model's inferred events alone**, fitting the prior only on
  the clips the model can label.

Known limits of (A), before any pilot:

- **The search proposes events with its own hand-made detector**
  (`detect.py`, rises across channels, design C9 (A)). It can merge or
  drop the proposed events, and it finds new ones only in what the best
  explanation leaves unexplained. So the model's events can only fall
  where some detector proposed them.
- **There is no noise source** (design C5 in
  [milestone-c.md](milestone-c.md); proposed design U1 to U8 in PR #182).
  Fricatives, footsteps, and scuffs have to be explained with tones or
  harmonic sounds. Until a noise source is built, the model's events for
  speech and everyday sounds are not a sound reference. G8 counts a
  prediction only if all four corpora give it, so until then (A) cannot
  give a reference for two of the four (speech and everyday sounds), and
  G8 cannot be met with (A).
- **Cost.** The search takes 20 to 74 minutes per 0.5 s stimulus, and
  5.7 to 9.2 hours per ABA sequence
  ([results/scene-grammar.md](../../results/scene-grammar.md)).

**Feasibility pilot (2026-12-12): not feasible as built.** I ran the
search on two short cuts, scaled to 65 dB SPL:

- the cello at 33.3 to 34.6 s (URMP 01 Jupiter), which holds 2 labeled
  notes, at 33.45 s (123 Hz) and 34.11 s (185 Hz);
- talker 2 at 0.9 to 1.35 s, the "s" and the start of "four".

What I found (from the run's console output; the command and outputs
were not saved, and the audio is not on the machine used for the
2026-12-30 revision, so these were not reproduced):

- **The proposer fires far too often on natural sound.** The search's
  detector (`detect.py`) proposes 20 onset groups for the cello's 2
  notes, and 8 for 0.45 s of speech. Most of these are bow noise,
  vibrato and formant movement.
- **The candidates it offers are mostly wrong.** For the cello, most are
  pure tones (20, 35, 146, 167 Hz, ...). The harmonic candidates are at
  f0s that match neither note, for example 495, 897 and 374 Hz. Neither
  note's f0 was offered as a harmonic candidate.
- **It is too slow.** After 20 minutes the cello run was at round 7 of
  20 and the speech run at round 2 of 8. A first run on longer cuts
  (2.5 s and 1 s, with 34 and 20 rounds) was lost when the cloud machine
  restarted after 14 minutes. Neither run finished, so there are no
  inferred events to compare with the rule.

**Second pilot (2026-12-12): events proposed, the model judges.** The
paper's App. A also fitted one source per 2 s clip, but with the events
fixed at the dataset's annotated onsets and offsets; it compared no event
hypotheses. This pilot departs from that: event hypotheses are proposed,
one harmonic source is fitted with events at those times, and the
hypotheses are compared by Laplace log posterior (the Laplace estimate of
the log evidence, plus the log structure prior). Each hypothesis was fitted
from one starting point with one random seed
(`tools/corpora/pilot_model_events.py`), where the accepted design C10
fits from every starting point the candidates allow and ranks by
variational evidence, using Laplace only to screen.

The cut is the cello at 33.44 to 34.60 s, scaled to 65 dB SPL. On this
cut, the G15 to G17 rule's onsets (33.462 and 34.092 s) match the two
URMP notes (33.454 s at 123 Hz and 34.110 s at 185 Hz). Whether the change
is legato was not checked: the URMP note durations leave a gap of about
36 ms between the notes. The variants were:
- one event over the whole cut;
- two events at the notes, which here is also the rule's proposal;
- three events, with note 1 split in the middle.

| Harmonics | 1 event | 2 events (notes = rule) | 3 events |
|---|---|---|---|
| 20 | −27428 | −27931 | −28057 |
| 60 | −25340 | −25422 | not run |

(The 3-event command and the raw outputs were not saved.)

The one-event hypothesis scores higher, by 503 log units with 20
harmonics and by 82 with 60. The fits are poor, though:
- The one-event fit puts f0 at about 146 Hz throughout, which is neither
  note.
- The two-event fit's second note stops near 165 Hz instead of 185 Hz.
- The two-event fit took 26 minutes for 1.16 s of sound.

What the pilot does not show is why one event scores higher. The
2026-12-12 text named three causes; the review found that two of them do
not act that way (`tools/corpora/pilot_prior_terms.py`, which uses the
package's own priors and no audio):
- **One spectrum per source** applies to both hypotheses: the pilot
  builds one harmonic source for every hypothesis, so the one-event fit
  also has to explain both notes with one spectrum.
- **The f0 prior** favors two events for the stepped f0 track the notes
  need: relative to a flat track, the step costs 459.3 log units with
  one event and 115.4 with two.
- **The forced rest between events** acts against two events: the rest
  must be greater than zero, and each event has a 10 ms ramp, so the
  rendering goes silent at the junction.
- The structure prior differs by 0.7 (−2.43 for one event, −3.12 for
  two). At the pilot's starting values the timing prior differs by 3.2
  (−1.8 against −5.0) and the frequency prior by 57.3 (119.0 against
  61.7), both favoring one event; these are values at the start, not at
  the fitted values.

The fits did not reach either note, and the margin moved from 503 to 82
with the number of harmonics, a setting not chosen from data. The pilot
did not report the likelihood and prior terms of each fitted hypothesis
separately. So it does not show that the model, as built, prefers one
event over a legato note change; it shows only that these fits found
neither note. A pilot that could show it would fit each hypothesis from
several starts and seeds, start the two-event fit from the stepped f0,
add the variant with two single-event sources (each with its own
spectrum), report each fit's terms, and rank by variational evidence.
With 60 harmonics, the second note's harmonics 55 to 60 (10.1 to
11.1 kHz) lie above the 10 kHz Nyquist frequency, and `sources.py`
renders them without a mask, so they alias; the one-event fit at 146 Hz
has no such harmonics. Those harmonics start 54 to 59 dB down, so the
effect is probably small, but it differs between the hypotheses.

So, as built, the model cannot label natural recordings. Three things
stand in the way:

1. a proposer that works on natural sound (the paper used a trained
   segmentation network; our design C1 left a learned proposer out for
   now, noting it could replace the hand-built one later; proposed
   design F1 to F7 in PR #183);
2. a noise source (design C5; proposed design U1 to U8 in PR #182);
3. a search fast enough for hundreds of clips.

**Recommendation (revised 2026-12-30): keep G5 (B) and G15 to G17 for
the first fit; make (A) a later amendment of G5 (B).** The first timing
fit uses the rule with its settings fixed, checked against URMP and
LibriSpeech labels, as accepted. (A) is taken up only when a noise source
and a proposer that works on natural sound are built, and after step 5
recovers known timing-prior parameters from sampled scenes. Until then
the rule's disagreements with labels, such as missed legato onsets, are
reported next to the fitted numbers and not used to change the rule after
rest statistics have been seen. The 2026-12-12 recommendation was (A),
"once the feasibility pilot is in"; the pilot found (A) not feasible as
built, and it gave no fallback.

**What a result means for us (if (A) is later taken up):**

- If the rule agrees with the model's events on the sample, the fitted
  prior describes the model's own events, and G15 to G17 stand.
- If they disagree in a consistent way, the rule is changed on the fit
  half of the sample, not by eye. An example would be the rule splitting
  noise that the model explains as one event.
- If step 5 does not recover the known parameters, the bias it measures
  is reported, and the corpus fit is not used until the procedure is
  changed.

## 3. What happens to current work (G10)

### G10. Current work

- **Timing likelihood (T1 to T7):** no change. The held-out runs
  (`queue_step3.ps1`, sent 2026-12-02) go on. σ_r is a listener parameter
  set on one threshold with the others left out, which G1 (A) allows.
- **Rhythm prior (PR #119, M1 to M8):** on hold; the PR was closed
  unmerged on 2026-12-05 and its design text stays on its branch
  (`claude/project-thread-4uszum` at `e39e599`). Its tool and tests are
  on main (`tools/rhythm/`), so every PR #119 number cited here can be
  recomputed. Its forms M2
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

## 4. Order of work (G11)

1. Cho accepts or changes G4 to G11. (The reference tests are already
   fixed by model-testing.md G2.)
2. Lists of recordings, with each license read on the provider's page.
   Downloads go to Cho's PC and are not committed.
   Done 2026-12-05: [corpora/README.md](https://github.com/choyun1/sonore-infer/blob/main/corpora/README.md).
3. The event detector (G5 (B)), its settings fixed, checked against
   LibriSpeech's word and phone timings and URMP's or MAESTRO's note
   times.
   LibriSpeech check done 2026-12-05: [corpora/detector-check.md](https://github.com/choyun1/sonore-infer/blob/main/corpora/detector-check.md).
4. Fits and held-out comparison of forms (G7), per corpus, with
   bootstraps. A results page, its ID to be assigned.
5. Closed-form checks of results 5 and 9 with each corpus's prior,
   expected outcomes written first.
6. Code: the fitted prior as an option, off by default (as PR #119's M7
   (B)); then reruns of results 2, 3 and 4 on the PC, expected outcomes
   written first.
7. The starling corpus, then G9's second stage.

## 5. Literature read for this note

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

## 6. Cho's answers

- 2026-12-04: numbers derived from non-commercial corpora (MAESTRO, much
  of xeno-canto) may be published in the repository; no audio is
  committed.
- 2026-12-05: G4 to G11 accepted, all as recommended. G13 accepted as recommended.
- 2026-12-12: G15 accepted, option (B): a new onset with no silence before it also ends an event. G16 accepted, option (A): onsets from a rise across the cochleagram's channels. G17 accepted, option (A): the model's 25 ms window.

## 7. Questions for Cho

- G18: should the events the model itself infers become the reference
  for what counts as an event, amending G5 (B)? Recommended (revised
  2026-12-30): not for the first fit. Keep G5 (B) and G15 to G17, and
  take up (A) once a noise source and a proposer that works on natural
  sound are built and a simulation check recovers a known timing prior.

Open item from G16: the rule over-splits noisy sounds.

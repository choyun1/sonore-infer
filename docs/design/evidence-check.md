# Checking the evidence estimates with a Markov chain Monte Carlo sampler — design

<!-- nav: MCMC check of the evidence; group: Model and testing -->

Open work on this design is tracked in GitHub issues [#220](https://github.com/choyun1/sonore-infer/issues/220) and [#232](https://github.com/choyun1/sonore-infer/issues/232).

Status: **accepted by Cho on 2026-12-11**: X1 to X8 as recommended,
including the changes made that day (X4 now (B), scattered chain starts,
whitened coordinates chosen by measurement, the threshold table in X6,
the "Foreseen problems" section). Written at
Cho's request (2026-12-11, project chat): explore NUTS (and PyMC) as a
check on how we compute hypothesis odds today, not as a replacement.
AI-assisted (Claude); code as of `75ef0b5`. Design only: no code changes
until Cho has answered the decisions below. The letter X ("cross-check")
is used because D, B, T, C, O, S, E, L, R, P, N, G, V, M, and K are taken,
and H and Q already name a hypothesis and the Hessian in
[methods.md](../methods.md).

## In short

**The problem.** Every log odds on the results pages is a difference of
two estimates of each hypothesis's evidence (the probability of the sound
under the hypothesis, its parameters integrated out). All three estimates
in use (Laplace, importance sampling from Laplace, variational importance
sampling) start from one Gaussian at the best fit. They disagree by up to
27 nats on B04's octave, and the importance estimates rest on effective
sample sizes of 1 to 15, so none of them is shown to be right.

**What was decided.** Check them with a method that assumes no Gaussian
shape: draw from each posterior with NUTS in Pyro and turn the draws into
an evidence by bridge sampling, with a product-space sampler as a second
check (X1 to X4); on B04's octave and just fifth at 0 ms (X5); with
convergence and agreement rules fixed before the runs (X6); after the code
passes test models whose evidence is known in closed form (X7); recorded
as experiment B05 (X8). When NUTS could not sample the two-note
posteriors, annealing with a cloud of particles replaced it for those
(X9), with its own pass rule (X10).

**What came of it.** Recorded as
[B05](../../results/two-notes.md#b05) (runs of 2026-12-20 and
2026-12-22 on Cho's PC). NUTS passed the X6 checks only on the octave's
one note, where bridge sampling agreed with all three B04 estimates within
3 nats. On the two-note hypotheses, annealing gave the same sign of log
odds as B04 for both stimuli (octave one note, fifth two notes), but
differed from each of B04's estimates by more than 3 nats, so by X6's
rule none of them is confirmed there. The octave's two annealing seeds
missed X10's 1-nat agreement by 0.2 nats. The product-space sampler (X3,
X4) has not been run.

## Terms

- **Evidence** $Z_H$: the probability of the observed cochleagram under
  hypothesis $H$, with all of $H$'s continuous parameters integrated out.
  Log odds between two hypotheses is the difference of their log
  evidences, plus the log ratio of their structure priors.
- **Nat**: the unit of a natural log. A difference of 3 nats in log
  evidence is a factor of about 20 in the odds.
- **MCMC** (Markov chain Monte Carlo): a method that draws from a
  posterior by a random walk whose long-run distribution is that
  posterior.
- **NUTS** (No-U-Turn Sampler): an MCMC method that moves along the
  gradient of the log posterior (Hamiltonian Monte Carlo) and chooses the
  length of each move itself.
- **Bridge sampling**: an estimate of the evidence from posterior draws
  and draws from a known density (here a Gaussian), found by an iteration
  over both sets of draws (Meng & Wong, 1996).
- **Product-space sampler** (Carlin & Chib, 1995): one chain that moves
  between hypotheses; the fraction of time it spends in each gives their
  odds.
- **Annealing** (here, sequential Monte Carlo): particles drawn from a
  starting Gaussian are moved in steps through densities between that
  Gaussian and the posterior, reweighted at each step; the product of the
  mean weights estimates the evidence.
- **R-hat**: how far separate chains disagree; 1 means they agree.
- **Effective sample size (ESS)**: the number of independent draws that a
  set of correlated or weighted draws is worth.

**Why.** Every log odds on the results pages is a difference of two
estimates of the **evidence** $Z_H = p(\mathbf{y} \mid H)$, the
probability of the observed cochleagram $\mathbf{y}$ under hypothesis $H$
with all of $H$'s continuous parameters $\boldsymbol\theta$ integrated
out (methods.md §3). All three estimates we have start from one point,
the posterior mode $\boldsymbol\theta^*$ found by Adam, and from the
Hessian there:

- **Laplace** (methods §3.2): a Gaussian centered at the mode with the
  Hessian's curvature, integrated in closed form.
- **Importance sampling from the Laplace Gaussian** (§3.3), 128 draws.
- **Importance sampling from a variational Gaussian** (§3.4), fitted by
  maximizing the evidence lower bound (ELBO) in coordinates whitened by
  the Hessian, 256 draws.

None of them is checked against an estimate that does not assume the
posterior is close to one Gaussian. Two measured facts say they need
checking:

1. **The estimates disagree by more than the effects we report.** In
   experiment B04's stored full runs (`results/data/B04/full/`, Cho's PC,
   2026-12-08), the log odds of two notes over the best one note for the
   octave at 0 ms asynchrony is −4.3 by Laplace, −28.5 to −39.5 by
   importance sampling from Laplace and −27.4 to −34.1 by importance
   sampling from the variational fit (ranges over the ten seeds, which
   change only the random draws; the fits are the same). For the just
   fifth at 0 ms it is +68.2 by Laplace and +53.3 to +60.0 by the
   variational estimate. Both estimates give the same sign here, but a
   27-nat difference between methods (a factor of about $e^{27}$ in the
   odds) is larger than many of the effects on the results pages.
2. **The importance estimates rest on very few draws.** Their effective
   sample size (ESS, methods §3.3; the number of equally weighted draws
   the weighted draws are worth) is 1 to 15 out of 128 or 256 for the best
   hypotheses in those two runs (up to 19.5 for one-note starts that do not
   win). With an ESS near 1, an importance
   estimate of $\log Z_H$ is in practice the log weight of the single best
   draw, which tends to fall below the true value by an amount that is
   unknown [inference: the log of an average of heavy-tailed weights is
   biased downward when few weights dominate]. So the variational column, which the results pages use as
   their main estimate since B02, is not shown to be right either.
3. **Some results rest on the Laplace width alone.** In experiment T01
   each log odds is about +200 from the fit at the mode minus about 210
   from the Laplace width term (T01 page, check of 2026-12-05), so its
   thresholds depend on the Hessian being a good description of the
   posterior's spread.

A Markov chain Monte Carlo (MCMC) sampler draws from the posterior
$p(\boldsymbol\theta \mid \mathbf{y}, H)$ itself, wherever its mass is,
with no Gaussian assumed. Its draws do not give $Z_H$ directly (X3 says
how to get it from them), but they give an estimate whose errors are
different from those of the three we have, and that can be made more
accurate by running longer. That is what makes it a check.

**How sources are marked.** [measured]: from a script, a results page or
raw output in this repository, named next to it. [inference]: my
reasoning, with its basis. [untested]: a property of a method or library
that I have not checked on our model.

## Decisions at a glance

| Decision | Accepted (2026-12-11) | Main alternative | What came of it |
|---|---|---|---|
| X1. What the result is used for | (A) A check only. Today's estimates stay the default; a disagreement is recorded, not acted on automatically | (B) Replace the evidence method if the check disagrees | As accepted: B05 is recorded as a check and no default changed (2026-12-30) |
| X2. Which sampler, in which library | (A) The No-U-Turn Sampler (NUTS) in Pyro, run on the existing `Scene.model()` | (B) NUTS in PyMC, through a custom PyTensor operation that calls our PyTorch code | Pilot of 2026-12-20 failed X6 on all four hypotheses; in recentered coordinates (2026-12-22) the octave's one note passed, the other three did not |
| X3. How to get hypothesis odds from MCMC | (C) Both: bridge sampling per hypothesis first, then a product-space (Carlin & Chib) sampler on one pair as a second, independent check | (A) Bridge sampling only; (B) product space only | Bridge sampling done (2026-12-22); the product-space sampler not run as of 2026-12-30 |
| X4. Settings for the product-space sampler (changed 2026-12-11) | (B) Pseudo-priors fitted to each hypothesis's NUTS draws (the half not used by the bridge's proposal); working prior from the bridge estimates, corrected afterwards | (A) Laplace Gaussians as pseudo-priors, working prior from the variational estimate | Not used, since the product-space sampler has not been run (2026-12-30) |
| X5. Which stimuli | (A) B04's octave and just fifth at 0 ms asynchrony, one note against two notes | (B) Add the fifth's "note plus whistles" (542 parameters) | As accepted (B05, 2026-12-20 to 2026-12-22) |
| X6. When a run counts as converged, and what counts as agreement | (A) Fixed criteria, written before the runs, each number with its source (X6) | (B) Judge after looking | Applied as written: the octave's one note passed and was confirmed against B04 within 3 nats (2026-12-22) |
| X7. Proving the code right before using it | (A) A test model whose evidence is known in closed form, run through the same code | (B) No separate test | Closed-form tests in `tests/test_mcmc.py`: bridge and product space on a regression model and a banana-shaped density, annealing on the same two (2026-12-22) |
| X8. Where it runs, where the code and the results go | (A) Code in `src/sonore_infer/mcmc.py` with a recipe for one job; runs on Cho's PC when it is free; results as experiment B05 on the two-notes page | (B) A tool script only | Code in `src/sonore_infer/mcmc.py` and `tools/mcmc/evidence_check.py`; results as B05 on the two-notes page; no recipe yet (2026-12-30) |
| X9. How to sample the two-note posteriors (accepted 2026-12-22; changed start accepted the same day) | (A) Annealing to the posterior with a cloud of particles (sequential Monte Carlo), which also gives the evidence, starting from a Gaussian that is wide (fitted to prior draws) in the level and spectrum coordinates and the Laplace Gaussian in f0 and timing | (B) Parallel tempering with NUTS; (C) new coordinates for the shared harmonics | Mixed start run on 2026-12-22 and made the default of `evidence_check.py anneal` |
| X10. When the annealing result counts (accepted 2026-12-22) | (A) It must reproduce the octave's one-note bridge value within 1 nat, two runs with different seeds must agree within 1 nat, and the X7 test models must pass | (B) Only the test models | Steps 1 and 2 passed and the fifth's two seeds agreed within 0.2 nats; the octave's two seeds missed the 1-nat rule by 0.2 (2026-12-22) |

## X1. What the result is used for

**Options.**

- **(A) A check.** The MCMC estimate is computed for a few hypotheses
  and compared with the Laplace, importance, and variational estimates
  for the same fits. The default evidence method does not change. If
  the MCMC estimate disagrees, the disagreement is written on the
  results page with its size, and any change to the default comes back
  to Cho as a separate decision (as model-testing G1 requires for any
  change to the model or its inference).
- **(B) A replacement candidate.** The same runs, with the intent of
  switching every result to MCMC if it is better.

**Recommendation: (A).** Cho asked for a check. MCMC also costs about
10 to 100 times as much as the variational estimate per hypothesis
[inference: X8's measured time per step], so running every results page
with it is not practical on one PC; the useful outcome is knowing which
of today's estimates to trust and on what kind of posterior.

**Independence from the prior values.** The model's priors will later be
measured from recordings (design sound-statistics.md). Nothing in this
design reads a prior's value: every method below uses only the function
$\theta \mapsto \log p(\mathbf{y}, \theta \mid H)$ that the scene already
gives, and the sampler's own settings (step size, mass matrix) are tuned
from the run itself. When the priors change, the same code runs
unchanged. The test of X7 uses a model with different numbers to check
this.

## X2. Which sampler, in which library

**NUTS** is Hamiltonian Monte Carlo (HMC) that chooses its own number of
steps per draw: it follows the gradient of $\log p$ through parameter
space with simulated momentum, and stops a trajectory when it starts to
turn back (Hoffman & Gelman, 2014, JMLR 15:1593). It needs the gradient
of the log density, which our PyTorch model already provides, and it
needs every parameter to live on the whole real line, which ours do not:
the f0 and level means and the first onset have uniform priors on an
interval. A sampler handles this by working with transformed parameters
(for example the log odds of the position inside the interval) and adding
the log of the transform's derivative to the density, so that the
evidence is unchanged.

**Options.**

- **(A) Pyro's NUTS on `Scene.model()`.** `Scene.model()` already writes
  every hypothesis as a Pyro program (design milestone-c C7): each
  parameter is a `pyro.sample` site with the same distribution that
  `Scene.log_prior` scores, and the likelihood is a `pyro.factor`. Pyro
  transforms the bounded parameters itself. Pyro is already an optional
  dependency (`pyro` extra) and is in `uv.lock`. [measured: a 30-step
  NUTS run on the octave's one-note hypothesis (118 parameters) ran and
  returned draws of every site, on this cloud machine, 2026-12-11,
  script `/tmp/pyrocheck.py`, not committed.]
- **(B) PyMC.** PyMC's models are built from PyTensor operations. Our
  cochleagram and sources are PyTorch code, so they would enter PyMC as
  one custom operation (a PyTensor `Op` whose forward and gradient call
  PyTorch). That works, but it means two automatic-differentiation
  systems and a hand-written bridge between them, and the bounded
  parameters' transforms would have to be written again in PyMC.
- **(C) Our own HMC.** Short to write, but step-size and mass-matrix
  tuning are where samplers go wrong, and Pyro's are tested.

**Recommendation: (A).** It reuses the program the evidence code already
scores, so the sampler and today's estimates use the same density by
construction (§X7 checks this numerically: the Pyro density at the mode
must equal `Scene.log_joint` there, apart from the transform terms).
PyMC would add a second framework for no gain in this check.

**Settings within (A)**, all standard and none tuned per stimulus:

- start chain 1 at the Adam mode the existing fit found, and chains 2
  to 4 at scattered points: a draw from the Laplace Gaussian with its
  covariance multiplied by 9 (three times its widths), and the end
  points of the other starts' Adam fits (for one note, the fits started
  at the other f0s, refitted with this hypothesis's harmonics), so that
  the chains do not all begin in the same region (see §"Foreseen
  problems", item 1);
- **whitened Gaussian-process coordinates** (added 2026-12-11). Each
  trajectory's 51 deviations have a Gaussian-process prior with a smooth
  part (lengthscale 2.5 s for f0, 0.18 s for level), a constant offset
  within the event, and independent jitter at each point (0.1 ERB, 0.5
  dB) (`priors.TrajectoryPrior`). NUTS samples 51 independent standard
  normals $\mathbf{z}$ instead, and the model computes the deviations as
  $L\mathbf{z}$, with $L$ the prior's Cholesky factor (a
  "non-centered" parameterization). The prior then has no correlations
  for the sampler to follow. The change is of coordinates only: the
  density gains the constant $\log|\det L|$, which is included, so the
  evidence is unchanged (checked by the X7 test that compares Pyro's
  density with `Scene.log_joint`). Whether it is faster here is not
  known: the dense mass matrix below learns a linear correction anyway,
  and when the data pin the trajectory much more tightly than the prior
  does, prior-whitened coordinates can sample worse (Papaspiliopoulos,
  Roberts & Sköld, 2007, Statistical Science 22:59). The short cloud run
  (X8 step 2) runs both coordinate systems on the octave's one-note
  hypothesis and the pilot uses the one with more effective draws per
  second. The choice is made on effective draws per second and the
  X6 convergence checks only, never on the evidence values. If the two
  coordinate systems give log evidences that differ by more than 3 nats
  (X6's agreement limit), that is reported as a failure of the sampler on
  that hypothesis, not resolved by picking one. Whitening matters most when the kernel settings are inferred
  (option `infer_kernel`), where sigma and the deviations form a
  funnel-shaped posterior that no mass matrix corrects;
- a **dense mass matrix** adapted during warm-up (`full_mass=True`). The
  f0 and level trajectories are Gaussian processes whose values at
  neighboring times are strongly correlated; a diagonal mass matrix
  would make NUTS take very small steps along those correlations
  [inference];
- 4 chains, 1000 warm-up steps and 1000 kept draws each; maximum tree
  depth 8 (at most 255 gradient evaluations per draw).

## X3. How to get hypothesis odds from MCMC

MCMC draws from the posterior of $\theta$ given one $H$, but the
normalizing constant $Z_H$ cancels in how it works, so it does not
estimate $Z_H$ by itself. Two standard ways get evidence or odds from
MCMC:

- **Bridge sampling** (Meng & Wong, 1996, Statistica Sinica 6:831;
  Gronau et al., 2017, J. Math. Psych. 81:80). For each hypothesis
  separately: take the MCMC draws, fit a Gaussian $g$ to half of them
  (their mean and covariance), draw as many points from $g$, and solve
  the iterative bridge equation that uses both sets of draws to estimate
  $Z_H$. Unlike importance sampling from $g$ alone, it does not need $g$
  to cover the posterior's tails, only to overlap it. It gives
  $\log \hat Z_H$ for each hypothesis, so it can be compared with the
  Laplace, importance, and variational columns one hypothesis at a time,
  and it has a standard error from the draws (Frühwirth-Schnatter, 2004,
  Econometrics Journal 7:143). The other half of the draws is kept out
  of the fit of $g$ so that $g$ does not overfit the draws it is
  scored on.
- **Product space** (Carlin & Chib, 1995, JRSS B 57:473). One chain
  moves over the pair (which hypothesis, all hypotheses' parameters). If
  the current hypothesis is $H_k$, its parameters $\theta_k$ take a NUTS
  step on its posterior, and every other hypothesis's parameters are
  drawn from a fixed **pseudo-prior** $g_j$ (any distribution; it
  affects only efficiency, not correctness). Then the hypothesis is
  redrawn given all the parameters, with probability proportional to
  $p(\mathbf{y}, \theta_k \mid H_k)\, p(H_k) \prod_{j \ne k} g_j(\theta_j)$.
  The fraction of steps spent in each hypothesis estimates its posterior
  probability, so the log odds come from visit counts. It never
  computes a $Z_H$.

**Options.** (A) bridge sampling only; (B) product space only; (C) both,
bridge first on every pilot hypothesis, then product space on one pair.

**Recommendation: (C).** Bridge sampling answers the question we
actually have: which of the three columns is right for each hypothesis,
not only for the odds. Its per-hypothesis numbers also show whether a
disagreement comes from the one-note or the two-note side. The product
space sampler is the method discussed in the project chat; it is useful
as a second check because its error comes from a different place
(mixing between hypotheses rather than the overlap of $g$ with the
posterior), and it reuses the same NUTS step. Run on the octave pair
only, it adds one run. If the two MCMC methods agree with each other,
that agreement is the evidence that the check itself works on our model.

Rejected: **thermodynamic integration or stepping-stone sampling** (a
sequence of MCMC runs from prior to posterior, with the likelihood raised
to powers between 0 and 1). It is the most robust of these, but it needs
about 10 to 30 separate MCMC runs per hypothesis [inference: usual
numbers of temperatures in the literature], and with the cochleagram
likelihood the prior end of the path is far from the posterior.
*Later (2026-12-30):* this rejected the method in its weakest form. The
generalized stepping-stone method (Fan et al., 2011) starts from a fitted
reference, not the prior, and X9 (A) adopted that path.

## X4. Settings for the product-space sampler

The product-space sampler has two settings that change only its
efficiency: the pseudo-priors $g_j$ and a **working prior** over
hypotheses $\pi(H)$, which replaces $p(H)$ during the run and is divided
out afterwards. With $\pi(H) = p(H)$, a hypothesis that is $e^{30}$
times less probable would essentially never be visited and its odds
could not be estimated from the visit counts.

**Options.**

- **(A) Laplace Gaussians as pseudo-priors**, and
  $\log \pi(H_k) = -\log \hat Z^{\text{VI}}_{H_k}$ (the variational
  estimate), so that if the variational estimate were exact the chain
  would spend equal time in each hypothesis.
- **(B) Gaussians fitted to each hypothesis's NUTS draws** as
  pseudo-priors, from the half of the draws that the bridge estimate
  does not use to fit its own Gaussian, and
  $\log \pi(H_k) = -\log \hat Z^{\text{bridge}}_{H_k}$.

In both, after the run the posterior log odds are the log ratio of visit
counts plus $\log p(H_2) - \log p(H_1)$ minus
$\log \pi(H_2) - \log \pi(H_1)$. The correction is exact; the working
prior only decides how balanced the visits are.

**Recommendation: (B)** (changed on 2026-12-11; the first draft
recommended (A)). How often the sampler moves from $H_k$ to $H_j$
depends on the ratio $p(\mathbf{y}, \theta_j \mid H_j) / g_j(\theta_j)$
at a draw from $g_j$: the same ratio as an importance weight with $g_j$
as the proposal. With the Laplace Gaussian as $g_j$, that ratio is what
gives today's effective sample sizes of 1 to 15, so the chain would almost
never switch and the visit counts would say nothing [inference]. Gaussians
fitted to the posterior draws match the posterior better. The cost is
independence: the two checks then use the same NUTS draws. They still
differ where their errors come from (the bridge's from the overlap of its
Gaussian with the draws; the product space's from how often it switches),
and with the working prior set from the bridge estimates, unbalanced
visit counts measure the bridge's error directly: if the bridge
estimates were exact, each hypothesis would get half the visits. If
visits are very unbalanced (less than 5% in one hypothesis), the working
prior is reset from the first run's counts and the run is repeated once;
this is written down now so that it is not a choice made after seeing
the result.

## Foreseen problems

Ways this check can fail or mislead, and what is done about each, most
serious first (added 2026-12-11 at Cho's request).

1. **A posterior with several separate peaks.** If one hypothesis's
   posterior has more than one region of high probability (for example
   f0 trajectories with different alignments of harmonic phases; see
   B01 on the rugged likelihood), four chains that start near the Adam
   mode can agree with each other ($\hat R$ near 1) and all miss the
   other regions; every estimate would then be too low by the missing
   mass. *Done about it:* chains 2 to 4 start at scattered points (X2);
   chains that settle in different regions are reported as such (their
   $\hat R$ fails), with each region's log density, and no evidence
   number is given for that hypothesis.
2. **The product-space sampler not switching.** Explained under X4; the
   reason X4 now recommends (B). If it still switches in under 5% of
   steps after one reset, the product-space result is reported as
   failed and only the bridge estimates stand.
3. **Bridge sampling's Gaussian in 230 dimensions.** Its mean and
   covariance (about 26 500 numbers for 230 parameters) come from about
   2000 draws (half of 4 chains × 1000), so the covariance is noisy and
   the overlap with the posterior can be poor, which shows as a large
   standard error. *Done about it:* if the standard error is above the
   1-nat target of X6, the run is repeated with 4000 draws per chain; if
   still above, the estimate is reported with its standard error and
   marked as not meeting X6.
4. **A rugged likelihood making NUTS slow or unstable.** Rapid changes
   in the log density from harmonic phase can give divergences or make
   every draw use the maximum tree depth (255 gradients), which would
   make X8's time estimate too low by up to about 8 times. *Done about
   it:* the short cloud run (X8 step 2) measures tree depth and
   divergences before any PC run; if a PC run would take more than a
   day, the plan comes back to Cho before it starts.
5. **Draws where the model fails, and corners in the density.** Some
   parameter values make the renderer fail (an overflowing f0, caught
   today in `evidence.py` as a `ValueError`), and the event gates have
   points where the gradient is not continuous. *Done about it:* the
   density given to NUTS returns minus infinity for a failed draw (NUTS
   then rejects that trajectory), and the count of such draws is
   reported; a test checks one failing draw.
6. **What the check does not cover.** It estimates the evidence of each
   hypothesis as specified. It does not check that the right hypotheses
   were compared, the structure search (milestone (c)), the fit's
   starting points, or whether the model is right for the sound. A
   result on B04 may not hold for T01, whose likelihood has the
   correlogram term, or for the online runs.

## X5. Which stimuli

Experiment B04 (two notes) is the cheapest of the nine reference tests
(model-testing G2) whose estimates disagree, and its hypotheses have 112
to 232 parameters.

**Options.**

- **(A) Two stimuli, two hypotheses each.** The octave at 0 ms (one note
  started at 200 Hz, 118 parameters, against two notes, 230), where the
  estimates disagree by 27 nats and the variational log odds is about
  −31; and the just fifth at 0 ms (one note started at 100 Hz, 130
  parameters, against two notes, 232), where Laplace and the
  variational estimate disagree by about 12 nats and both favor two
  notes. The best one-note start is the one that won in every seed of
  the stored runs; the other one-note starts are not sampled. These are
  the stimuli the reference test's pass rule uses.
- **(B) (A) plus the fifth's note-plus-whistles hypothesis.** 542
  parameters, 3 floored Hessian eigenvalues, an importance estimate of
  −476 505 (ESS 1) against −10 039 by Laplace. It is where today's
  estimates fail most visibly, but at more than twice the dimension it
  is the most expensive to sample and the most likely not to mix.

**Recommendation: (A)**, with (B) as a follow-up only if (A) shows that
the bridge estimate is reliable on our model. T01's mistuned-harmonic
stimuli (the third measured fact in the introduction) are the natural
next case; they are not in the pilot because each T01 fit with the
correlogram term costs about 5.7 times as much per gradient.

## X6. When a run counts as converged, and what counts as agreement

Written before any run, so that no criterion is chosen after seeing the
numbers. Every number in this section is explained in the table at its
end ("Where each number comes from"), with its source or the reasoning
behind it.

**Units.** Evidence and odds are compared on the natural-log scale. A
difference of 1 **nat** between two log evidences (or two log odds) is a
factor of $e \approx 2.72$ between the evidences (or odds) themselves; 3
nats is a factor of about 20, 5 nats about 150. A log odds of 0 means the
two hypotheses are equally probable.

Read as a probability: with only two hypotheses, a log odds $L$ gives
the second a posterior probability of $1/(1+e^{-L})$:

| Log odds (nats) | 0 | 1 | 3 | 5 | 10 | 20 | 31 |
|---|---|---|---|---|---|---|---|
| Odds | 1 : 1 | 2.7 : 1 | 20 : 1 | 150 : 1 | 22 000 : 1 | 5 × 10⁸ : 1 | 3 × 10¹³ : 1 |
| Probability of the favored hypothesis | 0.50 | 0.73 | 0.95 | 0.993 | 0.99995 | 1 − 2 × 10⁻⁹ | 1 − 3 × 10⁻¹⁴ |

Kass & Raftery (1995, J. Am. Stat. Assoc. 90:773, §3.2) call a log
Bayes factor of 1 to 3 nats "positive" evidence and 3 to 5 nats
"strong". So an error of 3 nats in a log odds is large when the log
odds is near 0 (it can move a probability from 0.5 to 0.95, which is
where thresholds are decided), and negligible when the log odds is 20
or more, as in this pilot (from log odds 20 to 17 it moves a probability
from 1 − 2 × 10⁻⁹ to 1 − 4 × 10⁻⁸). The 27-nat difference between Laplace and the variational
estimate at the octave is a factor of about 5 × 10¹¹.

**Convergence of NUTS, per hypothesis** (Vehtari et al., 2021, Bayesian
Analysis 16:667):

- rank-normalized split $\hat R \le 1.01$ for every parameter. $\hat R$
  compares the spread of a parameter's draws within each chain with the
  spread between chains; it is 1 when all chains are drawing from the
  same distribution, and above 1 when they disagree;
- bulk effective sample size $\ge 400$ for every parameter. Successive
  NUTS draws are correlated; this ESS is the number of independent
  draws they are worth for estimating the parameter's mean;
- no divergent transitions after warm-up. A divergence means a simulated
  trajectory reached a region where the step size is too large to
  follow the density, and the draws may miss that region.

If a hypothesis fails these, the run is repeated once with 4000 draws
per chain. If it still fails, that is the result: NUTS could not explore
that posterior at this cost, which is itself evidence against any
single-Gaussian estimate there. It is reported, and no evidence number
is given for it.

**Precision of the bridge estimate**: standard error of $\log \hat Z_H$
at most 1 nat. **Precision of the product-space estimate**: standard
error of the log odds at most 1.5 nats, from batch means of the
hypothesis indicator (the sequence of which hypothesis the chain was in
at each step, cut into blocks long enough to be nearly independent).

**Agreement.** An existing estimate (Laplace, importance from Laplace,
or variational) **agrees** with MCMC on a hypothesis if they differ by
at most 3 nats, or by at most twice their combined standard error if
that is larger. Laplace has no standard error (it involves no random
draws), so for Laplace the limit is 3 nats. For the variational
estimate, the standard error is the SD of its log evidence over B04's
ten seeds [measured from `results/data/B04/full/`: 0.4 and 2.1 nats for
the octave's one-note and two-note hypotheses, 1.0 and 1.3 for the
fifth's]. The same rule is applied to log odds, with the standard error
of the log odds [measured the same way: SD 1.9 at the octave, 2.1 at the
fifth].

**Where each number comes from.**

| Number | Value | Why this value |
|---|---|---|
| Chains, warm-up, kept draws | 4, 1000, 1000 | The defaults of Stan and of Vehtari et al. (2021). Four chains are the fewest for which $\hat R$ is a useful test |
| Maximum tree depth | 8 (at most 255 gradients per draw) | A cap on cost: at 14 to 21 ms per gradient (X8), one draw costs at most about 5 s. Pyro's default is 10 (1023 gradients). How often a draw hits the cap is reported; frequent hits mean the posterior is hard to move through (foreseen problem 4) |
| $\hat R$ | at most 1.01 | Vehtari et al. (2021), §4, who replace the older limit of 1.1 because 1.1 passed chains that had not mixed in their examples |
| Bulk ESS | at least 400 | Vehtari et al. (2021): at least 100 per chain, so that $\hat R$ and the Monte Carlo error of the estimates are themselves reliable |
| Divergences | 0 | Betancourt (2017, arXiv:1701.02434), §6: even a few divergences can mean a region of the posterior is not being sampled, so any number is treated as a failure, not a tolerance |
| Draws on a repeat | 4000 per chain | Four times the draws halve the Monte Carlo error (it falls as one over the square root of the number of draws) |
| Bridge standard error | at most 1 nat | So that the error of the check is smaller than the agreement limit: two hypotheses with 1 nat each give log odds with a standard error of about 1.4, and twice that (2.8) is still below 3 nats |
| Product-space standard error | at most 1.5 nats | Twice 1.5 is 3, the agreement limit, so the product-space result alone cannot make a 3-nat disagreement look like agreement |
| Agreement limit | 3 nats (a factor of 20) | Two reasons. Every log odds in the pilot has a size of 20 or more (octave about −31, fifth about +57 by the variational estimate; the smallest two-notes value on the whole B04 page is 20.9 at 240 ms), so a disagreement under 3 nats cannot change any verdict of the pilot. And 3 nats is about 1.5 times the seed-to-seed SD of the variational log odds (1.9 to 2.1), so a smaller limit would call ordinary seed noise a disagreement |
| Visits before resetting the working prior | below 5% in one hypothesis | With the working prior set from the bridge estimates, the chain splits its visits 50:50 if those estimates are exact. 5:95 corresponds to a ratio of 19, about 3 nats: a bridge error as large as the agreement limit, which is worth a second run with the corrected working prior |
| Scattered starts | Laplace covariance × 9 (three times its widths) | Starting points spread wider than the posterior, as Gelman & Rubin (1992, Statistical Science 7:457) recommend, so that chains approach the posterior from different sides. Three times is a judgment, not a measured value: wide enough to leave the Laplace Gaussian's region, not so wide that most starts are outside the prior's range |
| PC run limit before asking Cho | one day | Practical: a longer run blocks the PC for other threads' reference tests |

**What each outcome means for the project**, so that it is decided now:

- MCMC agrees with the variational estimate and not with Laplace: the
  pages' main column is supported on B04; results where only Laplace
  exists (T01) are marked as needing the same check.
- MCMC agrees with neither: B04's numbers are kept and marked unverified
  on its page; a decision on how to change the default evidence method
  comes to Cho separately (X1).
- MCMC agrees with Laplace: the variational estimate is the one that is
  off, which would contradict A07 and B02; same separate decision.

## X7. Proving the code right before using it

**Options.**

- **(A) A test model with known evidence.** Bayesian linear regression
  with Gaussian noise and a Gaussian prior has $Z$ in closed form. Its
  posterior is Gaussian, so Laplace is exact there and every method
  should agree; to test the methods where Laplace is wrong, a second
  test model has a known non-Gaussian posterior (a mixture of two
  Gaussians in 20 dimensions, with known normalizer). Both are run
  through the same bridge and product-space code as the scenes, in
  `pytest`, with small budgets. A third test checks that Pyro's density
  at the Adam mode equals `Scene.log_joint` plus the transform terms,
  for one B04 hypothesis, to rounding.
- **(B) No separate test**: trust Pyro and the published estimators.

**Recommendation: (A).** The bridge and product-space code are new, and
an error in them would look exactly like a finding about our model. The
test models use numbers unrelated to ours, which also checks the
independence from prior values asked in X1.

## X8. Where it runs, where the code and the results go

**Cost** [measured on this cloud machine, one thread, 2026-12-11, script
`/tmp/timegrad.py`, not committed]: one gradient of the log joint takes
14 ms for the octave's one-note hypothesis (118 parameters) and 21 ms
for two notes (230); the 30-step Pyro run above took 1.9 s per NUTS
step early in warm-up, when step sizes are not yet tuned. [inference:]
With 2000 NUTS steps of 30 to 255 gradients each, one chain takes about
1 to 3 hours here; Cho's PC is 1.3 to 2 times faster per evaluation
(project measurements of 2026-10). The pilot is 4 hypotheses × 4 chains,
plus one product-space run on the octave (4 chains), so about 20 chains
of 1 to 3 hours. On the PC's 6 cores, one chain per core, that is about
4 to 10 hours of wall time.

**Options.**

- **(A) Package module and recipe.** `src/sonore_infer/mcmc.py` holds
  `nuts_draws` (Pyro NUTS on a scene, with the X2 settings),
  `bridge_evidence` and `product_space_odds`, each documented with its
  equation in methods.md (a new §3.5, marked as a check, not the
  default). The pilot is a recipe that reuses B04's `stimulus` and
  `hypotheses` (PR #170's composable steps, if merged by then; today's
  `two_notes.hypotheses` otherwise), so a job is one command,
  `python -m sonore_infer job B05 <stimulus>-<hypothesis>-chain<n>`, and
  writes its draws' summary with the provenance record (design K5).
  Results go on the two-notes page as **experiment B05**, with a "Model"
  section (default model, no changes) and the X6 table.
- **(B) One script in `tools/`**: quicker, but it would not be
  reproducible by `run`/`verify` like the other reference tests.

**Recommendation: (A).** Order of work after acceptance:

1. Code and the X7 tests, on the cloud machine; PR for review.
2. A short run (200 draws, one chain per hypothesis) on the cloud, to
   measure the real time per step and tree depth, so the PC run's length
   is known before it starts.
3. The pilot on Cho's PC, only when no other PC run is in progress (the
   library thread's online reference tests O01, O03, and N03 may need it;
   checked with that thread first, and no branch switch while anything
   runs). Run scripts call `.venv\Scripts\python.exe` explicitly and
   print progress and errors to the console.
4. B05 page section with the X6 table; then decide with Cho on X5 (B)
   and T01.

## X9 and X10. The two-note posteriors (accepted 2026-12-22)

**What happened.** In recentered coordinates (B05 on the two-notes page)
the octave's one-note hypothesis passed X6 and its bridge estimate,
-9978.24 ± 0.04, agrees with Laplace, importance and variational
sampling within 1.2 nats [measured: `results/data/B05/recentered/`].
Both two-note hypotheses still fail: split R-hat 3.5, a bulk effective
sample size of 4 of the 400 that X6 asks for, every draw at the largest
tree depth.

**Why, measured.** In the four chains of each two-note hypothesis,
the summed level at each shared harmonic (the 400, 800, 1200, and
1600 Hz components that both notes of the octave produce; 600 to
2400 Hz for the fifth) agrees within about 2 dB from chain to chain,
and an unshared component (the lower note's 200 Hz) within 1 dB, but
the difference between the two notes' levels at a shared harmonic
ranges over 10 to 25 dB between chains [measured: 50 draws per chain,
mid-note, in the cloud, 2026-12-22]. The sound fixes the total energy
at a shared harmonic, not which note it belongs to, so the posterior is
broad along that split. Because levels add as powers, the set of splits
that give the same total is curved, and it couples both notes' level
trajectories and spectra, so it is not one parameter that a change of
coordinates could isolate. NUTS moves along it in steps set by the
narrow directions and does not cross it in 1500 draws.

This is a real property of the two-note posterior, not a defect of the
sampler or the model: a listener's ear does not say either which note
owns a shared harmonic. It is also a likely reason why Laplace's
estimate differs from importance and variational sampling on these
hypotheses by 15 to 33 nats [measured: B04 seed 0], since a Gaussian at the
best fit cannot follow a curved region.

### X9. How to sample the two-note posteriors

**(A) Annealing from the Laplace Gaussian (recommended).** Start with
$N$ particles (about 200) drawn from the Laplace Gaussian $g$ of the
hypothesis, whose normalizing constant is known. Move them through a
sequence of distributions $g^{1-\beta}\,p(\mathbf y,\boldsymbol\theta \mid H)^{\beta}$
with $\beta$ going from 0 to 1. At each step, reweight the particles
(the weight is the ratio of the next distribution to the current one),
resample (the code resamples at every step), and move each particle with a
few Hamiltonian Monte Carlo steps that leave the current distribution
unchanged. The next $\beta$ is chosen so that the weights stay even
(adaptive tempering; Jasra et al. 2011, Zhou, Johansen & Aston 2016). The
log evidence is the sum over steps of the log mean weight, so the
method gives $\log Z_H$ directly, with no bridge step. Its error can be
measured by repeating with another seed.

Why it fits this problem: the particles spread over the whole curved
region at every step, so no single chain has to travel along it, and
the path is short because it starts at the Laplace Gaussian, which is
already close to the posterior (the measured gap is tens of nats, not
the thousands between prior and posterior that made X3 reject
thermodynamic integration). Read differently, the method measures the
correction to Laplace's estimate.

Cost [inference, not measured]: 200 particles × about 50 steps × a few
HMC moves of about 20 gradient evaluations each, at 21 ms per
gradient for 230 parameters, is about 6 hours on one core, so about 1 to
2 hours per two-note hypothesis on the PC's 6 cores. Code: about 200
lines in `mcmc.py` (Pyro has no general sequential Monte Carlo sampler;
its `SMCFilter` is for time series), reusing `Target` and the
recentered coordinates, plus tests.

**(B) Parallel tempering with NUTS.** Run about 8 copies of the chain at
different powers of the likelihood and let them swap states, so a
flattened copy can carry the chain across the ridge. Rejected: it helps
most when separate peaks are divided by low-density barriers; here the
region is connected but curved, the copy at power 1 still has to move
along it, and it costs about 8 chains for each one used. The evidence
would still need the bridge step afterwards.

**(C) New coordinates for the shared harmonics.** Replace the two
notes' levels at each shared harmonic by their power sum and a split
fraction. Rejected: levels are time trajectories and spectra are
Gaussian processes across harmonic number, so the split at one harmonic
is not a parameter of the model; there is no one-to-one change of
coordinates that isolates it, and it would be special code for one
kind of hypothesis.

Also rejected: **longer NUTS runs.** The effective sample size is about
100 times short of X6, and runs 4 times longer were estimated at about
9 hours on the PC.

**One method, not two.** If (A) passes X10, it can also be run on the
one-note hypotheses, so the check uses one method for every
hypothesis; the bridge results then serve as the cross-check on the
octave's one note.

**Change to X9 (2026-12-22, after X9 was accepted; the middle start
below was accepted the same day): a broad start, not the Laplace
Gaussian.** A test model with exactly the
two-note problem (two levels in dB whose powers add to a measured
63 dB, with a 0.3 dB error and normal priors of SD 10 dB; its curved
ridge has a known log evidence of -3.053, found by numerical integration
and checked by Monte Carlo from the prior) shows that annealing from
the Laplace Gaussian comes out 0.4 to 0.9 nats too low over seeds and
settings [measured: `tests/test_mcmc.py`, 2026-12-22]. The particles
never reach the ridge's far, curved arms, and the method's own signal,
the effective number of particles, does not show it: it only sees the
mass near where the particles already are. Started from the prior,
which covers the whole ridge, the same code gives -3.07 and -3.30 for
two seeds. The proposed start is therefore a Gaussian with the mean
and covariance of 2000 draws from the hypothesis's prior, in the
sampler's coordinates (`mcmc.broad_gaussian`). Its cost: the path from
the prior to the posterior is far longer than from the Laplace
Gaussian (the log density of a typical prior draw of the octave's one
note is about -18 000, against -9980 near the posterior), so the
number of annealing steps and the time are to be measured in the
cloud on the octave's one note before any PC run.

**Measured on the octave's one note (cloud, 4 cores, 64 particles,
2026-12-22).** The X10 step 2 target is the converged bridge value,
-9978.24.
- From the Laplace Gaussian: 8 annealing steps, 2.5 minutes,
  -9978.03 (0.2 nats from the target).
- From the broad start: 33 to 38 steps, 9 to 11 minutes, but -9970.8
  to -9973.7 over four runs (5 to 7 nats too high), although the final
  particles' log densities match the NUTS draws (-9979.7 ± 6.0 against
  -9980.6 ± 7.6). The error therefore builds up on the long path from
  the prior, where the f0 is not yet pinned down; its cause is not yet
  found. *Later (2026-12-30):* the review below found errors of the same
  kind on a Gaussian test target with no f0 at all, so the cause is in the
  estimator, not in the f0 ([issue #232](https://github.com/choyun1/sonore-infer/issues/232)). So the broad start fails X10 step 2 as it stands, and the
  Laplace start passes it on this unimodal posterior but misses the
  curved ridge of the test model.

**A middle start (measured the same day).** Broad (prior-fitted) only in
the level and spectrum coordinates, where the shared-harmonic split
lies, and the Laplace Gaussian in the others (f0, timing), which the
sound pins down (`anneal --start mixed`). With 64 particles: octave one
note -9977.29 and -9977.22 (seeds 0, 1; about 1 nat above the bridge
value, at the edge of X10 step 2), 23 steps, 7 minutes; octave two notes
-9990.58 and -9988.96, 26 to 33 steps, 12 to 15 minutes. The two-note
particles end at a log density of -10000.5 ± 10.3, about 17 nats above
the typical value for 230 coordinates (mode -9902.5 minus 115), so they
are still too concentrated and these values are probably too high. The
next run uses 256 particles and 10 moves per step on the PC.

**The PC run with the middle start (2026-12-22, 256 particles, 10 moves
per step, main at `f7ccd9b`).** Octave one note -9978.22, 0.02 nats from
the bridge value (X10 step 2 passed). Two notes: octave -9992.67 and
-9991.43 (seeds 0, 1; 1.24 nats apart, just over X10 step 3's 1 nat),
fifth -9998.54 and -9998.72 (0.18 apart, passed). In all five runs the
final particles' mean log density is within 9 nats of the typical value
and their SD is the expected one, so the cloud no longer collapses. Log
odds of two notes over one: octave -14.5 and -13.2 (B04 seed 0: Laplace
-1.8, importance -34.3, variational -29.1); fifth +62.3 and +62.1
(Laplace +70.7, importance +58.4, variational +57.6), against the
fifth's one note annealed the same evening, -10060.80 (0.56 nats from its
recentered NUTS bridge value, -10061.36; 31 steps, 44 minutes). Details and tables:
[two-notes.md](../../results/two-notes.md). Whether the middle start
replaces X9's Laplace start was Cho's decision: accepted (see below).

A first fix is in the code: with fewer particles than coordinates the
particles' covariance, used as the moves' scale, is singular, so the
cloud could only shrink (the first broad runs ended 25 nats above the
posterior's typical log density); it is now shrunk toward its diagonal.

**What came of it (2026-12-30): the cause of issue #232 is found and
fixed.** Every particle was moved with the covariance of the whole cloud
as its step scale, and that covariance includes the particle being moved.
A Hamiltonian move leaves its distribution unchanged only if its step
scale does not depend on the point it moves, so each move was slightly
wrong, and the error added up over the 25 to 110 annealing steps. Now the
cloud is split into two halves (between families of copies made by the
resampling), and each half is moved with the covariance of the other
half, the second half after the first. Measured on the Gaussian test
target of the issue (error in log Z, nats):

| Coordinates | Particles | Start | Moves | Before (seeds 0, 1) | After (seeds 0, 1) | Code |
|---|---|---|---|---|---|---|
| 230 | 256 | mixed | 5 | -5.94, -4.96 | +0.09, -0.22 | `anneal_gaussian_check.py` |
| 230 | 256 | mixed | 10 | not run | -0.07, +0.17 | `anneal_gaussian_check.py` |
| 230 | 256 | mixed | 5 | -5.98, -3.27 | -0.02, -0.46 | `anneal_replica.py` |
| 118 | 64 | broad | 5 | +10.83 | -0.33 | `anneal_replica.py` |
| 60 | 128 | broad | 5 | -6.44, -7.30 | -0.15, -0.58 | `anneal_replica.py` |

`tools/mcmc/anneal_replica.py` is a standalone copy of the method that
shares no code with `mcmc.py` and works on all particles at once. With the
tempered distribution's exact covariance as the scale, which no particle
affects, it is -0.58 and -1.29 at 230 coordinates; with the whole cloud's
covariance and 20 moves instead of 5 (so each particle moves further from
where the scale was measured) it is +0.37 and +0.53; with 40 leapfrog
steps instead of 10 it is -11.8 and -12.8. These point to the scale's
dependence on the moved particle, not to too few moves. The cause was
not proven beyond these runs.

Two earlier observations now read differently. The broad start's 5 to 7
nats too high on the octave's one note (64 particles, 118 coordinates,
above) matches the +11 to +14 of the old code on the 118-coordinate
Gaussian with 64 particles, so it was probably this error, not the long
path from the prior. Rerun with the fix (cloud, 64 particles, 5 moves,
recentered coordinates, seed 0, 39 steps, 21 minutes), the broad start
gives -9979.31, 1.07 nats below the bridge value instead of 5 to 7 above
it; that is one seed, and just outside X10 step 2's 1 nat. And on the two-level ridge test
(`tests/test_mcmc.py`), the Laplace start is now 0.16 to 0.28 nats low on
seeds 0 to 3, against 0.4 to 0.9 before: it still misses part of the
ridge, which is the reason for the mixed start, but by less.

B05's annealed values were made with the old code, so they wait for a
rerun (256 particles on two seeds, and 1024 particles on one, for each
two-note hypothesis), and the B05 page says so.

**Rerun with the fix (2026-12-31, PC, main at `2595ff4`; tables in
[two-notes.md](../../results/two-notes.md)).** The octave's one note:
-9978.38, 0.14 nats from the bridge value (X10 step 2 passed). The fifth's
two notes: -10000.75 and -10001.07 with 256 particles (seeds 0, 1),
-10000.32 with 1024, so both the seed rule and the particle check of
issue #232 pass. The octave's two notes: -9990.84 and -9989.26 with 256
particles, -9984.0 with 1024, so both fail (1.6 nats between seeds, 5.3 to
6.8 between particle counts), and the octave's two-note evidence is not
measured. Fifth log odds of two notes over one: +60.0 to +60.7 (B04
importance +58.4, variational +57.6, Laplace +70.7).

### X10. When the annealing result counts

**(A) Recommended.** Before any number is used:
1. The X7 test models (closed-form regression and the curved, skewed
   "banana") give their known log evidence within 3 standard errors.
2. On the octave's one-note hypothesis, the result matches the
   converged bridge estimate, -9978.24, within 1 nat. This is the one
   number on our model that X6 has already checked.
3. For each two-note hypothesis, two runs with different seeds agree
   within 1 nat, and at no step does the effective number of particles
   fall below a quarter of $N$ after resampling.
Then, as in X6, agreement with B04's estimates within 3 nats counts as a
confirmation, and a larger difference is recorded as B04's error.

**(B)** Only the test models. Rejected: they do not have the shared
harmonic ridge, so passing them says little about our posteriors.

## Accepted

Cho accepted X9 (A) and X10 (A) on 2026-12-22 (decision card). After
the PC run, Cho accepted the middle ("mixed") start as X9's start the
same day (decision card): wide in the level and spectrum coordinates,
the Laplace Gaussian in f0 and timing. It is now the default of
`evidence_check.py anneal`.

Cho accepted X1 to X8 as recommended on 2026-12-11 ("ok now i'm
satisfied, accept all", project thread), after the changes listed under
the status line.

## Adversarial review (2026-12-30)

A fresh Claude reviewer was given this document, the code, the tests, the
B05 page, and its stored data, and asked to break them; every objection had
to come with evidence. Its report is in the project files
(`audit/adversarial-evidence-check-2026-12-30.md`). This is Claude checking
Claude's work, so it can share the author's blind spots, and it does not
replace a review by Cho.

| # | Finding | Evidence | Done |
|---|---|---|---|
| 1 | The annealing code is several nats off on a Gaussian target whose log Z is known, and the "final particles at the typical value" check does not notice | Reviewer: +14.5 nats (118 coordinates, 64 particles), −6.0 (60, 128). Rerun here: −5.96 reproduced; −7.13 with seed 1; −3.24 from a mixed start with 128 particles | Confirmed. [Issue #232](https://github.com/choyun1/sonore-infer/issues/232); the B05 page now says its comparisons hold only if the annealed values hold; the docstring no longer calls the estimate unbiased. Later (2026-12-30): cause found and fixed, see "What came of it" under X9 |
| 2 | X10's checks cannot fail on the error they are meant to catch: the effective-particle bound holds by construction (0.8 × 256 in all six runs, rechecked here), two seeds can share a bias, and the octave's one note is nearly Gaussian | Stored runs in `results/data/B05/annealing/` | Recorded in issue #232, whose "done when" asks for checks that can fail (a Gaussian test target of B05's size, and 256 against 1024 particles) |
| 3 | The page measured B04's errors with values that failed or never had a check (the octave's two seeds 1.24 nats apart; the fifth's one note one run) | `summary.jsonl` files | The page's "What this means" qualified |
| 4 | "B04's octave margin of 21 to 31 nats" does not reproduce: 24.9 to 31.6 without the structure prior, 27.4 to 34.1 with it | Reviewer's command, rerun here | Corrected on the page |
| 5 | No 20-dimensional mixture test as X7 promised; no test with fewer particles than coordinates; the mixed start untested | `tests/test_mcmc.py` | Left for Cho: new tests are part of issue #232's work |
| 6 | X8 (A)'s methods.md section and B05 recipe, and X3 (C)'s product-space run, were not done | No §3.5 in methods.md; no B05 recipe | Already recorded in the "What came of it" column (PR #200) |
| 7 | The bridge standard error turns NaN for sharp posteriors in high dimensions (did not affect B05) | Reviewer's test at 230 coordinates, SD 0.01 | Left for Cho as a code fix |
| 8 | The `s1` weight was attributed to Gronau et al.'s R package, which uses the median ESS over parameters | The package's `bridge_sampler.R` | Docstring corrected |
| 9 | X3 rejected tempering in its weakest form, then X9 adopted it | X9 (A) | Dated note added under X3 |
| 10 | Small slips: ESS "1 to 15" (up to 19.5 for one-note starts that do not win); "resample when uneven" (every step); 1 − 10⁻⁷ (1 − 4 × 10⁻⁸) | Stored B04 data, `mcmc.py` | Corrected |

Nothing was disputed. The reviewer found the bridge iteration, the
product-space weights, the Hamiltonian moves, and the coordinate changes
right, and most stored numbers reproduced.

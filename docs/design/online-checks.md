# Checking long online runs with batch fits

<!-- nav: Checking long online runs; group: Online and order effects -->

Open work on this design is tracked in GitHub issues [#207](https://github.com/choyun1/sonore-infer/issues/207) and [#219](https://github.com/choyun1/sonore-infer/issues/219).

Status: **Y1 accepted by Cho, 2026-12-20** (option 3 of the options note
of that day: make the batch Hessian faster without changing its value,
then fit long prefixes, options 3 and 4 together); **Y2 and Y3 accepted
by Cho, 2026-12-30, as recommended** (they had already been run as
recommended, because with Y1 and Y2 the whole run
took under an hour on the cloud machine instead of the day or more on
Cho's PC that the note estimated).

## In short

**The problem.** In experiment [O01](../../results/online.md#o01), with
A and B the same tone (0 semitones, reference test 5), the online log
odds of two streams over one fall to −41.1 at triplet 26 (13 s) and then
climb to −17.5 at triplet 60 (30 s). The check that recomputes the
evidence of the whole sound at the online run's fitted values
(`batch@online`) was stopped at triplet 26, and the online run's fitted
values were not saved. So whether the climb is what the model says, or
comes from the online run's shortcuts (the past frozen after 1 s and
summarized by a quadratic), is not known. A batch fit of the whole sound
at 15, 20, 25 and 30 s would answer it, but with the code as it was, one
Laplace estimate at 30 s would take an estimated 250 hours.

**What is decided or proposed.** Y1: build the batch Laplace Hessian from
the scene's structure, which gives the same matrix up to rounding in
minutes instead of days. Y2: run the batch fits' Adam steps with the same
prior written in a cheaper form, which differs from the scene's log prior
by a constant. Y3: fit both hypotheses at 10, 20, 26, 30, 40, 50 and 60
triplets from the tones.

**What came of it.** The structured Hessian agrees with the plain one to
within 1.3 × 10⁻¹¹ of the largest entry on every case checked (0 and 8
semitones, 1.55 to 6.55 s, both hypotheses), with the same Laplace
estimate to 10⁻⁵ and the same number of eigenvalues raised to the floor.
At 30 s it takes about 4 to 6 minutes per hypothesis on the cloud machine,
where the plain Hessian was estimated at 54 hours (one stream) and about
200 hours (two streams). The batch fits favor one stream at every length,
more strongly than the online run: −59.2 at 20 s and −50.6 at 30 s, where
the online log odds are −36.5 and −17.5. The batch log odds fall until
about 20 s and then rise by 8.6 to 30 s, so almost half of the online
climb from 20 to 30 s (19.0) is in the batch evidence too, and the rest
comes from the online run's shortcuts.

*What came of it (2026-12-30):* `online.batch_laplace` is now the one entry
point for the batch Laplace state. It uses the structured Hessian whenever the
scene is whistles with fixed kernels heard through the FFT cochleagram, and
autograd otherwise, so the O01 recipe's batch checks and the `tools/online/`
scripts get it from the same computation (rules audit, fix 5). `verify O01
--quick` gives identical numbers.

## Terms

- **Log odds** (two streams over one): the log posterior probability of
  the two-stream hypothesis minus that of the one-stream hypothesis, with
  the structure prior; negative favors one stream. A difference of 1 is a
  factor of e (about 2.7) in the odds.
- **Laplace estimate**: the log evidence of a hypothesis estimated from the
  log joint at the fit's best point and the Hessian there (the matrix of
  second derivatives of the negative log joint), as in
  [methods.md](../methods.md). Eigenvalues of the Hessian below 10⁻⁶ are
  raised to 10⁻⁶ ("floored").
- **Latents**: the numbers a hypothesis fits. For a whistle they are the
  deviations of its frequency and level trajectories at each 10 ms grid
  point, the two trajectory means, the first onset, and each event's log
  duration and log rest. At 30 s the two-stream hypothesis has 12,388
  latents: 12,024 deviations and 364 others.
- **Hessian row**: one Hessian-vector product, which is what
  `batch_laplace` pays for each row of its Hessian.

## Y1. The Hessian built from the scene's structure (accepted 2026-12-20)

**Where the time went.** On the cloud machine (one thread),
[`tools/measurements/structured_hessian.py`](../../tools/measurements/structured_hessian.py)
times one Hessian row of the plain code
([`results/data/O01/checks/structured_hessian_time.txt`](../../results/data/O01/checks/structured_hessian_time.txt)).
At 15 s the two-stream row takes 7.9 s, of which 7.0 s is the prior and
0.7 s the likelihood. The prior is slow because each trajectory's
deviations are Gaussian with a covariance that depends on the event times
(each event's soft gate adds a within-event term; milestone-c.md, C4), so
each row differentiates twice through the Cholesky factor of a matrix with
one row and column per grid point. Times the number of rows, the plain
Hessian at 15 s is an estimated 4.2 hours (one stream) and 13.5 hours (two
streams), and at 30 s 54 and 196 hours. These times were taken while
two other jobs ran on the same four-core machine, so they may be somewhat
longer than on an idle machine; the plain and structured times come from
the same run.

**What Y1 does.** [`sonore_infer.structured_hessian`](../../src/sonore_infer/structured_hessian.py)
adds four parts whose sum is the same matrix:

1. The prior between deviations is the inverse of the trajectory's
   covariance, computed once from its Cholesky factor.
2. The prior's rows for the 364 other latents come from autograd on the
   same prior written with the Woodbury identity: the covariance is a fixed
   matrix `B` plus the within-event term, so only `B⁻¹` (computed once)
   and matrices with one row per event are needed.
3. The likelihood's rows for the other latents come from autograd, one row
   each.
4. The likelihood's rows for the deviations are shared. A deviation at one
   grid point changes the sound only inside the events its interpolation
   reaches (to the end of each such event, through the phase), so it
   reaches only the cochleagram windows over those samples. Deviations
   whose windows are far enough apart that no other deviation's windows
   meet both of them share one autograd row, and each column is read off
   the rows whose windows meet its own.

It handles scenes of whistles with fixed kernels, observed through the FFT
cochleagram (whose windows are local in time), and raises an error for
anything else.

**The check.** `tests/test_structured_hessian.py` compares it with
`batch_laplace` on 1.05 s prefixes at 0 and 8 semitones, both hypotheses,
at a point moved off the tones: the Hessians agree to 10⁻¹¹ of the largest
entry, the Laplace estimates to 10⁻⁵ and the floored counts exactly. The
measuring tool with `--compare`
([`structured_hessian_compare.txt`](../../results/data/O01/checks/structured_hessian_compare.txt),
[`structured_hessian_compare_8st.txt`](../../results/data/O01/checks/structured_hessian_compare_8st.txt))
does the same at 1.55, 3.05 and 6.55 s.

**What it does not check.** The plain Hessian was compared only up to
6.55 s, because it takes about 18 minutes there and hours beyond. The
structure the method relies on (which windows a deviation reaches, and
that each event's gate is zero outside its grid range) is the same at any
length; the code raises an error if the second fails.

## Y2. The fits' prior in the same cheaper form (accepted 2026-12-30)

An Adam step needs the log joint's value and gradient. With the scene's
log prior, the gradient goes back through the covariance's Cholesky factor
at every step: at 30 s, a step took 4.5 s (one stream) and 8.8 s (two
streams) on the cloud machine. `WhistlePrior` computes the same prior in
the Woodbury form of Y1. It differs from the scene's log prior by a
constant (the log determinants of the fixed matrices and the Gaussians'
normalizers), so the gradient is the same up to rounding (the test checks
10⁻⁹ of the largest entry) and the fit moves the same way. A step at 30 s
then takes about 0.65 s.

**Recommendation: use it for these fits.** The fits are new, so no stored
number changes. The reported log joint and Laplace estimate are computed
with the scene's own log prior, on the same scale as the online run's.

## Y3. The runs (run as recommended; accepted 2026-12-30)

**Recommendation.** For each of 10, 20, 26, 30, 40, 50 and 60 triplets
(5.05 to 30.05 s), fit each hypothesis to the stimulus cut there, from the
tones (as the `batch` column of `online_buildup.py`), with Adam for at
most 10,000 steps, stopping once the best log joint has risen by less than
1 over 200 steps; then take its Laplace estimate with Y1. Triplets 10, 20
and 26 overlap `batch@online`; 30 to 60 cover the climb. The tool is
[`tools/online/prefix_batch.py`](../../tools/online/prefix_batch.py):

    python tools/online/prefix_batch.py --semitones 0 --triplets 10 20 26 30 40 50 60 --jobs 2 --out runs/prefix_batch

**Run.** On the cloud machine on 2026-12-20, two jobs at once, in two
invocations recorded on each output's first line: `--triplets 30` from
commit 3d35cac with no uncommitted changes, then `--triplets 10 20 26 40 50
60` from the same commit with uncommitted changes (docstrings only), both
with sonore 0.10.0. The 10- and 30-triplet Laplace estimates were rerun on
2026-12-30 with sonore 0.11.0 and agreed to four decimals. Every fit stopped after
200 steps, because it gained less than 1 over them. The longest job (30 s,
two streams) took 133 s to fit and 364 s for the Laplace estimate.
Outputs: [`results/data/O01/checks/prefix_batch/`](../../results/data/O01/checks/prefix_batch/).

| Triplets | Time (s) | Online | `batch@online` | Batch fit | Online minus batch fit |
|---|---|---|---|---|---|
| 10 | 5.05 | −32.0 | −36.9 | −37.2 | 5.2 |
| 20 | 10.05 | −39.9 | −51.2 | −52.6 | 12.7 |
| 26 | 13.05 | −41.1 | −57.3 | −56.2 | 15.1 |
| 30 | 15.05 | −40.7 | | −58.2 | 17.5 |
| 40 | 20.05 | −36.5 | | −59.2 | 22.7 |
| 50 | 25.05 | −28.6 | | −56.3 | 27.7 |
| 60 | 30.05 | −17.5 | | −50.6 | 33.1 |

All values are log odds of two streams over one, with the structure prior.

**What it shows.**

- **The fits are as good as the online run's.** Each batch fit's log joint
  is within 0.6 of the online run's at the same time (the one-stream fits
  0.04 to 0.54 lower, the two-stream fits within 0.04). So the online and
  batch log odds differ in how the evidence is added up, not in how well
  the sound is fitted.
- **The online shortcuts favor two streams by an amount that grows with
  the sound.** The difference grows steadily, from 5.2 at 5 s to 33.1 at
  30 s. It is the error of the past frozen after 1 s and summarized by a
  quadratic. Which of the two causes it was not measured; option 2 of the
  options note (rerunning 10 s without the summary, and with a longer
  lag) would tell.
- **The model itself turns slightly toward two streams after 20 s.** The
  batch log odds fall to −59.2 at 20 s, then rise to −50.6 at 30 s. That is
  8.6 of the online run's 19.0 rise over the same 10 s. Over 60 triplets
  they still favor one stream by 50.6, so reference test 5 passes in batch
  too.

**What it does not show.** One fit per length, from one starting point;
the online run has one seed. The batch log odds after 30 s, and so
whether the batch curve would reach two streams on a longer sound, are not
measured.

## Why the batch fits turn toward two streams (measured 2026-12-20)

The batch log odds above fall to −59.2 at 20 s and then rise. To find which
part of the model causes the rise, `tools/online/prefix_terms.py` refits the
same prefixes the same way (it reproduces the 30 s values of
`prefix_batch.py` to all printed digits) and writes each Laplace estimate as
a sum of parts at the fitted values: the likelihood (how well the rendered
sound matches the cochleagram), the rhythm prior (the log prior of the
first onset, the log durations and the log rests, whose normal-gamma prior
has its mean and precision integrated out, so a source whose rests repeat
scores higher), the trajectories (the log prior of the frequency and level
Gaussian-process means and deviations, plus the Laplace width, the log
volume of the posterior around the fit), and the structure prior. The
trajectory deviations and the width are reported together because each is
thousands of nats and they mostly cancel. The tool also checks that the
recomputed parts add up to the log joint the Laplace estimate used (within
1.2e-10, against log joints of about 6 × 10⁵; largest gap in
`abab_t60_two.txt`). It was run on the 0-semitone ABA– stimulus and on an ABAB
control: the same 500 Hz tones every 125 ms with no silent slot, so that a
single stream's rests all repeat, as each of two streams' do. Outputs are
in `results/data/O01/checks/prefix_terms/`.

Each entry is two streams minus one stream, in nats:

| Triplets | Sound [s] | ABA– log odds | likelihood | rhythm | trajectories and width | structure | ABAB log odds | ABAB rhythm |
|---|---|---|---|---|---|---|---|---|
| 10 | 5.05 | −37.2 | 0.0 | 6.2 | −43.9 | 0.5 | −72.1 | −17.1 |
| 20 | 10.05 | −52.6 | 0.0 | 26.5 | −80.4 | 1.2 | −135.3 | −36.0 |
| 30 | 15.05 | −58.2 | 0.1 | 53.9 | −113.8 | 1.6 | −196.4 | −55.1 |
| 40 | 20.05 | −59.2 | 0.1 | 86.0 | −147.2 | 1.9 | −256.8 | −74.5 |
| 50 | 25.05 | −56.3 | 0.1 | 121.6 | −180.2 | 2.1 | −315.3 | −93.8 |
| 60 | 30.05 | −50.6 | 0.2 | 160.2 | −213.3 | 2.3 | −375.3 | −113.3 |

**What it shows.**

- **Both hypotheses fit the sound equally well.** The likelihood differs by
  at most 0.2, so the sound itself does not decide between them.
- **The second source's trajectories cost a fixed amount per triplet.** In
  the two-stream hypothesis both sources' frequency and level trajectories
  span the whole sound, so the prior pays for twice as many grid points.
  Net of the Laplace width this costs 33 to 37 nats per 10 triplets, the
  same at every length.
- **The rhythm prior's gain for two streams grows faster than the sound.**
  In ABA– one stream's rests repeat as two rests of 75 ms then one of 200 ms
(onsets 125 ms apart, 50 ms tones, a silent fourth slot),
  while each of two streams' rests repeat exactly. The gain for two
  streams per 10 triplets rises from 20.3 (10 to 20 triplets) to 38.5 (50 to
  60 triplets), from the full-precision `rhythm` values of the outputs
  (the table's rounded entries give 20.3 and 38.6). It grows because the timing prior's mean and precision are
  learned from all of a source's events with no limit on memory: the more
  identical rests a source has had, the more sharply it predicts the next
  one, so each new identical rest scores higher than the last. The rise of
  the log odds after 20 s is the point where this growing gain overtakes
  the fixed trajectory cost.
- **With ABAB the drift is gone.** There one stream's rests repeat too, the
  rhythm prior favors one stream (−113.3 at 30 s), and the log odds fall
  steadily, by about 60 per 10 triplets, with no turn.

So the batch model's turn toward two streams for identical tones comes from
the rhythm prior's unlimited memory. The rhythm prior was also found to be
the cause of the order effect in O03 (results/online.md, O03: a source
that has been regular for 10 s pays for a long rest), though that check
removed the long rest rather than limiting the memory, and its unlimited
memory was tied to the starling task's result in other-species.md (N03). Because the rhythm gain per
triplet keeps growing while the trajectory cost per triplet stays fixed,
the batch log odds of ABA– would cross zero on a long enough sound. A rough
extrapolation (the gain per 10 triplets fitted as a + b log n) puts the
crossing near 105 to 110 triplets, about 52 to 55 s; this is an estimate, not a
run. The fading-memory rhythm prior of the closed design note PR #119 is
aimed at this behavior; it waits for priors set from natural sound
statistics (sound-statistics.md).

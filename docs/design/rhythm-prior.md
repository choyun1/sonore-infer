# The rhythm prior's form and memory — design

Status: **proposed, not accepted.** Written 2026-12-02 at Cho's request,
after experiments O03 and N03 both traced a failure to the rhythm prior
(other-species §9.3; order-effects-reset §2). AI-assisted (Claude); code
as of `9d2dcc5`. Decisions are numbered M1 onwards (M for the rhythm
prior's form and memory).

**How numbers and sources are marked.**

- **[paper §x]**: Cusimano, Hewitt & McDermott (2024), *Listening with
  generative models*, Cognition 253, 105874.
- **[abstract]**: a listening study whose abstract (or a citing paper)
  was read, not the full text.
- **[measured]**: from a run or script in the project, with its path. All
  the closed-form numbers here come from
  `tools/rhythm/rhythm_prior_candidates.py` (no fits; each source's rests
  taken from the tones' nominal onsets).
- **[estimate]** or **[inference]**: mine, with its basis next to it.

## Decisions at a glance

| Decision | Recommendation |
|---|---|
| M1. What the prior has to do | (A) Four checks, from listeners and from sense, with the birds held out |
| M2. The prior's form | (B) Rests in a repeating pattern of up to 3 positions, each with its own mean |
| M3. The prior on each mean | (B) Independent of the precision, with the same spread as now |
| M4. Memory | (B) Each rest predicted from the earlier ones, weighted by exp(−age / τ_m) |
| M5. A floor on timing precision | (A) None; with M4 (B) it never binds |
| M6. The memory's time constant | (A) 2 s for the checks, with 1 and 4 s beside it; (B), a value from listeners' timing data, before any rerun is reported as a result |
| M7. Default or option | (B) An option, off by default, until its checks are in |
| M8. Order of work | Closed-form checks (done here), then code, then reruns of C02, O01, O03 and N03 |

## 1. The prior now

Each source's log rests between events (and, separately, its log
durations) are independent draws from a normal with a mean and precision
that the source shares; mean and precision come from a normal-gamma
(μ0 −1, λ0 0.5, α0 2.5, β0 1) and are integrated out [paper App. A.2,
Eqns A.9–A.10, Table A.1; `priors.NormalGammaMarginal`]. Three properties
follow:

1. **Exchangeable.** Only the set of rests counts, not their order. A
   source whose rests alternate 40, 40, 120 ms is scored by the spread of
   that set and never becomes regular, however long it plays.
2. **Unlimited memory.** Online, every past rest stays in the sufficient
   statistics. A perfectly regular synthetic source grows sharper without
   limit.
3. **Mean coupled to precision.** The mean's prior variance is
   1 / (λ0 τ), so the distance of the rests from e^μ0 = 368 ms adds to
   the inferred spread (β grows by λ0 k (m − μ0)² / (2 (λ0 + k))). Short
   rests such as 40 ms look less regular than they are.

## 2. What it does now

**It drives streaming by itself.** The rhythm prior alone, for regular
ABA- triplets (Itatani & Klump's timing, 80 ms slots, 40 ms tones), gives
these log odds of two streams over one [measured:
`rhythm_prior_candidates.py aba --triplets 4 23 60`]:

| Triplets | 4 | 23 | 60 |
| --- | --- | --- | --- |
| Rhythm prior now | +5.6 | +61.1 | +228.0 |

It grows faster than linearly, because the two isochronous sources sharpen
without limit while the one galloping source cannot. At 0 semitones,
where all tones are identical, N03's online run gave −48.4 at 23
triplets [measured: `results/data/N03/summary.txt`], and the rhythm term
grows faster than everything else; by a straight line through N01's and
N03's 0-semitone values, the model would hear identical tones as two
streams after about 90 to 100 triplets, 30 s [estimate: the rhythm column
above, the duration prior's pooling (the tool's duration row) and a linear
extrapolation of the other terms from two points]. Listeners report
that regular patterns stabilize streams once formed but do not induce
segregation by themselves (Bendixen, Denham, Gyimesi & Winkler, 2010,
JASA 128(6):3658 [abstract]).

At the online buildup's timing (O01: 125 ms, 50 ms tones) the rhythm
term goes from +1.9 to +8.0 over 6 triplets [measured: `aba --slot-ms
125 --tone-ms 50 --triplets 1 6`], against a measured rise of the full
log odds of about 20 at 4 semitones (O01, online to convergence). So a
modest part of the model's buildup over 3 s is rhythm, and over longer
sequences most of it would be [inference].

**It is the model's only force for a reset** (O03, E8): the long rest
across a silence is improbable after many short ones. E12 then added a
rule that resets after 0.5 s of silence, so the accepted reset no longer
rests on this.

**It sets N03's result** (results/N03-starling-task.md): with 7 s of
history two streams need about 46 ms to reach the criterion, with 200
triplets 18 ms, with 1000 triplets 8 ms, below the 0-semitone 11.2 ms
[measured: `n03 --triplets 24`, `200`, `1000`]. The sign of the result
depends on how much history counts.

## 3. Decisions

### M1. What the prior has to do

- **(A) Four checks**, each computable in closed form before any fit:
  1. Rhythm alone does not push towards segregation as a sequence goes on
     (Bendixen et al., 2010 [abstract]; and identical tones must stay one
     stream).
  2. No source becomes arbitrarily sharp from a synthetic stimulus: its
     timing precision settles.
  3. Old rhythm fades, so that what the model expects depends on the last
     few seconds, not on the whole session.
  4. The accepted results that rest on it are rechecked: O01's buildup,
     C02's ABA odds, O03 with E12, N03.
- **(B) The same, plus the birds' thresholds** as a target.

**Recommendation: (A).** The birds are what N03 tests; fitting the prior
to them would leave nothing to predict. A prior chosen on (A) is then a
fair test of N03.

### M2. The prior's form

- **(A) Exchangeable, as now.**
- **(B) Periodic.** A source's rests follow a repeating pattern of P
  positions; rest j belongs to position j mod P, each position has its own
  mean, and all share one precision. P is 1, 2 or 3, equally likely, and
  summed over (a source chooses its pattern once). One-stream ABA- is then
  as regular as each of its streams (40, 40, 120 ms becomes three
  positions with no spread).
- **(C) Metrical.** Onsets lie on a grid of period T, with integer skips
  and jitter; a silence is a run of skipped beats.
- **(D) A grid shared across sources**, so that timing in one stream is
  judged against the others (the scene keeps one beat).

(C) and (D) need discrete latents (skips, beat assignments) that the
present inference has no move for, and (D) makes sources dependent, which
changes the scene grammar [inference]. (B) stays continuous, closed form
given P, and a small sum over P.

**Recommendation: (B)**, with P up to 3, the smallest that covers every
stimulus in the project (ABA-). (D) is recorded as the likely next step
for N03 (§4), as its own design if Cho wants it.

### M3. The prior on each mean

- **(A) Coupled to the precision, as the paper** [Table A.1].
- **(B) Independent.** Mean ~ Normal(μ0, s²) with s² = β0 / (λ0 (α0 − 1))
  = 1.33, the normal-gamma's own marginal variance of the mean; precision
  ~ Gamma(α0, β0) as now. The mean integrates out in closed form; the
  precision by a fixed one-dimensional grid.

With (A), short rests far from 368 ms still read as spread, so even the
periodic form pushes towards two streams [measured: `aba`]:

| Rhythm prior alone, two over one | 4 triplets | 23 | 60 |
| --- | --- | --- | --- |
| Now | +5.6 | +61.1 | +228.0 |
| Periodic (M2 B), coupled mean | +5.3 | +24.4 | +54.1 |
| Periodic, independent mean (M3 B) | +3.5 | −10.7 | −43.7 |
| Periodic, independent mean, memory 2 s (M4 B) | +3.8 | −4.5 | −23.9 |

**Recommendation: (B)**, for rests only, reported as a departure from the
paper's Table A.1. It is the only change here that passes M1's first
check. Durations keep the paper's prior; whether they need the same is
left open (their pooling favours one source: −54.6 at 60 triplets, about −0.9
per triplet [measured: `aba`, the duration row]).

### M4. Memory

- **(A) Unlimited, as now.**
- **(B) Discounted.** The density of a source's rests is written as the
  product of each rest's prediction from the earlier ones (for unlimited
  memory this is exactly the present joint), and each earlier rest enters
  that prediction with weight exp(−age / τ_m), its age in seconds. It
  stays a proper density (a product of normalized predictions) and runs
  online with sufficient statistics decayed between events; it is the
  discounting of dynamic linear models (West & Harrison, *Bayesian
  Forecasting and Dynamic Models*, 1997, ch. 10 [not reread for this]).
- **(C) The last K rests.**

**Recommendation: (B).** It is a time constant, as in O10's leaky
decision, and its online form is cheap. (C) has an edge at K that nothing
in hearing suggests.

### M5. A floor on timing precision

- **(A) None.**
- **(B) A Weber floor**: the log rests' standard deviation cannot go
  below w (the precision is truncated at 1 / w²), like scalar timing.

With the present prior, a floor of 0.05 binds only after hundreds of
rests: at 1000 triplets it moves N03's two-stream delay from 8.2 to 9.2 ms
[measured: `n03 --triplets 1000 --only now floor`]. With a memory of 2 s
the weighted count of rests stays below about 25 even for one stream (a
rest every 80 ms on average), far short of where the floor starts to
bind [inference from the numbers above].

**Recommendation: (A)** with M4 (B); one parameter fewer. (B) only if M4
(A) is chosen.

### M6. The memory's time constant

- **(A) 2 s for the closed-form checks**, with 1 and 4 s beside them.
- **(B) A value from listeners' timing data**, for example how
  anisochrony thresholds change with the number and spacing of preceding
  intervals. Friberg & Sundberg (1995, JASA 98(5):2524) measured
  anisochrony thresholds in isochronous sequences [abstract]; a study of
  thresholds against the number of preceding intervals is still to be
  found and read.

How much τ_m matters, for the recommended form [measured: `aba` and `n03
--memory 1, 2, 4, 8`]:

| τ_m | 1 s | 2 s | 4 s | 8 s |
| --- | --- | --- | --- | --- |
| Rhythm alone, two over one, 60 triplets | −1.3 | −23.9 | −34.6 | −39.5 |
| N03 criterion at 24 triplets (nats) | 0.49 | 0.86 | 1.39 | 1.92 |
| N03 two-stream delay at the criterion (ms) | 96 | 108 | 116 | 121 |

**Recommendation: (A) now and (B) before any rerun is reported as a
result.** The sign of every check is the same from 1 to 8 s.

### M7. Default or option

- **(A) Replace the default.**
- **(B) An option, off by default** (as the P13 options), until its
  checks are in; then a separate decision on the default.

**Recommendation: (B).** It touches every source with more than two
events, so every multi-event result would move.

### M8. Order of work

1. This document and its closed-form tool (done; this PR).
2. Code: the option in `priors.py` and `scene.py`, its online form in
   `online.py`, tests that it reduces to the present prior (P = 1,
   coupled mean, unlimited memory). One timing on Cho's PC.
3. Closed-form recheck of O03's nominal-time numbers (order-effects-reset
   §2) with the option.
4. Reruns with the option, on Cho's PC: C02 (batch), O01 (online, 4 and 8
   semitones), O03 (Cusack 4 and 6 semitones with E12), N03 (with one
   triplet after the target, fixing N03's setup error).

## 4. What this cannot fix: N03's thresholds

Every candidate with a bounded memory puts N03's 6-semitone threshold far
above the birds' 14 ms [measured: `n03 --triplets 24` and `200`]:

| Candidate | 24 triplets | 200 triplets |
| --- | --- | --- |
| Now | 46 ms | 18 ms |
| Memory 2 s, exchangeable | 64 ms | 64 ms |
| Periodic, memory 2 s (the tool's "periodic, floor, memory"; the floor does not bind) | 64 ms | 63 ms |
| Periodic, independent mean, memory 2 s (recommended) | 108 ms | 108 ms |

The reason is the scale of the rests [inference]: in log rests, a delay d
moves a one-stream rest of 40 ms by about d / 40, and the B stream's rest
of 280 ms by about d / 280, seven times less. Any per-source prior that
settles therefore needs a delay several times longer once the tones are
in separate streams. The birds' threshold rises only by a factor of 1.2
(6 semitones) and 1.45 (12) [Itatani & Klump 2014, Fig. 1B, read by eye].
Listeners' thresholds in similar delay tasks rise with separation too
(Vliegen, Moore & Oxenham, 1999, JASA 106(2):938, about 10 ms in the
easiest condition [abstract via a citing paper]; Roberts, Glasberg &
Moore, 2008, JEP:HPP 34(4):992, thresholds worsen with buildup and
improve after a reset [abstract]).

So a fixed rhythm prior would make N03 fail more clearly, not pass. Two
things could give a modest rise: timing judged across sources through a
shared beat (M2 (D)), or a structure posterior that is graded, not all or
none (N02 may move 6 semitones towards that). Neither is proposed here;
both are noted for N03.

## 5. Questions for Cho

1. M1 to M8 as recommended, or changes?
2. Is it worth finding the listener data for M6 (B) before the code (step
   2), or only before the reruns (step 4)?
3. Should M2 (D), a beat shared across sources, get its own design after
   this, for N03?

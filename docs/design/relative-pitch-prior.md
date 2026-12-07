# Relative pitch: sparse harmonic spectra and the f0 floor — design

<!-- nav: Sparse spectra and f0 floor; group: Relative pitch -->

Status: **accepted by Cho on 2026-10-18** (P10 to P14 as recommended).
Two later choices of Cho's (2026-11-05 and 2026-11-06, §4) settled which
options became the default: only the 30 Hz floor did. Written 2026-10-18,
after experiments [P01](../../results/P01-shepard-one-tone.md) and
[P02](../../results/P02-shepard-minor-third.md); it reopens decision P3 of
[relative-pitch.md](relative-pitch.md), as P3 planned, and continues that
document's decision numbers. AI-assisted (Claude).

This is the document rewritten on 2026-12-07 to the
[writing rule](../README.md#writing-rule-every-claim-says-what-it-means);
no decision, option or number changed. The text as accepted, with its
later answers, is kept at
[commit 753953c](https://github.com/choyun1/sonore-infer/blob/753953c/docs/design/relative-pitch-prior.md).

## In short

**The problem.** In P01 and P02 the model did not hear Shepard tones as
listeners do. A Shepard tone (components an octave apart under a fixed
loudness envelope) is heard by listeners as one tone, and Shepard's
control with components a minor third apart as a chord. The model heard
the reverse: the octave tone as a set of separate whistles, and the
minor-third tone as one low harmonic tone. Two parts of the model were
suspected: the prior on a harmonic source's spectrum, which makes a tone
with most harmonics missing very improbable, and the lowest f0 the model
allows, 87.5 Hz, which leaves the components below it unexplained.

**What was decided.** Two new options: a spectrum prior in which each
harmonic may be absent (P10, P11), and a lower f0 floor of 30 Hz (P12).
Both were added off by default (P13) and checked on the Shepard
experiments and on earlier results first (P14).

**What came of it.** With both options, one Shepard tone is heard as one
tone at all 10 tones ([P05](../../results/P05-shepard-one-tone-sparse.md)),
but the minor-third tone is still heard as one low tone
([P06](../../results/P06-shepard-minor-third-sparse.md)), and the sparse
spectra make the just fifth of two simultaneous notes sound like one tone,
where most listeners hear two ([P07](../../results/P07-earlier-experiments-sparse.md)).
So sparse spectra stay off by default. The 30 Hz floor alone changed
nothing on earlier results ([P13](../../results/P13-earlier-experiments-alone.md))
and has been the default since 2026-11-06.

## Terms

- **Nats**: units of log probability with the natural log. A difference of
  1 nat is a factor of $e \approx 2.7$ in probability; 10 nats is a factor
  of about 22,000.
- **ERB number**: a frequency scale on which equal steps are roughly equal
  steps along the cochlea (Glasberg & Moore, 1990;
  [methods.md, Notation](../methods.md#notation)). 3 ERB number is
  87.5 Hz, 1.15 ERB number is 30 Hz, 33 ERB number is 8.0 kHz.
- **Spectrum prior**: the prior on the levels of a harmonic source's
  harmonics. In the paper it is a Gaussian process (GP) over harmonic
  frequency in ERB number, with SD $\sigma$ = 11.8 dB and lengthscale
  $\ell$ = 4.7 ERB [paper Table A.2]: harmonics within a few ERB of each
  other are expected to have similar levels.
- **f0 floor**: the lowest mean f0 (or whistle frequency) the prior
  allows. The prior on a source's mean frequency is uniform in ERB number
  between the floor and 33.
- **Marginalized**: summed out of the model, so that it is not a latent
  to fit. Here a harmonic's "present or absent" label is summed out of its
  prior, leaving a mixture of two densities over its level.

**How sources are marked** (as in relative-pitch.md): **[paper §x]**
Cusimano, Hewitt & McDermott (2024), *Listening with generative models*,
Cognition 253, 105874; **[Shepard §x]** Shepard (1964); **[measured]**
from a script, with its path; **[estimate]** my estimate, with its basis;
**[from memory]** a literature statement not checked when written, to be
checked before it is relied on.

## Decisions at a glance

| Decision | Accepted (2026-10-18) | What came of it |
|---|---|---|
| P10. Spectrum prior | (B) Each harmonic present or absent, the label marginalized, so a missing harmonic costs a few nats instead of hundreds | Built as the sparse-spectra option; off by default since 2026-11-05 |
| P11. How probable a missing harmonic is | (B) Inferred per source, with a uniform prior (Beta(1, 1)) | Part of the same option |
| P12. f0 floor | (B) 30 Hz instead of 87.5 Hz, for harmonic sources and whistles alike | The default since 2026-11-06 |
| P13. Scope | (B) Options on the model, off by default; earlier results untouched until checked | As accepted; then only the floor became a default (§4) |
| P14. Checks | The two Shepard experiments again first, then the mistuned harmonic and two notes on a few conditions | Done as P05, P06, P07 (and P13 for the floor alone) |

---

## 1. Why

P01 and P02 found, with one seed:

- The unchanged model heard the octave-spaced Shepard tone as whistles,
  one per component, or, in the search over structures on tone 1, as a
  harmonic tone plus one whistle. It heard the minor-third control as one
  low harmonic tone, ahead of a chord by about 270 nats in log posterior.
  Shepard's listeners heard one tone and a chord respectively
  [Shepard §I, §V].
- The octave the model read was always that of the lowest component above
  87.5 Hz, the f0 floor. The components below the floor (2 or 3 per tone,
  up to 53 dB) were explained by no source.

Two parts of the model looked responsible:

- **The spectrum prior.** Because it expects neighboring harmonics to have
  similar levels, a tone whose harmonics are mostly missing (as an
  octave-spaced complex is, read as one harmonic source) is very
  improbable under it. At tone 1, the spectrum `one_tone.py` starts from
  (the stimulus's levels where it has a component, 30 dB below the loudest
  elsewhere) costs 726 nats more than a flat spectrum for the 155.6 Hz
  reading, and 1615 nats more for the minor-third tone's 92.5 Hz reading
  [measured, `/mnt/project-files/relative-pitch/probe/spectrum_cost_probe.txt`].
  The fit can lower that cost by raising the missing harmonics, but then
  pays in likelihood, because the rendered sound no longer matches the
  stimulus. These are costs at the starting point, not at the fitted mode.
- **The f0 floor.** The f0 and whistle-frequency means are uniform on 3 to
  33 ERB number, 87.5 Hz to 8.0 kHz [paper Table A.2]. The paper set these
  bounds by hand "to cover a natural range of values (fundamental frequency
  could span the range of frequencies audible to humans ...)" [paper App.
  A.3]. 87.5 Hz is well above the lowest audible frequencies.

Missing harmonics are not special to Shepard tones: listeners hear one
pitch from complexes with some harmonics left out, including the
fundamental (the missing fundamental) [from memory; textbook result, for
example Plack, *The Sense of Hearing*]. So a prior that allows missing
harmonics is a claim about sounds in general, not only a fix for Shepard
tones. Whether it makes the model hear Shepard tones as listeners do was
left to the checks of P14; nothing here predicted it.

## 2. Decisions

### P10. Spectrum prior

- **(A) Unchanged.** Run the pair experiments as a prediction of the
  paper's model. Given P01 and P02, they would compare whistles, not
  tones.
- **(B) Present or absent per harmonic, marginalized.** A present harmonic
  has the level the GP spectrum gives it, as now. An absent one has a
  fixed level far below that (for example −40 dB, below the cochleagram's
  20 dB floor for these stimuli [estimate, from the levels in
  `shepard.py`]). The prior on each harmonic's level is the mixture of the
  two, with the label summed out, so every latent stays continuous and the
  fitting (Adam, Laplace, variational) is unchanged. A harmonic that is
  clearly present or clearly absent then costs about the log of the
  probability of being so, a few nats, instead of the GP's hundreds.
- **(C) A shorter spectrum lengthscale.** For octave-spaced harmonics to
  differ in level from the harmonics between them, the lengthscale must be
  shorter than the ERB spacing of the upper harmonics. Then the harmonics
  are almost independent, which removes the spectral smoothness the paper
  relies on for harmonic sources [paper §2.2.2, Fig. 3C, App. A.2], for
  every sound.
- **(D) Extra source types with fixed sets of harmonics** (octaves only,
  odd harmonics only). Exact for Shepard tones but made for them, and it
  changes the prior over source types (from 3 types to 5) for every
  hypothesis.

**Recommendation: B.** It is the smallest change that makes a missing
harmonic cheap; it leaves the GP to set the levels of the harmonics that
are present; and it needs no change to the fitting code.

### P11. How probable a missing harmonic is

Under P10 (B), each source needs a probability that a harmonic is absent.

- **(A) Fixed**, for example 0.1. There are no data to set it from, and
  the results would depend on the value chosen.
- **(B) Inferred per source**, as a latent with a uniform prior
  (Beta(1, 1)). A source with all harmonics present then pays almost
  nothing; a sparse one pays about the log of the number of ways to choose
  which harmonics are missing. At tone 1 that is 16 nats for the 155.6 Hz
  reading and 21 for the minor-third tone's 92.5 Hz reading, against the
  GP's 726 and 1615 at the start [measured, Beta-binomial, same probe]. It
  also costs more for the reading an octave lower (38.9 Hz: 30 nats),
  which has more missing harmonics, so the lowest possible f0 does not win
  for free.
- **(C) Fitted to recordings of natural sounds**, as the paper fitted its
  other priors [paper App. A.3]. The recordings (URMP and others) were not
  in the project then.

**Recommendation: B.** It adds one latent per harmonic source and no
constant to tune.

### P12. f0 floor

- **(A) 87.5 Hz** (3 ERB number), as in the paper [paper Table A.2].
- **(B) 30 Hz** (1.15 ERB number), near the lowest f0 at which harmonic
  complexes have a pitch, about 30 Hz [from memory when written:
  Krumbholz, Patterson & Pressnitzer 2000, JASA 108; Pressnitzer,
  Patterson & Krumbholz 2001, JASA 109; checked 2026-10-24, §4]. Shepard's
  components from 20 Hz up reach the cochleagram, whose lowest channel is
  at 20 Hz, so at tone 1 the components at 38.9 and 77.8 Hz could then be
  explained by a source.
- **(C) 20 Hz**, the cochleagram's lowest channel. This would let the
  model hear pitches that listeners do not.

Harmonic sources and whistles share one prior on mean frequency, so (B)
lowers the floor for both. A wider uniform prior has a lower density, so
each source costs $\log\frac{33 - 1.15}{33 - 3} = 0.06$ nats more
[estimate, arithmetic], much less than the margins on the P01 and P02
pages. With a lower floor, the octave read might still be set by the
floor (the lowest component above it); rerunning P01 measures that.

**Recommendation: B**, once the two papers are checked.

### P13. Scope

- **(A) New defaults for the whole model.** Every earlier result (the A,
  B, C, O and R pages) would have to be rerun before it could be cited.
- **(B) Options on the model, off by default.** Each experiment states
  which options it uses. The relative-pitch experiments use them; no
  earlier result changes.
- **(C) Only in the relative-pitch tools.** Simplest, but the options are
  claims about what listeners assume about sounds, so they belong in the
  model, where any experiment can use them.

**Recommendation: B**, then decide on defaults from the checks of P14.

### P14. Checks

1. **P01 and P02 again**: all four combinations of P10 and P12 on tone 1
   of each spacing, then the chosen combination on all 10 octave tones and
   on minor-third tones 1 and 4. The search's best reading of tone 1 (a
   harmonic tone plus a whistle) is added to the hypotheses compared.
   Cost: the first pass took 2.3 h for P01's 10 tones, about 1 h for P02's
   two tones and 30 min per search [measured, `results/data/P01`,
   `results/data/P02`]; the sparse prior adds one latent per harmonic, so
   about the same [estimate]. *Done as P05 and P06.*
2. **Earlier experiments, one seed, a few conditions:** the mistuned
   harmonic at 100 Hz harmonic 1 and 200 Hz harmonic 2 (the two conditions
   where our thresholds differ most from the paper's), and the octave and
   just fifth of two simultaneous notes. A sparse prior makes "a harmonic
   tone with one harmonic missing, plus a whistle" cheaper, which should
   lower the mistuning thresholds [estimate, reasoning from P10, not run].
   Listeners' thresholds are about 1–5% of f0, where the model's is 25% at
   100 Hz harmonic 1
   ([results index, "Against the paper"](../../results/README.md#against-the-paper)).
   *Done as P07.*
3. **Then** the pair experiments (P03, and P04, which P08 answered), as
   relative-pitch.md planned.

**Recommendation: as above.**

## 3. Not in scope

- A likelihood that keeps timing (relative-pitch.md P2 (C)); Shepard tones
  stay a test case for it ([timing-likelihood.md](timing-likelihood.md)).
- Fitting the presence probability to recordings (P11 (C)).

## 4. Cho's answers

**2026-10-18.** All five accepted as recommended ("Accept all" on the
decision card, after PR #74 merged). P12's two papers still to be checked.

**2026-10-24.** P12's papers checked. Pressnitzer, Patterson & Krumbholz
(2001, JASA 109, 2074–2084) put the lowest f0 with a melodic pitch at about
30 Hz for broadband harmonic tones, and whenever there is energy below
800 Hz, rising to about 270 Hz when the energy is only above 3.2 kHz;
Krumbholz et al. (2000) is its companion. A fixed 30 Hz floor therefore
fits Shepard tones and the other stimuli here, which all have energy below
800 Hz; it would be too low for high-passed sounds. P14's results:
[P05](../../results/P05-shepard-one-tone-sparse.md),
[P06](../../results/P06-shepard-minor-third-sparse.md),
[P07](../../results/P07-earlier-experiments-sparse.md); the options stayed
off by default.

**2026-11-05.** Decision P13 settled for all four options: this
document's sparse spectra and 30 Hz floor, and the threshold of hearing and
spectral dominance of [relative-pitch-dominance.md](relative-pitch-dominance.md)
(P19, P20). Cho accepted that dominance stays off, and that the other
three depend on whether the just fifth's change matters against listeners.
It does:

- **Sparse spectra stay off by default.** With them, the just fifth at
  0 ms asynchrony is heard as one tone, by 12.7 in log odds
  ([P07](../../results/P07-earlier-experiments-sparse.md)); without them,
  as two notes by 54.1. DeWitt & Crowder's (1987) listeners called a
  perfect fifth "one tone" on about 6% or 19% of trials, depending on the
  condition (P07, read by eye), so most heard two. Sparse spectra move the
  model away from listeners here.
- **Dominance stays off by default.** At 100 Hz harmonic 1 it keeps two
  sources from ever being preferred up to 30% mistuning
  ([P10](../../results/P10-earlier-experiments-hearing.md)), where
  listeners' thresholds are about 1–5%.
- **The 30 Hz floor and the threshold of hearing stay off by default for
  now.** Neither had been run alone on earlier results: P07 ran the floor
  only together with sparse spectra, and P10 ran the threshold with
  dominance (or dominance alone). Checked later the same day as
  [P13](../../results/P13-earlier-experiments-alone.md): the floor alone
  changes nothing checked (the same modes; Laplace estimates within 0.1),
  so it could become a default; the threshold of hearing alone keeps two
  sources from being preferred at 100 Hz harmonic 1 up to 30%, as
  dominance does, so it stays off.

**2026-11-06.** Cho chose to make the 30 Hz floor the default (decision
card, after P13). Every harmonic source and whistle now has
`frequency_floor_hz` = 30 Hz by default (`Model.harmonic` and
`Model.whistle` since PR #142; `None` gives Table A.2's 87.5 Hz, and the
tools that take `--floor` have `--paper-floor` for it). Results from
before this date used 87.5 Hz and are not rerun: P13 found the same modes
with either floor on the cases it checked, the only change being 0.06 nats
per source.

The relative-pitch experiments keep using the options, each page saying
which.

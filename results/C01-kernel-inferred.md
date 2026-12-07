# C01. Gaussian-process sigma and lengthscale inferred

<!-- nav: Kernel inferred -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods and interpretations may change.

**Status:** done (2026-10-11). **Paper target:** Fig. 7D (right) for
100 Hz h1; none for the octave. The paper infers each Gaussian process's
hyperparameters per sound (Table A.2); A01 to B04 fix them at the table's
medians. **Code:** `--infer-kernel`, milestone (c) step 3, PR
[#34](https://github.com/choyun1/sonore-infer/pull/34) (`53dcba2`).
Design: [milestone (c)](../docs/design/milestone-c.md), decision C3.

## Question

Shared background: [how the experiments work](README.md#how-the-experiments-work).

Two results stand out against expectations: 100 Hz h1's [threshold](README.md#threshold) is 25%
where the paper's model has about 45% ([A07](mistuned-harmonic.md#a07),
[A08](mistuned-harmonic.md#a08)), and the octave stays one source up to 240 ms
([B02](B02-two-notes-variational.md)). Does inferring each Gaussian
process's sigma and lengthscale, as the paper does, change either?

## Setup

A07's model for 100 Hz h1 at the paper's 7 mistunings, and B02's octave at
its 8 asynchronies (one@200 against two), with each Gaussian process's
sigma and lengthscale added as latents with the paper's priors. Variational
[evidence](README.md#evidence) with 2000 steps, one [seed](README.md#seed). The structure prior counts n!
labellings (milestone (c) step 1), which adds 0.69 to two sources' log
odds against A07 and B02.

## Model

How the model differs from the default (every quantity, its distribution and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):

- The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz.
- Each GP's $\sigma$ and $\ell$ inferred (`infer_kernel`), with Table A.2's priors.

Everything else as the default.

## Results

Log odds of two sources over one, [variational](README.md#variational) importance estimate (`data/C01/`):

| Mistuning (%) | 0 | 5 | 10 | 20 | 30 | 40 | 50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Kernel fixed (A07) | −21.7 | −12.1 | −13.9 | −12.8 | 9.9 | 19.6 | 24.5 |
| Kernel inferred | −18.6 | −13.7 | −18.7 | −5.3 | 11.6 | 24.6 | 27.3 |

Threshold, kernel inferred: 25% by Eqn 2 with every estimate ([Laplace](README.md#laplace),
ELBO, both importance estimates), and 30% by [BASS's rule](README.md#bass-rule), the same as with
the kernel fixed (`data/C01/thresholds.txt`).

| Octave asynchrony (ms) | 0 | 10 | 20 | 40 | 80 | 120 | 160 | 240 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Kernel fixed (B02) | −33.6 | −33.1 | −28.3 | −27.0 | −26.3 | −23.4 | −25.4 | −21.9 |
| Kernel inferred | −44.3 | −38.7 | −40.4 | −32.0 | −25.1 | −21.9 | −26.1 | −23.5 |

## Plots

![C01-kernel-inferred](plots/C01-kernel-inferred.svg)

*Log odds of two sources over one, variational importance estimate, from [`data/C01/`](data/C01/), [`data/A07/`](data/A07/) and [`data/B02/`](data/B02/).*

## Listen

Sounds and cochleagrams as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V7): BASS's FFT cochleagram (64 channels from 20 to
9423 Hz, 25 ms windows every 10 ms), colored from dark purple at the 20 dB
floor to yellow at 80 dB, the same on every picture; 16-bit FLAC files
at 20 kHz at one fixed gain, so loudness differences are the model's level
differences. On the project website each link has a player.

The stimuli are this page's two cases, at the points
[A07](mistuned-harmonic.md#the-gap-at-1001-a07) (fits at 30% only) and [B04](B04-two-notes-seeds.md#listen)
show with fixed kernels, so each pair of pages can be compared on the same
sounds: 100 Hz with harmonic 1 mistuned by 0, 20 and 30% of f0, and the
octave with the upper note 0 and 240 ms late. Every source here also infers
its Gaussian processes' sigma and lengthscale, with the paper's priors, so
a fit can make its f0, frequency and level trajectories smoother or
rougher than the fixed medians allow. Each is fitted as on this page (300
Adam steps, variational evidence with 2000 steps, seed 0; one note started
at 200 Hz), with `--infer-kernel`. **Posterior draws** are two of the
variational evidence's 256 importance draws, picked with probability
proportional to their weights; the weights' effective sample size (1 /
Σ w²) was 1.1 to 23.7, so the two picks are often the same draw.

Refit against `data/C01/`: the mistuned harmonic's Laplace [log odds](README.md#log-odds) match
(−21.5, −11.0 and 8.3 against −21.4, −11.0 and 8.3) and its variational log
odds are within 2.8 (−17.4, −8.1 and 9.2 against −18.6, −5.3 and 11.6). At
the octave, 0 ms gives variational −44.5 against −44.2 (Laplace −63.0
against −60.4). At 240 ms the variational estimate is −30.2 against −23.5,
the same sign, but the Laplace estimate is +64.0 against −41.8: this run's
two-note fit ended at a point whose Laplace estimate is 106 higher and
whose importance estimate fails (−∞), so the Laplace value is not a valid
evidence estimate there, as at several of this page's own points (its
importance column for this stimulus reads +5605.5). The variational
estimate, the page's main one, favors one note in both runs. All numbers
are in the manifests in [`sounds/C01/`](sounds/C01/).

### 100 Hz, harmonic 1 mistuned by 0% (in tune)

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 0% mistuning | ![100-h1-0pct-stimulus](sounds/C01/100-h1-0pct-stimulus.svg) | [100-h1-0pct-stimulus.flac](sounds/C01/100-h1-0pct-stimulus.flac) |
| Best fit, one source | ![100-h1-0pct-one-fit](sounds/C01/100-h1-0pct-one-fit.svg) | [100-h1-0pct-one-fit.flac](sounds/C01/100-h1-0pct-one-fit.flac) |
| Posterior draw 1, one source | ![100-h1-0pct-one-posterior-0](sounds/C01/100-h1-0pct-one-posterior-0.svg) | [100-h1-0pct-one-posterior-0.flac](sounds/C01/100-h1-0pct-one-posterior-0.flac) |
| Posterior draw 2, one source | ![100-h1-0pct-one-posterior-1](sounds/C01/100-h1-0pct-one-posterior-1.svg) | [100-h1-0pct-one-posterior-1.flac](sounds/C01/100-h1-0pct-one-posterior-1.flac) |
| Best fit, harmonic plus whistle | ![100-h1-0pct-two-fit](sounds/C01/100-h1-0pct-two-fit.svg) | [100-h1-0pct-two-fit.flac](sounds/C01/100-h1-0pct-two-fit.flac) |
| Best fit, harmonic plus whistle: the harmonic source alone | ![100-h1-0pct-two-fit-h0](sounds/C01/100-h1-0pct-two-fit-h0.svg) | [100-h1-0pct-two-fit-h0.flac](sounds/C01/100-h1-0pct-two-fit-h0.flac) |
| Best fit, harmonic plus whistle: the whistle alone | ![100-h1-0pct-two-fit-w0](sounds/C01/100-h1-0pct-two-fit-w0.svg) | [100-h1-0pct-two-fit-w0.flac](sounds/C01/100-h1-0pct-two-fit-w0.flac) |
| Posterior draw 1, harmonic plus whistle | ![100-h1-0pct-two-posterior-0](sounds/C01/100-h1-0pct-two-posterior-0.svg) | [100-h1-0pct-two-posterior-0.flac](sounds/C01/100-h1-0pct-two-posterior-0.flac) |
| Posterior draw 2, harmonic plus whistle | ![100-h1-0pct-two-posterior-1](sounds/C01/100-h1-0pct-two-posterior-1.svg) | [100-h1-0pct-two-posterior-1.flac](sounds/C01/100-h1-0pct-two-posterior-1.flac) |

### 100 Hz, harmonic 1 mistuned by 20% of f0

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 20% mistuning | ![100-h1-20pct-stimulus](sounds/C01/100-h1-20pct-stimulus.svg) | [100-h1-20pct-stimulus.flac](sounds/C01/100-h1-20pct-stimulus.flac) |
| Best fit, one source | ![100-h1-20pct-one-fit](sounds/C01/100-h1-20pct-one-fit.svg) | [100-h1-20pct-one-fit.flac](sounds/C01/100-h1-20pct-one-fit.flac) |
| Posterior draw 1, one source | ![100-h1-20pct-one-posterior-0](sounds/C01/100-h1-20pct-one-posterior-0.svg) | [100-h1-20pct-one-posterior-0.flac](sounds/C01/100-h1-20pct-one-posterior-0.flac) |
| Posterior draw 2, one source | ![100-h1-20pct-one-posterior-1](sounds/C01/100-h1-20pct-one-posterior-1.svg) | [100-h1-20pct-one-posterior-1.flac](sounds/C01/100-h1-20pct-one-posterior-1.flac) |
| Best fit, harmonic plus whistle | ![100-h1-20pct-two-fit](sounds/C01/100-h1-20pct-two-fit.svg) | [100-h1-20pct-two-fit.flac](sounds/C01/100-h1-20pct-two-fit.flac) |
| Best fit, harmonic plus whistle: the harmonic source alone | ![100-h1-20pct-two-fit-h0](sounds/C01/100-h1-20pct-two-fit-h0.svg) | [100-h1-20pct-two-fit-h0.flac](sounds/C01/100-h1-20pct-two-fit-h0.flac) |
| Best fit, harmonic plus whistle: the whistle alone | ![100-h1-20pct-two-fit-w0](sounds/C01/100-h1-20pct-two-fit-w0.svg) | [100-h1-20pct-two-fit-w0.flac](sounds/C01/100-h1-20pct-two-fit-w0.flac) |
| Posterior draw 1, harmonic plus whistle | ![100-h1-20pct-two-posterior-0](sounds/C01/100-h1-20pct-two-posterior-0.svg) | [100-h1-20pct-two-posterior-0.flac](sounds/C01/100-h1-20pct-two-posterior-0.flac) |
| Posterior draw 2, harmonic plus whistle | ![100-h1-20pct-two-posterior-1](sounds/C01/100-h1-20pct-two-posterior-1.svg) | [100-h1-20pct-two-posterior-1.flac](sounds/C01/100-h1-20pct-two-posterior-1.flac) |

### 100 Hz, harmonic 1 mistuned by 30% of f0

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, 30% mistuning | ![100-h1-30pct-stimulus](sounds/C01/100-h1-30pct-stimulus.svg) | [100-h1-30pct-stimulus.flac](sounds/C01/100-h1-30pct-stimulus.flac) |
| Best fit, one source | ![100-h1-30pct-one-fit](sounds/C01/100-h1-30pct-one-fit.svg) | [100-h1-30pct-one-fit.flac](sounds/C01/100-h1-30pct-one-fit.flac) |
| Posterior draw 1, one source | ![100-h1-30pct-one-posterior-0](sounds/C01/100-h1-30pct-one-posterior-0.svg) | [100-h1-30pct-one-posterior-0.flac](sounds/C01/100-h1-30pct-one-posterior-0.flac) |
| Posterior draw 2, one source | ![100-h1-30pct-one-posterior-1](sounds/C01/100-h1-30pct-one-posterior-1.svg) | [100-h1-30pct-one-posterior-1.flac](sounds/C01/100-h1-30pct-one-posterior-1.flac) |
| Best fit, harmonic plus whistle | ![100-h1-30pct-two-fit](sounds/C01/100-h1-30pct-two-fit.svg) | [100-h1-30pct-two-fit.flac](sounds/C01/100-h1-30pct-two-fit.flac) |
| Best fit, harmonic plus whistle: the harmonic source alone | ![100-h1-30pct-two-fit-h0](sounds/C01/100-h1-30pct-two-fit-h0.svg) | [100-h1-30pct-two-fit-h0.flac](sounds/C01/100-h1-30pct-two-fit-h0.flac) |
| Best fit, harmonic plus whistle: the whistle alone | ![100-h1-30pct-two-fit-w0](sounds/C01/100-h1-30pct-two-fit-w0.svg) | [100-h1-30pct-two-fit-w0.flac](sounds/C01/100-h1-30pct-two-fit-w0.flac) |
| Posterior draw 1, harmonic plus whistle | ![100-h1-30pct-two-posterior-0](sounds/C01/100-h1-30pct-two-posterior-0.svg) | [100-h1-30pct-two-posterior-0.flac](sounds/C01/100-h1-30pct-two-posterior-0.flac) |
| Posterior draw 2, harmonic plus whistle | ![100-h1-30pct-two-posterior-1](sounds/C01/100-h1-30pct-two-posterior-1.svg) | [100-h1-30pct-two-posterior-1.flac](sounds/C01/100-h1-30pct-two-posterior-1.flac) |

### Octave, both notes together (0 ms)

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, octave, upper note 0 ms late | ![octave-0-stimulus](sounds/C01/octave-0-stimulus.svg) | [octave-0-stimulus.flac](sounds/C01/octave-0-stimulus.flac) |
| Best fit, one note | ![octave-0-one200-fit](sounds/C01/octave-0-one200-fit.svg) | [octave-0-one200-fit.flac](sounds/C01/octave-0-one200-fit.flac) |
| Posterior draw 1, one note | ![octave-0-one200-posterior-0](sounds/C01/octave-0-one200-posterior-0.svg) | [octave-0-one200-posterior-0.flac](sounds/C01/octave-0-one200-posterior-0.flac) |
| Posterior draw 2, one note | ![octave-0-one200-posterior-1](sounds/C01/octave-0-one200-posterior-1.svg) | [octave-0-one200-posterior-1.flac](sounds/C01/octave-0-one200-posterior-1.flac) |
| Best fit, two notes | ![octave-0-two-fit](sounds/C01/octave-0-two-fit.svg) | [octave-0-two-fit.flac](sounds/C01/octave-0-two-fit.flac) |
| Best fit, two notes: the lower note (h0) alone | ![octave-0-two-fit-h0](sounds/C01/octave-0-two-fit-h0.svg) | [octave-0-two-fit-h0.flac](sounds/C01/octave-0-two-fit-h0.flac) |
| Best fit, two notes: the upper note (h1) alone | ![octave-0-two-fit-h1](sounds/C01/octave-0-two-fit-h1.svg) | [octave-0-two-fit-h1.flac](sounds/C01/octave-0-two-fit-h1.flac) |
| Posterior draw 1, two notes | ![octave-0-two-posterior-0](sounds/C01/octave-0-two-posterior-0.svg) | [octave-0-two-posterior-0.flac](sounds/C01/octave-0-two-posterior-0.flac) |
| Posterior draw 2, two notes | ![octave-0-two-posterior-1](sounds/C01/octave-0-two-posterior-1.svg) | [octave-0-two-posterior-1.flac](sounds/C01/octave-0-two-posterior-1.flac) |

### Octave, upper note 240 ms late

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, octave, upper note 240 ms late | ![octave-240-stimulus](sounds/C01/octave-240-stimulus.svg) | [octave-240-stimulus.flac](sounds/C01/octave-240-stimulus.flac) |
| Best fit, one note | ![octave-240-one200-fit](sounds/C01/octave-240-one200-fit.svg) | [octave-240-one200-fit.flac](sounds/C01/octave-240-one200-fit.flac) |
| Posterior draw 1, one note | ![octave-240-one200-posterior-0](sounds/C01/octave-240-one200-posterior-0.svg) | [octave-240-one200-posterior-0.flac](sounds/C01/octave-240-one200-posterior-0.flac) |
| Posterior draw 2, one note | ![octave-240-one200-posterior-1](sounds/C01/octave-240-one200-posterior-1.svg) | [octave-240-one200-posterior-1.flac](sounds/C01/octave-240-one200-posterior-1.flac) |
| Best fit, two notes | ![octave-240-two-fit](sounds/C01/octave-240-two-fit.svg) | [octave-240-two-fit.flac](sounds/C01/octave-240-two-fit.flac) |
| Best fit, two notes: the lower note (h0) alone | ![octave-240-two-fit-h0](sounds/C01/octave-240-two-fit-h0.svg) | [octave-240-two-fit-h0.flac](sounds/C01/octave-240-two-fit-h0.flac) |
| Best fit, two notes: the upper note (h1) alone | ![octave-240-two-fit-h1](sounds/C01/octave-240-two-fit-h1.svg) | [octave-240-two-fit-h1.flac](sounds/C01/octave-240-two-fit-h1.flac) |
| Posterior draw 1, two notes | ![octave-240-two-posterior-0](sounds/C01/octave-240-two-posterior-0.svg) | [octave-240-two-posterior-0.flac](sounds/C01/octave-240-two-posterior-0.flac) |
| Posterior draw 2, two notes | ![octave-240-two-posterior-1](sounds/C01/octave-240-two-posterior-1.svg) | [octave-240-two-posterior-1.flac](sounds/C01/octave-240-two-posterior-1.flac) |

### Prior draws

Twelve scenes drawn from the prior of each mistuned-harmonic hypothesis,
with sigma and lengthscale drawn too (100 Hz, 12 harmonics), seeds 0 to 11,
none chosen; all could be rendered. Harmonic plus whistle seed 0 was
turned down 6.0 dB to fit full scale. The octave hypotheses use the same
source priors (with 200 Hz starts) and are not drawn again.

One source:

![prior draws, one source](sounds/C01/prior-one-sheet.svg)

Harmonic plus whistle:

![prior draws, harmonic plus whistle](sounds/C01/prior-two-sheet.svg)

| Prior draw | One source | Harmonic plus whistle |
| --- | --- | --- |
| Seed 0 | [prior-one-0.flac](sounds/C01/prior-one-0.flac) | [prior-two-0.flac](sounds/C01/prior-two-0.flac) (turned down 6.0 dB) |
| Seed 1 | [prior-one-1.flac](sounds/C01/prior-one-1.flac) | [prior-two-1.flac](sounds/C01/prior-two-1.flac) |
| Seed 2 | [prior-one-2.flac](sounds/C01/prior-one-2.flac) | [prior-two-2.flac](sounds/C01/prior-two-2.flac) |

Made by `tools/samples/mistuned_harmonic_samples.py --f0 100 --percents 0
20 30 --variational-steps 2000 --infer-kernel --out results/sounds/C01`,
`tools/samples/two_notes_samples.py --infer-kernel --out
results/sounds/C01` (`--stimulus octave-0`, `octave-240`; 6 to 9 min per
hypothesis) and `tools/samples/listen_tables.py C01`.

## What it says

- Inferring each Gaussian process's σ and ℓ (how far, and over what time
  scale, a source's f0 and level wander) does not close the gap at
  [100 Hz h1](README.md#condition): the threshold stays at 25% by Eqn 2,
  against about 45% for the paper's model and 1–5% for listeners.
- The octave stays one source at every asynchrony. With the kernel
  inferred it leans further toward one source at 0 to 40 ms, by 5 to 12,
  and is about the same from 80 ms on. Seed SDs at the octave are 1.1 to
  4.6 ([B04](B04-two-notes-seeds.md)), so the shift at 0 to 40 ms is likely
  real but small next to the margins.

## Reproduce

```
python tools/bass/scene_mistuned_harmonic.py --f0 100 --harmonic 1 --percents 30 \
    --infer-kernel --variational-steps 2000 > a_30.txt      # one mistuning per job
python tools/bass/compare_two_notes.py --interval octave --asynchronies 0.24 \
    --only one@200 two --infer-kernel --variational-steps 2000 > octave_0.24.txt
python tools/bass/two_notes_summary.py results/data/C01/octave_*.txt
```

`thresholds.txt` is made by a local script that also computes BASS's rule
(not committed, as in A06). Eqn 2 alone can be checked with
`sonore_infer.thresholds` on the log odds above.

## Open

- One seed; one@200 was the only one-source start fitted for the octave
  (it was the best start at every asynchrony with the kernel fixed).
- Two-source octave fits have floored Hessian eigenvalues at several
  asynchronies, so the Laplace-based importance estimates there are
  useless; the variational estimates agree with the ELBO within 11.
- What else could raise 100 Hz h1's threshold is open. One untested guess is the
  paper's further latents raising the cost of the second source.

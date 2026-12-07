# Source and room inference: design document

<!-- nav: Source and room; group: Source and room -->

Status: **accepted by Cho on 2026-10-10** (R1 to R8 as recommended; see §7). Written 2026-10-10; R1 updated the same day for sonore's `gaussian_spectrogram`. AI-assisted (Claude), from
HANDOFF-source-reverb.md, the 2017-18 archive, McDermott, Wrobleski & Oxenham
(2011) and the evaluation of the same date. No library code until Cho accepts
this.

This is the document rewritten on 2026-12-07 to the
[writing rule](../README.md#writing-rule-every-claim-says-what-it-means);
no decision, option or number changed. The text as accepted, with its
later answers, is kept at
[commit 753953c](https://github.com/choyun1/sonore-infer/blob/753953c/docs/design/source-reverb.md).

## In short

**The problem.** One source plays in one room, and the listener hears
only the result. Can the model infer both the source's statistics and
the room's reverberation time (RT60) from that one sound? An earlier
attempt (2017-18) failed, mainly because a random draw in the room's
impulse response was redrawn at every evaluation.

**What was decided.** A source whose log power is a Gaussian process over
frequency bands and time (R1); rooms made by sonore, with the model using
only their expected band energy (R2, R3); a likelihood on band power in
dB (R4); a grid over RT60 and the source's settings, the source's
spectrogram integrated out at each point (R5); new PyTorch modules (R6);
two experiments, recovery and atypical rooms, with listeners optional
(R7); and an RT60 prior fitted to a published survey of real rooms (R8).

**What came of it.** On [R01](../../results/R01-source-and-room.md), the
model recovers RT60 within 3%, but its 90% intervals cover the true value
only 66% of the time, so it is overconfident. The posterior turned out
far narrower than the planned grid, so the grid is refined around the
peak, a departure from R5. On [R02](../../results/R02-atypical-rooms.md),
rooms that do not decay exponentially bias the model's RT60 the same way
as the standard acoustic measure (Schroeder T20 × 3), and time-reversed
rooms do not fit. Listeners were not compared.

## Terms

- **RT60**: the time a room's reverberation takes to decay by 60 dB.
- **Impulse response (IR)**: the sound a room returns from a click; a
  sound in the room is the source convolved with it.
- **Spectrotemporal source**: a noise whose log power on a grid of ERB
  bands by time windows is a Gaussian process, after McDermott,
  Wrobleski & Oxenham (2011).
- **Expected band power**: the band power averaged over the random
  carrier noise of the source and of the IR, so the model predicts no
  random draw.
- **DRR**: the direct-to-reverberant ratio, the level of the direct sound
  relative to the reverberation, in dB.
- **Laplace** (integrating out): approximating an integral over latents
  by a Gaussian at their most probable values
  ([methods.md §5](../methods.md#5-the-source-and-room-model)).
- **T20 × 3**: the standard estimate of RT60 from an IR: the decay time
  from −5 to −25 dB, times 3.
- **S1 to S5** (§2): points settled with Cho before this design, not
  decisions of online-speed.md.

**How numbers are marked.**

- **[probe N]**: measured by one of the four scratch probe scripts behind the
  evaluation (project files, `source-reverb/probes/`). These are single-seed
  numpy scripts and are not library code. Each one will be redone as a
  `tools/` script before anything rests on it.
- **[MWO]**: McDermott, Wrobleski & Oxenham (2011), *PNAS* 108, 1188-1193,
  Methods and SI Methods.
- **[handoff]**: HANDOFF-source-reverb.md, measured there on 2026-10-10.
- **[code]**: read in the archive's `sri/sigtools.py` or sonore 0.5.0.
- **[estimate]**: my estimate, with its basis next to it.

## Decisions at a glance

What Cho accepted on 2026-10-10. The options and reasons are in §4, and the
answers in §7.

| Decision | Accepted | What came of it |
|---|---|---|
| R1. Source model | McDermott, Wrobleski & Oxenham's spectrotemporal source (log power a Gaussian process on an ERB band by time-window grid); natural sounds later, as an out-of-model test | `spectrotemporal.py`, checked against sonore's `gaussian_spectrogram`; natural sounds not tried |
| R2. Room model | `sonore.synth_ir` for observations; core reimplements only its expected band energy | `room.py` |
| R3. Forward model | Expected band power: the source's band power convolved with the room's expected band energy | As accepted |
| R4. Likelihood | Block band power in dB, a new class; σ from the measured model-to-render residual, the floor a parameter | `blockpower.py` |
| R5. Inference | A grid over the source's hyperparameters and RT60, the source integrated out by Laplace at each point | The posterior was far narrower than the grid, so the grid is refined around the peak and the source settings integrated in closed form plus Laplace (a departure) |
| R6. Placement | PyTorch; new modules `spectrotemporal.py`, `room.py`, `blockpower.py`; milestone (b)'s modules reused unchanged | As accepted, with `sourceroom.py` for inference |
| R7. Experiments | (a) recovery over seeds, RT60s and source settings; (b) atypical rooms; (c) listeners, optional | (a) R01: RT60 within 3%, overconfident; (b) R02; (c) not done |
| R8. Priors | A gamma RT60 prior fitted to the survey's IRs; the survey files are not redistributed | Gamma, shape 1.97, scale 0.220 s (median 0.362 s), fitted on Cho's PC |

---

## 1. Problem and scope

One source plays in one room, and the observer hears only the result. The
model infers the source's spectrotemporal statistics and the room's RT60 from
that one sound. The work has two experiments. (a) Recover the parameters
from sounds the model could have made. (b) Infer with an exponential-room
model from rooms that are not exponential, and measure how RT60 is biased.
A comparison with Traer & McDermott's (2016) listeners is optional, and if
done it is labeled a comparison, not a validation.

Out of scope: several sources, binaural cues, real recordings as observations
(except as an optional later test), and amortized inference.

## 2. Already settled with Cho (2026-10-10)

| # | Question | Answer |
|---|---|---|
| S1 | Direct sound | Included at a typical DRR. Tail only is a later control. |
| S2 | Source timing | 400 ms source ending inside the recording, onset and offset known to the model. A sound with no offset is a later experiment. |
| S3 | Source generator | Write the corrected generator here, with a test. Add a parity test against sonore's version when it lands, then switch. **Update 2026-10-10:** sonore now has it as `so.gaussian_spectrogram` (main at a1cd2b2, not yet on PyPI), so observations use sonore directly and core keeps only the prior (R1). |
| S4 | RT60 prior data | Traer & McDermott's published 271-IR survey, which can be checked, not the archive's 469 values of unknown origin. |
| S5 | Source variance | The 2017 value of 0.5 had no source. Make it a prior range. |

## 3. What the 2018 failure becomes

The handoff's lesson was to freeze or average out every random draw, render
the observations with the model, and check the likelihood surface before
sampling. Here is how each draw is handled:

| Random draw | 2018 | This design |
|---|---|---|
| Source carrier noise | frozen file | averaged out: the model predicts expected band power (R3) |
| Source log-power grid | frozen standard-normal draw | **inferred**: latent with a Gaussian-process prior (R1) |
| IR noise | redrawn on every call (the main failure [handoff]) | averaged out: expected band energy envelope (R3) |
| Observation | made with unrecorded settings | rendered as waveforms by the generator and `sonore.synth_ir`, with every setting saved |

The observations are full waveform renders, and the inference model predicts
expected power. So experiment (a) includes the real gap between the two
(3.4 dB sd residual [probe 3]) instead of hiding it.

## 4. Decisions for Cho

### R1. Source model

Cho asked whether we need this stimulus model at all. The source model is
both the stimulus generator and the observer's prior, the thing that stops
the inferred source from absorbing the reverb [probe 4]. Experiment (a)
needs sounds drawn from that prior.

**Options.**
- **(A) MWO-style spectrotemporal source.** The log power on an ERB-band by
  time-window grid is a Gaussian process with separable exponential
  correlations, imposed on white noise. For: the source has statistics worth
  inferring, the prior is Gaussian in log power so evidence is computable,
  and it is the 2017 design. Against: the sounds are synthetic.
- **(B) Fixed-spectrum noise burst.** For: simplest. Against: no source
  statistics are left to infer, so it answers only the room half of the
  question.
- **(C) Natural sounds (speech, impacts).** For: realistic and close to
  Traer & McDermott. Against: no prior fits them exactly, so they cannot be
  the in-model check.

**Recommendation: (A) now, and (C) later as an out-of-model test.**

Observations are made with sonore's `gaussian_spectrogram`, which landed on
2026-10-10, put on a Gaussian-noise carrier with `Envelopes.to_sound`. Core
does not import sonore (design-v1 D2), so it implements only the matching
prior: a Gaussian process on the log-amplitude grid with the same separable
covariance. A test checks that covariance against sonore's draws.

I checked sonore's version [sonore_gs_check, 2026-10-10]:
- Over 2000 draws, the field has variance 0.998. Its lag-1 correlations are
  0.926 across bands (target 0.928) and 0.935 across windows (target
  0.937). sonore builds the exact covariance with a recursion, so neither
  2017 bug can occur.
- Over 5 rendered 400 ms sounds, the sound's own cell levels correlate
  0.935 to 0.968 with the drawn ones. The 2017 code scored 0.72 [handoff].

Settings, taken from sonore's defaults, which follow the paper:
- 39 half-cosine ERB filters from 20 Hz to 4 kHz, 0.656 ERB apart.
- 20 ms raised-cosine windows at 50% overlap, so the grid step is 10 ms.
- Correlation lengths of 8.78 ERB and 154 ms. These are MWO's 0.075 per
  filter and 0.065 per window.
- A flat mean spectrum.
- Raising the upper limit to 8 kHz, to see more of the room's frequency
  profile, is a one-argument change. I recommend the paper's 4 kHz first.

Hyperparameters to infer:
- The two correlation lengths, each log-uniform over a factor of 10 around
  its default, as in 2017.
- The sd, log-uniform from 3 to 30 dB [estimate]. sonore's default is
  14.1 dB, which is the 2017 variance of 0.5 read as log10 amplitude. That
  value was arbitrary (S5), so it serves only as the default for (a).

My probes assumed 7 dB and were rougher across bands than MWO. Before the
grid runs, probe 4 is redone at sonore's defaults.

### R2. Room model

**Options.** (A) `sonore.synth_ir` with the direct impulse and a DRR. (B) Its
own room model in core.

**Recommendation: (A) for observations, and a core reimplementation of only
its expected band energy for the model.** Per design-v1 D2, core never imports
sonore, so R3 implements the Traer & McDermott band RT60 and onset-level
regressions in torch and tests them against `sonore.band_rt60s` and averaged
`synth_ir` renders.

- Latent: broadband (median) RT60.
- DRR: fixed and known in (a), at a typical value. Inferring it is a later
  variant. **The typical value comes from the 271-IR survey** (S1, S4),
  measured at 1.5 m source distance as reported by the survey page (search
  result, not yet read in full).
- Frequency profile: ecological in the model. The atypical profiles appear
  only in observations, for (b).

### R3. Forward model for inference

**Options.**
- **(A) Expected band power.** In band b, E[y_b(t)²] = (s_b² ∗ e_b)(t),
  where s_b is the source's band power and e_b is the room's expected band
  energy, including the direct impulse.
- **(B) Waveform render with frozen noise**, as in BASS and 2018.
- **(C) Waveform render with the noise as latents.**

**Recommendation: (A).** It averages out both noises at about the cost of
frozen noise, and it is smooth in RT60. Measured against waveform renders, it
leaves −1.1 dB mean and 3.4 dB sd, and each IR draw's RT60 peak falls at 0.38
to 0.40 s for a true 0.40 s [probe 3]. The −1.1 dB is the expected offset of
the log of a chi-square variable. It will be corrected analytically, and the
correction checked against renders. One thing is not yet measured: probe 3
used the source's actual waveform power, so the residual from the carrier
noise inside each window still has to be measured. It is the first test in
§5.

### R4. Representation and likelihood

**Options.** (A) Block band power in dB: the same cosine ERB bands, 10 ms
blocks, linear in power before the log, so R3 applies exactly. (B) The
existing `Cochleagram` or `FFTCochleagram`. These are envelope magnitudes
with their own smoothing, so R3 would only approximate them.

**Recommendation: (A), as a new class, tested against sonore's `Filterbank`.**
The Gaussian noise in dB has sigma set from the measured model-to-render
residual (3.4 dB [probe 3]) rather than a round number. The floor is a
parameter, applied to both observation and prediction, as BASS does. Two
things follow from this:

- The residuals are correlated across cells, so evidence gaps are
  overconfident [evaluation §2]. Results report posteriors at two sigmas
  (the measured sigma and twice it), so readers can see how much depends on
  that choice.
- (b) depends on the floor: a linear decay matched at the end reads 2.3 to
  4.3 times the true RT60 as the floor goes from 60 to 10 dB [probe 2]. So
  (b) is reported at floors of 20, 40 and 60 dB. 20 dB is BASS's floor.

### R5. Inference

**Options.** (A) A grid over the hyperparameters and RT60, with the source
grid integrated out by Laplace at each point. (B) Joint MAP over everything.
(C) MCMC, SMC or SVI over everything.

**Recommendation: (A).** Joint MAP is ruled out: without an offset it prefers
a dry room by 102 nats while the evidence does not [probe 4, case B]. With an
offset, the evidence is sharp in RT60 (130 nats lower at 0.35 s and 81 lower
at 0.45 s) whatever source tcorr is used [probe 4, case A].

The grid is RT60 (15 points, log-spaced from 0.1 to 2 s) times a, b and s
(5 points each), 1,875 points. Each point needs one L-BFGS fit of 1,200 grid
latents and a log-determinant. 27 fits took 45 s on a 4-core container
[probe 4], so the full grid takes about 1 h [estimate]. The existing
`evidence.log_evidence` (PR #8) is reused unchanged, and its importance
sampling checks each Laplace estimate (ESS reported). A sampler is added only
if the grid shows multimodality. Before any fit, likelihood slices through
the truth are plotted, as the handoff asks.

**Update (step 5, 2026-10-11).** The fixed grid was replaced, for two
measured reasons. (1) `log_evidence`'s autograd Hessian takes 58 s for the
1,599 levels, so the Hessian is now exact and analytic (under 1 s; a test
checks it against autograd and the Laplace value against `log_evidence`).
(2) On one sound at 0.4 s the posterior sd is about 0.015 in log RT60,
0.12 in log sd and 0.2 in log correlation length, against 0.21 between
this grid's RT60s and 0.58 between its hyperparameter points, so the grid
would put all the mass on one point. Now a, b and s are integrated at each
RT60 by a second-order expansion of the likelihood in the levels (a
closed-form Gaussian integral for any a, b, s) and Laplace in log
coordinates, and RT60 starts on the 15 points and is refined around the
posterior's bulk (`sonore_infer.sourceroom`). About 5 minutes per
sound per sigma on 2 cores.

### R6. Framework and placement

PyTorch, per design-v1 D1. The numpy probes are ported, not reused. New
modules go under `src/sonore_infer/`: `spectrotemporal.py` (R1 source
prior), `room.py` (R2/R3 expected energy) and `blockpower.py` (R4). Tools go
in `tools/`. The milestone (b) modules (`scene.py`, `cochleagram.py`,
`evidence.py`) are reused without edits, so the two lines of work do not
collide.

### R7. Experiments

- **(a) Recovery.** 10 seeds × RT60 in {0.2, 0.4, 0.8} s × three settings of
  (a, b, s): the defaults and two corners. Success: the truth falls in the
  90% posterior interval in about 90% of runs, for each parameter. The width
  of each interval is reported; wide intervals for a and b are an expected
  finding [probe 4: a factor of 2 in b changes evidence by 4-5 nats].
- **(b) Atypical rooms.** Exponential, ecological model against observations
  with each atypical decay shape (time_reversed, linear_matched_start,
  linear_matched_end) and profile (inverted, exaggerated, reduced). Reported:
  the posterior median RT60 divided by the true RT60, at three floors, next
  to `measure_rt60`'s Schroeder T20×3 reading of the same IR as a reference
  [probe 2: 1.79 for linear_matched_end]. For time_reversed, an exponential
  model's RT60 has no clear meaning, so it is reported as a model-fit
  failure (evidence relative to exponential rooms), not as a bias.
- **(c) Optional.** Comparison with Traer & McDermott's listeners.

### R8. Priors and the survey data

**RT60:** gamma (changed from lognormal 2026-10-10: on the survey it fits
better by 18 AIC; see §5 step 4), fitted to the RT60s that core's own `measure_rt60`
equivalent measures from the 271 survey IRs (S4). A lognormal beat an
exponential by 258 AIC on the archive's 469 values [probe 1]; the fit is
redone on the survey. **The survey files are not redistributed.** A `tools/`
script downloads them, and only the two fitted numbers go in the code, with
a citation.

Two things are open:
- The license of the original files is unchecked. A mirror says CC BY 4.0,
  but that was not read on the MIT page.
- The MIT site is blocked from this container by its network policy, so the
  download has to happen on Cho's machine (§6).

## 5. Order of work after acceptance

1. Pin sonore at a commit that has `gaussian_spectrogram` (§7). Write core's
   matching prior (R1), with a covariance parity test, and redo probe 4 at
   sonore's defaults.
2. Expected-energy model (R2/R3) with tests against `band_rt60s` and
   averaged renders; measure the room's residual and log bias. *(Update:
   the source's carrier-noise residual moves to step 3, where the source's
   expected band power is modeled.)*
3. Block-power likelihood (R4) with the source's expected band power;
   carrier-noise residual and log-bias correction; likelihood slices at the
   truth. *(Done: bias -1.3 dB and sigma 3.6 dB pooled at RT60 0.4 s, DRR
   10 dB, larger in low bands; step 2's room gain is corrected to a
   block-to-block transfer. At a 20 dB floor one sound barely constrains
   RT60, which matters for (b)'s 20 dB floor.)*
4. Survey download and RT60 prior fit (R8). *(Done on 270 survey IRs: a
   gamma, shape 1.97 and scale 0.220 s (median 0.362 s), beat the lognormal
   (median 0.329 s, sigma 0.80) by 18 AIC, so the prior is gamma (Cho chose
   it 2026-10-10); 11% of spaces are below 0.1 s. Median DRR 9.9 dB, which confirms
   R2's typical 10 dB.)*
5. Laplace grid (R5); experiment (a). *(Done, with R5 changed: see the
   update there. 90 sounds (10 seeds x RT60 0.2/0.4/0.8 s x three source
   settings), floor 60 dB. RT60 posterior medians are within 3% of the
   truth (median over each setting), with 90% intervals 2-8% wide at the
   measured sigma, but the truth falls inside only 66% of them; at twice
   the sigma, 90%. Correlation lengths and sd are covered 74-86%, except
   the time correlation at twice the sigma (56%), which reads 1.7-1.8 times
   long. The large-sd corner's sd reads 0.8-0.95 times the truth. Two of
   the 180 inferences had a degenerate interval and are left out.
   Importance sampling cannot check Laplace at 1,599 dimensions (median
   ESS 1.9 of 128). Results: `source-reverb/results/recovery_summary.txt`.)*
6. Experiment (b). *(Done: the default source in each atypical room and
   the normal one, 5 seeds x RT60 0.4/0.8 s, floors 60/40/20 dB, sigma
   3.6 dB. Posterior median RT60 / true, median over seeds, at floors 60
   and 40 (T20 x 3 of the same IR in brackets): control 0.95-1.04
   (1.03-1.11); exaggerated 1.02-1.07 (1.05-1.12); reduced 0.87-1.08
   (1.04-1.07); linear_matched_end 1.7-2.6 (1.8); linear_matched_start
   0.43-0.60 (0.37-0.39); inverted 0.35-0.41 (0.35-0.47); time_reversed
   2.5-2.9, or 0.13 at 0.8 s and floor 40 (0.14), with a log marginal
   likelihood 2,100-34,000 nats below the control's, a model-fit failure.
   The other conditions' marginal likelihoods differ from the control's
   by -1,750 to +370 nats, but those are different sounds, so this is not
   a model comparison. At a 20 dB floor one sound leaves about 70 cells
   audible and the posterior stays near the prior (median 0.39 s whatever
   the room); 4 of its 70 fits failed and are left out. Results:
   `source-reverb/results/atypical_rooms_summary.txt`.)*

Each step is one PR and one row in the step record.

## 6. What Cho needs to do

1. Accept, or change, R1 to R8.
2. When step 4 arrives, run the survey download on your machine. This
   container cannot reach mcdermottlab.mit.edu.

## 7. Decisions as accepted (2026-10-10)

Cho accepted R1 to R8 as recommended. There is no plan yet for a sonore
0.6.0 release, so the `stimuli` and `dev` extras pin sonore to its main
branch at commit a1cd2b2 (`sonore @ git+https://github.com/choyun1/sonore@a1cd2b2...`,
full hash in `pyproject.toml`). This needs hatchling's
`allow-direct-references`. Core still never imports sonore. The pin moves
to a PyPI version when one with `gaussian_spectrogram` exists.

**Update 2026-10-11:** sonore 0.6.0 is on PyPI with `gaussian_spectrogram`,
so the extras now pin `sonore==0.6.0` and `allow-direct-references` is gone.
Between commit a1cd2b2 and 0.6.0 sonore only added linear prediction and
formant tracks (`sonore.views.lpc`, plotting for them) and bumped its version
string; nothing this package uses changed.

## References

- McDermott, J. H., Wrobleski, D., & Oxenham, A. J. (2011). Recovering
  sound sources from embedded repetition. *PNAS* 108(3), 1188-1193.
- Traer, J., & McDermott, J. H. (2016). Statistics of natural reverberation
  enable perceptual separation of sound and space. *PNAS* 113(48),
  E7856-E7865. doi:10.1073/pnas.1612524113. Survey:
  https://mcdermottlab.mit.edu/Reverb/IR_Survey.html
- Evaluation, 2026-10-10 (project files: `source-reverb/evaluation.md`).

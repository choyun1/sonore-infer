# %% [markdown]
# # Shepard pairs: up or down
#
# <!-- nav: Shepard pairs -->
#
# > **Under review.** This is a working record, not reviewed
# > results. The work was done with AI assistance (Claude) and has not yet been
# > checked carefully. Numbers, methods, and interpretations may change.
#
# This page asks whether the model hears the second of two Shepard tones as
# higher or lower than the first. Shepard's (1964) listeners mostly hear the
# shorter way round the circle of 12 steps,
# with the most disagreement at half an octave (6 steps). This page holds
# the pair experiments, all with the sparse-spectrum and 30 Hz-floor options
# of [P05](shepard-one-tone.md#p05): [P03](#p03) runs all 90 pairs of tones
# 1 to 10, [P08](#p08) lets the first tone be heard an octave lower or
# higher, [P09](#p09) puts a listener-noise readout on the model and adds a
# hearing threshold and spectral dominance, [P11](#p11) tries noise on the
# heard interval for Shepard's Group III, and [P12](#p12) repeats P09's last
# runs on three seeds. Each keeps its ID as a section, and its old page now
# points here. P12 is [reference test 6](README.md#reference-tests). How
# every experiment is set up is in
# [how the experiments work](README.md#how-the-experiments-work).
#
# Every table and figure that this page computes has the code that made it
# folded under it (**Code**), and the whole page is also a notebook,
# [notebooks/shepard-pairs.ipynb](https://github.com/choyun1/sonore-infer/blob/main/notebooks/shepard-pairs.ipynb)
# ([open in Colab](https://colab.research.google.com/github/choyun1/sonore-infer/blob/main/notebooks/shepard-pairs.ipynb)),
# to rerun or change. The tables of P03 to P11 and of the November P12 run
# are older runs written out by hand.

# %% [setup]
# On Colab (or anywhere without the package), clone the repository, which holds the stored runs
# too, and install it. Locally, `pip install -e ".[dev,notebooks]"` from the repository instead.
import importlib.util
import subprocess
import sys

if importlib.util.find_spec("sonore_infer") is None:
    subprocess.run(["git", "clone", "-q", "https://github.com/choyun1/sonore-infer"], check=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", "sonore-infer[stimuli,notebooks]"], check=True
    )
    print("Installed: restart the runtime (Runtime > Restart session), then run the notebook again.")

# %% [markdown]
# ## In short
#
# - **All 90 pairs (P03).** Every starting tone goes up at 1 and 2 steps and
#   down at 6 to 9, so the f0 trajectory prior acts as a proximity rule. But
#   the crossover is early (P(up) 0.63 at 4 steps and 0.24 at 5, where
#   listeners are at 0.75 and 0.53), and the model is far too sure: P(up) is
#   0 or 1 in 81 of 90 pairs.
# - **The first tone an octave down or up (P08).** With that freedom every
#   starting tone says up at 1 to 4 steps, and P(up) at 5 steps is 0.37
#   against 0.53. P03's dependence on the starting tone at 3 and 4 steps came
#   from its single reading; the overconfidence is unchanged.
# - **Listener noise and the hearing options (P09).** A readout P(up) =
#   λ/2 + (1 − λ) · logistic(β · L), fitted to Shepard's groups, shows that
#   for Group I the model adds nothing over the number of steps: a curve in
#   steps alone fits better by 46 in log likelihood. Group III is mostly
#   guessing (λ about 0.5). A threshold of hearing and spectral dominance
#   bring the model's crossover closer to listeners'.
# - **Noise on the interval (P11).** For Group III, noise of SD 1.95 steps
#   on the heard interval, with no scene model at all, fits best: 8.3 in log
#   likelihood above the model-based fit (11.4 held out), with a dip at 1
#   step and a rise at 9.
# - **Three seeds (P12).** P(up) at 5 steps is 0.40 to 0.43 on every seed,
#   against Shepard's 0.53. For Group I the model is 13 to 26 behind the
#   curve in steps alone, and seed noise is about 3 nats per pair. Rerun on
#   today's default model (no hearing options, dense spectra), P(up) at 5
#   steps is 0.40 again and 62 of 90 pairs are at exactly 0 or 1: as
#   reference test 6, a **miss**.
#
# <a id="p03"></a>
#
# ## P03. Shepard pairs: up or down, all 90 pairs
#
# | Record | |
# | --- | --- |
# | Status | (page first committed 2026-10-25) all 90 ordered pairs, one seed |
# | Compared with | None in Cusimano et al.; listeners in Shepard (1964) Fig. 3 |
# | Code | `src/sonore_infer/stimuli/shepard.py`, `tools/relative_pitch/pair.py` (with `--sparse-spectrum --floor 30`), `tools/relative_pitch/pair_summary.py`, `tools/results_plots.py` |
# | Design | [relative pitch](../docs/design/relative-pitch.md), experiments P03 and P04 and decisions P1 (B), P4, P5 and P8; [relative pitch prior](../docs/design/relative-pitch-prior.md) for the options |
#
# ### Question
#
# Shepard (1964) played every ordered pair of his 10 octave-complex tones and
# asked whether the second was higher or lower. Listeners heard the shorter
# way round the circle of 10 steps: up when the second tone was 1 to 4 steps
# clockwise, down at 6 to 9, and about even at 5 (Fig. 3). Does the model
# hear the same direction, how sure is it, and does its answer depend on the
# starting tone (experiment P04, the half octave by starting tone, which
# Shepard does not report)?
#
# ### Setup
#
# - **Stimuli.** `shepard.pair(i, k)` for every first tone i and second tone
#   k ≠ i: tone i, a 0.125 s gap, tone k, 0.125 s each, with 0.05 s of
#   silence before and after (0.475 s). Shepard's parameters (decision P6 of relative-pitch.md).
#   Tones played twice in a row are not in Shepard's set and are not run.
# - **Hypotheses** (decision P4 of relative-pitch.md, with one reading per pair). Each is one
#   scene whose sources have two events, one per tone:
#   - `harmonic up` and `harmonic down`: one harmonic source starting at the
#     first tone's component between 52 and 104 Hz (the reading
#     [P05](shepard-one-tone.md#p05) found for every tone), whose second
#     event starts at the nearest component of the second tone above (up) or
#     below (down) it.
#   - `whistles up` and `whistles down`: one whistle per component of the
#     first tone at or above 30 dB and 30 Hz, each moving to the nearest
#     component of the second tone above or below it (those whose target is
#     above 30 Hz).
# - **Options.** Sparse harmonic spectra and a 30 Hz floor for f0 and whistle
#   frequency, as on P05. The harmonic source starts with the harmonics the
#   first tone lacks marked absent, the start that won at every tone on P05;
#   it gets no dense start.
# - **Readout** (decisions P1 (B) and P5 of relative-pitch.md). Each hypothesis's direction is read
#   at its fitted mode, from the mean f0 (for whistles, the mean whistle
#   frequency) over the second tone minus that over the first, in ERB number.
#   P(up) is the posterior mass of the hypotheses whose fitted shift is
#   upward: [variational](README.md#variational) importance estimate plus structure prior, the ELBO
#   where [importance sampling](README.md#importance-sampling) fails (40 of 360 fits). No fit's shift changed
#   sign from its start.
#
# Model as P05: FFT cochleagram with BASS's gain, fixed kernels, likelihood SD
# 10 dB; sonore 0.8.0. One [seed](README.md#seed). Cloud CPU (4-core Xeon, 2.1 GHz), 4 fits at
# a time; 360 fits took 398 to 1463 s each, about 17 hours in all, in
# 2-hour chunks. Tone 1's pairs were run with all four hypotheses per file
# (`1-k.txt`), the rest one family per file (`i-k-family.txt`, from pair.py's
# `--only`). Pair 1 to 10 was cut off once and rerun in full; its three
# repeated fits matched to the printed digits.
#
# ### Model
#
# ![P03: the model, with its differences from the default marked](plots/models/P03.svg)
#
# How the model differs from the default (every quantity, its distribution, and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):
#
# - Sparse harmonic spectra (§1.4).
# - The 30 Hz floor, chosen as an option before it became the default.
#
# Everything else is as in the default model.
#
# ### Results
#
# ![P(up) for each pair, and against Shepard's Fig. 3](plots/P03-shepard-pairs.svg)
#
# All values are in `data/P03/summary.txt`, made by
# `python tools/relative_pitch/pair_summary.py --by-steps results/data/P03/[0-9]*.txt`,
# and recomputed from the rows' printed log posteriors (one decimal), so
# they can differ from pair.py's own P(up) lines in the third decimal.
#
# **By steps clockwise**, P(up) averaged over the 10 starting tones, beside
# Shepard's fractions read by eye from his Fig. 3 (pooled over all 90 pairs;
# Group I his 26 most accurate listeners on pure tones, Group III his 14
# least accurate):
#
# | Steps clockwise | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
# | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
# | Model, mean P(up) | 1.00 | 1.00 | 0.77 | 0.63 | 0.24 | 0.00 | 0.00 | 0.00 | 0.00 |
# | Model, lowest to highest | 1–1 | 1–1 | 0.00–1 | 0.00–1 | 0.00–1.00 | 0.00–0.01 | 0–0 | 0–0 | 0–0 |
# | Shepard Group I | 1.00 | 1.00 | 0.89 | 0.75 | 0.53 | 0.25 | 0.09 | 0.02 | 0.02 |
# | Shepard Group III | 0.74 | 0.78 | 0.83 | 0.75 | 0.52 | 0.29 | 0.24 | 0.26 | 0.40 |
#
# **By starting tone**: the largest number of steps clockwise at which the
# model still says up (P(up) above 0.5), and P(up) at the half octave (5
# steps, experiment P04's question):
#
# | First tone | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
# | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
# | Its f0 (Hz) | 77.8 | 83.4 | 89.4 | 95.8 | 102.7 | 55.0 | 59.0 | 63.2 | 67.7 | 72.6 |
# | Up up to (steps) | 3 | 4 | 2 | 2 | 2 | 5 | 5 | 4 | 4 | 4 |
# | P(up) at 5 steps | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.96 | 1.00 | 0.06 | 0.38 | 0.03 |
#
# Tone 1 ties at 4 steps (0.48) and tone 5 at 3 steps (0.50).
#
# Across all 90 pairs the better whistle hypothesis is 67 to 147 behind the
# best. P(up) is between 0.01 and 0.99 in 9 pairs, all at 3 to 5 steps, where
# up and down are within 3.5 of each other. Effective sample sizes are 1 to 4
# of 128, as on P05, so the importance estimates are rough.
#
# ### What the results show
#
# - **The model hears the shorter way round at small and large steps.** At
#   1 and 2 steps every starting tone goes up, and at 6 to 9 every one goes
#   down, by one harmonic source. So the f0 trajectory prior acts as a
#   proximity rule, as the feasibility note expected.
# - **Its crossover is early on average.** Averaged over starting tones, P(up)
#   is 0.63 at 4 steps and 0.24 at 5, where listeners are at 0.75 and 0.53.
#   On tone 1 alone the reason looked like the ERB scale: the same step in
#   semitones is smaller in ERB number going down, so down is cheaper.
# - **The crossover moves with the starting tone, by up to 3 steps.**
#   *(Not confirmed: with the first tone also allowed an octave lower or
#   higher, every starting tone says up at 3 and 4 steps;
#   see [P08](#p08).)* Tones
#   3 to 5, whose f0 sits near the top of the 52 to 104 Hz band, turn down
#   after 2 steps; tones 6 and 7, near the bottom, still go up at 5. In
#   every pair exactly one of the two harmonic hypotheses keeps the second
#   tone's f0 inside that band, the band P05 found each tone alone is heard
#   in. The model picks that one in 71 of the 89 decided pairs, so leaving
#   the band looks costly and pulls the answer toward the in-band reading;
#   this is inferred from the pattern, not tested.
# - **So the half octave depends on the starting tone** (experiment P04): up
#   from tones 6 and 7, down from tones 1 to 5, 8, and 10, graded (0.38) from
#   tone 9. The design records this as a prediction; Shepard reports no
#   data by starting tone.
# - **It is far too sure.** P(up) is 0 or 1 in 81 of 90 pairs, where even
#   Group I is graded from 3 to 6 steps and Group III never goes beyond 0.83
#   or below 0.24. This is the same overconfidence as for one tone against
#   two on [P07](relative-pitch-options.md#p07). Decision P9 of relative-pitch.md plans to model
#   listener differences as fitted noise per group; nothing here does that
#   yet.
# - **Not like for like.** Only one reading of the first tone is tried (the
#   component in 52 to 104 Hz), though P05 found the reading an octave down
#   only 11 and 15 behind at tones 1 and 2; a hypothesis starting there would compete
#   at the band's edges. The interval latent of decision P1 (D) of relative-pitch.md is not built
#   yet.
# - **Not checked:** other readings, other seeds, the options off, and
#   listener data by starting tone (none read; Shepard pools over tones).
#
# ### Reproduce
#
# Rebuilt on 2026-11-01 from the settings the outputs' headers and this experiment's
# setup record; the commands themselves were not recorded at the time and
# have not been rerun. Tone 1's pairs ran with all hypotheses per file, the rest one
# family per file (`--only harmonic`, `--only whistles`, split by direction
# as `harmonic-up` and `harmonic-down`), four at a time:
#
# ```
# python tools/relative_pitch/pair.py --first 1 --seconds 2 --sparse-spectrum --floor 30 > 1-2.txt
# python tools/relative_pitch/pair.py --first 2 --seconds 3 --sparse-spectrum --floor 30 --only whistles > 2-3-whistles.txt
# # and so on for every first tone 1 to 10 and every other second tone
# python tools/relative_pitch/pair_summary.py --by-steps results/data/P03/[0-9]*.txt > summary.txt
# python tools/results_plots.py
# ```
#
# <a id="p08"></a>
#
# ## P08. Shepard pairs: the first tone heard an octave down or up
#
# | Record | |
# | --- | --- |
# | Status | (page first committed 2026-10-28) first pass, one seed, the 30 pairs 3 to 5 steps apart |
# | Compared with | None in Cusimano et al.; listeners in Shepard (1964) Fig. 3 |
# | Code | `tools/relative_pitch/pair.py` (with `--octave -1` and `--octave 1`, `--sparse-spectrum --floor 30`), `tools/relative_pitch/pair_summary.py` |
# | Design | [relative pitch](../docs/design/relative-pitch.md), experiments P03 and P04, decision P4 (hypotheses: one harmonic source per octave reading) |
#
# ### Question
#
# On [P03](#p03) every harmonic hypothesis started the first
# tone at its component between 52 and 104 Hz, and the point where the model
# switched from up to down moved with the starting tone in step with that
# range. Is that a property of the model, or of starting every fit at one
# reading? Here the first tone may also be heard an octave lower or higher.
#
# ### Setup
#
# As P03, with two more readings for the 30 pairs 3, 4 or 5 steps clockwise,
# where P03's answers were close or varied with the starting tone:
#
# - `harmonic up` and `harmonic down` again, with the first tone's f0 starting
#   at its component an octave below the P03 reading (`--octave -1`, 31.6 to
#   51.3 Hz) or above it (`--octave 1`, 104 to 205 Hz). The second event
#   starts at the second tone's nearest component above or below, as on P03.
# - A start below the 30 Hz floor is left out, since the prior gives it no
#   weight. So the octave-down reading has a `down` hypothesis in only 6 of
#   the 30 pairs (from tones 3 to 5; elsewhere the step down lands below
#   30 Hz), and tones 6 and 7, whose octave-down reading is 27.5 and 29.5 Hz,
#   have none. Adding readings from below can therefore add more up than
#   down; this is an asymmetry of the floor, which Pressnitzer et al. (2001)
#   put at about 30 Hz.
# - P(up) is the posterior mass over all of a pair's hypotheses: P03's four
#   plus these.
#
# 90 fits, one [seed](README.md#seed), cloud CPU, 4 at a time, 404 to 1635 s each; no
# importance estimate failed and no fit's shift changed sign.
#
# ### Model
#
# ![P08: the model, with its differences from the default marked](plots/models/P08.svg)
#
# How the model differs from the default (every quantity, its distribution, and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):
#
# - Sparse harmonic spectra (§1.4).
# - The 30 Hz floor, chosen as an option before it became the default.
#
# Everything else is as in the default model.
#
# ### Results
#
# ![P(up) by steps, one reading or three](plots/P08-by-steps.svg)
#
# ![P(up) by starting tone at 3 to 5 steps](plots/P08-by-starting-tone.svg)
#
# *P(up) with the first tone read only between 52 and 104 Hz (P03) and also an octave down and up (P08; extra readings at 3 to 5 steps only). Drawn by `tools/results_plots.py`.*
#
# From `data/P08/summary.txt`, made by
# `python tools/relative_pitch/pair_summary.py --by-steps results/data/P03/[0-9]*.txt results/data/P08/*.txt`.
# P03 is P(up) with the 52 to 104 Hz reading only (the `p_up_band` column),
# P08 with all readings (`p_up`); "Best" is the best hypothesis overall.
#
# | Steps | First tone | P03 | P08 | Best |
# | --- | --- | --- | --- | --- |
# | 3 | 1 | 1.00 | 1.00 | up 77.8→95.8 |
# | 3 | 2 | 1.00 | 1.00 | up 83.4→102.7 |
# | 3 | 3 | 0.20 | 0.98 | up 44.7→55.0 (octave down) |
# | 3 | 4 | 0.00 | 1.00 | up 47.9→59.0 (octave down) |
# | 3 | 5 | 0.50 | 1.00 | up 51.3→63.2 (octave down) |
# | 3 | 6 to 10 | 1.00 | 1.00 | up, P03's reading |
# | 4 | 1 | 0.48 | 0.75 | up 38.9→51.3 (octave down) |
# | 4 | 2 | 0.85 | 1.00 | up 41.7→55.0 (octave down) |
# | 4 | 3 | 0.00 | 1.00 | up 44.7→59.0 (octave down) |
# | 4 | 4 | 0.00 | 1.00 | up 47.9→63.2 (octave down) |
# | 4 | 5 | 0.00 | 1.00 | up 51.3→67.7 (octave down) |
# | 4 | 6 to 10 | 0.95 to 1.00 | 0.95 to 1.00 | up, P03's reading |
# | 5 | 1, 2, 4 | 0.00 | 0.00 to 0.03 | down, P03's reading |
# | 5 | 3 | 0.00 | 0.23 | down 89.4→63.2 |
# | 5 | 5 | 0.00 | 0.98 | up 51.3→72.6 (octave down) |
# | 5 | 6, 7 | 0.96, 1.00 | 0.96, 1.00 | up, P03's reading |
# | 5 | 8, 9, 10 | 0.06, 0.38, 0.03 | unchanged | down, P03's reading |
#
# The octave-up reading never wins; its better hypothesis is 7 to 137 behind
# the best. The octave-down reading wins for tones 3 to 5 at 3 and 4 steps
# (44.7 to 51.3 Hz), tones 1 and 2 at 4 steps (38.9 and 41.7 Hz) and tone 5
# at 5 steps; every one of those wins is an up step.
#
# By steps clockwise, P(up) averaged over the 10 starting tones (1, 2 and 6 to
# 9 steps as on P03):
#
# | Steps clockwise | 3 | 4 | 5 |
# | --- | --- | --- | --- |
# | P03 (one reading) | 0.77 | 0.63 | 0.24 |
# | P08 (three readings) | 1.00 | 0.97 | 0.37 |
# | Shepard Group I | 0.89 | 0.75 | 0.53 |
# | Shepard Group III | 0.83 | 0.75 | 0.52 |
#
# ### What the results show
#
# - **P03's starting-tone effect at 3 and 4 steps came from the single
#   reading.** With the first tone free to be heard an octave lower, tones 3
#   to 5 go up at 3 and 4 steps like the rest, so every starting tone now says
#   up at 1 to 4 steps (P(up) 0.75 or more). P03's statement that the switch
#   moves by up to 3 steps with the starting tone does not hold.
# - **The half octave still depends on the starting tone**, less than on P03:
#   up from tones 5, 6 and 7, down from 1, 2, 4, 8, and 10, graded from 3
#   (0.23) and 9 (0.38). Tone 5 changed (down to up). This is experiment P04's
#   question; Shepard reports no data by starting tone, so it stays a
#   prediction, and the octave-down reading adds more up than down
#   (setup), so the balance at 5 steps may still lean on the floor.
# - **Against listeners the curve is now too steep the other way:** up with
#   near certainty at 3 and 4 steps, where listeners are at 0.89 and 0.75,
#   then 0.37 at 5 against 0.53. Overconfidence (P(up) 0 or 1 almost
#   everywhere) is unchanged; that is the question of decision P9 in relative-pitch.md.
# - **Not checked:** other readings at 1, 2 and 6 to 9 steps (P03's margins
#   there are large but an octave-down up step was not fitted), other seeds,
#   and a start an octave down for the second tone alone.
#
# ### Reproduce
#
# Rebuilt on 2026-11-01 from the settings the outputs' headers and this experiment's
# setup record; the commands themselves were not recorded at the time and
# have not been rerun. One file per pair, octave, and direction, harmonic hypotheses
# only (`--octave` fits no whistles):
#
# ```
# python tools/relative_pitch/pair.py --first 1 --seconds 4 --octave -1 --sparse-spectrum --floor 30 --only "harmonic up" > 1-4-octave-1-harmonic-up.txt
# python tools/relative_pitch/pair.py --first 1 --seconds 4 --octave 1 --sparse-spectrum --floor 30 --only "harmonic down" > 1-4-octave1-harmonic-down.txt
# # and so on for the 30 pairs 3 to 5 steps apart, both octaves and both directions
# python tools/relative_pitch/pair_summary.py --by-steps results/data/P03/[0-9]*.txt results/data/P08/*.txt > summary.txt
# ```
#
# <a id="p09"></a>
#
# ## P09. Shepard pairs: listener noise against Shepard's groups
#
# | Record | |
# | --- | --- |
# | Status | (page first committed 2026-10-28) first pass, one seed |
# | Compared with | None in Cusimano et al.; listeners in Shepard (1964) Fig. 3 and §IV |
# | Code | `tools/relative_pitch/listener_noise.py`, `tools/relative_pitch/pair.py` (`--sigma 25.4` for the check) |
# | Design | [relative pitch listeners](../docs/design/relative-pitch-listeners.md), decisions P15 to P18 and the guards against overfitting under P16 |
#
# ### Question
#
# On [P03](#p03) and [P08](#p08)
# the model answers up or down with near certainty, while Shepard's listeners
# are graded. If each group's answers are the model's [log odds](README.md#log-odds) passed through
# some noise, how much noise does each group need, does the model then
# describe the groups better than a curve that ignores it, and does the noise
# read as a noisier internal representation (Shepard's larger difference
# limen, §V)?
#
# ### Setup
#
# As the design. For each pair, L is the model's log odds of up against down
# over all its hypotheses (P08's three readings at 3 to 5 steps, P03's four
# hypotheses elsewhere). A group judges up with probability
#
# $$
# P(\text{up}) = \frac{\lambda}{2} + (1 - \lambda)\,\frac{1}{1 + e^{-\beta L}},
# $$
#
# where $\beta$ (decision noise: how strongly the answer follows $L$) and
# $\lambda$ (the lapse rate: the fraction of trials answered at random) are
# fitted per group. The predicted fraction at each number of steps is the
# mean of $P(\text{up})$ over its 10 pairs. β and λ are fitted per group by
# maximum binomial likelihood on a grid, to Fig. 3's fractions read by eye,
# with 260 trials per step for Group I and 140 for Group III [estimate, 26
# or 14 listeners × 10 pairs]. The likelihood values below share these
# counts, so only differences between them mean anything.
#
# The check of decision P18 of relative-pitch-listeners.md refitted six pairs (one at 3, 4, and 6 steps,
# three at 5) with all their hypotheses at the likelihood SD that Group I's β
# implies, 10/√β = 25.4 dB: 38 fits, one [seed](README.md#seed), cloud CPU, 510 to 1435 s
# each; 3 importance estimates failed and their ELBOs stand in.
#
# ### Model
#
# ![P09: the model, with its differences from the default marked](plots/models/P09.svg)
#
# How the model differs from the default (every quantity, its distribution, and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):
#
# - Sparse harmonic spectra (§1.4).
# - The 30 Hz floor, chosen as an option before it became the default.
# - The check of decision P18 of relative-pitch-listeners.md: likelihood SD $\sigma_y$ = 25.4 dB, not 10 dB.
# - The sections from "With a hearing threshold and spectral dominance" on: the threshold floor and dominance (§1.6).
# - A listener-noise readout on top of the model: P(up) = λ/2 + (1 − λ) · logistic(β · L), with β and λ fitted per group; this is a readout, not a change to the model.
#
# Everything else is as in the default model.
#
# ### Results
#
# ![Fitted fractions judged up against Shepard's Groups I and III](plots/P09-shepard-listener-noise.svg)
#
# *Variant A fits (decision noise and lapse per group) from `data/P09/fit.txt`, the same with the threshold and dominance options on all 90 pairs from `data/P09/options/fit_all.txt` (see the last section), and the curve in steps alone. Drawn by `tools/results_plots.py`.*
#
# All from `data/P09/fit.txt`, made by
# `python tools/relative_pitch/listener_noise.py results/data/P03/[0-9]*.txt results/data/P08/[0-9]*.txt --refits results/data/P09/refits/*.txt`.
#
# **Fits.** Fraction judged up at 1 to 9 steps clockwise:
#
# | | β | λ | Log likelihood | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
# | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
# | Group I, Fig. 3 | | | | 1.00 | 1.00 | 0.89 | 0.75 | 0.53 | 0.25 | 0.09 | 0.02 | 0.02 |
# | (A) β and λ | 0.155 | 0.035 | −750.6 | 0.97 | 0.92 | 0.87 | 0.73 | 0.45 | 0.11 | 0.04 | 0.03 | 0.02 |
# | (C) no lapse | 0.126 | 0 | −759.3 | 0.97 | 0.91 | 0.85 | 0.71 | 0.45 | 0.12 | 0.04 | 0.02 | 0.00 |
# | Baseline | | 0 | **−704.6** | 0.99 | 0.97 | 0.92 | 0.77 | 0.51 | 0.24 | 0.09 | 0.03 | 0.01 |
# | Group III, Fig. 3 | | | | 0.74 | 0.78 | 0.83 | 0.75 | 0.52 | 0.29 | 0.24 | 0.26 | 0.40 |
# | (A) β and λ | 0.759 | 0.520 | −742.4 | 0.74 | 0.74 | 0.74 | 0.72 | 0.44 | 0.26 | 0.26 | 0.26 | 0.26 |
# | (C) no lapse | 0.024 | 0 | −792.4 | 0.68 | 0.62 | 0.59 | 0.54 | 0.49 | 0.37 | 0.29 | 0.24 | 0.18 |
# | Baseline | | 0.515 | **−740.1** | 0.74 | 0.74 | 0.74 | 0.73 | 0.52 | 0.27 | 0.26 | 0.26 | 0.26 |
#
# The baseline ignores the model:
# $P(\text{up}) = \lambda/2 + (1 - \lambda) / (1 + e^{-(a - b k)})$, with $k$ the
# number of steps clockwise, three parameters ($a$, $b$, $\lambda$). (B), one β for both groups (0.172) and a λ each (0.045
# and 0.485), has a total log likelihood of −1501.2, against −1493.0 for (A).
#
# **Leave one step out**, summed held-out log likelihood: Group I, model (A)
# −773.1, baseline −708.6; Group III, model (A) −746.8, baseline −756.8.
#
# **Adjacent pairs**, Shepard's first sequence of complex tones (not used in
# the fit): (A) predicts 0.97 to 0.98 for Group I (Shepard: over 0.99) and
# 0.74 for Group III (Shepard: 0.63 to 0.82 per pair).
#
# **P18 check.** If β · L read as a likelihood SD of 25.4 dB, the refits'
# log odds would match β times the 10 dB log odds:
#
# | Pair | Steps | L at 10 dB | β · L | L refitted at 25.4 dB |
# | --- | --- | --- | --- | --- |
# | 1 → 4 | 3 | +17.4 | +2.69 | +8.56 |
# | 2 → 6 | 4 | +5.9 | +0.92 | +7.20 |
# | 1 → 6 | 5 | −9.7 | −1.51 | −0.15 |
# | 6 → 1 | 5 | +3.1 | +0.48 | −4.16 |
# | 9 → 4 | 5 | −0.5 | −0.08 | −0.23 |
# | 3 → 9 | 6 | −36.5 | −5.65 | −4.00 |
#
# ### What the results show
#
# - **For Group I the model adds nothing over the number of steps; it does
#   worse.** A curve in steps alone beats the model-based fit by 46 in log
#   likelihood, and by 64 when each step is predicted from the others. The
#   model's answers change too sharply between 4 and 6 steps (0.45 at 5 and
#   0.11 at 6, against 0.53 and 0.25), and noise on its log odds cannot
#   soften that without also losing the near-perfect answers at 1 and 2
#   steps. This is the guard the design added for this case: a noise
#   parameter would otherwise have hidden it.
# - **Group III is mostly guessing in both fits** (λ about 0.5), and model
#   and baseline are about equal (−742.4 and −740.1; held out, the model is
#   10 better). Neither reproduces Group III's rise to 0.40 at 9 steps; the
#   design said in advance that noise cannot, so it points to something the
#   model lacks, such as hearing the second tone an octave off.
# - **The noise does not read as a likelihood SD.** Refitting at 25.4 dB
#   changes the log odds by amounts unrelated to β · L, up to 8 times larger
#   and in one pair (6 → 1) of the opposite sign. So β is a decision noise,
#   and these results do not support "Group III has a noisier internal
#   representation" in the model's own terms; at 25.4 dB the priors, which β
#   does not scale, carry more of the answer.
# - **The groups differ mostly in guessing.** One shared β costs 8.2 in log
#   likelihood for one parameter fewer, and Group III's β is poorly
#   determined once its λ is 0.5.
# - **Not checked:** other seeds; the refits at other SDs; fitting the
#   likelihood SD per group directly (decision P15 (B) of relative-pitch-listeners.md), which the result of the
#   P18 check makes the relevant next step if a perceptual-noise account is
#   wanted.
#
# ### Why the crossover is too sharp
#
# Measured with `tools/relative_pitch/decompose.py` (outputs in
# `results/data/P09/decompose/`; one seed, the harmonic hypotheses of P03
# from the 52 to 104 Hz reading, refitted to their modes with P03's settings,
# which give the same log joint at the mode as P03, for example −9758.2 for
# 1 → 3 up). Each mode's log joint is split into the likelihood of each
# tone and the four prior terms. "Everything else" is P03's [ELBO](README.md#variational) difference
# minus the likelihood difference at the mode: the priors and the Occam
# factor together. Up minus down:
#
# | Pair | Steps | P03 log odds (ELBO) | Likelihood, tone 1 | Likelihood, tone 2 | of which channels below 60 Hz | Everything else |
# |---|---|---|---|---|---|---|
# | 1 → 3 | 2 | +22.8 | +7.5 | +3.9 | −0.7 | +11.4 |
# | 1 → 5 | 4 | +3.3 | +1.7 | −9.3 | −10.9 | +10.9 |
# | 1 → 6 | 5 | −10.4 | +0.4 | −20.2 | −18.5 | +9.4 |
# | 1 → 7 | 6 | −25.0 | −3.1 | −26.2 | −21.6 | +4.3 |
# | 1 → 9 | 8 | −53.6 | −8.1 | −48.5 | −30.5 | +3.0 |
# | 6 → 10 | 4 | +13.3 | +1.7 | +0.6 | −0.3 | +11.0 |
# | 6 → 1 | 5 | +1.3 | −1.5 | −2.9 | −1.8 | +5.7 |
# | 6 → 2 | 6 | −5.7 | −5.3 | −6.6 | −4.1 | +6.2 |
#
# - **The fit to the sound carries the change with steps; the priors do
#   not.** "Everything else" is a steady 3 to 11 in favor of up. From tone
#   1 the likelihood goes from +11.4 at 2 steps to −56.6 at 8.
# - **Most of it is the second tone's lowest channels (20 to 51 Hz).** From
#   tone 1 the up hypothesis's second f0 is 103 to 135 Hz at 4 to 8 steps,
#   so it predicts those channels at or near the cochleagram's 20 dB floor,
#   while they read 25 to 28 dB (means over the second half of the sound).
#   The down hypothesis, with its second f0 at 51 to 68 Hz, covers them. The
#   shortfall grows as the up f0 rises, so the log odds fall steeply with
#   steps.
# - **From tone 6 the effect is much smaller** (−0.3 to −4.1 below 60 Hz),
#   because the up f0 is only 73 to 83 Hz and still spills into those
#   channels. This is the starting-tone dependence P03 and P08 found.
#
# So, inferred from these 8 pairs: the model's up or down answer is
# largely decided by which hypothesis accounts for faint energy in the
# lowest cochleagram channels, not by comparing pitch distances one way and
# the other way round. That energy rises steeply in cost as the up f0 moves
# away from it, which makes the crossover sharp. Whether listeners hear that
# energy at all is not checked: the cochleagram's levels are not calibrated
# to dB SPL here and it has no absolute-threshold or middle-ear weighting.
# Not checked either: other seeds, the octave readings of P08, and pairs
# from other starting tones.
#
# ### With a hearing threshold and spectral dominance (design P19 to P21)
#
# Design [relative-pitch-dominance.md](../docs/design/relative-pitch-dominance.md),
# accepted 2026-10-28: `--threshold-floor` floors each cochleagram channel
# at the threshold of hearing (Terhardt et al. 1982, Eq. 8; 73 dB at
# 20 Hz, 39 at 35 Hz and 25 at 51 Hz in the cochleagram's units, the flat
# 20 dB from 67 Hz up), and `--dominance` gives each channel the likelihood
# SD 10 dB / √w with Terhardt's dominance weight w (1 at 700 Hz, 0.27 at
# 51 Hz). Same 8 pairs and settings as above, one seed.
#
# Up minus down, likelihood at the mode [measured, `decompose.py`, outputs
# in `results/data/P09/options/{threshold,dominance,both}/`], and the log
# odds of the harmonic hypotheses by the ELBO with both options [measured,
# `pair.py --only harmonic --threshold-floor --dominance`, outputs in
# `results/data/P09/options/evidence/`]:
#
# | Pair | Steps | Likelihood, neither | threshold | dominance | both | Log odds, neither (P03) | Log odds, both |
# |---|---|---|---|---|---|---|---|
# | 1 → 3 | 2 | +11.4 | +11.4 | +8.3 | +7.9 | +22.8 | +19.9 |
# | 1 → 5 | 4 | −7.6 | +1.9 | +0.8 | +2.1 | +3.3 | +10.3 |
# | 1 → 6 | 5 | −19.8 | −5.2 | −4.0 | −1.7 | −10.4 | +7.6 |
# | 1 → 7 | 6 | −29.3 | −13.3 | −8.6 | −5.6 | −25.0 | −1.0 |
# | 1 → 9 | 8 | −56.6 | −32.0 | −19.9 | −15.0 | −53.6 | −10.6 |
# | 6 → 10 | 4 | +2.3 | +3.4 | +2.2 | +2.4 | +13.3 | +13.0 |
# | 6 → 1 | 5 | −4.4 | −1.1 | −1.0 | −0.5 | +1.3 | +5.2 |
# | 6 → 2 | 6 | −11.9 | −4.8 | −4.2 | −2.9 | −5.7 | −3.0 |
#
# - **Each option alone removes about half of the fall with steps from
#   tone 1, and both together about three quarters** (likelihood at 8 steps
#   −56.6, −32.0, −19.9, −15.0). The lowest channels' share goes from −39.5
#   to −5.1 with both. Part of the dominance option's effect is not specific
#   to the low channels: it raises the SD everywhere except near 700 Hz, so
#   the channels above 60 Hz also count less (their share at 8 steps goes
#   from −17.1 to −10.1).
# - **With both, the log odds cross zero between 5 and 6 steps from both
#   starting tones** (+7.6 and −1.0 from tone 1, +5.2 and −3.0 from tone 6),
#   where without them they crossed between 4 and 5 from tone 1 and between
#   5 and 6 from tone 6. Shepard's listeners cross at about 5 steps (Group I
#   .53 at 5 steps).
# - **The fall is gentler and more even**: from tone 1, +19.9 at 2 steps to
#   −10.6 at 8, against +22.8 to −53.6 before.
# - At the half octave the model now leans up by 5 to 8 from both tones.
# - **The importance estimates are less clear.** With an effective sample
#   size of 1 to 7 they differ from the ELBO by up to 5.9 in one
#   hypothesis, and their log odds from tone 1 are +24.0, +4.7, +3.4, +1.6,
#   and −13.2 at 2, 4, 5, 6 and 8 steps, so by them the crossover from tone
#   1 is between 6 and 8 steps. P09's fit used the importance estimate where
#   it was finite; the rerun should report both.
# - **Not checked:** the listener fit itself, which needs all 90 pairs
#   (P03 and P08) rerun with the options; other seeds.
#
# ### All 90 pairs with both options, and the listener fit again
#
# Every pair rerun with `--threshold-floor --dominance`, harmonic hypotheses
# only (the whistles were 91 to 147 behind on P03), from all three readings
# of the first tone (the 52 to 104 Hz reading and an octave either side, as
# P08 did for 3 to 5 steps): 510 fits, one seed [measured, `pair.py`,
# outputs in `results/data/P09/options/all/`; fit by `listener_noise.py`,
# output in `results/data/P09/options/fit_all.txt`]. A first fit with the
# extra readings at 3 to 5 steps only, as decision P17 of relative-pitch-listeners.md had it, made the
# predicted fraction rise from 0.40 at 5 steps to 0.46 at 6, because at 5
# steps the extra readings turned 5 of the 10 pairs from up to down and at
# 6 steps there were none (`fit_all_p17.txt`); so all steps now have them.
# Whistles are left out here, unlike above.
#
# | | Before (above) | Both options, all readings | Baseline in steps |
# |---|---|---|---|
# | Group I, β | 0.155 | 0.247 | |
# | Group I, λ | 0.035 | 0.010 | |
# | Group I, log likelihood | −750.6 | −716.5 | −704.6 |
# | Group I, held out | −773.1 | −723.8 | −708.6 |
# | Group III, λ | 0.520 | 0.500 | |
# | Group III, log likelihood | −742.4 | −745.1 | −740.1 |
# | Group III, held out | −746.8 | −749.7 | −756.8 |
#
# Fitted fractions at 1 to 9 steps, Group I: 0.99 0.97 0.89 0.69 0.42 0.21
# 0.06 0.02 0.01, against Shepard's 1.00 1.00 .89 .75 .53 .25 .09 .02 .02.
#
# - **The options close most of Group I's gap.** The model-based fit gains
#   34 in log likelihood and 49 held out, and is now 12 (15 held out) behind
#   the curve in steps alone, from 46 (64). The log odds now fall evenly
#   with steps, from about +20 at 1 step to about −24 at 9.
# - **What is left is a crossover slightly early**: 0.42 at 5 steps
#   against 0.53, and 0.69 at 4 against 0.75. At 5 steps the log odds range
#   from −8.0 to +5.1 and 7 of the 10 pairs lean down.
# - **Group III is unchanged**: still mostly guessing (λ 0.50), and its rise
#   to 0.40 at 9 steps is still missed. The octave readings did not produce
#   it: every pair 9 steps apart is down by 17.7 or more. Group III's β is
#   at the grid's upper bound of 1, so it is not determined.
# - **Not checked:** other seeds; the importance estimates (the log odds
#   above use them where finite, as before, with effective sample sizes of
#   a few); whether the options should become defaults (decision P13 of relative-pitch-prior.md); the
#   options' effect on the other experiments.
#
# ### Reproduce
#
# Rebuilt on 2026-11-01 from the settings the outputs' headers and this experiment's
# setup record; the commands themselves were not recorded at the time and
# have not been rerun. Pair fits one per file, as on [P03](#p03) and
# [P08](#p08); the 8 pairs are 1 to 3, 5, 6, 7
# and 9, and 6 to 1, 2 and 10.
#
# ```
# # listener fit (data/P09/fit.txt), and the refits at 25.4 dB on 6 pairs
# python tools/relative_pitch/pair.py --first 1 --seconds 4 --sigma 25.4 --sparse-spectrum --floor 30 \
#     --only "harmonic up" > 1-4-sigma25.4-octave0-harmonic-up.txt
# python tools/relative_pitch/listener_noise.py results/data/P03/[0-9]*.txt results/data/P08/[0-9]*.txt \
#     --refits results/data/P09/refits/*.txt > fit.txt
# # why the crossover is too sharp (data/P09/decompose/; options/threshold, dominance, both)
# python tools/relative_pitch/decompose.py --first 1 --seconds 3 --only up --sparse-spectrum --floor 30 > 1-3-up.txt
# python tools/relative_pitch/decompose.py --first 1 --seconds 3 --only up --sparse-spectrum --floor 30 \
#     --threshold-floor --dominance > 1-3-up.txt     # options/both; one option alone for threshold/ and dominance/
# # evidence with both options (options/evidence/), then all 90 pairs from three readings (options/all/)
# python tools/relative_pitch/pair.py --first 1 --seconds 3 --sparse-spectrum --floor 30 --only harmonic --threshold-floor --dominance
# python tools/relative_pitch/pair.py --first 1 --seconds 3 --octave -1 --sparse-spectrum --floor 30 --only harmonic --threshold-floor --dominance
# python tools/relative_pitch/listener_noise.py results/data/P09/options/all/*.txt > fit_all.txt
# ```
#
# <a id="p11"></a>
#
# ## P11. Shepard pairs: Group III's errors at small steps as noise on the interval
#
# | Record | |
# | --- | --- |
# | Status | (page first committed 2026-11-02) first pass; seed 0 (cloud) above, rechecked on seeds 0 to 2 (PC) and their average below; no new fits of its own |
# | Compared with | None in Cusimano et al.; listeners in Shepard (1964) Fig. 3 and §IV |
# | Code | `tools/relative_pitch/listener_noise.py --interval-noise` |
# | Design | [relative pitch, Group III](../docs/design/relative-pitch-group-iii.md), decisions P24 to P26 |
#
# ### Question
#
# Shepard's Group III (his 14 least accurate listeners on pure tones) judged
# the second tone higher in 0.40 of presentations at 9 steps clockwise,
# against 0.26 at 8 [Shepard Fig. 3, read by eye]. [P09](#p09)
# could not produce this rise, because its noise acts on the model's log
# odds L, and L is most negative at 9 steps. The design reads the rise as
# the down side of a dip at the smallest step in both directions, and
# Shepard does too: about 68% correct at a tenth of an octave and about 80%
# at three tenths [Shepard §IV]. Can noise on the heard interval, put after
# the scene model, describe it, and does the model help?
#
# ### Setup
#
# As the design. A pair $k$ steps clockwise is heard as $k + \varepsilon$
# steps, with $\varepsilon \sim \mathcal{N}(0, s^2)$, wrapped on the circle of
# 10 steps; $s$ is the interval noise, in steps (one step is 1.2 semitones). Two versions,
# both fitted per group by maximum binomial likelihood with P09's trial
# counts (260 per step for Group I, 140 for Group III [estimate, listeners ×
# 10 pairs]), so only differences between log likelihoods mean anything:
#
# - **Interval noise on steps alone** (no model): judged up when the heard
#   interval is under 5 steps clockwise. One parameter, s.
# - **Interval noise on the model**: the heard interval moves each pair
#   along the model's own L against steps from the same starting tone
#   (linear between whole steps; L = 0 at 0 and 10 steps, where the tones
#   are the same, an assumption), then P09's readout,
#   $P(\text{up}) = \lambda/2 + (1 - \lambda) / (1 + e^{-\beta L})$.
#   Three parameters; s = 0 is P09's fit (A).
#
# L is P09's last section: all 90 pairs with the threshold floor and
# dominance options, three readings of the first tone, harmonic hypotheses,
# [seed](README.md#seed) 0. The fits are on grids (s from 0 to 4 steps in 0.05), with leave
# one step out and Shepard's adjacent pairs as in P09.
#
# ### Model
#
# ![P11: the model, with its differences from the default marked](plots/models/P11.svg)
#
# How the model differs from the default (every quantity, its distribution, and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):
#
# - The model's [log odds](README.md#log-odds) L are P09's last section: sparse harmonic spectra, the 30 Hz floor, the threshold floor, and dominance.
# - A readout on top of the model: interval noise of SD s steps, then P09's listener-noise readout; this is a readout, not a change to the model.
#
# Everything else is as in the default model.
#
# ### Results
#
# All from `data/P11/fit.txt`, made by
# `python tools/relative_pitch/listener_noise.py results/data/P09/options/all/*.txt --interval-noise`.
# Its first part repeats P09's `fit_all.txt` exactly.
#
# ![Fitted fractions judged up with interval noise, against Shepard's Groups I and III](plots/P11-group-iii-interval-noise.svg)
#
# Fraction judged up at 1 to 9 steps clockwise:
#
# | | s (steps) | β | λ | Log likelihood | Held out | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
# |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
# | Group III, Fig. 3 | | | | | | 0.74 | 0.78 | 0.83 | 0.75 | 0.52 | 0.29 | 0.24 | 0.26 | 0.40 |
# | Noise and lapse on L (P09) | | 1.00 | 0.500 | −745.1 | −749.7 | 0.75 | 0.75 | 0.75 | 0.65 | 0.44 | 0.30 | 0.25 | 0.25 | 0.25 |
# | Baseline in steps (P09) | | | 0.515 | −740.1 | −756.8 | 0.74 | 0.74 | 0.74 | 0.73 | 0.52 | 0.27 | 0.26 | 0.26 | 0.26 |
# | Interval noise, steps alone | 1.95 | | | **−736.8** | **−738.3** | 0.68 | 0.79 | 0.79 | 0.68 | 0.50 | 0.32 | 0.21 | 0.21 | 0.32 |
# | Interval noise on L | 1.10 | 2.11 | 0.350 | −741.3 | −752.2 | 0.68 | 0.78 | 0.76 | 0.64 | 0.46 | 0.30 | 0.21 | 0.21 | 0.32 |
# | Group I, Fig. 3 | | | | | | 1.00 | 1.00 | 0.89 | 0.75 | 0.53 | 0.25 | 0.09 | 0.02 | 0.02 |
# | Noise and lapse on L (P09) | | 0.247 | 0.010 | −716.5 | −723.8 | 0.99 | 0.97 | 0.89 | 0.69 | 0.42 | 0.21 | 0.06 | 0.02 | 0.01 |
# | Baseline in steps (P09) | | | 0 | **−704.6** | **−708.6** | 0.99 | 0.97 | 0.92 | 0.77 | 0.51 | 0.24 | 0.09 | 0.03 | 0.01 |
# | Interval noise, steps alone | 1.10 | | | −817.5 | −845.8 | 0.82 | 0.96 | 0.96 | 0.82 | 0.50 | 0.18 | 0.04 | 0.04 | 0.18 |
# | Interval noise on L | 0.15 | 0.237 | 0 | −716.4 | −726.7 | 0.99 | 0.97 | 0.89 | 0.69 | 0.42 | 0.21 | 0.06 | 0.02 | 0.01 |
#
# **Adjacent pairs** (Shepard's first sequence of complex tones, not used in
# the fit), predicted fraction as the circle predicts: Group III 0.68 with
# either interval-noise version (P09: 0.75; Shepard 0.63 to 0.82 per pair);
# Group I 0.82 on steps alone and 0.99 on L (Shepard over 0.99).
#
# **Size of the dip.** Accuracy with both directions pooled (k steps
# clockwise and k counterclockwise), Group III: 0.670, 0.760, 0.795 and
# 0.730 at 1 to 4 steps. If every presentation were an independent trial
# (280 per step), 2 and 3 steps are 2.4 and 3.4 standard errors above 1
# step, and the 9-step point is 2.5 above the 8-step point. Presentations
# from one listener are not independent and Fig. 3 is read by eye, so these
# overstate the certainty. Group I has no dip: 0.990, 0.990, 0.900, 0.750.
#
# ### What the results show
#
# - **Noise on the interval describes Group III best, with one parameter
#   and no model.** It beats every P09 fit, by 8.3 in log likelihood over
#   the model-based fit and 11.4 held out, and gives both the dip at 1 step
#   and a rise at 9 (0.32 against Shepard's 0.40). Its SD, 1.95 steps, is
#   0.195 octave, about 2.3 semitones, on the interval between two 1/8 s
#   tones. Its adjacent-pair prediction (0.68) is closer to the middle of
#   Shepard's per-pair range than P09's.
# - **Put on the model's log odds it gains 3.8 but loses held out** (−752.2
#   against P09's −749.7). The noise then carries the model's slightly early
#   crossover (P09) to the neighboring steps, and three parameters on nine
#   points overfit. So for Group III the scene model adds nothing beyond the
#   number of steps; what it lacks is a limit on how finely the interval is
#   heard (its f0 posteriors are far narrower than a tenth of an octave).
# - **Group I is the opposite case.** Noise on the interval alone fits it
#   very badly, because it predicts a dip to 0.82 at 1 step where Group I is
#   at 1.00, and on L the fit chooses almost none (s = 0.15) and gains
#   nothing. Group I's errors sit at the half octave, where the model's are;
#   Group III's are also at the smallest steps, where the model makes none.
# - So, inferred from these fits: the groups differ in kind, not only in
#   amount of noise. This fits Shepard's description of Group III (at a tenth
#   of an octave "they give the 'correct' response on only about 68% of the
#   presentations") and his remark that the term "tone deaf" may apply to
#   an appreciable fraction of the population [Shepard §IV]. The noise sits outside the scene model, as a stage that
#   holds or compares the two pitches; this experiment does not say where in the
#   listener it arises.
# - **The rise is modest [evidence](README.md#evidence).** It is 2.5 standard errors under
#   independence, less in truth, and the fitted curve still falls short at 9
#   steps (0.32 against 0.40). The dip and the rise together are what the
#   fit rests on.
# - **Not checked:** per-trial noise
#   in the sensory representation (decision P25 (B) of relative-pitch-group-iii.md, not run); Group II, which
#   Fig. 3 does not plot; a mixture of guessers and circle-followers within
#   Group III, which needs per-listener data Shepard does not give.
#
# ### On three seeds
#
# [P12](#p12) refitted all of P09's pairs on seeds 0, 1 and
# 2 on Cho's PC (decision P27 of relative-pitch-seeds.md) and averaged them (each hypothesis's
# evidence the log of the mean over seeds of its exponential). Group III,
# from `data/P09/seeds/fit_s0.txt`, `fit_s1.txt`, `fit_s2.txt` and
# `fit_mean.txt` [measured, `listener_noise.py --interval-noise`]:
#
# | Group III | Seed 0 (PC) | Seed 1 | Seed 2 | Seed average | Seed 0 (cloud, above) |
# |---|---|---|---|---|---|
# | Noise and lapse on L (P09), log likelihood | −745.2 | −744.3 | −747.2 | −746.1 | −745.1 |
# | held out | −749.7 | −748.5 | −751.5 | −750.4 | −749.7 |
# | Interval noise on L, log likelihood | −740.9 | −738.7 | −745.1 | −743.7 | −741.3 |
# | held out | −752.3 | −748.5 | −756.0 | −754.3 | −752.2 |
# | s (steps) | 1.05 | 1.05 | 0.70 | 1.20 | 1.10 |
#
# Interval noise on steps alone does not use the model, so it is the same on
# every seed: −736.8, held out −738.3, s = 1.95.
#
# - **The conclusion holds on every seed and on the average.** Interval
#   noise on steps alone is the best description of Group III; on the
#   model's log odds it gains 2 to 6 over P09's fit but is never better held
#   out than steps alone (by 10.2 to 17.7).
# - **β of the fit on L is not determined on the PC runs**: it reaches the
#   top of its grid (10) on all three seeds and the average, against 2.11 on
#   the cloud run. With λ at 0.35 to 0.46 the fit only needs the sign of L,
#   so this does not change the log likelihoods by much, but the β values
#   should not be read.
# - For Group I the fit on L chooses s of 0 to 0.20 on every seed, as on the
#   cloud run.
#
# ### Reproduce
#
# ```
# python tools/relative_pitch/listener_noise.py results/data/P09/options/all/*.txt --interval-noise
# ```
#
# Takes about a minute on one CPU. For the three seeds and their average,
# `results/data/P09/seeds/{s0,s1,s2,mean}/*.txt` in place of
# `results/data/P09/options/all/*.txt` (data from P12).

# %% [markdown]
# <a id="p12"></a>
#
# ## P12. Shepard pairs on three seeds
#
# | Record | |
# | --- | --- |
# | Status | (page first committed 2026-11-03) done, seeds 0 to 2 on Cho's PC. Rerun as the recipe P12 on the default model (2026-12-09 to 2026-12-11) |
# | Compared with | None in Cusimano et al.; listeners in Shepard (1964) Fig. 3 and §IV |
# | Code | `tools/relative_pitch/pair.py --seeds`, `tools/relative_pitch/run_seeds.py`, `tools/relative_pitch/average_seeds.py`, `tools/relative_pitch/listener_noise.py --interval-noise` |
# | Design | [relative pitch, seeds](../docs/design/relative-pitch-seeds.md), decision P27 |
#
# ### Question
#
# Every Shepard page so far is one [seed](README.md#seed). Do [P09](#p09)'s
# listener fit with both hearing options and [P11](#p11)'s
# interval noise hold on other seeds? This experiment is
# [reference test 6](README.md#reference-tests).
#
# Terms, as on P09: P(up) is the probability that the step from the first
# tone to the second is heard as going up; the listener fit passes the
# model's [log odds](README.md#log-odds) $L$ of up over down through decision
# noise and a lapse, P(up) $= \lambda/2 + (1-\lambda)\,\mathrm{logistic}(\beta L)$,
# with $\beta$ (how strongly the answer follows $L$) and $\lambda$ (the
# fraction of trials answered at random) fitted per listener group. Fits are
# compared by their binomial log likelihood of Shepard's counts (higher is
# better; "behind" means lower), in the fit and held out (P09, decision P16 of relative-pitch-listeners.md).
# The **curve in steps alone** is the same readout on the number of steps
# between the tones instead of the model's log odds.
#
# <a id="the-recipe-run"></a>
#
# ### The recipe run (2026-12-09 to 2026-12-11)
#
# The recipe `P12` (design model-library K1) repeats the November run
# (described under [What was run](#what-was-run) below) on today's default
# model, which has dense harmonic spectra and no threshold of hearing or
# spectral dominance: all 90 ordered pairs of tones 1 to 10, the two
# harmonic hypotheses (up and down) from each of the first tone's three
# readings (the component between 52 and 104 Hz and an octave either side),
# each fit run to convergence (up to 15000 steps), then scored with 2000
# variational steps and 128 importance samples at seeds 0, 1 and 2. The
# full run took about two days on Cho's PC (from main at commit adf7559);
# its 270 outputs are in [`data/P12/full/`](data/P12/full/). In 18 jobs
# (first tone 6 or 7, octave −1) both starts fall below the 30 Hz floor, so
# those pairs rest on the other two readings. The code below reads the
# outputs back and redraws the table with the recipe's own analysis, the
# same code as `python -m sonore_infer analyze P12`.

# %%
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Audio, Markdown, display

from sonore_infer.model import Model
from sonore_infer.recipes import get
from sonore_infer.recipes import shepard_pair as p12
from sonore_infer.recipes.outputs import markdown, stored, stored_outputs
from sonore_infer.stimuli import shepard

recipe = get("P12")
model = Model.default()
ear = model.observation()
print(recipe.title)
print(
    f"{len(recipe.conditions)} pairs and readings = {len(recipe.jobs())} jobs, each scored at seeds {p12.SEEDS}"
)

# %%
display(Markdown(markdown(stored(recipe))))

# %% [markdown]
# As [reference test 6](README.md#reference-tests) this is a **miss**:
# P(up) at 5 steps is 0.40 against Group I's 0.53 (the rule allows 0.1),
# the same as the November run with the hearing options (0.40 to 0.43), and
# 62 of 90 pairs have P(up) of exactly 0 or 1 (the rule allows 45). Below,
# each dot is one pair: away from 4 to 6 steps nearly every pair is at 0 or
# 1, also at 3 and 7 steps, where Group I gives 0.89 and 0.09.

# %%
ups = p12.by_pair(recipe, stored_outputs(recipe))
steps = np.arange(1, 10)
fig, ax = plt.subplots(figsize=(7, 3.5))
for (first, second), value in ups.items():
    ax.plot(shepard.steps_clockwise(first, second), value, "o", color="tab:blue", alpha=0.3, markersize=4)
model_mean = [np.mean([v for (a, b), v in ups.items() if shepard.steps_clockwise(a, b) == s]) for s in steps]
ax.plot(steps, model_mean, "-", color="tab:blue", label="model, mean over 10 pairs")
ax.plot(steps, p12.GROUP_I, "s--", color="black", label="Shepard Group I")
ax.set(
    xlabel="Steps clockwise from the first tone to the second",
    ylabel="P(up)",
    title="P12: up or down, by steps apart",
    xticks=steps,
)
ax.legend(fontsize=8)
plt.tight_layout()

# %% [markdown]
# ### The stimuli, as the model's ear sees them
#
# Tone 1 then tone 6, five steps apart, where listeners are split (0.53),
# and tone 1 then tone 3, two steps apart, which everyone hears going up: a
# cochleagram, the level in dB in each of 64 frequency channels over time.


# %%
def show(observed, title, ax):
    """A cochleagram [dB], channels by 10 ms frames, labeled by channel center frequency."""
    image = ax.imshow(
        observed.numpy(),
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=(0, observed.shape[1] * ear.hop_dur, 0, observed.shape[0]),
    )
    ticks = range(0, len(ear.cfs), 12)
    ax.set_yticks([t + 0.5 for t in ticks], [f"{float(ear.cfs[t]):.0f}" for t in ticks])
    ax.set(title=title, xlabel="Time (s)", ylabel="Channel center (Hz)")
    plt.colorbar(image, ax=ax, label="dB")


fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
for ax, (first, second) in zip(axes, [(1, 6), (1, 3)], strict=True):
    waveform = p12.stimulus({"first": first, "second": second})
    show(ear(waveform), f"Tone {first} then tone {second}", ax)
    display(Markdown(f"Tone {first} then tone {second}:"), Audio(waveform.numpy(), rate=ear.fs))
plt.tight_layout()

# %% [markdown]
# ### Fit one pair yourself
#
# The same four steps the command line runs: the stimulus, the hypotheses
# (here from the middle reading only, octave 0: one harmonic source moving
# up to the second tone's nearest component above, one moving down), a fit
# of each, and each one's log posterior relative to the best with P(up).
# Tone 1 then tone 6, at the quick budget (100 fit steps, 32 importance
# samples, 200 variational steps): a few minutes, and the numbers are
# rougher than the full run's. Use `recipe.inference` instead of `budget`
# for the full budget.

# %% [slow]
budget = recipe.quick().inference
pair = {"first": 1, "second": 6, "octave": 0, "harmonic_only": True}
observed = ear(p12.stimulus(pair))
results = {}
for hypothesis in p12.hypotheses(pair, model):
    print(f"fitting {hypothesis.name}")
    results[hypothesis.name] = p12.fit(hypothesis, observed, model, budget, seed=0)
p12.compare(results)

# %% [markdown]
# ### Change the model and refit
#
# `changed` makes a variant of the model, and `differences` lists what
# changed with the row of methods.md's Options table that describes it.
# Here the threshold of hearing and spectral dominance are on, two of the
# options the November run had. Edit the cell to try another option (for
# example `harmonic={"sparse_spectrum": True}`, the third), or another
# pair.

# %% [slow]
variant = model.changed(ear={"threshold_floor": True}, noise={"dominance": True})
print(variant.differences())
changed = {
    h.name: p12.fit(h, variant.observation()(p12.stimulus(pair)), variant, budget, seed=0)
    for h in p12.hypotheses(pair, variant)
}
{"default": p12.compare(results)["P(up)"], "threshold and dominance": p12.compare(changed)["P(up)"]}

# %% [markdown]
# <a id="the-november-run"></a>
#
# ### The November run (2026-11-01 to 2026-11-03)
#
# #### What was run
#
# P09's last section again: all 90 pairs with `--threshold-floor --dominance`,
# harmonic hypotheses only, from all three readings of the first tone. That
# is 459 fits in 510 files; the other 51 files have no hypothesis above the
# floor. Seeds 0, 1 and 2 were run on Cho's PC, 6 at a time with one thread
# each [measured, `run_seeds.py`, 2026-11-01 to 2026-11-03, about 28 h of
# running]. The seed is used only by the [importance sampling](README.md#importance-sampling) and the
# [variational](README.md#variational) fit, so each hypothesis's mode was fitted once and then
# sampled once per seed. Seed 0 is rerun on the PC so that the machine's
# effect can be told apart from the seeds'. P09's own run is seed 0 on the
# cloud.
#
# Outputs are in `results/data/P09/seeds/` (`s0`, `s1`, `s2`, logs in
# `logs/`). `mean/` holds the seed average from `average_seeds.py`: per
# hypothesis, the log of the mean over seeds of the exponentiated [evidence](README.md#evidence),
# which is what pooling the seeds' importance samples with equal weight
# gives. `average.txt` lists each pair's log odds on each seed, and
# `fit_s0.txt` to `fit_mean.txt` hold the listener fits. Five jobs were
# killed when a console window closed overnight and were rerun from
# scratch. One of them had been skipped by the runner and was rerun on its
# own; the runner is now fixed.
#
# #### Model
#
# ![P12: the model, with its differences from the default marked](plots/models/P12.svg)
#
# How the model differs from the default (every quantity, its distribution, and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):
#
# - Sparse harmonic spectra (§1.4), the 30 Hz floor (an option at the time), the threshold floor and dominance (§1.6).
# - P09's listener-noise readout; this is a readout, not a change to the model.
#
# Everything else is as in the default model.
#
# #### Results
#
# **Seed noise in the log odds.** The log odds L of up against down on
# one pair vary across the three seeds by a median of 2.7 to 3.7 at each
# number of steps, and by at most 9.6 [measured, `average.txt`]. The modes
# and the [Laplace](README.md#laplace) values are the same on every seed. Seed 0 on the PC
# against the cloud: modes within 0.1, Laplace within 0.4.
#
# **The listener fit**, model (A) with β and λ per group, and P11's interval
# noise on the model's log odds:
#
# | | Cloud, seed 0 (P09) | PC, seed 0 | PC, seed 1 | PC, seed 2 | Seed average | Baseline in steps |
# |---|---|---|---|---|---|---|
# | Group I, β | 0.247 | 0.251 | 0.256 | 0.219 | 0.234 | |
# | Group I, log likelihood | −716.5 | −717.1 | −720.7 | −730.5 | −724.1 | −704.6 |
# | Group I, held out | −723.8 | −725.9 | −731.0 | −742.3 | −734.3 | −708.6 |
# | Group I, fitted at 4, 5, 6 steps | .69 .42 .21 | .68 .43 .19 | .73 .40 .19 | .69 .40 .17 | .70 .40 .17 | Shepard .75 .53 .25 |
# | Group III, λ | 0.500 | 0.500 | 0.505 | 0.520 | 0.510 | |
# | Group III, log likelihood | −745.1 | −745.2 | −744.3 | −747.2 | −746.1 | −740.1 |
# | Group III, interval noise on L, log likelihood | −741.3 | −740.9 | −738.7 | −745.1 | −743.7 | nominal circle −736.8 |
# | Group III, interval noise on L, held out | −752.2 | −752.3 | −748.5 | −756.0 | −754.3 | nominal circle −738.3 |
#
# #### What the results show
#
# - **P09's seed gave the smallest Group I gap of the four runs.** On the
#   cloud seed the model was 12 behind the curve in steps alone in log
#   likelihood (15 held out). Across the three PC
#   seeds it is 13 to 26 behind (17 to 34 held out), and 20 (26) on the seed
#   average. So the seed moves the fit by up to 14. That is less than the
#   options' gain of 34 (P09 before the options: −750.6), so the gain holds,
#   but the gap that remains is about 20, not 12.
# - **The early crossover holds on every seed**: 0.40 to 0.43 at 5 steps,
#   against Shepard's 0.53.
# - As [reference test 6](README.md#reference-tests) this is a **miss**:
#   the pass rule asks for P(up) at 5 steps within 0.1 of 0.53 (here 0.10
#   to 0.13 below, at or past the limit) and at most half of the 90 pairs at exactly 0 or 1 (most
#   pairs are, as model-testing.md reads it). These runs have the
#   threshold-of-hearing and dominance options on, which the default model
#   does not (decision P13 of relative-pitch-prior.md). On the default model it is still a miss
#   ([the recipe run](#the-recipe-run) above).
# - **The machine matters less than the seed.** Seed 0 gives −716.5 on the
#   cloud and −717.1 on the PC. Seeds 1 and 2 on the same PC give −720.7
#   and −730.5.
# - **Group III does not change.** It is still mostly guessing (λ 0.50 to
#   0.52). P11's finding holds: interval noise with no model beats interval
#   noise on the model's log odds on every seed, by 2 to 8 in fit and 10 to
#   18 held out. In the PC fits of P11's version on the model's log odds,
#   β reaches the top of its grid (10), so that fit is not determined.
# - **Seed noise is about 3 nats per pair** with effective sample sizes of a
#   few. At Group I's β of about 0.24, that is about 0.7 on the logit scale,
#   which is enough to move pairs near the crossover. Comparisons between
#   hypotheses on these importance estimates should allow for it.
# - **Not checked:** more seeds (decision P27 (B) of relative-pitch-seeds.md, about 45 h for five);
#   more samples per seed, which would shrink the noise without more seeds;
#   P03 and P08 without the options.
#
# #### Reproduce
#
# Written on 2026-12-07 from the tools' docstrings and the data folders'
# layout; not rerun.
#
# ```
# # the fits: every file of results/data/P09/options/all/ on seeds 0 to 2 (about 28 h, 6 jobs at a time)
# python tools/relative_pitch/run_seeds.py --seeds 0 1 2 --jobs 6 --out results/data/P09/seeds
# # the seed average (mean/)
# python tools/relative_pitch/average_seeds.py results/data/P09/seeds/s0 results/data/P09/seeds/s1 \
#     results/data/P09/seeds/s2 --out results/data/P09/seeds/mean
# # the listener fits (fit_s0.txt to fit_s2.txt, fit_mean.txt), and P11's interval noise on each
# python tools/relative_pitch/listener_noise.py results/data/P09/seeds/s0/*.txt > fit_s0.txt
# python tools/relative_pitch/listener_noise.py results/data/P09/seeds/s0/*.txt --interval-noise
# ```
#
# The same two fit commands with `s1`, `s2` and `mean` in place of `s0`.
#
# #### Open
#
# - More seeds (decision P27 (B) of relative-pitch-seeds.md, about 45 h for five) or more importance
#   samples per seed, to shrink the seed noise of about 3 per pair.
# - The early crossover, which holds on every seed.

# %% [markdown]
# <a id="listen"></a>
#
# ## Sounds of the stimuli and fits
#
# Sounds and cochleagrams as set out in
# [docs/design/listening-samples.md](../docs/design/listening-samples.md)
# (decisions V1 to V9). Each cochleagram is the model's own time-frequency
# picture of the sound (BASS's FFT cochleagram: 64 channels from 20 to
# 9423 Hz, 25 ms windows every 10 ms), the representation the likelihood
# compares, colored from dark purple at the 20 dB floor (invisible to the
# model) to yellow at the level each subsection gives, the same within each
# subsection. Every sound is a 16-bit FLAC file (lossless) at 20 kHz at one
# fixed gain for all files, so loudness differences are the model's level
# differences. On the project website each link has a player.
#
# <a id="p03-listen"></a>
#
# ### P03. Shepard pairs: up or down, all 90 pairs
#
# The cochleagrams are colored up to 80 dB, 24 dB above the loudest component of a Shepard tone (56 dB).
#
# Three pairs from tone 1 (77.8 Hz in the 52 to 104 Hz reading): 1 step
# clockwise (tone 1 then tone 2; the model says up, P(up) 1.00), 4 steps
# (tone 1 then tone 5; the model's tie, P(up) 0.47) and 8 steps (tone 1
# then tone 9; the model says down, P(up) 0.00). The hypotheses are this
# experiment's four: **harmonic up** and **harmonic down** (one harmonic source
# whose second event moves to the nearest component of the second tone above
# or below 77.8 Hz; the fitted f0s are in each row), and **whistles up** and
# **whistles down** (one whistle per component of the first tone, each
# moving to the nearest component above or below). Each is fitted exactly as
# in this experiment (until the log joint rises by less than 0.5 over 1000 Adam
# steps, variational [evidence](README.md#evidence) with 2000 steps, seed 0) and its best fit
# rendered; a whistle hypothesis's 5 or 6 whistles are not written one by
# one. **Posterior draws** are two of the variational evidence's 256
# importance draws, picked with probability proportional to their weights.
# The weights' effective sample size (1 / Σ w², how many equally weighted
# draws they are worth) was 1.4 to 3.4 for the harmonic hypotheses, so the
# two picks are often the same draw, and 1.0 for every whistle hypothesis,
# so both picks are the same draw there. For whistles up at 8 steps every
# importance draw has zero probability under the model (its variational
# importance estimate is −∞, as in `data/P03/1-9.txt`, where the page uses
# its ELBO instead), so it has no posterior draws.
#
# The refits reproduce `data/P03/1-2.txt`, `1-5.txt` and `1-9.txt` to the
# printed digits: the same ELBO, variational importance estimate, and fitted
# shift (in ERB number) for all twelve fits. For example
# at 4 steps, harmonic up −9593.9 and harmonic down −9593.8, the tie behind
# P(up) 0.47. All numbers are in the manifests in
# [`sounds/P03/`](sounds/P03/).
#
# #### 1 step: tone 1 then tone 2
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus, tone 1 then tone 2 (1 step clockwise) | ![1-2-stimulus](sounds/P03/1-2-stimulus.svg) | [1-2-stimulus.flac](sounds/P03/1-2-stimulus.flac) |
# | Best fit, harmonic down f0 77.8 to 41.7 Hz | ![1-2-harmonic-down-fit](sounds/P03/1-2-harmonic-down-fit.svg) | [1-2-harmonic-down-fit.flac](sounds/P03/1-2-harmonic-down-fit.flac) |
# | Posterior draw 1, harmonic down f0 77.8 to 41.7 Hz | ![1-2-harmonic-down-posterior-0](sounds/P03/1-2-harmonic-down-posterior-0.svg) | [1-2-harmonic-down-posterior-0.flac](sounds/P03/1-2-harmonic-down-posterior-0.flac) |
# | Posterior draw 2, harmonic down f0 77.8 to 41.7 Hz | ![1-2-harmonic-down-posterior-1](sounds/P03/1-2-harmonic-down-posterior-1.svg) | [1-2-harmonic-down-posterior-1.flac](sounds/P03/1-2-harmonic-down-posterior-1.flac) |
# | Best fit, harmonic up f0 77.8 to 83.4 Hz | ![1-2-harmonic-up-fit](sounds/P03/1-2-harmonic-up-fit.svg) | [1-2-harmonic-up-fit.flac](sounds/P03/1-2-harmonic-up-fit.flac) |
# | Posterior draw 1, harmonic up f0 77.8 to 83.4 Hz | ![1-2-harmonic-up-posterior-0](sounds/P03/1-2-harmonic-up-posterior-0.svg) | [1-2-harmonic-up-posterior-0.flac](sounds/P03/1-2-harmonic-up-posterior-0.flac) |
# | Posterior draw 2, harmonic up f0 77.8 to 83.4 Hz | ![1-2-harmonic-up-posterior-1](sounds/P03/1-2-harmonic-up-posterior-1.svg) | [1-2-harmonic-up-posterior-1.flac](sounds/P03/1-2-harmonic-up-posterior-1.flac) |
# | Best fit, whistles down (5 whistles) | ![1-2-whistles-down-fit](sounds/P03/1-2-whistles-down-fit.svg) | [1-2-whistles-down-fit.flac](sounds/P03/1-2-whistles-down-fit.flac) |
# | Posterior draw 1, whistles down (5 whistles) | ![1-2-whistles-down-posterior-0](sounds/P03/1-2-whistles-down-posterior-0.svg) | [1-2-whistles-down-posterior-0.flac](sounds/P03/1-2-whistles-down-posterior-0.flac) |
# | Posterior draw 2, whistles down (5 whistles) | ![1-2-whistles-down-posterior-1](sounds/P03/1-2-whistles-down-posterior-1.svg) | [1-2-whistles-down-posterior-1.flac](sounds/P03/1-2-whistles-down-posterior-1.flac) |
# | Best fit, whistles up (6 whistles) | ![1-2-whistles-up-fit](sounds/P03/1-2-whistles-up-fit.svg) | [1-2-whistles-up-fit.flac](sounds/P03/1-2-whistles-up-fit.flac) |
# | Posterior draw 1, whistles up (6 whistles) | ![1-2-whistles-up-posterior-0](sounds/P03/1-2-whistles-up-posterior-0.svg) | [1-2-whistles-up-posterior-0.flac](sounds/P03/1-2-whistles-up-posterior-0.flac) |
# | Posterior draw 2, whistles up (6 whistles) | ![1-2-whistles-up-posterior-1](sounds/P03/1-2-whistles-up-posterior-1.svg) | [1-2-whistles-up-posterior-1.flac](sounds/P03/1-2-whistles-up-posterior-1.flac) |
#
# #### 4 steps: tone 1 then tone 5
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus, tone 1 then tone 5 (4 steps clockwise) | ![1-5-stimulus](sounds/P03/1-5-stimulus.svg) | [1-5-stimulus.flac](sounds/P03/1-5-stimulus.flac) |
# | Best fit, harmonic down f0 77.8 to 51.3 Hz | ![1-5-harmonic-down-fit](sounds/P03/1-5-harmonic-down-fit.svg) | [1-5-harmonic-down-fit.flac](sounds/P03/1-5-harmonic-down-fit.flac) |
# | Posterior draw 1, harmonic down f0 77.8 to 51.3 Hz | ![1-5-harmonic-down-posterior-0](sounds/P03/1-5-harmonic-down-posterior-0.svg) | [1-5-harmonic-down-posterior-0.flac](sounds/P03/1-5-harmonic-down-posterior-0.flac) |
# | Posterior draw 2, harmonic down f0 77.8 to 51.3 Hz | ![1-5-harmonic-down-posterior-1](sounds/P03/1-5-harmonic-down-posterior-1.svg) | [1-5-harmonic-down-posterior-1.flac](sounds/P03/1-5-harmonic-down-posterior-1.flac) |
# | Best fit, harmonic up f0 77.8 to 102.7 Hz | ![1-5-harmonic-up-fit](sounds/P03/1-5-harmonic-up-fit.svg) | [1-5-harmonic-up-fit.flac](sounds/P03/1-5-harmonic-up-fit.flac) |
# | Posterior draw 1, harmonic up f0 77.8 to 102.7 Hz | ![1-5-harmonic-up-posterior-0](sounds/P03/1-5-harmonic-up-posterior-0.svg) | [1-5-harmonic-up-posterior-0.flac](sounds/P03/1-5-harmonic-up-posterior-0.flac) |
# | Posterior draw 2, harmonic up f0 77.8 to 102.7 Hz | ![1-5-harmonic-up-posterior-1](sounds/P03/1-5-harmonic-up-posterior-1.svg) | [1-5-harmonic-up-posterior-1.flac](sounds/P03/1-5-harmonic-up-posterior-1.flac) |
# | Best fit, whistles down (5 whistles) | ![1-5-whistles-down-fit](sounds/P03/1-5-whistles-down-fit.svg) | [1-5-whistles-down-fit.flac](sounds/P03/1-5-whistles-down-fit.flac) |
# | Posterior draw 1, whistles down (5 whistles) | ![1-5-whistles-down-posterior-0](sounds/P03/1-5-whistles-down-posterior-0.svg) | [1-5-whistles-down-posterior-0.flac](sounds/P03/1-5-whistles-down-posterior-0.flac) |
# | Posterior draw 2, whistles down (5 whistles) | ![1-5-whistles-down-posterior-1](sounds/P03/1-5-whistles-down-posterior-1.svg) | [1-5-whistles-down-posterior-1.flac](sounds/P03/1-5-whistles-down-posterior-1.flac) |
# | Best fit, whistles up (6 whistles) | ![1-5-whistles-up-fit](sounds/P03/1-5-whistles-up-fit.svg) | [1-5-whistles-up-fit.flac](sounds/P03/1-5-whistles-up-fit.flac) |
# | Posterior draw 1, whistles up (6 whistles) | ![1-5-whistles-up-posterior-0](sounds/P03/1-5-whistles-up-posterior-0.svg) | [1-5-whistles-up-posterior-0.flac](sounds/P03/1-5-whistles-up-posterior-0.flac) |
# | Posterior draw 2, whistles up (6 whistles) | ![1-5-whistles-up-posterior-1](sounds/P03/1-5-whistles-up-posterior-1.svg) | [1-5-whistles-up-posterior-1.flac](sounds/P03/1-5-whistles-up-posterior-1.flac) |
#
# #### 8 steps: tone 1 then tone 9
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus, tone 1 then tone 9 (8 steps clockwise) | ![1-9-stimulus](sounds/P03/1-9-stimulus.svg) | [1-9-stimulus.flac](sounds/P03/1-9-stimulus.flac) |
# | Best fit, harmonic down f0 77.8 to 67.7 Hz | ![1-9-harmonic-down-fit](sounds/P03/1-9-harmonic-down-fit.svg) | [1-9-harmonic-down-fit.flac](sounds/P03/1-9-harmonic-down-fit.flac) |
# | Posterior draw 1, harmonic down f0 77.8 to 67.7 Hz | ![1-9-harmonic-down-posterior-0](sounds/P03/1-9-harmonic-down-posterior-0.svg) | [1-9-harmonic-down-posterior-0.flac](sounds/P03/1-9-harmonic-down-posterior-0.flac) |
# | Posterior draw 2, harmonic down f0 77.8 to 67.7 Hz | ![1-9-harmonic-down-posterior-1](sounds/P03/1-9-harmonic-down-posterior-1.svg) | [1-9-harmonic-down-posterior-1.flac](sounds/P03/1-9-harmonic-down-posterior-1.flac) |
# | Best fit, harmonic up f0 77.8 to 135.5 Hz | ![1-9-harmonic-up-fit](sounds/P03/1-9-harmonic-up-fit.svg) | [1-9-harmonic-up-fit.flac](sounds/P03/1-9-harmonic-up-fit.flac) |
# | Posterior draw 1, harmonic up f0 77.8 to 135.5 Hz | ![1-9-harmonic-up-posterior-0](sounds/P03/1-9-harmonic-up-posterior-0.svg) | [1-9-harmonic-up-posterior-0.flac](sounds/P03/1-9-harmonic-up-posterior-0.flac) |
# | Posterior draw 2, harmonic up f0 77.8 to 135.5 Hz | ![1-9-harmonic-up-posterior-1](sounds/P03/1-9-harmonic-up-posterior-1.svg) | [1-9-harmonic-up-posterior-1.flac](sounds/P03/1-9-harmonic-up-posterior-1.flac) |
# | Best fit, whistles down (6 whistles) | ![1-9-whistles-down-fit](sounds/P03/1-9-whistles-down-fit.svg) | [1-9-whistles-down-fit.flac](sounds/P03/1-9-whistles-down-fit.flac) |
# | Posterior draw 1, whistles down (6 whistles) | ![1-9-whistles-down-posterior-0](sounds/P03/1-9-whistles-down-posterior-0.svg) | [1-9-whistles-down-posterior-0.flac](sounds/P03/1-9-whistles-down-posterior-0.flac) |
# | Posterior draw 2, whistles down (6 whistles) | ![1-9-whistles-down-posterior-1](sounds/P03/1-9-whistles-down-posterior-1.svg) | [1-9-whistles-down-posterior-1.flac](sounds/P03/1-9-whistles-down-posterior-1.flac) |
# | Best fit, whistles up (6 whistles) | ![1-9-whistles-up-fit](sounds/P03/1-9-whistles-up-fit.svg) | [1-9-whistles-up-fit.flac](sounds/P03/1-9-whistles-up-fit.flac) |
#
# #### Prior draws
#
# Twelve scenes drawn from the prior of each family, with the sources of
# pair 1 to 2 (one harmonic source with two events; 6 whistles with two
# events each), seeds 0 to 11, not chosen. Harmonic seed 6 could not be
# rendered (its spectrum prior is undefined for that draw's f0, as for the
# draws that failed on A05). Of the three written as sounds, harmonic seed 2
# was turned down by 4.5 dB to avoid clipping, and whistle seeds 0, 1 and 2
# by 22.0, 16.0, and 8.1 dB.
#
# One harmonic source:
#
# ![prior draws, harmonic](sounds/P03/prior-harmonic-sheet.svg)
#
# Whistles:
#
# ![prior draws, whistles](sounds/P03/prior-whistles-sheet.svg)
#
# | Prior draw | Harmonic | Whistles |
# | --- | --- | --- |
# | Seed 0 | [prior-harmonic-0.flac](sounds/P03/prior-harmonic-0.flac) | [prior-whistles-0.flac](sounds/P03/prior-whistles-0.flac) (turned down 22.0 dB) |
# | Seed 1 | [prior-harmonic-1.flac](sounds/P03/prior-harmonic-1.flac) | [prior-whistles-1.flac](sounds/P03/prior-whistles-1.flac) (turned down 16.0 dB) |
# | Seed 2 | [prior-harmonic-2.flac](sounds/P03/prior-harmonic-2.flac) (turned down 4.5 dB) | [prior-whistles-2.flac](sounds/P03/prior-whistles-2.flac) (turned down 8.1 dB) |
#
# Made by `tools/samples/shepard_pair_samples.py` (`--priors`, then one
# process per pair and hypothesis family; 13 to 38 min each on one thread of
# the cloud machine, several at a time on four cores) and
# `tools/samples/listen_tables.py P03` for the tables. 0.6 MB in all.
#
# <a id="p08-listen"></a>
#
# ### P08. Shepard pairs: the first tone heard an octave down or up
#
# The cochleagrams are colored up to 80 dB, as P03's.
#
# The pair is tone 4 then tone 7, 3 steps clockwise, where the octave-down
# reading changed the answer: P03's reading of tone 4 at 95.8 Hz hears the
# step as down, and the reading an octave lower, 47.9 Hz, hears it as up and
# scores best. Each hypothesis is one harmonic source with two events, fitted
# exactly as in this experiment and P03 (`tools/relative_pitch/pair.py
# --sparse-spectrum --floor 30`, with `--octave -1` for the octave-down
# reading; Adam to convergence, 2000 [variational](README.md#variational) steps, seed 0). All three
# reproduce `data/P03/4-7*.txt` and `data/P08/4-7-octave-1-harmonic-up.txt`
# to the printed digit. Each fit took 8 to 14 min on one thread of the cloud
# machine.
#
# Posterior draws are two of the variational [evidence](README.md#evidence)'s 256 importance
# draws, picked with probability proportional to their weights. The weights'
# effective sample size (1 / Σ w², how many equally weighted draws they are
# worth) was 1.0 to 3.4 of 256, and for each hypothesis both picks are the
# same draw. Prior draws are on [P03](#p03-listen): the
# hypotheses have P03's priors.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus, tone 4 then tone 7 (3 steps clockwise) | ![4-7-stimulus](sounds/P08/4-7-stimulus.svg) | [4-7-stimulus.flac](sounds/P08/4-7-stimulus.flac) |
#
# ##### Down from P03's reading, 95.8 → 59.0 Hz
#
# Log posterior (variational importance plus structure prior) −9603.1; the
# best of P03's readings for this pair, as `data/P03/` gave it P(up) 0.00.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Best fit | ![4-7-harmonic-down-fit](sounds/P08/4-7-harmonic-down-fit.svg) | [4-7-harmonic-down-fit.flac](sounds/P08/4-7-harmonic-down-fit.flac) |
# | Posterior draw 1 | ![4-7-harmonic-down-posterior-0](sounds/P08/4-7-harmonic-down-posterior-0.svg) | [4-7-harmonic-down-posterior-0.flac](sounds/P08/4-7-harmonic-down-posterior-0.flac) |
# | Posterior draw 2 | ![4-7-harmonic-down-posterior-1](sounds/P08/4-7-harmonic-down-posterior-1.svg) | [4-7-harmonic-down-posterior-1.flac](sounds/P08/4-7-harmonic-down-posterior-1.flac) |
#
# ##### Up from P03's reading, 95.8 → 117.9 Hz
#
# Log posterior −9609.2, 6.1 behind the step down.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Best fit | ![4-7-harmonic-up-fit](sounds/P08/4-7-harmonic-up-fit.svg) | [4-7-harmonic-up-fit.flac](sounds/P08/4-7-harmonic-up-fit.flac) |
# | Posterior draw 1 | ![4-7-harmonic-up-posterior-0](sounds/P08/4-7-harmonic-up-posterior-0.svg) | [4-7-harmonic-up-posterior-0.flac](sounds/P08/4-7-harmonic-up-posterior-0.flac) |
# | Posterior draw 2 | ![4-7-harmonic-up-posterior-1](sounds/P08/4-7-harmonic-up-posterior-1.svg) | [4-7-harmonic-up-posterior-1.flac](sounds/P08/4-7-harmonic-up-posterior-1.flac) |
#
# ##### Up from the octave-down reading, 47.9 → 59.0 Hz
#
# Log posterior −9590.5, the best of the three by 12.6: with this reading
# the pair is heard as up (P(up) 1.00 in this experiment).
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Best fit | ![4-7-harmonic-up-octave-1-fit](sounds/P08/4-7-harmonic-up-octave-1-fit.svg) | [4-7-harmonic-up-octave-1-fit.flac](sounds/P08/4-7-harmonic-up-octave-1-fit.flac) |
# | Posterior draw 1 | ![4-7-harmonic-up-octave-1-posterior-0](sounds/P08/4-7-harmonic-up-octave-1-posterior-0.svg) | [4-7-harmonic-up-octave-1-posterior-0.flac](sounds/P08/4-7-harmonic-up-octave-1-posterior-0.flac) |
# | Posterior draw 2 | ![4-7-harmonic-up-octave-1-posterior-1](sounds/P08/4-7-harmonic-up-octave-1-posterior-1.svg) | [4-7-harmonic-up-octave-1-posterior-1.flac](sounds/P08/4-7-harmonic-up-octave-1-posterior-1.flac) |
#
# Made by `tools/samples/shepard_pair_samples.py --first 4 --second 7`
# (`--hypothesis "harmonic up"`, `"harmonic down"`, and `"harmonic up"
# --octave -1`) into [`sounds/P08/`](sounds/P08/), with a manifest per fit.
#
# <a id="p09-listen"></a>
#
# ### P09. Shepard pairs: listener noise against Shepard's groups
#
# These sounds are for the model of P09's last two sections: the hearing threshold and spectral dominance both on (`--threshold-floor --dominance`). Each picture is the cochleagram those fits compare, with each channel floored at the threshold of hearing, colored up to 80 dB as P03's and P08's.
#
# The pair is P08's, tone 4 then tone 7 (3 steps clockwise), with the same
# three harmonic hypotheses, so the two pages can be compared by ear. Each is
# fitted exactly as in `data/P09/options/all/` (`tools/relative_pitch/pair.py
# --sparse-spectrum --floor 30 --threshold-floor --dominance`, with `--octave
# -1` for the octave-down reading; seed 0), and all three reproduce those
# files to the printed digit. The octave-up readings in that folder are not
# rendered here. Each fit took 8 to 15 min on one thread of the cloud
# machine. Posterior draws are two of the variational [evidence](README.md#evidence)'s 256
# importance draws, picked by weight; the weights' effective sample size was
# 1.0 to 2.0, and for each hypothesis both picks are the same draw. Prior
# draws are on [P03](#p03-listen): the options change the
# likelihood, not the prior.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus, tone 4 then tone 7 (3 steps clockwise) | ![4-7-stimulus](sounds/P09/4-7-stimulus.svg) | [4-7-stimulus.flac](sounds/P09/4-7-stimulus.flac) |
#
# ##### Up from P03's reading, 95.8 → 117.9 Hz
#
# Log posterior (variational importance plus structure prior) −10236.4, the
# best of the three: with both options this pair is heard as up from P03's
# reading, where without them ([P08](#p08-listen))
# it was heard as down from that reading and up only from the reading an
# octave lower.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Best fit | ![4-7-harmonic-up-fit](sounds/P09/4-7-harmonic-up-fit.svg) | [4-7-harmonic-up-fit.flac](sounds/P09/4-7-harmonic-up-fit.flac) |
# | Posterior draw 1 | ![4-7-harmonic-up-posterior-0](sounds/P09/4-7-harmonic-up-posterior-0.svg) | [4-7-harmonic-up-posterior-0.flac](sounds/P09/4-7-harmonic-up-posterior-0.flac) |
# | Posterior draw 2 | ![4-7-harmonic-up-posterior-1](sounds/P09/4-7-harmonic-up-posterior-1.svg) | [4-7-harmonic-up-posterior-1.flac](sounds/P09/4-7-harmonic-up-posterior-1.flac) |
#
# ##### Down from P03's reading, 95.8 → 59.0 Hz
#
# Log posterior −10254.7, 18.3 behind.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Best fit | ![4-7-harmonic-down-fit](sounds/P09/4-7-harmonic-down-fit.svg) | [4-7-harmonic-down-fit.flac](sounds/P09/4-7-harmonic-down-fit.flac) |
# | Posterior draw 1 | ![4-7-harmonic-down-posterior-0](sounds/P09/4-7-harmonic-down-posterior-0.svg) | [4-7-harmonic-down-posterior-0.flac](sounds/P09/4-7-harmonic-down-posterior-0.flac) |
# | Posterior draw 2 | ![4-7-harmonic-down-posterior-1](sounds/P09/4-7-harmonic-down-posterior-1.svg) | [4-7-harmonic-down-posterior-1.flac](sounds/P09/4-7-harmonic-down-posterior-1.flac) |
#
# ##### Up from the octave-down reading, 47.9 → 59.0 Hz
#
# Log posterior −10258.1, 21.7 behind.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Best fit | ![4-7-harmonic-up-octave-1-fit](sounds/P09/4-7-harmonic-up-octave-1-fit.svg) | [4-7-harmonic-up-octave-1-fit.flac](sounds/P09/4-7-harmonic-up-octave-1-fit.flac) |
# | Posterior draw 1 | ![4-7-harmonic-up-octave-1-posterior-0](sounds/P09/4-7-harmonic-up-octave-1-posterior-0.svg) | [4-7-harmonic-up-octave-1-posterior-0.flac](sounds/P09/4-7-harmonic-up-octave-1-posterior-0.flac) |
# | Posterior draw 2 | ![4-7-harmonic-up-octave-1-posterior-1](sounds/P09/4-7-harmonic-up-octave-1-posterior-1.svg) | [4-7-harmonic-up-octave-1-posterior-1.flac](sounds/P09/4-7-harmonic-up-octave-1-posterior-1.flac) |
#
# Made by `tools/samples/shepard_pair_samples.py --first 4 --second 7
# --threshold-floor --dominance` (`--hypothesis "harmonic up"`, `"harmonic
# down"`, and `"harmonic up" --octave -1`) into
# [`sounds/P09/`](sounds/P09/), with a manifest per fit.
#
# <a id="p11-listen"></a>
#
# ### P11. Shepard pairs: Group III's errors at small steps as noise on the interval
#
# This experiment adds noise on the heard interval after the scene model; it runs
# no new fits, so it has no sounds of its own. The pairs are Shepard's
# ([P03's Listen section](#p03-listen) has pair 1 to 2 with
# its fits and the prior draws), and the model's log odds L come from
# [P09](#p09)'s runs with the hearing threshold and
# spectral dominance, whose fits of pair 4 to 7 are in
# [P09's Listen section](#p09-listen).
#
# <a id="p12-listen"></a>
#
# ### P12. Shepard pairs on three seeds
#
# The seeds change only the importance sampling and the variational fit,
# not the modes, so each fit's best-fit sound is the same on every seed. The
# fits of pair 4 to 7 with both hearing options (seed 0) are in
# [P09's Listen section](#p09-listen), and the
# pairs and prior draws in [P03's](#p03-listen).

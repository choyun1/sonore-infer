# %% [markdown]
# # Mistuned harmonic
#
# <!-- nav: Mistuned harmonic -->
#
# > **Under review.** This is a working record, not reviewed
# > results. The work was done with AI assistance (Claude) and has not yet been
# > checked carefully. Numbers, methods, and interpretations may change.
#
# This page holds every experiment on the mistuned harmonic: A01 to A08
# (2026-10-05 to 2026-10-12), which rebuild the paper's model, and T01
# (2026-12-03 to 2026-12-06), which adds timing to the likelihood. Each
# experiment keeps its ID as a section ([A01](#a01) to [A08](#a08),
# [T01](#t01)), and its old page now points here. [C01](two-notes.md#c01)
# also ran 100 Hz harmonic 1 with the Gaussian-process hyperparameters
# inferred; its result is summarized [below](#c01), and its page stays because
# it also covers the octave of the two-notes experiments.
#
# Every table and figure that this page computes has the code that made it
# folded under it (**Code**), and the whole page is also a notebook,
# [notebooks/mistuned-harmonic.ipynb](https://github.com/choyun1/sonore-infer/blob/main/notebooks/mistuned-harmonic.ipynb)
# ([open in Colab](https://colab.research.google.com/github/choyun1/sonore-infer/blob/main/notebooks/mistuned-harmonic.ipynb)),
# to rerun or change. The tables of A01 to A07, C01 and T01 and the October
# A08 run are older runs written out by hand.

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
# - **The question.** A complex tone has equal harmonics, one of which is
#   mistuned: its frequency is moved off the harmonic series by a percentage
#   of f0. Listeners hear the mistuned harmonic as a separate sound once the
#   mistuning passes a [threshold](README.md#threshold) of about 1 to 5% of
#   f0 (Moore, Glasberg & Peters, 1986, shown in the paper's Fig. 7D, left).
#   The model's threshold is the mistuning at which it starts to prefer two
#   sources (a harmonic tone plus a whistle at the mistuned component) over
#   one harmonic tone. The paper's model has thresholds of about 5 to 45%
#   (Fig. 7D, right).
# - **Rebuilding the paper's model (A01 to A08).** A01 starts from the paper
#   alone; A02 to A05 add BASS's details one at a time, and each step raises
#   the thresholds toward the paper's model. By A05, 8 of the 9 conditions
#   are within one step of the mistuning grid of the paper's model. The one
#   that is not, 100 Hz harmonic 1, stays at 25 to 30% against about 45%:
#   BASS's own code gives 40% there ([A06](#a06)), so the difference is in
#   the model, and inferring the Gaussian-process hyperparameters does not
#   remove it ([C01](#c01)). Variational evidence ([A07](#a07)) and ten seeds
#   ([A08](#a08)) leave every threshold where it was.
# - **Against listeners: a miss.** A08 is
#   [reference test 1](README.md#reference-tests). Its thresholds are 12.5
#   to 27.4% of f0, at least 2.5 times the listeners' (1 to 5%). The pass
#   rule asks for 100 Hz harmonic 1 within 2 times the listeners' value; at
#   27.4% it is more than 5 times the highest listener value.
# - **Adding timing (T01).** A correlogram term in the likelihood (the
#   per-channel autocorrelation of the ear's output) brings the thresholds
#   at 200 and 400 Hz to 1 to 4%, within about 2 times the listeners', but
#   not 100 Hz harmonics 2 and 3 (7.5% or more against 2 to 3%). A linear
#   control, which carries finer frequency but no timing, does as well, so
#   the gain is not shown to come from timing.
#
# ![Mistuned harmonic: thresholds at every step](plots/mistuned-harmonic-thresholds.svg)
#
# *Each row is one condition (f0, mistuned harmonic). Light to dark blue dots
# are A01 to A05 (Laplace estimate, one seed); the gray dot is A08 (mean of
# ten seeds, 4 conditions); the orange dot is T01 with the rectified
# correlogram term. Hollow diamonds are the paper's model, read by eye; filled
# diamonds are the listeners' geometric mean, read off Fig. 7D (left). A
# point at "never" means two sources were never preferred up to 50%; "over
# 10" means never up to T01's top level of 10%. Drawn by
# `tools/results_plots.py` from [`data/`](data/).*
#
# ## Setup shared by every step
#
# - **Stimuli** (App. C.6). The f0 is 100, 200, or 400 Hz, and harmonic 1,
#   2, or 3 is mistuned (9 conditions, written "100/1" for 100 Hz harmonic
#   1). Each tone has 12 harmonics at 60 dB each and lasts 400 ms. The
#   paper's mistuning grid is 0, 5, 10, 20, 30, 40, and 50% of f0; most steps
#   add finer levels (each section says which).
# - **Hypotheses.** The one-source hypothesis is a harmonic tone. The
#   two-source hypothesis is a harmonic tone plus a whistle (a sinusoid) at
#   the mistuned component.
# - **Fitting.** Each hypothesis is fitted by Adam gradient ascent on the
#   log posterior from the paper's two starting points (300 steps unless a
#   section says otherwise), keeping the better mode.
# - **Evidence and threshold.** The numbers are the
#   [log odds](README.md#log-odds) of two sources over one, from the
#   [Laplace](README.md#laplace) estimate and
#   [importance sampling](README.md#importance-sampling) from it (128
#   draws); from A07 on also the [variational](README.md#variational)
#   estimate. The [threshold](README.md#threshold) is Eqn 2 as defined in
#   [the common setup](README.md#the-common-setup). "n.m." (not measurable)
#   means that two sources were never preferred up to 50%, as the paper
#   reports it. A row whose Laplace estimate is
#   [unreliable](README.md#unreliable) is left out, except in T01, which
#   keeps such rows and says so.
# - **The model diagrams.** Each section shows its model as the default
#   model's diagram ([methods.md](../docs/methods.md#the-model-at-a-glance))
#   with that experiment's differences marked: a quantity that is set
#   differently is ringed, one the experiment leaves out is grayed, one it
#   adds is drawn in the mark color, and the numbered notes say what each
#   change is. Drawn by `tools/model_diagrams.py`.
#
# ## Thresholds at every step
#
# Thresholds, % of f0, Eqn 2. A01 to A05: Laplace estimate, the
# `threshold_laplace` column of each experiment's `thresholds.txt`
# (made by `tools/bass/mistuning_thresholds.py`). A08: mean variational log
# odds over ten seeds, 0 to 30% in steps of 5, 4 conditions only. T01:
# Laplace, with the rectified correlogram term; 200/1 is the condition its
# SD was fitted to, so it is not a test. Listeners: geometric mean of the 3
# or 4 listeners in Fig. 7D (left), read by pixel.
#
# | Condition | Listeners | Paper's model | A01 | A02 | A03 | A04 | A05 | A08 | T01 |
# | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
# | 100/1 | 4.6 | about 45 | 6.7 | 12.2 | 15.0 | 23.5 | 26.6 | 27.4 | 4.0 |
# | 100/2 | 2.7 | n.m. | 10.1 | 39.5 | n.m. | n.m. | n.m. | | 8.4 |
# | 100/3 | 2.3 | n.m. | 15.4 | 41.6 | n.m. | n.m. | n.m. | | over 10 |
# | 200/1 | 2.2 | about 10 | 3.5 | 5.6 | 7.4 | 7.6 | 8.2 | | 2.5 (fitted) |
# | 200/2 | 1.9 | about 20 | 7.4 | 11.1 | 13.5 | 13.6 | 15.7 | 12.6 | 2.5 |
# | 200/3 | 1.6 | about 21 | 11.1 | 17.8 | 22.8 | 22.1 | 24.8 | 22.5 | 4.0 |
# | 400/1 | 1.7 | about 5 | 2.5 | 2.6 | 3.6 | 4.5 | 4.0 | | 1.0 |
# | 400/2 | 1.3 | about 10 | 5.1 | 6.5 | 7.9 | 7.7 | 6.8 | | 1.5 |
# | 400/3 | 1.4 | about 13 | 7.1 | 9.5 | 12.9 | 12.5 | 13.0 | 12.5 | 2.7 |
#
# What changes from one column to the next:
#
# | Step | Change from the step before | Effect |
# | --- | --- | --- |
# | [A01](#a01) | (start) built from the paper alone, gammatone cochleagram | thresholds 2.5–15.4%, below the paper's model everywhere |
# | [A02](#a02) | BASS's FFT cochleagram | every threshold rises, most at 100 Hz |
# | [A03](#a03) | the whistle's onset and duration inferred | every threshold rises; 7 of 9 near the paper's model |
# | [A04](#a04) | BASS's uncalibrated channel gain | 100/1 rises from 15.0 to 23.5%; the rest barely move |
# | [A05](#a05) | trajectories, the harmonic source's timing inferred | 100/1 26.6% (paper about 45), 200/2 15.7% (about 20) |
# | [A06](#a06) | BASS's own code, 2 conditions | 200/2's gap is the threshold rule; 100/1's is the model |
# | [A07](#a07) | variational evidence | same thresholds as Laplace |
# | [A08](#a08) | ten seeds | same thresholds on the paper's points; not seed noise |
# | [C01](#c01) | Gaussian-process σ and ℓ inferred, 100/1 | still 25% |
# | [T01](#t01) | a correlogram term in the likelihood | 200 and 400 Hz at 1–4%, near listeners; 100 Hz harmonics 2 and 3 not |
#
# <a id="a01"></a>
#
# ## A01. Gammatone cochleagram
#
# | Record | |
# | --- | --- |
# | Status | Done 2026-10-05 |
# | Code | PRs [#8](https://github.com/choyun1/sonore-infer/pull/8) (priors, evidence) and [#9](https://github.com/choyun1/sonore-infer/pull/9) (thresholds), first on main at `ce484ce` |
#
# **Question.** Does a re-implementation built only from the paper show a
# mistuned-harmonic effect, and at what thresholds?
#
# **Setup.** The ear is a cochleagram of 64 true half-ERB gammatone
# channels from 20 to 9423 Hz, with a 20 dB floor. The priors are the
# paper's, with the Gaussian-process hyperparameters fixed at the medians of
# Table A.2. The whistle is given the stimulus's timing. The mistuning runs
# over the paper's 7 levels plus a 1% grid inside each crossing, and 1 row
# is left out.
#
# ![A01: the model, with its differences from the default marked](plots/models/A01.svg)
#
# **Result.** There is a mistuned-harmonic effect: thresholds rise with
# harmonic number and fall with f0, but they are well below the paper's
# model everywhere (2.5–15.4%), and still above listeners. Where the paper's
# model cannot measure a threshold (100 Hz, harmonics 2 and 3), ours can.
# The importance-sampling thresholds agree with Laplace within 0.3
# (`data/A01/thresholds.txt`), though the importance estimate for two sources
# rests on 5 to 112 effective samples of 128.
#
# **How to reproduce the run.** On today's main the gammatone cochleagram is selected with
# `--cochleagram gammatone`. Not re-run on today's main.
#
# ```
# python tools/bass/compare_mistuned_harmonic.py --f0 200 --harmonic 3 --cochleagram gammatone > f0-200_h3.txt
# python tools/bass/compare_mistuned_harmonic.py --f0 200 --harmonic 3 --cochleagram gammatone \
#     --percents 11 12 13 14 15 16 17 18 19 > f0-200_h3_fine.txt
# python tools/bass/mistuning_thresholds.py results/data/A01/coarse/f0-*.txt results/data/A01/fine/f0-*.txt
# ```
#
# The raw outputs are in [`data/A01/coarse/`](data/A01/coarse) (7 levels) and
# [`data/A01/fine/`](data/A01/fine) (the 1% grids).
#
# <a id="a02"></a>
#
# ## A02. BASS's FFT cochleagram
#
# | Record | |
# | --- | --- |
# | Status | Done 2026-10-05 |
# | Code | PR [#11](https://github.com/choyun1/sonore-infer/pull/11), first on main at `40f7da4` |
#
# **Question.** Does the cochleagram explain why A01's thresholds are far
# below the paper's model? BASS computes its cochleagram with an FFT
# approximation (Ellis, 2009): a 25 ms spectrogram pooled into
# gammatone-shaped channels, rather than a gammatone filterbank.
#
# **Setup.** The setup is as in A01, with the FFT cochleagram, calibrated
# per channel (the calibration is removed in A04). The mistuning runs from
# 0 to 10% in 1% steps, 12 to 20% in steps of 2, and 25 to 50% in steps
# of 5, and 1 row is left out. Below about 600 Hz the FFT channels are 2.1 to
# 3.6 times wider than true half-ERB channels (64.4 Hz against 18.0 Hz at
# 104 Hz; 72.1 Hz against 34.0 Hz at 401 Hz; `data/A02/bandwidths.txt`, from
# `tools/measurements/channel_bandwidths.py`).
#
# ![A02: the model, with its differences from the default marked](plots/models/A02.svg)
#
# **Result.** The wider low-frequency channels raise every threshold, most at
# 100 Hz, where harmonics 2 and 3 reach about 40%, close to the paper's "not
# measurable". The reading of Eqn 2 and the component phases were checked at
# this stage and ruled out as causes (a plain 50% crossing agrees within
# 0.4%; the paper's 7-level grid gives the same thresholds within 2% of f0);
# those checks are recorded in PR #11, not in committed outputs.
#
# **How to reproduce the run.** On today's main `--cochleagram fft-calibrated` selects this
# cochleagram (`fft` now means A04's). Not re-run on today's main.
#
# ```
# python tools/bass/compare_mistuned_harmonic.py --f0 100 --harmonic 1 --cochleagram fft-calibrated \
#     --percents 0 1 2 3 4 5 6 7 8 9 10 12 14 16 18 20 25 30 35 40 45 50
# python tools/bass/mistuning_thresholds.py results/data/A02/f0-*.txt
# ```
#
# The raw outputs are in [`data/A02/`](data/A02/). The first run of 400/2 stopped at 7%
# with an error (its traceback is kept in `f0-400_h2.txt`);
# `f0-400_h2_rest.txt` is the rerun of the remaining levels.
#
# <a id="a03"></a>
#
# ## A03. Whistle onset and duration inferred
#
# | Record | |
# | --- | --- |
# | Status | Done 2026-10-05 |
# | Code | PR [#12](https://github.com/choyun1/sonore-infer/pull/12), first on main at `12305f6` |
#
# **Question.** In the paper every event's onset and duration are unknowns
# with a prior. A01 and A02 gave the whistle the stimulus's timing. How much
# does inferring it change the thresholds?
#
# **Setup.** The setup is as in A02, and the whistle's onset (uniform over
# the scene) and log duration (Student-t from Table A.1's normal-gamma
# prior) are inferred. The components have cosine phases. The mistuning runs
# over 25 levels (0 to 10% in steps of 1, 12 to 30% in steps of 2, and 35 to
# 50% in steps of 5), and 5 rows are left out.
#
# ![A03: the model, with its differences from the default marked](plots/models/A03.svg)
#
# **Result.** Inferring the whistle's timing lowers the two-source log
# evidence by about 10 (median over the 189 rows A02 and A03 share: −10.7 in
# the Laplace estimate), so every threshold rises. 7 of 9 conditions are now
# within about 3 points of the paper's model, counting 100 Hz harmonics 2 and
# 3, which become not measurable as in the paper. Still off: 100/1 (15.0
# against about 45) and 200/2 (13.5 against about 20).
#
# **How to reproduce the run.** Not re-run on today's main.
#
# ```
# python tools/bass/compare_mistuned_harmonic.py --f0 100 --harmonic 1 --cochleagram fft-calibrated \
#     --whistle-timing inferred --percents 0 1 2 3 4 5 6 7 8 9 10 12 14 16 18 20 22 24 26 28 30 35 40 45 50
# python tools/bass/mistuning_thresholds.py results/data/A03/f0-*.txt
# ```
#
# The raw outputs are in [`data/A03/`](data/A03/).
#
# <a id="a04"></a>
#
# ## A04. BASS's uncalibrated channel gain
#
# | Record | |
# | --- | --- |
# | Status | Done 2026-10-06 |
# | Code | PR [#13](https://github.com/choyun1/sonore-infer/pull/13), first on main at `ceccaee` |
#
# **Question.** BASS's FFT cochleagram divides magnitudes by the FFT length
# and does not calibrate each channel. Run through BASS's own code, a 60 dB
# tone reads about 47 dB at 100 Hz and about 56 dB at 3 kHz, closer to the
# 20 dB floor at low frequencies (measured on Cho's machine, recorded in
# PR #13). Does matching that change the thresholds?
#
# **Setup.** As A03 with the channel gain left uncalibrated, as in BASS. This
# became the default on 2026-10-06 (Cho's choice). 7 rows are left out.
#
# ![A04: the model, with its differences from the default marked](plots/models/A04.svg)
#
# **Result.** The gain moves 100/1 from 15.0% to 23.5% and changes the rest
# by at most 0.9.
#
# **How to reproduce the run.** `--cochleagram fft` (the default) is this cochleagram. Not
# re-run on today's main.
#
# ```
# python tools/bass/compare_mistuned_harmonic.py --f0 100 --harmonic 1 --whistle-timing inferred --percents 0 1 2 3 4 5 6 7 8 9 10 12 14 16 18 20 22 24 26 28 30 35 40 45 50
# python tools/bass/mistuning_thresholds.py results/data/A04/f0-*.txt
# ```
#
# The raw outputs are in [`data/A04/`](data/A04/).
#
# <a id="a05"></a>
#
# ## A05. Full model: trajectories and harmonic timing
#
# | Record | |
# | --- | --- |
# | Status | Done 2026-10-06; milestone (a) closed 2026-10-07 with the 100/1 gap recorded |
# | Code | PR [#13](https://github.com/choyun1/sonore-infer/pull/13) (`ceccaee`); re-run through the scene module of PR [#15](https://github.com/choyun1/sonore-infer/pull/15) (`393ed82`), which reproduces all 225 rows identically as printed |
#
# **Question.** What is left after adding the rest of BASS's harmonic and
# whistle sources?
#
# **Setup.** The setup is as in A04. In addition, the f0, the whistle
# frequency, and both levels are trajectories on a 10 ms grid with the
# paper's Gaussian-process priors (hyperparameters fixed at the medians of
# Table A.2), and the harmonic source's own onset and duration are
# inferred. The mistuning runs over 25 levels. 48 of the 225 rows are left
# out, most of them at 400/2, whose threshold rests on 9 of the 25 levels.
#
# ![A05: the model, with its differences from the default marked](plots/models/A05.svg)
#
# **Result.** The two gaps narrow but do not close: 100/1 is 26.6% against
# about 45, and 200/2 is 15.7% against about 20. 200/3 moves past the paper's
# model (24.8 against about 21). A06 shows that the 200/2 gap comes from the
# threshold rule, and 100/1's from the model.
#
# **How to reproduce the run.** Re-run on main through the scene module (identical outputs,
# PR #15). Rechecked on main on 2026-11-02 at 400/1, mistunings 0, 4, and 10%:
# the Laplace estimates and the working importance estimates match the
# committed rows to the printed digit; the failed importance estimate at 4%
# (1 effective sample) moves by 0.3.
#
# ```
# python tools/bass/scene_mistuned_harmonic.py --f0 100 --harmonic 1 --percents 0 1 2 3 4 5 6 7 8 9 10 12 14 16 18 20 22 24 26 28 30 35 40 45 50
# python tools/bass/mistuning_thresholds.py results/data/A05/f0-*.txt
# ```
#
# The raw outputs are in [`data/A05/`](data/A05/).
#
# <a id="a06"></a>
#
# ## A06. BASS's own code on two conditions
#
# | Record | |
# | --- | --- |
# | Status | Done 2026-10-07 |
# | Code | BASS (github.com/mcusi/bass at `48e3755`), run locally on Cho's PC. BASS has no license, so none of its code, or our local fixes to it, is in this repository; only its printed results are |
#
# **Question.** A05 leaves two gaps, 100/1 and 200/2. Which come from our
# model, and which from how the paper turned evidence into a threshold?
#
# **Setup.** BASS's `full_enumerative` configuration (8000 variational steps
# per hypothesis), seed 0, ran on an RTX 2070 SUPER, and all 42 jobs
# finished (about 23 h). It ran 100/1 and 200/2 at the paper's 7 levels,
# with three hypotheses: a harmonic source, a harmonic source plus a
# whistle, and a harmonic source plus a whistle plus noise. The log odds are
# taken as in BASS's analysis: max(ELBO with whistle, ELBO with whistle and
# noise) − ELBO of the harmonic source alone. The thresholds are found by
# Eqn 2 and by
# [BASS's rule](README.md#bass-rule), which snaps the threshold to a level or
# to the midpoint between two levels. The model is BASS's own, with its
# sigmoid ramps, noise sources, inferred Gaussian-process σ and ℓ, and its own
# count of sources, so it has no diagram here.
#
# | Condition | Paper's model (by eye) | BASS run, BASS's rule | BASS run, Eqn 2 | Ours (A05, 7 levels), BASS's rule | Ours, Eqn 2 |
# | --- | --- | --- | --- | --- | --- |
# | 100/1 | about 45 | 40 | 39.6 | 30 | 25.0 |
# | 200/2 | about 20 | 20 | 14.8 | 20 | 15.0 |
#
# ![A06: log odds, BASS's code and ours](plots/A06-bass-own-code.svg)
#
# *Log odds of two sources over one at the paper's 7 levels, from
# [`data/A06/thresholds.txt`](data/A06/thresholds.txt), which also lists every
# ELBO. Above zero favors two sources.*
#
# **Result.** At 200/2, BASS's run and ours agree by both rules, and BASS's
# rule gives the paper's value, so that gap was the threshold rule, not the
# model. At 100/1, BASS's run gives 40 and ours 30 by the same rule: a real
# difference between the models.
#
# **How the numbers were made.** The ELBOs are BASS's `metrics.json` outputs.
# The Eqn 2 values apply `sonore_infer.thresholds` to the log odds. The
# BASS-rule values come from a local script that re-implements BASS's
# analysis rule; it is not committed, for the license reason above. Ours by
# BASS's rule on all 9 conditions: `data/A06/ours_bass_rule.txt`.
#
# **Open questions.** One seed against the paper's 10: at 100/1 the 50% level swings
# back to one source (log odds −9.0), so more seeds would show whether 40
# holds. Which rule made the paper's figure is not known; BASS's code
# suggests its own.
#
# <a id="a07"></a>
#
# ## A07. Variational evidence
#
# | Record | |
# | --- | --- |
# | Status | Done 2026-10-10 |
# | Code | PR [#20](https://github.com/choyun1/sonore-infer/pull/20), first on main at `73da5f7` |
#
# **Question.** The two-notes experiments needed a more robust evidence
# estimate than Laplace ([B01](two-notes.md#b01)). Does variational
# evidence, as the paper estimates it (App. B), change these thresholds?
#
# **Setup.** A05's model runs through the scene module, with a variational fit: a
# diagonal Gaussian in Laplace-whitened coordinates, fitted by the ELBO
# (Adam, learning rate 0.01, 10 draws per step, 2000 steps), then importance
# sampling from it. It runs 100/1, 200/2, 200/3, and 400/3 at the paper's 7
# levels. The model is A05's (same diagram).
#
# | Condition | Paper's model (by eye) | Eqn 2 | BASS's rule |
# | --- | --- | --- | --- |
# | 100/1 | about 45 | 25 | 30 |
# | 200/2 | about 20 | 15 | 20 |
# | 200/3 | about 21 | 25 | 30 |
# | 400/3 | about 13 | 15 | 20 |
#
# The four estimates (Laplace, importance sampling from Laplace, the ELBO,
# importance sampling from the variational fit) give these same thresholds
# in every condition. All 7 levels are used, including 3 rows where a Laplace
# Hessian was floored; the Eqn 2 values are `sonore_infer.thresholds` applied
# to the four log-odds columns of each output in [`data/A07/`](data/A07/).
#
# ![A07: p(two) by four evidence estimates](plots/A07-variational-evidence.svg)
#
# **Result.** Switching to variational evidence does not move these
# thresholds. The log odds differ most where Laplace was invalid or large
# (200/3 at 50%: importance sampling from Laplace +22578, from the
# variational fit +59). The importance samples stay small (mostly 1 to 8
# effective samples of 128).
#
# **Fits run to convergence (2026-10-15).** The fits above stop after 300
# Adam steps. In [C02](scene-grammar.md#c02) that left an ABA fit far from its
# mode, so the same conditions were rerun with each fit continuing until its
# log joint rose by less than 0.5 over 1000 steps (at most 15000), seed 0, on
# a 0–30% grid in steps of 5 (`data/A07/converged/`, `tools/run_seeds.py
# --seeds 0 --tolerance 0.5`, commit c3a2968). Eqn 2 thresholds (%), Laplace /
# variational:
#
# | Condition | 300 steps, shared points | Converged, shared points | Converged, 0–30% in 5s |
# | --- | --- | --- | --- |
# | 100/1 | 25.0 / 25.0 | 25.0 / 25.2 | 27.4 / 25.2 |
# | 200/2 | 15.0 / 15.0 | 15.0 / 15.0 | 17.5 / 12.5 |
# | 200/3 | 25.0 / 25.0 | 25.0 / 24.9 | 22.8 / 22.5 |
# | 400/3 | 15.0 / 15.0 | 15.0 / 12.8 | 12.5 / 11.1 |
#
# "Shared points" are the mistunings both runs have: 0, 5, 10, 20 and 30%.
# On them only 400/3's variational threshold moves (by 2.2); the finer grid
# moves the others by up to 2.5, the size of its step. Every log odds at a
# shared point keeps its sign. Two values moved by more than seed noise:
# 100/1 at 10%, variational −13.9 to −28.9 (still one source), and at 25% the
# variational estimate failed (−inf; Laplace −3.9). So none of the
# conclusions above depends on the 300-step fits.
#
# **How to reproduce the run.**
#
# ```
# python tools/bass/scene_mistuned_harmonic.py --f0 100 --harmonic 1 --variational-steps 2000
# ```

# %% [markdown]
# <a id="a08"></a>
#
# ## A08. Ten seeds (reference test 1)
#
# A08 started (2026-10-12) as ten seeds of A07's run, to see whether the
# thresholds move with the [seed](README.md#seed); that run is described
# [below](#the-october-run). It is now the recipe `A08` (design
# model-library K1): A07's four conditions (100 Hz harmonic 1, 200 Hz
# harmonics 2 and 3, 400 Hz harmonic 3) at mistunings of 0 to 30% in steps
# of 5 × seeds 0 to 9 on today's default model, with each fit run to
# convergence (up to 15000 steps), 128 importance samples and 2000
# variational steps. This is [reference test 1](README.md#reference-tests):
# its thresholds are the model's answer for the mistuned harmonic.
#
# <a id="the-recipe-run"></a>
#
# ### The recipe run (2026-12-08 to 2026-12-09)
#
# The full run took about a day on Cho's PC (AMD Ryzen 5 7600X3D, from main
# at commit adf7559); its 280 outputs are in
# [`data/A08/full/`](data/A08/full/). The code below reads them back and
# redraws the table with the recipe's own analysis, the same code as
# `python -m sonore_infer analyze A08`.

# %%
import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import Audio, Markdown, display

from sonore_infer.erb import erb_to_freq
from sonore_infer.model import Model
from sonore_infer.recipes import get
from sonore_infer.recipes import mistuned_harmonic as a08
from sonore_infer.recipes.outputs import markdown, stored, stored_outputs

recipe = get("A08")
model = Model.default()
ear = model.observation()
print(recipe.title)
print(f"{len(recipe.conditions)} sounds x {len(recipe.seeds)} seeds = {len(recipe.jobs())} jobs")

# %%
display(Markdown(markdown(stored(recipe))))

# %% [markdown]
# As [reference test 1](README.md#reference-tests) this is a **miss**,
# on both parts of the rule. Every threshold is 6 to 14 times the
# listeners': 27.1% at 100 Hz harmonic 1 against 4.6% (the rule asks for
# 2.3 to 9.2%), and the lowest, 12.5% at 400 Hz harmonic 3, against 1.4%. The order differs from
# the listeners' too: 200 Hz harmonic 3 needs more mistuning than 200 Hz
# harmonic 2 here (22.5% against 12.6%), while listeners need slightly less
# (1.6% against 1.9%). The thresholds are within 0.3 points of the October
# run's (below), on a model that has changed since.
#
# The log odds by mistuning, with each point's spread over the ten seeds:

# %%
odds = a08.by_condition(recipe, stored_outputs(recipe))
fig, ax = plt.subplots(figsize=(7, 3.5))
for (f0, number), by_percent in sorted(odds.items()):
    percents = sorted(by_percent)
    found = [np.array(by_percent[p]) for p in percents]
    ax.errorbar(
        percents,
        [f.mean() for f in found],
        yerr=[f.std(ddof=1) for f in found],
        marker="o",
        capsize=3,
        label=f"{f0:g} Hz, harmonic {number}",
    )
ax.axhline(0, color="gray", linewidth=0.8)
ax.set(
    xlabel="Mistuning (% of f0)",
    ylabel="Log odds, two sources over one",
    title="A08: mean ± SD over seeds 0 to 9",
)
ax.legend(fontsize=8)
plt.tight_layout()

# %% [markdown]
# ### The stimuli, as the model's ear sees them
#
# 100 Hz harmonic 1 in tune and mistuned by 25% (near its threshold), as a
# listener hears them and as the model's ear sees them: a cochleagram, the
# level in dB in each of 64 frequency channels over time.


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


in_tune = {"f0": 100.0, "harmonic": 1, "percent": 0.0}
mistuned = {"f0": 100.0, "harmonic": 1, "percent": 25.0}
fig, axes = plt.subplots(1, 2, figsize=(12, 3))
for ax, condition in zip(axes, [in_tune, mistuned], strict=True):
    label = f"100 Hz, harmonic 1 at {condition['percent']:g}%"
    waveform = a08.stimulus(condition)
    show(ear(waveform), label, ax)
    display(Markdown(f"{label}:"), Audio(waveform.numpy(), rate=ear.fs))
plt.tight_layout()

# %% [markdown]
# ### Fit one sound yourself
#
# The same four steps the command line runs: the stimulus, the two
# hypotheses (one harmonic source; the harmonic source plus a whistle at the
# mistuned frequency), a fit of each, and the log odds of two sources over
# one. Here at the quick budget (100 fit steps, 32 importance samples, 200
# variational steps), about a minute, so the numbers are rougher than the
# full run's. Use `recipe.inference` instead of `budget` for the full budget.
# The run fits both hypotheses from one random-number generator, so the
# cell passes one too.

# %% [slow]
budget = recipe.quick().inference
observed = ear(a08.stimulus(mistuned))
generator = torch.Generator().manual_seed(0)
results = {}
for hypothesis in a08.hypotheses(mistuned, model):
    print(f"fitting {hypothesis.name}: sources {[s.name for s in hypothesis.scene.sources]}")
    results[hypothesis.name] = a08.fit(hypothesis, observed, model, budget, seed=0, generator=generator)
a08.compare(results)

# %% [markdown]
# The whistle of the two-source fit, as fitted: its frequency (the latent
# is on the ERB-number scale) and level. It starts at the mistuned
# frequency, 125 Hz.

# %% [slow]
params = results["two"].fit.params
{
    "whistle (Hz)": round(float(erb_to_freq(params["w0.freq_mean"])), 1),
    "whistle level (dB)": round(float(params["w0.level_mean"]), 1),
}

# %% [markdown]
# ### Change the model and refit
#
# `changed` makes a variant of the model, and `differences` lists what
# changed with the row of methods.md's Options table that describes it.
# Here the likelihood's standard deviation goes from 10 to 5 dB, so the
# model trusts the sound's detail more. Edit the cell to try another option, or another
# sound.

# %% [slow]
variant = model.changed(noise={"sigma_db": 5.0})
print(variant.differences())
generator = torch.Generator().manual_seed(0)
changed = {
    h.name: a08.fit(
        h, variant.observation()(a08.stimulus(mistuned)), variant, budget, seed=0, generator=generator
    )
    for h in a08.hypotheses(mistuned, variant)
}
{"two, 10 dB": round(a08.compare(results)["two"], 1), "two, 5 dB": round(a08.compare(changed)["two"], 1)}

# %% [markdown]
# <a id="the-october-run"></a>
#
# ### The October run (2026-10-12)
#
# | Record | |
# | --- | --- |
# | Status | Done 2026-10-12 |
# | Code | `tools/run_seeds.py`, PRs [#30](https://github.com/choyun1/sonore-infer/pull/30) and [#33](https://github.com/choyun1/sonore-infer/pull/33); its comment on the grid fixed in PR [#36](https://github.com/choyun1/sonore-infer/pull/36). The same run covers the two notes in [B04](two-notes.md#b04) |
#
# **Question.** A07's thresholds come from one [seed](README.md#seed). Do ten
# seeds change them, and is the gap at 100/1 (25% against about 45% in the
# paper and 40% from BASS's code) seed noise? This is
# [reference test 1](README.md#reference-tests): its thresholds are the
# model's answer for the mistuned harmonic.
#
# **Setup.** A07's model and settings (300 Adam steps, variational evidence
# with 2000 steps, likelihood SD 10 dB), on A07's four conditions, seeds 0 to
# 9, on Cho's PC. The fits are deterministic, so the seed changes only the
# sampling in the evidence estimates. Mistunings 0 to 30% in steps of 5 (not
# the paper's grid; `run_seeds.py` wrongly called it the paper's until
# PR #36). Every condition has crossed well before 30% (mean log odds +8 to
# +106 there).
#
# ![A08: the model, with its differences from the default marked](plots/models/A08.svg)
#
# Thresholds (% of f0) from the mean log odds over ten seeds, variational
# importance estimate (`data/A08/summary.txt`; the ELBO's agree within 0.5).
# "Paper's points" uses only the mistunings also on the paper's grid (0, 5,
# 10, 20, 30).
#
# | Condition | 5% grid, Eqn 2 | Per seed, Eqn 2 | Paper's points, Eqn 2 / BASS's rule | A07 (one seed) | BASS's code (A06) | Paper (by eye) | Listeners |
# | --- | --- | --- | --- | --- | --- | --- | --- |
# | 100/1 | 27.4 | 24.5–27.5 | 25 / 30 | 25 / 30 | 39.6 / 40 | about 45 | 4.6 |
# | 200/2 | 12.6 | 12.5–14.1 | 15 / 20 | 15 / 20 | 14.8 / 20 | about 20 | 1.9 |
# | 200/3 | 22.5 | 20.7–22.5 | 24.9 / 30 | 25 / 30 | | about 21 | 1.6 |
# | 400/3 | 12.5 | 12.5 | 15 / 20 | 15 / 20 | | about 13 | 1.4 |
#
# ![A08: log odds over ten seeds](plots/A08-ten-seeds.svg)
#
# *Log odds of two sources over one against mistuning, from
# [`data/A08/summary.txt`](data/A08/summary.txt) and [`data/A07/`](data/A07/).
# Bars are ± 1 SD over seeds. Above zero favors two sources.*
#
# **Result.**
#
# - On the paper's points, the ten-seed thresholds equal A07's one-seed
#   thresholds in all four conditions, by both rules. On the 5% grid they
#   differ from A07's by up to 2.4 points (100/1: 27.4 against 25).
# - Between seeds, a threshold on the 5% grid ranges by at most 3 points
#   (24.5 to 27.5 at 100/1), less than one step of the paper's grid (5 to 10
#   points). Per mistuning the log odds vary by an SD of 0.4 to 3.7 between
#   seeds, with one 7.8 (100/1 at 0%, far below zero).
# - The 100/1 gap to the paper's model (25–30% against 40 in BASS's code and
#   about 45 in the paper) is larger than the seed range, so it is not seed
#   noise.
# - Against listeners every threshold here is at least 2.5 times higher
#   (the lowest, 12.5%, against 5%). As reference test 1 this is a **miss**:
#   the pass rule asks for 100/1 within 2 times the listeners' value, and
#   27.4% is more than 5 times the highest listener value. The recipe run
#   [above](#the-recipe-run) gives the same verdict.
#
# **How to reproduce the run.** The October run:
#
# ```
# python tools/run_seeds.py --out seeds_out --seeds 0 1 2 3 4 5 6 7 8 9
# ```
#
# `data/A08/summary.txt` is made by a local averaging script (`average.py`,
# in the project files with the 550 raw outputs, 2.2 MB), not committed
# because it also computes BASS's threshold rule. The same experiment is now
# the recipe A08, [above](#the-recipe-run), which runs it on today's default
# model with fits to convergence; it is not the October run.
#
# **Open questions.** The same seed and code on two machines differ by more than the
# seed noise in a few cells (200/3 at 10%, 400/3 at 5% and 20%, where the
# variational log odds move by 1 to 7); see [B04](two-notes.md#b04).
# The determinism measurement of design model-library K4 (PR #138) found the
# same: reruns on one machine are bit-identical, reruns on two machines are
# not, and the difference grows where a Hessian eigenvalue is floored or the
# importance sample is small. Mistunings above 30% were not rerun.

# %% [markdown]
# <a id="c01"></a>
#
# ## C01. Gaussian-process σ and ℓ inferred (100/1)
#
# This experiment was done on 2026-10-11. Its full section, with the
# octave, is on the [Two notes](two-notes.md#c01) page.
#
# **Question.** The paper infers each Gaussian process's σ (how far a
# source's f0 and level wander) and ℓ (over what time scale) per sound; A01
# to A08 fix them at Table A.2's medians. Does inferring them raise 100/1's
# threshold toward the paper's model?
#
# **Setup.** A07's model runs 100/1 at the paper's 7 levels, with σ and ℓ as
# latents with the paper's priors, and variational evidence on one seed. The
# structure prior counts the n! labelings (milestone (c) step 1), which adds
# 0.69 to two sources' log odds compared with A07.
#
# ![C01: the model, with its differences from the default marked](plots/models/C01.svg)
#
# | Mistuning (%) | 0 | 5 | 10 | 20 | 30 | 40 | 50 |
# | --- | --- | --- | --- | --- | --- | --- | --- |
# | Kernel fixed (A07) | −21.7 | −12.1 | −13.9 | −12.8 | 9.9 | 19.6 | 24.5 |
# | Kernel inferred | −18.6 | −13.7 | −18.7 | −5.3 | 11.6 | 24.6 | 27.3 |
#
# **Result.** The threshold stays at 25% by Eqn 2 with every estimate, and
# 30% by BASS's rule, the same as with the kernel fixed
# (`data/C01/thresholds.txt`). Inferring σ and ℓ does not close the gap to
# the paper's model.
#
# <a id="t01"></a>
#
# ## T01. A correlogram term in the likelihood
#
# | Record | |
# | --- | --- |
# | Status | First pass, one seed (2026-12-03), with checks to 2026-12-06 |
# | Compared with | None in the paper; the reference is the listeners |
# | Design | [timing-likelihood.md](../docs/design/timing-likelihood.md), decisions T1 to T7, §5 steps 2 to 4 (P06 not yet run) |
# | Code | PR [#103](https://github.com/choyun1/sonore-infer/pull/103) (correlogram option), PR [#117](https://github.com/choyun1/sonore-infer/pull/117) (warm start) |
#
# **Question.** The cochleagram keeps no timing. If the likelihood also
# compares a correlogram (the per-channel autocorrelation of the half-wave
# rectified gammatone output), does the model hear the mistuned harmonic at
# listeners' thresholds, about 1 to 5% of f0? And is the gain from timing, or
# only from finer frequency, which the linear (unrectified) correlogram also
# carries (decision T3 of timing-likelihood.md)?
#
# **Setup.**
#
# - Today's default sources (whistle timing, trajectories, and harmonic
#   timing inferred, 30 Hz f0 floor) with the gammatone cochleagram.
# - **Baseline** (step 2): the gammatone cochleagram alone, 300 Adam steps,
#   mistunings 0–30%.
# - **Correlogram term** (timing-likelihood.md, T2): lags 0–35 ms every 0.25 ms, 25 ms Hann windows
#   every 10 ms, each window divided by its lag-0 value. A second Gaussian
#   term with its own SD σ_r is added to the cochleagram's (10 dB). **Linear
#   control** (timing-likelihood.md, T3): the same without rectification.
# - **Calibration** (step 3, T5): σ_r chosen so that 200/1 lands at the
#   listeners' threshold there (2.2%). Run at σ_r 4, 6 and 9 for each term,
#   1–5%. Rectified: σ_r 4. Linear: σ_r 8, interpolated between 6 and 9 (not
#   run at 8).
# - **Held out** (step 4): the other 8 conditions with each calibrated term,
#   at 1, 2, 3, 5, and 10%.
# - Fits with a correlogram term start on the cochleagram alone, then use
#   both terms, Adam up to 6000 steps, stopping at a rise under 0.5 over 1000
#   (`--tolerance 0.5 --steps 6000`). One job per mistuning, 8 at a time, on
#   Cho's PC (1.0–2.8 h each).
# - Listeners: Fig. 7D (left), read by pixel off the log axis, 3 or 4 per
#   condition (values in `tools/results_plots.py`, `T01_LISTENERS`).
#
# ![T01: the model, with its differences from the default marked](plots/models/T01.svg)
#
# Thresholds, % of f0, Eqn 2 on the Laplace log odds. Rows with a floored
# Hessian eigenvalue are **kept** (`--keep-floored`): 29 of the 80 held-out
# rows have one, mostly in the two-source fit at the larger mistunings, where
# the sign is not in doubt. Importance sampling is unusable in those rows (1
# effective sample, ±inf, or off by up to 10⁷); elsewhere it agrees with
# Laplace. On the 1, 2, 3, 5, 10% grid Eqn 2 lands on half steps (1.5, 2.5,
# 4.0, 7.5), so the thresholds are coarse.
#
# | Condition | Listeners (geometric mean) | Baseline | + rectified, σ_r 4 | + linear, σ_r 8 |
# | --- | --- | --- | --- | --- |
# | 100/1 | 4.6 | 8.5 | 4.0 | 7.5 |
# | 100/2 | 2.7 | 12.5 | 8.4 | over 10 |
# | 100/3 | 2.3 | 21.1 | over 10 | 7.5 |
# | 200/1 (fitted) | 2.2 | 5.4 | 2.5 | not run (σ_r 6: 1.5; 9: 2.5) |
# | 200/2 | 1.9 | 8.5 | 2.5 | 2.5 |
# | 200/3 | 1.6 | 13.4 | 4.0 | 4.0 |
# | 400/1 | 1.7 | 4.0 | 1.0 (at the grid's floor) | 1.5 |
# | 400/2 | 1.3 | 6.0 | 1.5 | 1.5 |
# | 400/3 | 1.4 | 10.0 | 2.7 | 2.5 |
#
# "Over 10": two sources never preferred on the grid. The calibration used
# the interpolated zero crossing (rectified σ_r 4: 2.15%; linear σ_r 6:
# 1.72%, σ_r 9: 2.46%); Eqn 2 on the same rows gives 2.5, 1.5, and 2.5.
#
# ![T01 thresholds against listeners](plots/T01-thresholds.svg)
#
# *Thresholds per condition on a log axis, from [`data/T01/`](data/T01/)
# (Laplace, floored rows kept). Points past 10% were never two sources on the
# grid. Diamonds: listeners' geometric mean.*
#
# **Result.**
#
# - **Both terms bring 200 and 400 Hz to the listeners.** Held out, all five
#   conditions fall at 1–4%, within about 2 times the listeners' 1.3–1.9%,
#   where the cochleagram alone gave 4–13%. One σ_r fitted at one condition
#   carries to the other 200 and 400 Hz conditions without refitting, for
#   both terms.
# - **100 Hz is still wrong.** Harmonics 2 and 3 need 7.5% or more
#   (listeners 2–3%), and the thresholds still rise with harmonic number,
#   where the listeners' do not. Only 100/1 with the rectified term (4.0%) is
#   near the listeners (4.6%).
# - **Timing is not shown to matter.** The rectified term and the linear
#   control give the same thresholds at 200 and 400 Hz and split 100 Hz
#   between them (rectified better at harmonic 1, linear at harmonic 3). So
#   most of the gain can be had from finer frequency resolution alone, as the
#   probe suggested
#   ([design §3](../docs/design/timing-likelihood.md#3-probe-how-much-each-representation-can-see-a-mistuned-harmonic)).
#
# ### T01: calibration sweep at 200/1
#
# Laplace log odds, two sources minus one:
#
# | Term | σ_r | 1% | 2% | 3% | 5% |
# | --- | --- | --- | --- | --- | --- |
# | none (baseline) | – | −15.0 | −27.5 | −20.9 | −0.9 |
# | rectified | 4 | −40.4* | −8.6 | +50.7 | +207.8* |
# | rectified | 6 | −21.0 | −25.7 | +3.8 | +89.5* |
# | rectified | 9 | −18.0 | −24.0* | −12.1 | +39.4* |
# | linear | 4 | −61.1 | +86.3 | +276.6 | +751.0 |
# | linear | 6 | −23.6 | +9.3 | +93.5 | +327.4 |
# | linear | 9 | −47.4 | −19.3 | +22.7 | +137.7 |
#
# \* floored Hessian eigenvalue.
#
# ### T01: in-tune control (0%)
#
# Run 2026-12-04 (18 jobs, same settings) to check that the model does not
# prefer two sources when nothing is mistuned. Laplace log odds; negative
# means one source is preferred, as it should be at 0%. The 1% value is
# repeated for comparison.
#
# | Condition | Rectified, 0% | Rectified, 1% | Linear, 0% | Linear, 1% | Baseline, 0% |
# | --- | --- | --- | --- | --- | --- |
# | 100/1 | −8.3 | −45.1* | +4.1* | −30.0 | −15.8 |
# | 100/2 | −7.6 | −26.4 | −7.6 | −23.3 | −20.8 |
# | 100/3 | −10.0 | −22.6 | −3.0* | −21.2 | −20.9 |
# | 200/1 | −12.9 | −40.4* | −10.9 | not run | −17.7 |
# | 200/2 | +2.5* | −19.8 | −4.7 | −20.2 | −12.1 |
# | 200/3 | −8.3 | −22.7 | −6.4 | −22.6 | −20.5 |
# | 400/1 | −18.5 | +4.5* | −9.3 | −5.7 | −7.0 |
# | 400/2 | +9.7* | −25.2 | −6.1 | −24.1 | −11.5 |
# | 400/3 | +10.1* | −45.7 | −4.1 | −38.9 | +5.8 |
#
# \* floored Hessian eigenvalue.
#
# - 14 of the 18 in-tune rows prefer one source. The 4 that prefer two
#   sources (+2.5 to +10.1) all have a floored Hessian in the two-source fit,
#   and their importance estimate is −inf or off by 10⁴ or more, so their
#   Laplace value is not reliable. The baseline has one such row too (400/3,
#   +5.8). These rows are not used for the thresholds, which use 1–10% only;
#   adding them would lower 200/2, 400/1, 400/2, and 400/3 by 0.5 each, from
#   rows we do not trust.
# - At 400/1 with the rectified term, the only condition where two sources
#   are preferred at 1%, the in-tune row is −18.5, so the +4.5 at 1% is a
#   rise caused by the mistuning; but the 1% row itself has a floored
#   Hessian.
# - **The log odds are not monotonic in mistuning.** In 15 of the 17
#   condition and term pairs with both rows, the 1% row prefers one source
#   more strongly than the 0% row, by 13 to 56 (the exceptions are 400/1 with
#   either term). The two checks below find the cause.
#
# ### T01: check of the dip (2026-12-05)
#
# Run on 4 condition and term pairs (100/1 and 100/2 rectified, 200/2 and
# 400/3 linear), at 0 and 1%, each with the usual warm start and with the
# two-source fits started directly with both terms and the whistle at the
# mistuned frequency (`--two-source-start direct`, `--report-fits`). Outputs
# in [`data/T01/dip-check/`](data/T01/dip-check).
#
# - **The fit is not the cause.** Starting the whistle at the mistuned
#   frequency never raised the two-source Laplace log evidence: it was equal
#   (within 0.2) or lower (by 4.8 to 20.7) in all 8 pairs. At 1% every fit
#   put a whistle of 32 to 63 dB near the mistuned component (100/1: 100.4 to
#   101.1 Hz, component at 101 Hz; 400/3: 1200.5 to 1210.2 Hz, component at
#   1212 Hz). At 0% the whistle sat on the in-tune harmonic, at 2 to 18 dB.
# - **The dip comes from the Laplace width term.** Laplace log evidence = log
#   joint at the mode + a term from the Hessian's determinant (the width of
#   the posterior). At 100/1, rectified, the log joint at the mode is 206.5
#   higher for two sources than for one at 0%, and 212.2 higher at 1%. But
#   the two-source width term falls by 33 from 0 to 1% while the one-source
#   term rises by 10, so the log odds fall from −8.3 to −45.1. A weak whistle
#   on the harmonic (0%) is loosely determined, so its posterior is wide and
#   costs little; a loud whistle at a separate frequency (1%) is tightly
#   determined, so its posterior is narrow and costs more.
# - So the thresholds are not raised by failed fits, but every log odds here
#   is a difference of about +200 (fit) and about −210 (width terms), and the
#   width comes from the Laplace Hessian alone.
#
# ### T01: check of the Laplace width term (2026-12-06)
#
# The variational evidence (as in [A07](#a07)): a Gaussian fitted to each
# hypothesis's posterior by the ELBO (500 Adam steps, 10 draws a step), then
# importance sampling from it (256 draws, "VI-IS"). Its width is fitted, not
# read off the Hessian. 4 condition and term pairs at 0, 1, and 3%, on main at
# `8bb44fb`. Outputs in [`data/T01/variational/`](data/T01/variational).
#
# | Condition, term | Estimate | 0% | 1% | 3% |
# | --- | --- | --- | --- | --- |
# | 100/1, rectified | Laplace | −8.3 | −45.1* | −28.5* |
# | | VI-IS | −10.9 | −32.5 | −37.6 |
# | | ELBO | −12.6 | −22.7 | −35.9 |
# | 200/2, rectified | Laplace | +2.5* | −19.8 | +47.9* |
# | | VI-IS | −6.6 | −17.4 | +26.5 |
# | | ELBO | −11.8 | −19.0 | +24.6 |
# | 200/2, linear | Laplace | −4.7 | −20.2 | +18.2 |
# | | VI-IS | −10.0 | −17.8 | +18.6 |
# | | ELBO | −12.4 | −19.3 | +17.5 |
# | 400/3, linear | Laplace | −4.1 | −38.9 | +79.9 |
# | | VI-IS | −8.5 | −24.8 | +72.6 |
# | | ELBO | −10.2 | −26.8 | +64.7 |
#
# \* floored Hessian eigenvalue in the Laplace estimate.
#
# - **Every sign is the same** under Laplace and VI-IS, except the floored
#   in-tune row at 200/2, rectified: +2.5 (two sources) becomes −6.6 (one
#   source). So no in-tune row checked prefers two sources under VI-IS, and
#   where each condition's log odds turns positive does not move.
# - Where the Hessian is not floored the two differ by 0.4 to 7.3, except
#   400/3 at 1% (−38.9 against −24.8); where it is floored, by 9.1 to 21.4,
#   in both directions.
# - **The dip from 0 to 1% is real but smaller**: VI-IS falls in every
#   condition (by 7.8 to 21.6); Laplace overstates the fall by 7.7 to 18.5.
#   The two-source VI-IS rests on 1 to 15 effective samples of 256; the ELBO,
#   which does not use them, gives the same signs.
# - **Rule for later runs:** Laplace stays the estimate; a row whose Laplace
#   estimate has a floored Hessian eigenvalue is rerun with the variational
#   evidence, which replaces it.
#
# **How to reproduce the run.**
#
# ```
# python tools/bass/scene_mistuned_harmonic.py --f0 100 --harmonic 2 --cochleagram gammatone \
#     --percents 0 1 2 3 5 7 10 15 20 30 > f0-100_h2.txt
# python tools/bass/scene_mistuned_harmonic.py --f0 100 --harmonic 2 --cochleagram gammatone \
#     --correlogram autocorrelation --sigma-r 4 --tolerance 0.5 --steps 6000 --percents 3 > p3.txt
# python tools/bass/scene_mistuned_harmonic.py --f0 100 --harmonic 2 --cochleagram gammatone \
#     --correlogram linear --sigma-r 8 --tolerance 0.5 --steps 6000 --percents 3 > p3_linear.txt
# python tools/bass/mistuning_thresholds.py --keep-floored results/data/T01/heldout/*_autocorrelation_*.txt
# ```
#
# Raw outputs, transcribed from the PC's outputs, one file per condition and
# term with the mistunings merged: [`data/T01/baseline/`](data/T01/baseline)
# (step 2), [`data/T01/sweep/`](data/T01/sweep) (step 3),
# [`data/T01/heldout/`](data/T01/heldout) (step 4),
# [`data/T01/in-tune/`](data/T01/in-tune) (the 0% control),
# [`data/T01/dip-check/`](data/T01/dip-check) and
# [`data/T01/variational/`](data/T01/variational) (the two checks).
#
# **Open questions.**
#
# - The baseline was fitted with 300 Adam steps, the correlogram runs to
#   convergence (up to 6000); a converged baseline on all 9 conditions was
#   too slow to run.
# - Many two-source fits have a floored Hessian, more with the rectified
#   term (22 of 40 held-out rows) than the linear (7 of 40). The variational
#   check covered 4 of the 17 condition and term pairs; the other floored
#   rows were not rerun.
# - One seed, a coarse grid, and listener values read off a figure.
# - Not yet run: P06's minor-third complex and P05's single Shepard tone as a
#   no-harm check (§5 step 4; T6 needs a sine start phase in the renderer).
#
# <a id="listen"></a>
#
# ## Sounds of the stimuli and fits
#
# Sounds and cochleagrams as set out in
# [docs/design/listening-samples.md](../docs/design/listening-samples.md)
# (decisions V1 to V9). Each sound is paired with its cochleagram, the
# model's own time-frequency picture of it (64 channels from 20 to 9423 Hz,
# 25 ms windows every 10 ms), which is what the likelihood compares with the
# stimulus's. Colors run from dark purple at 20 dB (the cochleagram's floor:
# anything at or below it is invisible to the model) to yellow at 80 dB, the
# same on every picture. Every sound is a 16-bit FLAC file (lossless) at the
# model's 20 kHz sampling rate, written at one fixed gain, so loudness
# differences between files are the model's level differences; a file is
# turned down only if it would otherwise clip, and the caption says by how
# much. On GitHub the links download the files; on the project website each
# link has a player.
#
# Three kinds of sound are shown:
#
# - **Best fit**: the scene at the posterior mode found for the stimulus,
#   rendered to sound; for harmonic plus whistle, each source is also
#   rendered alone.
# - **Posterior draws**: two of the importance-sampling evidence's 128 draws
#   from the Laplace Gaussian at the mode, picked with probability
#   proportional to their weights. The weights' effective sample size (1 /
#   Σ w², how many equally weighted draws they are worth) was 1.1 to 10.6 of
#   128 in A05, so the two picks are often the same draw.
# - **Prior draws**: scenes drawn from the prior of each hypothesis, not
#   conditioned on any stimulus.
#
# ### The full model at 200/1 (A05)
#
# The stimuli are 200 Hz with harmonic 1 mistuned by 0, 8 and 20% of f0,
# around A05's threshold of 8.2%. Each hypothesis is fitted exactly as A05
# fits it; the best fits' log odds match A05's committed values within 0.1.
#
# #### 0% (in tune)
#
# Log odds of two sources over one, Laplace: −20.6 (the model favors one
# source). Both posterior picks are the same draw for each hypothesis.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus | ![200-h1-0pct-stimulus](sounds/A05/200-h1-0pct-stimulus.svg) | [200-h1-0pct-stimulus.flac](sounds/A05/200-h1-0pct-stimulus.flac) |
# | One source: best fit | ![200-h1-0pct-one-fit](sounds/A05/200-h1-0pct-one-fit.svg) | [200-h1-0pct-one-fit.flac](sounds/A05/200-h1-0pct-one-fit.flac) |
# | One source: posterior draw | ![200-h1-0pct-one-posterior-0](sounds/A05/200-h1-0pct-one-posterior-0.svg) | [200-h1-0pct-one-posterior-0.flac](sounds/A05/200-h1-0pct-one-posterior-0.flac) |
# | Harmonic plus whistle: best fit | ![200-h1-0pct-two-fit](sounds/A05/200-h1-0pct-two-fit.svg) | [200-h1-0pct-two-fit.flac](sounds/A05/200-h1-0pct-two-fit.flac) |
# | Harmonic plus whistle: the harmonic source alone | ![200-h1-0pct-two-fit-h0](sounds/A05/200-h1-0pct-two-fit-h0.svg) | [200-h1-0pct-two-fit-h0.flac](sounds/A05/200-h1-0pct-two-fit-h0.flac) |
# | Harmonic plus whistle: the whistle alone | ![200-h1-0pct-two-fit-w0](sounds/A05/200-h1-0pct-two-fit-w0.svg) | [200-h1-0pct-two-fit-w0.flac](sounds/A05/200-h1-0pct-two-fit-w0.flac) |
# | Harmonic plus whistle: posterior draw | ![200-h1-0pct-two-posterior-0](sounds/A05/200-h1-0pct-two-posterior-0.svg) | [200-h1-0pct-two-posterior-0.flac](sounds/A05/200-h1-0pct-two-posterior-0.flac) |
#
# #### 8% (at A05's threshold)
#
# Log odds, Laplace: −0.8 (the model favors neither). Both harmonic plus
# whistle picks are the same draw.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus | ![200-h1-8pct-stimulus](sounds/A05/200-h1-8pct-stimulus.svg) | [200-h1-8pct-stimulus.flac](sounds/A05/200-h1-8pct-stimulus.flac) |
# | One source: best fit | ![200-h1-8pct-one-fit](sounds/A05/200-h1-8pct-one-fit.svg) | [200-h1-8pct-one-fit.flac](sounds/A05/200-h1-8pct-one-fit.flac) |
# | One source: posterior draw 1 | ![200-h1-8pct-one-posterior-0](sounds/A05/200-h1-8pct-one-posterior-0.svg) | [200-h1-8pct-one-posterior-0.flac](sounds/A05/200-h1-8pct-one-posterior-0.flac) |
# | One source: posterior draw 2 | ![200-h1-8pct-one-posterior-1](sounds/A05/200-h1-8pct-one-posterior-1.svg) | [200-h1-8pct-one-posterior-1.flac](sounds/A05/200-h1-8pct-one-posterior-1.flac) |
# | Harmonic plus whistle: best fit | ![200-h1-8pct-two-fit](sounds/A05/200-h1-8pct-two-fit.svg) | [200-h1-8pct-two-fit.flac](sounds/A05/200-h1-8pct-two-fit.flac) |
# | Harmonic plus whistle: the harmonic source alone | ![200-h1-8pct-two-fit-h0](sounds/A05/200-h1-8pct-two-fit-h0.svg) | [200-h1-8pct-two-fit-h0.flac](sounds/A05/200-h1-8pct-two-fit-h0.flac) |
# | Harmonic plus whistle: the whistle alone | ![200-h1-8pct-two-fit-w0](sounds/A05/200-h1-8pct-two-fit-w0.svg) | [200-h1-8pct-two-fit-w0.flac](sounds/A05/200-h1-8pct-two-fit-w0.flac) |
# | Harmonic plus whistle: posterior draw | ![200-h1-8pct-two-posterior-0](sounds/A05/200-h1-8pct-two-posterior-0.svg) | [200-h1-8pct-two-posterior-0.flac](sounds/A05/200-h1-8pct-two-posterior-0.flac) |
#
# #### 20% (well above the threshold)
#
# Log odds, Laplace: 117.0 (the model favors two sources).
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus | ![200-h1-20pct-stimulus](sounds/A05/200-h1-20pct-stimulus.svg) | [200-h1-20pct-stimulus.flac](sounds/A05/200-h1-20pct-stimulus.flac) |
# | One source: best fit | ![200-h1-20pct-one-fit](sounds/A05/200-h1-20pct-one-fit.svg) | [200-h1-20pct-one-fit.flac](sounds/A05/200-h1-20pct-one-fit.flac) |
# | One source: posterior draw 1 | ![200-h1-20pct-one-posterior-0](sounds/A05/200-h1-20pct-one-posterior-0.svg) | [200-h1-20pct-one-posterior-0.flac](sounds/A05/200-h1-20pct-one-posterior-0.flac) |
# | One source: posterior draw 2 | ![200-h1-20pct-one-posterior-1](sounds/A05/200-h1-20pct-one-posterior-1.svg) | [200-h1-20pct-one-posterior-1.flac](sounds/A05/200-h1-20pct-one-posterior-1.flac) |
# | Harmonic plus whistle: best fit | ![200-h1-20pct-two-fit](sounds/A05/200-h1-20pct-two-fit.svg) | [200-h1-20pct-two-fit.flac](sounds/A05/200-h1-20pct-two-fit.flac) |
# | Harmonic plus whistle: the harmonic source alone | ![200-h1-20pct-two-fit-h0](sounds/A05/200-h1-20pct-two-fit-h0.svg) | [200-h1-20pct-two-fit-h0.flac](sounds/A05/200-h1-20pct-two-fit-h0.flac) |
# | Harmonic plus whistle: the whistle alone | ![200-h1-20pct-two-fit-w0](sounds/A05/200-h1-20pct-two-fit-w0.svg) | [200-h1-20pct-two-fit-w0.flac](sounds/A05/200-h1-20pct-two-fit-w0.flac) |
# | Harmonic plus whistle: posterior draw 1 | ![200-h1-20pct-two-posterior-0](sounds/A05/200-h1-20pct-two-posterior-0.svg) | [200-h1-20pct-two-posterior-0.flac](sounds/A05/200-h1-20pct-two-posterior-0.flac) |
# | Harmonic plus whistle: posterior draw 2 | ![200-h1-20pct-two-posterior-1](sounds/A05/200-h1-20pct-two-posterior-1.svg) | [200-h1-20pct-two-posterior-1.flac](sounds/A05/200-h1-20pct-two-posterior-1.flac) |
#
# ### The 8% stimulus at every step (A01 to A05)
#
# The same stimulus (200/1 at 8%) as each step's ear shows it, and what each
# step's harmonic plus whistle fit heard. A01 to A04's sources hold their
# frequency and level for the whole sound (no trajectories). Each was fitted
# exactly as on that step (300 Adam steps, the two starts, seed 0) with
# `tools/bass/compare_mistuned_harmonic.py`'s model; the refits reproduce
# `data/A02/` to `data/A04/` to the printed digit (A01 did not run 8% at this
# condition; its refits at 0 and 20% match `data/A01/coarse/f0-200_h1.txt` to
# the printed digit). The log odds at 8% fall at every step, as the
# thresholds in the table above rise.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | **A01** (gammatone cochleagram, log odds 60.4): the stimulus as this ear shows it | ![A01 stimulus](sounds/A01/200-h1-8pct-stimulus.svg) | [200-h1-8pct-stimulus.flac](sounds/A05/200-h1-8pct-stimulus.flac) |
# | A01: harmonic plus whistle, best fit | ![A01 two-source fit](sounds/A01/200-h1-8pct-two-fit.svg) | [200-h1-8pct-two-fit.flac](sounds/A01/200-h1-8pct-two-fit.flac) |
# | A01: the whistle alone | ![A01 whistle](sounds/A01/200-h1-8pct-two-fit-w0.svg) | [200-h1-8pct-two-fit-w0.flac](sounds/A01/200-h1-8pct-two-fit-w0.flac) |
# | **A02** (FFT cochleagram, calibrated, log odds 18.5): the stimulus as this ear shows it | ![A02 stimulus](sounds/A02/200-h1-8pct-stimulus.svg) | [200-h1-8pct-stimulus.flac](sounds/A05/200-h1-8pct-stimulus.flac) |
# | A02: harmonic plus whistle, best fit | ![A02 two-source fit](sounds/A02/200-h1-8pct-two-fit.svg) | [200-h1-8pct-two-fit.flac](sounds/A02/200-h1-8pct-two-fit.flac) |
# | A02: the whistle alone | ![A02 whistle](sounds/A02/200-h1-8pct-two-fit-w0.svg) | [200-h1-8pct-two-fit-w0.flac](sounds/A02/200-h1-8pct-two-fit-w0.flac) |
# | **A03** (whistle timing inferred, log odds 7.3): the stimulus as this ear shows it | ![A03 stimulus](sounds/A03/200-h1-8pct-stimulus.svg) | [200-h1-8pct-stimulus.flac](sounds/A05/200-h1-8pct-stimulus.flac) |
# | A03: harmonic plus whistle, best fit | ![A03 two-source fit](sounds/A03/200-h1-8pct-two-fit.svg) | [200-h1-8pct-two-fit.flac](sounds/A03/200-h1-8pct-two-fit.flac) |
# | A03: the whistle alone | ![A03 whistle](sounds/A03/200-h1-8pct-two-fit-w0.svg) | [200-h1-8pct-two-fit-w0.flac](sounds/A03/200-h1-8pct-two-fit-w0.flac) |
# | **A04** (BASS's channel gain, log odds 2.3): the stimulus as this ear shows it | ![A04 stimulus](sounds/A04/200-h1-8pct-stimulus.svg) | [200-h1-8pct-stimulus.flac](sounds/A05/200-h1-8pct-stimulus.flac) |
# | A04: harmonic plus whistle, best fit | ![A04 two-source fit](sounds/A04/200-h1-8pct-two-fit.svg) | [200-h1-8pct-two-fit.flac](sounds/A04/200-h1-8pct-two-fit.flac) |
# | A04: the whistle alone | ![A04 whistle](sounds/A04/200-h1-8pct-two-fit-w0.svg) | [200-h1-8pct-two-fit-w0.flac](sounds/A04/200-h1-8pct-two-fit-w0.flac) |
# | **A05** (full model, log odds −0.8): the stimulus as this ear shows it | ![A05 stimulus](sounds/A05/200-h1-8pct-stimulus.svg) | [200-h1-8pct-stimulus.flac](sounds/A05/200-h1-8pct-stimulus.flac) |
# | A05: harmonic plus whistle, best fit | ![A05 two-source fit](sounds/A05/200-h1-8pct-two-fit.svg) | [200-h1-8pct-two-fit.flac](sounds/A05/200-h1-8pct-two-fit.flac) |
# | A05: the whistle alone | ![A05 whistle](sounds/A05/200-h1-8pct-two-fit-w0.svg) | [200-h1-8pct-two-fit-w0.flac](sounds/A05/200-h1-8pct-two-fit-w0.flac) |
#
# The stimulus is the same sound at every step, so each stimulus row links
# the same file; only its picture differs, because each step's ear differs.
#
# ### The gap at 100/1 (A07)
#
# 100 Hz with harmonic 1 mistuned by 30% of f0, above A07's threshold of 25%
# (the paper's model: about 45%). Fitted as A07 fits it (300 Adam steps, then
# the variational fit with 2000 steps, seed 0) on the current 30 Hz floor,
# where A07 used 87.5 Hz; neither fit is near either floor. Log odds of two
# sources over one: 6.5 (Laplace), 9.1 (variational importance); the
# committed values are 6.6 and 9.9. Below the threshold the refits give
# −17.3 at 0% and −9.5 at 20% (Laplace).
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus, 0% | ![100-h1-0pct-stimulus](sounds/A07/100-h1-0pct-stimulus.svg) | [100-h1-0pct-stimulus.flac](sounds/A07/100-h1-0pct-stimulus.flac) |
# | Stimulus, 20% | ![100-h1-20pct-stimulus](sounds/A07/100-h1-20pct-stimulus.svg) | [100-h1-20pct-stimulus.flac](sounds/A07/100-h1-20pct-stimulus.flac) |
# | Stimulus, 30% | ![100-h1-30pct-stimulus](sounds/A07/100-h1-30pct-stimulus.svg) | [100-h1-30pct-stimulus.flac](sounds/A07/100-h1-30pct-stimulus.flac) |
# | 30%, one source: best fit | ![100-h1-30pct-one-fit](sounds/A07/100-h1-30pct-one-fit.svg) | [100-h1-30pct-one-fit.flac](sounds/A07/100-h1-30pct-one-fit.flac) |
# | 30%, harmonic plus whistle: best fit | ![100-h1-30pct-two-fit](sounds/A07/100-h1-30pct-two-fit.svg) | [100-h1-30pct-two-fit.flac](sounds/A07/100-h1-30pct-two-fit.flac) |
# | 30%, the harmonic source alone | ![100-h1-30pct-two-fit-h0](sounds/A07/100-h1-30pct-two-fit-h0.svg) | [100-h1-30pct-two-fit-h0.flac](sounds/A07/100-h1-30pct-two-fit-h0.flac) |
# | 30%, the whistle alone | ![100-h1-30pct-two-fit-w0](sounds/A07/100-h1-30pct-two-fit-w0.svg) | [100-h1-30pct-two-fit-w0.flac](sounds/A07/100-h1-30pct-two-fit-w0.flac) |
#
# ### With the correlogram term (T01)
#
# 200 Hz with harmonic 1 mistuned by 1% and 3%, either side of the threshold
# the rectified term was calibrated to (2.5%; listeners 2.2%). The pictures
# are the gammatone cochleagram, the likelihood's level term; the correlogram
# term is not pictured. Fitted as T01 fits them; the reruns reproduce the
# committed Laplace log odds within 0.1.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus, 1% | ![200-h1-1pct-stimulus](sounds/T01/200-h1-1pct-stimulus.svg) | [200-h1-1pct-stimulus.flac](sounds/T01/200-h1-1pct-stimulus.flac) |
# | 1%, rectified term: one source, best fit | ![200-h1-1pct-rectified-sigma4-one-fit](sounds/T01/200-h1-1pct-rectified-sigma4-one-fit.svg) | [200-h1-1pct-rectified-sigma4-one-fit.flac](sounds/T01/200-h1-1pct-rectified-sigma4-one-fit.flac) |
# | 1%, rectified term: the whistle alone | ![200-h1-1pct-rectified-sigma4-two-fit-w0](sounds/T01/200-h1-1pct-rectified-sigma4-two-fit-w0.svg) | [200-h1-1pct-rectified-sigma4-two-fit-w0.flac](sounds/T01/200-h1-1pct-rectified-sigma4-two-fit-w0.flac) |
# | Stimulus, 3% | ![200-h1-3pct-stimulus](sounds/T01/200-h1-3pct-stimulus.svg) | [200-h1-3pct-stimulus.flac](sounds/T01/200-h1-3pct-stimulus.flac) |
# | 3%, cochleagram alone: one source, best fit | ![200-h1-3pct-baseline-one-fit](sounds/T01/200-h1-3pct-baseline-one-fit.svg) | [200-h1-3pct-baseline-one-fit.flac](sounds/T01/200-h1-3pct-baseline-one-fit.flac) |
# | 3%, cochleagram alone: the whistle alone | ![200-h1-3pct-baseline-two-fit-w0](sounds/T01/200-h1-3pct-baseline-two-fit-w0.svg) | [200-h1-3pct-baseline-two-fit-w0.flac](sounds/T01/200-h1-3pct-baseline-two-fit-w0.flac) |
# | 3%, rectified term: one source, best fit | ![200-h1-3pct-rectified-sigma4-one-fit](sounds/T01/200-h1-3pct-rectified-sigma4-one-fit.svg) | [200-h1-3pct-rectified-sigma4-one-fit.flac](sounds/T01/200-h1-3pct-rectified-sigma4-one-fit.flac) |
# | 3%, rectified term: harmonic plus whistle, best fit | ![200-h1-3pct-rectified-sigma4-two-fit](sounds/T01/200-h1-3pct-rectified-sigma4-two-fit.svg) | [200-h1-3pct-rectified-sigma4-two-fit.flac](sounds/T01/200-h1-3pct-rectified-sigma4-two-fit.flac) |
# | 3%, rectified term: the whistle alone | ![200-h1-3pct-rectified-sigma4-two-fit-w0](sounds/T01/200-h1-3pct-rectified-sigma4-two-fit-w0.svg) | [200-h1-3pct-rectified-sigma4-two-fit-w0.flac](sounds/T01/200-h1-3pct-rectified-sigma4-two-fit-w0.flac) |
#
# Log odds of harmonic plus whistle over one source (Laplace): at 1% with the
# rectified term, −40.4 (one source, as listeners would hear it); at 3% with
# the cochleagram alone, −20.9 (one source, though listeners hear the
# mistuned harmonic out at 3%); at 3% with the rectified term, +50.6 (two
# sources, as listeners).
#
# ### Prior draws
#
# Twelve scenes from the prior of each hypothesis, in the stimulus's 0.5 s
# window, seeds 0 to 11, none chosen or left out except seed 9, which could
# not be rendered (its f0 put the 12th harmonic above the Nyquist frequency,
# where the harmonic spectrum's prior is undefined). These are the full
# model's priors (A05, and T01, which changes only the likelihood). The same
# seed draws the same harmonic source in both hypotheses, so each harmonic
# plus whistle draw is the one-source draw with a whistle added. Many draws
# start late, are short, or are quiet: over seeds 0 to 299 of the one-source
# prior, 286 could be rendered; 215 of those had some channel above the 20 dB
# floor in at least 5 windows (50 ms), and the median draw had one in 14 of
# the 48 windows (`python tools/samples/prior_census.py`, output in
# [`sounds/A05/prior_census.txt`](sounds/A05/prior_census.txt)). 112 of the
# 286 would pass full scale at the fixed gain.
#
# One source:
#
# ![prior draws, one source](sounds/A05/prior-one-sheet.svg)
#
# Harmonic plus whistle:
#
# ![prior draws, harmonic plus whistle](sounds/A05/prior-two-sheet.svg)
#
# | Prior draw | One source | Harmonic plus whistle |
# | --- | --- | --- |
# | Seed 0 | [prior-one-0.flac](sounds/A05/prior-one-0.flac) | [prior-two-0.flac](sounds/A05/prior-two-0.flac) |
# | Seed 1 | [prior-one-1.flac](sounds/A05/prior-one-1.flac) | [prior-two-1.flac](sounds/A05/prior-two-1.flac) |
# | Seed 2 (turned down 45.7 dB: its harmonic source is drawn at 115 dB) | [prior-one-2.flac](sounds/A05/prior-one-2.flac) | [prior-two-2.flac](sounds/A05/prior-two-2.flac) |
#
# A01 to A04's priors hold each source's frequency and level constant; their
# draws, the same for the four steps (frequencies uniform in ERB number from 3 to
# 33, about 87 Hz to 8.7 kHz, levels uniform from 0 to 120 dB):
#
# ![prior draws, constant sources, one source](sounds/A01/prior-one-sheet.svg)
#
# ### How the sounds were made
#
# `python tools/samples/mistuned_harmonic_samples.py` (A05, 85 s on a cloud
# machine), `tools/samples/constant_mistuned_samples.py A01` to `A04`,
# `tools/samples/correlogram_samples.py` (T01; `--percent 1` and `3` with
# `--correlogram autocorrelation --sigma-r 4 --steps 6000 --tolerance 0.5`,
# and `--percent 3` alone for the baseline; each correlogram run took 75 to
# 78 min on one thread of a cloud machine), and `python
# tools/samples/mistuned_harmonic_samples.py --f0 100 --percents 0 20 30
# --variational-steps 2000 --out results/sounds/A07` (A07). The scripts
# write more files than this page uses; only the files linked here are kept
# in `sounds/`, with each folder's manifest of turn-downs.

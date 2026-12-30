# %% [markdown]
# # Shepard tones: what one tone is heard as
#
# <!-- nav: Shepard: one tone -->
#
# > **Under review.** This is a working record, not reviewed
# > results. The work was done with AI assistance (Claude) and has not yet been
# > checked carefully. Numbers, methods, and interpretations may change.
#
# Shepard's (1964) tones have components an octave apart under a fixed
# spectral envelope, so stepping a tone up the scale twelve times brings it
# back to where it started. This page holds the experiments on what the
# model hears in one such tone: [P01](#p01) and [P02](#p02) with the model
# as it then was (dense harmonic spectra, f0 floored at 87.5 Hz), and
# [P05](#p05) and [P06](#p06) with the two options of the relative-pitch
# design (sparse spectra, a 30 Hz floor). P02 and P06 are Shepard's
# control, components a minor third apart, which listeners hear as a chord.
# Each experiment keeps its ID as a section, and its old page now points
# here. P01 is [reference test 8](README.md#reference-tests). Pairs of tones
# are on [Shepard pairs](shepard-pairs.md); what the options do to the
# earlier experiments is on [Relative-pitch options](relative-pitch-options.md).
# How every experiment is set up is in
# [how the experiments work](README.md#how-the-experiments-work).
#
# Every table and figure that this page computes has the code that made it
# folded under it (**Code**), and the whole page is also a notebook,
# [notebooks/shepard-one-tone.ipynb](https://github.com/choyun1/sonore-infer/blob/main/notebooks/shepard-one-tone.ipynb)
# ([open in Colab](https://colab.research.google.com/github/choyun1/sonore-infer/blob/main/notebooks/shepard-one-tone.ipynb)),
# to rerun or change. The tables of the October P01 run and of P02, P05,
# and P06 are older runs written out by hand.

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
# - **One tone, dense spectra (P01).** On today's default model (30 Hz
#   floor), one harmonic source beats the whistles (one per component) at 8
#   of 10 tones, by 8 to 27 in [log odds](README.md#log-odds), and loses at
#   tones 6 and 7, by 5 and 8. Shepard's listeners hear one tone at every
#   step, so as reference test 8 this is a **miss**. The October run, with
#   the f0 floor at 87.5 Hz, had whistles winning at 7 of 10 tones, and the
#   octave its harmonic reading took was set by that floor.
# - **Minor-third control, dense spectra (P02).** The model hears it as one
#   low tone, by about 270 in log odds, where listeners hear a chord: the
#   contrast with P01 is backwards.
# - **One tone with sparse spectra and a 30 Hz floor (P05).** One harmonic
#   source beats the whistles by 26 to 55 at all 10 tones, as listeners hear
#   it. On tone 1 both options are needed. The reading is the component
#   between 52 and 104 Hz at every tone, so the circle has a jump between
#   tones 5 and 6.
# - **Minor-third control with the options (P06).** Still one low tone, by
#   about 100 over a chord of four tones: the octave tone is now right, the
#   control still wrong.

# %% [markdown]
# <a id="p01"></a>
#
# ## P01. One Shepard tone alone
#
# **Rerun** with sparse spectra and a 30 Hz floor: [P05](#p05).
# | Record | |
# | --- | --- |
# | Status | (page first committed 2026-10-18) first pass, one seed, all 10 tones; search on tone 1; rerun as the recipe P01 on the default model (2026-12-08 to 2026-12-09) |
# | Compared with | None in Cusimano et al.; listeners in Shepard (1964) §I |
# | Code | `src/sonore_infer/stimuli/shepard.py`, `tools/relative_pitch/one_tone.py`, `tools/relative_pitch/search_tone.py` |
# | Design | [relative pitch](../docs/design/relative-pitch.md), decisions P3, P4 and P7 |
#
# ### Question
#
# How does the unchanged model hear one Shepard tone: as one harmonic tone
# (and at which octave), as a set of whistles, or as a mix? Shepard's
# listeners hear one tone, not a chord [Shepard §I]. This decides what the
# pair experiments (P03, P04) compare, and whether the spectrum prior has to
# change first (decision P3 of relative-pitch.md). This experiment is
# [reference test 8](README.md#reference-tests).
#
# <a id="the-recipe-run"></a>
#
# ### The recipe run (2026-12-08 to 2026-12-09)
#
# The recipe `P01` (design model-library K1) fits the same hypotheses as
# the October run (described under [Setup](#setup) below) to each of the 10
# octave-spaced tones on today's default model, whose f0 and whistle
# frequency floor is 30 Hz, not 87.5 Hz: one harmonic source started at
# each component from 30 Hz up to 1300 Hz, and one whistle per component at
# or above 30 dB and 30 Hz (5 or 6 whistles). Each fit is run to
# convergence (up to 15000 steps), then 2000 variational steps and 128
# importance samples, seed 0. The full run took about a day on Cho's PC
# (from main at commit adf7559); its 10 outputs are in
# [`data/P01/full/`](data/P01/full/). The code below reads them back and
# redraws the table with the recipe's own analysis, the same code as
# `python -m sonore_infer analyze P01`.

# %%
import re

import matplotlib.pyplot as plt
from IPython.display import Audio, Markdown, display

from sonore_infer.model import Model
from sonore_infer.recipes import get
from sonore_infer.recipes import shepard_tone as p01
from sonore_infer.recipes.outputs import markdown, stored, stored_outputs
from sonore_infer.stimuli import shepard

recipe = get("P01")
model = Model.default()
ear = model.observation()
print(recipe.title)
print(f"{len(recipe.conditions)} tones x {len(recipe.seeds)} seed = {len(recipe.jobs())} jobs")

# %%
display(Markdown(markdown(stored(recipe))))

# %% [markdown]
# As [reference test 8](README.md#reference-tests) this is a **miss**:
# the test asks for one harmonic source preferred at every tone, and the
# whistles win at tones 6 and 7. With the 30 Hz floor the reading taken is
# the component between 59 and 110 Hz at every tone (left below), so, as in
# P05, the circle has a jump, between tones 6 and 7, where the reading
# drops from 110 to 59 Hz. The two losing tones are the two on either side
# of that jump. Shepard's listeners hear one
# tone at every step, and hear no such jump.

# %%
found = p01.by_tone(recipe, stored_outputs(recipe))
tones = sorted(found)
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.5))
left.plot(tones, [float(re.sub("^harmonic@", "", found[t][0])) for t in tones], marker="o")
left.set(xlabel="Tone", ylabel="f0 of the best reading (Hz)", title="P01: the reading heard", xticks=tones)
margins = [found[t][2] for t in tones]
right.bar(tones, margins, color=["tab:blue" if m > 0 else "tab:red" for m in margins])
right.axhline(0, color="gray", linewidth=0.8)
right.set(
    xlabel="Tone", ylabel="Log odds, harmonic over whistles", title="P01: one tone or whistles", xticks=tones
)
plt.tight_layout()

# %% [markdown]
# ### The stimuli, as the model's ear sees them
#
# Tones 1 and 6, as a listener hears them and as the model's ear sees them:
# a cochleagram, the level in dB in each of 64 frequency channels over time,
# next to the tone's components (Shepard's Eqs. 1 to 3).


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


fig, axes = plt.subplots(2, 2, figsize=(11, 6), gridspec_kw={"width_ratios": [1, 2]})
for row, step in zip(axes, [1, 6], strict=True):
    freqs, levels = shepard.components(step)
    row[0].stem(freqs, levels, basefmt=" ")
    row[0].set(xscale="log", xlabel="Component (Hz)", ylabel="Level (dB)", title=f"Tone {step}: components")
    waveform = p01.stimulus({"step": step})
    show(ear(waveform), f"Tone {step}: cochleagram", row[1])
    display(Markdown(f"Tone {step}:"), Audio(waveform.numpy(), rate=ear.fs))
plt.tight_layout()

# %% [markdown]
# ### Fit one tone yourself
#
# The same four steps the command line runs: the stimulus, the hypotheses,
# a fit of each, and the log odds of each harmonic reading over the
# whistles. Here on tone 6, with the readings limited to those up to 120 Hz
# (55 and 110 Hz) to keep it short, at the quick budget (100 fit steps, 32
# importance samples, 200 variational steps): a few minutes, and the
# numbers are rougher than the full run's. Use `recipe.inference` instead
# of `budget` for the full budget (several minutes per hypothesis).

# %% [slow]
budget = recipe.quick().inference
tone = {"step": 6, "highest": 120.0}
observed = ear(p01.stimulus(tone))
results = {}
for hypothesis in p01.hypotheses(tone, model):
    print(f"fitting {hypothesis.name}: {len(hypothesis.scene.sources)} source(s)")
    results[hypothesis.name] = p01.fit(hypothesis, observed, model, budget, seed=0)
p01.compare(results)

# %% [markdown]
# ### Change the model and refit
#
# `changed` makes a variant of the model, and `differences` lists what
# changed with the row of methods.md's Options table that describes it.
# Here the f0 and whistle-frequency floor goes back to Table A.2's 87.5 Hz,
# the model of the October run, so the 55 Hz reading is no longer offered
# and the whistles lose the components below 87.5 Hz. Edit the cell to try
# another option (for example `harmonic={"sparse_spectrum": True}` for
# sparse spectra, as in P05), or another tone.

# %% [slow]
variant = model.changed(sources={"frequency_floor_hz": None})
print(variant.differences())
changed = {
    h.name: p01.fit(h, variant.observation()(p01.stimulus(tone)), variant, budget, seed=0)
    for h in p01.hypotheses(tone, variant)
}
{"default": p01.compare(results), "floor 87.5 Hz": p01.compare(changed)}

# %% [markdown]
# <a id="the-october-run"></a>
#
# ### The October run (2026-10-18)
#
# #### Setup
#
# - **Stimuli.** Shepard's Eqs. 1–3 with his experiment's values: 10
#   components an octave apart under a raised-cosine envelope in dB over log
#   frequency, 22 to 56 dB, peak at 155.6 Hz; tones 1 to 10 step through the
#   octave in tenths. 125 ms, 10 ms ramps, 50 ms of silence each side
#   (0.225 s). Components above 5 kHz left out. Assumptions and departures
#   are listed in `shepard.py` (decision P6 of relative-pitch.md).
# - **Hypotheses** (decision P4 of relative-pitch.md), each fitted from a start built from the
#   stimulus:
#   - `harmonic@F`: one harmonic source with f0 started at component F, one
#     per octave reading from the lowest component above 87.5 Hz up to
#     1300 Hz. Its harmonics start at the stimulus's component levels, and
#     the harmonics the stimulus lacks 30 dB below the loudest.
#   - `whistles×N`: one whistle per component at or above 30 dB and above
#     87.5 Hz (4 or 5 whistles).
# - **The prior floor.** The f0 and whistle-frequency prior is uniform on 3
#   to 33.19 ERB number, 87.5 Hz to 8.0 kHz (Table A.2's range, as
#   everywhere else). No hypothesis can explain a component below 87.5 Hz.
#   The cochleagram reaches down to 20 Hz, so the tone's components between
#   20 and 87.5 Hz (2 or 3 per tone, up to 53 dB) are left unexplained by
#   every hypothesis. A first pass that started readings below the floor
#   gave −inf for them.
# - **Evidence.** Adam to convergence (up to 15000 steps, stop when the log
#   joint rises by less than 0.5 over 1000 steps), then 2000 [variational](README.md#variational)
#   steps and 128 importance samples; ranked by the variational importance
#   estimate plus the structure prior, as in
#   [B02](two-notes.md#b02). Where [importance sampling](README.md#importance-sampling) failed
#   (−inf), the ELBO is used and marked.
# - **Search.** The C03 search (`tools/grammar/search_scene.py`, unchanged,
#   wrapped to build Shepard tones) on tone 1, as a check that the
#   enumerated set is not missing a better structure.
#
# Model as B02: FFT cochleagram with BASS's gain, fixed kernels, likelihood SD
# 10 dB. One [seed](README.md#seed). Cloud CPU (4-core Xeon, 2.1 GHz); several runs shared it,
# so the times are rough.
#
# #### Model
#
# ![P01: the model, with its differences from the default marked](plots/models/P01.svg)
#
# How the model differs from the default (every quantity, its distribution, and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):
#
# - The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz.
#
# Everything else is as in the default model.
#
# #### Results
#
# ![One tone against whistles, and the reading heard, by tone; P01 and P05](plots/P05-shepard-one-tone.svg)
#
# *Left: the best one-harmonic reading's log posterior minus the whistles' (variational importance plus structure prior; the ELBO where importance failed). Right: that reading's f0. P05's line is the same with sparse spectra and a 30 Hz floor. Drawn by `tools/results_plots.py`.*
#
# Log posteriors are shifted by the likelihood's normalizing term, 4329.7
# for a 0.225 s tone (64 channels × 21 windows × 3.222), as on
# [C03](scene-grammar.md#c03); raw outputs in `data/P01/` are not shifted.
#
# | Tone | Best harmonic reading (start) | Its log posterior | Next octave up, relative | Whistles | Whistles, relative to the best harmonic |
# | --- | --- | --- | --- | --- | --- |
# | 1 | 155.6 Hz | −126.0 | −137.6 | 4 | **+9.3** |
# | 2 | 166.8 Hz | −136.8 | −140.7 | 4 | **+20.1** |
# | 3 | 89.4 Hz | −95.3 | −51.6 | 5 | −7.3 |
# | 4 | 95.8 Hz | −99.0 | −50.4 | 5 | −4.5 |
# | 5 | 102.7 Hz | −96.2 | −80.5 | 4 | −0.1 |
# | 6 | 110.0 Hz | −107.3 | −76.2 | 4 | **+9.1** |
# | 7 | 117.9 Hz | −109.7 | −89.9 | 4 | **+13.6** |
# | 8 | 126.4 Hz | −112.2 | −99.7 | 4 | **+14.5** |
# | 9 | 135.5 Hz | −118.7 | −114.0 | 4 | **+14.5** (ELBO) |
# | 10 | 145.2 Hz | −124.3 | −122.5 | 4 | **+10.1** |
#
# The effective sample size of the importance estimate is 1 to 4 for every
# best reading and every whistle set, and the ELBO differs from it by up to
# 10, so margins under about 10 are not resolved. The [Laplace](README.md#laplace) estimates
# agree in sign at 8 of 10 tones (`data/P01/step*.txt`).
#
# **Search on tone 1** (`data/P01/search_step1.txt`, 17 hypotheses, 29 min).
# The detector offered whistles at the four components and harmonic tones at
# 155, 309, and 77 Hz. Its best is a harmonic tone fitted to 310 Hz plus a
# whistle at 111 Hz, log posterior −88.9: 37 above the best enumerated
# reading (one tone at 155.6 Hz) and 28 above the four whistles.
#
# **Time per hypothesis**, fitted to convergence plus the variational fit:
# 86 to 247 s; 11 to 15 min per tone for 4 or 5 hypotheses.
#
# #### What the results show
#
# - **The octave the model hears is set by the prior floor, not by
#   Shepard's envelope.** The best reading is always the lowest component
#   above 87.5 Hz, 50 to 140 ahead of the next octave up in log posterior
#   (natural log; the [log odds](README.md#log-odds) of the two readings). It climbs from
#   89 Hz at tone 3 to 167 Hz at tone 2 and then drops an octave. Its log
#   posterior is best at tones 3 to 5 and worst at tones 1 and 2. Probably
#   (inferred, not tested) because at tones 1 and 2 a 53 dB component sits
#   just below the floor, unexplained, while at tones 3 to 5 the strongest
#   unexplained one is an octave lower and 5 to 7 dB weaker.
# - **One harmonic tone is not clearly preferred.** Whistles (one whistle
#   per component) win by 9 to 20 in log odds at 7 of 10 tones, and the two are within the estimates' noise at tones 3
#   to 5. Shepard's listeners hear one tone at every step.
# - **The search finds a better mix than either.** On tone 1, a tone at
#   310 Hz plus a whistle at 111 Hz beats both enumerated hypotheses by about
#   30. So the enumerated set of decision P4 (relative-pitch.md) misses the model's preferred reading,
#   at least on tone 1.
# - **Energy below 87.5 Hz is unexplained by construction.** It costs every
#   hypothesis about equally on a tone, so it does not change the rankings
#   within a tone, but it changes which octave is read and makes tones
#   differ from each other. A pair experiment (P03) would inherit this.
# - **Not checked here:** other seeds and other tones in the search. A lower
#   prior floor (30 Hz) and a sparse-spectrum prior (decision P3 (B) of relative-pitch.md)
#   together were run as [P05](#p05): one tone
#   then wins at all 10 tones. The 30 Hz floor alone, which is the default
#   since 2026-11-06, is [the recipe run](#the-recipe-run) above.
# - As [reference test 8](README.md#reference-tests) this is a **miss**:
#   the pass rule asks for one harmonic source preferred over separate
#   whistles, as Shepard's listeners hear one tone, and here whistles win at
#   7 of 10 tones. On today's default model it is still a miss, at 2 of 10
#   tones ([the recipe run](#the-recipe-run) above).
#
# #### Reproduce
#
# Rebuilt on 2026-11-01 from the settings the outputs' headers and this experiment's
# setup record; the commands themselves were not recorded at the time and
# have not been rerun. One tone per output file:
#
# ```
# for n in 1 2 3 4 5 6 7 8 9 10; do
#     python tools/relative_pitch/one_tone.py --steps-of-circle $n > step$n.txt
# done
# python tools/relative_pitch/search_tone.py shepard:1 > search_step1.txt
# ```

# %% [markdown]
# <a id="p02"></a>
#
# ## P02. Octave against minor-third spacing
#
# **Rerun** with sparse spectra and a 30 Hz floor: [P06](#p06).
# | Record | |
# | --- | --- |
# | Status | (page first committed 2026-10-18) first pass, one seed, tones 1 and 4; search on tone 1 |
# | Compared with | None in Cusimano et al.; listeners in Shepard (1964) §V |
# | Code | As [P01](#p01), with `--minor-third` |
# | Design | [relative pitch](../docs/design/relative-pitch.md), decisions P3, P4 and P7 |
#
# ### Question
#
# Shepard's control: the same envelope with components a minor third apart
# instead of an octave sounds like a chord, while the octave-spaced tone
# sounds like one tone [Shepard §V]. Does the model tell the two apart the
# same way?
#
# ### Setup
#
# As [P01](#p01), with 4 components per octave (40, of which
# those up to 5 kHz are kept) under the same envelope. Hypotheses: one
# harmonic source per component reading from the lowest above 87.5 Hz (up to
# 1300 Hz at tone 1, 200 Hz at tone 4), and one whistle per component at or
# above 30 dB and above 87.5 Hz (17 whistles). Tone 1's harmonic readings
# and its whistles ran separately, because a container restart stopped the
# first run (`data/P02/step1_harmonics.txt`, `step1_whistles.txt`). The
# search ran on tone 1.
#
# Log posteriors are shifted by 4329.7, as on P01. Importance sampling failed
# (−inf) for every 17-whistle fit, so the whistles are compared by the [ELBO](README.md#variational),
# a lower bound.
#
# ### Model
#
# ![P02: the model, with its differences from the default marked](plots/models/P02.svg)
#
# How the model differs from the default (every quantity, its distribution, and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):
#
# - The floor of the mean frequency at 87.5 Hz (BASS's 3 Cams), not 30 Hz.
#
# Everything else is as in the default model.
#
# ### Results
#
# | Tone | Best harmonic reading (start) | Its log posterior | Next reading, a minor third up, relative | 17 whistles, relative (ELBO) |
# | --- | --- | --- | --- | --- |
# | 1 | 92.5 Hz | −100.6 | −8.5 | −279.0 |
# | 4 | 95.8 Hz | −96.0 | −10.3 | −270.0 |
#
# At tone 1 the whistles fit 727 better at their modes (log joint) than
# the best harmonic reading, but their 850 parameters lose about
# 960 in the [Laplace](README.md#laplace) volume term and 52.5 in the structure prior
# (`data/P02/step1_*.txt`). The Laplace estimates give the same margins
# within 15.
#
# **Search on tone 1** (`data/P02/search_step1.txt`, 12 hypotheses, 30 min).
# Its best is one harmonic tone fitted to 97 Hz alone, log posterior −95.4,
# 5.2 above the enumerated reading at 92.5 Hz. Two whistles (305 and
# 113 Hz) came out 99 below it.
#
# ### What the results show
#
# - **The model gets Shepard's contrast backwards.** It hears the
#   minor-third complex as one low tone, by about 270, and the octave
#   complex ([P01](#p01)) as whistles or a tone plus a
#   whistle. Listeners hear the octave complex as one tone and the
#   minor-third complex as a chord.
# - **Why, in the model's terms (inferred).** A harmonic tone at about
#   90 Hz puts harmonics in most of the cochleagram channels the dense
#   minor-third components excite, and the harmonic spectrum prior
#   (σ 11.8 dB, ℓ 4.7 ERB) lets it shape them under the envelope cheaply. An octave-only complex leaves most of a harmonic
#   tone's harmonics absent, which that prior penalizes, so whistles compete.
#   Each whistle adds its own parameters and source prior, so 17 whistles
#   lose.
# - **This bears on decision P3.** Decision P3 (A) of relative-pitch.md kept the spectrum prior
#   unchanged as a prediction, to be revisited with these numbers. Options
#   are (B) sparse harmonic spectra or (C) a shorter spectrum lengthscale;
#   the 87.5 Hz floor of the f0 prior is a separate question.
# - **Not checked:** other seeds and tones, and whether 17 whistles lose by
#   as much when their importance estimate succeeds.
#
# ### Reproduce
#
# Rebuilt on 2026-11-01 from the settings the outputs' headers and this experiment's
# setup record; the commands themselves were not recorded at the time and
# have not been rerun. Tone 1's readings and whistles ran as two jobs (see Setup):
#
# ```
# python tools/relative_pitch/one_tone.py --minor-third --steps-of-circle 1 --only harmonic > step1_harmonics.txt
# python tools/relative_pitch/one_tone.py --minor-third --steps-of-circle 1 --only whistles > step1_whistles.txt
# python tools/relative_pitch/one_tone.py --minor-third --steps-of-circle 4 --highest 200 > step4.txt
# python tools/relative_pitch/search_tone.py shepard:1:minor_third > search_step1.txt
# ```
#
# <a id="p05"></a>
#
# ## P05. One Shepard tone, sparse spectra and a 30 Hz floor
#
# | Record | |
# | --- | --- |
# | Status | (page first committed 2026-10-20) first pass, one seed, all 10 tones |
# | Compared with | None in Cusimano et al.; listeners in Shepard (1964) §I |
# | Code | `src/sonore_infer/stimuli/shepard.py`, `tools/relative_pitch/one_tone.py`, `tools/relative_pitch/combine_starts.py` |
# | Design | [relative pitch prior](../docs/design/relative-pitch-prior.md), decisions P10 to P14 |
#
# ### Question
#
# [P01](#p01) again, with the two options of the relative
# pitch prior design: each harmonic of a harmonic source may be absent
# (decisions P10 and P11 of relative-pitch-prior.md), and the f0 and whistle-frequency floor is 30 Hz
# instead of 87.5 Hz (decision P12 of relative-pitch-prior.md). Does the model now hear one Shepard tone
# as one tone, as Shepard's listeners do [Shepard §I], and what sets the
# octave it reads?
#
# ### Setup
#
# As [P01](#p01), except:
#
# - **Model options.** `Harmonic(sparse_spectrum=True, frequency_floor_hz=30)`
#   and `Whistle(frequency_floor_hz=30)`. Each harmonic's level is the
#   spectrum GP plus an offset whose prior is a two-part mixture: present,
#   N(0, 1 dB), or absent, N(−40, 10 dB), with the label summed out; the
#   probability of present is inferred per source, with a Beta(1, 1) prior.
# - **Hypotheses.** `harmonic@F` for every component from 30 Hz up to
#   350 Hz; `harmonic@F+whistle@F/2`, the search's best structure on P01's
#   tone 1, for the same readings; and one whistle per component at or above
#   30 dB and 30 Hz (5 or 6 whistles).
# - **Two starts per harmonic source.** One puts the spectrum GP through the
#   stimulus's levels with the harmonics the stimulus lacks marked absent;
#   the other has every harmonic present, as on P01. They reach different
#   modes, so each mode gets its own [evidence](README.md#evidence) estimate, and a hypothesis's
#   log posterior is the log-sum-exp of its distinct modes
#   (`combine_starts.py`; modes whose log joints agree within 1 count once).
#   Keeping only the mode with the higher log joint, as a first pass did,
#   lost up to 60 (tone 1, `harmonic@38.9`).
#
# Model as B02: FFT cochleagram with BASS's gain, fixed kernels, likelihood SD
# 10 dB; sonore 0.6.0. One [seed](README.md#seed). Cloud CPU (4-core Xeon, 2.1 GHz), 4 fits at
# a time; 130 fits took 189 to 922 s each.
#
# ### Model
#
# ![P05: the model, with its differences from the default marked](plots/models/P05.svg)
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
# ![One tone against whistles, and the reading heard, by tone; P01 and P05](plots/P05-shepard-one-tone.svg)
#
# *Left: the best one-harmonic reading's log posterior minus the whistles' (P05's from `combined.txt`, both starts combined). Right: that reading's f0. Drawn by `tools/results_plots.py`.*
#
# Log posteriors are shifted by 4329.7, as on P01. All per-tone values are in
# `data/P05/combined.txt`, made by
# `python tools/relative_pitch/combine_starts.py results/data/P05/*.txt`.
#
# | Tone | Best (one harmonic source at) | Its log posterior | Next octave, relative | Best tone + whistle, relative | Whistles, relative |
# | --- | --- | --- | --- | --- | --- |
# | 1 | 77.8 Hz | −65.4 | −11.3 (38.9 Hz) | −2.1 | −50.6 |
# | 2 | 83.4 Hz | −64.2 | −15.2 (41.7 Hz) | −8.1 | −54.6 |
# | 3 | 89.4 Hz | −67.3 | −6.0 (44.7 Hz) | −8.3 | −48.4 (ELBO) |
# | 4 | 95.8 Hz | −70.2 | −4.8 (47.9 Hz) | −6.0 | −48.6 |
# | 5 | 102.7 Hz | −71.9 | −1.2 (51.3 Hz) | −4.4 | −31.8 |
# | 6 | 55.0 Hz | −72.9 | −4.3 (110.0 Hz) | −6.2 | −30.0 |
# | 7 | 59.0 Hz | −73.6 | −9.0 (117.9 Hz) | −6.3 | −26.4 |
# | 8 | 63.2 Hz | −69.8 | −16.8 (126.4 Hz) | −5.8 | −50.1 (ELBO) |
# | 9 | 67.7 Hz | −69.9 | −17.1 (33.9 Hz) | −7.1 | −42.9 (ELBO) |
# | 10 | 72.6 Hz | −71.8 | −12.5 (36.3 Hz) | −7.8 | −49.8 |
#
# "Next octave" is the best other single reading, an octave below or above.
# At every tone the best mode of the best reading is the sparse one (the
# start with missing harmonics marked absent); the mode with every harmonic
# present is 26 to 42 lower.
#
# The effective sample size of the importance estimates is 1 to 4 for most
# fits, as on P01, so margins under about 10 are not resolved.
#
# **The four combinations on tone 1** (`data/P05/tone1-combinations/`, run
# before the second start was added: the sparse runs there have the sparse
# start only, which is the better mode for every reading on this tone).
#
# | Spectrum prior, floor | Best enumerated | Its log posterior | Best one harmonic source | Whistles |
# | --- | --- | --- | --- | --- |
# | GP, 87.5 Hz ([P01](#p01)) | 4 whistles | −116.7 | 155.6 Hz, −126.0 | −116.7 |
# | GP, 30 Hz | tone at 311.2 Hz + whistle at 155.6 Hz | −91.4 | 77.8 Hz, −93.6 | −116.0 |
# | Sparse, 87.5 Hz | tone at 311.2 Hz + whistle at 155.6 Hz | −94.7 | 155.6 Hz, −108.1 | −116.7 |
# | Sparse, 30 Hz | one tone at 77.8 Hz | −65.4 | 77.8 Hz, −65.4 | −116.0 |
#
# P01 had no tone-plus-whistle hypotheses; its search found one at −88.9.
#
# ### What the results show
#
# - **With both options the model hears one tone at every step**, as
#   Shepard's listeners do [Shepard §I]. One harmonic source beats the
#   whistles by 26 to 55 at all 10 tones (P01: whistles won at 7). A tone plus
#   a whistle comes 2 to 8 behind, within the estimates' noise.
# - **Both options are needed, at least on tone 1.** Either alone leaves a
#   tone plus a whistle best, about 26 to 29 below the one tone that both
#   together give.
# - **The floor no longer sets the octave.** The reading is the one component
#   between 52 and 104 Hz at every tone. Where a lower component lies above
#   30 Hz (tones 1 to 5 and 8 to 10), reading it loses by 1.2 to 17. So the reading climbs from 78 Hz at tone 1 to
#   103 Hz at tone 5 and then drops an octave to 55 Hz at tone 6. Within one
#   octave the circle still has a jump, now between tones 5 and 6 instead of
#   between tones 2 and 3. At tones 5 and 6 the two octaves are within 1.2
#   and 4.3, not resolved. What sets the 52 to 104 Hz octave is not
#   established (not tested).
# - **The two starts matter.** For the octave complex the mode with missing
#   harmonics marked absent wins by 26 to 42; for the minor-third complex
#   ([P06](#p06)) the mode with every harmonic
#   present wins. Scoring only the mode with the higher log joint would have
#   picked the wrong one for some readings.
# - **Not checked:** other seeds; the search with the options; whether a
#   pair of tones (P03) is heard to move in Shepard's direction, given the
#   jump between tones 5 and 6.
#
# ### Reproduce
#
# Rebuilt on 2026-11-01 from the settings the outputs' headers and this experiment's
# setup record; the commands themselves were not recorded at the time and
# have not been rerun. The committed outputs hold one hypothesis per file
# (`--only LABEL --exact`), run four at a time. Files without a suffix come
# from an earlier version of the tool that kept only the start with the
# higher log joint; the `__s1` files rerun one start (`--start`). Today's
# tool fits both starts in one run, so one command per tone gives the same
# fits:
#
# ```
# for n in 1 2 3 4 5 6 7 8 9 10; do
#     python tools/relative_pitch/one_tone.py --steps-of-circle $n --sparse-spectrum --floor 30 \
#         --mixed --highest 350 > oct$n.txt
# done
# python tools/relative_pitch/combine_starts.py results/data/P05/*.txt
# ```
#
# <a id="p06"></a>
#
# ## P06. Octave against minor-third spacing, sparse spectra and a 30 Hz floor
#
# | Record | |
# | --- | --- |
# | Status | (page first committed 2026-10-20) first pass, one seed, tones 1 and 4 |
# | Compared with | None in Cusimano et al.; listeners in Shepard (1964) §V |
# | Code | As [P05](#p05), with `--minor-third` |
# | Design | [relative pitch prior](../docs/design/relative-pitch-prior.md), decisions P10 to P14 |
#
# ### Question
#
# [P02](#p02) again, with the options of
# [P05](#p05). With them the model hears the
# octave-spaced tone as one tone. Does it now hear the minor-third control
# as a chord, as Shepard's listeners do [Shepard §V]?
#
# ### Setup
#
# As [P05](#p05), with 4 components per octave.
# Hypotheses:
#
# - `harmonic@F` for every component from 30 Hz up to 200 Hz (11 readings).
# - `chord×4`: a chord of four harmonic sources, one at each of the four
#   lowest readings (32.7 to 55.0 Hz at tone 1, 33.9 to 57.0 Hz at tone 4).
#   With sparse spectra each can keep only its own octave-spaced components,
#   so the four together are four Shepard-like tones a minor third apart.
# - One whistle per component at or above 30 dB and 30 Hz (23 whistles).
#
# Each harmonic source has the two starts of P05, and each mode is scored
# separately (`combine_starts.py`). 50 fits took 158 to 2046 s each; a
# chord took about 30 min per start.
#
# ### Model
#
# ![P06: the model, with its differences from the default marked](plots/models/P06.svg)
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
# Log posteriors shifted by 4329.7, as on P01. All values in
# `data/P06/combined.txt`.
#
# | Tone | Best (one harmonic source at) | Its log posterior | Next best reading, relative | Chord of 4, relative | 23 whistles, relative |
# | --- | --- | --- | --- | --- | --- |
# | 1 | 92.5 Hz | −105.5 | −0.3 (77.8 Hz) | −101.2 (ELBO) | −453.0 |
# | 4 | 95.8 Hz | −98.9 | −4.5 (80.6 Hz) | −113.7 (ELBO) | −420.8 (ELBO) |
#
# Importance sampling failed (−inf) for both chords, so they are compared by
# the [ELBO](README.md#variational), a lower bound. Their better mode is the one with every harmonic
# present at the start; the other is about 90 lower.
#
# For every single reading from about 46 Hz up, the better mode is the one
# with every harmonic present, the reverse of P05; for the two lowest readings
# (about 33 and 40 Hz) it is the sparse one. At tone 1 the sparse start alone gives 65.4 Hz
# at −140.1 (`data/P06/tone1-combinations/mt_sparse_30.txt`), 35 below the
# dense mode's best.
#
# **The four combinations on tone 1** (`data/P06/tone1-combinations/`; the
# sparse runs there have the sparse start only):
#
# | Spectrum prior, floor | Best reading | Its log posterior | Whistles |
# | --- | --- | --- | --- |
# | GP, 87.5 Hz ([P02](#p02)) | 92.5 Hz | −100.6 | −379.6 (ELBO, 17 whistles) |
# | GP, 30 Hz | 92.5 Hz | −99.9 | −558.5 (23 whistles) |
# | Sparse, 87.5 Hz | 110.0 Hz | −152.9 | −398.1 (ELBO, 17 whistles) |
# | Sparse, 30 Hz | 65.4 Hz | −140.1 | −558.5 (23 whistles) |
#
# The sparse-start-only runs fit the minor-third complex 40 to 52 worse than
# the GP, which is what led to the second start.
#
# ### What the results show
#
# - **The model still gets Shepard's contrast half backwards.** It now hears
#   the octave complex as one tone ([P05](#p05)), as
#   listeners do, but it still hears the minor-third complex as one low tone,
#   by about 100 over a chord of four tones and 420 over whistles. Listeners
#   hear a chord [Shepard §V].
# - **Why, in the model's terms (inferred, not tested).** One harmonic source
#   at about 90 Hz has a harmonic near most of the minor-third components,
#   and with every harmonic present its spectrum GP shapes them under the
#   envelope cheaply. Four sources pay four source priors and four sets of
#   latents for about the same fit. Nothing in the options makes a chord
#   cheaper than one dense tone.
# - **The sparse prior costs a dense tone little.** At tone 1 the best
#   reading is 5.6 lower with the sparse options than with the GP alone
#   (−105.5 against −99.9), the price of the presence latents.
# - **Not checked:** other seeds and tones; whether a chord of Shepard-like
#   tones would win against one tone with a different chord structure (for
#   example, three sources); the search with the options.
#
# ### Reproduce
#
# Rebuilt on 2026-11-01 from the settings the outputs' headers and this experiment's
# setup record; the commands themselves were not recorded at the time and
# have not been rerun. As on [P05](#p05), the committed outputs
# hold one hypothesis per file:
#
# ```
# for n in 1 4; do
#     python tools/relative_pitch/one_tone.py --minor-third --steps-of-circle $n --sparse-spectrum \
#         --floor 30 --chord --highest 200 > mt$n.txt
# done
# python tools/relative_pitch/combine_starts.py results/data/P06/mt*.txt
# # the four combinations on tone 1 (sparse start only, see above)
# python tools/relative_pitch/one_tone.py --minor-third --steps-of-circle 1 --floor 30 --highest 200 > mt_gp_30.txt
# python tools/relative_pitch/one_tone.py --minor-third --steps-of-circle 1 --sparse-spectrum --floor 30 --highest 200 --start 1 > mt_sparse_30.txt
# python tools/relative_pitch/one_tone.py --minor-third --steps-of-circle 1 --sparse-spectrum --highest 200 --start 1 > mt_sparse_87.txt
# ```
#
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
# <a id="p01-listen"></a>
#
# ### P01. One Shepard tone alone
#
# The cochleagrams are colored up to 76 dB, 20 dB above the envelope's 56 dB peak.
#
# #### Stimuli
#
# Shepard's tones 1 to 10 with octave spacing, each 0.225 s (125 ms tone, 50 ms of silence each side).
#
# | Tone | Cochleagram | Listen |
# | --- | --- | --- |
# | Tone 1 | ![tone1-stimulus](sounds/P01/tone1-stimulus.svg) | [tone1-stimulus.flac](sounds/P01/tone1-stimulus.flac) |
# | Tone 2 | ![tone2-stimulus](sounds/P01/tone2-stimulus.svg) | [tone2-stimulus.flac](sounds/P01/tone2-stimulus.flac) |
# | Tone 3 | ![tone3-stimulus](sounds/P01/tone3-stimulus.svg) | [tone3-stimulus.flac](sounds/P01/tone3-stimulus.flac) |
# | Tone 4 | ![tone4-stimulus](sounds/P01/tone4-stimulus.svg) | [tone4-stimulus.flac](sounds/P01/tone4-stimulus.flac) |
# | Tone 5 | ![tone5-stimulus](sounds/P01/tone5-stimulus.svg) | [tone5-stimulus.flac](sounds/P01/tone5-stimulus.flac) |
# | Tone 6 | ![tone6-stimulus](sounds/P01/tone6-stimulus.svg) | [tone6-stimulus.flac](sounds/P01/tone6-stimulus.flac) |
# | Tone 7 | ![tone7-stimulus](sounds/P01/tone7-stimulus.svg) | [tone7-stimulus.flac](sounds/P01/tone7-stimulus.flac) |
# | Tone 8 | ![tone8-stimulus](sounds/P01/tone8-stimulus.svg) | [tone8-stimulus.flac](sounds/P01/tone8-stimulus.flac) |
# | Tone 9 | ![tone9-stimulus](sounds/P01/tone9-stimulus.svg) | [tone9-stimulus.flac](sounds/P01/tone9-stimulus.flac) |
# | Tone 10 | ![tone10-stimulus](sounds/P01/tone10-stimulus.svg) | [tone10-stimulus.flac](sounds/P01/tone10-stimulus.flac) |
#
#
# #### Fits, tone 1
#
# Tone 1's best harmonic reading and its whistles, fitted exactly as in this experiment (`tools/relative_pitch/one_tone.py --paper-floor`: Adam to convergence, 2000 variational steps, seed 0). Both reproduce `data/P01/step1.txt` to the printed digit. Each fit took about 3 min on one thread of the cloud machine.
#
# There are two posterior draws per hypothesis: two of the variational [evidence](README.md#evidence)'s 256 importance draws, picked with probability proportional to their weights. The weights' effective sample size (1 / Σ w², how many equally weighted draws they are worth) is given with each hypothesis; where it is near 1, both picks are often the same draw.
#
# ##### One harmonic source at 155.6 Hz
#
# The best harmonic reading: one harmonic tone, f0 started at the component at 155.6 Hz. Log posterior −126.0 (variational importance plus the structure prior, shifted by 4329.7 as in Results). Effective sample size 2.2 of 256, both picks the same draw.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Best fit | ![tone1-harmonic155.6-fit](sounds/P01/tone1-harmonic155.6-fit.svg) | [tone1-harmonic155.6-fit.flac](sounds/P01/tone1-harmonic155.6-fit.flac) |
# | Posterior draw 1 | ![tone1-harmonic155.6-posterior-0](sounds/P01/tone1-harmonic155.6-posterior-0.svg) | [tone1-harmonic155.6-posterior-0.flac](sounds/P01/tone1-harmonic155.6-posterior-0.flac) |
# | Posterior draw 2 | ![tone1-harmonic155.6-posterior-1](sounds/P01/tone1-harmonic155.6-posterior-1.svg) | [tone1-harmonic155.6-posterior-1.flac](sounds/P01/tone1-harmonic155.6-posterior-1.flac) |
#
# ##### Four whistles
#
# One whistle per component at or above 30 dB and above 87.5 Hz; the model's best on tone 1, by 9.3. Log posterior −116.7 (variational importance plus the structure prior, shifted by 4329.7 as in Results). Effective sample size 1.0 of 256, both picks the same draw.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Best fit | ![tone1-whistlesx4-fit](sounds/P01/tone1-whistlesx4-fit.svg) | [tone1-whistlesx4-fit.flac](sounds/P01/tone1-whistlesx4-fit.flac) |
# | Best fit: w0 alone | ![tone1-whistlesx4-fit-w0](sounds/P01/tone1-whistlesx4-fit-w0.svg) | [tone1-whistlesx4-fit-w0.flac](sounds/P01/tone1-whistlesx4-fit-w0.flac) |
# | Best fit: w1 alone | ![tone1-whistlesx4-fit-w1](sounds/P01/tone1-whistlesx4-fit-w1.svg) | [tone1-whistlesx4-fit-w1.flac](sounds/P01/tone1-whistlesx4-fit-w1.flac) |
# | Best fit: w2 alone | ![tone1-whistlesx4-fit-w2](sounds/P01/tone1-whistlesx4-fit-w2.svg) | [tone1-whistlesx4-fit-w2.flac](sounds/P01/tone1-whistlesx4-fit-w2.flac) |
# | Best fit: w3 alone | ![tone1-whistlesx4-fit-w3](sounds/P01/tone1-whistlesx4-fit-w3.svg) | [tone1-whistlesx4-fit-w3.flac](sounds/P01/tone1-whistlesx4-fit-w3.flac) |
# | Posterior draw 1 | ![tone1-whistlesx4-posterior-0](sounds/P01/tone1-whistlesx4-posterior-0.svg) | [tone1-whistlesx4-posterior-0.flac](sounds/P01/tone1-whistlesx4-posterior-0.flac) |
# | Posterior draw 2 | ![tone1-whistlesx4-posterior-1](sounds/P01/tone1-whistlesx4-posterior-1.svg) | [tone1-whistlesx4-posterior-1.flac](sounds/P01/tone1-whistlesx4-posterior-1.flac) |
#
# #### Prior draws
#
# Twelve scenes drawn from the prior of each hypothesis above, with tone 1's sources, seeds 0 to 11, not chosen. Could not be rendered: one harmonic source at 155.6 Hz seed 9. The first three of each are given as sounds; turn-downs to avoid clipping are noted.
#
# One harmonic source at 155.6 Hz:
#
# ![prior draws, one harmonic source at 155.6 Hz](sounds/P01/prior-harmonic155.6-sheet.svg)
#
# Four whistles:
#
# ![prior draws, four whistles](sounds/P01/prior-whistlesx4-sheet.svg)
#
# | Prior draw | One harmonic source at 155.6 Hz | Four whistles |
# | --- | --- | --- |
# | Seed 0 | [prior-harmonic155.6-0.flac](sounds/P01/prior-harmonic155.6-0.flac) | [prior-whistlesx4-0.flac](sounds/P01/prior-whistlesx4-0.flac) (turned down 18.7 dB) |
# | Seed 1 | [prior-harmonic155.6-1.flac](sounds/P01/prior-harmonic155.6-1.flac) | [prior-whistlesx4-1.flac](sounds/P01/prior-whistlesx4-1.flac) (turned down 19.1 dB) |
# | Seed 2 | [prior-harmonic155.6-2.flac](sounds/P01/prior-harmonic155.6-2.flac) | [prior-whistlesx4-2.flac](sounds/P01/prior-whistlesx4-2.flac) |
#
# Made by `tools/samples/shepard_tone_samples.py --paper-floor` (`--stimuli`, `--priors`, then one process per hypothesis with `--only`) and `tools/samples/listen_tables.py P01` for the tables; the files and manifests are in [`sounds/P01/`](sounds/P01/).
#
# <a id="p02-listen"></a>
#
# ### P02. Octave against minor-third spacing
#
# The cochleagrams are colored up to 76 dB, 20 dB above the envelope's 56 dB peak.
#
# #### Stimuli
#
# Tones 1 to 10 with minor-third spacing (4 components per octave), each 0.225 s.
#
# | Tone | Cochleagram | Listen |
# | --- | --- | --- |
# | Tone 1 | ![tone1-stimulus](sounds/P02/tone1-stimulus.svg) | [tone1-stimulus.flac](sounds/P02/tone1-stimulus.flac) |
# | Tone 2 | ![tone2-stimulus](sounds/P02/tone2-stimulus.svg) | [tone2-stimulus.flac](sounds/P02/tone2-stimulus.flac) |
# | Tone 3 | ![tone3-stimulus](sounds/P02/tone3-stimulus.svg) | [tone3-stimulus.flac](sounds/P02/tone3-stimulus.flac) |
# | Tone 4 | ![tone4-stimulus](sounds/P02/tone4-stimulus.svg) | [tone4-stimulus.flac](sounds/P02/tone4-stimulus.flac) |
# | Tone 5 | ![tone5-stimulus](sounds/P02/tone5-stimulus.svg) | [tone5-stimulus.flac](sounds/P02/tone5-stimulus.flac) |
# | Tone 6 | ![tone6-stimulus](sounds/P02/tone6-stimulus.svg) | [tone6-stimulus.flac](sounds/P02/tone6-stimulus.flac) |
# | Tone 7 | ![tone7-stimulus](sounds/P02/tone7-stimulus.svg) | [tone7-stimulus.flac](sounds/P02/tone7-stimulus.flac) |
# | Tone 8 | ![tone8-stimulus](sounds/P02/tone8-stimulus.svg) | [tone8-stimulus.flac](sounds/P02/tone8-stimulus.flac) |
# | Tone 9 | ![tone9-stimulus](sounds/P02/tone9-stimulus.svg) | [tone9-stimulus.flac](sounds/P02/tone9-stimulus.flac) |
# | Tone 10 | ![tone10-stimulus](sounds/P02/tone10-stimulus.svg) | [tone10-stimulus.flac](sounds/P02/tone10-stimulus.flac) |
#
#
# #### Fits, tone 1
#
# Tone 1's best harmonic reading, fitted exactly as in this experiment (`tools/relative_pitch/one_tone.py --minor-third --paper-floor`). The rerun gives a variational importance estimate of −4428.9 against −4428.4 in `data/P02/step1_harmonics.txt` (ELBO and Laplace the same to the printed digit; the importance estimate rests on about 2 effective draws). The 17 whistles are not fitted here: their importance estimate failed in this experiment and they lose by about 270. The fit took 4 min on one thread of the cloud machine.
#
# There are two posterior draws per hypothesis: two of the variational [evidence](README.md#evidence)'s 256 importance draws, picked with probability proportional to their weights. The weights' effective sample size (1 / Σ w², how many equally weighted draws they are worth) is given with each hypothesis; where it is near 1, both picks are often the same draw.
#
# ##### One harmonic source at 92.5 Hz
#
# The best reading: one harmonic tone at 92.5 Hz, which the model hears for the minor-third complex where listeners hear a chord. Log posterior −101.1 (variational importance plus the structure prior, shifted by 4329.7 as in Results). Effective sample size 1.9 of 256.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Best fit | ![tone1-harmonic92.5-fit](sounds/P02/tone1-harmonic92.5-fit.svg) | [tone1-harmonic92.5-fit.flac](sounds/P02/tone1-harmonic92.5-fit.flac) |
# | Posterior draw 1 | ![tone1-harmonic92.5-posterior-0](sounds/P02/tone1-harmonic92.5-posterior-0.svg) | [tone1-harmonic92.5-posterior-0.flac](sounds/P02/tone1-harmonic92.5-posterior-0.flac) |
# | Posterior draw 2 | ![tone1-harmonic92.5-posterior-1](sounds/P02/tone1-harmonic92.5-posterior-1.svg) | [tone1-harmonic92.5-posterior-1.flac](sounds/P02/tone1-harmonic92.5-posterior-1.flac) |
#
# #### Prior draws
#
# Twelve scenes drawn from the prior of each hypothesis above, with tone 1's sources, [seeds](README.md#seed) 0 to 11, not chosen. Could not be rendered: one harmonic source at 92.5 Hz seed 9. The first three of each are given as sounds; turn-downs to avoid clipping are noted.
#
# One harmonic source at 92.5 Hz:
#
# ![prior draws, one harmonic source at 92.5 Hz](sounds/P02/prior-harmonic92.5-sheet.svg)
#
# | Prior draw | One harmonic source at 92.5 Hz |
# | --- | --- |
# | Seed 0 | [prior-harmonic92.5-0.flac](sounds/P02/prior-harmonic92.5-0.flac) |
# | Seed 1 | [prior-harmonic92.5-1.flac](sounds/P02/prior-harmonic92.5-1.flac) (turned down 0.4 dB) |
# | Seed 2 | [prior-harmonic92.5-2.flac](sounds/P02/prior-harmonic92.5-2.flac) |
#
# Made by `tools/samples/shepard_tone_samples.py --minor-third --paper-floor` (`--stimuli`, `--priors`, then `--only harmonic@92.5`) and `tools/samples/listen_tables.py P02` for the tables; the files and manifests are in [`sounds/P02/`](sounds/P02/).
#
# <a id="p05-listen"></a>
#
# ### P05. One Shepard tone, sparse spectra and a 30 Hz floor
#
# The cochleagrams are colored up to 76 dB, 20 dB above the envelope's 56 dB peak.
#
# #### Stimuli
#
# The stimuli are [P01's](#p01-listen): tones 1 to 10 with octave spacing.
#
# #### Fits, tone 1
#
# Tone 1's best reading, the best tone plus a whistle, and the whistles, each fitted exactly as in this experiment (`tools/relative_pitch/one_tone.py --sparse-spectrum`, with `--mixed` for the tone plus whistle, 30 Hz floor). With sparse spectra each harmonic hypothesis has two starts, each fitted and scored on its own; both starts' log posteriors reproduce the modes in `data/P05/combined.txt` to the printed digit. Each fit took 3 to 5 min on one thread of the cloud machine.
#
# There are two posterior draws per hypothesis: two of the [variational](README.md#variational) evidence's 256 importance draws, picked with probability proportional to their weights. The weights' effective sample size (1 / Σ w², how many equally weighted draws they are worth) is given with each hypothesis; where it is near 1, both picks are often the same draw.
#
# ##### One harmonic source at 77.8 Hz
#
# The best reading: one harmonic tone at 77.8 Hz with sparse harmonics. Log posterior −65.4 (variational importance plus the structure prior, shifted by 4329.7 as in Results). The other start's mode scores −91.2; the rendered fit is start 1's. Effective sample size 7.0 of 256.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Best fit | ![tone1-harmonic77.8-fit](sounds/P05/tone1-harmonic77.8-fit.svg) | [tone1-harmonic77.8-fit.flac](sounds/P05/tone1-harmonic77.8-fit.flac) |
# | Posterior draw 1 | ![tone1-harmonic77.8-posterior-0](sounds/P05/tone1-harmonic77.8-posterior-0.svg) | [tone1-harmonic77.8-posterior-0.flac](sounds/P05/tone1-harmonic77.8-posterior-0.flac) |
# | Posterior draw 2 | ![tone1-harmonic77.8-posterior-1](sounds/P05/tone1-harmonic77.8-posterior-1.svg) | [tone1-harmonic77.8-posterior-1.flac](sounds/P05/tone1-harmonic77.8-posterior-1.flac) |
#
# ##### A harmonic source at 155.6 Hz plus a whistle at 77.8 Hz
#
# The structure the scene search found best on P01's tone 1; here 2.1 behind the best. Log posterior −67.5 (variational importance plus the structure prior, shifted by 4329.7 as in Results). The other start's mode scores −97.1; the rendered fit is start 1's. Effective sample size 1.0 of 256, both picks the same draw.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Best fit | ![tone1-harmonic155.6-plus-whistle77.8-fit](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-fit.svg) | [tone1-harmonic155.6-plus-whistle77.8-fit.flac](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-fit.flac) |
# | Best fit: the harmonic source alone | ![tone1-harmonic155.6-plus-whistle77.8-fit-h0](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-fit-h0.svg) | [tone1-harmonic155.6-plus-whistle77.8-fit-h0.flac](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-fit-h0.flac) |
# | Best fit: the whistle alone | ![tone1-harmonic155.6-plus-whistle77.8-fit-w0](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-fit-w0.svg) | [tone1-harmonic155.6-plus-whistle77.8-fit-w0.flac](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-fit-w0.flac) |
# | Posterior draw 1 | ![tone1-harmonic155.6-plus-whistle77.8-posterior-0](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-posterior-0.svg) | [tone1-harmonic155.6-plus-whistle77.8-posterior-0.flac](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-posterior-0.flac) |
# | Posterior draw 2 | ![tone1-harmonic155.6-plus-whistle77.8-posterior-1](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-posterior-1.svg) | [tone1-harmonic155.6-plus-whistle77.8-posterior-1.flac](sounds/P05/tone1-harmonic155.6-plus-whistle77.8-posterior-1.flac) |
#
# ##### Six whistles
#
# One whistle per component at or above 30 dB and above 30 Hz; 50.6 behind the best. Log posterior −116.0 (variational importance plus the structure prior, shifted by 4329.7 as in Results). Effective sample size 1.2 of 256.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Best fit | ![tone1-whistlesx6-fit](sounds/P05/tone1-whistlesx6-fit.svg) | [tone1-whistlesx6-fit.flac](sounds/P05/tone1-whistlesx6-fit.flac) |
# | Posterior draw 1 | ![tone1-whistlesx6-posterior-0](sounds/P05/tone1-whistlesx6-posterior-0.svg) | [tone1-whistlesx6-posterior-0.flac](sounds/P05/tone1-whistlesx6-posterior-0.flac) |
# | Posterior draw 2 | ![tone1-whistlesx6-posterior-1](sounds/P05/tone1-whistlesx6-posterior-1.svg) | [tone1-whistlesx6-posterior-1.flac](sounds/P05/tone1-whistlesx6-posterior-1.flac) |
#
# #### Prior draws
#
# Twelve scenes drawn from the prior of each hypothesis above, with tone 1's sources, seeds 0 to 11, not chosen. Could not be rendered: one harmonic source at 77.8 Hz seed 9; a harmonic source at 155.6 Hz plus a whistle at 77.8 Hz seed 9. The first three of each are given as sounds; turn-downs to avoid clipping are noted.
#
# One harmonic source at 77.8 Hz:
#
# ![prior draws, one harmonic source at 77.8 Hz](sounds/P05/prior-harmonic77.8-sheet.svg)
#
# A harmonic source at 155.6 Hz plus a whistle at 77.8 Hz:
#
# ![prior draws, a harmonic source at 155.6 Hz plus a whistle at 77.8 Hz](sounds/P05/prior-harmonic155.6-plus-whistle77.8-sheet.svg)
#
# Six whistles:
#
# ![prior draws, six whistles](sounds/P05/prior-whistlesx6-sheet.svg)
#
# | Prior draw | One harmonic source at 77.8 Hz | A harmonic source at 155.6 Hz plus a whistle at 77.8 Hz | Six whistles |
# | --- | --- | --- | --- |
# | Seed 0 | [prior-harmonic77.8-0.flac](sounds/P05/prior-harmonic77.8-0.flac) (turned down 13.3 dB) | [prior-harmonic155.6-plus-whistle77.8-0.flac](sounds/P05/prior-harmonic155.6-plus-whistle77.8-0.flac) | [prior-whistlesx6-0.flac](sounds/P05/prior-whistlesx6-0.flac) (turned down 18.8 dB) |
# | Seed 1 | [prior-harmonic77.8-1.flac](sounds/P05/prior-harmonic77.8-1.flac) | [prior-harmonic155.6-plus-whistle77.8-1.flac](sounds/P05/prior-harmonic155.6-plus-whistle77.8-1.flac) | [prior-whistlesx6-1.flac](sounds/P05/prior-whistlesx6-1.flac) (turned down 19.1 dB) |
# | Seed 2 | [prior-harmonic77.8-2.flac](sounds/P05/prior-harmonic77.8-2.flac) | [prior-harmonic155.6-plus-whistle77.8-2.flac](sounds/P05/prior-harmonic155.6-plus-whistle77.8-2.flac) | [prior-whistlesx6-2.flac](sounds/P05/prior-whistlesx6-2.flac) (turned down 8.5 dB) |
#
# Made by `tools/samples/shepard_tone_samples.py --sparse-spectrum` (`--priors`, then one process per hypothesis with `--only`, and `--mixed` for the tone plus whistle) and `tools/samples/listen_tables.py P05` for the tables; the files and manifests are in [`sounds/P05/`](sounds/P05/).
#
# <a id="p06-listen"></a>
#
# ### P06. Octave against minor-third spacing, sparse spectra and a 30 Hz floor
#
# The cochleagrams are colored up to 76 dB, 20 dB above the envelope's 56 dB peak.
#
# #### Stimuli
#
# The stimuli are [P02's](#p02-listen): tones 1 to 10 with minor-third spacing.
#
# #### Fits, tone 1
#
# Tone 1's best reading and the chord of four harmonic sources (one per component of an octave, Shepard's listeners' percept for this complex), each fitted exactly as in this experiment (`tools/relative_pitch/one_tone.py --minor-third --sparse-spectrum`, with `--chord`, 30 Hz floor). Each harmonic hypothesis has two starts, each fitted and scored on its own. The best reading's two starts reproduce the modes in `data/P06/combined.txt` to the printed digit. The chord's first start was scored in a job that was then stopped during the second (log posterior −302.3, as in `combined.txt`), so the second start was run again on its own and is the one rendered; it reproduces its −206.8 (the ELBO, since [importance sampling](README.md#importance-sampling) failed, as there). The best reading took 4 min per start and the chord about 35 min per start on one thread of the cloud machine. The 23 whistles are not fitted here: they lose by 453.
#
# There are two posterior draws per hypothesis: two of the variational [evidence](README.md#evidence)'s 256 importance draws, picked with probability proportional to their weights. The weights' effective sample size (1 / Σ w², how many equally weighted draws they are worth) is given with each hypothesis; where it is near 1, both picks are often the same draw.
#
# ##### One harmonic source at 92.5 Hz
#
# The best reading: one harmonic tone at 92.5 Hz with sparse harmonics. Log posterior −105.5 (variational importance plus the structure prior, shifted by 4329.7 as in Results). The other start's mode scores −153.6; the rendered fit is start 2's. Effective sample size 4.1 of 256.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Best fit | ![tone1-harmonic92.5-fit](sounds/P06/tone1-harmonic92.5-fit.svg) | [tone1-harmonic92.5-fit.flac](sounds/P06/tone1-harmonic92.5-fit.flac) |
# | Posterior draw 1 | ![tone1-harmonic92.5-posterior-0](sounds/P06/tone1-harmonic92.5-posterior-0.svg) | [tone1-harmonic92.5-posterior-0.flac](sounds/P06/tone1-harmonic92.5-posterior-0.flac) |
# | Posterior draw 2 | ![tone1-harmonic92.5-posterior-1](sounds/P06/tone1-harmonic92.5-posterior-1.svg) | [tone1-harmonic92.5-posterior-1.flac](sounds/P06/tone1-harmonic92.5-posterior-1.flac) |
#
# ##### A chord of four harmonic sources
#
# Four harmonic sources started at 32.7, 38.9, 46.3 and 55.0 Hz, each taking one octave-spaced series of components; 101.2 behind the best reading. Log posterior −206.8 (the ELBO, since importance sampling failed, plus the structure prior, shifted by 4329.7 as in Results). Importance sampling failed (no draw has a finite weight), so there are no posterior draws.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Best fit | ![tone1-chord4-fit](sounds/P06/tone1-chord4-fit.svg) | [tone1-chord4-fit.flac](sounds/P06/tone1-chord4-fit.flac) |
# | Best fit: the source started at 32.7 Hz alone | ![tone1-chord4-fit-h0](sounds/P06/tone1-chord4-fit-h0.svg) | [tone1-chord4-fit-h0.flac](sounds/P06/tone1-chord4-fit-h0.flac) |
# | Best fit: the source started at 38.9 Hz alone | ![tone1-chord4-fit-h1](sounds/P06/tone1-chord4-fit-h1.svg) | [tone1-chord4-fit-h1.flac](sounds/P06/tone1-chord4-fit-h1.flac) |
# | Best fit: the source started at 46.3 Hz alone | ![tone1-chord4-fit-h2](sounds/P06/tone1-chord4-fit-h2.svg) | [tone1-chord4-fit-h2.flac](sounds/P06/tone1-chord4-fit-h2.flac) |
# | Best fit: the source started at 55.0 Hz alone | ![tone1-chord4-fit-h3](sounds/P06/tone1-chord4-fit-h3.svg) | [tone1-chord4-fit-h3.flac](sounds/P06/tone1-chord4-fit-h3.flac) |
#
# #### Prior draws
#
# Twelve scenes drawn from the prior of each hypothesis above, with tone 1's sources, [seeds](README.md#seed) 0 to 11, not chosen. Could not be rendered: one harmonic source at 92.5 Hz seed 9; a chord of four harmonic sources seeds 2 and 9. The first three of each are given as sounds; turn-downs to avoid clipping are noted.
#
# One harmonic source at 92.5 Hz:
#
# ![prior draws, one harmonic source at 92.5 Hz](sounds/P06/prior-harmonic92.5-sheet.svg)
#
# A chord of four harmonic sources:
#
# ![prior draws, a chord of four harmonic sources](sounds/P06/prior-chord4-sheet.svg)
#
# | Prior draw | One harmonic source at 92.5 Hz | A chord of four harmonic sources |
# | --- | --- | --- |
# | Seed 0 | [prior-harmonic92.5-0.flac](sounds/P06/prior-harmonic92.5-0.flac) (turned down 3.9 dB) | [prior-chord4-0.flac](sounds/P06/prior-chord4-0.flac) (turned down 48.3 dB) |
# | Seed 1 | [prior-harmonic92.5-1.flac](sounds/P06/prior-harmonic92.5-1.flac) | [prior-chord4-1.flac](sounds/P06/prior-chord4-1.flac) (turned down 59.7 dB) |
# | Seed 2 | [prior-harmonic92.5-2.flac](sounds/P06/prior-harmonic92.5-2.flac) | not rendered |
#
# Made by `tools/samples/shepard_tone_samples.py --minor-third --sparse-spectrum` (`--priors` with `--chord`, then `--only harmonic@92.5`, and `--chord --start 2 --only chord×4@32.7/38.9/46.3/55.0`) and `tools/samples/listen_tables.py P06` for the tables; the files and manifests are in [`sounds/P06/`](sounds/P06/).

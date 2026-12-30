# %% [markdown]
# # Starlings: hearing a time shift in ABA triplets
#
# <!-- nav: Starlings -->
#
# > **Under review.** This is a working record, not reviewed
# > results. The work was done with AI assistance (Claude) and has not yet been
# > checked carefully. Numbers, methods, and interpretations may change.
#
# The first experiments with another species as the listener. Itatani &
# Klump (2014) trained European starlings to detect a delayed B tone in a
# run of regular ABA- triplets; the delay a bird needed rose with the
# frequency gap between A and B, about 11, 14, and 16 ms at 0, 6 and 12
# semitones, which they read as the birds hearing A and B in separate
# streams. [N01](#n01) asks what the model, with its human front end, makes
# of the birds' stimuli; [N03](#n03) gives it the birds' task and predicts
# their thresholds. (N02, a starling front end, is not run yet.) Each keeps
# its ID as a section, and its old page now points here. N03 is
# [reference test 9](README.md#reference-tests). Design:
# [other species](../docs/design/other-species.md). How every experiment is
# set up is in [how the experiments work](README.md#how-the-experiments-work).
#
# Every table and figure that this page computes has the code that made it
# folded under it (**Code**), and the whole page is also a notebook,
# [notebooks/starlings.ipynb](https://github.com/choyun1/sonore-infer/blob/main/notebooks/starlings.ipynb)
# ([open in Colab](https://colab.research.google.com/github/choyun1/sonore-infer/blob/main/notebooks/starlings.ipynb)),
# to rerun or change. The tables of N01 and of the first N03 run are older
# runs written out by hand.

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
# - **The birds' stimuli, human front end (N01).** The model hears one
#   stream at 0 semitones and two at 6 and 12, at every A frequency, by 23
#   or more in [log odds](README.md#log-odds): the direction of the birds'
#   rising thresholds. But from 6 to 12 semitones the log odds rise at
#   500 Hz, stay flat at 1000 Hz and fall at 2000 Hz, so they do not carry
#   the birds' 6-to-12 difference. A baseline, not a prediction: the birds'
#   data are thresholds in ms, not log odds.
# - **The birds' task (N03).** Read as an ideal observer, scoring a delayed
#   target against a sham by how much less probable it makes the B tone's
#   timing under the rhythm prior, with one criterion set at the birds'
#   0-semitone threshold, the model needs about 46 ms at 6 semitones where
#   the birds need 14. As reference test 9, a **miss**. The cause is the
#   rhythm prior: with two streams each source's rests are all equal, so
#   how much history it keeps decides whether streaming makes the delay
#   harder or easier to detect.
#
#   The recipe run on today's default model (2026-12-19) gives the same
#   numbers as the first run to the printed digits. Read from those runs
#   alone, whose sounds end with the target triplet, the 6-semitone drop
#   stays below the criterion up to the largest delay run (36 ms), so the
#   recipe's verdict is "beyond 36 ms", also a miss.

# %% [markdown]
# <a id="n01"></a>
#
# ## N01. Starlings' ABA stimuli, human front end
#
# | Record | |
# | --- | --- |
# | Status | First pass, seed 0 (2026-12-01); a baseline for N02 and N03, not a prediction |
# | Compared with | None in Cusimano et al.; the birds' data are Itatani & Klump (2014), *PNAS* 111(29), Fig. 1B |
# | Code | `tools/grammar/compare_aba.py --stimulus time-shift`, `src/sonore_infer/stimuli/time_shift.py` |
# | Design | [other species](../docs/design/other-species.md), decisions N2 and N7, and the N01 settings in its §8 |
#
# ### Question
#
# The first experiment with another species as the observer. Itatani &
# Klump trained European starlings to detect a delayed B tone in a run of
# regular ABA- triplets. The delay a bird needed rose with the frequency gap
# between A and B, which they read as the birds hearing A and B in separate
# streams, where timing across streams is harder to judge. Before changing
# anything for the bird, what does the C02 model, with its human front end
# and the paper's priors, make of the birds' stimuli? This experiment asks
# only that; N02 swaps in a starling front end and N03 maps the [log odds](README.md#log-odds) to
# the birds' task (decision N7 of other-species.md).
#
# ### Setup
#
# The birds' regular triplets (`stimuli.time_shift`, IK14 Methods): 40 ms
# tones with 5 ms raised-cosine ramps, a tone slot every 80 ms (A B A
# silence), 65 dB with no level rove (the birds' ±3 dB rove is left out),
# B 0, 6 or 12 semitones above A. A at 0.5, 1 and 2 kHz, so every tone stays
# below 5 kHz, where the starling audiogram is still well below 65 dB
# (decision N4 of other-species.md). Otherwise as [C02](scene-grammar.md#c02): four triplets in
# 3.1 s starting 50 ms in, the same two hypotheses (one whistle with all 12
# tones, 652 parameters; one whistle for the A tones and one for the B
# tones, 1280), each started from the stimulus's own tones, trajectories, and
# all timing inferred, each GP's sigma and lengthscale inferred, the
# human-ERB FFT cochleagram with BASS's gain. Both hypotheses are fitted
# until the best log joint rises by less than 0.5 over 1000 Adam steps (at
# most 15 000): the one-stream fits took 1165 to 8374 steps, the two-stream
# fits 1222 to 1225. Variational [evidence](README.md#evidence) with 2000 steps, [seed](README.md#seed) 0. All 18
# fits on Cho's PC, five at a time; each took 1272 to 2230 s
# (`seconds` column in `data/N01/fits/`).
#
# The 0-semitone stimulus is a run of identical tones; the birds heard it as
# the baseline condition.
#
# ### Model
#
# ![N01: the model, with its differences from the default marked](plots/models/N01.svg)
#
# How the model differs from the default (every quantity, its distribution, and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):
#
# - Each GP's $\sigma$ and $\ell$ inferred (`infer_kernel`), with Table A.2's priors.
# - The cochleagram is the human one (ERB-spaced channels), though the listener is a starling.
#
# Everything else is as in the default model.
#
# ### Results
#
# Log odds of two streams over one, [variational](README.md#variational) importance estimate
# (`data/N01/map.txt`; positive favors two streams):
#
# | Semitones \ A frequency | 500 Hz | 1000 Hz | 2000 Hz |
# | --- | --- | --- | --- |
# | 0 | −23.7 | −24.5 | −27.1 |
# | 6 | 50.5 | 76.0 | 98.9 |
# | 12 | 61.7 | 76.2 | 78.5 |
#
# The ELBO and [Laplace](README.md#laplace) estimates give the same signs everywhere. The ELBO is
# within 9.1 of this table in every cell; Laplace is within 12.6 at 0 and 6
# semitones and 24 to 28 higher at 12 semitones (`data/N01/map.txt`).
#
# No margin is under 10, so no cell is rerun on seeds 1 to 4 (decision N8 of other-species.md).
#
# The birds (Itatani & Klump, Fig. 1B, read by eye): the delay threshold was
# about 28, 34 and 40.5 % of the 40 ms tone, that is about 11, 14, and 16 ms,
# at 0, 6 and 12 semitones.
#
# For comparison, C02's nearest cell (A at 1000 Hz, 83 ms, but 50 ms tones at
# 70 dB): +92.1 at 6 semitones and +83.9 at 12 [C02, `data/C02/map.txt`].
#
# ### Plots
#
# ![N01-starling-time-shift](plots/N01-starling-time-shift.svg)
#
# *Left: log odds of two streams over one, variational importance estimate,
# seed 0, from [`data/N01/`](data/N01/), by semitones for each A frequency.
# Right: the starlings' delay thresholds read by eye from Itatani & Klump's
# Fig. 1B. The two panels are different measures; N03 is the experiment
# that maps one to the other.*
#
# ### What the results show
#
# - **This is a baseline, not a prediction.** The model's output is
#   evidence for one stream against two; the birds' data are delay
#   thresholds in ms, so nothing here is compared number for number, and
#   nothing in the model is a starling's yet. A prediction the birds' data
#   could refute needs the task model (N03, decision N6 (A) of other-species.md).
# - **Sign:** one stream at 0 semitones and two at 6 and 12, at every A
#   frequency, by 23 or more. This was expected before the run: at 0
#   semitones every tone is the same, and C02 already gave two streams at 6
#   and 12 semitones on similar stimuli. It shows the stimuli and the runner
#   work, and agrees in direction with the birds' rising thresholds.
# - **Grading between 6 and 12 semitones:** the birds' threshold rises by
#   about 2.6 ms from 6 to 12 semitones. The model's log odds rise from 6 to
#   12 at 500 Hz (50.5 to 61.7), stay flat at 1000 Hz (76.0, 76.2) and fall at
#   2000 Hz (98.9 to 78.5). These differences (11 to 20) are larger than
#   C02's seed-to-seed spread (SD about 1), though the seed there changed
#   only the evidence draws, not the fits, and the fits have not been
#   started elsewhere. So the log odds alone do not carry the birds'
#   6-to-12 difference in a consistent way, as the design suspected from
#   C02 (other-species.md §5.1). Whether a task model (decision N6 (A)) would
#   carry it is N03's question.
# - **A frequency:** at 6 semitones the log odds grow with A frequency (50.5,
#   76.0, 98.9). Part of this may be the filters: on the Glasberg & Moore ERB
#   scale a 6-semitone gap spans about 2.3, 2.7, and 2.9 ERBs at A = 0.5, 1
#   and 2 kHz [estimate, calculated from the formula, not from the run],
#   because human filters are relatively wider at low frequencies. The 12
#   semitone row does not follow the same order, so this is not checked.
#   The birds' thresholds read here (Fig. 1B) are given by separation only,
#   so this cannot yet be compared with the birds.
# - **Front end:** these are human filters. The starling's are wider
#   (Dooling et al.'s critical ratios are 3.5 to 8 dB above human, §5.3 of
#   the design), which should push towards one stream at 6 semitones. N02
#   tests that, first with the human filters widened 2, 3, and 4 times.
#
# ### Reproduce
#
# ```
# python tools/run_seeds.py --out n01 --only n01 --seeds 0 --tolerance 0.5 --jobs 5
# python tools/grammar/aba_map.py n01/n01 > map.txt
# python tools/results_plots.py
# ```
#
# On Cho's PC with `CUDA_VISIBLE_DEVICES=-1`; each fit runs on one thread.
# The outputs are in [`data/N01/fits/`](data/N01/fits/), one file per
# stimulus.
#
# ### Open
#
# - The variational importance estimates rest on few effective samples
#   (`vi_ess` 1 to 15), as in C02.
# - The level rove and the birds' long background before each target are
#   left out; the design notes the second may matter through buildup (O01).
# - Why the log odds at 6 semitones grow with A frequency, and why 12
#   semitones at 2 kHz is below 6.

# %% [markdown]
# <a id="n03"></a>
#
# ## N03. The starlings' time-shift task in the model, online
#
# | Record | |
# | --- | --- |
# | Status | First pass, online check on 6 stimuli (2026-12-02); rerun as the recipe N03 on the default model (2026-12-19), the same to the printed digits; the prediction for a whole session is the closed form |
# | Compared with | Itatani & Klump (2014), *PNAS* 111(29), Fig. 1B |
# | Code | `tools/other_species/time_shift_online.py`, `tools/other_species/n03_summary.py`, `tools/other_species/rhythm_surprise.py` |
# | Design | [other species](../docs/design/other-species.md) §9, decisions N9 to N12 |
#
# ### Question
#
# Itatani & Klump's starlings heard regular ABA- triplets all session and
# left a perch when a target triplet's B tone came late. Their threshold
# delay rose with the gap between A and B: about 11, 14 and 16 ms at 0, 6
# and 12 semitones [Fig. 1B, read by eye]. [N01](#n01)
# showed only that the model hears one stream at 0 semitones and two at 6
# and 12. Does the model, given the birds' task, predict their thresholds?
# This experiment is [reference test 9](README.md#reference-tests).
#
# Decision N9 of other-species.md reads the task as an ideal observer: the sound is scored as a
# sham (B on time) against a delayed target. In this model the two differ in
# the rhythm prior, the normal-gamma prior on each source's log rests, so the
# task variable is how much less probable the target makes the timing of the
# B tone's source, mixed over one and two streams by their posterior. N10
# sets one criterion, the value at the birds' 0-semitone threshold, and
# predicts the rest with nothing else fitted. The **closed form** (§9.2 of
# the design) computes the task variable directly from the rhythm prior's
# formula at the stimulus's own onsets, with no fitting; N11 checks it
# against online runs (which fit the onsets) on short stretches; N12 counts all
# the rhythm history the model keeps.

# %% [markdown]
# <a id="n03-the-recipe-run"></a>
#
# ### The recipe run (2026-12-19)
#
# The recipe `N03` (design model-library K1) runs the twelve sounds of
# the first run below: A at 1000 Hz, B 0 or 6 semitones higher, 22 regular
# triplets, and a target whose B tone is 0, 16, or 36 ms late, 7.41 s in all,
# each of the two hypotheses (one stream, two streams) as its own job,
# online with the budget of decision E7 of order-effects.md (100 ms windows, each fitted until it
# gains less than 1 over 50 Adam steps, at most 2000; lag 1 s; the evidence
# every 0.5 s; the past summarized), on today's default model. One seed.
# The run was on Cho's PC from main at commit 7ab9e74, six jobs at a time;
# the jobs took 13 to 64 minutes, 1.5 h in all. Its outputs are in
# [`data/N03/full/`](data/N03/full/). The code below reads them back and
# redraws the table with the recipe's own analysis, the same code as
# `python -m sonore_infer analyze N03`.

# %%
import matplotlib.pyplot as plt
from IPython.display import Audio, Markdown, display

from sonore_infer.model import Model
from sonore_infer.recipes import get
from sonore_infer.recipes import time_shift as n03
from sonore_infer.recipes.outputs import markdown, stored, stored_outputs

recipe = get("N03")
model = Model.default()
ear = model.observation()
print(recipe.title)
print(f"{len(recipe.conditions)} jobs (sound x hypothesis) x {len(recipe.seeds)} seed")

# %%
display(Markdown(markdown(stored(recipe))))

# %% [markdown]
# Every number in the table is the first run's to the digits printed, and
# so are each hypothesis's last window lines (log joint, window term,
# Adam steps); the jobs ran about 3 times faster.
#
# As [reference test 9](README.md#reference-tests) this is a **miss**. The
# recipe's analysis sets the criterion at the one-stream drop at 0
# semitones interpolated to the birds' 11.2 ms (0.578 nats) and finds the
# 6-semitone delay where the task variable reaches it. In these runs,
# whose sounds end with the target triplet, the 6-semitone task variable
# is 0.084 at 36 ms, so the threshold is beyond 36 ms, the largest delay
# run, against the birds' 14 ms. The first run's prediction of about 46 ms
# comes instead from the closed form with the background going on after
# the target, as the birds heard it ("A setup error in these runs",
# below); the two readings agree that it is a miss.

# %%
outputs = stored_outputs(recipe)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
for ax, semitones in zip(axes, (0.0, 6.0), strict=True):
    for name in ("one", "two"):
        points = sorted(
            (job.condition["delay_ms"], outputs[job.name][f"{name}.drop"])
            for job in recipe.jobs()
            if job.condition["semitones"] == semitones and job.condition["hypothesis"] == name
        )
        ax.plot(*zip(*points, strict=True), marker="o", label=f"{name} stream{'s' if name == 'two' else ''}")
    ax.set(
        xlabel="Delay of the target's B tone (ms)",
        ylabel="Drop in the B source's rhythm prior (nats)",
        title=f"{semitones:g} st",
    )
    ax.legend(fontsize=8)
plt.tight_layout()

# %% [markdown]
# *The task variable of each structure against the target's delay, at the
# fitted onsets: one stream wins at 0 semitones, two at 6. The two-stream
# drop is 50 to 110 times smaller than the one-stream drop at both.*
#
# ### The stimuli, as the model's ear sees them
#
# The last second of the 6 semitone sound, with the target's B tone on
# time and 36 ms late, as a listener hears it and as the model's ear sees
# it: a cochleagram, the level in dB in each of 64 frequency channels over
# time.


# %%
def show(observed, title, ax, start):
    """A cochleagram [dB] from ``start`` [s], channels by 10 ms frames, labeled by channel center
    frequency."""
    image = ax.imshow(
        observed.numpy(),
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=(start, start + observed.shape[1] * ear.hop_dur, 0, observed.shape[0]),
    )
    ticks = range(0, len(ear.cfs), 12)
    ax.set_yticks([t + 0.5 for t in ticks], [f"{float(ear.cfs[t]):.0f}" for t in ticks])
    ax.set(title=title, xlabel="Time (s)", ylabel="Channel center (Hz)")
    plt.colorbar(image, ax=ax, label="dB")


fig, axes = plt.subplots(2, 1, figsize=(10, 6))
for ax, delay in zip(axes, (0.0, 36.0), strict=True):
    condition = {"a_freq": 1000.0, "semitones": 6.0, "triplets": 23, "delay_ms": delay, "hypothesis": "two"}
    waveform = n03.stimulus(condition)
    observed = ear(waveform)
    frames = round(1.0 / ear.hop_dur)
    label = f"6 st, target B {delay:g} ms late"
    show(observed[:, -frames:], label + " (last second)", ax, observed.shape[1] * ear.hop_dur - 1.0)
    display(Markdown(f"{label} (whole sound):"), Audio(waveform.numpy(), rate=ear.fs))
plt.tight_layout()

# %% [markdown]
# ### Run one sound yourself
#
# The same steps the command line runs, at the recipe's quick budget (250
# ms windows, 30 Adam steps each) on a short sound: two triplets at 6
# semitones with the second B tone 36 ms late, both hypotheses run online,
# then the log odds of two streams over one and each structure's task
# variable. A few minutes. For the full sound use a condition from
# `recipe.conditions` and `recipe.inference` (13 to 64 minutes per
# hypothesis on Cho's PC).

# %% [slow]
budget = recipe.quick().inference
condition = dict(recipe.quick().conditions[0])
waveform = n03.stimulus(condition)
results = {h.name: n03.fit(h, waveform, model, budget, condition) for h in n03.hypotheses(condition, model)}
{name: round(value, 3) for name, value in n03.compare(results, condition).items()}

# %% [markdown]
# <a id="n03-older-run"></a>
#
# ### The first run (2026-12-02)
#
# #### Setup
#
# Itatani & Klump's triplets (`stimuli.time_shift`): 40 ms tones, 5 ms
# ramps, a tone slot every 80 ms, 65 dB, no level rove; A at 1000 Hz; B 0 or
# 6 semitones above. 22 regular triplets, then a target whose B tone is 0
# (sham), 16 or 36 ms late, after a 50 ms lead: 7.41 s in all, about the
# longest of the birds' waits (7 s).
#
# Each of the paper's two hypotheses is run online, in one pass, with O02's
# defaults (`run_online`: 100 ms windows, 1 s lag, at most 2000 Adam steps
# per window with patience 50, evidence every 0.5 s, past summarized),
# started from the stimulus's own tones. At the end of the sound the tool
# prints each structure's log posterior and the task variable: the drop in
# the rhythm prior of the B tone's source from the target B on time (the
# fitted first A of the triplet plus 80 ms) to where it was fitted, with the
# fitted durations, and the same at the stimulus's own onsets. Twelve runs
# on Cho's PC, one thread each, six at a time (`tools/run_seeds.py --only
# n03`); each took 0.6 to 3.3 h (`data/N03/summary.txt`).
#
# #### Model
#
# ![N03: the default model, nothing changed](plots/models/N03.svg)
#
# How the model differs from the default (every quantity, its distribution, and the dependency diagram are in [methods.md, "The model at a glance"](../docs/methods.md#the-model-at-a-glance)):
#
# - The cochleagram is the human one (ERB-spaced channels), though the listener is a starling.
# - The task variable is read from the timing prior of §1.2 (the drop in the B source's rhythm prior); this is a readout, not a change to the model.
#
# Everything else is as in the default model.
#
# #### Results
#
# From `data/N03/summary.txt` (`n03_summary.py`); drops in nats:
#
# | Semitones | Delay (ms) | Log odds, two vs one | Drop, one stream (fitted / stimulus) | Drop, two streams (fitted / stimulus) | Task variable (mixed) |
# | --- | --- | --- | --- | --- | --- |
# | 0 | 0 | −48.4 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 |
# | 0 | 16 | −47.6 | 0.826 / 0.836 | 0.015 / 0.015 | 0.826 |
# | 0 | 36 | −40.0 | 9.125 / 10.082 | 0.083 / 0.083 | 9.125 |
# | 6 | 0 | 562.7 | 0.019 / 0.000 | 0.000 / 0.000 | 0.000 |
# | 6 | 16 | 581.7 | 1.719 / 0.836 | 0.016 / 0.015 | 0.016 |
# | 6 | 36 | 564.5 | 8.609 / 10.082 | 0.084 / 0.083 | 0.084 |
#
# - **The fits find the tones.** Where a structure wins, its drop at the
#   fitted onsets is within 0.001 of the closed form at the stimulus's onsets
#   (two streams at 6 semitones), within 0.01 at 16 ms and 1.0 below at 36 ms
#   (one stream at 0 semitones). The one-stream fit at 6 semitones, which
#   loses by over 500, strays further (1.72 against 0.84).
# - **The structure is all or none.** The log odds are −40 to −48 at 0
#   semitones and +563 to +582 at 6, so the mix is pure in both. The 36 ms
#   delay moves the 0-semitone odds by 8 towards two streams. The 6-semitone
#   margin is far larger than N01's batch value at 1000 Hz (+76); the online
#   one-stream fit took up to 3913 Adam steps a window there, and at this
#   budget online one-stream fits have been found short of their maximum
#   before (O03), so the margin is overstated; its sign is not in doubt.
# - **The prediction.** With N10's criterion, the drop with one stream at
#   11.2 ms and the background going on (0.385 nats; `rhythm_surprise.py
#   --triplets 24 --target 23`), two streams reach it only at about 46 ms
#   (0.230 at 36 ms, 0.447 at 50 ms, same command) [estimate: closed form,
#   interpolated]. So with about 7 s of history the model predicts a
#   threshold of about 46 ms at 6 semitones, beyond the birds' largest delay
#   (36 ms), where the birds' is about 14 ms. 12 semitones would give the
#   same, since its structure is as firmly two streams [N01].
# - **With the whole session's history** (other-species.md, N12 (A)), the closed form reverses
#   the order: two streams sharpen with every triplet and pass one stream's
#   drop by about 1000 triplets, so the predicted thresholds at 6 and 12
#   semitones fall below the 0-semitone one (design §9.2). The online runs
#   cannot reach that length; they check only that the fits behave as the
#   closed form assumes over the first 7 s.
#
# **A setup error in these runs.** Each sound ends with the target triplet,
# so the B source has no B after the target, and only one of the two rests
# the delay changes is scored. The birds' background went on. For the
# winning structure at 0 semitones this hardly matters (0.836 against 0.839
# at 16 ms), but for two streams it makes the drop about three times too
# small (0.015 against 0.045 at 16 ms; 0.083 against 0.230 at 36 ms;
# `n03_summary.py`'s closed-form columns). The online check is unaffected,
# since it compares fitted with stimulus onsets on the same sounds; the
# prediction above uses the closed form with the background going on.
#
# #### Plots
#
# ![N03-task-variable](plots/N03-task-variable.svg)
#
# *The task variable against the B tone's delay: the online runs (mixed over
# structures, from [`data/N03/runs/`](data/N03/runs/)), the closed form with
# the target last (as the runs) and with one more triplet after it (as the
# birds heard it), and N10's criterion. Left, 0 semitones (one stream wins);
# right, 6 semitones (two streams win), on a scale fifty times finer.*
#
# #### What the results show
#
# - The model, read through the birds' task, fails against them, and in the
#   way the design estimated before any run: with a few seconds of history,
#   separating the tones into two streams makes the delay far harder to
#   detect (about 46 ms against the birds' 14), and with a whole session's
#   history it makes it easier. Neither gives the birds' modest rise from 11
#   to 16 ms, and 6 and 12 semitones come out alike.
# - The cause is the rhythm prior. It treats a source's rests as draws from
#   one distribution whose mean and spread it learns from the rests so far,
#   in any order (it has no notion of a period), and it keeps every rest.
#   With one stream the rests alternate (40, 40, 120 ms), so the learned
#   spread stays wide and a late tone is little surprise. With two streams
#   each source's rests are all equal, so the learned spread shrinks with
#   every rest heard and a late tone becomes ever more surprising. So the
#   more history the model keeps, the more two streams favor detection, and
#   how much history counts decides the sign of the result.
# - What this does not test: whether the likelihood terms cancel between
#   sham and delayed hypotheses, as N9 (C) assumes (the runs score the
#   rhythm prior at the fitted onsets, not both hypotheses through the whole
#   model); the level rove; frequencies other than 1000 Hz; 12 semitones
#   online.
# - As [reference test 9](README.md#reference-tests) this is a **miss**:
#   the pass rule asks for a 6-semitone threshold within 2x of the birds'
#   14 ms, with the criterion set at 0 semitones (other-species.md, N10), and the model gives
#   about 46 ms, more than 3 times.
#
# #### Reproduce
#
# ```
# .venv\Scripts\python.exe tools/run_seeds.py --out n03 --only n03 --seeds 0 --jobs 6   # Cho's PC, about 4 h
# python tools/other_species/n03_summary.py n03/n03 > summary.txt
# python tools/other_species/rhythm_surprise.py --triplets 24 --target 23 --delays-ms 11.2 36 50
# python tools/results_plots.py
# ```
#
# The twelve outputs are in [`data/N03/runs/`](data/N03/runs/).
#
# #### Open
#
# - Fix the setup error: rerun with at least one triplet after the target,
#   if the online check is worth repeating; it does not change the
#   prediction, which comes from the closed form.
# - The rhythm prior's form and memory (design §9.3): a periodic or
#   metrical prior, or a finite memory, would change the core model for
#   humans too, and O03 already traced its reset failure to the same prior.
# - N02 (starling filters) can only move the structure posterior; with the
#   structures this firmly decided, it would not change N03's prediction
#   unless 6 semitones becomes ambiguous.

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
# <a id="n01-listen"></a>
#
# ### N01. Starlings' ABA stimuli, human front end
#
# The cochleagrams are colored up to 85 dB, 20 dB above the 65 dB tones, which peak 35 dB below full scale.
#
# The stimuli are the birds' regular triplets with A at 1000 Hz and B 0, 6
# and 12 semitones above (the middle column of the table above; at 0
# semitones every tone is the same). The hypotheses are C02's: **one
# stream** (one whistle with all 12 tones) and **two streams** (one whistle
# for the 8 A tones, w0, and one for the 4 B tones, w1), fitted as in this
# experiment (both until the log joint rises by less than 0.5 over 1000 Adam
# steps, kernels inferred, variational evidence with 2000 steps, seed 0) by
# `aba_samples.py --a-freq 1000`. **Posterior draws** are two of the
# variational evidence's 256 importance draws, picked with probability
# proportional to their weights (effective sample size 1.4 to 13.3).
#
# Refit against `data/N01/map.txt` (variational log odds of two streams over
# one): −26.2 at 0 semitones (map −24.5), 75.7 at 6 (map 76.0) and 81.4 at 12
# (map 76.2). The one-stream fits stopped after 1166, 6213, and 7496 steps
# (the page's range is 1165 to 8374). The 12-semitone value is 5.2 higher,
# within the spread of these variational estimates between runs on
# different machines seen on [C02](scene-grammar.md#listen) and
# [B04](two-notes.md#listen); every sign is the same. All numbers
# are in the manifests in [`sounds/N01/`](sounds/N01/).
#
# #### Same tones (0 semitones)
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus, A 1000 Hz, B 0 semitones above | ![1000hz-0st-stimulus](sounds/N01/1000hz-0st-stimulus.svg) | [1000hz-0st-stimulus.flac](sounds/N01/1000hz-0st-stimulus.flac) |
# | Best fit, one stream | ![1000hz-0st-one-fit](sounds/N01/1000hz-0st-one-fit.svg) | [1000hz-0st-one-fit.flac](sounds/N01/1000hz-0st-one-fit.flac) |
# | Posterior draw 1, one stream | ![1000hz-0st-one-posterior-0](sounds/N01/1000hz-0st-one-posterior-0.svg) | [1000hz-0st-one-posterior-0.flac](sounds/N01/1000hz-0st-one-posterior-0.flac) |
# | Posterior draw 2, one stream | ![1000hz-0st-one-posterior-1](sounds/N01/1000hz-0st-one-posterior-1.svg) | [1000hz-0st-one-posterior-1.flac](sounds/N01/1000hz-0st-one-posterior-1.flac) |
# | Best fit, two streams | ![1000hz-0st-two-fit](sounds/N01/1000hz-0st-two-fit.svg) | [1000hz-0st-two-fit.flac](sounds/N01/1000hz-0st-two-fit.flac) |
# | Best fit, two streams: the A stream (w0) alone | ![1000hz-0st-two-fit-w0](sounds/N01/1000hz-0st-two-fit-w0.svg) | [1000hz-0st-two-fit-w0.flac](sounds/N01/1000hz-0st-two-fit-w0.flac) |
# | Best fit, two streams: the B stream (w1) alone | ![1000hz-0st-two-fit-w1](sounds/N01/1000hz-0st-two-fit-w1.svg) | [1000hz-0st-two-fit-w1.flac](sounds/N01/1000hz-0st-two-fit-w1.flac) |
# | Posterior draw 1, two streams | ![1000hz-0st-two-posterior-0](sounds/N01/1000hz-0st-two-posterior-0.svg) | [1000hz-0st-two-posterior-0.flac](sounds/N01/1000hz-0st-two-posterior-0.flac) |
# | Posterior draw 2, two streams | ![1000hz-0st-two-posterior-1](sounds/N01/1000hz-0st-two-posterior-1.svg) | [1000hz-0st-two-posterior-1.flac](sounds/N01/1000hz-0st-two-posterior-1.flac) |
#
# #### B 6 semitones above A
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus, A 1000 Hz, B 6 semitones above | ![1000hz-6st-stimulus](sounds/N01/1000hz-6st-stimulus.svg) | [1000hz-6st-stimulus.flac](sounds/N01/1000hz-6st-stimulus.flac) |
# | Best fit, one stream | ![1000hz-6st-one-fit](sounds/N01/1000hz-6st-one-fit.svg) | [1000hz-6st-one-fit.flac](sounds/N01/1000hz-6st-one-fit.flac) |
# | Posterior draw 1, one stream | ![1000hz-6st-one-posterior-0](sounds/N01/1000hz-6st-one-posterior-0.svg) | [1000hz-6st-one-posterior-0.flac](sounds/N01/1000hz-6st-one-posterior-0.flac) |
# | Posterior draw 2, one stream | ![1000hz-6st-one-posterior-1](sounds/N01/1000hz-6st-one-posterior-1.svg) | [1000hz-6st-one-posterior-1.flac](sounds/N01/1000hz-6st-one-posterior-1.flac) |
# | Best fit, two streams | ![1000hz-6st-two-fit](sounds/N01/1000hz-6st-two-fit.svg) | [1000hz-6st-two-fit.flac](sounds/N01/1000hz-6st-two-fit.flac) |
# | Best fit, two streams: the A stream (w0) alone | ![1000hz-6st-two-fit-w0](sounds/N01/1000hz-6st-two-fit-w0.svg) | [1000hz-6st-two-fit-w0.flac](sounds/N01/1000hz-6st-two-fit-w0.flac) |
# | Best fit, two streams: the B stream (w1) alone | ![1000hz-6st-two-fit-w1](sounds/N01/1000hz-6st-two-fit-w1.svg) | [1000hz-6st-two-fit-w1.flac](sounds/N01/1000hz-6st-two-fit-w1.flac) |
# | Posterior draw 1, two streams | ![1000hz-6st-two-posterior-0](sounds/N01/1000hz-6st-two-posterior-0.svg) | [1000hz-6st-two-posterior-0.flac](sounds/N01/1000hz-6st-two-posterior-0.flac) |
# | Posterior draw 2, two streams | ![1000hz-6st-two-posterior-1](sounds/N01/1000hz-6st-two-posterior-1.svg) | [1000hz-6st-two-posterior-1.flac](sounds/N01/1000hz-6st-two-posterior-1.flac) |
#
# #### B 12 semitones above A
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus, A 1000 Hz, B 12 semitones above | ![1000hz-12st-stimulus](sounds/N01/1000hz-12st-stimulus.svg) | [1000hz-12st-stimulus.flac](sounds/N01/1000hz-12st-stimulus.flac) |
# | Best fit, one stream | ![1000hz-12st-one-fit](sounds/N01/1000hz-12st-one-fit.svg) | [1000hz-12st-one-fit.flac](sounds/N01/1000hz-12st-one-fit.flac) |
# | Posterior draw 1, one stream | ![1000hz-12st-one-posterior-0](sounds/N01/1000hz-12st-one-posterior-0.svg) | [1000hz-12st-one-posterior-0.flac](sounds/N01/1000hz-12st-one-posterior-0.flac) |
# | Posterior draw 2, one stream | ![1000hz-12st-one-posterior-1](sounds/N01/1000hz-12st-one-posterior-1.svg) | [1000hz-12st-one-posterior-1.flac](sounds/N01/1000hz-12st-one-posterior-1.flac) |
# | Best fit, two streams | ![1000hz-12st-two-fit](sounds/N01/1000hz-12st-two-fit.svg) | [1000hz-12st-two-fit.flac](sounds/N01/1000hz-12st-two-fit.flac) |
# | Best fit, two streams: the A stream (w0) alone | ![1000hz-12st-two-fit-w0](sounds/N01/1000hz-12st-two-fit-w0.svg) | [1000hz-12st-two-fit-w0.flac](sounds/N01/1000hz-12st-two-fit-w0.flac) |
# | Best fit, two streams: the B stream (w1) alone | ![1000hz-12st-two-fit-w1](sounds/N01/1000hz-12st-two-fit-w1.svg) | [1000hz-12st-two-fit-w1.flac](sounds/N01/1000hz-12st-two-fit-w1.flac) |
# | Posterior draw 1, two streams | ![1000hz-12st-two-posterior-0](sounds/N01/1000hz-12st-two-posterior-0.svg) | [1000hz-12st-two-posterior-0.flac](sounds/N01/1000hz-12st-two-posterior-0.flac) |
# | Posterior draw 2, two streams | ![1000hz-12st-two-posterior-1](sounds/N01/1000hz-12st-two-posterior-1.svg) | [1000hz-12st-two-posterior-1.flac](sounds/N01/1000hz-12st-two-posterior-1.flac) |
#
# #### Prior draws
#
# Twelve scenes drawn from the prior of each hypothesis, with the sources of
# the 6 semitone stimulus (one whistle with 12 events; two whistles with 8
# and 4 events) and kernels drawn too, in the 3.1 s window, seeds 0 to 11,
# none chosen; all could be rendered and none had to be turned down.
#
# One stream:
#
# ![prior draws, one stream](sounds/N01/prior-one-sheet.svg)
#
# Two streams:
#
# ![prior draws, two streams](sounds/N01/prior-two-sheet.svg)
#
# | Prior draw | One stream | Two streams |
# | --- | --- | --- |
# | Seed 0 | [prior-one-0.flac](sounds/N01/prior-one-0.flac) | [prior-two-0.flac](sounds/N01/prior-two-0.flac) |
# | Seed 1 | [prior-one-1.flac](sounds/N01/prior-one-1.flac) | [prior-two-1.flac](sounds/N01/prior-two-1.flac) |
# | Seed 2 | [prior-one-2.flac](sounds/N01/prior-one-2.flac) | [prior-two-2.flac](sounds/N01/prior-two-2.flac) |
#
# Made by `tools/samples/aba_samples.py --a-freq 1000 --out results/sounds/N01`
# (`--priors --semitones 6`, then one process per stimulus and hypothesis;
# 18 to 29 min each on one thread of the cloud machine, four at a time) and
# `tools/samples/listen_tables.py N01`.
#
# <a id="n03-listen"></a>
#
# ### N03. The starlings' time-shift task in the model, online
#
# The cochleagrams are colored up to 85 dB, 20 dB above the 65 dB tones, which peak 35 dB below full scale, and show the whole 7.41 s. The delay is in the last triplet: the target's B tone is due at 7.170 s and comes at 7.206 s when 36 ms late.
#
# #### Stimuli
#
# The four corners of the table above: 0 and 6 semitones, with the target's
# B tone on time (sham) and 36 ms late.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | 0 semitones, target B 0 ms late | ![0st-0ms-stimulus](sounds/N03/0st-0ms-stimulus.svg) | [0st-0ms-stimulus.flac](sounds/N03/0st-0ms-stimulus.flac) |
# | 0 semitones, target B 36 ms late | ![0st-36ms-stimulus](sounds/N03/0st-36ms-stimulus.svg) | [0st-36ms-stimulus.flac](sounds/N03/0st-36ms-stimulus.flac) |
# | 6 semitones, target B 0 ms late | ![6st-0ms-stimulus](sounds/N03/6st-0ms-stimulus.svg) | [6st-0ms-stimulus.flac](sounds/N03/6st-0ms-stimulus.flac) |
# | 6 semitones, target B 36 ms late | ![6st-36ms-stimulus](sounds/N03/6st-36ms-stimulus.svg) | [6st-36ms-stimulus.flac](sounds/N03/6st-36ms-stimulus.flac) |
#
# #### Online fits, 6 semitones, 36 ms
#
# The two hypotheses (**one stream**: one whistle source, a
# frequency-modulated sinusoid, with all 69 tones as its events; **two
# streams**: one whistle with the 46 A tones, w0, and one with the 23 B
# tones, w1) run online on the 6 semitone, 36 ms stimulus exactly as above
# (`tools/other_species/time_shift_online.py`'s defaults), with each
# structure's scene at the last window rendered, and each stream alone for
# two streams. The rerun gives log posteriors −153627.4 (one stream) and
# −153062.6 (two streams), so log odds of two streams over one of 564.8,
# against 564.5 on Cho's PC (`data/N03/runs/a1000_st6_d36_*_seed0.txt`; each
# log posterior differs by 0.1 to 0.4, from the machine). The one-stream run
# took 69 min and the two-stream run 33 min on one thread of the cloud
# machine.
#
# There are **no posterior draws** here (decision V4 of listening-samples.md cannot apply): the
# online run's evidence is a Laplace estimate made window by window for the
# log odds only, and it keeps no importance draws to pick from.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | One stream | ![6st-36ms-one-fit](sounds/N03/6st-36ms-one-fit.svg) | [6st-36ms-one-fit.flac](sounds/N03/6st-36ms-one-fit.flac) |
# | Two streams | ![6st-36ms-two-fit](sounds/N03/6st-36ms-two-fit.svg) | [6st-36ms-two-fit.flac](sounds/N03/6st-36ms-two-fit.flac) |
# | Two streams: the A stream (w0) alone | ![6st-36ms-two-fit-w0](sounds/N03/6st-36ms-two-fit-w0.svg) | [6st-36ms-two-fit-w0.flac](sounds/N03/6st-36ms-two-fit-w0.flac) |
# | Two streams: the B stream (w1) alone | ![6st-36ms-two-fit-w1](sounds/N03/6st-36ms-two-fit-w1.svg) | [6st-36ms-two-fit-w1.flac](sounds/N03/6st-36ms-two-fit-w1.flac) |
#
# #### Prior draws
#
# Twelve scenes drawn from the prior of each hypothesis, with the sources of
# the 6 semitone, 36 ms stimulus (one whistle with 69 events; two whistles
# with 46 and 23 events), seeds 0 to 11, not chosen; all could be rendered.
# Of the three written as sounds, one-stream seed 2 was turned down by
# 8.7 dB and two-stream seed 1 by 18.9 dB to avoid clipping.
#
# One stream:
#
# ![prior draws, one stream](sounds/N03/prior-one-sheet.svg)
#
# Two streams:
#
# ![prior draws, two streams](sounds/N03/prior-two-sheet.svg)
#
# | Prior draw | One stream | Two streams |
# | --- | --- | --- |
# | Seed 0 | [prior-one-0.flac](sounds/N03/prior-one-0.flac) | [prior-two-0.flac](sounds/N03/prior-two-0.flac) |
# | Seed 1 | [prior-one-1.flac](sounds/N03/prior-one-1.flac) | [prior-two-1.flac](sounds/N03/prior-two-1.flac) (turned down 18.9 dB) |
# | Seed 2 | [prior-one-2.flac](sounds/N03/prior-one-2.flac) (turned down 8.7 dB) | [prior-two-2.flac](sounds/N03/prior-two-2.flac) |
#
# Made by `tools/samples/time_shift_samples.py` (`--stimuli`, `--priors`,
# then `--hypothesis one` and `two`) and `tools/samples/listen_tables.py
# N03` for the tables. 0.9 MB in all.

# %% [markdown]
# # Scene grammar: ABA streaming and search
#
# <!-- nav: ABA streaming and search -->
#
# > **Under review.** This is a working record, not reviewed
# > results. The work was done with AI assistance (Claude) and has not yet been
# > checked carefully. Numbers, methods, and interpretations may change.
#
# This page holds the scene-grammar experiments of milestone (c) that give a
# source several events: [C02](#c02), ABA streaming against the paper's
# Fig. 8D, and [C03](#c03), a search that finds the scene's structure (how
# many sources, of which kind, with which events) from the sound instead of
# being told which hypotheses to compare. Each keeps its ID as a section, and
# its old page now points here. C02 is
# [reference test 2](README.md#reference-tests). C01 (inferred
# Gaussian-process settings) is on the [Two notes](two-notes.md#c01) page.
#
# Every table and figure that this page computes has the code that made it
# folded under it (**Code**), and the whole page is also a notebook,
# [notebooks/scene-grammar.ipynb](https://github.com/choyun1/sonore-infer/blob/main/notebooks/scene-grammar.ipynb)
# ([open in Colab](https://colab.research.google.com/github/choyun1/sonore-infer/blob/main/notebooks/scene-grammar.ipynb)),
# to rerun or change. The tables of the October C02 run and of C03 are
# older runs written out by hand.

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
# - **ABA streaming (C02).** An ABA sequence (A, B, A, silence, repeated) is
#   heard as one galloping stream when the tones are close in frequency and
#   as two streams when they are far apart (Van Noorden, 1975). Over the
#   paper's 30 stimuli, the model's [log odds](README.md#log-odds) of two
#   streams over one are negative at 1 semitone and positive from 6
#   semitones up, at every tone rate: as reference test 2, a **pass**. At 3
#   semitones it prefers two streams by 8 to 13 (over five seeds on the two
#   closest cells), where the paper's model is slightly negative and
#   listeners are near the boundary.
# - **Search (C03).** On four two-note stimuli and three ABA sequences, the
#   search ends on the same structure as the comparison of hand-written
#   hypotheses in 7 of 7 cases when each harmonic fit starts from five f0s
#   (6 of 7 with one start: the just fifth went to note plus whistle). The
#   octave matches only because the detector never offers two notes. A 0.5 s
#   stimulus takes 20 to 74 minutes, an ABA sequence 5.7 to 9.2 hours.

# %% [markdown]
# <a id="c02"></a>
#
# ## C02. ABA sequences: one stream or two
#
# | Record | |
# | --- | --- |
# | Status | Map done (2026-10-14); seeds 0–4 for the two cells under 10 done (2026-10-14); rerun as the recipe C02 on the default model (2026-12-08 to 2026-12-09) |
# | Compared with | Fig. 8D (right), App. C.10 |
# | Code | `tools/grammar/compare_aba.py`, milestone (c) step 4 |
# | Design | [milestone (c)](../docs/design/milestone-c.md), decision C8 |
#
# ### Question
#
# The first test of the scene grammar. An ABA sequence (A, B, A, silence,
# repeated) is heard as one galloping stream when the tones are close in
# frequency and as two isochronous streams when they are far apart and fast
# (Van Noorden, 1975). Does the model's evidence for two streams over one
# follow that pattern across the paper's 30 stimuli? This page is
# [reference test 2](README.md#reference-tests).
#
# <a id="the-recipe-run"></a>
#
# ### The recipe run (2026-12-08 to 2026-12-09)
#
# The recipe `C02` (design model-library K1) runs the paper's 30 stimuli
# (described under [Setup](#setup) below: A at 1000 Hz, B 1 to 12 semitones
# higher, onset intervals of 67 to 150 ms, four ABA triplets in 3.1 s) with
# the same two hypotheses, one stream and two, on today's default model:
# each fit run to convergence (up to 15000 steps), 128 importance samples,
# 2000 variational steps, seed 0. Today's default differs from the October
# run's model: the Gaussian processes' σ and ℓ are fixed, not inferred. The
# full run took about a day on Cho's PC (from main at commit adf7559); its
# 30 outputs are in [`data/C02/full/`](data/C02/full/). The code below
# reads them back and redraws the table with the recipe's own analysis, the
# same code as `python -m sonore_infer analyze C02`.

# %%
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Audio, Markdown, display

from sonore_infer.model import Model
from sonore_infer.recipes import aba as c02
from sonore_infer.recipes import get
from sonore_infer.recipes.outputs import markdown, stored, stored_outputs

recipe = get("C02")
model = Model.default()
ear = model.observation()
print(recipe.title)
print(f"{len(recipe.conditions)} sounds x {len(recipe.seeds)} seed = {len(recipe.jobs())} jobs")

# %%
display(Markdown(markdown(stored(recipe))))

# %% [markdown]
# As [reference test 2](README.md#reference-tests) this is a **pass**:
# one stream at 1 semitone (−17 to −21) and two from 6 semitones up (+90 and
# more), at every interval. 3 semitones, which the test does not score,
# prefers two streams by 8 to 13, as in October. Unlike October, the log
# odds change little across intervals at 6 to 12 semitones; they grow with
# the frequency separation.

# %%
odds = c02.by_cell(recipe, stored_outputs(recipe))
fig, ax = plt.subplots(figsize=(7, 3.5))
for interval in sorted({i for _, i in odds}):
    steps = sorted(st for st, i in odds if i == interval)
    ax.plot(
        steps, [np.mean(odds[(st, interval)]) for st in steps], marker="o", label=f"{1000 * interval:g} ms"
    )
ax.axhline(0, color="gray", linewidth=0.8)
ax.set(
    xlabel="B above A (semitones)",
    ylabel="Log odds, two streams over one",
    title="C02: one point per stimulus, seed 0",
)
ax.legend(title="Onset interval", fontsize=8)
plt.tight_layout()

# %% [markdown]
# ### The stimuli, as the model's ear sees them
#
# 1 and 6 semitones at 100 ms, as a listener hears them and as the model's
# ear sees them: a cochleagram, the level in dB in each of 64 frequency
# channels over time.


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


near = {"stimulus": "paper", "semitones": 1.0, "interval": 0.1}
far = {"stimulus": "paper", "semitones": 6.0, "interval": 0.1}
fig, axes = plt.subplots(2, 1, figsize=(12, 6))
for ax, condition in zip(axes, [near, far], strict=True):
    waveform = c02.stimulus(condition)
    show(ear(waveform), c02.label(condition), ax)
    display(Markdown(f"{c02.label(condition)}:"), Audio(waveform.numpy(), rate=ear.fs))
plt.tight_layout()

# %% [markdown]
# ### Fit one sound yourself
#
# The same four steps the command line runs: the stimulus, the two
# hypotheses (one whistle source with all 12 tones as its events; one with
# the 8 A tones and one with the 4 B tones), a fit of each, and the log odds
# of two streams over one. Here at the quick budget (100 fit steps, 32
# importance samples, 200 variational steps), several minutes, so the
# numbers are rougher than the full run's. Use `recipe.inference` instead
# of `budget` for the full budget (about an hour per hypothesis).

# %% [slow]
budget = recipe.quick().inference
observed = ear(c02.stimulus(far))
results = {}
for hypothesis in c02.hypotheses(far, model):
    print(f"fitting {hypothesis.name}: sources {[s.name for s in hypothesis.scene.sources]}")
    results[hypothesis.name] = c02.fit(hypothesis, observed, model, budget, seed=0)
c02.compare(results)

# %% [markdown]
# ### Change the model and refit
#
# `changed` makes a variant of the model, and `differences` lists what
# changed with the row of methods.md's Options table that describes it.
# Here the Gaussian processes' σ and ℓ are inferred, as in the October run.
# Edit the cell to try another option, or another stimulus. At the quick
# budget it takes 10 to 20 minutes, so it is not run by CI.

# %% [manual]
variant = model.changed(sources={"infer_kernel": True})
print(variant.differences())
changed = {
    h.name: c02.fit(h, variant.observation()(c02.stimulus(far)), variant, budget, seed=0)
    for h in c02.hypotheses(far, variant)
}
{
    "two, default": round(c02.compare(results)["two"], 1),
    "two, kernel inferred": round(c02.compare(changed)["two"], 1),
}

# %% [markdown]
# <a id="the-october-run"></a>
#
# ### The October run (2026-10-14)
#
# #### Setup
#
# ![C02: the model, with its differences from the default marked](plots/models/C02.svg)
#
# The paper's stimuli (App. C.10): A at 1000 Hz, B 1, 3, 6, 9 or 12 semitones
# higher, onset-to-onset intervals of 67 to 150 ms, 50 ms tones at 70 dB with
# 10 ms ramps, four triplets, 3.1 s in all. Ours start 50 ms into the sound,
# because a fit cannot move an onset that starts exactly at 0 s, the edge of
# the onset prior.
#
# Two hypotheses, each started from the stimulus's own tone frequencies,
# onsets, and durations, as the paper did:
#
# - **one stream:** one whistle source with all 12 tones as its events
#   (652 parameters);
# - **two streams:** one whistle with the 8 A tones, one with the 4 B tones
#   (1280 parameters).
#
# Full model as in [C01](two-notes.md#c01): trajectories, all timing
# inferred, each GP's sigma and lengthscale inferred.
# [Variational](README.md#variational) evidence with 2000 steps,
# [seed](README.md#seed) 0. The one-stream fits run until the best log joint
# rises by less than 0.5 over 1000 Adam steps (1162 to 9532 steps). The
# two-stream fits ran 300 steps, which is enough for them: on all 30 stimuli
# they gain 0.2 from 300 to 1000 steps (see "Fit steps" below). All runs on
# Cho's PC.
#
# #### Results
#
# [Log odds](README.md#log-odds) of two streams over one, variational
# importance estimate (`data/C02/map.txt`; positive favors two streams):
#
# | Semitones \ interval (ms) | 67 | 83 | 100 | 117 | 134 | 150 |
# | --- | --- | --- | --- | --- | --- | --- |
# | 1 | −23.1 | −18.5 | −18.7 | −16.4 | −17.7 | −17.9 |
# | 3 | 11.5 | 7.8 | 13.2 | 10.2 | 10.2 | 9.5 |
# | 6 | 93.0 | 92.1 | 97.2 | 94.0 | 25.6 | 17.7 |
# | 9 | 216.9 | 66.6 | 48.1 | 41.0 | 34.1 | 33.9 |
# | 12 | 136.1 | 83.9 | 62.4 | 50.3 | 42.7 | 39.0 |
#
# The ELBO and [Laplace](README.md#laplace) estimates give the same signs everywhere. The ELBO
# is within 6.4 of this table in every cell; Laplace is within 7.1 at 1 and 3
# semitones and up to 30 higher at 6 to 12 semitones (`data/C02/map.txt`).
#
# The paper's model, read by eye from Fig. 8D (right), whose color scale
# stops at ±20: about −15 to −20 at 1 semitone, slightly negative (about −5)
# at 3, slightly positive (about +5) at 6, and +10 to +20 or more at 9 and 12,
# with little change across intervals.
#
# #### Seeds 0–4 on the two cells under 10
#
# Two cells had margins under 10, so they were rerun with seeds 1 to 4
# (`data/C02/seeds/`), as the design asks (milestone-c.md §8). The seed
# changes only the draws of the evidence estimates; the fits are the same.
# In these reruns the two-stream fit also used the stopping rule (1222
# steps); its log joint at the mode is within 0.3 of the 300-step fit and its
# Laplace evidence within 0.3.
#
# | Stimulus | Seed 0 | Seeds 1–4 | Mean (SD), seeds 0–4 |
# | --- | --- | --- | --- |
# | 3 st, 83 ms | 7.8 | 8.5, 8.9, 10.5, 9.7 | 9.1 (1.0) |
# | 3 st, 150 ms | 9.5 | 9.0, 7.9, 10.1, 9.1 | 9.1 (0.8) |
#
# Variational log odds. The ELBO gives 7.3 to 9.6 on seeds 1–4, and Laplace
# gives 6.0 and 5.4. Every seed prefers two streams, by 8 to 10.5, so the
# 3-semitone preference for two streams is not seed noise.
#
# ![C02-aba-streaming](plots/C02-aba-streaming.svg)
#
# *Log odds of two streams over one, variational importance estimate, seed 0, from [`data/C02/`](data/C02/). Top: the map with its color scale stopping at ±20, as in the paper's Fig. 8D, for comparison by eye. Bottom: the same values on their full scale.*
#
# #### What the results show
#
# - The sign follows the expected pattern at 1, 6, 9, and 12 semitones: one
#   stream at 1 semitone, two from 6 up. At 3 semitones the model prefers two
#   streams by 8 to 13, where the paper's model is slightly negative and
#   listeners are below or near Van Noorden's two-stream boundary (about 3 to
#   4 semitones).
# - Faster sequences favor two streams more at 6 to 12 semitones (6
#   semitones drops from about 95 at 67–117 ms to 18–26 at 134–150 ms).
#   The paper's model map changes little across intervals.
# - Our margins away from the boundary are much larger than the paper's
#   color scale shows. The paper averages 10 runs; this is one seed.
# - As [reference test 2](README.md#reference-tests) this is a **pass**:
#   the pass rule asks for negative log odds at 1 semitone and positive from
#   6 semitones up, at every interval, and all 24 of those cells have the
#   right sign. 3 semitones is not scored, because listeners are near the
#   boundary there. Whether the size of the log odds matches listeners is
#   not tested, because the listener data compared (Van Noorden, 1975, as
#   shown in paper Fig. 8D) are a boundary, not graded judgments.
#
# #### Fit steps
#
# With 300 Adam steps, as milestones (a) and (b) used, the one-stream fit is
# far from its mode: at 6 semitones and 100 ms its log joint is −63313,
# against −62875 when converged, and the map then read +48 there instead of
# +97 (`data/C02/run_300steps/`, `data/C02/fit_steps_check/one_fit_curve.txt`).
# At 3 semitones the 300-step map read +5 to +21. The stopping rule
# gives the same Laplace evidence as 15000 steps and variational evidence
# within 0.6, checked at 3 and 6 semitones, 100 ms
# (`data/C02/fit_steps_check/st*_one_*.txt`).
#
# #### Reproduce
#
# ```
# python tools/run_seeds.py --out aba_out --only aba --seeds 0          # both hypotheses, 300 steps
# python tools/run_seeds.py --out aba_one --only aba --seeds 0 --hypotheses one --tolerance 0.5
# python tools/grammar/aba_map.py aba_one/aba aba_out/aba > map.txt             # one from the rerun, two from the first
# python tools/run_seeds.py --out aba_seeds --only aba --seeds 1 2 3 4 --tolerance 0.5 --stimuli 3:0.083 3:0.15
# python tools/grammar/aba_fit_steps.py --semitones 6 --interval 0.1 --hypothesis one --steps 15000
# ```
#
# Each `compare_aba.py` hypothesis takes about 1 to 1.5 h on one thread of
# Cho's PC [measured]. `data/C02/cloud_1st/` holds four 1-semitone stimuli
# run in the cloud container at 300 steps: the same Laplace evidence as the
# PC, variational evidence within 5.
#
# #### Open
#
# - The 3-semitone row prefers two streams, under all five seeds where it
#   was closest; the paper's model and listeners lean to one.
# - 9 semitones at 67 ms (217) stands out from its row.
# - Milestones (a) and (b) used 300 Adam steps; whether their one-source fits
#   had converged has not been rechecked.

# %% [markdown]
# <a id="c03"></a>
#
# ## C03. Search over scene structures
#
# | Record | |
# | --- | --- |
# | Status | First pass on four (b) stimuli and three ABA stimuli; the (b) stimuli rerun with five f0 starts (2026-10-18) |
# | Compared with | App. B.2 (sequential inference); no figure |
# | Code | `src/sonore_infer/detect.py`, `src/sonore_infer/search.py`, `tools/grammar/search_scene.py`, milestone (c) step 5 |
# | Design | [milestone (c)](../docs/design/milestone-c.md), decisions C9 to C11 |
#
# ### Question
#
# Every page so far was told which hypotheses to compare (one note or two,
# one stream or two). Can the model find the best hypothesis on its own, from
# events it detects in the cochleagram? Decision C11 counts the search a
# success on a stimulus when its best hypothesis has the same structure as
# the winner of the enumerative comparison.
#
# ### Setup
#
# ![C03: the model, with its differences from the default marked](plots/models/C03.svg)
#
# Implemented from the paper's App. B.2 description only; no BASS code was
# used.
#
# - **Detector** (`detect.py`). Onsets are frames where the level rises by at
#   least 40 dB summed over channels and is a local maximum. At each onset,
#   spectral peaks of the rise become whistle candidates. Subharmonic
#   summation over the peaks gives a harmonic candidate, plus its octave above
#   and below, and a second harmonic when the peaks it leaves out fit another
#   f0. Each onset gives one group of alternative explanations.
# - **Rounds** (`search.py`). One round per onset group, fitted on the sound
#   up to the next group's onset. Each explanation's events join an existing
#   source of their kind, start a new source, or the group is left out (not
#   in the first round). Limits as the paper's: at most 4 sources, 2 new
#   sources and 3 new events per round; 20 hypotheses per round, fewest
#   sources first; the best 2 go on.
# - **Residual pass.** Run the detector on what the best fit leaves
#   unexplained (observed minus rendered, floored at zero) and add up to 2
#   more groups.
# - **Cleanup.** Merge two sources, change a source's kind, remove a source,
#   merge two events, remove an event; up to 8 moves from the best two.
# - **Evidence** (decision C10 of milestone-c.md). Each hypothesis is fitted to its mode (Adam,
#   up to 15000 steps, stopping when the log joint rises by less than 0.5 over
#   1000 steps) and screened by its [Laplace](README.md#laplace) log posterior. A Laplace that
#   fails (covariance not positive definite) leaves the hypothesis out. The
#   5 best get 2000 [variational](README.md#variational) steps and are ranked by the variational
#   importance estimate, as in [B02](two-notes.md#b02).
#
# Model as B02: FFT cochleagram, fixed kernels, likelihood SD 10 dB. One
# [seed](README.md#seed). The (b) stimuli ran with one thread each on the cloud CPU; the ABA
# stimuli ran on Cho's PC (CPU), three at once with two threads each.
#
# ### Results
#
# Log posteriors on this page are shifted by a constant so they read as
# misfit plus prior. The likelihood scores each cochleagram bin with a Gaussian
# of SD 10 dB, and its normalizing term costs log(10·√(2π)) = 3.222 nats per
# bin even for a perfect fit: 9896.5 for a 0.5 s (b) stimulus (64 channels ×
# 48 time windows) and 63502.7 for an ABA sequence (64 × 308). That term is added
# back here. It is the same for every hypothesis of a stimulus, so it cancels in
# every comparison; the raw outputs in `data/` are not shifted.
#
# Log posterior of the best structure, variational importance estimate
# (`data/C03/`), against B02's enumerative values (`data/B02/`: `vi_importance` plus
# `structure`). B02 predates the n! labeling count (decision C6 of milestone-c.md), which adds
# 0.69 to the search's two-source values:
#
# | Stimulus | Search's best | Its log posterior | Enumerative winner | Its log posterior | Same structure? | Fitted | Time (min) |
# | --- | --- | --- | --- | --- | --- | --- | --- |
# | Control, 200 Hz | one note | −64.7 | one note | −65.0 | yes | 5 | 20 |
# | Octave, 40 ms | one note | −86.6 | one note | −85.2 | yes | 5 | 21 |
# | Tritone, 40 ms | two notes | −124.3 | two notes | −119.3 | yes | 23 | 74 |
# | Just fifth, 0 ms | note + whistle | −117.5 | two notes | −115.4 | **no** | 12 | 37 |
#
# "Fitted" counts hypotheses fitted to their mode, before the 5 finalists'
# variational fits. Time is wall clock for the whole search.
#
# ### ABA sequences
#
# 1, 6 and 12 semitones at 100 ms onset to onset, 12 tones (`data/C03/aba_pc/`),
# against [C02](#c02)'s enumerative values (`data/C02/`: the
# one-stream fit from `one_converged/`, two streams from `run_300steps/`,
# `vi_importance` plus `structure`). C02 inferred each Gaussian process's sigma
# and lengthscale; this search kept them fixed, so the two are not exactly the
# same model.
#
# | Stimulus | Search's best | Its log posterior | Enumerative winner | Its log posterior | Same structure? | Fitted | Time (h) |
# | --- | --- | --- | --- | --- | --- | --- | --- |
# | 1 st | one stream, 12 tones | −145.2 | one stream | −145.8 | yes | 82 | 5.7 |
# | 6 st | two streams, A×8 and B×4 | −164.8 | two streams | −163.6 | yes | 99 | 8.1 |
# | 12 st | two streams, A×8 and B×4 | −165.2 | two streams | −165.0 | yes | 100 | 9.2 |
#
# At 1 semitone the best two-source hypothesis the search kept (−156.0, the
# last tone split off) is 10.8 below one stream; C02's two streams are 18.4
# below. At 6 and 12 semitones no one-stream hypothesis reached the finalists.
# The fitted streams sit at 1000 and 1414 Hz, and 1000 and 2000 Hz, with every
# tone in the right stream (`fitted:` lines).
#
# ### The just fifth's two-note fit (2026-10-17)
#
# Why did the search's two-note fit to the just fifth (0 ms) end about 10
# below B02's? The same two-note hypothesis was fitted from five starts,
# on current main, as the C03 search was (fits to convergence, 2000 variational
# steps; `data/C03/fifth_starts/`). The detector's candidates sit at 197
# and 304 Hz. Their spectra come from the peaks. The lower note's harmonics 4, 7
# and 10 (800, 1400, and 2000 Hz) start at the −30 dB floor, because no peak was resolved there
# next to the upper note's 900, 1500, and 2100 Hz:
#
# | Start | Variational log posterior, seed 0 | Seeds 0–4, mean (SD) |
# | --- | --- | --- |
# | Search's (197 and 304 Hz, spectra from the peaks) | −124.7 | – |
# | Search's, floored harmonics started at 0 dB | −119.5 | – |
# | Search's, f0s set to 200 and 300 Hz | −116.0 | −116.0 (1.5) |
# | B02's (200 and 300 Hz, flat spectra) | −115.5 | −114.7 (3.0) |
# | Note + whistle, the search's best | −111.5 | −115.3 (2.3) |
#
# The seed changes only the variational fit and its samples. Every seed starts the
# Adam fit at the same place. The search's own run gave −125.8 and −117.5 for its
# start and its best. It ran on code from before PR #61, so its numbers differ
# slightly. The Laplace estimates (−127 to −87) disagree with the variational ones
# by up to 33 and do not rank these fits consistently (`data/C03/fifth_starts/`).
#
# A better f0 from the detector does not fix this. A comb over the lowest six
# harmonics brought every candidate f0 on the (b) stimuli within 0.7% of the
# truth, where the peaks' average had been up to 7.5% off. The fifth then got
# 199 and 298 Hz. The four (b) searches, rerun with it
# (`data/C03/fifth_starts/comb_search/`), chose the same structures as
# before, within 2.1 of their log posteriors. The fifth's two-note fit stayed
# low, at −125.6. Fitted from 198.7 Hz, the lower note drifts down to
# 197.8 Hz instead of up to 200. Starting one or both notes 0.7% off costs 4
# to 9 against starting exactly at 200 and 300 Hz. Starting the muted harmonics at 0 dB costs
# about 9 more. Fitting first at a wider likelihood SD (40, then 20 dB) does
# not help either: from exactly 200 and 300 Hz it gives −123.2
# (`data/C03/fifth_starts/f0_sensitivity.txt`). The comb was dropped.
#
# So the two-note posterior has several modes within about 1% of the notes'
# f0s, and the [evidence](README.md#evidence), estimated around one mode, depends on which mode the
# fit reaches, by up to 15. B02's −115 comes from a fit started at the true
# f0s, which the model would not have.
#
# Several starts do find it. Both hypotheses were fitted from 16 starts, with
# the detector's f0s scaled by 0.99 to 1.02 (lower) and 0.98 to 1.01 (upper)
# (`data/C03/fifth_starts/multi_start.txt`). Of the two-note fits, 1 of 16
# reached 200.0 and 300.0 Hz. That fit has the highest log joint of the 16,
# by 4. The rest stopped 4 to 27 below it, in modes with an f0 up to 5% off. Keeping the fit with the highest log joint, as
# `evaluate` does with several starts, therefore picks the right mode. Its
# variational log posterior is −110.9 and its ELBO −117.5. The note plus
# whistle reaches nearly the same log joint from every start (within 2.3), at
# −116.4 and −118.2 for its best. With one seed, that is two notes ahead by
# 5.5 by the importance estimate and 0.7 by the ELBO. The importance estimate
# varies by 2 to 3 across seeds at one mode, so the comparison is still close.
# The search fits each hypothesis from one start, and 16 would multiply its
# harmonic fits by 16.
#
# ### Five f0 starts in the search (2026-10-18)
#
# The search now takes `f0_scales` (`--f0-scales` in `search_scene.py`).
# Each hypothesis with a harmonic source is fitted once per scale, with every
# harmonic f0 start multiplied by it, and the fit with the highest log joint
# is kept. The four (b) searches were rerun with scales 0.98, 0.99, 1, 1.01
# and 1.02 (`data/C03/multistart/`, on current main):
#
# | Stimulus | Search's best | Its log posterior | One start (above) | Enumerative winner | Same structure? | Time (min) |
# | --- | --- | --- | --- | --- | --- | --- |
# | Control, 200 Hz | one note | −63.8 | −64.7 | one note | yes | 31 |
# | Octave, 40 ms | one note | −86.1 | −86.6 | one note | yes | 31 |
# | Tritone, 40 ms | two notes | −129.8 | −124.3 | two notes | yes | not recorded |
# | Just fifth, 0 ms | two notes | −115.3 | −117.5 (note + whistle) | two notes | **yes** | 64 |
#
# The fifth's note plus whistle came second, at −117.4. The tritone's two
# notes came out 5.5 lower than with one start. Why has not been checked;
# the one-start run used code from before PR #61. The tritone's time
# was lost when the container restarted near the end; it ran with four
# threads, the others with one. The ABA searches are unchanged, because
# their candidates are all single tones (whistles), which `f0_scales` does
# not touch.
#
# ### What the results show
#
# - **Seven of seven match with five f0 starts.** With one start, six of seven
#   matched: the control, the octave, the tritone, and all three ABA sequences
#   ended with the enumerative winner's structure, and the fifth did not. On ABA
#   the search's log posteriors are within 1.2 of C02's, despite the kernel
#   difference.
# - **The octave matches for the wrong reason.** The detector does not find
#   the upper note's onset (its harmonics coincide with the lower note's even
#   harmonics), so two notes were never offered. The enumerative comparison
#   also prefers one note, so the structures agree, but the search did not
#   choose between them.
# - **The tritone needed cleanup.** The rounds' best was two notes plus a
#   whistle at 1715 Hz; cleanup removed the whistle, and that hypothesis came
#   first (−124.3, against −145.7 with the whistle).
# - **With one start, the fifth at 0 ms did not match.** The search did fit two notes, but
#   its fit reached −125.8, about 10 below B02's −115.4 for the same
#   structure. A note at 197 Hz plus a whistle at 304 Hz then scored higher
#   (−117.5). The detector's f0s are the cause. Started from 200 and 300 Hz
#   with the detector's spectra, the same fit recovers 9 of the 10. Lifting
#   the floored harmonics alone recovers 5. With the right start the two
#   notes and the note plus whistle tie: −116.0 against −115.3, over five
#   seeds with SDs of 1.5 and 2.3. But only the exact f0s give that. Starts
#   0.7% off, which the detector can reach, lose 4 to 9. So the comparison
#   hinges on which mode of the two-note posterior the fit reaches, and the
#   one-mode evidence cannot settle it. Fitting from 16 nearby starts and
#   keeping the highest log joint does find the right two-note mode. With five
#   starts in the search, two notes come first (−115.3 against −117.4 for
#   the note plus whistle), one seed.
# - **Cost.** 5 to 23 hypotheses and 20 to 74 minutes per 0.5 s stimulus on
#   one cloud CPU, within the estimate in decision C9 of milestone-c.md of 1 to 3 hours. The ABA
#   sequences (3.1 s with the 12 tones in the first 1.5 s, 12 rounds) took 82 to 100 hypotheses and 5.7 to 9.2
#   hours each on the PC. Every round refits its hypotheses from scratch on the
#   sound so far; starting each round from the previous fit would cut this.
#   Five f0 starts took the fifth from 37 to 64 minutes and the control from
#   20 to 31.
#
# ### Reproduce
#
# ```
# python tools/grammar/search_scene.py control:200
# python tools/grammar/search_scene.py two:octave:0.04
# python tools/grammar/search_scene.py two:tritone:0.04
# python tools/grammar/search_scene.py two:just_fifth:0.0
# python tools/grammar/search_scene.py aba:1:0.1 --threads 2
# python tools/grammar/search_scene.py aba:6:0.1 --threads 2
# python tools/grammar/search_scene.py aba:12:0.1 --threads 2
# python tools/grammar/search_starts.py true-f0 --seed 1
# python tools/grammar/search_scene.py two:just_fifth:0.0 --f0-scales 0.98 0.99 1 1.01 1.02
# ```
#
# Defaults: `--steps 15000 --tolerance 0.5 --variational-steps 2000 --keep 5
# --max-cleanup 8`, seed 0.
#
# ### Open
#
# - ABA at 3 semitones, where C02's preference for two streams (+8 to +13)
#   disagrees with the paper; and the search with the kernel inferred, as C02.
# - Warm starts between rounds, to bring the ABA cost down.
# - The octave's upper onset: the detector would need a cue other than a rise
#   in level at new frequencies, or the residual pass would need to find it.
# - Five f0 starts are the fewest tried that make the fifth match. Whether
#   they are enough elsewhere, and more seeds at the fifth (two notes lead by
#   2.1, within the seed SD of 1.5 to 3), are open. The ABA searches were not
#   rerun with them; their candidates have no f0.
# - More (b) stimuli and asynchronies, and more seeds.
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
# model) to yellow 20 dB above the stimulus's tones (90 dB for ABA's 70 dB
# tones, 80 dB for the two notes' 60 dB harmonics), the same within each
# section. Every sound is a 16-bit FLAC file (lossless) at 20 kHz at one
# fixed gain for all files, so loudness differences are the model's level
# differences. On the project website each link has a player.
#
# ### ABA streaming (C02)
#
# Three of C02's stimuli, chosen from its map: 1 semitone at 100 ms (the model
# favors one stream), 3 semitones at 83 ms (the closest call on the map, two
# streams by a small margin), and 6 semitones at 100 ms (two streams by a
# large margin). The hypotheses are C02's: **one stream** (one whistle
# source, a frequency-modulated sinusoid, with all 12 tones as its events)
# and **two streams** (one whistle with the 8 A tones, w0, and one with the
# 4 B tones, w1). Each is fitted exactly as on the map (one stream until the
# log joint rises by less than 0.5 over 1000 Adam steps, two streams 300
# steps; GP kernels inferred; variational evidence with 2000 steps, seed 0),
# and the best fit is rendered, with each stream alone for two streams.
# **Posterior draws** are two of the variational evidence's 256 importance
# draws, picked with probability proportional to their weights; the weights'
# effective sample size (1 / Σ w², how many equally weighted draws they are
# worth) was 1.8 to 8.3, so at 6 semitones both two-stream picks are one draw, listed once.
#
# The refits reproduce the map: log odds of two streams over one
# (variational importance estimate plus structure prior) −19.4 at 1 st
# 100 ms (map −18.7), 8.6 at 3 st 83 ms (map 7.8), and 96.7 at 6 st 100 ms
# (map 97.2); the one-stream fits stopped after 1215, 1919 and 5732 steps
# (map 1215, 1924, and 5718). All numbers are in the manifests in
# [`sounds/C02/`](sounds/C02/).
#
# #### 1 semitone, 100 ms
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus, 1 st, 100 ms | ![1st-100ms-stimulus](sounds/C02/1st-100ms-stimulus.svg) | [1st-100ms-stimulus.flac](sounds/C02/1st-100ms-stimulus.flac) |
# | Best fit, one stream | ![1st-100ms-one-fit](sounds/C02/1st-100ms-one-fit.svg) | [1st-100ms-one-fit.flac](sounds/C02/1st-100ms-one-fit.flac) |
# | Posterior draw 1, one stream | ![1st-100ms-one-posterior-0](sounds/C02/1st-100ms-one-posterior-0.svg) | [1st-100ms-one-posterior-0.flac](sounds/C02/1st-100ms-one-posterior-0.flac) |
# | Posterior draw 2, one stream | ![1st-100ms-one-posterior-1](sounds/C02/1st-100ms-one-posterior-1.svg) | [1st-100ms-one-posterior-1.flac](sounds/C02/1st-100ms-one-posterior-1.flac) |
# | Best fit, two streams | ![1st-100ms-two-fit](sounds/C02/1st-100ms-two-fit.svg) | [1st-100ms-two-fit.flac](sounds/C02/1st-100ms-two-fit.flac) |
# | Best fit, two streams: the A stream (w0) alone | ![1st-100ms-two-fit-w0](sounds/C02/1st-100ms-two-fit-w0.svg) | [1st-100ms-two-fit-w0.flac](sounds/C02/1st-100ms-two-fit-w0.flac) |
# | Best fit, two streams: the B stream (w1) alone | ![1st-100ms-two-fit-w1](sounds/C02/1st-100ms-two-fit-w1.svg) | [1st-100ms-two-fit-w1.flac](sounds/C02/1st-100ms-two-fit-w1.flac) |
# | Posterior draw 1, two streams | ![1st-100ms-two-posterior-0](sounds/C02/1st-100ms-two-posterior-0.svg) | [1st-100ms-two-posterior-0.flac](sounds/C02/1st-100ms-two-posterior-0.flac) |
# | Posterior draw 2, two streams | ![1st-100ms-two-posterior-1](sounds/C02/1st-100ms-two-posterior-1.svg) | [1st-100ms-two-posterior-1.flac](sounds/C02/1st-100ms-two-posterior-1.flac) |
#
# #### 3 semitones, 83 ms
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus, 3 st, 83 ms | ![3st-83ms-stimulus](sounds/C02/3st-83ms-stimulus.svg) | [3st-83ms-stimulus.flac](sounds/C02/3st-83ms-stimulus.flac) |
# | Best fit, one stream | ![3st-83ms-one-fit](sounds/C02/3st-83ms-one-fit.svg) | [3st-83ms-one-fit.flac](sounds/C02/3st-83ms-one-fit.flac) |
# | Posterior draw 1, one stream | ![3st-83ms-one-posterior-0](sounds/C02/3st-83ms-one-posterior-0.svg) | [3st-83ms-one-posterior-0.flac](sounds/C02/3st-83ms-one-posterior-0.flac) |
# | Posterior draw 2, one stream | ![3st-83ms-one-posterior-1](sounds/C02/3st-83ms-one-posterior-1.svg) | [3st-83ms-one-posterior-1.flac](sounds/C02/3st-83ms-one-posterior-1.flac) |
# | Best fit, two streams | ![3st-83ms-two-fit](sounds/C02/3st-83ms-two-fit.svg) | [3st-83ms-two-fit.flac](sounds/C02/3st-83ms-two-fit.flac) |
# | Best fit, two streams: the A stream (w0) alone | ![3st-83ms-two-fit-w0](sounds/C02/3st-83ms-two-fit-w0.svg) | [3st-83ms-two-fit-w0.flac](sounds/C02/3st-83ms-two-fit-w0.flac) |
# | Best fit, two streams: the B stream (w1) alone | ![3st-83ms-two-fit-w1](sounds/C02/3st-83ms-two-fit-w1.svg) | [3st-83ms-two-fit-w1.flac](sounds/C02/3st-83ms-two-fit-w1.flac) |
# | Posterior draw 1, two streams | ![3st-83ms-two-posterior-0](sounds/C02/3st-83ms-two-posterior-0.svg) | [3st-83ms-two-posterior-0.flac](sounds/C02/3st-83ms-two-posterior-0.flac) |
# | Posterior draw 2, two streams | ![3st-83ms-two-posterior-1](sounds/C02/3st-83ms-two-posterior-1.svg) | [3st-83ms-two-posterior-1.flac](sounds/C02/3st-83ms-two-posterior-1.flac) |
#
# #### 6 semitones, 100 ms
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus, 6 st, 100 ms | ![6st-100ms-stimulus](sounds/C02/6st-100ms-stimulus.svg) | [6st-100ms-stimulus.flac](sounds/C02/6st-100ms-stimulus.flac) |
# | Best fit, one stream | ![6st-100ms-one-fit](sounds/C02/6st-100ms-one-fit.svg) | [6st-100ms-one-fit.flac](sounds/C02/6st-100ms-one-fit.flac) |
# | Posterior draw 1, one stream | ![6st-100ms-one-posterior-0](sounds/C02/6st-100ms-one-posterior-0.svg) | [6st-100ms-one-posterior-0.flac](sounds/C02/6st-100ms-one-posterior-0.flac) |
# | Posterior draw 2, one stream | ![6st-100ms-one-posterior-1](sounds/C02/6st-100ms-one-posterior-1.svg) | [6st-100ms-one-posterior-1.flac](sounds/C02/6st-100ms-one-posterior-1.flac) |
# | Best fit, two streams | ![6st-100ms-two-fit](sounds/C02/6st-100ms-two-fit.svg) | [6st-100ms-two-fit.flac](sounds/C02/6st-100ms-two-fit.flac) |
# | Best fit, two streams: the A stream (w0) alone | ![6st-100ms-two-fit-w0](sounds/C02/6st-100ms-two-fit-w0.svg) | [6st-100ms-two-fit-w0.flac](sounds/C02/6st-100ms-two-fit-w0.flac) |
# | Best fit, two streams: the B stream (w1) alone | ![6st-100ms-two-fit-w1](sounds/C02/6st-100ms-two-fit-w1.svg) | [6st-100ms-two-fit-w1.flac](sounds/C02/6st-100ms-two-fit-w1.flac) |
# | Posterior draw 1, two streams | ![6st-100ms-two-posterior-0](sounds/C02/6st-100ms-two-posterior-0.svg) | [6st-100ms-two-posterior-0.flac](sounds/C02/6st-100ms-two-posterior-0.flac) |
#
# #### Prior draws
#
# Twelve scenes drawn from the prior of each hypothesis, with the sources of
# the 3 semitone, 83 ms stimulus (one whistle with 12 events; two whistles
# with 8 and 4 events) and GP kernels drawn too, in the 3.1 s window, seeds 0
# to 11, not chosen; all could be rendered and none had to be turned down.
#
# One stream:
#
# ![prior draws, one stream](sounds/C02/prior-one-sheet.svg)
#
# Two streams:
#
# ![prior draws, two streams](sounds/C02/prior-two-sheet.svg)
#
# | Prior draw | One stream | Two streams |
# | --- | --- | --- |
# | Seed 0 | [prior-one-0.flac](sounds/C02/prior-one-0.flac) | [prior-two-0.flac](sounds/C02/prior-two-0.flac) |
# | Seed 1 | [prior-one-1.flac](sounds/C02/prior-one-1.flac) | [prior-two-1.flac](sounds/C02/prior-two-1.flac) |
# | Seed 2 | [prior-one-2.flac](sounds/C02/prior-one-2.flac) | [prior-two-2.flac](sounds/C02/prior-two-2.flac) |
#
# Made by `tools/samples/aba_samples.py` (`--priors`, then one process per
# stimulus and hypothesis; 25 to 37 min each on one thread of the cloud
# machine, six at a time on four cores) and `tools/samples/listen_tables.py
# C02` for the tables. 0.7 MB in all.
#
# ### The search's finalists (C03)
#
# Two of C03's stimuli: the just fifth with both notes together (the
# search's miss: it ends on note plus whistle where the enumerative
# comparison picks two notes) and the tritone with the upper note 40 ms late
# (a hit). For each, the search is run as on this page (`search_scene.py`'s
# defaults: fits until the log joint rises by less than 0.5 over 1000 Adam
# steps, 5 finalists with variational evidence of 2000 steps, seed 0), and
# all five finalists' best fits are rendered in the search's final order,
# named by what the fit contains (each source's mean frequency). The first
# finalist's sources are also rendered alone, and it gets **posterior
# draws**: two of its variational evidence's 256 importance draws, picked
# with probability proportional to their weights (effective sample size 4.6
# for the fifth, 1.2 for the tritone, where both picks are nearly the same
# draw).
#
# The reruns end on the same best structure as `data/C03/` with the same
# number of fits (12 and 23), and the same finalists; the order of finalists
# 3 to 5, which are 45 or more below the first, changes. The finalists' log
# posteriors are within 1.6 (Laplace) of the committed ones, except the
# tritone's three-note finalist with a 254 Hz note (5.5 lower), and within
# 9.6 (variational, largest for finalists 45 or more below the first); the
# fifth's top two are −10012.4 and −10017.0 (variational, raw, not
# shifted as in C03's tables) against −10014.0 and −10022.3. Prior draws
# are not repeated here: the search's sources have the priors of
# [B04](two-notes.md#prior-draws) and
# [C02](#prior-draws). All numbers are in the manifests
# in [`sounds/C03/`](sounds/C03/).
#
# #### Just fifth, both notes together (0 ms)
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus, just fifth, both notes together | ![two-just_fifth-0.0-stimulus](sounds/C03/two-just_fifth-0.0-stimulus.svg) | [two-just_fifth-0.0-stimulus.flac](sounds/C03/two-just_fifth-0.0-stimulus.flac) |
# | Finalist 1, best fit: note at 201 Hz plus a whistle at 305 Hz | ![two-just_fifth-0.0-final-1-fit](sounds/C03/two-just_fifth-0.0-final-1-fit.svg) | [two-just_fifth-0.0-final-1-fit.flac](sounds/C03/two-just_fifth-0.0-final-1-fit.flac) |
# | Finalist 1, best fit: its whistle (source 0) alone | ![two-just_fifth-0.0-final-1-fit-source0](sounds/C03/two-just_fifth-0.0-final-1-fit-source0.svg) | [two-just_fifth-0.0-final-1-fit-source0.flac](sounds/C03/two-just_fifth-0.0-final-1-fit-source0.flac) |
# | Finalist 1, best fit: its note (source 1) alone | ![two-just_fifth-0.0-final-1-fit-source1](sounds/C03/two-just_fifth-0.0-final-1-fit-source1.svg) | [two-just_fifth-0.0-final-1-fit-source1.flac](sounds/C03/two-just_fifth-0.0-final-1-fit-source1.flac) |
# | Finalist 1, posterior draw 1 | ![two-just_fifth-0.0-final-1-posterior-0](sounds/C03/two-just_fifth-0.0-final-1-posterior-0.svg) | [two-just_fifth-0.0-final-1-posterior-0.flac](sounds/C03/two-just_fifth-0.0-final-1-posterior-0.flac) |
# | Finalist 1, posterior draw 2 | ![two-just_fifth-0.0-final-1-posterior-1](sounds/C03/two-just_fifth-0.0-final-1-posterior-1.svg) | [two-just_fifth-0.0-final-1-posterior-1.flac](sounds/C03/two-just_fifth-0.0-final-1-posterior-1.flac) |
# | Finalist 2, best fit: two notes, 197 and 301 Hz | ![two-just_fifth-0.0-final-2-fit](sounds/C03/two-just_fifth-0.0-final-2-fit.svg) | [two-just_fifth-0.0-final-2-fit.flac](sounds/C03/two-just_fifth-0.0-final-2-fit.flac) |
# | Finalist 3, best fit: a whistle at 201 Hz plus notes at 299 and 391 Hz | ![two-just_fifth-0.0-final-3-fit](sounds/C03/two-just_fifth-0.0-final-3-fit.svg) | [two-just_fifth-0.0-final-3-fit.flac](sounds/C03/two-just_fifth-0.0-final-3-fit.flac) |
# | Finalist 4, best fit: notes at 201 and 299 Hz plus a whistle at 391 Hz | ![two-just_fifth-0.0-final-4-fit](sounds/C03/two-just_fifth-0.0-final-4-fit.svg) | [two-just_fifth-0.0-final-4-fit.flac](sounds/C03/two-just_fifth-0.0-final-4-fit.flac) |
# | Finalist 5, best fit: a note at 299 Hz plus whistles at 199 and 391 Hz | ![two-just_fifth-0.0-final-5-fit](sounds/C03/two-just_fifth-0.0-final-5-fit.svg) | [two-just_fifth-0.0-final-5-fit.flac](sounds/C03/two-just_fifth-0.0-final-5-fit.flac) |
#
# #### Tritone, upper note 40 ms late
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus, tritone, upper note 40 ms late | ![two-tritone-0.04-stimulus](sounds/C03/two-tritone-0.04-stimulus.svg) | [two-tritone-0.04-stimulus.flac](sounds/C03/two-tritone-0.04-stimulus.flac) |
# | Finalist 1, best fit: two notes, 200 and 274 Hz | ![two-tritone-0.04-final-1-fit](sounds/C03/two-tritone-0.04-final-1-fit.svg) | [two-tritone-0.04-final-1-fit.flac](sounds/C03/two-tritone-0.04-final-1-fit.flac) |
# | Finalist 1, best fit: its note (source 0) alone | ![two-tritone-0.04-final-1-fit-source0](sounds/C03/two-tritone-0.04-final-1-fit-source0.svg) | [two-tritone-0.04-final-1-fit-source0.flac](sounds/C03/two-tritone-0.04-final-1-fit-source0.flac) |
# | Finalist 1, best fit: its note (source 1) alone | ![two-tritone-0.04-final-1-fit-source1](sounds/C03/two-tritone-0.04-final-1-fit-source1.svg) | [two-tritone-0.04-final-1-fit-source1.flac](sounds/C03/two-tritone-0.04-final-1-fit-source1.flac) |
# | Finalist 1, posterior draw 1 | ![two-tritone-0.04-final-1-posterior-0](sounds/C03/two-tritone-0.04-final-1-posterior-0.svg) | [two-tritone-0.04-final-1-posterior-0.flac](sounds/C03/two-tritone-0.04-final-1-posterior-0.flac) |
# | Finalist 1, posterior draw 2 | ![two-tritone-0.04-final-1-posterior-1](sounds/C03/two-tritone-0.04-final-1-posterior-1.svg) | [two-tritone-0.04-final-1-posterior-1.flac](sounds/C03/two-tritone-0.04-final-1-posterior-1.flac) |
# | Finalist 2, best fit: two notes plus a whistle at 1708 Hz | ![two-tritone-0.04-final-2-fit](sounds/C03/two-tritone-0.04-final-2-fit.svg) | [two-tritone-0.04-final-2-fit.flac](sounds/C03/two-tritone-0.04-final-2-fit.flac) |
# | Finalist 3, best fit: a note at 199 Hz plus whistles at 266 and 1706 Hz | ![two-tritone-0.04-final-3-fit](sounds/C03/two-tritone-0.04-final-3-fit.svg) | [two-tritone-0.04-final-3-fit.flac](sounds/C03/two-tritone-0.04-final-3-fit.flac) |
# | Finalist 4, best fit: three notes, 200, 274, and 1711 Hz | ![two-tritone-0.04-final-4-fit](sounds/C03/two-tritone-0.04-final-4-fit.svg) | [two-tritone-0.04-final-4-fit.flac](sounds/C03/two-tritone-0.04-final-4-fit.flac) |
# | Finalist 5, best fit: three notes, 201, 254 and 275 Hz | ![two-tritone-0.04-final-5-fit](sounds/C03/two-tritone-0.04-final-5-fit.svg) | [two-tritone-0.04-final-5-fit.flac](sounds/C03/two-tritone-0.04-final-5-fit.flac) |
#
# Made by `tools/samples/search_samples.py two:just_fifth:0.0` and
# `two:tritone:0.04` (30 and 56 min on one thread of the cloud machine) and
# `tools/samples/listen_tables.py C03`.

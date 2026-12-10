# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Two simultaneous notes (B04, reference test 7)
#
# The notebook for the [Two notes](../results/two-notes.md#b04) results page. Two harmonic
# notes start at the same time, or a few milliseconds apart: a just fifth, a tritone (twice,
# once with different spectra) and an octave, plus four single notes as controls. For each
# sound the model compares hypotheses about what made it: one harmonic note, two notes, or
# one note plus whistles. Listeners hear two notes for the fifth and the tritones, and one for
# the octave (the octave's harmonics all belong to its lower note).
#
# How the model compares hypotheses: for each hypothesis it finds the most probable values of
# its latent variables (f0, levels, onset and offset times), then estimates the hypothesis's
# marginal likelihood p(sound | hypothesis) from the posterior around that peak
# ([methods §3](../docs/methods.md)). The **log odds** of a hypothesis is its log posterior
# minus that of the best one-note hypothesis; positive favors it.
#
# The notebook has four parts: hear the stimuli; read the stored full run and redraw the
# page's table; rerun one sound at a short budget; change the model and rerun.

# %%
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

# %%
import matplotlib.pyplot as plt
from IPython.display import Audio, Markdown, display

from sonore_infer.erb import erb_to_freq
from sonore_infer.model import Model
from sonore_infer.recipes import get
from sonore_infer.recipes import two_notes as b04
from sonore_infer.recipes.outputs import markdown, stored

recipe = get("B04")
print(recipe.title)
print(f"{len(recipe.conditions)} sounds x {len(recipe.seeds)} seeds = {len(recipe.jobs())} jobs")
print(recipe.inference)

# %% [markdown]
# ## 1. The stimuli
#
# Each sound as a listener hears it, and as the model's ear sees it: a cochleagram, the level
# in dB in each of 64 frequency channels over time. The fit compares this cochleagram with the
# one each hypothesis predicts.

# %%
model = Model.default()
ear = model.observation()


def show(observed, title, ax):
    """A cochleagram [dB], channels by 10 ms frames, labelled by channel center frequency."""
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


fifth = {"interval": "just_fifth", "asynchrony": 0.0}
octave = {"interval": "octave", "asynchrony": 0.0}
fig, axes = plt.subplots(1, 2, figsize=(12, 3))
for ax, condition in zip(axes, [fifth, octave], strict=True):
    waveform = b04.stimulus(condition)
    show(ear(waveform), b04.label(condition), ax)
    display(Audio(waveform.numpy(), rate=ear.fs))
plt.tight_layout()

# %% [markdown]
# ## 2. The stored full run
#
# The full run (27 sounds, seeds 0 to 9, up to 15000 fit steps) took about a day on Cho's PC.
# Its outputs are in `results/data/B04/full/`. The table below is recomputed here from those
# files by the recipe's own analysis, the same code as `python -m sonore_infer analyze B04`.

# %%
display(Markdown(markdown(stored(recipe))))

# %% [markdown]
# ## 3. Fit one sound, step by step
#
# The same four steps the command line runs: the stimulus, the hypotheses compared on it, a fit
# of each, and the log odds. Here at the quick budget (100 fit steps, 32 importance samples,
# 200 variational steps), a few minutes in all; the numbers are rougher than the full run's.
# Use `recipe.inference` instead for the full budget (about an hour per sound).

# %%
budget = recipe.quick().inference
observed = ear(b04.stimulus(octave))
results = {}
for hypothesis in b04.hypotheses(octave, model):
    sources = [source.name for source in hypothesis.scene.sources]
    print(f"fitting {hypothesis.name}: sources {sources}")
    results[hypothesis.name] = b04.fit(hypothesis, observed, model, budget, seed=0)
b04.compare(results)

# %% [markdown]
# Each result holds the best fit's latent values (`.fit.params`), the evidence estimates
# (`.evidence.laplace`, `.evidence.importance`, `.variational.importance`) and the structure
# prior (`.structure_log_prior`). For example, the mean f0 of each source of the two-note
# hypothesis's best fit, in Hz (the latent is on the ERB-number scale). The fit starts at the
# notes' f0s, 200 and 400 Hz; at the quick budget it barely moves from there.

# %%
two = results["two"]
{
    source.name: round(float(erb_to_freq(two.fit.params[f"{source.name}.f0_mean"]).mean()), 1)
    for source in next(h for h in b04.hypotheses(octave, model) if h.name == "two").scene.sources
}

# %% [markdown]
# ## 4. Change the model and refit
#
# The model is one value; `changed` makes a variant, and `differences` lists what changed with
# the row of methods.md's Options table that describes it. Here the likelihood's standard
# deviation (how far the observed cochleagram may stray from the predicted one, in dB) goes
# from 10 to 8 dB, so the model trusts the sound's detail more. Edit this cell to try another
# option, or another sound.

# %%
variant = model.changed(noise={"sigma_db": 8.0})
print(variant.differences())
changed = {
    h.name: b04.fit(h, variant.observation()(b04.stimulus(octave)), variant, budget, seed=0)
    for h in b04.hypotheses(octave, variant)
}
{h: (round(before, 1), round(b04.compare(changed)[h], 1)) for h, before in b04.compare(results).items()}

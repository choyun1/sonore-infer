# %% [markdown]
# # Online inference: buildup, speed, and reset after silence
#
# <!-- nav: Online inference and reset -->
#
# > **Under review.** This is a working record, not reviewed
# > results. The work was done with AI assistance (Claude) and has not yet been
# > checked carefully. Numbers, methods, and interpretations may change.
#
# This page holds the experiments that run the scene model online: the
# [evidence](README.md#evidence) is added up window by window as the sound
# arrives, as a listener hears it, instead of from the whole sound at once.
# [O01](#o01) checks the online answer against batch fits on the buildup of
# streaming (the paper's Fig. 8F), [O02](#o02) makes the online runs faster
# without changing that answer, and [O03](#o03) asks whether streaming resets
# after a silence, as it does for listeners. Each keeps its ID as a section,
# and its old page now points here. O01 is
# [reference test 3](README.md#reference-tests) and O03 reference test 4.
# How every experiment is set up is in
# [how the experiments work](README.md#how-the-experiments-work).
#
# Every table and figure that this page computes has the code that made it
# folded under it (**Code**), and the whole page is also a notebook,
# [notebooks/online.ipynb](https://github.com/choyun1/sonore-infer/blob/main/notebooks/online.ipynb)
# ([open in Colab](https://colab.research.google.com/github/choyun1/sonore-infer/blob/main/notebooks/online.ipynb)),
# to rerun or change. The tables of the October and November runs are older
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
# - **Buildup (O01).** Listeners hearing a repeated ABA triplet report two
#   streams more often over the first seconds. Run online in one pass, the
#   model's [log odds](README.md#log-odds) of two streams over one rise at
#   every triplet. In the recipe run on today's default model (100 ms
#   windows, each fitted until it stops improving, the latents of the last
#   1 s still refitted, 2026-12-12) they go from −3.3 to +16.6 over 6
#   triplets at 4 semitones and from +17.0 to +130.2 at 8. The October runs
#   with 50 ms windows gave −3.3 to 16.3 and 10.0 to 131.9, close to batch
#   fits of the same prefixes (−3.6 to 11.9 and 6.1 to 118.5). As reference
#   test 3, a **pass** (the test asks only that the odds rise).
# - **Identical tones (O01).** With A and B the same tone (0 semitones),
#   listeners hear one stream. Over 60 triplets (30 s) the model's log odds
#   stay negative: −10.4 after the first triplet, down to −41.1 at 13 s,
#   then climbing back to −17.5 at 30 s. As reference test 5, a **pass**.
#   Batch fits of the whole sound so far (2026-12-20) favor one stream more
#   strongly at every length: −59.2 at 20 s and −50.6 at 30 s. So most of
#   the online climb comes from how the online run adds up the evidence
#   with its past frozen and summarized; the batch log odds also rise after
#   20 s, by 8.6 to 30 s.
# - **Speed (O02).** Rendering each event over its own span (online-speed.md, S1), the
#   evidence every 0.5 s instead of every window (online-speed.md, S2), 100 ms windows, and a
#   second-order summary of the frozen past (online-speed.md, S4) cut the 8-semitone run's
#   window time from 5,598 s to 527 s, with the log odds within 3 of O01's
#   run of the same window length at every triplet (the rule of decision S6 in online-speed.md).
#   L-BFGS in place of Adam (online-speed.md, S3) failed that rule and was dropped, and
#   Cho's GPU was 2.5 to 4.5 times slower than the same PC's CPU.
# - **Reset after silence (O03).** The model gets both listening studies
#   wrong. In Beauvois & Meddis (1997) it hears the test alone as two
#   streams (log odds 122) where listeners heard one, and the 10 s inducer
#   changes it in the wrong direction and with no decay over the silence.
#   In Cusack et al. (2004) a 1 s gap leaves the decision leaning to two
#   streams, where listeners start again from one stream after any gap.
#   The cause, as far as checked, is the rhythm prior. In the recipe run on
#   today's default model (2026-12-11 to 2026-12-12) the second sequence's
#   log odds are up to 40.5 (4 semitones) and 53.5 (6 semitones) above a
#   fresh sequence's, where the test allows 3.5: as reference test 4, a
#   **miss**. With the reset rule of decision E12 of order-effects-reset.md (an option, not the default:
#   after 0.5 s of silence the decision is emptied and the sources end), the
#   second sequence builds up like a fresh one within 3.8 at 6 semitones;
#   at 4 semitones it strays by up to 18.8 at this budget, as the older
#   runs did before a larger fit budget removed the stray.

# %% [markdown]
# <a id="o01"></a>
#
# ## O01. Buildup of streaming, batch and online
#
# | Record | |
# | --- | --- |
# | Status | First pass done; online fits per window to convergence added (2026-10-14); sweeps of lag and window added (2026-10-15); rerun as the recipe O01 on the default model, with identical tones over 60 triplets (reference test 5) added (2026-12-12 to 2026-12-19) |
# | Compared with | Fig. 8F (right), App. C.11 |
# | Code | `src/sonore_infer/online.py`, `tools/online/online_buildup.py`, `src/sonore_infer/stimuli/buildup.py` |
# | Design | [online inference](../docs/design/online.md), step 2 |
#
# ### Question
#
# Listeners hearing a repeated ABA triplet report two streams more often
# over time. The paper reproduced this offline, one sequence of 1 to 6
# triplets at a time. Can the model update its belief as the sound arrives,
# window by window, and give the same curve in one pass (online.md,
# decisions O1–O9)? This experiment is [reference test 3](README.md#reference-tests).

# %% [markdown]
# <a id="o01-the-recipe-run"></a>
#
# ### The recipe run (2026-12-12 to 2026-12-19)
#
# The recipe `O01` (design model-library K1) runs App. C.11's ABA triplets
# (A at 500 Hz, B 4 or 8 semitones higher, 50 ms tones at 55 dB, 125 ms
# onset to onset, after 50 ms of silence; described under
# [the older runs](#o01-older-runs) below) over 6 triplets, and the same sequence at 0
# semitones, identical tones, over 60 triplets (30.05 s), which is
# [reference test 5](README.md#reference-tests). Both hypotheses, one
# stream and two, run online on today's default model with the budget of
# decision E7 of order-effects.md: 100 ms windows, each fitted until its log joint gains less
# than 1 over 50 Adam steps (at most 2000), lag 1 s, the evidence every
# 0.5 s and at each triplet's end, the past summarized (O02's S4). One
# seed. The run was on Cho's PC from main at commit 7ab9e74; the 4 and 8
# semitone jobs took 10 and 13 minutes, the 0 semitone job a week. Its
# outputs are in [`data/O01/full/`](data/O01/full/).
#
# The 0 semitone job was stopped by hand on 2026-12-19, after its online
# run had reached 30.05 s, while it computed an optional check
# (`batch@online`, below) at each triplet's end: 26 of 60 were done and
# each took about 5 hours. The online numbers, which the reference tests
# read, are complete; the job's `# values:` line, which a finished job
# writes last, was rebuilt from the lines it printed (two decimals) by
# `tools/online/stopped_job.py`, as the file's last line says. The code
# below reads the outputs back and redraws the table with the recipe's own
# analysis, the same code as `python -m sonore_infer analyze O01`.

# %%
import matplotlib.pyplot as plt
from IPython.display import Audio, Markdown, display

from sonore_infer.model import Model
from sonore_infer.online import leaky_log_odds
from sonore_infer.recipes import buildup as o01
from sonore_infer.recipes import get
from sonore_infer.recipes import reset as o03
from sonore_infer.recipes.outputs import ROOT, markdown, stored, stored_outputs
from sonore_infer.stimuli import reset as reset_stimuli

recipe = get("O01")
model = Model.default()
ear = model.observation()
print(recipe.title)
print(f"{len(recipe.conditions)} sounds x {len(recipe.seeds)} seed = {len(recipe.jobs())} jobs")

# %%
display(Markdown(markdown(stored(recipe))))

# %% [markdown]
# As [reference test 3](README.md#reference-tests) this is a **pass**: the
# log odds rise at every one of the first 6 triplets at 4 and 8 semitones,
# as in October. As reference test 5 it is a **pass** too: at 60 triplets
# the model still prefers one stream, by 17.5. The curve is not flat,
# though. The log odds fall for the first 13 s (to −41.1 at 26 triplets)
# and then rise for the last 17 s, by about 1.1 per triplet over the last
# 10. Model-testing.md's entry for this test, an estimate from the timing
# prior alone (PR #119), projected a miss: two streams after about 30 s.
# The batch fits below show how much of the turn is the model's own.

# %%
outputs = stored_outputs(recipe)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for job in recipe.jobs():
    c, values = job.condition, outputs[job.name]
    odds = [values[f"lag1.odds.{n}"] for n in range(1, c["triplets"] + 1)]
    ax = axes[0] if c["triplets"] == 6 else axes[1]
    ax.plot(
        range(1, c["triplets"] + 1), odds, marker="o", markersize=3, label=f"{c['semitones']:g} st, online"
    )
# the batch check at the online run's values, as far as the 0 st job got
check = [
    line.split()
    for line in (ROOT / "results/data/O01/full/0st-60triplets-seed0.txt").read_text().splitlines()
    if line.startswith("odds: 1 ")
]
axes[1].plot(
    [int(f[2]) for f in check], [float(f[4]) for f in check], "x", color="gray", label="0 st, batch@online"
)
# batch fits of the whole sound so far, from the tones (docs/design/online-checks.md)
batch = {}
for path in sorted((ROOT / "results/data/O01/checks/prefix_batch").glob("t*_*.txt")):
    for line in path.read_text().splitlines():
        if line.startswith("result: ") and not line.startswith("result: semitones"):
            f = line.split()
            batch.setdefault(int(f[2]), {})[f[4]] = float(f[5])
batch_triplets = sorted(batch)
axes[1].plot(
    batch_triplets,
    [batch[n]["two"] - batch[n]["one"] for n in batch_triplets],
    "s",
    color="black",
    markersize=5,
    label="0 st, batch fit",
)
for ax, title in zip(axes, ["4 and 8 st, 6 triplets", "0 st (identical tones), 60 triplets"], strict=True):
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set(xlabel="Triplets heard (0.5 s each)", ylabel="Log odds, two streams over one", title=title)
    ax.legend(fontsize=8)
plt.tight_layout()

# %% [markdown]
# *Log odds of two streams over one at the end of each triplet, online,
# with the structure prior. Right, gray crosses: the Laplace estimate at
# the online run's fitted values with nothing frozen (`batch@online`), for
# the 26 triplets the stopped job computed. Black squares: batch fits of
# the sound so far at 10, 20, 26, 30, 40, 50 and 60 triplets (2026-12-20).*
#
# The `batch@online` check takes the values the online run had fitted at a
# triplet's end and recomputes the evidence of the whole sound so far at
# once, with every latent free, instead of window by window with the past
# beyond 1 s frozen and summarized. Over the 26 triplets it reached, it
# agrees in sign with the online log odds, but the two part from triplet
# 3 on: the batch check keeps falling, by about 1 per triplet, to −57.3 at
# triplet 26, while the online curve levels off near −41. So the online
# curve's leveling off, and perhaps its later climb, may come from how the
# online run treats the past rather than from the model itself. The check
# was stopped before the climb, and it cannot be resumed on its own,
# because the online run's fitted values were not saved.
#
# **Batch fits of the sound so far (2026-12-20).** To settle it, each
# hypothesis was fitted to the stimulus cut at 10, 20, 26, 30, 40, 50 and
# 60 triplets, from the tones, with every latent free and nothing
# summarized, and its Laplace estimate taken
# ([`tools/online/prefix_batch.py`](../tools/online/prefix_batch.py); design
# [online-checks.md](../docs/design/online-checks.md); outputs in
# [`data/O01/checks/prefix_batch/`](data/O01/checks/prefix_batch/)). The
# plain Laplace Hessian would have taken an estimated 250 hours at 30 s;
# built from the scene's structure it is the same matrix up to rounding
# (checked to 10⁻¹¹ of its largest entry up to 6.55 s) and took about
# 5 minutes per hypothesis.
#
# | Triplets | Time (s) | Online | `batch@online` | Batch fit | Online minus batch fit |
# |---|---|---|---|---|---|
# | 10 | 5.05 | −32.0 | −36.9 | −37.2 | 5.2 |
# | 20 | 10.05 | −39.9 | −51.2 | −52.6 | 12.7 |
# | 26 | 13.05 | −41.1 | −57.3 | −56.2 | 15.1 |
# | 30 | 15.05 | −40.7 | | −58.2 | 17.5 |
# | 40 | 20.05 | −36.5 | | −59.2 | 22.7 |
# | 50 | 25.05 | −28.6 | | −56.3 | 27.7 |
# | 60 | 30.05 | −17.5 | | −50.6 | 33.1 |
#
# The batch fits reach the same log joint as the online run at the same
# time, within 0.6 (for example −612,654.6 against −612,654.1 for one
# stream at 30 s), so the two differ in how the evidence is added up, not
# in how well the sound is fitted. The online log odds sit above the batch
# ones by an amount that grows steadily with the sound, from 5 at 5 s to
# 33 at 30 s; that is the error of the online run's shortcuts (the past
# frozen after 1 s and summarized), and which of the two causes it is not
# yet measured. The batch log odds themselves fall until about 20 s and
# then rise by 8.6 to 30 s, while still favoring one stream by 50.6. So
# almost half of the online climb from 20 to 30 s (8.6 of 19.0) is in
# the batch evidence too, and the rest comes from the shortcuts. Each
# batch fit stopped after 200 steps, because it gained less than 1 in log
# joint over them; one fit per length was run.

# %% [markdown]
# ### The stimuli, as the model's ear sees them
#
# The first 3 s at 0 and 8 semitones, as a listener hears them and as the
# model's ear sees them: a cochleagram, the level in dB in each of 64
# frequency channels over time.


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


same = {"semitones": 0.0, "triplets": 6}
far = {"semitones": 8.0, "triplets": 6}
fig, axes = plt.subplots(2, 1, figsize=(12, 6))
for ax, condition in zip(axes, [same, far], strict=True):
    waveform = o01.stimulus(condition)
    label = f"{condition['semitones']:g} st, {condition['triplets']} triplets"
    show(ear(waveform), label, ax)
    display(Markdown(f"{label}:"), Audio(waveform.numpy(), rate=ear.fs))
plt.tight_layout()

# %% [markdown]
# ### Run one sound yourself
#
# The same steps the command line runs: the stimulus, the two hypotheses
# (one whistle source with every tone as its events; one with the A tones
# and one with the B tones), each run online, and the log odds of two
# streams over one. Here at the recipe's quick budget (30 Adam steps per
# window, no stopping rule) on one triplet at 8 semitones, a few minutes,
# so the numbers are rougher than the full run's. Use `recipe.inference`
# for the full budget, and another condition for a longer sound (6
# triplets take about 10 minutes on Cho's PC at the full budget).

# %% [slow]
budget = recipe.quick().inference
condition = {"semitones": 8.0, "triplets": 1}
waveform = o01.stimulus(condition)
results = {h.name: o01.fit(h, waveform, model, budget, condition) for h in o01.hypotheses(condition, model)}
{end: round(odds, 1) for end, odds in o01.compare(results).items()}

# %% [markdown]
# <a id="o01-older-runs"></a>
#
# ### The older runs (2026-10-14 to 2026-10-15)
#
# #### Setup
#
# ![O01: the model, with its differences from the default marked](plots/models/O01.svg)
#
# App. C.11's stimuli: A at 500 Hz, B 4 or 8 semitones (st) higher, 50 ms tones
# at 55 dB with 10 ms ramps, 125 ms onset to onset, 1 to 6 triplets, after
# 50 ms of silence (as C.10's runs). No padding after the last triplet, so the
# sequence of n triplets is the first 0.05 + 0.5 n s of the one with 6.
# Two hypotheses, as in the paper: one whistle with every tone, or one with
# the A tones and one with the B tones, each started from the tones'
# frequencies and timings. One seed.
#
# - **Batch** (the reference): Adam on each prefix from the tones, then
#   the Laplace estimate, plus the structure prior. Run with 300 and with
#   3000 steps, and the 6-triplet one-stream fits to 10,000.
# - **Online**: one pass in 50 ms windows; each window adds its grid points
#   and any tone that has started, takes 30 or 150 Adam steps on the free
#   latents (or, "to convergence", until the fit gains less than 1 over 50
#   steps, at most 2000: decision O9 of online.md), and adds its term of the
#   evidence. The **lag** is how far back the latents are still refitted:
#   latents of the sound more than the lag in the past are frozen at their
#   fitted values. Lag infinite (nothing frozen) or 1 s; in the sweep below,
#   0.5, 1 and 2 s, and windows of 10, 50, and 100 ms. A tone's event enters
#   the scene once 20 ms of the tone has arrived (see the sweep).
# - **Leaky** (decision O10 of online.md, accepted 2026-10-14): the online window
#   terms summed with weight $e^{-a/\tau}$, where $a$ is the window's age
#   (seconds since it ended) and $\tau$ the decision's memory, from the
#   logged terms, no new inference. A smaller $\tau$ forgets the past
#   faster.
#
# #### Results
#
# Log odds of two streams over one at the end of each triplet (`data/O01/`):
#
# | Triplets | 1 | 2 | 3 | 4 | 5 | 6 |
# | --- | --- | --- | --- | --- | --- | --- |
# | 4 st, batch 300 steps | 37.3 | 87.1 | 137.7 | 186.8 | 235.3 | 285.1 |
# | 4 st, batch 3000 steps | −3.6 | −2.1 | 1.0 | 3.9 | 7.6 | 11.6 |
# | 4 st, online, to convergence, lag 1 s | −3.3 | −1.6 | 2.6 | 7.1 | 11.4 | 16.3 |
# | 4 st, online, 150 steps, lag 1 s | −2.9 | −1.4 | 6.2 | 13.0 | 18.8 | 24.7 |
# | 4 st, online, 30 steps, no lag | 148.4 | 106.8 | 119.8 | 112.0 | 118.0 | 64.0 |
# | 4 st, online, 30 steps, lag 1 s | 148.4 | 107.3 | 119.5 | 121.7 | 133.6 | 142.8 |
# | 8 st, batch 300 steps | 680.4 | 1470.0 | 2237.4 | 2988.0 | 3721.8 | 4464.2 |
# | 8 st, batch 3000 steps | 6.1 | 33.1 | 46.3 | 67.4 | 80.4 | 92.5 |
# | 8 st, online, to convergence, lag 1 s | 10.0 | 37.1 | 60.5 | 84.9 | 108.1 | 131.9 |
# | 8 st, online, 150 steps, lag 1 s | 135.7 | 95.9 | 157.8 | 204.0 | 255.7 | 295.0 |
# | 8 st, online, 30 steps, no lag | 1107.5 | 1534.0 | 1569.8 | 1521.5 | 1578.0 | 1471.9 |
# | 8 st, online, 30 steps, lag 1 s | 1107.5 | 1544.5 | 1729.5 | 1832.0 | 1950.9 | 2064.5 |
#
# ![O01-online-buildup](plots/O01-online-buildup.svg)
#
# *Log odds of two streams over one after each triplet: batch with 3000
# Adam steps (the diamond: the one-stream fit run to 10,000 steps), online
# with each window fitted to convergence and a 1 s lag, and the leaky
# decision (τ 2.5 s) from the same online run. 50 ms windows.*
#
# At 6 triplets with the one-stream fit run to 10,000 steps, the batch odds
# are 11.9 (4 st) and 118.5 (8 st). The one-stream log joint is flat from
# step 2,000 at 4 st and from step 5,000 at 8 st, where it gains 5.1 after
# step 3,000 but the Laplace estimate moves by 26: the peak's curvature, not
# the fit (`data/O01/one_stream_10000_steps_*.txt`).
#
# Leaky log odds (decision O10 of online.md) from the online runs to convergence (lag
# 1 s), structure prior included (`data/O01/leaky_p50_lag1.txt`):
#
# | Triplets | 1 | 2 | 3 | 4 | 5 | 6 |
# | --- | --- | --- | --- | --- | --- | --- |
# | 4 st, τ 1 s | −3.3 | −1.3 | 1.8 | 4.0 | 5.2 | 6.6 |
# | 4 st, τ 2.5 s | −3.3 | −1.5 | 2.3 | 5.7 | 8.2 | 11.1 |
# | 4 st, τ 5 s | −3.3 | −1.5 | 2.4 | 6.4 | 9.7 | 13.4 |
# | 8 st, τ 1 s | 5.5 | 23.0 | 31.0 | 36.9 | 39.7 | 41.7 |
# | 8 st, τ 2.5 s | 8.0 | 30.4 | 45.6 | 59.0 | 68.9 | 77.6 |
# | 8 st, τ 5 s | 9.0 | 33.5 | 52.4 | 70.4 | 85.5 | 99.8 |
#
# The same from the 150-step online runs (`data/O01/leaky_s150_lag1.txt`),
# whose one-stream fits fall short:
#
# | Triplets | 1 | 2 | 3 | 4 | 5 | 6 |
# | --- | --- | --- | --- | --- | --- | --- |
# | 4 st, τ 1 s | −6.4 | −5.6 | −0.5 | 2.4 | 3.7 | 4.1 |
# | 4 st, τ 2.5 s | −4.4 | −3.5 | 2.6 | 7.1 | 10.0 | 12.3 |
# | 4 st, τ 5 s | −3.6 | −2.5 | 4.2 | 9.6 | 13.7 | 17.4 |
# | 8 st, τ 1 s | 58.3 | −24.3 | −7.9 | −10.5 | −11.2 | −19.0 |
# | 8 st, τ 2.5 s | 102.7 | 36.2 | 67.7 | 79.0 | 91.9 | 92.3 |
# | 8 st, τ 5 s | 118.9 | 63.7 | 107.2 | 131.7 | 158.2 | 171.0 |
#
# ##### Lag and window
#
# Online, each window fitted to convergence (decision O9 of online.md), log odds at the
# end of each triplet, and the leaky odds (τ 2.5 s) at 6 triplets
# (`data/O01/st*_p50_*.txt`):
#
# | Run | 1 | 2 | 3 | 4 | 5 | 6 | leaky at 6 |
# | --- | --- | --- | --- | --- | --- | --- | --- |
# | 4 st, lag 0.5 s | −3.2 | −0.4 | 9.3 | 17.9 | 27.3 | 35.8 | 23.5 |
# | 4 st, lag 1 s | −3.3 | −1.6 | 2.6 | 7.1 | 11.4 | 16.3 | 11.1 |
# | 4 st, lag 2 s | −3.3 | −1.5 | 1.4 | 5.0 | 9.2 | 5.5 | 1.1 |
# | 8 st, lag 0.5 s | 17.6 | 45.3 | 87.5 | 122.5 | 158.7 | 193.8 | 116.7 |
# | 8 st, lag 1 s | 10.0 | 37.1 | 60.5 | 84.9 | 108.1 | 131.9 | 77.6 |
# | 8 st, lag 2 s | 10.0 | 37.1 | 57.9 | 71.8 | 101.9 | 125.7 | 73.7 |
# | 8 st, lag 1 s, 10 ms windows | 29.2 | 40.3 | 64.3 | 88.2 | 111.5 | 135.9 | 76.1 |
# | 8 st, lag 1 s, 100 ms windows | 17.0 | 36.6 | 59.1 | 82.4 | 105.5 | 129.2 | 78.3 |
#
# Windows are 50 ms unless named.
#
# ![O01-lag-window](plots/O01-lag-window.svg)
#
# *Online log odds after each triplet by lag (50 ms windows) and, at 8 st
# with a 1 s lag, by window length.*
#
# - **A shorter lag gives a steeper buildup.** With a 0.5 s lag the odds at
#   6 triplets are twice those with 1 s (35.8 against 16.3 at 4 st, 193.8
#   against 131.9 at 8 st). The one-stream past is frozen sooner, so each
#   new A–B jump is paid for again instead of being absorbed by revising
#   the whistle. A 2 s lag is close to 1 s, except where noted below.
# - **Window length barely matters after the first triplet.** At 8 st the
#   10, 50 and 100 ms runs are within 7 of each other from triplet 2 on,
#   and the leaky odds at 6 triplets within 3 (76.1, 77.6, 78.3). They
#   differ at triplet 1 (29.2, 10.0, 17.0), where the fits of the first
#   tones depend on how much of each tone the first window held.
# - **The two drops with a 2 s lag are the Hessian floor.** At 4 st the
#   odds fall from 9.2 to 5.5 at 6 triplets: in the last one-stream window
#   a direction of the posterior had no curvature and was floored, and
#   that window's term came out 8.8 above the 1 s run's. A floored term is
#   undone by the next window's, as at 2.60 s (+8.5, then −8.2 at 2.65 s),
#   but after the last window there is none. At 8 st the dip at 4 triplets
#   (71.8 against 84.9 with 1 s) comes mostly from three floored one-stream
#   windows in a row (1.95 to 2.05 s), whose terms add 9.8 to one stream
#   over the 1 s run from 1.6 to 2.05 s.
# - **Events must not enter on their ramp alone.** First run with 10 ms
#   windows, a tone's event entered the scene as soon as its onset had
#   arrived, with only its 10 ms ramp heard. The fit then pushed the
#   event's timing off the tone (the A whistle's rest became 0.45 s instead
#   of 0.2 s) and never pulled it back, and the log odds fell to −413 at 6
#   triplets (`data/O01/st8_w10_p50_lag1_ramp_entry.txt`). Lowering the
#   stopping tolerance from 1 to 0.2 did not help. Events now enter once
#   20 ms of their tone has arrived (`--heard`). The 50 and 100 ms runs are
#   unaffected: on these stimuli every event entered with at least 25 ms of
#   its tone heard.
# - **Time per window** (cloud CPU, s, one stream / two streams): lag
#   0.5 s 27 / 26 (4 st), 49 / 26 (8 st); lag 1 s 35 / 42, 50 / 43; lag 2 s
#   52 / 74, 69 / 75; at 8 st, lag 1 s, 10 ms windows 28 / 43 (300 windows),
#   100 ms 58 / 41 (36 windows, triplet ends included). Per second of sound
#   and hypothesis, 10 ms windows cost about 3 to 5 times 50 ms windows, and
#   100 ms windows about 30% less: most of the time is each window's
#   Hessian, whatever the window's length. The one-stream fit took up to
#   1556 Adam steps in a window (8 st, lag 0.5 s), and with 10 ms windows
#   reached the cap of 2000 once; two streams took at most 79 with 50 ms
#   windows and 210 with 10 ms.
#
# Checks, from the same outputs:
#
# - **The window terms add up.** With no lag, the online odds equal the
#   batch Laplace odds at the online run's own values, to 0.01 at every
#   triplet (`batch@online` column), as they must by construction.
# - **Freezing costs little here.** With a 1 s lag the online odds differ
#   from the batch Laplace odds at the same values by at most 2.3 (4 st)
#   and 22.5 (8 st).
# - **The two-stream fits agree everywhere**: batch at 300 and 3000 steps
#   and both online runs are within 3.5 of each other at every triplet.
# - **The one-stream fits do not.** At 6 triplets the one-stream log joint
#   is −62223 after 300 steps and −61889 after 3000 (4 st), −66464 and
#   −61991 (8 st). One whistle has to follow the A–B jumps against a prior
#   with a 2.5 s lengthscale, and the fit climbs slowly.
# - **Online one-stream fits to convergence**, at 6 triplets: 2 below the
#   10,000-step batch at 4 st, 11 below at 8 st; at 1 triplet 0.4 below and
#   4 below the 3000-step batch. Windows took 61 Adam steps on average for
#   two streams (at most 68) and 179 (4 st) and 378 (8 st) for one stream
#   (at most 466 and 1043).
# - **Online one-stream fits, 150 steps per window**, at 6 triplets: 11
#   below the 3000-step batch at 4 st, 200 below at 8 st (log joint plus structure);
#   the two-stream fits are within 3 of the batch.
# - **Time** on the cloud CPU (2 threads each, two runs at once), for the
#   3.05 s sequence: online no lag 2214 s (one) and 4450 s (two), lag 1 s
#   1052 and 2040 s; with 150 steps per window and lag 1 s 1787 and 5368 s;
#   to convergence with lag 1 s 2074 (4 st) and 3026 s (8 st) for one,
#   2537 and 2572 s for two;
#   batch at 6 triplets with 3000 steps 652 and 797 s.
#   Most of the online time is the Hessian of each window.
#
# #### What the results show
#
# Odds here are [log odds](README.md#log-odds) of two streams over one.
#
# - With fits run to (near) convergence, the batch odds rise with the number
#   of triplets at both separations, faster at 8 st, and start near 0 at
#   4 st: the shape of Fig. 8F. With 300 steps the rise was mostly the
#   one-stream fit falling further behind on longer sequences.
# - Online in one pass, with each window fitted until it stops improving
#   and a 1 s lag, reproduces the batch curve: at 4 st −3.3 to 16.3 against
#   −3.6 to 12.0, at 8 st 10.0 to 131.9 against 6.1 to 118.5, rising at
#   every triplet, faster at 8 st. The differences are within the
#   Laplace estimate's own sensitivity (26 at 8 st, 6 triplets) and mostly
#   the one-stream fit being 2 to 11 short. With a fixed 30 or 150 steps
#   per window, one stream fell far behind at the A–B jumps and the online
#   odds were too high.
# - The stopping rule puts the effort where the sound is surprising: one
#   stream takes up to 1043 steps in a window and two streams never more
#   than 68.
# - Online is not yet cheaper than batch: 680 to 990 s of computing per
#   second of sound per hypothesis with a 1 s lag, most of it in each
#   window's Hessian. These are the costs before the speed-ups of
#   [O02](#o02), which are now the tool's defaults.
# - With the leaky decision (τ 2.5 s), the odds still rise over 6 triplets
#   but more slowly each triplet, at 4 st from −3.3 to 11.1 and at 8 st
#   from 8.0 to 77.6; with τ 1 s, 8 st levels off near 40.
# - The lag, not the window, sets how fast the online odds build up: a
#   0.5 s lag doubles the slope of a 1 s lag, while 10, 50, and 100 ms
#   windows give the same curve after the first triplet. Online is
#   cheapest with long windows, because each window's Hessian costs about
#   the same whatever its length.
# - The bookkeeping of the evidence over windows is exact, and a 1 s lag
#   adds little error on this stimulus, although a toy model shows a lag
#   shorter than the kernel's lengthscale can fail badly when the past is
#   weakly observed (`tests/test_online.py`).
# - Milestone (c)'s ABA map was first run with 300 steps too. The map now
#   on [C02](scene-grammar.md#c02) runs the one-stream fits to convergence;
#   C02's "Fit steps" section gives the 300-step values (at 6 semitones and
#   100 ms, +48 with 300 steps against +97 converged).
# - As [reference test 3](README.md#reference-tests) this is a **pass**:
#   the pass rule asks for log odds that rise over the first seconds at 4
#   and 8 st, and online (to convergence, 1 s lag) they rise at every
#   triplet at both. Listeners in paper Fig. 8F report two streams more
#   often over the same 3 s; the rule tests only the direction of the rise,
#   not its size.
#
# #### How to reproduce the runs
#
# These runs predate three changes of the tool's defaults: evidence every
# 0.5 s (since 2026-10-16), and 100 ms windows and the past summarized (both
# since 2026-10-18), all from [O02](#o02). To reproduce them,
# add `--evidence-every 0 --no-summarize-past`, and `--window 0.05` where no
# window is given.
#
# ```
# python tools/online/online_buildup.py --semitones 4 --triplets 6 --lag inf 1 \
#     --batch-steps 300 > st4_w50_s30.txt
# python tools/online/online_buildup.py --semitones 4 --triplets 6 --lag \
#     --batch-steps 3000 > st4_batch3000.txt
# python tools/online/online_buildup.py --semitones 4 --triplets 6 --lag 1 \
#     --steps 150 > st4_w50_s150_lag1.txt
# python tools/online/online_buildup.py --semitones 4 --triplets 6 --lag 1 \
#     --steps 2000 --window-patience 50 > st4_w50_p50_lag1.txt
# python tools/online/leaky_odds.py st4_w50_p50_lag1.txt st8_w50_p50_lag1.txt
# python tools/online/online_buildup.py --semitones 4 --triplets 6 --lag 0.5 \
#     --steps 2000 --window-patience 50 > st4_w50_p50_lag0.5.txt
# python tools/online/online_buildup.py --semitones 8 --triplets 6 --lag 1 \
#     --window 0.01 --steps 2000 --window-patience 50 > st8_w10_p50_lag1.txt
# python tools/results_plots.py
# ```
#
# and the same with `--semitones 8`, and likewise for the other lags and
# windows (lag 2; `--window 0.1`). The run with events entering on their
# ramp is `--heard 0`.
#
# The 10,000-step one-stream fits came from a session script (Adam on the
# 6-triplet one-stream scene, log joint printed at checkpoints, then
# Laplace), not committed; `--batch-steps 10000` is the tool's equivalent,
# not run here.
#
# #### Open questions
#
# - What makes each window's Hessian cheaper; this decides whether online
#   can be cheaper than batch.
# - Floored Hessian directions in single windows (the 2 s lag drops): a
#   floor that is undone a window later suggests a better treatment of
#   near-flat directions.
# - With 10 ms windows and a stopping tolerance of 0.2, the one-stream run
#   of the first triplet went wrong (window terms near −4000, four floored
#   directions); not looked into.
# - Whether 20 ms is the right time for an event to enter, and whether a
#   real detector (milestone-c.md, C9) gives the same.
# - Whether the Laplace estimate's sensitivity to curvature (26 at 8 st
#   for a gain of 5) needs importance sampling or variational checks.
# - One seed; whether 3000 steps is converged for every prefix (the
#   6-triplet one-stream fits gained less than 4 between steps 2000 and 3000).
# - Importance sampling and variational estimates are not run here; Laplace only.

# %% [markdown]
# <a id="o02"></a>
#
# ## O02. Faster online inference
#
# | Record | |
# | --- | --- |
# | Status | S1 and S2 checked (2026-10-15), S2 the online tool's default since 2026-10-16 (Cho); S3 tried in two forms, both failed its check, dropped; stopping-rule and window sweep run 2026-10-17; 100 ms windows the online tool's default since 2026-10-18 (Cho); S4 checked 2026-10-18 and the online tool's default since (Cho); S5 measured 2026-10-18 |
# | Compared with | None; this is about cost, checked against [O01](#o01) |
# | Code | `src/sonore_infer/sources.py` (`trajectory_event`), `src/sonore_infer/online.py` (`run_online`), `tools/online/online_buildup.py`, `tools/online/online_cost.py` |
# | Design | [faster online inference](../docs/design/online-speed.md), decisions S1 to S6 |
#
# ### Question
#
# O01's online runs took about 1,000 s of computing per second of sound per
# hypothesis. Do the speed-ups of the design make them faster without
# changing the answer? The rule of decision S6 in online-speed.md: the online [log odds](README.md#log-odds) stay within 3
# of O01's at every triplet, at 8 and then 4 semitones.
#
# ### Setup
#
# ![O02: the model, with its differences from the default marked](plots/models/O02.svg)
#
# O01's reference case: App. C.11's ABA sequence of 6 triplets, 8 or 4
# semitones, lag 1 s, 50 ms windows, each window fitted until it gains less
# than 1 over 50 Adam steps (at most 2000), events entering after 20 ms of
# their tone. One [seed](README.md#seed), the cloud CPU (4 threads), as O01.
#
# - **S1**: each event rendered over its own span instead of the whole sound
#   so far. The waveform and gradients equal the old ones to rounding, which
#   a test checks (`tests/test_sources_and_fit.py`); it is on by default.
# - **S2**: the fit still every 50 ms, the [Laplace](README.md#laplace) [evidence](README.md#evidence) only every 0.5 s
#   and at each triplet's end (`--evidence-every 0.5`), opt-in when these runs were made and
#   the default of `online_buildup.py` since 2026-10-16.
# - **S3**: each window fitted by L-BFGS instead of Adam, in two forms, both
#   since removed from the code (branch history, commits 5e93e86 to
#   the one before O02's results page was added): plain L-BFGS stopping once it gains less
#   than 1 over 5 iterations, at most 200; then L-BFGS held near the
#   window's start by a quadratic pull (radius 100 Adam learning rates),
#   followed by the usual Adam fit from its point.
#
# ### Results
#
# #### Rendering each event over its span (S1)
#
# One online window of the 8-semitone case, before and after S1, median of 5,
# in ms (Hessian in s) [`data/O02/online_cost_st8_before_s1.txt`,
# `data/O02/online_cost_st8.txt`]:
#
# | Sound so far | Hypothesis | Render | Adam step | Hessian |
# |---|---|---|---|---|
# | 1.05 s | one | 8.7 → 2.1 | 39 → 14 | 8.6 → 3.7 |
# | 3.05 s | one | 52.9 → 6.8 | 184 → 36 | 49 → 12 |
# | 3.05 s | two | 54.0 → 9.5 | 197 → 48 | 98 → 26 |
#
# The O01 case rerun with S1 gives the same window terms as O01 to 0.01, and
# log odds within 0.09 at every triplet (131.85 against 131.94 at 6
# triplets) [`data/O02/st8_w50_p50_lag1.txt`]. Its windows took 2,592 s in all
# against O01's 5,598 s; a test run shared the machine for part of it, so the
# gain is if anything larger.
#
# One cheap case of each earlier milestone, old and new code side by side on
# the same machine [`data/O02/rerun/`]: the Laplace estimates are identical in
# all three; the importance-sampling estimates differ by up to 4 log units,
# as their sampling does from run to run.
#
# | Case | Laplace log odds, old → new | Importance, old → new |
# |---|---|---|
# | (a) f0 200 Hz, harmonic 2, 8 % | −34.1 → −34.2 | −28.3 → −29.4 |
# | (b) octave, 120 ms | −3.3 → −3.3 | −27.5 → −27.5 |
# | (c) ABA, 6 semitones, 100 ms | 181.9 → 181.9 | unusable in both (one stream: ESS 1) |
#
# The first run of (c) with S1 crashed: an importance sample drew an
# infinite event duration, and the new span's end overflowed. Fixed in
# PR #64 before any result was made with it.
#
# #### The evidence every 0.5 s (S2)
#
# ![O02 speed agreement](plots/O02-speed-agreement.svg)
#
# | Triplets | 1 | 2 | 3 | 4 | 5 | 6 |
# |---|---|---|---|---|---|---|
# | 8 st, O01 | 9.97 | 37.06 | 60.53 | 84.92 | 108.11 | 131.94 |
# | 8 st, S1 and S2 | 9.97 | 37.03 | 60.91 | 85.63 | 108.97 | 132.98 |
# | 4 st, O01 | −3.27 | −1.58 | 2.56 | 7.09 | 11.36 | 16.31 |
# | 4 st, S1 and S2 | −3.27 | −1.60 | 2.91 | 7.84 | 12.45 | 17.52 |
#
# [`data/O02/st8_w50_p50_lag1_e0.5.txt`, `data/O02/st4_w50_p50_lag1_e0.5.txt`]
#
# The difference is at most 1.04 at 8 semitones and 1.21 at 4, inside S6's
# 3. It grows by about 0.2 to 0.4 per triplet, so longer sequences need the
# check again. The windows took 835 s in all at 8 semitones (O01: 5,598) and
# 559 s at 4 (O01: 4,611), six to eight times less; the whole run took
# 1,108 and 833 s.
#
# #### L-BFGS steps (S3)
#
# **Plain L-BFGS.** The online log odds at 6 triplets were −1.4 million
# against O01's 132 [`data/O02/st8_w50_lbfgs_p5_lag1.txt`]. Tracing the first
# windows of the one-stream run shows why. Each window's fit moves far along
# directions that the sound heard so far hardly constrains: in the first
# window, the event's log duration rose by 2.0 (its duration seven times) for
# a gain of 1.5 in the log joint; later windows moved level deviations by 10
# to 16 dB. When the next 50 ms arrive, the fit starts far from the tones
# (log joint −16,969 at 0.2 s against −2,680 at the end of the window before)
# and does not find its way back. Adam's small steps avoid this.
#
# **L-BFGS held near the window's start, then Adam.** The pull stops the
# drift, and Adam finishes on the true log joint, so each window ends at a
# real mode. With S2 at 8 semitones [`data/O02/st8_w50_lbfgs_p50_lag1_e0.5.txt`]:
#
# | Triplets | 1 | 2 | 3 | 4 | 5 | 6 |
# |---|---|---|---|---|---|---|
# | O01 | 9.97 | 37.06 | 60.53 | 84.92 | 108.11 | 131.94 |
# | S1, S2 and S3 | 12.74 | 34.73 | 89.60 | 117.34 | 139.07 | 167.49 |
#
# Off by up to 36. The two-stream fit is the same as with Adam alone (log
# joint at the mode within 0.05 at every triplet's end); the one-stream fit
# is worse (−62,054 against −61,998 at 3.05 s, and −31,346 against −31,316
# at 1.55 s), so the odds for two streams are too high. L-BFGS lands the
# one-stream whistle in a worse basin of the rugged timing landscape, which
# Adam from the same start avoids. The time saved was 6% (1,043 s against
# 1,108 s): the one-stream fit took 19,772 evaluations of the log joint and
# its gradient against Adam's 22,737, and the two-stream fit 7,065 against
# 3,756, because each L-BFGS iteration costs 3 to 5 evaluations in its line
# search and the 50-step Adam floor still follows.
#
# On one window from a fixed start, L-BFGS does fit better and in fewer
# evaluations (on the test's toy window, log joint −5,824 after 10 iterations
# and 31 evaluations against Adam's −5,837 after 40 steps), so the failure is
# of fitting a sound that keeps arriving, where the one-stream whistle has to
# jump to each B tone, not of the optimizer. Dropped (the fallback options
# (C) and (D) of decision S3 in online-speed.md remain).
#
# #### Where the time goes after S1 and S2
#
# With S1 and S2 at 8 semitones, the two-stream fit stops at the 50-step
# floor of the stopping rule in nearly every window (3,696 steps over 60
# windows), and the one-stream fit spends hundreds of steps at each B tone's
# arrival (22,677 steps). The 12 Hessians per hypothesis take about 150 to
# 250 s of the 835 s. So the next levers are a stopping rule that can stop
# below 50 steps (decision S3 (D) of online-speed.md), 100 ms windows (O01 found the window barely
# matters, and it halves the floor), and S4.
#
# #### Look-back and window length
#
# The stopping rule of O9 ends a window's fit once it gains less than 1 over
# the last 50 Adam steps. Decision S3 (D) of online-speed.md and the end of the section above
# asked whether a shorter look-back, at the same gain per step (tolerance
# look-back/50), saves time without changing the answer, and whether 100 ms
# windows do. Each run had S1 and S2, one at a time on the cloud CPU
# [`data/O02/st{4,8}_w{50,100}_p{50,20,10,5}_lag1_e0.5.txt`; the look-back
# 50, 50 ms runs are the S2 runs above].
# Each is `online_buildup.py --semitones S --triplets 6 --lag 1 --steps 2000
# --window W --window-patience P --window-tolerance P/50`, plus
# `--no-summarize-past` since S4 became the default.
#
# Largest difference from O01's log odds over the 6 triplets, the log odds at
# 6 triplets minus the 10,000-step batch fit's (11.9 at 4 st, 118.5 at
# 8 st, from O01), and wall time:
#
# | Window | Look-back | 4 st: max diff | 4 st: minus batch | 4 st: wall | 8 st: max diff | 8 st: minus batch | 8 st: wall |
# |---|---|---|---|---|---|---|---|
# | 50 ms | 50 | 1.21 | 5.6 | 833 s | 1.04 | 14.5 | 1,108 s |
# | 50 ms | 20 | 1.46 | 5.9 | 889 s | **7.11** (1 triplet; else 1.09) | 14.5 | 1,020 s |
# | 50 ms | 10 | 1.27 | 5.7 | 764 s | **9.70** | 19.4 | 983 s |
# | 50 ms | 5 | **8.13** | 12.5 | 735 s | **39.73** | 29.3 | 984 s |
# | 100 ms | 50 | 0.41 | 4.8 | 717 s | **7.06** (1 triplet; else 1.87) | 11.8 | 956 s |
# | 100 ms | 20 | 0.75 | 4.4 | 687 s | **7.04** (1 triplet; else 1.52) | 12.2 | 931 s |
# | 100 ms | 10 | **8.18** | 6.0 | 668 s | **10.61** | 17.7 | 879 s |
# | 100 ms | 5 | **6.37** | 7.5 | 666 s | **11.24** | 24.7 | 833 s |
#
# Bold: outside S6's 3.
#
# - **The 7 at 1 triplet, 8 st, is a second basin, not the change.** Those
#   runs give log odds of 17.0 to 17.1 at 1 triplet, where O01 gives 10.0;
#   O01's own 100 ms run gives 17.0 there too
#   [`data/O01/st8_w100_p50_lag1.txt`]. Against that run, 100 ms with
#   look-back 50 is within 1.12 at every triplet, and with look-back 20
#   within 1.53. It is the window-length effect O01 reported, up to 7.
# - **Look-backs of 10 and 5 fail**, at 8 st with both windows and at 4 st
#   with 100 ms windows (and look-back 5 with 50 ms).
# - **The error, where it is large, mostly favors two streams**: the
#   one-stream fit, stopped sooner, falls further behind each B tone. That is
#   the direction design E7 of [order effects](../docs/design/order-effects.md)
#   inferred: less compute, faster buildup. Exceptions are 100 ms with
#   look-back 10 and 5 at 4 st, whose first triplet is 6 to 8 lower.
# - **The 4 st crossing does not move**: the log odds turn positive at the
#   third triplet in every run but 100 ms with look-back 5 (the second).
# - **Every run sits above the 10,000-step batch fit**, as O01 did; the
#   passing runs by 4 to 6 at 4 st and 12 to 15 at 8 st.
#
# The look-back saves little because it is not where the time goes. With
# look-back 5 the two-stream fit takes 300 Adam steps in all (look-back 50:
# 3,693) and still takes 175 s against 255 s: most of that is its 12
# Laplace estimates. The one-stream fit's steps hardly fall (10,755 to
# 9,001 at 4 st, 22,677 to 20,474 at 8 st): it stops because it has
# stopped gaining, not at the floor. 100 ms windows save 14 to 18% of the
# wall time, from fewer windows. So the cheapest runs that pass S6 (against
# O01's own 100 ms run at 8 st) are 100 ms windows with look-back 50 or 20,
# about a sixth faster than now.
#
# #### Summarizing the past (S4)
#
# With S4 (`--summarize-past`), the likelihood of the cochleagram's time
# windows that only frozen latents and the trajectory means reach is
# replaced by its second-order expansion in the means, taken when each
# window joins that past; each step renders and compares only the rest, from
# about the lag on (`run_online(summarize_past=True)`). The O01 case, 100 ms
# windows, look-back 50, against the same runs without it from the sweep
# above [`data/O02/st{8,4}_w100_p50_lag1_e0.5{,_s4}.txt`]:
#
# | | Max diff from the run without S4 | Window time, without → with | Wall time, without → with |
# |---|---|---|---|
# | 8 st | 0.05 | 687 → 527 s | 956 → 803 s |
# | 4 st | 0.07 | 452 → 369 s | 717 → 643 s |
#
# The fits land at the same modes (one-stream log joint at 3.05 s within
# 0.02 of the run without S4). So S4 passes S6 wherever the runs without it
# did. The gain grows with the sound: per Adam step of the one-stream fit at
# 8 st, including its share of the Laplace estimates, the time rose from 9
# to 41 ms between 0.5 and 3 s without S4, and from 10 to 24 ms with it.
# What still grows is, I infer, the prior, whose trajectories cover the whole
# sound so far; I have not timed it separately.
#
# #### The GPU against the CPU (S5)
#
# Decision S5 (B) of online-speed.md: the same code on Cho's PC (Ryzen 5 7600X3D, 6 threads; RTX
# 2070 SUPER), with `--device cuda` or `cpu` [`data/O02/s5/`]. One window of
# the 8-semitone case, median of 5, ms (Hessian in s), next to the cloud
# CPU's (4 threads, `data/O02/online_cost_st8.txt`):
#
# | Sound so far | Hypothesis | Adam step: GPU / PC CPU / cloud | Hessian: GPU / PC CPU / cloud |
# |---|---|---|---|
# | 0.55 s | one | 23 / 8 / 59 | 2.5 / 0.7 / 1.4 |
# | 1.05 s | two | 57 / 13 / 16 | 18 / 5.0 / 9.7 |
# | 3.05 s | one | 98 / 27 / 36 | 19 / 6.6 / 12 |
# | 3.05 s | two | 86 / 34 / 48 | 41 / 16 / 26 |
#
# (The cloud's 59 ms at 0.55 s is likely a first-call cost; the other
# cloud rows follow the PC CPU's.) The GPU is 2.5 to 4.5 times slower than the
# PC's CPU at every size, and the PC's CPU 1.3 to 2 times faster than the
# cloud's. The whole 8-semitone run with S4 on the GPU gives the same answer
# (log odds within 0.15 of the cloud run at every triplet, the same modes)
# in 1,288 s of windows against the cloud CPU's 528 s.
#
# Why, I infer: each Adam step is many small operations on vectors of a few
# thousand samples, each a separate GPU launch, and the fit reads the log
# joint back every step; the 2070 also runs float64 at a small fraction of
# its float32 rate. Decision S5 (C) of online-speed.md, float32 for the fit, might change the
# second but not the first; not tried. So the online runs stay on CPUs, and
# the PC's CPU is the faster one for long jobs [inferred from the window
# costs; no full run on the PC's CPU yet].
#
# #### The 4 and 8 st runs at a larger budget (2026-11-05)
#
# O03 found that at Cusack et al.'s 4 st the usual budget (2000 steps,
# patience 50) stops the one-stream fit short. The S4 runs above, rerun
# with 6000 steps and patience 200 [`data/O02/budget/`], stay within 0.7 of
# them at 4 st and 2.3 at 8 st at every triplet, inside S6's 3, so these
# stimuli are not affected. Table in
# [O03](#o03), section "A check of 6 st, Beauvois & Meddis, and O02 at the same budget".
#
# ### Open questions
#
# - What still grows with the sound under S4 (the prior, inferred). S3 (D)
#   is answered above and dropped; S5 (C), float32 on the GPU, not tried.
#
# ### How to reproduce the runs
#
# Rebuilt on 2026-11-01 from the settings the outputs' headers and this section's
# setup record; the commands themselves were not recorded at the time and
# have not been rerun. The runs predate today's defaults: S2 (evidence every 0.5 s) since
# 2026-10-16, 100 ms windows and S4 since 2026-10-18. The runs before S1
# (`online_cost_st8_before_s1.txt`) and with L-BFGS (S3, dropped) need the
# code of their time and cannot be made with today's tools.
#
# ```
# # look-back and window sweep (S = 4, 8; W = 0.05, 0.1; P = 50, 20, 10, 5)
# python tools/online/online_buildup.py --semitones 8 --triplets 6 --lag 1 --steps 2000 \
#     --window 0.1 --window-patience 50 --window-tolerance 1 --no-summarize-past > st8_w100_p50_lag1_e0.5.txt
# # S4 (today's default)
# python tools/online/online_buildup.py --semitones 8 --triplets 6 --lag 1 --steps 2000 \
#     --window-patience 50 > st8_w100_p50_lag1_e0.5_s4.txt
# # before S2: evidence at every window
# python tools/online/online_buildup.py --semitones 8 --triplets 6 --lag 1 --steps 2000 \
#     --window 0.05 --window-patience 50 --evidence-every 0 --no-summarize-past > st8_w50_p50_lag1.txt
# # cost per step and per Hessian; S5 adds --device cuda
# python tools/online/online_cost.py --semitones 8 > online_cost_st8.txt
# ```

# %% [markdown]
# <a id="o03"></a>
#
# ## O03. Reset of streaming after silence, online
#
# | Record | |
# | --- | --- |
# | Status | First pass, one run per stimulus; rerun as the recipe O03 on the default model (2026-12-11 to 2026-12-12); Cusack et al.'s 10 s gaps not run (see Run time) |
# | Compared with | None (the paper has no order effects); the references are two listening studies |
# | Code | `src/sonore_infer/online.py`, `src/sonore_infer/stimuli/reset.py`, `tools/online/online_reset.py`, `tools/online/reset_summary.py` |
# | Design | [order effects](../docs/design/order-effects.md), decisions E1–E7, step 3 of §7 |
#
# ### Question
#
# A batch model gives the same answer whatever order the sound arrives in;
# the online model of [O01](#o01) need not. Two studies
# interrupt a sequence with silence and disagree on what follows:
#
# - **Beauvois & Meddis (1997).** 10 s of A tones alone, a silence, then a
#   1.44 s ABAB test. The inducer makes the test sound segregated, and the
#   bias fades gradually with the silence (time constant 3.84 s). The test
#   alone always sounded coherent.
# - **Cusack et al. (2004), Experiment 3.** 10 s ABA– sequences separated by
#   silences of 1 to 10 s. After every gap, even 1 s, streaming starts again
#   from mostly one stream and builds up as from scratch, whatever the gap.
#
# Does the model's time course behave like either? Design §3 wrote down
# what to expect before any run. This experiment is
# [reference test 4](README.md#reference-tests).

# %% [markdown]
# <a id="o03-the-recipe-run"></a>
#
# ### The recipe run (2026-12-11 to 2026-12-12)
#
# The recipe `O03` (design model-library K1) runs Cusack et al.'s
# Experiment 3 stimulus at 4 and 6 semitones with 1 s of silence: a 10 s
# ABA– sequence (A at 400 Hz, 125 ms tones in 500 ms triplets, 55 dB),
# 1 s of silence, then the first 4 s of a second sequence (described under
# [the older runs](#o03-older-runs) below). The four hypotheses (one, two, one restart, two
# restart) run online on today's default model with the budget of design
# E7, as O01's recipe run: 100 ms windows, each fitted until it gains less
# than 1 over 50 Adam steps (at most 2000), lag 1 s, the evidence every
# 0.5 s, the past summarized. One seed. The run was on Cho's PC from main
# at commit 7ab9e74 and took 23 hours (4 semitones) and 24 hours (6
# semitones), two jobs at once. Its outputs are in
# [`data/O03/full/`](data/O03/full/). The code below reads them back and
# redraws the table with the recipe's own analysis, the same code as
# `python -m sonore_infer analyze O03`.

# %%
reset_recipe = get("O03")
print(reset_recipe.title)
display(Markdown(markdown(stored(reset_recipe))))

# %% [markdown]
# As [reference test 4](README.md#reference-tests) this is a **miss**, as
# in the older runs: after 1 s of silence the second sequence starts from
# where the first left off, not from where a fresh sequence starts. Its
# log odds at 0.5 s after its first onset are +16.0 (4 semitones) and
# +60.4 (6 semitones), where a fresh sequence has +3.6 and +7.0. With the
# reset rule of decision E12 of order-effects-reset.md, an option the test does not judge, the second
# sequence follows the fresh one within 3.8 at 6 semitones. At 4
# semitones it strays from it by up to 18.8 (at 3 s). The older runs
# found the same kind of stray at this budget and traced it to a
# one-restart fit that stalls and then corrects; with a larger fit budget
# (6000 steps, stopping over 200) it went away
# ([the check that the 4 st stray comes from the optimizer](#a-check-that-the-4-st-stray-comes-from-the-optimizer-2026-11-05)).

# %%
reset_outputs = stored_outputs(reset_recipe)


def leaky(values, a, b, start):
    """The window ends after ``start`` [s] and the leaky log odds of hypothesis ``a`` over ``b``
    there, from the window terms in a job's ``values`` (no structure prior)."""
    ends = sorted(
        float(k.split(".", 1)[1][: -len(".term")])
        for k in values
        if k.startswith("one.") and k.endswith(".term")
    )
    after = [e for e in ends if e > start + 1e-6]
    terms = [[float(values[f"{name}.{e:.3f}.term"]) for e in after] for name in (a, b)]
    return after, leaky_log_odds(after, terms[0], terms[1], o03.TAU)


fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, job in zip(axes, reset_recipe.jobs(), strict=True):
    c, values = job.condition, reset_outputs[job.name]
    second_onset = o03.LEAD + reset_stimuli.CU_SEQUENCE_DURATION + c["silence"]
    times, whole = leaky(values, "two", "one", 0.0)
    first = [(t - o03.LEAD, x) for t, x in zip(times, whole, strict=True) if t <= o03.LEAD + 4.0 + 1e-6]
    second = [(t - second_onset, x) for t, x in zip(times, whole, strict=True) if t > second_onset + 1e-6]
    restart_times, restart = leaky(values, "two_restart", "one_restart", second_onset)
    ax.plot(*zip(*first, strict=True), label="first sequence (fresh)")
    ax.plot(*zip(*second, strict=True), label="second sequence")
    ax.plot([t - second_onset for t in restart_times], restart, "--", label="second, reset rule (E12)")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set(xlabel="Time after the sequence's first onset (s)", title=f"{c['semitones']:g} st, 1 s of silence")
axes[0].set_ylabel("Leaky log odds, two streams over one")
axes[0].legend(fontsize=8)
plt.tight_layout()

# %% [markdown]
# *Leaky log odds (τ 2.5 s, decision O10 of online.md) of two streams over one, without
# the structure prior, against the time since a sequence's first onset:
# the first sequence's first 4 s, the second sequence's 4 s with the
# decision carried through the silence (the default), and the same 4 s
# with the reset rule (decision emptied at the second onset, restart
# hypotheses compared).*
#
# ### Run one sound yourself
#
# The recipe's quick stimulus (1 s of a 6 semitone sequence, 1 s of
# silence, 1 s of a second sequence), its four hypotheses run online at the
# quick budget (250 ms windows, 30 Adam steps each), and the leaky log odds
# of two streams over one. It takes tens of minutes, so CI does not run
# it.

# %% [manual]
quick = reset_recipe.quick()
condition = quick.conditions[0]
waveform = o03.stimulus(condition)
runs = {
    h.name: o03.fit(h, waveform, model, quick.inference, condition) for h in o03.hypotheses(condition, model)
}
{end: round(odds, 1) for end, odds in o03.compare(runs, tau=o03.TAU).items()}

# %% [markdown]
# <a id="o03-older-runs"></a>
#
# ### The older runs (2026-10-30 to 2026-11-11)
#
# #### Setup
#
# ![O03: the default model, nothing changed](plots/models/O03.svg)
#
# The model is the default; nothing in it is changed here. The reset rule
# of decision E12 of order-effects-reset.md, used in the section "With the reset rule", is a rule for
# reading out the decision (a source ends after 0.5 s of silence), applied
# in the analysis, not in the model code. The f0 floor, 87.5 or 30 Hz
# depending on the run's date, has no effect: every tone is at 400 Hz or
# above.
#
# Each study's stimuli as printed (decision E2 of order-effects.md; `stimuli/reset.py` lists the
# assumptions), after 50 ms of silence:
#
# - **Beauvois & Meddis:** A 1000 Hz, B 1420 Hz, 40 ms tones every 90 ms,
#   65 dB; silences 0, 0.5, 1, 2, 4 and 8 s, and the test alone.
# - **Cusack et al.:** A 400 Hz, B 4 or 6 semitones up, 125 ms tones in
#   500 ms ABA– triplets, 55 dB; silences 1, 2 and 5 s (10 s not run);
#   the second sequence cut to its first 4 s.
#
# Four hypotheses (decision E3 of order-effects.md): one whistle with every tone (**one**), one
# with the A tones and one with the B tones (**two**), and the same two with
# their sources ending at the silence and new ones starting after it
# (**one restart**, **two restart**). Each runs online as in O01 and O02: 100 ms
# windows, lag 1 s, each window fitted until it gains less than 1 over 50
# Adam steps (at most 2000; decision E7 of order-effects.md), the evidence every 0.5 s, the past
# summarized (online-speed.md, S4). One window spans each silence (order-effects.md, E5). Readout (order-effects.md, E4): the
# leaky decision of O10, τ 2.5 s, and the window terms beside it. Log odds on
# this section leave out the structure prior, which adds under 2. One run per
# stimulus.
#
# The runs found a bug first: a source born more than one lag after the
# start had its earlier grid points frozen at birth without ever entering an
# evidence estimate, which put the restart hypotheses 600 to 1200 too high.
# Fixed in `online.py` (commit ad75100) before these runs; with it, online
# and batch agree on a short Cusack stimulus (one restart −83,423 online
# against −83,419 batch).
#
# #### Results
#
# Raw outputs are in `data/O03/` (B&M as `bm_s<silence>.txt` and
# `bm_alone.txt`, Cusack et al. as `cu<semitones>_s<silence>.txt`); the
# tables come from `tools/online/reset_summary.py`.
#
# ##### Beauvois & Meddis
#
# ![Beauvois & Meddis](plots/O03-beauvois-meddis.svg)
#
# Log odds of two streams over one: the evidence the test adds, and the
# leaky decision at its end. The inducer adds exactly 0: both hypotheses
# explain A tones alone the same way. Listeners are their fit,
# 2.14 + 6.1 exp(−S/3.84), segregation responses out of 10.
#
# | Silence (s) | alone | 0 | 0.5 | 1 | 2 | 4 | 8 |
# | --- | --- | --- | --- | --- | --- | --- | --- |
# | Evidence over the test | 110.1 | 76.1 | 142.6 | 160.0 | 167.7 | 172.5 | 162.4 |
# | Leaky decision at the end | 122.1 | 64.8 | 113.4 | 126.4 | 132.6 | 136.7 | 129.8 |
# | Listeners, segregated of 10 | 0 | 8.2 | 7.5 | 6.8 | 5.7 | 4.3 | 2.9 |
#
# - **The baseline is already wrong.** The test alone gives two streams by
#   122, where listeners always heard one. This is the model's ABA streaming
#   at about 6 semitones and a 90 ms rate (C02 gives two streams from
#   3 semitones up).
# - **The inducer acts in the wrong direction at 0 s.** Straight after it,
#   the test favors two streams *less* (65 against 122). Listeners hear the
#   test *most* segregated there.
# - **No decay.** From 0.5 s on, the test gives a little more than the test
#   alone (113 to 137) and does not fall with the silence. Listeners' bias
#   falls from 7.5 to 2.9 over the same range.
#
# ##### Cusack et al.
#
# ![Cusack et al.](plots/O03-cusack.svg)
#
# The leaky decision through the second sequence, against the first
# sequence at the same times from its first tone:
#
# | | s after first tone | 0 | 0.5 | 1 | 2 | 3 | 4 |
# | --- | --- | --- | --- | --- | --- | --- | --- |
# | 4 st | first sequence | 0 | 3.6 | 7.7 | 17.9 | 25.7 | 30.6 |
# | | after 1 s | 28.0 | 7.8 | 16.2 | 32.6 | 53.5 | 72.1 |
# | | after 2 s | 19.3 | −13.7 | −11.8 | 20.8 | 47.4 | 39.5 |
# | | after 5 s | 7.0 | −25.6 | −25.0 | −7.7 | 3.0 | 13.3 |
# | 6 st | first sequence | 0 | 7.0 | 22.7 | 46.5 | 58.8 | 77.0 |
# | | after 1 s | 54.7 | 49.4 | 68.1 | 79.4 | 79.2 | 83.8 |
# | | after 2 s | 37.6 | 32.5 | 43.5 | 54.8 | 65.8 | 74.1 |
# | | after 5 s | 11.4 | −15.9 | 6.5 | 15.8 | 42.2 | 59.0 |
#
# Window terms (two over one) of the first 0.5 s of each sequence:
#
# | | first sequence | after 1 s | after 2 s | after 5 s |
# | --- | --- | --- | --- | --- |
# | 4 st | +3.6 | −15.2 | −29.5 | −31.3 |
# | 6 st | +7.0 | +4.7 | +1.7 | −25.3 |
#
# After that first 0.5 s, the mean term per 0.5 s window also depends on
# the gap at 4 st: +15.6, +10.7, and +3.8 after 1, 2, and 5 s, against +6.9
# in the first sequence. At 6 st it stays close to the first sequence's:
# +17.9, +15.8 and +13.9 against +17.7. `reset_summary.py` prints every
# term.
#
# - **The leak behaves as §3 said.** The decision carries 67% of its value
#   across a 1 s gap and 45% across 2 s (6 st: 80.7 at the end of the first
#   sequence, 54.7 and 37.6 after the gaps), so after 1 s the second sequence starts leaning to two streams,
#   where listeners start at one.
# - **The evidence does not simply continue: the first triplet after a gap
#   pushes towards one stream,** more after longer gaps. At 4 st the later
#   windows then build faster than a fresh sequence after 1 s and slower
#   after 5 s. After 2 s at 4 st
#   and 5 s at both, the decision dips below zero before rebuilding.
# - **So the second sequence depends on the gap,** above the first sequence
#   after 1 s, below it after 5 s. Listeners showed no Gap × Time
#   interaction.
#
# ##### Restart hypotheses
#
# Gain of each restart hypothesis over the one that continues through the
# silence, at the end of the test (log posterior differences):
#
# | | B&M 0 | 0.5 | 1 | 2 | 4 | 8 | Cu 4 st 1 | 2 | 5 | Cu 6 st 1 | 2 | 5 |
# | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
# | one restart | −56.7 | −61.1 | −29.8 | −8.2 | +12.7 | +19.6 | +5.0 | −35.0 | −34.2 | −21.2 | −21.3 | −28.0 |
# | two restart | +35.9 | +48.6 | +62.4 | +75.6 | +88.9 | +101.9 | −19.8 | −2.1 | +21.7 | −22.0 | −5.1 | +21.7 |
#
# The best hypothesis overall is two restart for every Beauvois & Meddis
# silence, two for Cusack et al.'s 1 and 2 s gaps, and two restart after
# 5 s. The model itself prefers to start its sources afresh after a 5 s gap,
# but not after 1 s, where listeners already reset.
#
# #### Why the reset fails: the rhythm prior carries the first sequence
#
# Each source's log rests between events share one mean and precision,
# integrated out (App. A.2; `priors.NormalGammaMarginal`). A source that has
# been regular for 10 s makes a long rest very unlikely, and each source
# that crosses the gap pays for it once. Two streams have two sources that
# cross a Cusack gap, one stream has one. Evaluated at the tones' nominal
# times (not the fitted ones), this prior alone moves the two-over-one log
# odds by −36, −51, and −70 for gaps of 1, 2 and 5 s against no gap, and
# makes two restart better than two by +19, +36, and +58. That has the sign
# and roughly the size of the drops in the first window after the gap and of
# the restart gains above.
#
# For Beauvois & Meddis the same calculation gives −33 at 0 s against the
# test alone, close to what was measured (76 against 110, so −34): the A
# source of **two** changes its rhythm from a tone every 90 ms to one every
# 180 ms. It does not explain the other silences (−42 to −16 predicted,
# +33 to +62 measured); what does is not checked. Nor is how much of the
# Cusack effects the frequency and level priors' fading memory adds.
#
# So, as far as checked, the model's reset comes from rhythm, and it grows
# with the gap's length, where listeners reset fully after 1 s.
#
# ##### A check with the long rest left out (order-effects-reset.md, E8, 2026-11-02)
#
# [order-effects-reset.md](../docs/design/order-effects-reset.md) E8: one
# Cusack et al. stimulus (4 st, first sequence cut to 2 s, 5 s gap, all four
# hypotheses) run twice on the cloud, unchanged and with rests longer than
# 0.75 s left out of the rhythm prior (`tools/online/reset_rest_check.py`),
# nothing else changed [measured: `data/O03/e8/`]:
#
# | | unchanged | long rest left out |
# | --- | --- | --- |
# | Window term, first 0.5 s after the gap | −3.9 | +21.6 |
# | Mean term, the 7 windows after that | +5.7 | +6.3 |
# | Evidence over the 4 s second sequence | 35.7 | 65.5 |
# | Leaky decision at its end | 23.1 | 36.2 |
# | Two restart's gain over two | +3.7 | −32.7 |
# | Best hypothesis | two restart | two |
#
# (With a 2 s first sequence the rhythm is less settled than after 10 s, so
# the unchanged drop is smaller than O03's −31.) Leaving the long rest out
# moves the first window after the gap by +25.5 towards two streams and the
# restart gain by −36, and turns the best hypothesis from restart to
# continue. So the rhythm prior is the cause of both, as inferred. Without
# it, the second sequence gives *more* two-stream evidence than a fresh one
# (65.5 against 52.0 over the first 4 s of O03's 4 st first sequence): the
# model then shows no reset at all. The rhythm prior is the only thing in
# the model that pushes towards a reset, and it is too weak and too slow.
#
# #### With the reset rule (order-effects-reset.md, E12, accepted 2026-11-02)
#
# [order-effects-reset.md](../docs/design/order-effects-reset.md) E12 (C):
# after a silence of 0.5 s or more, the leaky decision is emptied and the
# sources end, so only the restart hypotheses go on and what follows is
# heard afresh. It is a rule built in, a departure from the paper's model
# and from the model's own evidence, which prefers to continue after gaps
# under 5 s. No new runs: the restart hypotheses' window terms are already
# in the outputs (`reset_summary.py`, row "restart"; row "gated" is E12 (B),
# the decision emptied but the sources kept).
#
# ![Cusack et al. with the reset rule](plots/O03-cusack-reset-rule.svg)
#
# | | s after first tone | 0.5 | 1 | 2 | 3 | 4 |
# | --- | --- | --- | --- | --- | --- | --- |
# | 4 st | first sequence | 3.6 | 7.7 | 17.9 | 25.7 | 30.6 |
# | | reset rule, after 1 s | −1.1 | 9.8 | 4.1 | 45.2 | 44.2 |
# | | after 2 s | −0.4 | 8.8 | 11.4 | 50.1 | 47.5 |
# | | after 5 s | −0.7 | 8.5 | 18.3 | 26.8 | 30.2 |
# | 6 st | first sequence | 7.0 | 22.7 | 46.5 | 58.8 | 77.0 |
# | | reset rule, after 1 s | 8.8 | 21.1 | 44.8 | 57.8 | 78.7 |
# | | after 2 s | 8.6 | 20.5 | 44.1 | 57.7 | 78.2 |
# | | after 5 s | 7.5 | 21.2 | 44.1 | 59.8 | 70.1 |
#
# At 6 st every gap now tracks the first sequence within 7, with no
# Gap × Time interaction, as Cusack et al.'s listeners. At 4 st the 5 s gap
# tracks it within 5, but after 1 and 2 s the curve runs 7 to 14 below at
# 2 s and 14 to 24 above at 3 and 4 s. The check below traces this to the
# optimizer, not the rule.
# The rule does nothing for Beauvois & Meddis (decision E13 of order-effects-reset.md): the inducer adds
# nothing to the decision, so the test is heard as the test alone, and
# their inducer effect stays out of reach.
#
# ##### A check that the 4 st stray comes from the optimizer (2026-11-05)
#
# After the 1 and 2 s gaps, the one-stream restart fit stops for two
# evidence steps at a point that is not a maximum: one Hessian eigenvalue is
# below the floor (the `floored` column is 1 at 12.55 and 13.05 s in
# `cu4_s1.txt`), which raises its Laplace term by about 7 per step. In the
# next two steps the fit moves off that point and its terms fall by about 28
# and 19 below the usual. The 5 s gap and 6 st show no such pair.
#
# Rerun of the 1 s case, restart hypotheses only, second sequence cut to
# 3 s, on Cho's PC (`results/data/O03/check/`): once with the usual budget
# (2000 Adam steps, patience 50), once with 6000 steps and patience 200.
# The usual budget reproduces `cu4_s1.txt` within 0.1 in every window, so
# the fresh checkout gives the same numbers. With the larger budget no
# eigenvalue is floored, the one-stream terms are smooth (−10345 to −10342
# from 1 s on), and the two-stream terms move by under 0.7. The gated
# restart decision:
#
# | s after first tone | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 |
# | --- | --- | --- | --- | --- | --- | --- |
# | first sequence | 3.6 | 7.7 | | 17.9 | | 25.7 |
# | after 1 s, usual budget | −1.0 | 9.7 | 5.6 | 4.0 | 31.5 | 45.2 |
# | after 1 s, 6000 steps | −0.7 | 2.5 | 7.8 | 11.5 | 14.7 | 17.2 |
# | after 5 s, usual budget | −0.7 | 8.5 | 13.3 | 18.3 | 23.7 | 26.8 |
#
# With the larger budget the curve rises smoothly with no jump at 2.5 s,
# but it now runs 5 to 9 below the first sequence from 1 s on, where the
# usual budget ran up to 20 above. So the stray at 4 st was the one-stream
# fit stalling, not the reset rule; with a fit that converges, the 1 s gap
# is slightly slower to build up than a fresh sequence. One run each; the
# first sequence and the other gaps were not rerun with the larger budget,
# so the 5 to 9 is a comparison across budgets (the next section reruns
# them and the gap closes). Wall time: 20,425 s for the usual budget and
# 28,175 s for 6000 steps, both on two threads.
#
# ##### A check of the first sequence at the same budget (2026-11-05)
#
# The first sequence (hypotheses one and two, `cu4_s1_fresh_long.txt`) and
# the 2 s gap (restart hypotheses, `cu4_s2_long.txt`) rerun with 6000 Adam
# steps and patience 200, on Cho's PC, in `results/data/O03/check/`. No
# eigenvalue is floored in either. The first-sequence row is the leaky
# decision (τ 2.5 s) of `online_reset.py`; the reset-rule rows are the gated
# restart decision, as above.
#
# | s after first tone | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 |
# | --- | --- | --- | --- | --- | --- | --- |
# | first sequence, usual budget | 3.6 | 7.7 | 12.4 | 17.9 | 22.4 | 25.7 |
# | first sequence, 6000 steps | 2.2 | 3.1 | 5.1 | 8.2 | 11.3 | 14.0 |
# | reset rule after 1 s, 6000 steps | −0.7 | 2.5 | 7.8 | 11.5 | 14.7 | 17.2 |
# | reset rule after 2 s, 6000 steps | −0.1 | 2.3 | 7.7 | 11.1 | 14.3 | 17.1 |
#
# With both at the same budget, the reset rule after 1 s and after 2 s
# tracks the first sequence within 3.5 everywhere: up to 2.9 below at 0.5 s
# and 1 s, and 2.6 to 3.4 above from 1.5 s on. The 1 s and 2 s gaps agree
# with each other within 0.6. So at 4 st, as at 6 st, the reset rule makes
# a 1 or 2 s gap build up like a fresh sequence, as Cusack et al.'s
# listeners did; the earlier 5 to 9 below was the budget, not the gap. One
# run each; the 5 s gap and 6 st were not rerun.
#
# The usual budget overstates the first sequence's lean to two streams by
# about a factor of two through 3 s (14.0 against 25.7 at 3 s; 29.8
# against 52.0 for the evidence over the first 4 s). Nearly all of it is
# the one-stream fit: with 6000 steps its log posterior at 3 s rises by
# 18.0, the two-stream one by 0.2. So at 4 st the usual budget (2000 steps,
# patience 50) leaves the one-stream fit short of its maximum, which favors
# two streams. The other usual-budget numbers at 4 st in this section (and the
# 52.0 used in the E8 check) carry this bias; the next section checks O01,
# O02, 6 st and Beauvois & Meddis. Wall time: 17,509 s for the first sequence and 30,272 s
# for the 2 s gap, run at the same time on two threads each.
#
# ##### A check of 6 st, Beauvois & Meddis, and O02 at the same budget (2026-11-05)
#
# Cheap cases rerun with 6000 Adam steps and patience 200 on the cloud CPU
# (two runs at a time, two threads each), in `results/data/O03/check/` and
# `results/data/O02/budget/`. The usual budget on this machine reproduces
# `bm_alone.txt` within 0.3 (`bm_alone_cloud.txt`), so the cloud and PC
# numbers can be compared.
#
# **6 st, first sequence** (`cu6_first3_long.txt`: the first 3 s of the
# first sequence, then a 1 s gap and 0.5 s, hypotheses one and two). The
# windows up to 3 s are the same as the full first sequence's, since the
# fit only sees the sound so far; the usual-budget row is `cu6_s1.txt`'s.
# Leaky decision (τ 2.5 s):
#
# | s after first tone | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 |
# | --- | --- | --- | --- | --- | --- | --- |
# | usual budget | 7.0 | 22.7 | 33.6 | 46.5 | 53.1 | 58.8 |
# | 6000 steps | 2.9 | 20.1 | 19.9 | 36.1 | 43.2 | 48.6 |
#
# The usual budget overstates the lean to two streams by 3 to 14 (about a
# fifth at 3 s, against a factor of two at 4 st). Again it is the one-stream
# fit: by 3 s its log posterior rises by 14.5 with 6000 steps, the two-stream
# one falls by 3.0. The sign never changes: 6 st is heard as two streams
# from 0.5 s on with either budget.
#
# **Beauvois & Meddis, test alone** (`bm_alone_long.txt`): the evidence over
# the test falls from 110.1 to 90.7 and the leaky decision at its end from
# 122.1 to 103.4. So the model still hears two streams where listeners hear
# one; the budget explains about a sixth of it. A one-stream run with 20,000
# steps and patience 1000, stopped after the one-stream part
# (`bm_alone_one_20000_partial.txt`), ends 3.6 below the 6000-step one, so
# 6000 steps is as far as this fit goes.
#
# **O01 and O02's ABA sequence** (App. C.11, 4 and 8 st, today's defaults:
# 100 ms windows, past summarized), log odds after each triplet against the
# usual-budget run of O02 (`st{4,8}_w100_p50_lag1_e0.5_s4.txt`):
#
# | Triplets | 1 | 2 | 3 | 4 | 5 | 6 |
# | --- | --- | --- | --- | --- | --- | --- |
# | 4 st, usual budget | −3.25 | −1.62 | 2.59 | 7.15 | 11.73 | 16.62 |
# | 4 st, 6000 steps | −3.51 | −1.83 | 1.95 | 6.45 | 11.00 | 15.91 |
# | 8 st, usual budget | 17.03 | 36.54 | 59.54 | 83.06 | 106.43 | 130.33 |
# | 8 st, 6000 steps | 15.12 | 35.08 | 57.28 | 81.27 | 104.46 | 128.31 |
#
# Within 0.7 at 4 st and 2.3 at 8 st, inside O02's S6 tolerance of 3. So O01
# and O02 do not carry the bias: on that sequence the one-stream fit gets
# as far within the usual budget as with 6000 steps. The online runs stay
# 4 (4 st) and 10 (8 st) above O01's 10,000-step batch fit at 6 triplets
# with either budget, so the larger budget does not close that gap (O01 puts
# it down to the lag and the Laplace estimate's sensitivity). Why the
# stall shows on Cusack et al.'s and Beauvois & Meddis's sequences and not
# on this one is not known.
#
# **More steps is not always better.** The 6 st one-stream fit with 20,000
# steps and patience 1000 (`cu6_first3_one_20000_partial.txt`, stopped at
# 1.5 s) ended 150 below the 6000-step fit at 0.5 s and 480 below by 1.5 s.
# Each window keeps its best point, so this is the online path: long fits
# of the first, partly heard windows move the events where later windows
# cannot recover them. I infer it is the drift O02 saw with L-BFGS (online-speed.md, S3);
# not traced. So 6000 steps with patience 200 is a budget that works on
# these stimuli, not a proof of convergence.
#
# What this leaves at the usual budget: the reset-rule rows at 6 st (each
# arm at the usual budget, so the within-7 match may hide a stall in one
# arm, as it did at 4 st; checked in the next section), the 4 st 5 s gap, and Beauvois & Meddis with
# an inducer. Each would need hours on Cho's PC. Wall time here: 395 s
# (B&M test), 955 s (6 st, 4.55 s of sound), 1023 s (4 st ABA) and 1346 s
# (8 st ABA).
#
# ##### A check of the 6 st reset rule at the same budget (2026-11-11)
#
# The 1 s and 2 s gaps at 6 st (restart hypotheses, 3 s of the second
# sequence) rerun with 6000 Adam steps and patience 200 on Cho's PC
# (`cu6_s1_long.txt`, `cu6_s2_long.txt` in `results/data/O03/check/`). Their
# first-part windows match the cloud's fresh run (`cu6_first3_long.txt`,
# previous section) exactly. The gated restart decision, against the fresh
# first sequence's leaky decision (τ 2.5 s), as for 4 st above:
#
# | s after first tone | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 |
# | --- | --- | --- | --- | --- | --- | --- |
# | first sequence, 6000 steps | 2.9 | 20.1 | 19.9 | 36.1 | 43.2 | 48.6 |
# | reset rule after 1 s, 6000 steps | 7.6 | 20.1 | 30.1 | 38.3 | 45.3 | 50.4 |
# | reset rule after 2 s, 6000 steps | 7.4 | 19.1 | 30.4 | 38.0 | 45.9 | 51.2 |
# | reset rule after 1 s, usual budget | 8.8 | 21.1 | 32.5 | 44.8 | 52.4 | 57.8 |
#
# At the same budget both gaps track the first sequence within 3 from 1 s
# on, except at 1.5 s. There the first sequence's one-stream window has a
# floored Hessian direction (term −10345.8 against −10364 to −10352 in the
# windows around it), which the next window undoes, as O01 found; the
# restart runs' window at 1.5 s after the gap has none. At 0.5 s the gaps
# are 4.5 above. The 1 s and 2 s gaps agree within 1.0 everywhere. So the
# section above's conclusion holds at 6 st too: with the reset rule a 1 or
# 2 s gap builds up like a fresh sequence, with no Gap × Time interaction,
# as Cusack et al.'s listeners showed. The usual budget puts the reset rule
# 6 to 7 higher from 2 s on, about as much as it does the first sequence
# (previous section), which is why the usual-budget comparison also matched.
# One run each. Wall time on Cho's PC, two runs at once on three threads
# each: 30,344 s (1 s gap) and 35,076 s (2 s gap). Two earlier attempts,
# started from a remote session, were stopped by the machine after 4
# minutes and 2 hours, with no error; these were started from Cho's own
# terminal.
#
# #### Against the expectations of the design (order-effects.md §3)
#
# | §3 expected | Measured |
# | --- | --- |
# | The decision resets only by its leak | The leak is as computed, but the evidence also changes after a gap (the rhythm prior) |
# | Cusack et al. wrong under the leak alone: a lean to two streams after 1 s that depends on the gap | Yes after 1 s, and after 2 s at 6 st; after 2 s at 4 st and after 5 s the first window after the gap overturns the lean (the rhythm prior, inferred) |
# | B&M's inducer: no effect, or one set by the f0 prior's memory, decaying with the lengthscale | An effect at 0 s in the wrong direction (rhythm); no decay from 0.5 to 8 s |
# | A restart hypothesis winning after 1 s would match Cusack et al. | It wins only after 5 s |
#
# #### Against the listening studies
#
# The model gets both studies wrong. It hears two streams in a test
# listeners hear as one, its inducer effect has the wrong sign and does not
# decay, and its reset after a gap grows with the gap instead of being
# complete after 1 s. The leak (τ 2.5 s, fixed in O10 before these data)
# and the rhythm prior are the only things in it that act across a silence.
#
# With the reset rule of decision E12 of order-effects-reset.md (after 0.5 s or more of silence, the
# decision is emptied and the sources end, so what follows is heard as a new
# sound), Cusack et al.'s second sequence builds up as a fresh one does:
# at 6 st from the first run, and at 4 st within 3.5 of a fresh sequence
# (in [log odds](README.md#log-odds) of two streams over one) once both are
# fitted with 6000 Adam steps. Beauvois & Meddis's test alone is still
# heard as two streams (log odds about 100), and the inducer effect is still
# wrong: the rule empties the decision, so it removes the inducer's effect
# altogether, where listeners keep a bias that fades over seconds (design
# E13 records this as a gap).
#
# As [reference test 4](README.md#reference-tests) this is a **miss** for
# the model: without the reset rule, the log odds after 1 s of silence do
# not start again from where a fresh sequence starts. It is a **pass** for
# the reset rule, which is an option (a readout and structure rule added
# after this miss), not part of the default model.
#
# #### Run time
#
# On Cho's PC, two to three runs at a time without a thread cap: 326 s for
# the test alone; 6.4 to 7.8 h for B&M up to 2 s, 11.5 h at 4 s, 23.0 h at
# 8 s; Cusack et al. 10.9 to 13.7 h at 1 and 2 s and 14.7 to 16.6 h at 5 s
# (those two ran two at a time). Runs sharing a machine must split its cores
# (`OMP_NUM_THREADS`): on the cloud CPU two uncapped runs were 20 to 100
# times slower per window than one alone, and with two threads each as fast
# as one alone. The prior's cost grows with the cube of the sound's length
# (a Gaussian process over every 10 ms grid point), so a 10 s gap makes each
# fit step after it about 8 times slower (0.26 s before, 2 s after,
# measured on the cloud). Cusack et al.'s 10 s gaps were dropped for this
# reason: two cloud runs got only partway through the first of four
# hypotheses before the cloud machine was shut down, and on the PC they
# would take about a day or more [estimate].
#
# #### Open questions
#
# - Cusack et al.'s 10 s gaps (see Run time).
# - The 5 s gap and 6 st with the reset rule at 6000 Adam steps (one run
#   each so far at the usual budget).
# - Beauvois & Meddis's inducer effect, which the reset rule cannot give
#   (decision E13 of order-effects-reset.md: a gap; adaptation is its likely cause).
# - The two-stream lean of the test alone (log odds about 100 where
#   listeners hear one stream): the model's ABA streaming at about
#   6 semitones and a 90 ms rate, which C02 also hears as two streams.
#
# #### How to reproduce the runs
#
#     python tools/online/online_reset.py bm --silence 2 --restart
#     python tools/online/online_reset.py bm --silence none
#     python tools/online/online_reset.py cusack --semitones 6 --silence 1 --restart
#     python tools/online/reset_rest_check.py --cutoff 0.75 cusack --semitones 4 --silence 5 \
#         --first-duration 2 --restart
#     python tools/online/online_reset.py cusack --semitones 4 --silence 1 --test-duration 3 --restart \
#         --only one_restart two_restart [--steps 6000 --window-patience 200]
#     python tools/online/online_reset.py cusack --semitones 4 --silence 1 --test-duration 3 \
#         --only one two --steps 6000 --window-patience 200
#     python tools/online/online_reset.py cusack --semitones 4 --silence 2 --test-duration 3 --restart \
#         --only one_restart two_restart --steps 6000 --window-patience 200
#     python tools/online/online_reset.py bm --silence none --steps 6000 --window-patience 200
#     python tools/online/online_reset.py cusack --semitones 6 --silence 1 --first-duration 3 \
#         --test-duration 0.5 --only one two --steps 6000 --window-patience 200
#     python tools/online/online_buildup.py --semitones 4 --triplets 6 --lag 1 \
#         --steps 6000 --window-patience 200   # and --semitones 8; O02's defaults otherwise
#     python tools/online/online_reset.py cusack --semitones 6 --silence 1 --test-duration 3 --restart \
#         --only one_restart two_restart --steps 6000 --window-patience 200   # and --silence 2
#     # the 20,000-step runs: --steps 20000 --window-patience 1000 (bm: stopped after one; cusack: --only one)
#     python tools/online/reset_summary.py results/data/O03/*.txt results/data/O03/e8/*.txt
#     python tools/results_plots.py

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
# model) to yellow 20 dB above the loudest tones of the section (75 dB for
# O01's 55 dB tones, 85 dB for Beauvois & Meddis's 65 dB tones in O03), and
# shows the whole sound, so the pictures of long stimuli are compressed in
# time. Every sound is a 16-bit FLAC file (lossless) at 20 kHz at one fixed
# gain for all files, so loudness differences are the model's level
# differences: 55 dB tones peak 45 dB below full scale, 65 dB tones 35 dB
# below. On the project website each link has a player.
#
# There are **no posterior draws** on this page (decision V4 of listening-samples.md cannot apply):
# the online run's evidence is a Laplace estimate made window by window for
# the log odds only, and it keeps no importance draws to pick from. O02
# changes how fast the online runs are, not what they hear, so it has no
# sounds of its own: the O01 fits below are run with O02's current defaults.
#
# ### Buildup (O01)
#
# The stimuli are the 6-triplet sequences at 4 and 8 semitones. Both
# hypotheses (**one stream**: one whistle source, a frequency-modulated
# sinusoid, with all 18 tones as its events; **two streams**: one whistle
# with the 12 A tones, w0, and one with the 6 B tones, w1) are run online
# with **O02's current defaults**, not the 50 ms windows of O01's own runs: 100 ms
# windows, lag 1 s, each window fitted until it gains less than 1 over 50
# Adam steps (at most 2000), the evidence every 0.5 s and at each triplet's
# end, the past summarized (online-speed.md, S4). The scene at the last window is rendered,
# and each stream alone for two streams. The reruns give log odds of two
# streams over one at 6 triplets of 16.6 (4 st) and 130.3 (8 st), against
# 16.62 and 130.33 in `data/O02/st4_w100_p50_lag1_e0.5_s4.txt` and
# `st8_...`; each log posterior differs from the committed one by 0.06 to
# 0.11, from the machine. Each run took 3 to 6 min on one thread of the
# cloud machine.
#
# #### 4 semitones
#
# Log odds of two streams over one at 6 triplets: 16.6; the model favors two
# streams.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus, 4 semitones, 6 triplets | ![4st-stimulus](sounds/O01/4st-stimulus.svg) | [4st-stimulus.flac](sounds/O01/4st-stimulus.flac) |
# | One stream | ![4st-one-fit](sounds/O01/4st-one-fit.svg) | [4st-one-fit.flac](sounds/O01/4st-one-fit.flac) |
# | Two streams | ![4st-two-fit](sounds/O01/4st-two-fit.svg) | [4st-two-fit.flac](sounds/O01/4st-two-fit.flac) |
# | Two streams: the A stream (w0) alone | ![4st-two-fit-w0](sounds/O01/4st-two-fit-w0.svg) | [4st-two-fit-w0.flac](sounds/O01/4st-two-fit-w0.flac) |
# | Two streams: the B stream (w1) alone | ![4st-two-fit-w1](sounds/O01/4st-two-fit-w1.svg) | [4st-two-fit-w1.flac](sounds/O01/4st-two-fit-w1.flac) |
#
# #### 8 semitones
#
# Log odds of two streams over one at 6 triplets: 130.3; the model favors
# two streams, by more than at 4 semitones.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus, 8 semitones, 6 triplets | ![8st-stimulus](sounds/O01/8st-stimulus.svg) | [8st-stimulus.flac](sounds/O01/8st-stimulus.flac) |
# | One stream | ![8st-one-fit](sounds/O01/8st-one-fit.svg) | [8st-one-fit.flac](sounds/O01/8st-one-fit.flac) |
# | Two streams | ![8st-two-fit](sounds/O01/8st-two-fit.svg) | [8st-two-fit.flac](sounds/O01/8st-two-fit.flac) |
# | Two streams: the A stream (w0) alone | ![8st-two-fit-w0](sounds/O01/8st-two-fit-w0.svg) | [8st-two-fit-w0.flac](sounds/O01/8st-two-fit-w0.flac) |
# | Two streams: the B stream (w1) alone | ![8st-two-fit-w1](sounds/O01/8st-two-fit-w1.svg) | [8st-two-fit-w1.flac](sounds/O01/8st-two-fit-w1.flac) |
#
# #### Prior draws
#
# Twelve scenes drawn from the prior of each hypothesis, with the sources of
# the 8 semitone sequence (one whistle with 18 events; two whistles with 12
# and 6 events), seeds 0 to 11, not chosen; all could be rendered. Of the
# three written as sounds, two-stream seed 1 was turned down by 16.5 dB to
# avoid clipping.
#
# One stream:
#
# ![prior draws, one stream](sounds/O01/prior-one-sheet.svg)
#
# Two streams:
#
# ![prior draws, two streams](sounds/O01/prior-two-sheet.svg)
#
# | Prior draw | One stream | Two streams |
# | --- | --- | --- |
# | Seed 0 | [prior-one-0.flac](sounds/O01/prior-one-0.flac) | [prior-two-0.flac](sounds/O01/prior-two-0.flac) |
# | Seed 1 | [prior-one-1.flac](sounds/O01/prior-one-1.flac) | [prior-two-1.flac](sounds/O01/prior-two-1.flac) (turned down 16.5 dB) |
# | Seed 2 | [prior-one-2.flac](sounds/O01/prior-one-2.flac) | [prior-two-2.flac](sounds/O01/prior-two-2.flac) |
#
# Made by `tools/samples/online_samples.py` (`--stimuli`, `--priors`, then
# `--semitones 4` and `8` with `--hypothesis one` and `two`) and
# `tools/samples/listen_tables.py O01` for the tables. 0.5 MB in all.
#
# ### Reset after silence (O03)
#
# #### Stimuli
#
# Beauvois & Meddis: the 10 s inducer of A tones, 0, 2, or 8 s of silence,
# then the 1.44 s ABAB test (A 1000 Hz, B 1420 Hz, 40 ms tones every 90 ms).
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Inducer, 0 s of silence, test | ![bm-0s-stimulus](sounds/O03/bm-0s-stimulus.svg) | [bm-0s-stimulus.flac](sounds/O03/bm-0s-stimulus.flac) |
# | Inducer, 2 s of silence, test | ![bm-2s-stimulus](sounds/O03/bm-2s-stimulus.svg) | [bm-2s-stimulus.flac](sounds/O03/bm-2s-stimulus.flac) |
# | Inducer, 8 s of silence, test | ![bm-8s-stimulus](sounds/O03/bm-8s-stimulus.svg) | [bm-8s-stimulus.flac](sounds/O03/bm-8s-stimulus.flac) |
#
# Cusack et al.: a 10 s ABA– sequence (A 400 Hz, 125 ms tones, 500 ms
# triplets), a silence, then the first 4 s of another, as run in O03.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | 4 semitones, 1 s of silence | ![cusack-4st-1s-stimulus](sounds/O03/cusack-4st-1s-stimulus.svg) | [cusack-4st-1s-stimulus.flac](sounds/O03/cusack-4st-1s-stimulus.flac) |
# | 6 semitones, 1 s of silence | ![cusack-6st-1s-stimulus](sounds/O03/cusack-6st-1s-stimulus.svg) | [cusack-6st-1s-stimulus.flac](sounds/O03/cusack-6st-1s-stimulus.flac) |
# | 6 semitones, 5 s of silence | ![cusack-6st-5s-stimulus](sounds/O03/cusack-6st-5s-stimulus.svg) | [cusack-6st-5s-stimulus.flac](sounds/O03/cusack-6st-5s-stimulus.flac) |
#
# #### Online fits, the test alone
#
# Only the test alone is fitted here: the other stimuli took 6 to 23 hours
# per run on Cho's PC (see O03's [Run time](#run-time)), which is too long to repeat for sound
# samples. The two hypotheses (**one stream**: one whistle source with all
# 16 tones as its events; **two streams**: one whistle with the 8 A tones,
# wA, and one with the 8 B tones, wB) run online exactly as
# `tools/online/online_reset.py bm --silence none` runs them (100 ms
# windows, lag 1 s, at most 2000 Adam steps per window, patience 50, evidence
# every 0.5 s, past summarized), and the scene at the last window is
# rendered, with each stream alone for two streams. The rerun's log odds of
# two streams over one at the end, without the structure prior, are 143.15,
# against 143.07 in `data/O03/bm_alone.txt` (the `full_sum` column; the
# table above gives 110.1, the same sum less its first 0.5 s, 32.99). The
# model favors two streams, where listeners heard one. The one-stream run
# took 4 min and the two-stream run under 1 min on one thread of the cloud
# machine.
#
# | Sound | Cochleagram | Listen |
# | --- | --- | --- |
# | Stimulus, the test alone | ![bm-alone-stimulus](sounds/O03/bm-alone-stimulus.svg) | [bm-alone-stimulus.flac](sounds/O03/bm-alone-stimulus.flac) |
# | One stream | ![bm-alone-one-fit](sounds/O03/bm-alone-one-fit.svg) | [bm-alone-one-fit.flac](sounds/O03/bm-alone-one-fit.flac) |
# | Two streams | ![bm-alone-two-fit](sounds/O03/bm-alone-two-fit.svg) | [bm-alone-two-fit.flac](sounds/O03/bm-alone-two-fit.flac) |
# | Two streams: the A stream (wA) alone | ![bm-alone-two-fit-wA](sounds/O03/bm-alone-two-fit-wA.svg) | [bm-alone-two-fit-wA.flac](sounds/O03/bm-alone-two-fit-wA.flac) |
# | Two streams: the B stream (wB) alone | ![bm-alone-two-fit-wB](sounds/O03/bm-alone-two-fit-wB.svg) | [bm-alone-two-fit-wB.flac](sounds/O03/bm-alone-two-fit-wB.flac) |
#
# #### Prior draws
#
# Twelve scenes drawn from the prior of each hypothesis, with the sources of
# the test alone (one whistle with 16 events; two whistles with 8 events
# each), seeds 0 to 11, not chosen; all could be rendered. Of the three
# written as sounds, two-stream seed 2 was turned down by 12.2 dB to avoid
# clipping.
#
# One stream:
#
# ![prior draws, one stream](sounds/O03/prior-one-sheet.svg)
#
# Two streams:
#
# ![prior draws, two streams](sounds/O03/prior-two-sheet.svg)
#
# | Prior draw | One stream | Two streams |
# | --- | --- | --- |
# | Seed 0 | [prior-one-0.flac](sounds/O03/prior-one-0.flac) | [prior-two-0.flac](sounds/O03/prior-two-0.flac) |
# | Seed 1 | [prior-one-1.flac](sounds/O03/prior-one-1.flac) | [prior-two-1.flac](sounds/O03/prior-two-1.flac) |
# | Seed 2 | [prior-one-2.flac](sounds/O03/prior-one-2.flac) | [prior-two-2.flac](sounds/O03/prior-two-2.flac) (turned down 12.2 dB) |
#
# Made by `tools/samples/order_samples.py` (`--stimuli`, `--priors`, then
# `--hypothesis one` and `two`) and `tools/samples/listen_tables.py O03` for
# the tables. 0.8 MB in all.

<!-- Built by tools/pages.py from notebooks/two-notes.py: edit that file, then run `python tools/pages.py two-notes`. -->

# Two notes

<!-- nav: Two notes -->

> **Under review.** This is a working record, not reviewed
> results. The work was done with AI assistance (Claude) and has not yet been
> checked carefully. Numbers, methods, and interpretations may change.

This page holds every experiment on two simultaneous notes: B01 to B04
(2026-10-07 to 2026-10-12) and C01's octave (2026-10-11), which inferred
the Gaussian-process settings. Each experiment keeps its ID as a section
([B01](#b01) to [B04](#b04), [C01](#c01)), and its old page now points
here. B04 is [reference test 7](README.md#reference-tests). [B05](#b05)
(2026-12-20) is a pilot check of B04's evidence estimates with an MCMC
sampler: in new coordinates the octave's one-note evidence passed its
checks and agrees with B04's estimates. With NUTS the two-note hypotheses
did not converge; by annealing (rerun 2026-12-31) the just fifth's passed
its checks and the octave's did not.

Every table and figure that this page computes has the code that made it
folded under it (**Code**), and the whole page is also a notebook,
[notebooks/two-notes.ipynb](https://github.com/choyun1/sonore-infer/blob/main/notebooks/two-notes.ipynb)
([open in Colab](https://colab.research.google.com/github/choyun1/sonore-infer/blob/main/notebooks/two-notes.ipynb)),
to rerun or change. The tables of B01 to B03 and C01 are older runs
written out by hand.

## In short

- **The question.** A 200 Hz note sounds together with a second note a
  tritone, a just fifth, or an octave above, which starts 0 to 240 ms later.
  Does the model hear two notes or one, and how much onset asynchrony does
  it need? The paper has no two-note experiment (its closest are the
  simultaneous-grouping illusions of §3.1.2 and Fig. 7, with different
  stimuli), and no listener study with graded judgments of these stimuli
  was found, so no values are compared.
- **The answer.** The tritones and the just fifth are heard as two notes at
  every asynchrony, synchronous included. The octave is heard as one note
  at every asynchrony up to 240 ms: its [log odds](README.md#log-odds) of
  two notes over one rise slowly with asynchrony (by about 11 from 0 to
  240 ms over ten seeds) but stay below zero. The design expected the
  octave to become two notes with enough asynchrony (milestone (b),
  decision B5 of milestone-b.md); up to 240 ms it did not.
- **What did not change it.** Variational evidence instead of Laplace
  ([B02](#b02)), a likelihood SD of 5 dB instead of 10 ([B03](#b03)), ten
  seeds ([B04](#b04)) and inferred Gaussian-process settings ([C01](#c01))
  all leave the octave at one note up to 240 ms.
- **As reference test 7, a pass.** The pass rule asks for two notes for the
  just fifth and the tritones starting together and one note for the
  octave. It checks that the model is sensible, not that it matches
  listener data.

![Octave: log odds of two notes over one, every step](plots/two-notes-octave.svg)

*The octave's log odds of two notes over the best one-note fit at each
asynchrony, for every experiment on this page; below zero favors one note.
B01 is the Laplace estimate (not valid at 20 ms, where its fit had no true
peak); the others are the variational importance estimate; B04 is the
mean over ten seeds ± 1 SD. Drawn by `tools/results_plots.py` from
[`data/`](data/).*

## Setup shared by every step

- **Stimuli** (`sonore_infer.stimuli.two_notes`). The lower note is
  200 Hz and lasts 400 ms. The upper note is a tritone above (282.8 Hz)
  with a falling spectrum (−6 dB per octave of harmonic number), a tritone
  above with flat spectra, a just fifth above (300 Hz), or an octave above
  (400 Hz). Every harmonic up to 2400 Hz is at 60 dB, and components that
  coincide add in phase. The upper note starts 0, 10, 20, 40, or 80 ms late
  (the octave also 120, 160, and 240 ms) and ends with the lower one. Four
  controls play one note alone (200, 282.8, 300, and 400 Hz).
- **Hypotheses.** The one-note hypothesis is one harmonic source, fitted
  from three starts (200 Hz, the upper f0, and 100 Hz), keeping the best.
  The two-note hypothesis is two harmonic sources, started at the two
  notes. The note-plus-whistles hypothesis is a 200 Hz harmonic source plus
  one whistle at each upper component that is not a harmonic of 200 Hz (8
  at the tritones, 4 at the fifth, and none at the octave). For the
  controls, two notes means the note split into two sources an octave
  apart.
- **Model.** The model is A05's full model (FFT cochleagram with BASS's
  gain, trajectories, and all timing inferred), with every harmonic up to
  2400 Hz. Each section's diagram marks how its model differs from today's
  default.
- **Numbers.** The numbers are log posterior odds of each alternative over
  the best one-note fit; positive favors the alternative. The asynchrony
  [threshold](README.md#threshold) is Eqn 2 over asynchrony instead of
  mistuning; when one note wins everywhere it returns the largest
  asynchrony run.

## Two notes at every step

Two notes over one note, by interval and asynchrony of the upper note (ms).
The tritones and the fifth were run to 80 ms:

| Interval | Step | 0 | 10 | 20 | 40 | 80 |
| --- | --- | --- | --- | --- | --- | --- |
| Tritone, different spectra | B01 (Laplace) | 36.2 | 46.9* | 40.4 | 60.5* | 58.7* |
| | B02 | 44.0 | 39.2 | 49.9 | 57.0 | 48.4 |
| | B04 (10 seeds) | 41.6 ± 2.7 | 43.1 ± 3.1 | 49.9 ± 2.2 | 56.0 ± 2.6 | 53.2 ± 1.8 |
| Tritone | B01 (Laplace) | 26.9 | 31.4 | 32.7 | 40.0 | 52.6 |
| | B02 | 31.1 | 35.7 | 45.2 | 48.4 | 56.4 |
| | B04 (10 seeds) | 34.3 ± 2.7 | 40.0 ± 2.5 | 40.9 ± 2.3 | 48.0 ± 2.3 | 58.1 ± 1.9 |
| Just fifth | B01 (Laplace) | 70.2 | 70.6 | 75.9 | 84.0 | 77.3 |
| | B02 | 56.0 | 58.6 | 61.9 | 66.1 | 54.4 |
| | B04 (10 seeds) | 69.3 ± 2.3 | 59.3 ± 1.7 | 62.5 ± 2.5 | 67.0 ± 2.0 | 59.1 ± 1.6 |

The octave, to 240 ms (B01 only to 80 ms):

| Step | 0 | 10 | 20 | 40 | 80 | 120 | 160 | 240 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B01 (Laplace) | −4.9 | −6.6 | −15.7* | −7.4 | −5.7 | | | |
| B02 | −33.6 | −33.1 | −28.3 | −27.0 | −26.3 | −23.4 | −25.4 | −21.9 |
| B03 (SD 5 dB) | −65.0 | −57.5 | −54.7 | −45.2 | −20.2 | −12.6 | −12.3 | −8.2 |
| B04 (10 seeds) | −32.1 ± 4.6 | −30.8 ± 1.1 | −29.8 ± 1.4 | −27.4 ± 1.7 | −25.6 ± 2.1 | −24.5 ± 1.3 | −22.7 ± 2.6 | −20.9 ± 1.9 |
| C01 (kernel inferred) | −44.3 | −38.7 | −40.4 | −32.0 | −25.1 | −21.9 | −26.1 | −23.5 |

B02 to C01: [variational](README.md#variational) importance estimate. \*
B01's value rests on a fit with no true peak (floored Hessian), where
[Laplace](README.md#laplace) is not valid. B04 is mean ± SD over ten seeds
on Cho's PC, with the n! structure prior, which adds 0.69 to two notes' log
odds against B01 to B03.

Controls (one note split into two sources an octave apart, against one):

| Step | 200 Hz | 282.8 Hz | 300 Hz | 400 Hz |
| --- | --- | --- | --- | --- |
| B01 (Laplace) | −14.1 | −1.5* | −19.7 | +7.6* |
| B02 | −19.5 | −17.2 | −19.8 | −26.2 |
| B03 (SD 5 dB) | −25.6 | −19.0 | −21.7 | −19.5 |
| B04 (10 seeds) | −20.4 ± 2.4 | −17.9 ± 1.5 | −19.8 ± 1.6 | −29.4 ± 2.2 |

Note plus whistles against one note: at the tritones it loses (B02 −57.0
to −125.3; B04 means −56 to −109); at the just fifth it about ties or wins
narrowly (B02 +0.1 to +10.5; B04 +6.1 to +16.5), but two notes beat it by
47 to 59 in every run.

![B04: log odds over ten seeds](plots/B04-two-notes-seeds.svg)

*Mean log odds over ten seeds (Cho's PC, variational estimate) ± 1 SD,
from [`data/A08/summary.txt`](data/A08/summary.txt): two notes against the
best one note, and for the fifth also note plus whistles.*

<a id="b01"></a>

## B01. Laplace evidence (first pass, superseded)

| Record | |
| --- | --- |
| Status | Done 2026-10-07, **superseded by [B02](#b02)** |
| Code | Stimuli PR [#16](https://github.com/choyun1/sonore-infer/pull/16), scene module PR [#15](https://github.com/choyun1/sonore-infer/pull/15), `tools/bass/compare_two_notes.py` (on main since PR [#23](https://github.com/choyun1/sonore-infer/pull/23), `121aab4`) |
| Design | [milestone (b)](../docs/design/milestone-b.md) |

**Setup.** The setup is the shared one, with 3000 Adam steps per fit and
Laplace and importance-sampling evidence. The asynchronies run from 0 to
80 ms.

![B01: the model, with its differences from the default marked](plots/models/B01.svg)

**Result.** The tritones and the fifth come out as two notes at every
asynchrony. The octave comes out as one note up to 80 ms, but by margins (5
to 16) no larger than the Laplace estimate's own movement between 300 and
3000 steps (up to about 15 for the same start). Many fits had no true peak
even after 3000 steps; the cause found was a rugged likelihood in the f0
trajectory. This is why B02 switched to variational evidence (Cho's
choice, 2026-10-10). The fifth's note plus whistles (−8.7 to +21.5) rests on
fits with no true peak in all but one case.

**How to reproduce the run.**

```
python tools/bass/compare_two_notes.py --interval octave --steps 3000 > octave.txt
python tools/bass/compare_two_notes.py --controls --steps 3000 > controls.txt
python tools/bass/two_notes_summary.py results/data/B01/*.txt
```

The raw outputs are in [`data/B01/`](data/B01/). The 300-step pass is in the
project's files, not here.

<a id="b02"></a>

## B02. Variational evidence

| Record | |
| --- | --- |
| Status | Done 2026-10-10 |
| Code | `tools/bass/compare_two_notes.py --variational-steps`, PR [#23](https://github.com/choyun1/sonore-infer/pull/23) (`121aab4`), using the variational evidence of PR [#20](https://github.com/choyun1/sonore-infer/pull/20) |

**Question.** B01's question, with an evidence estimate that does not
depend on reaching a true peak, and with longer octave asynchronies (120,
160, 240 ms).

**Setup.** Each fit takes 300 Adam steps, then a variational fit (2000 steps), as in
[A07](mistuned-harmonic.md#a07). The main estimate is
[importance sampling](README.md#importance-sampling) from the variational
fit; the ELBO is reported as a check. The model is B01's (same diagram).

**Result.**

- Tritones and the just fifth: two notes at every asynchrony; the Eqn 2
  asynchrony threshold is 0 ms. Octave: one note at every asynchrony up to
  240 ms, by 22 to 34; the odds rise slowly with asynchrony.
- Controls: one note, including 200 and 400 Hz, where B01's Laplace
  estimate had favored two.
- At the octave, two notes fit better at their mode (log joint about −9906
  against −9919 to −9926 for one note), but not by enough to pay for the
  second source's parameters. One note's fit hardly worsens with
  asynchrony; my reading, not tested, is that with the likelihood's 10 dB
  noise (BASS's value) the late +6 dB on the shared harmonics costs little.
  B03 tests that.

**Fits run to convergence (2026-10-15).** The fits above stop after 300
Adam steps. In [C02](scene-grammar.md#c02) that left an ABA fit far from its
mode, so all 27 stimuli were rerun with each fit continuing until its log
joint rose by less than 0.5 over 1000 steps (at most 15000), seed 0
(`data/B02/converged/`, summary in `data/B02/converged/summary.txt`;
`tools/run_seeds.py --seeds 0 --tolerance 0.5`, commit c3a2968). Every sign
and every Eqn 2 threshold is unchanged. Most variational log odds move by
less than 4, within seed noise. The larger moves: the 400 Hz control −26.2
to −12.1 (still one note); note plus whistles at the tritones up by 4 to
13, most of it the structure prior's new count of labelings (decision C6 of milestone-c.md),
not the fits; the fifth's whistles at 10 ms 0.1 to 7.7, still 47 to 52
behind two notes.

**How to reproduce the run.**

```
python tools/bass/compare_two_notes.py --interval octave --variational-steps 2000 \
    --only one@400 one@200 one@100 two > octave.txt
python tools/bass/compare_two_notes.py --interval octave --asynchronies 0.12 0.16 0.24 \
    --variational-steps 2000 --only one@400 one@200 one@100 two > octave_long.txt
python tools/bass/compare_two_notes.py --interval just_fifth --variational-steps 2000 --only whistles > just_fifth_whistles.txt
python tools/bass/two_notes_summary.py results/data/B02/*.txt
```

The raw outputs are in [`data/B02/`](data/B02/).

**Open questions.** Two-source ELBOs were still rising slowly at 2000 steps (1 to 2
more by 4000 steps at the octave, 20 ms), so the octave's margin may be a
few units smaller. Importance sampling's effective sample size is 1 to 6 of
256 for most fits. BASS was not run on these stimuli (decision B6 of
[milestone (b)](../docs/design/milestone-b.md)).

<a id="b03"></a>

## B03. Octave with the likelihood SD at 5 dB

| Record | |
| --- | --- |
| Status | Done 2026-10-10 |
| Code | `tools/bass/compare_two_notes.py --sigma`, PR [#24](https://github.com/choyun1/sonore-infer/pull/24) (`2ee4996`) |

**Question.** Is the octave one note because the likelihood's 10 dB SD
(BASS's value) makes the upper note's late +6 dB on the shared harmonics
cheap to explain with one source?

**Setup.** The setup is as in B02, with the likelihood SD at 5 dB, for
the octave at all 8 asynchronies and the 4 controls.

![B03: the model, with its differences from the default marked](plots/models/B03.svg)

**Result.** Octave log odds, variational estimate with the ELBO in
brackets (`data/B03/`): −65.0 (−80.0), −57.5 (−73.5), −54.7 (−70.7), −45.2
(−72.4), −20.2 (−44.2), −12.6 (−36.7), −12.3 (−26.5) and −8.2 (−17.2) at 0
to 240 ms.

- At 5 dB the octave is still one note at every asynchrony up to 240 ms.
  The odds rise faster with asynchrony than at 10 dB (by 57 against 12 over
  0 to 240 ms) but do not cross zero.
- Halving the SD raises both sides of the trade. Two notes fit better at
  the mode by about 51 to 65 (13 to 20 at 10 dB), but the cost of the
  second source's parameters grows too: from mode to evidence two notes
  lose about 145 to 200 and one note about 85 to 89 (at 10 dB, 87 to 103
  and 53 to 55). So the 10 dB SD alone does not explain the octave.
- Inside single fits (`decompose.txt`, `channels.txt`): one note misfits by
  about 1 dB RMS over the cochleagram at 0 ms as at 240 ms. At 240 ms it
  follows about half the 6 dB step with its level trajectory. At 0 ms its
  misfit comes from the spectrum prior, which penalizes the alternating
  +6 dB even harmonics. These are readings of one fit each.

**How to reproduce the run.**

```
for a in 0 0.01 0.02 0.04 0.08 0.12 0.16 0.24; do
  python tools/bass/compare_two_notes.py --variational-steps 2000 --sigma 5 \
      --interval octave --asynchronies $a > octave_$a.txt
done
python tools/bass/compare_two_notes.py --variational-steps 2000 --sigma 5 --controls > controls.txt
python tools/bass/two_notes_summary.py results/data/B03/octave_*.txt results/data/B03/controls.txt
```

The decomposition scripts (`decompose.py`, `channels.py`) are local, in
the project files next to the raw outputs; their outputs are in
`data/B03/`.

**Open questions.** One seed; effective sample sizes 1 to 7 of 256, so the ELBO is
the safer guide; it agrees in sign everywhere.

<a id="b04"></a>

## B04. Ten seeds (reference test 7)

B04 started (2026-10-12) as ten seeds of B02, to see how far the log odds
move with the [seed](README.md#seed); that run is described [below](#the-october-run).
It is now the recipe `B04` (design model-library K1): 27 stimuli (the
interval and asynchrony grid of [Setup](#setup-shared-by-every-step) and
the four controls) × seeds 0 to 9 on today's default model, with each fit
run to convergence (up to 15000 steps), 128 importance samples and 2000
variational steps.

<a id="the-recipe-run"></a>

### The recipe run (2026-12-08 to 2026-12-09)

The full run took about a day on Cho's PC (AMD Ryzen 5 7600X3D, from main
at commit adf7559); its 270 outputs are in
[`data/B04/full/`](data/B04/full/). The code below reads them back and
redraws the table with the recipe's own analysis, the same code as
`python -m sonore_infer analyze B04`.

```text
Two notes over seeds, on the default model
27 sounds x 10 seeds = 270 jobs
```

<details class="code" markdown="1"><summary>Code</summary>

```python
import json

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Audio, Markdown, display

from sonore_infer.erb import erb_to_freq
from sonore_infer.model import Model
from sonore_infer.recipes import get
from sonore_infer.recipes import two_notes as b04
from sonore_infer.recipes.outputs import ROOT, markdown, stored, stored_outputs

recipe = get("B04")
model = Model.default()
ear = model.observation()
print(recipe.title)
print(f"{len(recipe.conditions)} sounds x {len(recipe.seeds)} seeds = {len(recipe.jobs())} jobs")
```

</details>

| Stimulus | Two notes | Whistles | Seeds |
|---|---|---|---|
| tritone_different_spectra 0 ms | +40.4 | -69.1 | 10 |
| tritone_different_spectra 10 ms | +42.1 | -61.0 | 10 |
| tritone_different_spectra 20 ms | +47.0 | -58.8 | 10 |
| tritone_different_spectra 40 ms | +55.4 | -51.3 | 10 |
| tritone_different_spectra 80 ms | +53.8 | -45.6 | 10 |
| tritone 0 ms | +34.2 | -106.8 | 10 |
| tritone 10 ms | +39.3 | -99.6 | 10 |
| tritone 20 ms | +39.2 | -94.1 | 10 |
| tritone 40 ms | +47.3 | -88.0 | 10 |
| tritone 80 ms | +56.9 | -74.2 | 10 |
| just_fifth 0 ms | +56.7 | +9.2 | 10 |
| just_fifth 10 ms | +58.9 | +8.1 | 10 |
| just_fifth 20 ms | +61.6 | +5.1 | 10 |
| just_fifth 40 ms | +67.6 | +13.7 | 10 |
| just_fifth 80 ms | +58.2 | +9.6 | 10 |
| octave 0 ms | -31.1 |  | 10 |
| octave 10 ms | -29.3 |  | 10 |
| octave 20 ms | -27.5 |  | 10 |
| octave 40 ms | -27.7 |  | 10 |
| octave 80 ms | -25.4 |  | 10 |
| octave 120 ms | -22.9 |  | 10 |
| octave 160 ms | -21.8 |  | 10 |
| octave 240 ms | -20.9 |  | 10 |
| control 200.0 Hz | -17.6 |  | 10 |
| control 282.8 Hz | -12.2 |  | 10 |
| control 300.0 Hz | -20.2 |  | 10 |
| control 400.0 Hz | -12.2 |  | 10 |

Log odds over the best one-note hypothesis of the same seed (variational importance estimate plus structure prior; positive favors the hypothesis), mean over seeds.

Reference test 7 (two simultaneous notes): PASS. Two notes win for the fifth and the tritones, one for the octave.

<details class="code" markdown="1"><summary>Code</summary>

```python
display(Markdown(markdown(stored(recipe))))
```

</details>

As [reference test 7](README.md#reference-tests) this is a **pass**:
two notes win at 0 ms for the just fifth and both tritones, by 34 to 57,
and one note wins for the octave at every asynchrony. Note plus whistles
loses to one note at the tritones and wins narrowly at the fifth, where
two notes beat it by 47 to 57.

The same numbers by asynchrony, with each stimulus's spread over the ten
seeds:

![B04: mean ± SD over seeds 0 to 9](plots/pages/two-notes/cell08-1.svg)

<details class="code" markdown="1"><summary>Code</summary>

```python
posteriors, odds = b04.by_stimulus(recipe, stored_outputs(recipe))
names = {
    "tritone_different_spectra": "Tritone, different spectra",
    "tritone": "Tritone",
    "just_fifth": "Just fifth",
    "octave": "Octave",
}
fig, ax = plt.subplots(figsize=(7, 3.5))
for interval, name in names.items():
    steps = [c["asynchrony"] for c in recipe.conditions if c["interval"] == interval]
    found = [np.array(odds[b04.label({"interval": interval, "asynchrony": a})]["two"]) for a in steps]
    ax.errorbar(
        [1000 * a for a in steps],
        [f.mean() for f in found],
        yerr=[f.std(ddof=1) for f in found],
        marker="o",
        capsize=3,
        label=name,
    )
ax.axhline(0, color="gray", linewidth=0.8)
ax.set(
    xlabel="Asynchrony of the upper note (ms)",
    ylabel="Log odds, two notes over one",
    title="B04: mean ± SD over seeds 0 to 9",
)
ax.legend(fontsize=8)
plt.tight_layout()
```

</details>

### The stimuli, as the model's ear sees them

Each sound as a listener hears it, and as the model's ear sees it: a
cochleagram, the level in dB in each of 64 frequency channels over time.
The fits compare this cochleagram with the one each hypothesis predicts.

just_fifth 0 ms:

[cell10-1.flac (0.5 s)](sounds/pages/two-notes/cell10-1.flac)

octave 0 ms:

[cell10-2.flac (0.5 s)](sounds/pages/two-notes/cell10-2.flac)

![just_fifth 0 ms; octave 0 ms](plots/pages/two-notes/cell10-1.svg)

<details class="code" markdown="1"><summary>Code</summary>

```python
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


fifth = {"interval": "just_fifth", "asynchrony": 0.0}
octave = {"interval": "octave", "asynchrony": 0.0}
fig, axes = plt.subplots(1, 2, figsize=(12, 3))
for ax, condition in zip(axes, [fifth, octave], strict=True):
    waveform = b04.stimulus(condition)
    show(ear(waveform), b04.label(condition), ax)
    display(Markdown(f"{b04.label(condition)}:"), Audio(waveform.numpy(), rate=ear.fs))
plt.tight_layout()
```

</details>

### Fit one sound yourself

The same four steps the command line runs: the stimulus, the hypotheses
compared on it, a fit of each, and the log odds. Here at the quick budget
(100 fit steps, 32 importance samples, 200 variational steps), a few
minutes in all, so the numbers are rougher than the full run's. Use
`recipe.inference` instead of `budget` for the full budget (about an hour
per sound).

*Not run when the page is built (it takes minutes): run it in the notebook.*

```python
budget = recipe.quick().inference
observed = ear(b04.stimulus(octave))
results = {}
for hypothesis in b04.hypotheses(octave, model):
    sources = [source.name for source in hypothesis.scene.sources]
    print(f"fitting {hypothesis.name}: sources {sources}")
    results[hypothesis.name] = b04.fit(hypothesis, observed, model, budget, seed=0)
b04.compare(results)
```

Each result holds the best fit's latent values (`.fit.params`), the
evidence estimates (`.evidence.laplace`, `.evidence.importance`,
`.variational.importance`) and the structure prior
(`.structure_log_prior`). For example, the mean f0 of each source of the
two-note hypothesis's best fit, in Hz (the latent is on the ERB-number
scale). The fit starts at the notes' f0s, 200 and 400 Hz; at the quick
budget it barely moves from there.

*Not run when the page is built (it takes minutes): run it in the notebook.*

```python
two = results["two"]
{
    source.name: round(float(erb_to_freq(two.fit.params[f"{source.name}.f0_mean"]).mean()), 1)
    for source in next(h for h in b04.hypotheses(octave, model) if h.name == "two").scene.sources
}
```

### Change the model and refit

The model is one value; `changed` makes a variant, and `differences`
lists what changed with the row of methods.md's Options table that
describes it. Here the likelihood's standard deviation (how far the
observed cochleagram may stray from the predicted one, in dB) goes from 10
to 8 dB, so the model trusts the sound's detail more. Edit the cell to try
another option, or another sound.

*Not run when the page is built (it takes minutes): run it in the notebook.*

```python
variant = model.changed(noise={"sigma_db": 8.0})
print(variant.differences())
changed = {
    h.name: b04.fit(h, variant.observation()(b04.stimulus(octave)), variant, budget, seed=0)
    for h in b04.hypotheses(octave, variant)
}
{h: (round(before, 1), round(b04.compare(changed)[h], 1)) for h, before in b04.compare(results).items()}
```

<a id="the-october-run"></a>

### The October run (2026-10-12)

| Record | |
| --- | --- |
| Status | Done 2026-10-12 |
| Code | `--seed` in `tools/bass/compare_two_notes.py`, PR [#28](https://github.com/choyun1/sonore-infer/pull/28) (`5e840c2`); `tools/run_seeds.py`, PRs [#30](https://github.com/choyun1/sonore-infer/pull/30) and [#33](https://github.com/choyun1/sonore-infer/pull/33); the n! structure prior, PR [#31](https://github.com/choyun1/sonore-infer/pull/31). The same ten-seed run covers the mistuned harmonic in [A08](mistuned-harmonic.md#a08) |

**Question.** B02 used one [seed](README.md#seed). How much do its log
odds move with the seed, and does any conclusion change?

**Setup.** The Adam fits start from fixed points and are deterministic, so
the seed changes only the sampling in the evidence estimates: the spread is
the estimates' own noise for the same mode.

1. **Close cases, 5 seeds (2026-10-11).** The octave at 0 and 240 ms (two
   notes against one@200) and the fifth's note plus whistles at 10 and
   80 ms, seeds 1 to 4 in the container; seed 0 is B02. Without the n!
   labelings in the structure prior.
2. **All stimuli, 10 seeds (2026-10-12).** Every B02 stimulus and control,
   seeds 0 to 9, all on Cho's PC with `tools/run_seeds.py`, with the n!
   structure prior (which adds 0.69 to two notes' log odds and 3.2 to 10.6
   to the whistles' against B02).

![B04: the model, with its differences from the default marked](plots/models/B04.svg)

**Result.** The ten-seed means of this run are in the table [above](#two-notes-at-every-step)
(`data/A08/summary.txt`, with the ELBO and min-max). Five seeds on the
close cases (`data/B04/`, seed 0 from `data/B02/`): octave 0 ms −34.4 ±
2.6, octave 240 ms −22.0 ± 2.1; fifth whistles at 10 ms 4.1 ± 4.6 (ELBO
−1.2 ± 1.6), at 80 ms 2.3 ± 3.6 (ELBO 0.2 ± 0.6).

- Every sign is the same as with one seed. The octave rises by about 11
  over 0 to 240 ms without crossing zero.
- Two notes' log odds move by an SD of 1.1 to 4.6 between seeds, small next
  to margins of 20 or more.
- The fifth's whistles beat one note by 6 to 17 with ten seeds (a tie in
  the five-seed container run), but two notes beat the whistles by 50 to
  55 either way.
- The machine matters for a few stimuli. Same seed, same code, Cho's PC
  against the container: most cells agree within about 1, but the fifth at
  0 ms differs by 10 (56.0 against 66.1) and the octave at 0 ms by 5. The
  mode is the same, the Hessian comes out differently, and the variational
  fit starts from Laplace-whitened coordinates. So runs from different
  machines are not pooled here. The determinism measurement of design
  model-library K4 (PR #138) found the same: reruns on one machine are
  bit-identical, on two machines they are not.
- As [reference test 7](README.md#reference-tests) this is a **pass**.

**How to reproduce the run.**

```
python tools/run_seeds.py --out seeds_out --seeds 0 1 2 3 4 5 6 7 8 9
python tools/bass/compare_two_notes.py --seed 1 --variational-steps 2000 \
    --interval octave --asynchronies 0 0.24 --only one@200 two > octave_seed1.txt
python tools/bass/compare_two_notes.py --seed 1 --variational-steps 2000 \
    --interval just_fifth --asynchronies 0.01 0.08 --only one@100 one@200 whistles > fifth_seed1.txt
```

`data/A08/summary.txt` is made by a local averaging script (`average.py`, in
the project files with the 550 raw outputs, 2.2 MB), not committed because
it also computes BASS's threshold rule. The same experiment is now the
recipe B04, [above](#the-recipe-run), which runs 27 stimuli × seeds 0 to
9 on today's default model with fits to convergence; it is not the
October run.

**Open questions.** Two-source fits start at the truth. Importance sampling's
effective sample sizes stay low (mostly 1 to 10 of 256).

<a id="b05"></a>

## B05. Checking the evidence with an MCMC sampler (pilot: failed its own checks)

**Run** 2026-12-20 on Cho's PC, main at commit c62e23d. **Design:**
[evidence-check.md](../docs/design/evidence-check.md), decisions X1 to X8.

**The question.** B04's log odds rest on three estimates of each
hypothesis's log evidence, log p(sound | hypothesis): Laplace's Gaussian at
the best fit, importance sampling from that Gaussian, and variational
importance sampling. Their importance sampling has effective sample sizes of
1 to 15 of 128, so nothing shows that the estimates are accurate. B05 tries
a slower method that does not rest on a Gaussian shape: NUTS (the No-U-Turn
sampler, a Hamiltonian Monte Carlo method) draws from each hypothesis's
posterior, and bridge sampling turns those draws into the log evidence.
B05 is a check of the estimates, not a new estimate for the results (evidence-check.md, X1).

**What was run.** Two stimuli at 0 ms asynchrony, each with its two-note
hypothesis and its best one-note hypothesis from B04: the octave (one note
at 200 Hz, 118 parameters, against two notes, 230) and the just fifth (one
note at 100 Hz, 130, against two notes, 232). For each hypothesis, 4 chains
of 1000 warm-up steps and 1500 draws, with a tree depth of at most 8 (up to
255 gradient evaluations per draw) and a dense mass matrix, in Pyro's
unconstrained coordinates. Chain 0 starts at B04's best fit; chains 1 to 3
start at random points of the Laplace Gaussian with its widths tripled, so a
chain that stays near its start shows up as disagreement between chains.
Each chain took 1 to 3.5 hours.

**Checks fixed before the run (evidence-check.md, X6).** Split R-hat (how far the chains
disagree; 1 means they agree) at most 1.01 on every parameter, a bulk
effective sample size (the number of independent draws the correlated draws
are worth) of at least 400 over the 4 chains, and no divergent steps (a
divergence means the sampler met curvature its step size cannot follow and
may have skipped part of the posterior). Only if these pass is the bridge
estimate compared with B04's, and an agreement within 3 nats (a factor of
20 in odds) would count as a confirmation.

**Model.** The default model, as in B04; no differences.

**Result.** All four hypotheses fail the checks, so B05 says nothing yet
about whether B04's estimates are accurate. The code below reads the
combined results back from [`data/B05/pilot/`](data/B05/pilot/), written by
`tools/mcmc/evidence_check.py combine --summary` (the draws themselves,
about 30 MB, are not committed).

| Stimulus | Hypothesis | Parameters | Largest R-hat | Bulk ESS | Divergences | Bridge (not valid) | B04 Laplace | B04 importance | B04 variational |
|---|---|---|---|---|---|---|---|---|---|
| octave-0ms | one@200 | 118 | 2.02 | 6 | 89 | -9978.1 ± 0.5 | -9977.0 | -9977.3 | -9979.2 (SD 0.4) |
| octave-0ms | two | 230 | 3.85 | 4 | 357 | -10125.5 ± 1.6 | -9978.8 | -10011.6 | -10008.3 (SD 2.0) |
| just_fifth-0ms | one@100 | 130 | 2.61 | 5 | 269 | -10063.5 ± 1.0 | -10060.5 | -10063.5 | -10064.5 (SD 1.0) |
| just_fifth-0ms | two | 232 | 3.80 | 4 | 13 | nan ± nan | -9989.8 | -10005.1 | -10006.9 (SD 1.3) |

<details class="code" markdown="1"><summary>Code</summary>

```python
lines = (ROOT / "results/data/B05/pilot/summary.jsonl").read_text(encoding="utf-8").splitlines()
rows = [
    "| Stimulus | Hypothesis | Parameters | Largest R-hat | Bulk ESS | Divergences "
    "| Bridge (not valid) | B04 Laplace | B04 importance | B04 variational |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for line in lines:
    r = json.loads(line)
    b04 = r["b04_seed0"]
    rows.append(
        f"| {r['stimulus']} | {r['hypothesis']} | {r['chains'][0]['dimension']} | {r['r_hat']:.2f} "
        f"| {r['bulk_ess']:.0f} | {r['divergences']} "
        f"| {r['bridge']['log_evidence']:.1f} ± {r['bridge']['standard_error']:.1f} "
        f"| {b04['laplace']:.1f} | {b04['importance']:.1f} "
        f"| {b04['vi_importance']:.1f} (SD {r['b04_vi_sd']:.1f}) |"
    )
display(Markdown("\n".join(rows)))
```

</details>

*Log evidence in nats for each hypothesis. Bulk ESS is the smallest over
the parameters, out of 6000 draws; X6 asks for 400. B04's values are seed 0
of its stored full run, with the SD of the variational estimate over its
ten seeds. The bridge column is printed only to show what the unconverged
draws give; it is not an estimate that passed X6.*

**Why the one-note chains disagree.** The four chains of each one-note
hypothesis sit at the same log density (within a few nats) but in
different places. For the octave, the parameters with the largest R-hat
(2.0) are all f0 deviations, and the chains' mean deviations range from
-8.0 to +2.3 ERB; for the fifth (R-hat 2.6) they are the mean level and
the level deviations. In the model, a trajectory is its mean plus its
Gaussian-process deviations, and the deviations' prior lets their constant
part move with a standard deviation of 5.9 ERB for f0 (the kernel's
constant term). The sound fixes only the sum, so the posterior has a long
ridge along which the mean goes up and the deviations go down together, and
the logistic transform that maps the bounded mean to unconstrained
coordinates bends that ridge. NUTS crosses it slowly: in 1500 draws each
chain explores only its own part of it.

**Why the two-note chains fail.** The two-note chains have not reached
the posterior's typical set at all. Chain 0 starts at the best fit and its
log density falls from -9973 (mean of its first 500 draws) to -10000 (last
500); a typical draw from a 230-dimensional posterior lies about d/2 = 115
nats below the mode, so it is still moving down. The scattered chains sit
70 to 450 nats lower and are still climbing. Their R-hat is 3.8 for both
stimuli, and the octave's two-note chains had 357 divergences.

**What the unconverged numbers suggest, and do not show.** For the
one-note hypotheses the bridge values from the unconverged draws (octave
-9978.1, fifth -10063.5) are within 1 to 3 nats of B04's three estimates.
Since the draws cover only parts of the ridge, this agreement is not a
check. For the two-note hypotheses the bridge estimate is meaningless
(octave: effective draws 2; fifth: no number).

**The fix (Cho's choice, 2026-12-21).** Rerun the octave's one-note hypothesis
in coordinates without the ridge (`--coordinates recentered`, see
`mcmc.scene_target`): the deviation coordinate is the deviation plus the
shift of the mean from its value at the best fit, so moving the mean
coordinate leaves the trajectory where it is and changes only the prior.
The change of coordinates has a Jacobian of 1, so the posterior is the same.
A short cloud test (200 warm-up steps, 100 draws, one chain) gave a step
size of 0.12 against 0.07 in plain coordinates, a median effective sample
size of 26 against 16 per 100 draws, and f0 mean draws that now move along
the ridge (SD 0.51 against 0.015 in unconstrained units). The slowest
parameters are still level deviations and spectrum levels (effective sample
size about 4 per 100 draws): the level's constant part and the spectrum's
overall level form a second, straight ridge that the recentering does not
remove. The two-note hypotheses would need much longer warm-up, and are not
being rerun now.

<a id="b05-recentered"></a>

### Rerun in recentered coordinates: the octave's one note passes (2026-12-22)

**Run** 2026-12-22 on Cho's PC, main at commit 8e88f31: the octave's
one-note hypothesis (one@200), 4 chains in recentered coordinates, with the
pilot's settings otherwise (1000 warm-up steps, 1500 draws, tree depth at
most 8; chain 0 at the best fit, chains 1 to 3 scattered).

**Result.** The chains pass every X6 check, and the bridge estimate agrees
with B04's three estimates within 3 nats. The step size grew from 0.003 to
0.07 in the pilot to 0.26 to 0.30, and each draw took 15 gradient
evaluations instead of 60 to 255, so the 1500 draws took about 4 minutes per
chain (warm-up about 30 minutes). The level and spectrum ridge that the
short cloud test pointed to did not stop the chains from converging: the
dense mass matrix, adapted over the full 1000 warm-up steps, follows a
straight ridge.

| Check or estimate | Value | X6 asks for |
|---|---|---|
| Largest R-hat | 1.0032 | at most 1.01 |
| Smallest bulk ESS (of 6000 draws) | 1214 | at least 400 |
| Divergences | 0 | 0 |
| Bridge log evidence | -9978.24 ± 0.04 | |
| B04 Laplace | -9977.03 (bridge minus Laplace -1.21) | within 3 nats |
| B04 importance | -9977.33 (-0.92) | within 3 nats |
| B04 variational | -9979.18 (+0.94; SD over seeds 0.43) | within 3 nats |

<details class="code" markdown="1"><summary>Code</summary>

```python
recentered = [
    json.loads(line)
    for line in (ROOT / "results/data/B05/recentered/summary.jsonl").read_text(encoding="utf-8").splitlines()
]
r = recentered[0]  # the octave's one note
b04 = r["b04_seed0"]
bridge = r["bridge"]["log_evidence"]
display(
    Markdown(
        "\n".join(
            [
                "| Check or estimate | Value | X6 asks for |",
                "|---|---|---|",
                f"| Largest R-hat | {r['r_hat']:.4f} | at most 1.01 |",
                f"| Smallest bulk ESS (of 6000 draws) | {r['bulk_ess']:.0f} | at least 400 |",
                f"| Divergences | {r['divergences']} | 0 |",
                f"| Bridge log evidence | {bridge:.2f} ± {r['bridge']['standard_error']:.2f} | |",
                f"| B04 Laplace | {b04['laplace']:.2f} (bridge minus Laplace {bridge - b04['laplace']:+.2f}) "
                "| within 3 nats |",
                f"| B04 importance | {b04['importance']:.2f} ({bridge - b04['importance']:+.2f}) | within 3 nats |",
                f"| B04 variational | {b04['vi_importance']:.2f} ({bridge - b04['vi_importance']:+.2f}; "
                f"SD over seeds {r['b04_vi_sd']:.2f}) | within 3 nats |",
            ]
        )
    )
)
```

</details>

*Log evidence of the octave's one-note hypothesis in nats. B04's values are
seed 0 of its stored full run. Read back from
[`data/B05/recentered/`](data/B05/recentered/).*

**What this shows.** For this one hypothesis, B04's three estimates of the
log evidence are within about 1.2 nats of an estimate that does not assume
a Gaussian posterior: Laplace and importance sampling are about 1 nat too
high, the variational estimate about 1 nat too low. That is well inside
the 3-nat agreement X6 asks for. It does not yet say anything about the
log odds, which also need the two-note hypothesis, whose posterior is
twice as large and on which the pilot's chains had not settled; B04's
octave log odds at 0 ms differ between Laplace (-4.3) and the variational
estimate (-27 to -34 over seeds), so the two-note evidence is where the
estimates disagree.


<a id="b05-recentered-rest"></a>

### The other three hypotheses in recentered coordinates (2026-12-22)

**Run** 2026-12-22 on Cho's PC, main at the same commit, the same settings:
the fifth's one note and both two-note hypotheses, 4 chains each, all 12 at
once on 6 cores (about 4.5 hours).

| Stimulus | Hypothesis | Largest R-hat (parameter) | Bulk ESS | Divergences | Bridge | B04 Laplace | B04 importance | B04 variational |
|---|---|---|---|---|---|---|---|---|
| just_fifth-0ms | one@100 | 1.05 (h0.onset[0]) | 79 | 0 | -10061.4 ± 0.1 | -10060.5 | -10063.5 | -10064.5 (SD 1.0) |
| octave-0ms | two | 3.51 (h1.level_deviation[38]) | 4 | 0 | -10015.9 ± 1.6 | -9978.8 | -10011.6 | -10008.3 (SD 2.0) |
| just_fifth-0ms | two | 3.57 (h0.level_deviation[50]) | 4 | 0 | -10027.1 ± 1.3 | -9989.8 | -10005.1 | -10006.9 (SD 1.3) |

<details class="code" markdown="1"><summary>Code</summary>

```python
rows = [
    "| Stimulus | Hypothesis | Largest R-hat (parameter) | Bulk ESS | Divergences "
    "| Bridge | B04 Laplace | B04 importance | B04 variational |",
    "|---|---|---|---|---|---|---|---|---|",
]
for r in recentered[1:]:
    b04 = r["b04_seed0"]
    worst, _ = r["largest_r_hat"][0]
    rows.append(
        f"| {r['stimulus']} | {r['hypothesis']} | {r['r_hat']:.2f} ({worst}) | {r['bulk_ess']:.0f} "
        f"| {r['divergences']} | {r['bridge']['log_evidence']:.1f} ± {r['bridge']['standard_error']:.1f} "
        f"| {b04['laplace']:.1f} | {b04['importance']:.1f} "
        f"| {b04['vi_importance']:.1f} (SD {r['b04_vi_sd']:.1f}) |"
    )
display(Markdown("\n".join(rows)))
```

</details>

*Log evidence in nats; bulk ESS out of 6000 draws (X6 asks for 400). None
of the three passes X6, so none of the bridge values is a checked
estimate.*

**The fifth's one note** nearly passes: no divergences, R-hat 1.05 and a
bulk ESS of 79. The slowest parameters are now the note's onset and
duration, not the trajectory ridge. Its bridge value, -10061.4, is within
1 nat of Laplace and 2 to 3 nats of importance and variational, but it is
not a checked number.

**The two-note hypotheses** improved over the pilot (no divergences; the
chains' mean log densities lie within 32 nats of each other, -10029 to
-10060, against a spread of up to 450 in the pilot) but still
fail: R-hat 3.5, bulk ESS 4, every draw at the maximum tree depth, and the
chains started away from the best fit are still climbing slowly. The
parameters the chains disagree on are level deviations, inside the notes
as well as at their edges. In the octave, for example, the upper note's
level late in the note differs by 0 to 20 dB between chains, together with
its mean level (correlation 0.67) and its duration (−0.76). A likely cause,
not yet checked: the two notes share harmonics (every harmonic of 400 Hz is
one of 200 Hz; for 200 and 300 Hz every 600 Hz), so the energy at those
frequencies can be split between the notes in many ways. Levels add as
powers, so this ridge between the two sources is curved, and no change of
coordinates within one source removes it.

**What the unconverged two-note numbers suggest.** Their bridge values
(octave -10015.9, fifth -10027.1) are far below Laplace (by 37 nats) and
closer to importance and variational sampling (4 to 22 nats below them).
Since the chains have not mixed, these values can be off by more than their
standard errors say, so this is a direction, not a measurement: Laplace
overstates the two-note evidence, as B04's spread between Laplace and the
variational estimate already suggested.

### The two-note hypotheses by annealing (2026-12-22)

**Later (2026-12-30): these runs were made with an error in the annealing
code, and their values wait for a rerun.** Each particle was moved with a
step scale (the covariance of the whole cloud of particles) that included
that particle's own position, so the moves did not leave the distribution
they sample unchanged. On a Gaussian test target with a known log evidence
and B05's size (230 coordinates, 256 particles, the mixed start), that code
was 5.9 and 5.0 nats low on two seeds; with the fix (each half of the cloud
moved with the covariance of the other half), it is within 0.2 nats on two
seeds with 10 moves, the setting used here
([issue #232](https://github.com/choyun1/sonore-infer/issues/232),
`tools/mcmc/anneal_gaussian_check.py`). Nothing here shows how far B05's
own values moved: that takes the rerun, with 256 and 1024 particles. Until
then, the comparisons with B04 below are withdrawn. The section is kept as
it was run. *Later (2026-12-31):* the rerun is in the
[next section](#the-rerun-after-the-annealing-fix-2026-12-31).

**Method** ([evidence-check.md](../docs/design/evidence-check.md), X9 and
X10). NUTS cannot cross the curved ridge between the two notes, so the
two-note evidence is estimated by annealing instead: 256 particles start
from a Gaussian and are moved, step by step, from that Gaussian to the
posterior, along densities $g^{1-\beta} p^{\beta}$ with $\beta$ going from 0
to 1 ($g$ the starting Gaussian, $p$ the unnormalized posterior). At each
step the particles are reweighted, resampled and moved by 10 Hamiltonian
Monte Carlo moves, and the log evidence is the sum over steps of the log
mean weight. The start is the "mixed" one: wide (fitted to 2000 prior
draws) in the level and spectrum coordinates, where the split of the shared
harmonics lies, and the Laplace Gaussian in f0 and timing. Cho accepted
this start as X9's start after this run (2026-12-22). **Run** 2026-12-22 on Cho's PC, main at `f7ccd9b`
(`tools/mcmc/evidence_check.py anneal --start mixed --particles 256
--moves 10`, recentered coordinates), 26 to 53 minutes per run.

| Stimulus | Hypothesis | Seed | Annealing | Steps | Minutes | Particles' log density | Typical value | B04 Laplace | B04 importance | B04 variational |
|---|---|---|---|---|---|---|---|---|---|---|
| octave-0ms | one@200 | 0 | -9978.2 | 25 | 26 | -9981.9 ± 8.1 | -9982.4 | -9977.0 | -9977.3 | -9979.2 |
| octave-0ms | two | 0 | -9992.7 | 29 | 47 | -10024.9 ± 10.3 | -10017.5 | -9978.8 | -10011.6 | -10008.3 |
| octave-0ms | two | 1 | -9991.4 | 31 | 50 | -10025.8 ± 11.0 | -10017.5 | -9978.8 | -10011.6 | -10008.3 |
| just_fifth-0ms | two | 0 | -9998.5 | 28 | 47 | -10018.2 ± 11.0 | -10020.8 | -9989.8 | -10005.1 | -10006.9 |
| just_fifth-0ms | two | 1 | -9998.7 | 31 | 53 | -10017.4 ± 10.6 | -10020.8 | -9989.8 | -10005.1 | -10006.9 |
| just_fifth-0ms | one@100 | 0 | -10060.8 | 31 | 44 | -10076.5 ± 7.9 | -10077.4 | -10060.5 | -10063.5 | -10064.5 |

<details class="code" markdown="1"><summary>Code</summary>

```python
annealing = [
    json.loads(line) for line in (ROOT / "results/data/B05/annealing/summary.jsonl").read_text().splitlines()
]
b04_by_hypothesis = {(r["stimulus"], r["hypothesis"]): r["b04_seed0"] for r in recentered}
rows = [
    "| Stimulus | Hypothesis | Seed | Annealing | Steps | Minutes "
    "| Particles' log density | Typical value | B04 Laplace | B04 importance | B04 variational |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
for r in annealing:
    b04 = b04_by_hypothesis[(r["stimulus"], r["hypothesis"])]
    typical = r["log_density_at_mode"] - r["dimension"] / 2
    spread = r["particle_log_density"]
    rows.append(
        f"| {r['stimulus']} | {r['hypothesis']} | {r['seed']} | {r['log_evidence']:.1f} "
        f"| {r['steps']} | {r['seconds'] / 60:.0f} | {spread['mean']:.1f} ± {spread['sd']:.1f} "
        f"| {typical:.1f} | {b04['laplace']:.1f} | {b04['importance']:.1f} "
        f"| {b04['vi_importance']:.1f} |"
    )
display(Markdown("\n".join(rows)))
```

</details>

*Log evidence in nats. "Particles' log density" is the mean ± SD of the
final particles' unnormalized log posterior; "typical value" is the log
density at the mode minus half the number of coordinates (118 and 130 for one
note, 230 and 232 for two), where draws from a Gaussian posterior would
sit, with an SD of about the square root of half the coordinates (8 and
11).*

**The X10 checks.**
- Step 1 (test models): passed in the tests (`tests/test_mcmc.py`).
- Step 2: the octave's one note gives -9978.22 against the converged
  bridge value -9978.24, a difference of 0.02 nats. Passed.
- Step 3: the fifth's two seeds agree within 0.2 nats (-9998.5, -9998.7).
  The octave's differ by 1.2 nats (-9992.7, -9991.4), just over the 1-nat
  limit, so the octave's two-note value is not a checked number by the
  rule set in advance. The effective number of particles is held at 0.8
  of 256 by the step size in $\beta$, so its part of step 3 holds by
  construction and says little.
- In every run the final particles sit where posterior draws should: their
  mean log density is within 9 nats of the typical value and their SD
  matches the expected one. A cloud that had collapsed near the mode
  would sit tens of nats higher.

**Log odds of two notes over one** (log evidence of two notes minus one
note, before the structure prior; B04 seed 0 for B04's estimates):

| Stimulus | Annealing | B04 Laplace | B04 importance | B04 variational |
|---|---|---|---|---|
| octave-0ms | -14.5 and -13.2 | -1.8 | -34.3 | -29.1 |
| just_fifth-0ms | 62.3 and 62.1 | 70.7 | 58.4 | 57.6 |

<details class="code" markdown="1"><summary>Code</summary>

```python
one_note = {"octave-0ms": "one@200", "just_fifth-0ms": "one@100"}
rows = [
    "| Stimulus | Annealing | B04 Laplace | B04 importance | B04 variational |",
    "|---|---|---|---|---|",
]
for stimulus, one in one_note.items():
    twos = [r["log_evidence"] for r in annealing if r["stimulus"] == stimulus and r["hypothesis"] == "two"]
    ones = [r["log_evidence"] for r in annealing if r["stimulus"] == stimulus and r["hypothesis"] == one]
    two_b04, one_b04 = b04_by_hypothesis[(stimulus, "two")], b04_by_hypothesis[(stimulus, one)]
    cells = [f"{two - ones[0]:.1f}" for two in twos]
    rows.append(
        f"| {stimulus} | {' and '.join(cells)} "
        + "".join(
            f"| {two_b04[estimate] - one_b04[estimate]:.1f} "
            for estimate in ("laplace", "importance", "vi_importance")
        )
        + "|"
    )
display(Markdown("\n".join(rows)))
```

</details>

*One value per two-note seed. Each one-note value is a single annealing
run (seed 0): the octave's matches its converged bridge value within 0.02
nats, and the fifth's (-10060.8, run the same evening) is 0.6 nats from its
recentered NUTS bridge value (-10061.4), which nearly passed X6.*

**What this means.** Every estimate gives the same answers as B04's
conclusion: the octave is one note (log odds about -14) and the just
fifth two notes (about +62). The sizes differ, but the annealed two-note
values they are measured against are not checked: on a Gaussian test
target with a known answer the same annealing code was 3 to 14 nats off,
and B05's checks did not notice
([issue #232](https://github.com/choyun1/sonore-infer/issues/232) gives
the test and its numbers). The
octave's two-note value also fails X10's seed rule (below), and the
fifth's one-note value is a single run. So what follows holds only if
these values hold. On the octave, Laplace
(-1.8) is too generous to two notes by about 12 nats and importance and
variational sampling (-34.3, -29.1) too harsh by 15 to 21; on the fifth,
Laplace (+70.7) is 8.5 nats high and the other two (+58.4, +57.6) 4 to 5 nats
low. By the rule of decision X6 in evidence-check.md (agreement within 3 nats confirms, a larger difference
is the estimate's error), none of B04's three estimates is confirmed on
the two-note hypotheses, and B04's octave margin of 25 to 32 nats (seeds
0 to 9, variational, without the structure prior) would be too large. Laplace's error has the sign expected
from the ridge: it measures the width of the posterior at the mode only
and misses how the ridge curves. One caution: the octave's two seeds miss
the 1-nat agreement by 0.2. On the one-note hypotheses B04's estimates
do better: the fifth's annealed value is within 0.3 nats of Laplace and
within 2.7 and 3.7 nats of importance and variational sampling.

### The rerun after the annealing fix (2026-12-31)

**Run** 2026-12-30 to 31 on Cho's PC, main at `2595ff4`, which has the fix of
[issue #232](https://github.com/choyun1/sonore-infer/issues/232): each half
of the cloud of particles is moved with the covariance of the other half.
The settings are those of the first run (mixed start, recentered
coordinates, 10 moves per step), with 256 particles for every hypothesis
and, as the issue asks, 1024 particles for the two two-note hypotheses
(each run is `tools/mcmc/evidence_check.py anneal --start mixed
--coordinates recentered --moves 10 --particles 256` or `1024`, one after
another, 6 worker processes).
On a Gaussian test target of this size the fixed code is within 0.2 nats of
the exact log evidence (evidence-check.md, "What came of it" under X9).

| Stimulus | Hypothesis | Particles | Seed | Annealing | Steps | Minutes | Particles' log density | Typical value | B04 Laplace | B04 importance | B04 variational |
|---|---|---|---|---|---|---|---|---|---|---|---|
| octave-0ms | one@200 | 256 | 0 | -9978.4 | 25 | 28 | -9982.2 ± 8.0 | -9982.4 | -9977.0 | -9977.3 | -9979.2 |
| octave-0ms | two | 256 | 0 | -9990.8 | 37 | 66 | -10037.2 ± 11.6 | -10017.5 | -9978.8 | -10011.6 | -10008.3 |
| octave-0ms | two | 256 | 1 | -9989.3 | 40 | 73 | -10036.4 ± 10.6 | -10017.5 | -9978.8 | -10011.6 | -10008.3 |
| just_fifth-0ms | two | 256 | 0 | -10000.7 | 30 | 60 | -10027.1 ± 11.2 | -10020.8 | -9989.8 | -10005.1 | -10006.9 |
| just_fifth-0ms | two | 256 | 1 | -10001.1 | 30 | 61 | -10028.0 ± 11.4 | -10020.8 | -9989.8 | -10005.1 | -10006.9 |
| just_fifth-0ms | one@100 | 256 | 0 | -10061.1 | 34 | 61 | -10078.0 ± 8.7 | -10077.4 | -10060.5 | -10063.5 | -10064.5 |
| octave-0ms | two | 1024 | 0 | -9984.0 | 50 | 330 | -10036.9 ± 10.4 | -10017.5 | -9978.8 | -10011.6 | -10008.3 |
| just_fifth-0ms | two | 1024 | 0 | -10000.3 | 33 | 236 | -10031.0 ± 11.4 | -10020.8 | -9989.8 | -10005.1 | -10006.9 |

<details class="code" markdown="1"><summary>Code</summary>

```python
annealing_fixed = [
    json.loads(line)
    for line in (ROOT / "results/data/B05/annealing-fixed/summary.jsonl").read_text().splitlines()
]
rows = [
    "| Stimulus | Hypothesis | Particles | Seed | Annealing | Steps | Minutes "
    "| Particles' log density | Typical value | B04 Laplace | B04 importance | B04 variational |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|",
]
for r in annealing_fixed:
    b04 = b04_by_hypothesis[(r["stimulus"], r["hypothesis"])]
    typical = r["log_density_at_mode"] - r["dimension"] / 2
    spread = r["particle_log_density"]
    rows.append(
        f"| {r['stimulus']} | {r['hypothesis']} | {r['particles']} | {r['seed']} | {r['log_evidence']:.1f} "
        f"| {r['steps']} | {r['seconds'] / 60:.0f} | {spread['mean']:.1f} ± {spread['sd']:.1f} "
        f"| {typical:.1f} | {b04['laplace']:.1f} | {b04['importance']:.1f} "
        f"| {b04['vi_importance']:.1f} |"
    )
display(Markdown("\n".join(rows)))
```

</details>

*Log evidence in nats, with columns as in the first run's table above.*

**The checks.**
- The octave's one note gives -9978.38 against the converged bridge value
  -9978.24, a difference of 0.14 nats (X10 step 2): passed.
- The fifth's two notes: the two seeds at 256 particles agree within 0.3
  nats, and 1024 particles move the value by 0.4 to 0.8 nats. Both are
  within the 1 nat that X10 step 3 and issue #232 ask for: passed.
- The octave's two notes: the two seeds at 256 particles are 1.6 nats
  apart, and 1024 particles raise the value by 5.3 to 6.8 nats. Both miss
  the 1-nat rule, so the octave's two-note evidence is **not measured**.
  The estimate rises with more particles, which fits a cloud that does not
  yet cover all of the curved ridge between the two notes; that is a
  guess, not checked.
- The final particles' mean log density is within 1 nat of the "typical
  value" for both one-note hypotheses, 6 to 10 nats below it for the
  fifth's two notes, and 19 to 20 nats below it for the octave's two notes.
  The typical value assumes a Gaussian posterior, so these gaps show how
  far each two-note posterior is from Gaussian; they are not by
  themselves a sign of failure.

**Log odds of two notes over one** (log evidence of two notes minus one
note, before the structure prior; each one-note value is the single
256-particle run above):

| Stimulus | Particles | Seed | Annealing | B04 Laplace | B04 importance | B04 variational |
|---|---|---|---|---|---|---|
| octave-0ms | 256 | 0 | -12.5 | -1.8 | -34.3 | -29.1 |
| octave-0ms | 256 | 1 | -10.9 | -1.8 | -34.3 | -29.1 |
| just_fifth-0ms | 256 | 0 | 60.3 | 70.7 | 58.4 | 57.6 |
| just_fifth-0ms | 256 | 1 | 60.0 | 70.7 | 58.4 | 57.6 |
| octave-0ms | 1024 | 0 | -5.6 | -1.8 | -34.3 | -29.1 |
| just_fifth-0ms | 1024 | 0 | 60.7 | 70.7 | 58.4 | 57.6 |

<details class="code" markdown="1"><summary>Code</summary>

```python
one_fixed = {
    r["stimulus"]: r["log_evidence"] for r in annealing_fixed if r["hypothesis"] in ("one@200", "one@100")
}
rows = [
    "| Stimulus | Particles | Seed | Annealing | B04 Laplace | B04 importance | B04 variational |",
    "|---|---|---|---|---|---|---|",
]
for r in annealing_fixed:
    if r["hypothesis"] != "two":
        continue
    one = one_note[r["stimulus"]]
    two_b04, one_b04 = b04_by_hypothesis[(r["stimulus"], "two")], b04_by_hypothesis[(r["stimulus"], one)]
    rows.append(
        f"| {r['stimulus']} | {r['particles']} | {r['seed']} | {r['log_evidence'] - one_fixed[r['stimulus']]:.1f} "
        + "".join(
            f"| {two_b04[estimate] - one_b04[estimate]:.1f} "
            for estimate in ("laplace", "importance", "vi_importance")
        )
        + "|"
    )
display(Markdown("\n".join(rows)))
```

</details>

**What this means.** On the just fifth, B05 now has a checked estimate:
two notes over one by +60.0 to +60.7 nats. B04's importance estimate
(+58.4) is within 3 nats of it, which X6 counts as a confirmation. B04's
variational estimate (+57.6) is 2.4 to 3.1 nats below it, at the edge of
the 3-nat rule. Laplace (+70.7) is about 10 nats too generous to two notes,
because its two-note value is 10 to 11 nats above the annealed one. That
is the sign expected from the shared-harmonic ridge, which Laplace sees only
at the mode. On the octave, every estimate still says one note (annealed
log odds -12.5 and -10.9 with 256 particles, -5.6 with 1024), but the size
of the margin is not measured, so the first run's statements about how far
B04's octave estimates are off are withdrawn. Making the octave's two-note
value pass would take more particles or more moves per step; that is a
choice for later, not part of this run.

<a id="c01"></a>

## C01. Gaussian-process σ and ℓ inferred

| Record | |
| --- | --- |
| Status | Done 2026-10-11 |
| Code | `--infer-kernel`, milestone (c) step 3, PR [#34](https://github.com/choyun1/sonore-infer/pull/34) (`53dcba2`) |
| Design | [milestone (c)](../docs/design/milestone-c.md), decision C3 |

**Question.** The paper infers each Gaussian process's σ (how far a
source's f0 and level wander) and ℓ (over what time scale) per sound
(Table A.2); B01 to B04 fix them at the table's medians. Does inferring
them change the octave, or 100 Hz harmonic 1's threshold in the mistuned
harmonic (25% against about 45% for the paper's model)?

**Setup.** B02's octave at its 8 asynchronies (one@200 against two notes),
and [A07](mistuned-harmonic.md#a07)'s model for 100 Hz harmonic 1 at the
paper's 7 mistunings, with each Gaussian process's σ and ℓ added as latents
with the paper's priors. The evidence is variational, with 2000 steps, on
one seed.
The structure prior counts the n! labelings (milestone (c) step 1), which
adds 0.69 to two sources' log odds against A07 and B02.

![C01: the model, with its differences from the default marked](plots/models/C01.svg)

**Result.** The octave is in the table [above](#two-notes-at-every-step).
The mistuned harmonic (log odds of two sources over one, variational
importance estimate, `data/C01/`):

| Mistuning (%) | 0 | 5 | 10 | 20 | 30 | 40 | 50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Kernel fixed (A07) | −21.7 | −12.1 | −13.9 | −12.8 | 9.9 | 19.6 | 24.5 |
| Kernel inferred | −18.6 | −13.7 | −18.7 | −5.3 | 11.6 | 24.6 | 27.3 |

- The mistuned harmonic's threshold stays at 25% by Eqn 2 with every
  estimate, and 30% by [BASS's rule](README.md#bass-rule), the same as
  with the kernel fixed (`data/C01/thresholds.txt`).
- The octave stays one note at every asynchrony. With the kernel inferred
  it leans further toward one note at 0 to 40 ms, by 5 to 12, and is about
  the same from 80 ms on. Seed SDs at the octave are 1.1 to 4.6 (B04), so
  the shift at 0 to 40 ms is likely real but small next to the margins.

**How to reproduce the run.**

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

**Open questions.** One seed; one@200 was the only one-note start fitted for the
octave (it was the best start at every asynchrony with the kernel fixed).
Two-source octave fits have floored Hessian eigenvalues at several
asynchronies, so the Laplace-based importance estimates there are
useless; the variational estimates agree with the ELBO within 11.

<a id="listen"></a>

## Sounds of the stimuli and fits

Sounds and cochleagrams as set out in
[docs/design/listening-samples.md](../docs/design/listening-samples.md)
(decisions V1 to V9). Each cochleagram is the model's own time-frequency
picture of the sound (BASS's FFT cochleagram: 64 channels from 20 to
9423 Hz, 25 ms windows every 10 ms), the representation the likelihood
compares, colored from dark purple at the 20 dB floor (invisible to the
model) to yellow at 80 dB, the same on every picture. Every sound is a
16-bit FLAC file (lossless) at 20 kHz, at one fixed gain for all files, so
loudness differences are the model's level differences. On the project
website each link has a player.

- **Best fit**: the scene at the posterior mode, rendered; with each source
  alone where there are several.
- **Posterior draws**: two of the variational evidence's 256 importance
  draws, picked with probability proportional to their weights. The
  weights' effective sample size (1 / Σ w², how many equally weighted draws
  they are worth) was 1.8 to 7.5 in B04, so the two picks are sometimes the
  same draw; then only one is listed.
- **Prior draws**: scenes from the prior of each hypothesis, not
  conditioned on any stimulus.

### B04 (the default run): octave and just fifth

Three stimuli: the octave with both notes together and with the upper note
240 ms late, where the model favors one note at every asynchrony, and the
just fifth with both together, where it favors two. Of B02's three
one-note starts only the one that wins is fitted (200 Hz for the octave,
100 Hz for the fifth, whose components are all harmonics of 100 Hz). Each
is fitted exactly as in B02 and B04's seed 0 (`compare_two_notes.py
--variational-steps 2000 --seed 0`). The refits' log odds against B04's
ten-seed means (variational importance estimate plus structure prior):
octave 0 ms, two notes −28.6 against −32.1 ± 4.6; octave 240 ms, −18.9
against −20.9 ± 1.9; fifth 0 ms, two notes 66.2 against 69.3 ± 2.3, and
note plus whistles 21.0 against 14.4 ± 1.6. The last is 4 SD above the mean
because this run's variational estimate for one note on the fifth is 9.8
below B02's seed-0 value for the same fit (−10075.7 against −10065.9), while
its Laplace estimate is within 0.9; the two runs differ only in machine, and
the variational estimate rests on an effective sample size of 3.4. The
sounds are those of the same fitted modes either way (all numbers in the
manifests in [`sounds/B04/`](sounds/B04/)).

#### Octave, both notes together (0 ms)

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, octave 0 ms | ![octave-0-stimulus](sounds/B04/octave-0-stimulus.svg) | [octave-0-stimulus.flac](sounds/B04/octave-0-stimulus.flac) |
| Best fit, one note (start at 200 Hz) | ![octave-0-one200-fit](sounds/B04/octave-0-one200-fit.svg) | [octave-0-one200-fit.flac](sounds/B04/octave-0-one200-fit.flac) |
| Posterior draw 1, one note (start at 200 Hz) | ![octave-0-one200-posterior-0](sounds/B04/octave-0-one200-posterior-0.svg) | [octave-0-one200-posterior-0.flac](sounds/B04/octave-0-one200-posterior-0.flac) |
| Best fit, two notes | ![octave-0-two-fit](sounds/B04/octave-0-two-fit.svg) | [octave-0-two-fit.flac](sounds/B04/octave-0-two-fit.flac) |
| Best fit, two notes: the lower note (h0) alone | ![octave-0-two-fit-h0](sounds/B04/octave-0-two-fit-h0.svg) | [octave-0-two-fit-h0.flac](sounds/B04/octave-0-two-fit-h0.flac) |
| Best fit, two notes: the upper note (h1) alone | ![octave-0-two-fit-h1](sounds/B04/octave-0-two-fit-h1.svg) | [octave-0-two-fit-h1.flac](sounds/B04/octave-0-two-fit-h1.flac) |
| Posterior draw 1, two notes | ![octave-0-two-posterior-0](sounds/B04/octave-0-two-posterior-0.svg) | [octave-0-two-posterior-0.flac](sounds/B04/octave-0-two-posterior-0.flac) |

#### Octave, upper note 240 ms late

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, octave 240 ms | ![octave-240-stimulus](sounds/B04/octave-240-stimulus.svg) | [octave-240-stimulus.flac](sounds/B04/octave-240-stimulus.flac) |
| Best fit, one note (start at 200 Hz) | ![octave-240-one200-fit](sounds/B04/octave-240-one200-fit.svg) | [octave-240-one200-fit.flac](sounds/B04/octave-240-one200-fit.flac) |
| Posterior draw 1, one note (start at 200 Hz) | ![octave-240-one200-posterior-0](sounds/B04/octave-240-one200-posterior-0.svg) | [octave-240-one200-posterior-0.flac](sounds/B04/octave-240-one200-posterior-0.flac) |
| Posterior draw 2, one note (start at 200 Hz) | ![octave-240-one200-posterior-1](sounds/B04/octave-240-one200-posterior-1.svg) | [octave-240-one200-posterior-1.flac](sounds/B04/octave-240-one200-posterior-1.flac) |
| Best fit, two notes | ![octave-240-two-fit](sounds/B04/octave-240-two-fit.svg) | [octave-240-two-fit.flac](sounds/B04/octave-240-two-fit.flac) |
| Best fit, two notes: the lower note (h0) alone | ![octave-240-two-fit-h0](sounds/B04/octave-240-two-fit-h0.svg) | [octave-240-two-fit-h0.flac](sounds/B04/octave-240-two-fit-h0.flac) |
| Best fit, two notes: the upper note (h1) alone | ![octave-240-two-fit-h1](sounds/B04/octave-240-two-fit-h1.svg) | [octave-240-two-fit-h1.flac](sounds/B04/octave-240-two-fit-h1.flac) |
| Posterior draw 1, two notes | ![octave-240-two-posterior-0](sounds/B04/octave-240-two-posterior-0.svg) | [octave-240-two-posterior-0.flac](sounds/B04/octave-240-two-posterior-0.flac) |

#### Just fifth, both notes together (0 ms)

The note plus whistles hypothesis puts a whistle (a frequency-modulated
sinusoid) at each upper-note component that is not a harmonic of 200 Hz:
300, 900, 1500 and 2100 Hz.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, just_fifth 0 ms | ![fifth-0-stimulus](sounds/B04/fifth-0-stimulus.svg) | [fifth-0-stimulus.flac](sounds/B04/fifth-0-stimulus.flac) |
| Best fit, one note (start at 100 Hz) | ![fifth-0-one100-fit](sounds/B04/fifth-0-one100-fit.svg) | [fifth-0-one100-fit.flac](sounds/B04/fifth-0-one100-fit.flac) |
| Posterior draw 1, one note (start at 100 Hz) | ![fifth-0-one100-posterior-0](sounds/B04/fifth-0-one100-posterior-0.svg) | [fifth-0-one100-posterior-0.flac](sounds/B04/fifth-0-one100-posterior-0.flac) |
| Posterior draw 2, one note (start at 100 Hz) | ![fifth-0-one100-posterior-1](sounds/B04/fifth-0-one100-posterior-1.svg) | [fifth-0-one100-posterior-1.flac](sounds/B04/fifth-0-one100-posterior-1.flac) |
| Best fit, two notes | ![fifth-0-two-fit](sounds/B04/fifth-0-two-fit.svg) | [fifth-0-two-fit.flac](sounds/B04/fifth-0-two-fit.flac) |
| Best fit, two notes: the lower note (h0) alone | ![fifth-0-two-fit-h0](sounds/B04/fifth-0-two-fit-h0.svg) | [fifth-0-two-fit-h0.flac](sounds/B04/fifth-0-two-fit-h0.flac) |
| Best fit, two notes: the upper note (h1) alone | ![fifth-0-two-fit-h1](sounds/B04/fifth-0-two-fit-h1.svg) | [fifth-0-two-fit-h1.flac](sounds/B04/fifth-0-two-fit-h1.flac) |
| Posterior draw 1, two notes | ![fifth-0-two-posterior-0](sounds/B04/fifth-0-two-posterior-0.svg) | [fifth-0-two-posterior-0.flac](sounds/B04/fifth-0-two-posterior-0.flac) |
| Posterior draw 2, two notes | ![fifth-0-two-posterior-1](sounds/B04/fifth-0-two-posterior-1.svg) | [fifth-0-two-posterior-1.flac](sounds/B04/fifth-0-two-posterior-1.flac) |
| Best fit, note plus whistles | ![fifth-0-whistles-fit](sounds/B04/fifth-0-whistles-fit.svg) | [fifth-0-whistles-fit.flac](sounds/B04/fifth-0-whistles-fit.flac) |
| Best fit, note plus whistles: the 200 Hz note (h0) alone | ![fifth-0-whistles-fit-h0](sounds/B04/fifth-0-whistles-fit-h0.svg) | [fifth-0-whistles-fit-h0.flac](sounds/B04/fifth-0-whistles-fit-h0.flac) |
| Best fit, note plus whistles: whistle w0 alone | ![fifth-0-whistles-fit-w0](sounds/B04/fifth-0-whistles-fit-w0.svg) | [fifth-0-whistles-fit-w0.flac](sounds/B04/fifth-0-whistles-fit-w0.flac) |
| Best fit, note plus whistles: whistle w1 alone | ![fifth-0-whistles-fit-w1](sounds/B04/fifth-0-whistles-fit-w1.svg) | [fifth-0-whistles-fit-w1.flac](sounds/B04/fifth-0-whistles-fit-w1.flac) |
| Best fit, note plus whistles: whistle w2 alone | ![fifth-0-whistles-fit-w2](sounds/B04/fifth-0-whistles-fit-w2.svg) | [fifth-0-whistles-fit-w2.flac](sounds/B04/fifth-0-whistles-fit-w2.flac) |
| Best fit, note plus whistles: whistle w3 alone | ![fifth-0-whistles-fit-w3](sounds/B04/fifth-0-whistles-fit-w3.svg) | [fifth-0-whistles-fit-w3.flac](sounds/B04/fifth-0-whistles-fit-w3.flac) |
| Posterior draw 1, note plus whistles | ![fifth-0-whistles-posterior-0](sounds/B04/fifth-0-whistles-posterior-0.svg) | [fifth-0-whistles-posterior-0.flac](sounds/B04/fifth-0-whistles-posterior-0.flac) |
| Posterior draw 2, note plus whistles | ![fifth-0-whistles-posterior-1](sounds/B04/fifth-0-whistles-posterior-1.svg) | [fifth-0-whistles-posterior-1.flac](sounds/B04/fifth-0-whistles-posterior-1.flac) |

### The octave with the likelihood SD at 5 dB (B03)

The same two octave stimuli, one note (started at 200 Hz) and two notes,
fitted as in B03 (`--sigma 5`, seed 0). The refit reproduces
`data/B03/octave_0.txt` and `octave_0.24.txt`: log odds of two notes over
one, Laplace 22.8 and 36.8 against 22.2 and 35.2, and variational −63.9 and
−8.6 against −65.0 and −8.2. The two estimates disagree in sign here: the
Laplace estimate favors two notes and the variational estimate one, so the
sounds show the fitted modes of both hypotheses rather than a single
answer.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, octave, upper note 0 ms late | ![octave-0-stimulus](sounds/B03/octave-0-stimulus.svg) | [octave-0-stimulus.flac](sounds/B03/octave-0-stimulus.flac) |
| Best fit, one note (started at 200 Hz) | ![octave-0-one200-fit](sounds/B03/octave-0-one200-fit.svg) | [octave-0-one200-fit.flac](sounds/B03/octave-0-one200-fit.flac) |
| Best fit, two notes | ![octave-0-two-fit](sounds/B03/octave-0-two-fit.svg) | [octave-0-two-fit.flac](sounds/B03/octave-0-two-fit.flac) |
| Best fit, two notes: the lower note (h0) alone | ![octave-0-two-fit-h0](sounds/B03/octave-0-two-fit-h0.svg) | [octave-0-two-fit-h0.flac](sounds/B03/octave-0-two-fit-h0.flac) |
| Best fit, two notes: the upper note (h1) alone | ![octave-0-two-fit-h1](sounds/B03/octave-0-two-fit-h1.svg) | [octave-0-two-fit-h1.flac](sounds/B03/octave-0-two-fit-h1.flac) |
| Stimulus, octave, upper note 240 ms late | ![octave-240-stimulus](sounds/B03/octave-240-stimulus.svg) | [octave-240-stimulus.flac](sounds/B03/octave-240-stimulus.flac) |
| Best fit, one note (started at 200 Hz) | ![octave-240-one200-fit](sounds/B03/octave-240-one200-fit.svg) | [octave-240-one200-fit.flac](sounds/B03/octave-240-one200-fit.flac) |
| Best fit, two notes | ![octave-240-two-fit](sounds/B03/octave-240-two-fit.svg) | [octave-240-two-fit.flac](sounds/B03/octave-240-two-fit.flac) |
| Best fit, two notes: the lower note (h0) alone | ![octave-240-two-fit-h0](sounds/B03/octave-240-two-fit-h0.svg) | [octave-240-two-fit-h0.flac](sounds/B03/octave-240-two-fit-h0.flac) |
| Best fit, two notes: the upper note (h1) alone | ![octave-240-two-fit-h1](sounds/B03/octave-240-two-fit-h1.svg) | [octave-240-two-fit-h1.flac](sounds/B03/octave-240-two-fit-h1.flac) |

### The octave with the Gaussian-process settings inferred (C01)

The same two octave stimuli, fitted as in C01 (`--infer-kernel`, seed 0).
At 0 ms the refit's variational log odds are −44.5 against C01's −44.2. At
240 ms the variational estimate is −30.2 against −23.5, the same sign, but
this run's two-note fit ended at a point whose Laplace estimate is not
valid (+64.0, with a failed importance estimate), as at several of C01's
own points. The variational estimate favors one note in both runs.

| Sound | Cochleagram | Listen |
| --- | --- | --- |
| Stimulus, octave, upper note 0 ms late | ![octave-0-stimulus](sounds/C01/octave-0-stimulus.svg) | [octave-0-stimulus.flac](sounds/C01/octave-0-stimulus.flac) |
| Best fit, one note | ![octave-0-one200-fit](sounds/C01/octave-0-one200-fit.svg) | [octave-0-one200-fit.flac](sounds/C01/octave-0-one200-fit.flac) |
| Best fit, two notes | ![octave-0-two-fit](sounds/C01/octave-0-two-fit.svg) | [octave-0-two-fit.flac](sounds/C01/octave-0-two-fit.flac) |
| Best fit, two notes: the lower note (h0) alone | ![octave-0-two-fit-h0](sounds/C01/octave-0-two-fit-h0.svg) | [octave-0-two-fit-h0.flac](sounds/C01/octave-0-two-fit-h0.flac) |
| Best fit, two notes: the upper note (h1) alone | ![octave-0-two-fit-h1](sounds/C01/octave-0-two-fit-h1.svg) | [octave-0-two-fit-h1.flac](sounds/C01/octave-0-two-fit-h1.flac) |
| Stimulus, octave, upper note 240 ms late | ![octave-240-stimulus](sounds/C01/octave-240-stimulus.svg) | [octave-240-stimulus.flac](sounds/C01/octave-240-stimulus.flac) |
| Best fit, one note | ![octave-240-one200-fit](sounds/C01/octave-240-one200-fit.svg) | [octave-240-one200-fit.flac](sounds/C01/octave-240-one200-fit.flac) |
| Best fit, two notes | ![octave-240-two-fit](sounds/C01/octave-240-two-fit.svg) | [octave-240-two-fit.flac](sounds/C01/octave-240-two-fit.flac) |
| Best fit, two notes: the lower note (h0) alone | ![octave-240-two-fit-h0](sounds/C01/octave-240-two-fit-h0.svg) | [octave-240-two-fit-h0.flac](sounds/C01/octave-240-two-fit-h0.flac) |
| Best fit, two notes: the upper note (h1) alone | ![octave-240-two-fit-h1](sounds/C01/octave-240-two-fit-h1.svg) | [octave-240-two-fit-h1.flac](sounds/C01/octave-240-two-fit-h1.flac) |

### Prior draws

Twelve scenes drawn from the prior of each hypothesis, in the stimulus's
0.5 s window, seeds 0 to 11, not chosen. Seed 9 could not be rendered in any
hypothesis (its f0 puts the top harmonic above the 10 kHz Nyquist
frequency, where the harmonic spectrum's prior is undefined). Seed 2 was
turned down 45.7 dB to fit full scale (its harmonic source's level is
drawn at 115 dB), and seed 0 of note plus whistles 12.5 dB (its fourth
whistle's level is drawn at 111 dB). The same seed draws the same first
harmonic source in every hypothesis. B01 to B03 have the same priors; C01
also draws each Gaussian process's σ and ℓ.

One note (12 harmonics, as the 200 Hz start):

![prior draws, one note](sounds/B04/prior-one-sheet.svg)

Two notes:

![prior draws, two notes](sounds/B04/prior-two-sheet.svg)

Note plus four whistles:

![prior draws, note plus whistles](sounds/B04/prior-whistles-sheet.svg)

| Prior draw | One note | Two notes | Note plus whistles |
| --- | --- | --- | --- |
| Seed 0 | [prior-one-0.flac](sounds/B04/prior-one-0.flac) | [prior-two-0.flac](sounds/B04/prior-two-0.flac) | [prior-whistles-0.flac](sounds/B04/prior-whistles-0.flac) (turned down 12.5 dB) |
| Seed 1 | [prior-one-1.flac](sounds/B04/prior-one-1.flac) | [prior-two-1.flac](sounds/B04/prior-two-1.flac) | [prior-whistles-1.flac](sounds/B04/prior-whistles-1.flac) |
| Seed 2 (turned down 45.7 dB) | [prior-one-2.flac](sounds/B04/prior-one-2.flac) | [prior-two-2.flac](sounds/B04/prior-two-2.flac) | [prior-whistles-2.flac](sounds/B04/prior-whistles-2.flac) |

### How the sounds were made

`tools/samples/two_notes_samples.py` (`--priors`, then one process per
stimulus, `--stimulus octave-0`, `octave-240`, `fifth-0`; 6 to 14 min per
hypothesis on one thread of a cloud machine), with `--sigma 5 --out
results/sounds/B03` for B03 and `--infer-kernel --out results/sounds/C01`
for C01. The scripts write more files than this page uses; only the files
linked here are kept in `sounds/`, with each folder's manifests.

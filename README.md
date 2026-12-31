# sonore-infer

[![tests](https://github.com/choyun1/sonore-infer/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/choyun1/sonore-infer/actions/workflows/tests.yml) [![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Inferring what is in an auditory scene by inverting a generative model of
sound (analysis by synthesis), building on Cusimano, Hewitt & McDermott (2024),
*Listening with generative models*, Cognition 253, 105874, and using
[sonore](https://github.com/choyun1/sonore) as the NumPy reference that its
renderers are tested against.

The aim is a model of auditory perception, tested on humans and other
species: one that reproduces listening experiments, including listeners'
errors. It is research code at a pre-alpha stage.
This project is developed with AI assistance (Claude).
[docs/overview.md](docs/overview.md) describes the project in a page.

## Install and test

    pip install -e ".[dev]"     # numpy, scipy, torch, plus sonore, pyro, pytest, ruff, mypy
    ruff check .
    ruff format --check .
    mypy
    python -m pytest -q

`pip install -e .` alone gives the differentiable core (numpy, scipy, and torch). The
`stimuli` extra adds sonore, which makes the stimuli and serves as the test
oracle; the core never imports it (`tests/test_layers.py` checks this). CI
runs the tests on Linux with Python 3.11 and 3.14, and on Windows with Python
3.14, where it leaves out the tests marked slow. A pull request that changes
only Markdown, other than `docs/methods.md`, skips the tests, the recipe
checks, and the notebooks (`tools/ci_changes.py`).

For a run whose results go on a results page, install the exact versions in
`uv.lock` instead (design [model-library](docs/design/model-library.md) K6),
resolved for Linux and Windows:

    uv sync --frozen --extra dev

Every experiment tool prints a `# run:` line before its results (the command,
git commit, package versions, lock file, processor, and threads) and a `# end:`
line after them (`src/sonore_infer/provenance.py`, decision K5 of model-library.md).

Each of the nine reference tests is a recipe (A08, B04, C02, O01, O03, P01,
P12, N03; O01 holds two tests), run, checked, and analyzed by its ID
(`src/sonore_infer/recipes/`, decisions K1, K7, and K8 of model-library.md). `analyze` prints the
page's table and the reference test's pass or miss. Recipe U01, the tone-in-noise test of the
noise source (docs/design/noise-source.md), is run the same way but is not one of the nine:

    python -m sonore_infer list
    python -m sonore_infer run B04 --out runs/B04 --jobs 6
    python -m sonore_infer verify B04 --quick
    python -m sonore_infer analyze B04 --out runs/B04

## Directions of the work

The work runs in seven directions, each with its own design documents in
`docs/design/`: reproducing the paper's model (BASS) and testing it on new
stimuli (milestones (a) and (b)); our own scene grammar (milestone (c));
online inference; relative pitch from Shepard tones; inferring a source
together with its room; timing in the likelihood (a correlogram term);
and other species, starting with starlings hearing ABA sequences. Five
further documents cut across them: how the model is tested and changed,
priors measured from natural sound, sounds on the results pages,
experiments as recipes, and a check of the evidence estimates with an MCMC
sampler.
[docs/README.md](docs/README.md) lists the documents by direction.

## Where things are

| Path | What it holds |
|---|---|
| `docs/` | [overview.md](docs/overview.md): the project in a page; [methods.md](docs/methods.md): the models and inference, defined mathematically. |
| `docs/design/` | Design documents: each lists numbered decisions, the options, and what Cho accepted. Start with [docs/README.md](docs/README.md). |
| `src/sonore_infer/` | The package (map below). |
| `src/sonore_infer/stimuli/` | Stimuli made with sonore: from App. C of the paper (mistuned harmonic, asynchronous onsets, ABA bistability, and ABA buildup), milestone (b)'s two notes, Shepard tones, the reset-after-silence sequences of two listening studies, and the starlings' time-shift sequences (Itatani & Klump, 2014). |
| `tests/` | Tests of the package's modules and of some experiment tools, plus `tests/stimuli/` for the stimuli. |
| `tools/` | Standalone scripts: experiment runners and measurements, one folder per direction. Every number in the design documents comes from one of them or is marked as an estimate. Index: [tools/README.md](tools/README.md). |
| `website/` | Builds the project website from this Markdown ([website/README.md](website/README.md)). |
| `notebooks/` | `appendix_c_stimuli.ipynb`: listen to and plot the stimuli. `<page>.py` (so far `two-notes.py`, `mistuned-harmonic.py`, `scene-grammar.py`, `shepard-one-tone.py`, `shepard-pairs.py`, `online.py`, `starlings.py`): the source of a results page, which `tools/pages.py` builds into `results/<page>.md` (each table and figure with its code folded under it) and into `<page>.ipynb` (the same page as a notebook, from the stored full run to a refit on a changed model); CI checks both are current and runs the notebook. |

The package holds two models that share no code beyond the ERB scale
(`erb.py`, sonore's conversions written for torch too). Both use
`provenance.py`, which writes the `# run:` and `# end:` records around
every experiment tool's output: the command, commit, package versions,
and machine (model-library.md, K5).

The first model hears harmonic and whistle sources through a cochleagram.
Milestones (a) to (c), online inference, and relative pitch use it, for the
mistuned harmonic, two notes, ABA streaming, and Shepard tones.

| Module | Role |
|---|---|
| `cochleagram.py` | Differentiable cochleagram (gammatone, and BASS's FFT approximation) and the Gaussian likelihood |
| `hearing.py` | Threshold of hearing and spectral dominance (Terhardt, Stoll & Seewann, 1982), options on the cochleagram and likelihood, off by default |
| `correlogram.py` | Correlogram (rectified autocorrelation or YIN's difference function per channel) as a second likelihood term, an option off by default (design timing-likelihood) |
| `sources.py` | Renderers: harmonic tone, whistle, events with inferred timing, trajectories |
| `model.py` | The `Model` value: every switch of the model in one place, grouped by what it acts on (ear, noise, harmonic, whistle), and the sources and likelihood it builds; `Model.default()` is the default model (design model-library K2) |
| `priors.py` | The paper's priors (App. A, Tables A.1-A.2) |
| `scene.py` | A hypothesis as a list of sources; fitting and evidence for it |
| `detect.py` | Candidate events from the cochleagram: onsets, spectral peaks, harmonic f0s |
| `search.py` | Search over hypotheses in rounds of onsets, with a residual pass and cleanup moves |
| `fit.py` | Posterior mode by Adam |
| `evidence.py` | Marginal likelihood: Laplace, importance sampling, variational |
| `thresholds.py` | Thresholds from posterior probabilities (the paper's Eqn 2) |
| `online.py` | The scene's evidence accumulated window by window, with a fixed lag |
| `modes.py` | Sparse-spectrum starts and scoring of each posterior mode on its own |
| `recipes/` | Experiments as values (`Recipe`), run and verified by `python -m sonore_infer` |

The second model hears a random spectrogram through a room. The source
and room experiments use it (`docs/design/source-reverb.md`).

| Module | Role |
|---|---|
| `spectrotemporal.py` | Prior on the spectrogram (McDermott, Wrobleski & Oxenham, 2011) |
| `room.py` | Expected band energy of a `synth_ir` room, and the RT60 prior |
| `blockpower.py` | Band energy in 10 ms blocks, and its expected value in a room |
| `sourceroom.py` | Posterior over RT60 and the spectrogram's statistics |

## Results

[`results/`](results/README.md) holds the experiments' pages, with the
committed outputs each number comes from, one page per phenomenon: the
[mistuned harmonic](results/mistuned-harmonic.md) (A01 to A08 and T01),
[two notes](results/two-notes.md) (B01 to B04 and C01),
[ABA streaming and search](results/scene-grammar.md) (C02 and C03),
[online inference](results/online.md) (O01 to O03), Shepard tones
([one tone](results/shepard-one-tone.md): P01, P02, P05, P06;
[pairs](results/shepard-pairs.md): P03, P08, P09, P11, P12;
[the options on earlier experiments](results/relative-pitch-options.md):
P07, P10, P13), [starlings](results/starlings.md) (N01, N03), and
[source and room](results/source-room.md) (R01, R02). Nine results with listener
data are the model's
[reference tests](results/README.md#reference-tests), rerun after every
change to the model: today 4 pass and 5 miss. These pages are under review and may change.

## License

The code is released under the MIT license ([LICENSE](LICENSE)).

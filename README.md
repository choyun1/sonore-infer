# sonore-infer

[![tests](https://github.com/choyun1/sonore-infer/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/choyun1/sonore-infer/actions/workflows/tests.yml) [![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

sonore-infer is research code that infers what is in an auditory scene by
inverting a generative model of sound (analysis by synthesis). The aim is a
model of auditory perception, tested on humans and other species, that
reproduces listening experiments, including listeners' errors. It builds on
Cusimano, Hewitt, and McDermott (2024), *Listening with generative models*,
Cognition 253, 105874, and uses [sonore](https://github.com/choyun1/sonore)
to make its stimuli and as the NumPy reference that its renderers are tested
against. The code is at a pre-alpha stage and is developed with AI
assistance (Claude). [docs/overview.md](docs/overview.md) describes the
project in a page.

## Install and test

    pip install -e ".[dev]"
    ruff check .
    ruff format --check .
    mypy
    python -m pytest -q

A run whose results go on a results page installs the exact versions in
`uv.lock` instead, with `uv sync --frozen --extra dev`. Each experiment is a
recipe that is run, checked, and analyzed by its ID, and `analyze` prints
the results page's table:

    python -m sonore_infer list
    python -m sonore_infer run B04 --out runs/B04 --jobs 6
    python -m sonore_infer verify B04 --quick
    python -m sonore_infer analyze B04 --out runs/B04

[docs/README.md](docs/README.md#running-and-recording-experiments)
describes the install options, the record each run prints, and what CI
runs.

## Where things are

The work runs in seven directions: the paper's model (BASS) and new tests
of it, a scene grammar of our own, online inference, relative pitch from
Shepard tones, a source together with its room, timing in the likelihood,
and other species. Six further design documents cut across them, the noise
source (the paper's third kind of source) among them.

| Path | What it holds |
|---|---|
| `docs/` | [overview.md](docs/overview.md), the project in a page, and [methods.md](docs/methods.md), the models and inference defined mathematically. |
| `docs/design/` | Design documents, each with numbered decisions, the options, and what Cho accepted. [docs/README.md](docs/README.md) lists them by direction. |
| `src/sonore_infer/` | The package (map below). |
| `src/sonore_infer/stimuli/` | The experiments' stimuli, made with sonore. |
| `tests/` | Tests of the package and of some experiment tools. |
| `tools/` | Standalone scripts that run experiments and make measurements, one folder per direction ([tools/README.md](tools/README.md)). |
| `notebooks/` | The source of each results page, which `tools/pages.py` builds into the page and into a notebook. |
| `results/` | The results pages and the outputs their numbers come from. |
| `website/` | Builds the project website from this Markdown ([website/README.md](website/README.md)). |

The package holds two models that share only the ERB scale. The first
hears harmonic, whistle, and noise sources through a cochleagram, and most
experiments use it.

| Module | Role |
|---|---|
| `erb.py` | The ERB scale, sonore's conversions written for torch too |
| `cochleagram.py` | Differentiable cochleagram (gammatone, and BASS's FFT approximation) and the Gaussian likelihood |
| `hearing.py` | Threshold of hearing and spectral dominance, options off by default |
| `correlogram.py` | Correlogram as a second likelihood term, an option off by default |
| `sources.py` | Renderers of harmonic tones, whistles, events with inferred timing, and trajectories |
| `noise.py` | A noise source's waveform from one fixed noise sample, as the paper renders it (an option) |
| `expected_noise.py` | The expected cochleagram of noise sources and its variance, which is how noise enters the likelihood by default |
| `model.py` | The `Model` value, which holds every switch of the model; `Model.default()` is the default model |
| `priors.py` | The paper's priors (App. A, Tables A.1-A.2) |
| `scene.py` | A hypothesis as a list of sources, and fitting it and computing its evidence |
| `detect.py` | Candidate events from the cochleagram: onsets, spectral peaks, and harmonic f0s |
| `search.py` | Search over hypotheses in rounds of onsets |
| `fit.py` | Posterior mode by Adam |
| `evidence.py` | Marginal likelihood by Laplace, importance sampling, or variational inference |
| `structured_hessian.py` | The Laplace Hessian of a whistle scene built from its structure, for long sounds where building it row by row is too slow |
| `mcmc.py` | A check of the evidence estimates by MCMC (NUTS with bridge sampling, and a product-space sampler) |
| `thresholds.py` | Thresholds from posterior probabilities (the paper's Eqn 2) |
| `online.py` | The scene's evidence accumulated window by window, with a fixed lag |
| `modes.py` | Sparse-spectrum starts, and scoring of each posterior mode on its own |
| `recipes/` | Experiments as values (`Recipe`), run by `python -m sonore_infer` |
| `tolerances.py` | How far a recipe's numbers may move between machines, used by `verify` |
| `provenance.py` | The record of command, commit, package versions, and machine printed around every run |

The second model hears a random spectrogram through a room, and the source
and room experiments use it ([source-reverb.md](docs/design/source-reverb.md)).

| Module | Role |
|---|---|
| `spectrotemporal.py` | Prior on the spectrogram (McDermott, Wrobleski, and Oxenham, 2011) |
| `room.py` | Expected band energy of a `synth_ir` room, and the RT60 prior |
| `blockpower.py` | Band energy in 10 ms blocks, and its expected value in a room |
| `sourceroom.py` | Posterior over RT60 and the spectrogram's statistics |

## Results

[`results/`](results/README.md) holds one page per phenomenon, and its index
lists every experiment. Nine results with listener data are the model's
[reference tests](results/README.md#reference-tests), rerun after every
change to the model; today 4 pass and 5 miss. These pages are under review
and may change.

## License

The code is released under the MIT license ([LICENSE](LICENSE)).

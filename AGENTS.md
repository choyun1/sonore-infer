# Notes for coding agents

sonore-infer infers what is in an auditory scene by inverting a generative
model of sound, building on Cusimano, Hewitt & McDermott (2024). It is
research code, developed with AI assistance; Cho reviews and merges every
pull request. This file is for AI coding tools; people should start with
the README.

## Read first

- [README.md](README.md): install, tests, recipes and where things are.
- [docs/README.md](docs/README.md): how design documents are written, the
  writing rule every document follows ("every claim says what it means"),
  and how decision numbers and experiment IDs are named.
- [docs/design/model-testing.md](docs/design/model-testing.md): what "the
  model" is and the reference tests every change to it is checked on.
- [tools/README.md](tools/README.md): one folder of scripts per direction.

## Commands

```bash
pip install -e ".[dev]"            # CI adds --extra-index-url https://download.pytorch.org/whl/cpu
ruff check .
ruff format --check .
mypy
python -m pytest -q                # use python -m: it finds the installed packages
python -m sonore_infer verify <ID> --quick
```

For a run whose results go on a results page, install from the lock file
(`uv sync --frozen --extra dev`), as the README says.

## Rules not written down elsewhere

- **Design document first,** with numbered decisions, and Cho's answer
  before code.
- **Reasons in words; a decision's label is only a pointer** (the same
  rule as sonore's philosophy.md, "Code", and docs/README.md). Code, docstrings and tests
  state the reason for a design choice in plain words, so they read
  without the design documents. The decision's label may follow the
  reason, with its document named: "(source-reverb.md, R3)". Many existing comments
  cite a bare label; rewrite one when its file is next edited.
- **Listen before running.** An experiment's stimuli are made with
  `tools/samples/preview_stimulus.py` and Cho listens to them before the
  experiment runs (docs/design/listening-samples.md, V9).
- **sonore is pinned exactly** (`sonore==` in `pyproject.toml`) so stimuli
  cannot change under a result. Upgrading it is a change of its own, with
  a check that no stimulus moves; the core never imports sonore.
- **Results are under review.** The results pages were written with AI
  assistance and Cho has not yet audited them. Do not present a result as
  more than its page measured, and do not claim anyone read the code line
  by line.
- **Writing:** American spelling, and readable variable names (names from
  the paper or from BASS's code may stay as they are, so the two can be
  compared).
- **Commits** are authored as Adrian Cho, with a `Co-Authored-By` trailer
  for the AI assistant.

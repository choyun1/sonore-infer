"""Reading a recipe's job outputs back: the numbers each job wrote, and the analysis of a stored
run, for the command line and for a notebook alike."""

from __future__ import annotations

import json
from pathlib import Path

from sonore_infer import provenance
from sonore_infer.recipes import VALUES_PREFIX, Analysis, Recipe

ROOT = Path(__file__).resolve().parents[3]
TEXT = {"encoding": "utf-8", "errors": "replace"}


def finished(path: Path) -> bool:
    """Whether ``path`` holds a whole job's output (it ends with its ``# end:`` record)."""
    if not path.exists():
        return False
    lines = path.read_text(**TEXT).splitlines()
    return bool(lines) and lines[-1].startswith(provenance.END_PREFIX)


def read_values(text: str) -> dict[str, float | int] | None:
    """The ``# values:`` line of a job's output, or None if it has none."""
    for line in text.splitlines():
        if line.startswith(VALUES_PREFIX):
            values: dict[str, float | int] = json.loads(line[len(VALUES_PREFIX) :])
            return values
    return None


def read_outputs(recipe: Recipe, folder: Path) -> dict[str, dict[str, float | int]]:
    """The ``# values:`` numbers of every finished job of ``recipe`` in ``folder``, by job name."""
    found = {}
    for job in recipe.jobs():
        path = folder / f"{job.name}.txt"
        if finished(path) and (values := read_values(path.read_text(**TEXT))) is not None:
            found[job.name] = values
    return found


def stored_outputs(recipe: Recipe, run: str = "full") -> dict[str, dict[str, float | int]]:
    """The numbers of ``recipe``'s run stored in ``results/data/<id>/<run>`` (``full`` or
    ``quick``; for ``quick``, pass ``recipe.quick()``), by job name."""
    return read_outputs(recipe, ROOT / "results" / "data" / recipe.id / run)


def stored(recipe: Recipe, run: str = "full") -> Analysis:
    """The analysis of ``recipe``'s run stored in ``results/data/<id>/<run>`` (see
    :func:`stored_outputs`)."""
    if recipe.analyze is None:
        raise ValueError(f"{recipe.id} has no analysis")
    return recipe.analyze(recipe, stored_outputs(recipe, run))


def markdown(analysis: Analysis) -> str:
    """An analysis as Markdown: its table, its notes, then one line per reference-test verdict."""
    return "\n\n".join([analysis.table, *analysis.notes, *(verdict.line() for verdict in analysis.verdicts)])

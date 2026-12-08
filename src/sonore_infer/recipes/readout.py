"""Shared pieces of the recipes' analyses (design model-library K1, model-testing G2).

An analysis reads the ``# values:`` numbers of a recipe's finished jobs
and gives the page's table and the verdict of each reference test the
recipe carries. These helpers are what the analyses share: the log
posterior of a hypothesis as the pages score it, means over seeds,
Spearman's rank correlation and a Markdown table.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

Values = dict[str, float | int]


def log_posterior(values: Values, hypothesis: str) -> float:
    """``hypothesis``'s log posterior as the pages score it: its variational importance estimate
    of the evidence (the ELBO where importance sampling gave no finite value) plus its structure
    prior. Without a variational fit, its Laplace estimate."""
    structure = float(values[f"{hypothesis}.structure"])
    importance = values.get(f"{hypothesis}.vi_importance")
    if importance is not None and math.isfinite(importance):
        return float(importance) + structure
    elbo = values.get(f"{hypothesis}.elbo")
    if elbo is not None:
        return float(elbo) + structure
    return float(values[f"{hypothesis}.laplace"]) + structure


def hypotheses(values: Values) -> list[str]:
    """The hypotheses of one job's values (the names before ``.structure``), in order."""
    suffix = ".structure"
    return [name[: -len(suffix)] for name in values if name.endswith(suffix)]


def mean(numbers: Iterable[float]) -> float:
    found = list(numbers)
    return sum(found) / len(found) if found else math.nan


def log_mean_exp(numbers: Sequence[float]) -> float:
    """The log of the mean of ``exp`` of ``numbers``: pooling equal-weight importance estimates."""
    top = max(numbers)
    return top + math.log(sum(math.exp(x - top) for x in numbers) / len(numbers))


def ranks(numbers: Sequence[float]) -> np.ndarray:
    """Ranks from 1, ties sharing their mean rank."""
    data = np.asarray(numbers, float)
    order = np.argsort(data, kind="stable")
    out = np.empty(len(data))
    out[order] = np.arange(1, len(data) + 1)
    for value in np.unique(data):
        tied = data == value
        out[tied] = out[tied].mean()
    return out


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman's rank correlation of ``a`` and ``b`` (Pearson's correlation of their ranks)."""
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def signed(value: float, digits: int = 1) -> str:
    """``value`` for a table: signed for log odds, "" when not a number."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return f"{value:+.{digits}f}"


def table(header: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    """A Markdown table; short rows are padded with empty cells."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        cells = [str(cell) for cell in row] + [""] * (len(header) - len(row))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)

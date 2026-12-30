"""Shared pieces of the recipes' analyses (design model-library K1, model-testing G2).

An analysis reads the ``# values:`` numbers of a recipe's finished jobs
and gives the page's table and the verdict of each reference test the
recipe carries. These helpers are what the analyses share: the log
posterior of a hypothesis as the pages score it, means over seeds,
Spearman's rank correlation, a Markdown table, and the conclusions that
``verify`` compares across machines (model-library.md, K16).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence

import numpy as np

from sonore_infer.recipes import Conclusion, Verdict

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


# how far, in nats, a margin search looks; a conclusion that no shift up to this changes gets
# this margin (far beyond any tolerance across machines measured, model-library.md §16)
MARGIN_LIMIT = 100.0


def sign(name: str, log_odds: float) -> list[Conclusion]:
    """The sign of a log odds as a conclusion, with its size as the margin (none if it is not a
    finite number, as in a cell the run did not reach)."""
    if not math.isfinite(log_odds):
        return []
    return [Conclusion(name, "+" if log_odds > 0 else "-", abs(log_odds))]


def winner(name: str, scores: dict[str, float]) -> list[Conclusion]:
    """Which of ``scores`` (log posteriors) is largest, with its lead over the next as the margin."""
    finite = {key: value for key, value in scores.items() if math.isfinite(value)}
    if not finite:
        return []
    ranked = sorted(finite.items(), key=lambda item: item[1], reverse=True)
    lead = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else MARGIN_LIMIT
    return [Conclusion(name, ranked[0][0], lead)]


def shift_margin(value_of: Callable[[float], object], limit: float = MARGIN_LIMIT) -> float:
    """The smallest shift ``d`` (either sign, in nats) for which ``value_of(d)`` differs from
    ``value_of(0)``, to within 0.01, or ``limit`` if none up to it does. ``value_of`` recomputes a
    conclusion with the log odds it rests on all moved by ``d``; a uniform move is the one that
    changes a threshold most for its size, since a threshold moves the same way as each of the
    log odds it is computed from."""
    start = value_of(0.0)
    step = 0.25
    best = limit
    for direction in (1.0, -1.0):
        low, d = 0.0, step
        while d <= best:
            if value_of(direction * d) != start:
                high = d
                while high - low > 0.01:
                    middle = (low + high) / 2
                    if value_of(direction * middle) != start:
                        high = middle
                    else:
                        low = middle
                best = min(best, high)
                break
            low, d = d, d + step
    return best


def with_verdicts(
    conclusions: list[Conclusion],
    verdicts: Sequence[Verdict],
    rests_on: Callable[[Conclusion], bool] = lambda conclusion: True,
) -> tuple[Conclusion, ...]:
    """``conclusions`` followed by each verdict as one. A verdict's margin is the smallest of the
    conclusions it rests on (those for which ``rests_on`` is true): if any of them is too close to
    call on another machine, so is the verdict."""
    word = {True: "pass", False: "miss", None: "not judged"}
    out = list(conclusions)
    for verdict in verdicts:
        margin = min((c.margin for c in conclusions if rests_on(c)), default=MARGIN_LIMIT)
        out.append(Conclusion(f"reference test {verdict.test.number}", word[verdict.passed], margin))
    return tuple(out)

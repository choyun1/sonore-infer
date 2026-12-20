"""How far apart are the same recipe jobs run on two machines? (design verify-tolerances.md)

Reads the ``# values:`` lines of two folders of job outputs of one recipe
(for example the PC's full run in ``results/data/A08/full`` and a rerun of
some of its jobs in the cloud) and, for every job found in both, reports:

1. **Each number's difference**, grouped by kind (the part of the name
   after its last dot: ``laplace``, ``vi_importance``, ``log_posterior``
   and so on), as the largest absolute difference and the largest
   relative difference (absolute difference over the larger magnitude).
2. **Each log odds' difference.** In jobs with several hypotheses
   (``<hypothesis>.structure`` names), the log odds of every pair of
   hypotheses, by each evidence estimate (Laplace, importance,
   variational importance, ELBO) plus structure prior, and as the pages
   score it (:func:`sonore_infer.recipes.readout.log_posterior`). Each
   pair is put in one of three groups, because the determinism
   measurement (model-library.md §5) found that the difference between
   machines grows in two places only:

   - ``floored differs``: a Laplace pair where either hypothesis had its
     Hessian eigenvalues raised to the floor a different number of times
     on the two machines;
   - ``ESS < 10``: an importance or variational importance pair (or a
     scored pair resting on one) where either hypothesis's effective
     sample size is under 10 on either machine;
   - ``stable``: every other pair.

   An infinite estimate on either side (importance sampling that gave no
   finite value) is counted, not differenced.
3. **The conclusions**: the recipe's analysis run on the jobs found in
   both folders, and whether its verdicts and the signs of the numbers in
   its table are the same.

    python tools/measurements/cross_machine.py A08 results/data/A08/full runs/A08-cloud
    python tools/measurements/cross_machine.py B04 results/data/B04/quick ci/B04 --quick
"""

from __future__ import annotations

import argparse
import itertools
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

from sonore_infer import recipes
from sonore_infer.recipes import Recipe
from sonore_infer.recipes.outputs import TEXT, read_values
from sonore_infer.recipes.readout import hypotheses, log_posterior

Values = dict[str, float | int]
# the evidence estimates a fit job writes, with the effective sample size each one rests on
# (None: it rests on no sample)
ESTIMATES = {
    "laplace": None,
    "importance": "effective_sample_size",
    "vi_importance": "vi_effective_sample_size",
    "elbo": None,
}
SMALL_SAMPLE = 10.0


def outputs(folder: Path) -> dict[str, Values]:
    """Every job's numbers in ``folder``, by job name, whether or not the recipe lists it."""
    found = {}
    for path in sorted(folder.glob("*.txt")):
        values = read_values(path.read_text(**TEXT))
        if values is not None:
            found[path.stem] = values
    return found


def relative(a: float, b: float) -> float:
    scale = max(abs(a), abs(b))
    return abs(a - b) / scale if scale else 0.0


def number_differences(first: dict[str, Values], second: dict[str, Values]) -> list[str]:
    """One line per kind of number: how many differ, the largest absolute and relative difference."""
    by_kind: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for job in sorted(set(first) & set(second)):
        for name in sorted(set(first[job]) & set(second[job])):
            a, b = float(first[job][name]), float(second[job][name])
            kind = name.rsplit(".", 1)[-1]
            counts[kind][0] += 1
            if a == b or (math.isnan(a) and math.isnan(b)):
                continue
            counts[kind][1] += 1
            if not (math.isfinite(a) and math.isfinite(b)):
                counts[kind][2] += 1
                continue
            by_kind[kind].append((abs(a - b), relative(a, b), f"{job} {name}"))
    lines = []
    for kind in sorted(counts):
        total, differing, infinite = counts[kind]
        found = by_kind[kind]
        if found:
            largest = max(found)
            text = (
                f"largest {largest[0]:.3g} ({largest[2]}), largest relative {max(r for _, r, _ in found):.3g}"
            )
        else:
            text = "none finite"
        lines.append(
            f"{kind}: {differing} of {total} differ"
            + (f" ({infinite} infinite or NaN on one side)" if infinite else "")
            + (f"; {text}" if differing else "")
        )
    return lines


def pair_group(values: tuple[Values, Values], pair: tuple[str, str], estimate: str) -> str:
    """Which group a log odds belongs to on these two machines (see the module's docstring)."""
    if estimate == "laplace":
        counts = [tuple(v.get(f"{h}.floored_eigenvalues") for v in values) for h in pair]
        return "floored differs" if any(a != b for a, b in counts) else "stable"
    sample = ESTIMATES.get(estimate)
    if estimate == "scored":
        sample = "vi_effective_sample_size"
    if sample is None:
        return "stable"
    sizes = [float(v.get(f"{h}.{sample}", math.inf)) for v in values for h in pair]
    return "ESS < 10" if any(not s >= SMALL_SAMPLE for s in sizes) else "stable"


def log_odds_differences(first: dict[str, Values], second: dict[str, Values]) -> list[str]:
    """Per estimate and group: how many pairs, the largest and the median difference, sign flips."""
    found: dict[tuple[str, str], list[tuple[float, str]]] = defaultdict(list)
    flips: dict[tuple[str, str], int] = defaultdict(int)
    infinite: dict[tuple[str, str], int] = defaultdict(int)
    for job in sorted(set(first) & set(second)):
        a_values, b_values = first[job], second[job]
        names = hypotheses(a_values)
        if len(names) < 2:
            continue
        for pair in itertools.combinations(names, 2):
            for estimate in [*ESTIMATES, "scored"]:
                odds = []
                for values in (a_values, b_values):
                    if estimate == "scored":
                        odds.append(log_posterior(values, pair[0]) - log_posterior(values, pair[1]))
                        continue
                    keys = [f"{h}.{estimate}" for h in pair]
                    if not all(k in values for k in keys):
                        break
                    odds.append(
                        float(values[keys[0]])
                        + float(values[f"{pair[0]}.structure"])
                        - float(values[keys[1]])
                        - float(values[f"{pair[1]}.structure"])
                    )
                if len(odds) < 2:
                    continue
                key = (estimate, pair_group((a_values, b_values), pair, estimate))
                if not all(math.isfinite(o) for o in odds):
                    infinite[key] += 1
                    continue
                found[key].append((abs(odds[0] - odds[1]), f"{job} {pair[0]} vs {pair[1]}"))
                if (odds[0] > 0) != (odds[1] > 0):
                    flips[key] += 1
    lines = []
    for key in sorted(set(found) | set(infinite)):
        pairs = sorted(found[key])
        text = f"{key[0]}, {key[1]}: {len(pairs)} pairs"
        if pairs:
            median = pairs[len(pairs) // 2][0]
            text += (
                f", median difference {median:.3g}, largest {pairs[-1][0]:.3g} ({pairs[-1][1]}),"
                f" sign differs in {flips[key]}"
            )
        if infinite[key]:
            text += f"; {infinite[key]} infinite on one side or both"
        lines.append(text)
    return lines


SIGNED = re.compile(r"(?<![\w.])[+−-]\d+(?:\.\d+)?")


def conclusions(recipe: Recipe, first: dict[str, Values], second: dict[str, Values]) -> list[str]:
    """The analysis of the jobs in both folders, on each machine, compared."""
    if recipe.analyze is None:
        return ["no analysis"]
    common = set(first) & set(second)
    analyses = [
        recipe.analyze(recipe, {k: v for k, v in run.items() if k in common}) for run in (first, second)
    ]
    lines = []
    for a, b in zip(analyses[0].verdicts, analyses[1].verdicts, strict=True):
        same = "same" if a.passed == b.passed else "DIFFERENT"
        lines.append(f"test {a.test.number}: {same} ({a.line()} | {b.line()})")
    signs = [[s.replace("−", "-")[0] for s in SIGNED.findall(analysis.table)] for analysis in analyses]
    if len(signs[0]) != len(signs[1]):
        lines.append(f"table: different numbers of signed cells ({len(signs[0])} and {len(signs[1])})")
    else:
        flipped = sum(a != b for a, b in zip(*signs, strict=True))
        lines.append(f"table: {flipped} of {len(signs[0])} signed cells change sign")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recipe")
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--quick", action="store_true", help="the recipe's quick version")
    args = parser.parse_args(argv)
    recipe = recipes.get(args.recipe)
    recipe = recipe.quick() if args.quick else recipe
    first, second = outputs(args.first), outputs(args.second)
    common = sorted(set(first) & set(second))
    print(f"{recipe.id}: {len(common)} jobs in both {args.first} and {args.second}")
    if not common:
        return 1
    for title, lines in (
        ("Numbers, by kind", number_differences(first, second)),
        ("Log odds, by estimate and group", log_odds_differences(first, second)),
        ("Conclusions", conclusions(recipe, first, second)),
    ):
        print(f"\n{title}:")
        print("\n".join("  " + line for line in lines) if lines else "  none")
    return 0


if __name__ == "__main__":
    sys.exit(main())

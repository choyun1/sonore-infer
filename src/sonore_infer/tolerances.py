"""How far a recipe's numbers may move between machines (model-library.md §16, K15 to K19).

The same job gives identical numbers when it is rerun on the machine and
environment that made it, but never across machines: the arithmetic starts
to differ near the 12th significant digit, and two steps of the inference
make that larger (model-library.md §5). The Laplace estimate raises small
eigenvalues of the Hessian to a floor, and when the two machines raise a
different number of them its log odds moves by tens of nats. Importance
estimates that rest on few effective draws move by a few nats.

So ``verify`` judges a rerun on another machine in two ways (tier 1, the
identical numbers on one machine, is in :mod:`sonore_infer.__main__`):

The K labels are decisions of docs/design/model-library.md.

- **Conclusions** (tier 2, K16): every :class:`~sonore_infer.recipes.Conclusion`
  of the recipe's analysis must have the same value, unless its margin
  on either machine is within the scored tolerance below, in which case
  it is too close to call and only listed.
- **Log odds** (tier 3, K17): each job's scored log odds, for every pair of
  its hypotheses (the variational importance estimate plus structure prior,
  as the pages read them), must agree within :data:`SCORED`; online jobs'
  log posteriors and log odds within :data:`ONLINE`. A number that rests on
  a Laplace estimate whose floored count differs between the machines is
  unstable: listed, not judged. Every other number (raw evidence values,
  effective sample sizes, log joints) is only counted.

Each tolerance is twice the largest difference measured between two
machines, rounded up to a whole nat (K18), and names the measurement.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass

from sonore_infer.recipes import Analysis
from sonore_infer.recipes.readout import hypotheses, log_posterior

Values = dict[str, float | int]

# below this many effective draws, an importance estimate is noisier between machines
SMALL_SAMPLE = 10.0


@dataclass(frozen=True)
class Tolerance:
    """A largest allowed difference, in nats, and the measurement it was set from."""

    nats: float
    source: str


# scored log odds of one job, by (budget, whether both estimates have SMALL_SAMPLE draws or more)
SCORED: dict[tuple[str, bool], Tolerance] = {
    # first 2 x 2.7 from 11 quick jobs; raised after a C02 quick job on GitHub's machine moved by
    # 66.4, where one hypothesis's variational estimate rests on a single draw (§16)
    ("quick", False): Tolerance(133.0, "2 x 66.4, C02 6 st quick job, GitHub's machine vs the cloud (§16)"),
    ("quick", True): Tolerance(6.0, "2 x 2.7, GitHub's machine vs the cloud, 11 quick jobs (§16)"),
    ("full", False): Tolerance(14.0, "2 x 6.5, the PC vs the cloud, 12 A08, 4 B04 and 2 C02 full jobs (§16)"),
    ("full", True): Tolerance(14.0, "none measured; the value for fewer draws (§16)"),
}
# an online job's log posterior or log odds at one window, by budget
ONLINE: dict[str, Tolerance] = {
    "quick": Tolerance(1.0, "2 x 0.007 rounded up, N03 quick job, GitHub's machine vs the cloud (§16)"),
    "full": Tolerance(1.0, "2 x 0.17 rounded up, 2 N03 full jobs, the PC vs the cloud (§16)"),
}

ONLINE_NUMBER = re.compile(r"(?:^|\.)(log_posterior|odds\.\d+)$")


def budget(quick: bool) -> str:
    return "quick" if quick else "full"


def conclusion_tolerance(quick: bool) -> float:
    """How close to its turning point a conclusion may be before it is too close to call: the
    largest scored tolerance of the budget, since a conclusion rests on scored log odds."""
    return max(t.nats for (b, _), t in SCORED.items() if b == budget(quick))


@dataclass
class Judgment:
    """What one comparison found: lines that fail, and lines that are only listed."""

    failures: list[str]
    listed: list[str]


def _scored_rests_on_laplace(values: Values, hypothesis: str) -> bool:
    importance = values.get(f"{hypothesis}.vi_importance")
    finite = importance is not None and math.isfinite(importance)
    return not finite and f"{hypothesis}.elbo" not in values


def _floored_differs(stored: Values, new: Values, hypothesis: str) -> bool:
    name = f"{hypothesis}.floored_eigenvalues"
    return stored.get(name) != new.get(name)


def _draws(values: Values, hypothesis: str) -> float:
    found = values.get(f"{hypothesis}.vi_effective_sample_size", math.nan)
    return float(found) if found == found else 0.0


def judge_numbers(stored: Values, new: Values, quick: bool) -> Judgment:
    """Tier 3 for one job (see the module's docstring)."""
    failures: list[str] = []
    listed: list[str] = []
    names = hypotheses(stored)
    for first, second in itertools.combinations(names, 2):
        odds = [log_posterior(v, first) - log_posterior(v, second) for v in (stored, new)]
        label = f"log odds {first} over {second}: stored {odds[0]:+.2f}, now {odds[1]:+.2f}"
        laplace = any(_scored_rests_on_laplace(v, h) for v in (stored, new) for h in (first, second))
        if laplace and any(_floored_differs(stored, new, h) for h in (first, second)):
            listed.append(f"{label} (unstable: a different number of floored eigenvalues)")
            continue
        if not all(math.isfinite(o) for o in odds):
            if odds[0] != odds[1]:
                failures.append(f"{label} (not finite on one machine)")
            continue
        enough = all(_draws(v, h) >= SMALL_SAMPLE for v in (stored, new) for h in (first, second))
        tolerance = SCORED[(budget(quick), enough)]
        if abs(odds[1] - odds[0]) > tolerance.nats:
            failures.append(f"{label} (difference beyond {tolerance.nats:g})")
    if not names:
        failures += _judge_online(stored, new, quick, listed)
    return Judgment(failures, listed)


def _judge_online(stored: Values, new: Values, quick: bool, listed: list[str]) -> list[str]:
    """Online jobs: each window's log posterior and log odds. A window is unstable from the
    first window, in either hypothesis's sequence, where the two machines floored a different
    number of eigenvalues, since every later window's Laplace step builds on it."""
    floored = sorted(name for name in stored if name.endswith("floored"))
    changed = [name for name in floored if stored.get(name) != new.get(name)]
    first_change = min((_window(name) for name in changed), default=math.inf)
    tolerance = ONLINE[budget(quick)]
    failures = []
    for name in sorted(stored):
        if not ONLINE_NUMBER.search(name) or name not in new:
            continue
        a, b = float(stored[name]), float(new[name])
        label = f"{name}: stored {a:+.2f}, now {b:+.2f}"
        # a log odds per triplet (O01) has no window time in its name; it is unstable once any
        # window is
        window = _window(name) if not re.search(r"odds\.\d+$", name) else first_change if changed else 0.0
        if window >= first_change:
            listed.append(f"{label} (unstable: floored eigenvalues differ from window {first_change:g} s)")
        elif not (math.isfinite(a) and math.isfinite(b)):
            if a != b:
                failures.append(f"{label} (not finite on one machine)")
        elif abs(b - a) > tolerance.nats:
            failures.append(f"{label} (difference beyond {tolerance.nats:g})")
    return failures


def _window(name: str) -> float:
    """The window end time in an online number's name (``lag1.one.0.550.floored`` gives 0.55);
    0 where the name has none (a number for the whole sound, as in N03)."""
    found = re.search(r"\.(\d+\.\d+)\.[a-z_]+$", name)
    return float(found.group(1)) if found else 0.0


def judge_conclusions(stored: Analysis, new: Analysis, quick: bool) -> Judgment:
    """Tier 2 (see the module's docstring)."""
    limit = conclusion_tolerance(quick)
    before = {c.name: c for c in stored.conclusions}
    after = {c.name: c for c in new.conclusions}
    failures: list[str] = []
    listed: list[str] = []
    for name in sorted(set(before) | set(after)):
        if name not in before or name not in after:
            failures.append(f"{name}: only in the {'stored' if name in before else 'new'} analysis")
            continue
        a, b = before[name], after[name]
        if a.value == b.value:
            continue
        line = f"{name}: stored {a.value}, now {b.value}"
        if min(a.margin, b.margin) <= limit:
            listed.append(f"{line} (too close to call: margin {min(a.margin, b.margin):.1f} of {limit:g})")
        else:
            failures.append(line)
    return Judgment(failures, listed)

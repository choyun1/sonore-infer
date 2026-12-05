"""Candidate rhythm priors in closed form, scored at a stimulus's own onsets (PR #119; sound-statistics G7).

No fits. A source's rests are taken from the tones' nominal onsets and
scored by one of these priors on its log rests:

- ``now``: the model's prior (``priors.NormalGammaMarginal``): exchangeable
  log rests sharing one mean and precision, drawn from the normal-gamma of
  Table A.1 (mean coupled to precision), with unlimited memory;
- the same changed along four axes, each a flag of :func:`source_log_prior`:
  ``period`` (rests in a repeating pattern of up to ``period`` positions,
  each with its own mean, the pattern length summed over), ``coupled``
  (False: the mean's prior is independent of the precision), ``floor`` (the
  log rests' standard deviation can't fall below this Weber fraction) and
  ``memory`` (seconds; each rest is predicted from the earlier ones with
  weights exp(-age / memory)).

Two tables:

- ``aba``: the log odds of two streams over one from the rhythm prior
  alone, for regular ABA- triplets, by number of triplets;
- ``n03``: N03's criterion (the one-stream drop at the birds' 0-semitone
  threshold, 11.2 ms) and the delay at which two streams reach it, with
  one triplet after the target.

    python tools/rhythm/rhythm_prior_candidates.py aba --slot-ms 80 --tone-ms 40
    python tools/rhythm/rhythm_prior_candidates.py n03 --triplets 24
"""

import argparse
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammainc, gammaln, logsumexp

MU, LAM, ALPHA, BETA = -1.0, 0.5, 2.5, 1.0  # priors.TIMING_NORMAL_GAMMA
MEAN_SD = math.sqrt(BETA / (LAM * (ALPHA - 1)))  # the normal-gamma's marginal SD of the mean
LOG_TAU = np.linspace(math.log(1e-3), math.log(1e6), 4000)
TAU = np.exp(LOG_TAU)
BIRDS_ZERO_ST_MS = 11.2

CANDIDATES = {
    "now": dict(period=1, coupled=True, floor=None, memory=None),
    "floor": dict(period=1, coupled=True, floor=0.05, memory=None),
    "memory": dict(period=1, coupled=True, floor=None, memory=2.0),
    "periodic": dict(period=3, coupled=True, floor=None, memory=None),
    "periodic, floor, memory": dict(period=3, coupled=True, floor=0.05, memory=2.0),
    "periodic, independent mean": dict(period=3, coupled=False, floor=None, memory=None),
    "periodic, independent mean, floor, memory": dict(period=3, coupled=False, floor=0.05, memory=2.0),
}


def log_marginal(groups, coupled: bool, floor: float | None) -> float:
    """Log marginal density of weighted log rests.

    ``groups`` holds (weight, sum, sum of squares) of the log rests at each
    position of the pattern.
    """
    if coupled:
        total = sum(w for w, _, _ in groups)
        alpha, beta, value = ALPHA + total / 2, BETA, 0.0
        for w, sx, sxx in groups:
            if w <= 0:
                continue
            mean = sx / w
            beta += (sxx - sx * mean) / 2 + LAM * w * (mean - MU) ** 2 / (2 * (LAM + w))
            value += 0.5 * math.log(LAM / (LAM + w))
        value += gammaln(alpha) - gammaln(ALPHA) + ALPHA * math.log(BETA) - alpha * math.log(beta)
        value -= total / 2 * math.log(2 * math.pi)
        if floor:
            tau_max = 1 / floor**2
            value += math.log(max(gammainc(alpha, beta * tau_max), 1e-300))
            value -= math.log(gammainc(ALPHA, BETA * tau_max))
        return value
    # independent mean: integrate the mean in closed form, the precision on a grid of log tau
    log_density = ALPHA * math.log(BETA) - gammaln(ALPHA) + ALPHA * LOG_TAU - BETA * TAU
    keep = TAU <= 1 / floor**2 if floor else np.ones_like(TAU, dtype=bool)
    log_norm = logsumexp(log_density[keep])
    terms = np.zeros_like(TAU)
    for w, sx, sxx in groups:
        if w <= 0:
            continue
        mean = sx / w
        var_mean = 1 / (w * TAU)
        terms += (
            w / 2 * np.log(TAU / (2 * math.pi))
            - TAU * (sxx - sx * mean) / 2
            + 0.5 * np.log(var_mean / (var_mean + MEAN_SD**2))
            - (mean - MU) ** 2 / (2 * (var_mean + MEAN_SD**2))
        )
    return float(logsumexp(np.where(keep, log_density + terms, -np.inf)) - log_norm)


def pattern_log_prior(log_rests, ends, period, coupled, floor, memory) -> float:
    """One pattern length: the joint log density, batch or as a product of discounted predictions."""

    def groups(upto: int, now: float | None):
        out = [[0.0, 0.0, 0.0] for _ in range(period)]
        for i in range(upto):
            weight = 1.0 if now is None or memory is None else math.exp(-(now - ends[i]) / memory)
            if weight < 1e-6:
                continue
            out[i % period][0] += weight
            out[i % period][1] += weight * log_rests[i]
            out[i % period][2] += weight * log_rests[i] ** 2
        return out

    if memory is None:
        return log_marginal(groups(len(log_rests), None), coupled, floor)
    total = 0.0
    for j in range(len(log_rests)):
        before = groups(j, ends[j])
        after = [list(g) for g in before]
        after[j % period] = [
            after[j % period][0] + 1,
            after[j % period][1] + log_rests[j],
            after[j % period][2] + log_rests[j] ** 2,
        ]
        total += log_marginal(after, coupled, floor) - log_marginal(before, coupled, floor)
    return total


def source_log_prior(onsets, tone, period=1, coupled=True, floor=None, memory=None) -> float:
    """A source's rhythm log prior from its onsets [s].

    Patterns of 1 to ``period`` positions are equally likely and summed over.
    """
    rests = [onsets[j + 1] - onsets[j] - tone for j in range(len(onsets) - 1)]
    if not rests:
        return 0.0
    if min(rests) <= 0:
        return -math.inf
    log_rests = [math.log(r) for r in rests]
    ends = [onsets[j + 1] for j in range(len(rests))]
    values = [
        pattern_log_prior(log_rests, ends, p, coupled, floor, memory) - math.log(period)
        for p in range(1, period + 1)
    ]
    return float(logsumexp(values))


def aba_onsets(triplets, slot, target=None, delay=0.0):
    """A and B onsets of regular ABA- triplets; triplet ``target`` (from 0) has its B ``delay`` late."""
    a, b = [], []
    for index in range(triplets):
        start = 4 * index * slot
        a += [start, start + 2 * slot]
        b.append(start + slot + (delay if index == target else 0.0))
    return a, b


def structures(triplets, slot, tone, candidate, target=None, delay=0.0):
    """(one stream, two streams) rhythm log prior."""
    a, b = aba_onsets(triplets, slot, target, delay)
    one = source_log_prior(sorted(a + b), tone, **candidate)
    two = source_log_prior(a, tone, **candidate) + source_log_prior(b, tone, **candidate)
    return one, two


def n03_threshold(triplets, candidate, slot=0.08, tone=0.04):
    """(criterion, two-stream delay [ms] reaching it); the target is the last triplet but one."""
    target = triplets - 2
    one_sham, two_sham = structures(triplets, slot, tone, candidate)

    def drop(delay, which):
        return (one_sham, two_sham)[which] - structures(triplets, slot, tone, candidate, target, delay)[which]

    criterion = drop(BIRDS_ZERO_ST_MS / 1000, 0)
    try:
        delay = brentq(lambda d: drop(d, 1) - criterion, 1e-4, 3 * slot)
    except ValueError:
        return criterion, math.nan
    return criterion, 1000 * delay


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("table", choices=["aba", "n03"])
    parser.add_argument("--slot-ms", type=float, default=80.0, help="onset to onset within a triplet")
    parser.add_argument("--tone-ms", type=float, default=40.0)
    parser.add_argument("--triplets", type=int, nargs="+", default=[4, 23, 60])
    parser.add_argument("--only", nargs="+", choices=list(CANDIDATES), default=list(CANDIDATES))
    parser.add_argument("--memory", type=float, help="s; replaces 2 s in the candidates with a memory")
    args = parser.parse_args()
    candidates = {
        name: dict(c, memory=args.memory) if args.memory and c["memory"] else c
        for name, c in CANDIDATES.items()
    }
    slot, tone = args.slot_ms / 1000, args.tone_ms / 1000
    if args.table == "aba":
        print(
            "rhythm prior alone, log odds two streams over one; "
            f"slot {args.slot_ms:g} ms, tone {args.tone_ms:g} ms"
        )
        print("candidate  " + "  ".join(f"{n} triplets" for n in args.triplets))
        for name in args.only:
            values = []
            for n in args.triplets:
                one, two = structures(n, slot, tone, candidates[name])
                values.append(f"{two - one:.1f}")
            print(f"{name}:  " + "  ".join(values), flush=True)
        values = []
        for n in args.triplets:
            durations = [(math.log(tone), k) for k in (3 * n, 2 * n, n)]
            one, a, b = (log_marginal([(k, k * x, k * x * x)], True, None) for x, k in durations)
            values.append(f"{a + b - one:.1f}")
        print("duration prior (unchanged), two over one:  " + "  ".join(values))
    else:
        print("N03: criterion (one-stream drop at 11.2 ms, nats) and the two-stream delay reaching it (ms)")
        for name in args.only:
            values = []
            for n in args.triplets:
                criterion, delay = n03_threshold(n, candidates[name], slot, tone)
                values.append(f"{n} triplets {criterion:.3f} / {delay:.1f}")
            print(f"{name}:  " + "  |  ".join(values), flush=True)


if __name__ == "__main__":
    main()

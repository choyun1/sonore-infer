"""Mistuning thresholds from the output of tools/bass/compare_mistuned_harmonic.py.

Rows for the same f0 and harmonic are merged across files (so a finer grid
can be run separately and added), sorted by mistuning; then it converts the log posterior odds
of two sources over one into probabilities and applies the threshold of
Eqn 2 (``sonore_infer.thresholds``), for the Laplace and the
importance-sampling estimates. A threshold of 50% means two sources were
never preferred, which the paper reports as not measurable.

A row is left out, and listed, when either evidence estimate is unreliable:
the Laplace approximation had to floor a Hessian eigenvalue (a flat
direction, where its Gaussian is far wider than the posterior), or the
importance-sampling estimate is not finite. With ``--keep-floored`` such rows
are kept for the Laplace threshold instead (the importance-sampling threshold
is then left blank for that condition, since its estimate there is not usable).

    python tools/bass/mistuning_thresholds.py coarse/f0-*_h*.txt fine/f0-*_h*.txt
"""

import argparse
import math
import re

from sonore_infer.thresholds import probability_from_log_odds, threshold

HEADER = re.compile(r"f0 (\S+) Hz, harmonic (\d+) mistuned")
ROW = re.compile(r"\s*(\d+(?:\.\d+)?)" + r"\s+(-?(?:[\d.]+|inf|nan))" * 9 + r"\s*$")
FLOORED = re.compile(r"\s*note: floored Hessian eigenvalues H1 (\d+), H2 (\d+)")


def read(path, keep_floored=False):
    """(f0, harmonic, rows, left out) of one output file.

    ``rows`` maps each kept mistuning to its log odds (Laplace, importance
    sampling); ``left out`` lists the mistunings dropped as unreliable, or,
    with ``keep_floored``, the unreliable mistunings kept for Laplace only.
    """
    f0 = harmonic = None
    rows, left_out = {}, []
    with open(path) as lines:
        for line in lines:
            if match := HEADER.match(line):
                f0, harmonic = float(match[1]), int(match[2])
            elif match := ROW.match(line):
                numbers = [float(value) for value in match.groups()]
                percent = numbers[0]
                rows[percent] = (numbers[7], numbers[8])
                if not all(math.isfinite(value) for value in numbers):
                    left_out.append(percent)
            elif (match := FLOORED.match(line)) and (int(match[1]) or int(match[2])):
                left_out.append(percent)
    if f0 is None:
        raise ValueError(f"{path} is not an output of tools/bass/compare_mistuned_harmonic.py")
    if keep_floored:
        return f0, harmonic, rows, sorted(set(left_out))
    for percent in left_out:
        rows.pop(percent, None)
    return f0, harmonic, rows, sorted(set(left_out))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("outputs", nargs="+")
    parser.add_argument(
        "--keep-floored",
        action="store_true",
        help="keep rows with an unreliable evidence estimate for the Laplace threshold "
        "(no importance-sampling threshold where any is kept)",
    )
    args = parser.parse_args()
    conditions, left_out = {}, []
    for path in args.outputs:
        f0, harmonic, rows, dropped = read(path, args.keep_floored)
        conditions.setdefault((f0, harmonic), {}).update(rows)
        left_out += [(f0, harmonic, percent) for percent in dropped]
    action = "kept for Laplace only" if args.keep_floored else "left out"
    for f0, harmonic, percent in left_out:
        print(f"{action}: f0 {f0:g} Hz, harmonic {harmonic}, {percent:g}% (unreliable evidence estimate)")
    unreliable = {(f0, harmonic) for f0, harmonic, _ in left_out} if args.keep_floored else set()
    print("f0_hz  harmonic  n_mistunings  threshold_laplace  threshold_is  p_two_at_max")
    for (f0, harmonic), rows in sorted(conditions.items()):
        percents = sorted(rows)
        laplace = [rows[percent][0] for percent in percents]
        importance = [rows[percent][1] for percent in percents]
        tau_laplace = threshold(percents, probability_from_log_odds(laplace))
        tau_importance = threshold(percents, probability_from_log_odds(importance))
        importance_text = "-" if (f0, harmonic) in unreliable else f"{tau_importance:.1f}"
        p_two = probability_from_log_odds(laplace[-1])
        print(
            f"{f0:5g}  {harmonic:8d}  {len(percents):12d}"
            f"  {tau_laplace:17.1f}  {importance_text:>12s}  {p_two:12.3f}"
        )


if __name__ == "__main__":
    main()

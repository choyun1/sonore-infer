"""Experiment N03's online runs, summarized: log odds, the task variable, and the closed form beside it.

Reads ``time_shift_online.py`` outputs named ``a{A}_st{S}_d{D}_{one|two}_seed0.txt``
(one hypothesis each, as ``run_seeds.py --only n03`` writes them) and prints,
for each stimulus: the log odds of two streams over one at the end of the
sound (each run's last evidence total plus its structure prior), the
posterior probability of two streams, each structure's drop in the rhythm
prior at the fitted onsets and at the stimulus's own onsets, the drop mixed
by that posterior (a weighted mean), and the closed form of
``rhythm_surprise.py`` with the target last (as these runs) and with one
more triplet after it (as the birds heard it, the background going on).

    python tools/other_species/n03_summary.py results/data/N03/runs
"""

import argparse
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import rhythm_surprise  # noqa: E402

NAME = re.compile(r"a(?P<a>\d+)_st(?P<st>\d+)_d(?P<d>\d+)_(?P<h>one|two)_seed\d+\.txt")


def read(path):
    """(log posterior at the end, fitted drop, drop at the stimulus's onsets, seconds) from one run."""
    last = drop = at_stimulus = seconds = None
    for line in path.read_text().splitlines():
        tokens = line.split()
        if tokens[:1] == ["window:"] and tokens[1] != "hypothesis":
            last = float(tokens[5]) + float(tokens[6])  # total + structure
        elif tokens[:1] == ["task:"] and tokens[1] in ("one", "two"):
            drop, at_stimulus = float(tokens[4]), float(tokens[5])
        elif tokens[:1] == ["seconds:"]:
            seconds = float(tokens[2])
    return last, drop, at_stimulus, seconds


def closed_form(triplets, target, delay_ms):
    """(one, two) closed-form drops, target triplet ``target`` (from 1)."""
    one_sham, two_sham = rhythm_surprise.structures(triplets, target - 1, 0.0)
    one, two = rhythm_surprise.structures(triplets, target - 1, delay_ms / 1000)
    return one_sham - one, two_sham - two


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--triplets", type=int, default=23, help="triplets in the runs, the target last")
    args = parser.parse_args()
    runs = {}
    for path in sorted(args.folder.glob("*.txt")):
        match = NAME.fullmatch(path.name)
        if match:
            key = (int(match["a"]), int(match["st"]), int(match["d"]))
            runs.setdefault(key, {})[match["h"]] = read(path)
    print(
        "a_freq  st  delay_ms  log_odds  p_two  drop_one  drop_one_stim  drop_two  drop_two_stim  mixed"
        "  closed_last_one  closed_last_two  closed_next_one  closed_next_two  hours_one  hours_two"
    )
    for (a_freq, st, delay), hyps in sorted(runs.items()):
        one, two = hyps["one"], hyps["two"]
        odds = two[0] - one[0]
        p_two = 1 / (1 + math.exp(-odds)) if odds > -700 else 0.0
        mixed = p_two * two[1] + (1 - p_two) * one[1]
        last = closed_form(args.triplets, args.triplets, delay)
        following = closed_form(args.triplets + 1, args.triplets, delay)
        print(
            f"{a_freq:6d}  {st:2d}  {delay:8d}  {odds:8.1f}  {p_two:5.3f}  {one[1]:8.3f}  {one[2]:13.3f}"
            f"  {two[1]:8.3f}  {two[2]:13.3f}  {mixed:5.3f}  {last[0]:15.3f}  {last[1]:15.3f}"
            f"  {following[0]:15.3f}  {following[1]:15.3f}  {one[3] / 3600:9.2f}  {two[3] / 3600:9.2f}"
        )


if __name__ == "__main__":
    main()

"""Close the output of an O01 job that was stopped before it wrote its ``# values:`` line.

A job of the recipe O01 (``sonore_infer.recipes.buildup``) runs both hypotheses online first,
printing one ``window:`` line per evidence time, and only then computes the optional
``batch@online`` check, one ``odds:`` line per triplet; its ``# values:`` and ``# end:``
lines come last. O01's 0 st job of 60 triplets was stopped by hand on 2026-12-19 after its
online windows were done and 26 of its 60 ``odds:`` lines were written, because each further
line took about 5 hours. This tool copies such an output as it is and adds

- a ``# values:`` line rebuilt from the ``window:`` lines with
  :func:`sonore_infer.recipes.buildup.values_from_printed` (two decimals, as printed), and
- a ``# end:`` line saying that the job was stopped and how its values were made,

so that ``python -m sonore_infer analyze O01`` and the results page read it like the other
jobs. No inference is run.

    python tools/online/stopped_job.py runs/O01/0st-60triplets-seed0.txt.partial \\
        --triplets 60 --stopped 2026-12-19T15:41Z > results/data/O01/full/0st-60triplets-seed0.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sonore_infer.provenance import END_PREFIX
from sonore_infer.recipes import VALUES_PREFIX
from sonore_infer.recipes.buildup import values_from_printed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", help="the stopped job's output (its .txt.partial file)")
    parser.add_argument("--triplets", type=int, required=True, help="the job's number of triplets")
    parser.add_argument("--stopped", required=True, help="when the job was stopped (UTC, ISO 8601)")
    args = parser.parse_args()
    text = Path(args.output).read_text(encoding="utf-8")
    values = values_from_printed(text, args.triplets)
    odds_lines = sum(line.startswith("odds: ") and "triplets" not in line for line in text.splitlines())
    sys.stdout.write(text if text.endswith("\n") else text + "\n")
    print(VALUES_PREFIX + json.dumps(values))
    end = {
        "stopped": args.stopped,
        "values": "rebuilt from the window: lines (two decimals) by tools/online/stopped_job.py",
        "batch_at_online_lines": f"{odds_lines} of {args.triplets}",
    }
    print(END_PREFIX + json.dumps(end))


if __name__ == "__main__":
    main()

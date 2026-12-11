"""Experiment P03: does the model hear a pair of Shepard tones go up or down?

Per pair (decision P4), enumerated hypotheses, each a source with two
events, one per tone:

- ``harmonic up`` and ``harmonic down``: one harmonic source whose first
  event starts at ``--reading``'s component of the first tone (default: the
  one between 52 and 104 Hz, experiment P05's reading) and whose second event
  starts at the nearest component of the second tone above it (up) or below
  it (down). Harmonics start at the first tone's levels where it has a
  component; with ``--sparse-spectrum`` the others start absent, as on P05,
  whose octave tones all preferred that start.
- ``whistles up`` and ``whistles down``: one whistle per component of the
  first tone at or above 30 dB and above the floor, each moving to the
  nearest component of the second tone above (up) or below (down) it.

With ``--octave k`` the harmonic hypotheses start the first tone's f0 at its
component k octaves from that reading (experiment P08), and the whistle
hypotheses, which do not depend on the reading, are left out.

Each hypothesis is fitted and scored as on P05. Its direction is read at its
fitted mode, not from its start: up when the second event's mean f0 (or,
for whistles, the mean of the whistles' frequency shifts, in ERB number) is
higher than the first's. P(up) (decision P5 (A)) is the posterior mass of
the hypotheses whose fitted direction is up, each weighted by its
variational evidence plus structure prior (the ELBO where importance
sampling fails).

With ``--seeds`` (design relative-pitch-seeds, P27) the mode is fitted
once per hypothesis and the importance sampling and variational fit, the
only steps that use the seed, are run once per seed from that mode; each
seed's rows go to ``--output`` with ``{seed}`` replaced, in the format of a
single run, and its ``seconds`` column is the time of that seed's sampling
alone (the first seed's also includes the mode fit).

    python tools/relative_pitch/pair.py --first 1 --seconds 2 3 --sparse-spectrum --floor 30
    python tools/relative_pitch/pair.py --first 1 --seconds 2 --seeds 0 1 2 --output out/1-2-s{seed}.txt

The experiment's code is ``sonore_infer.recipes.shepard_pair``; this tool is its command line,
and ``python -m sonore_infer run P12`` runs it as recipe P12.
"""

import argparse
import sys
import time

from sonore_infer import provenance
from sonore_infer.model import Model
from sonore_infer.recipes import Inference
from sonore_infer.recipes.shepard_pair import (  # noqa: F401  (re-exported for tools/samples)
    DTYPE,
    TIMING,
    run,
    shift,
    status,
)
from sonore_infer.recipes.shepard_pair import pair_hypotheses as hypotheses  # noqa: F401
from sonore_infer.scene import FREQUENCY_FLOOR_HZ
from sonore_infer.stimuli import shepard as sh


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first", type=int, default=1, help="the first tone (1 to 10)")
    parser.add_argument("--seconds", type=int, nargs="+", help="second tones; default every other tone")
    parser.add_argument("--reading", type=float, help="the first tone's starting f0 [Hz]; default 52-104 Hz")
    parser.add_argument(
        "--octave",
        type=int,
        default=0,
        help="start the first tone's f0 this many octaves from the reading; whistles are then not fitted",
    )
    parser.add_argument("--sparse-spectrum", action="store_true", help="design relative-pitch-prior P10")
    parser.add_argument(
        "--floor", type=float, default=FREQUENCY_FLOOR_HZ, help="lowest f0 and whistle frequency [Hz] (P12)"
    )
    parser.add_argument(
        "--paper-floor",
        action="store_true",
        help="Table A.2's floor (3 ERB number, 87.5 Hz) instead of --floor, as runs before 2026-11-06",
    )
    parser.add_argument(
        "--whistle-floor", type=float, default=30.0, help="components below this [dB] get none"
    )
    parser.add_argument("--only", nargs="+", help="fit only hypotheses whose label starts with one of these")
    parser.add_argument(
        "--sigma",
        type=float,
        default=10.0,
        help="the likelihood's SD [dB] (design relative-pitch-listeners P18)",
    )
    parser.add_argument(
        "--threshold-floor",
        action="store_true",
        help="floor each channel at the threshold of hearing (design relative-pitch-dominance P19)",
    )
    parser.add_argument(
        "--dominance",
        action="store_true",
        help="likelihood SD per channel by spectral dominance (design relative-pitch-dominance P20)",
    )
    parser.add_argument("--max-steps", type=int, default=15000)
    parser.add_argument("--tolerance", type=float, default=0.5)
    parser.add_argument("--variational-steps", type=int, default=2000)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--seeds", type=int, nargs="+", help="several sampling seeds from one mode fit (P27); needs --output"
    )
    parser.add_argument("--output", help="with --seeds, a path with {seed} for each seed's rows")
    args = parser.parse_args()
    if args.paper_floor:
        args.floor = None
    model = Model.default().changed(
        ear=dict(threshold_floor=args.threshold_floor),
        noise=dict(sigma_db=args.sigma, dominance=args.dominance),
        sources=dict(frequency_floor_hz=args.floor),
        harmonic=dict(sparse_spectrum=args.sparse_spectrum),
    )
    record = provenance.record_run(model=model)
    started = time.time()
    if args.seeds and (not args.output or "{seed}" not in args.output):
        parser.error("--seeds needs --output with {seed} in it")
    seeds = args.seeds or [args.seed]
    outs = (
        {seed: open(args.output.format(seed=seed), "w", encoding="utf-8") for seed in seeds}
        if args.seeds
        else {args.seed: sys.stdout}
    )
    if args.seeds:
        for out in outs.values():
            print(provenance.run_line(record), file=out, flush=True)
    seconds = args.seconds or [s for s in range(1, sh.STEPS_PER_OCTAVE + 1) if s != args.first]
    inference = Inference(
        steps=args.max_steps,
        tolerance=args.tolerance,
        samples=args.samples,
        variational_steps=args.variational_steps,
    )
    run(
        args.first,
        seconds,
        model,
        inference,
        outs,
        reading=args.reading,
        octave=args.octave,
        whistle_floor=args.whistle_floor,
        only=args.only,
    )
    if args.seeds:
        for out in outs.values():
            print(provenance.end_line(started), file=out)
            out.close()


if __name__ == "__main__":
    main()

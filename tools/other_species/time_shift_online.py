"""Itatani & Klump's (2014) time-shift task, online: a regular background, then a target (experiment N03).

Design other-species §9 (N9 to N12). The sound is ``--triplets`` ABA-
triplets (``stimuli.time_shift``), A at ``--a-freq``, B ``--semitones``
higher, after 50 ms of silence; the last triplet is the target, its B tone
``--delay-ms`` late (0 for a sham). Both of the paper's hypotheses are run
online, each in one pass, with :func:`sonore_infer.online.run_online` and
O02's defaults (as ``tools/online/online_buildup.py``):

- ``one``: one whistle source with every tone as its events;
- ``two``: one whistle source with the A tones and one with the B tones.

Each is started from the stimulus's own tones, as the paper's hypotheses
are. After the last window it prints:

- the log odds of two streams over one, from the online run;
- for each structure, the target B tone's fitted onset, where it would be
  on time (the fitted onset of the triplet's first A plus one 80 ms slot),
  and the task variable of N9: the drop in the rhythm prior's log density
  (``NormalGammaMarginal`` on the source's log rests) from the target B
  on time to the fitted one, with the source's fitted durations. The same
  drop at the stimulus's own onsets is printed beside it; the two agree
  if the fit finds the tones, which is what N11 checks;
- the drop mixed over the structures by their posterior (a weighted mean).

    python tools/other_species/time_shift_online.py --a-freq 1000 --semitones 6 --triplets 23 \\
        --delay-ms 16 --steps 2000 --window-patience 50

The experiment's code is ``sonore_infer.recipes.time_shift``; this tool is its command line, and
``python -m sonore_infer run N03`` runs it as recipe N03.
"""

import argparse

from sonore_infer import provenance
from sonore_infer.model import Model
from sonore_infer.recipes import Online
from sonore_infer.recipes.time_shift import (  # noqa: F401  (re-exported for tools/samples)
    DTYPE,
    LEAD,
    rhythm_log_prior,
    run,
    source_timing,
    task_drop,
)
from sonore_infer.recipes.time_shift import whistle_specs as hypotheses  # noqa: F401


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a-freq", type=float, default=1000.0, help="Hz")
    parser.add_argument("--semitones", type=float, default=6)
    parser.add_argument("--triplets", type=int, default=23, help="background triplets plus the target")
    parser.add_argument("--delay-ms", type=float, default=16.0, help="the target B's delay; 0 for a sham")
    parser.add_argument("--window", type=float, default=0.1, help="s between updates (O02's default)")
    parser.add_argument("--lag", type=float, default=1.0, help="s; inf for no freezing")
    parser.add_argument("--steps", type=int, default=2000, help="Adam steps per window (most)")
    parser.add_argument("--window-patience", type=int, default=50, help="as online_buildup.py; 0 for none")
    parser.add_argument("--window-tolerance", type=float, default=1.0)
    parser.add_argument("--heard", type=float, default=0.02, help="as online_buildup.py; 0 for none")
    parser.add_argument("--evidence-every", type=float, default=0.5, help="s; 0 for every window")
    parser.add_argument("--summarize-past", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--only", nargs="+", choices=["one", "two"], default=["one", "two"])
    args = parser.parse_args()
    # online.py builds its whistles and likelihood with the default model's settings
    model = Model.default()
    provenance.record_run(model=model)
    online = Online(
        window=args.window,
        lag=args.lag,
        steps=args.steps,
        patience=args.window_patience or None,
        tolerance=args.window_tolerance,
        heard=args.heard,
        evidence_every=args.evidence_every,
        summarize_past=args.summarize_past,
    )
    run(args.a_freq, args.semitones, args.triplets, args.delay_ms, model, online, only=args.only)


if __name__ == "__main__":
    main()

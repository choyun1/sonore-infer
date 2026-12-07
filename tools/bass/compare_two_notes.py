"""One note or two for milestone (b)'s stimuli, by marginal likelihood (docs/design/milestone-b.md).

For each stimulus, three hypotheses (decision B2), each fitted from known
starting points (decision B3) and the best posterior mode kept:

- ``one``: one harmonic source, started at 200 Hz, at the upper note's f0,
  and at 100 Hz (every component of the just fifth is a harmonic of 100 Hz);
  each start has every harmonic up to 2400 Hz, so they differ in size and
  each is its own hypothesis; the best is reported;
- ``two``: two harmonic sources, started at the two notes
  (on a control, one note split into two sources an octave apart that sum
  to it);
- ``whistles``: a harmonic source at 200 Hz plus one whistle for each upper
  component that is not a harmonic of 200 Hz (not fitted at the octave,
  where there are none, nor on the controls).

Every start takes its levels and timing from the stimulus: each harmonic's
level is that of the stimulus component at its frequency (coinciding
components add in phase), or 30 dB below the note's level where the
stimulus has none. Prints one line per fit and, per stimulus, the log
posterior odds of ``two`` and ``whistles`` over ``one`` (positive favors the
alternative), by the Laplace and the importance-sampling estimates.

    python tools/bass/compare_two_notes.py --interval octave --asynchronies 0 0.02
    python tools/bass/compare_two_notes.py --controls

With ``--sparse-spectrum``, the option of design
relative-pitch-prior: each start with harmonics 30 dB down gets a twin with
them marked absent, and each start is scored on its own
(``sparse_options.py``).

The experiment's code is ``sonore_infer.recipes.two_notes``; this tool is its
command line, and ``python -m sonore_infer run B04`` runs it as recipe B04.
"""

import argparse

import sparse_options

from sonore_infer import provenance
from sonore_infer.model import Model
from sonore_infer.recipes import Inference
from sonore_infer.recipes.two_notes import (  # noqa: F401  (re-exported for tools/samples, tools/grammar)
    ABSENT_DB,
    DTYPE,
    TIMING,
    components,
    harmonic_start,
    hypotheses,
    label,
    notes,
    run,
    status,
)
from sonore_infer.stimuli import two_notes as tn


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--interval", choices=list(tn.UPPER_F0S))
    parser.add_argument(
        "--asynchronies", type=float, nargs="+", default=list(tn.ASYNCHRONIES), help="seconds"
    )
    parser.add_argument(
        "--controls",
        type=float,
        nargs="*",
        help="fit one-note controls instead (these f0s [Hz], default all four)",
    )
    parser.add_argument("--only", nargs="+", help="fit only these hypotheses (e.g. one@200 two)")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument(
        "--tolerance",
        type=float,
        help="stop a fit once its log joint has risen by less than this over the last 1000 steps "
        "(--steps is then a maximum)",
    )
    parser.add_argument(
        "--variational-steps",
        type=int,
        default=0,
        help="also estimate the evidence by variational inference with this many steps (extra columns)",
    )
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument(
        "--seed", type=int, default=0, help="seed for the evidence's sampling (fits are deterministic)"
    )
    parser.add_argument(
        "--sigma", type=float, default=10.0, help="likelihood SD [dB] (BASS's value by default)"
    )
    parser.add_argument(
        "--infer-kernel",
        action="store_true",
        help="infer each GP's sigma and lengthscale instead of fixing them at the medians (design C3 (B))",
    )
    sparse_options.add_arguments(parser)
    parser.add_argument(
        "--threshold-floor",
        action="store_true",
        help="floor channels at the threshold of hearing (design relative-pitch-dominance P19)",
    )
    parser.add_argument(
        "--dominance",
        action="store_true",
        help="likelihood SD per channel by spectral dominance (design relative-pitch-dominance P20)",
    )
    args = parser.parse_args()
    model = (
        Model.default()
        .changed(
            ear=dict(threshold_floor=args.threshold_floor),
            noise=dict(sigma_db=args.sigma, dominance=args.dominance),
            sources=dict(infer_kernel=args.infer_kernel),
        )
        .changed(**sparse_options.model_options(args))
    )
    provenance.record_run(model=model)
    if args.controls is not None:
        conditions = [{"interval": "control", "f0": float(f0)} for f0 in (args.controls or tn.CONTROL_F0S)]
    elif args.interval:
        conditions = [{"interval": args.interval, "asynchrony": a} for a in args.asynchronies]
    else:
        parser.error("give --interval or --controls")
    inference = Inference(
        steps=args.steps,
        tolerance=args.tolerance,
        samples=args.samples,
        variational_steps=args.variational_steps,
    )
    run(conditions, model, inference, args.seed, only=args.only)


if __name__ == "__main__":
    main()

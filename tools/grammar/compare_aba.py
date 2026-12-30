"""One stream or two for ABA sequences, by marginal likelihood (paper App. C.10; design C8).

The tones start 50 ms into the 3.1 s (``LEAD``). For each stimulus, two
hypotheses, each fitted from the stimulus's own tones (frequencies, onsets,
and durations), as the paper did:

- ``one``: one whistle source with all 12 tones as its events;
- ``two``: one whistle source with the 8 A tones and one with the 4 B tones.

Prints one line per fit and, per stimulus, the log posterior odds of ``two``
over ``one`` (positive favors two streams) by each evidence estimate.

With ``--stimulus time-shift`` the tones are instead Itatani & Klump's (2014)
starling stimuli (``stimuli.time_shift``: 40 ms tones every 80 ms, 5 ms ramps,
65 dB) with A at each of ``--a-freqs``, for experiment N01 (design
other-species N7); ``--intervals`` is then ignored, and each stimulus is
named by its A frequency as well.

    python tools/grammar/compare_aba.py --semitones 6 --intervals 0.1 --variational-steps 2000
    python tools/grammar/compare_aba.py --stimulus time-shift --a-freqs 1000 --semitones 6

The experiment's code is ``sonore_infer.recipes.aba``; this tool is its command line, and
``python -m sonore_infer run C02`` runs it as recipe C02.
"""

import argparse

from sonore_infer import provenance
from sonore_infer.model import Model
from sonore_infer.recipes import Inference
from sonore_infer.recipes.aba import (  # noqa: F401  (re-exported for tools/samples, tools/grammar)
    DTYPE,
    LEAD,
    log_odds,
    run,
    status,
)
from sonore_infer.recipes.aba import tone_hypotheses as hypotheses  # noqa: F401  (as tools/samples call it)
from sonore_infer.stimuli import bistability as ab
from sonore_infer.stimuli import time_shift as ts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--stimulus",
        choices=["paper", "time-shift"],
        default="paper",
        help="the paper's ABA stimuli (App. C.10) or Itatani & Klump's (2014; experiment N01)",
    )
    parser.add_argument(
        "--a-freqs",
        type=float,
        nargs="+",
        default=list(ts.A_FREQS),
        help="time-shift only: A tone frequencies [Hz]",
    )
    parser.add_argument("--semitones", type=float, nargs="+", help="default: the stimulus set's own")
    parser.add_argument(
        "--intervals", type=float, nargs="+", default=list(ab.ONSET_INTERVALS), help="onset-to-onset [s]"
    )
    parser.add_argument(
        "--steps", type=int, default=300, help="Adam steps per fit (a maximum with --tolerance)"
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        help="stop a fit once its log joint has risen by less than this over the last 1000 steps",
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
        "--hypotheses",
        nargs="+",
        choices=["one", "two"],
        default=["one", "two"],
        help="fit only these (the log odds are printed only when both are)",
    )
    parser.add_argument(
        "--infer-kernel",
        action="store_true",
        help="infer each GP's sigma and lengthscale instead of fixing them at the medians (design C3 (B))",
    )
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
    model = Model.default().changed(
        ear=dict(threshold_floor=args.threshold_floor),
        noise=dict(dominance=args.dominance),
        sources=dict(infer_kernel=args.infer_kernel),
    )
    provenance.record_run(model=model)
    if args.semitones is None:
        args.semitones = list(ab.SEMITONES if args.stimulus == "paper" else ts.SEMITONES)
    if args.stimulus == "paper":
        conditions = [
            {"stimulus": "paper", "semitones": semitones, "interval": interval}
            for semitones in args.semitones
            for interval in args.intervals
        ]
    else:
        conditions = [
            {"stimulus": "time-shift", "a_freq": a_freq, "semitones": semitones}
            for a_freq in args.a_freqs
            for semitones in args.semitones
        ]
    inference = Inference(
        steps=args.steps,
        tolerance=args.tolerance,
        samples=args.samples,
        variational_steps=args.variational_steps,
    )
    run(conditions, model, inference, args.seed, only=args.hypotheses)


if __name__ == "__main__":
    main()

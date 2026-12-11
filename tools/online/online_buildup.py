"""Buildup of streaming online: one pass over the longest sequence (docs/design/online.md, step 2).

The stimulus is App. C.11's: ``--triplets`` ABA triplets, A at 500 Hz, B
``--semitones`` higher, after 50 ms of silence (``LEAD``, as
``tools/grammar/compare_aba.py``). Both hypotheses of the paper are run online, each
in one pass with :func:`sonore_infer.online.run_online`:

- ``one``: one whistle source with every tone as its events;
- ``two``: one whistle source with the A tones and one with the B tones
  (born with the first B tone, design O7).

Prints one line per window and hypothesis, then, at the end of each triplet,
the log odds of two streams over one from the online run and, with
``--batch-steps``, from the batch method on the same prefix (O5 (A)): Adam
from the tones (as ``tools/grammar/compare_aba.py``), then Laplace. ``batch@online``
is the batch Laplace estimate at the online run's mode, so the online
total minus it is the error of the window terms alone (zero with an infinite
lag), and it minus ``batch`` is the difference the fits make.

The evidence is taken every ``--evidence-every`` seconds (0.5 by default,
speed-up S2 of docs/design/online-speed.md, the default since 2026-10-16)
and at each triplet's end; the fit still runs every window. A window line is
printed only at the evidence times, with the seconds and steps since the
last. ``--evidence-every 0`` takes it at every window, as the O01 runs did.

    python tools/online/online_buildup.py --semitones 8 --triplets 6 --lag inf 1 --batch-steps 300

The experiment's code is ``sonore_infer.recipes.buildup``; this tool is its command line, and
``python -m sonore_infer run O01`` runs it as recipe O01.
"""

import argparse

from sonore_infer import provenance
from sonore_infer.model import Model
from sonore_infer.recipes import Online
from sonore_infer.recipes.buildup import DTYPE, LEAD, run  # noqa: F401  (re-exported)
from sonore_infer.recipes.buildup import whistle_specs as hypotheses  # noqa: F401


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--semitones", type=float, default=8)
    parser.add_argument("--triplets", type=int, default=6)
    parser.add_argument(
        "--window", type=float, default=0.1, help="s between updates (100 ms since 2026-10-18, results/O2)"
    )
    parser.add_argument(
        "--lag", type=float, nargs="*", default=[1.0], help="s; inf for no freezing; none for batch only"
    )
    parser.add_argument(
        "--steps", type=int, default=30, help="Adam steps per window (most, with --window-patience)"
    )
    parser.add_argument(
        "--window-patience",
        type=int,
        default=None,
        help="each window stops once it gains less than --window-tolerance over this many steps (O9)",
    )
    parser.add_argument(
        "--window-tolerance", type=float, default=1.0, help="log joint gain, with --window-patience"
    )
    parser.add_argument(
        "--heard", type=float, default=0.02, help="s of a tone heard before its event enters the scene"
    )
    parser.add_argument(
        "--evidence-every",
        type=float,
        default=0.5,
        help="s between evidence times, plus each triplet's end (online-speed S2); 0 for every window",
    )
    parser.add_argument(
        "--summarize-past",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="the past's likelihood as a quadratic in the whole-sound latents (online-speed S4; "
        "default since 2026-10-18)",
    )
    parser.add_argument("--batch-steps", type=int, default=0, help="batch reference at each triplet's end")
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="batch fits stop once they gain less than 1 over this many steps (--batch-steps is then a cap)",
    )
    parser.add_argument("--device", default="cpu", help="torch device, e.g. cuda (design online-speed S5)")
    args = parser.parse_args()
    # online.py builds its whistles and likelihood with the default model's settings
    model = Model.default()
    provenance.record_run(model=model)
    online = Online(
        window=args.window,
        steps=args.steps,
        patience=args.window_patience,
        tolerance=args.window_tolerance,
        heard=args.heard,
        evidence_every=args.evidence_every,
        summarize_past=args.summarize_past,
    )
    run(
        args.semitones,
        args.triplets,
        model,
        online,
        args.lag,
        batch_steps=args.batch_steps,
        batch_patience=args.patience,
        device=args.device,
    )


if __name__ == "__main__":
    main()

"""Reset of streaming after silence, online (docs/design/order-effects.md, step 3 of §7).

The stimulus is one of :mod:`sonore_infer.stimuli.reset`'s: ``bm`` for
Beauvois & Meddis (1997), an inducer of A tones, ``--silence`` s, then an
ABAB test (``--silence none`` for the test alone); ``cusack`` for Cusack et
al. (2004, Exp. 3), a 10 s ABA- sequence at ``--semitones``, ``--silence``
s, then the start of another. 50 ms of silence come first (``LEAD``, as
``tools/online/online_buildup.py``).

Hypotheses (design E3), each run online with
:func:`sonore_infer.online.run_online`:

- ``one``: one whistle source with every tone;
- ``two``: one source with the A tones and one with the B tones;
- ``one_restart`` and ``two_restart``: the same within each part, but the
  sources of the first part end at the silence and new ones start after it
  (``--restart`` adds them; the test alone has no restart).

Each tone starts its event; where tones fill their slots (Cusack et al.),
the event starts half a ramp shorter, since one source's events need a
positive rest between them.

The compute per window is design E7's fixed budget, the one O02 chose and
the O1/O2 runs used (``--window 0.1 --steps 2000 --window-patience 50``):
each window stops once it gains less than 1 over 50 Adam steps.

Window ends are multiples of ``--window`` from the start of each part,
with one window spanning the silence (design E5). The evidence is taken
every ``--evidence-every`` s within each part and at the ends of the parts
and of the silence. Prints one line per evidence window and hypothesis, as
``online_buildup.py`` does, then at each evidence time each hypothesis's
log posterior and the log odds of two streams over one: the full sum and
the leaky decision (O10) for each ``--tau``, without the structure prior,
as ``leaky_odds.py`` prints them, and the structure prior's log odds.

Several runs at once on one machine must split its cores (for example
``OMP_NUM_THREADS=2`` each for two runs on four cores): left to take every
core each, two runs on the cloud's four were 20 to 100 times slower per
window than one alone, while capped at two threads each they ran as fast
as one alone.

    python tools/online/online_reset.py bm --silence 2 --restart
    python tools/online/online_reset.py cusack --semitones 6 --silence 1 --restart

The experiment's code is ``sonore_infer.recipes.reset``; this tool is its command line, and
``python -m sonore_infer run O03`` runs it as recipe O03.
"""

import argparse

from sonore_infer import provenance
from sonore_infer.model import Model
from sonore_infer.recipes import Online
from sonore_infer.recipes.reset import (  # noqa: F401  (re-exported for tools/samples)
    DTYPE,
    LEAD,
    part_grid,
    run,
)
from sonore_infer.recipes.reset import whistle_specs as hypotheses  # noqa: F401


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("study", choices=("bm", "cusack"))
    parser.add_argument("--silence", default="2", help="s, or none for Beauvois & Meddis's test alone")
    parser.add_argument("--semitones", type=float, default=6, help="Cusack et al. only")
    parser.add_argument("--test-duration", type=float, default=4.0, help="s; Cusack et al. only")
    parser.add_argument("--restart", action="store_true", help="add the two restart hypotheses (E3)")
    parser.add_argument("--only", nargs="*", default=None, help="run only these hypotheses")
    parser.add_argument("--window", type=float, default=0.1, help="s between updates")
    parser.add_argument("--lag", type=float, default=1.0, help="s")
    parser.add_argument("--steps", type=int, default=2000, help="most Adam steps per window")
    parser.add_argument(
        "--window-patience",
        type=int,
        default=50,
        help="a window stops once it gains less than --window-tolerance over this many steps (O9)",
    )
    parser.add_argument("--window-tolerance", type=float, default=1.0, help="log joint gain")
    parser.add_argument("--heard", type=float, default=0.02, help="s of a tone heard before it enters")
    parser.add_argument("--evidence-every", type=float, default=0.5, help="s, within each part")
    parser.add_argument(
        "--summarize-past",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="the past's likelihood as a quadratic in the whole-sound latents (online-speed S4)",
    )
    parser.add_argument("--tau", type=float, nargs="+", default=[1.0, 2.5, 5.0], help="s")
    parser.add_argument(
        "--first-duration", type=float, default=None, help="s; shortens the first part, for timing runs"
    )
    args = parser.parse_args()
    # online.py builds its whistles and likelihood with the default model's settings
    model = Model.default()
    provenance.record_run(model=model)
    online = Online(
        window=args.window,
        lag=args.lag,
        steps=args.steps,
        patience=args.window_patience,
        tolerance=args.window_tolerance,
        heard=args.heard,
        evidence_every=args.evidence_every,
        summarize_past=args.summarize_past,
    )
    run(
        args.study,
        None if args.silence == "none" else float(args.silence),
        model,
        online,
        semitones=args.semitones,
        test_duration=args.test_duration,
        restart=args.restart,
        only=args.only,
        taus=args.tau,
        first_duration=args.first_duration,
    )


if __name__ == "__main__":
    main()

"""How the model hears one Shepard tone: experiments P01 and P02 (docs/design/relative-pitch.md).

For each tone, these hypotheses (decision P4), each fitted from a start built
from the stimulus and scored by its variational evidence:

- ``harmonic@F``: one harmonic source with f0 started at component F [Hz],
  one reading per component from ``--lowest`` to ``--highest`` Hz. It has
  every harmonic up to 5 kHz; the stimulus's components start at their own
  levels and the harmonics it lacks 30 dB below the loudest (as in
  ``tools/bass/compare_two_notes.py``).
- ``whistles``: one whistle per component at or above ``--whistle-floor`` dB
  and inside the frequency prior.
- ``harmonic@F+whistle@G`` (with ``--mixed``): the harmonic reading at F plus
  a whistle at the component an octave below it, G = F/2, the structure the
  scene search found best on the octave tone 1 (``results/P01-shepard-one-tone.md``).
- ``chord×K`` (with ``--chord``): K harmonic sources, one at each of the K
  lowest readings, K being the components per octave, so each source takes
  one octave-spaced series of components. With minor-third spacing, four
  Shepard-like tones a minor third apart: the chord listeners hear [Shepard §V].

In Table A.2 the f0 and whistle-frequency prior is uniform on 3 to 33.19 ERB
number, from 87.5 Hz, so no hypothesis can explain components below 87.5 Hz
(Shepard's tones have components down to 4.9 Hz; those from 20 Hz reach the
cochleagram). Readings start at the lowest component above the floor.
``--floor`` sets it (30 Hz by default since 2026-11-06, decision P13;
``--paper-floor`` for Table A.2's, as P01 and P02 ran), and
``--sparse-spectrum`` lets each harmonic be absent (design relative-pitch-prior
P10 to P12). With a sparse spectrum the
start puts the Gaussian-process spectrum through the stimulus's levels,
interpolated in ERB number between components (held flat beyond them), and
starts the offsets at 0 dB for harmonics the stimulus has and at
``ABSENT_OFFSET_DB`` for the others, with the presence probability at the
fraction present. A second start has every harmonic present, as without a
sparse spectrum (its 30 dB-down harmonics lie between the two parts of the
offset prior, so a fit from one start rarely reaches the other's mode).
The two modes differ in which harmonics are present, so each start's mode
gets its own evidence estimate, printed as ``label [start k]``, and the
hypothesis's evidence is their log-sum-exp (the modes are taken as
separate; if both starts reach the same mode this overcounts by at most
log 2). ``--start`` fits one start only.

Prints one line per fit and, per tone, the log posterior of each hypothesis
relative to the best (0 is the best).

    python tools/relative_pitch/one_tone.py --steps-of-circle 1 --max-steps 300
    python tools/relative_pitch/one_tone.py --minor-third

The experiment's code is ``sonore_infer.recipes.shepard_tone``; this tool is its command line,
and ``python -m sonore_infer run P01`` runs it as recipe P01.
"""

import argparse

from sonore_infer import provenance
from sonore_infer.model import Model
from sonore_infer.recipes import Inference
from sonore_infer.recipes.shepard_tone import (  # noqa: F401  (re-exported for tools/samples)
    ABSENT_DB,
    DTYPE,
    PRIOR_LOW_HZ,
    TIMING,
    harmonic_start,
    harmonic_starts,
    run,
    status,
    whistle_start,
)
from sonore_infer.recipes.shepard_tone import tone_hypotheses as hypotheses  # noqa: F401
from sonore_infer.scene import FREQUENCY_FLOOR_HZ


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--steps-of-circle", type=int, nargs="+", default=list(range(1, 11)), help="which tones (1 to 10)"
    )
    parser.add_argument(
        "--minor-third",
        action="store_true",
        help="components a minor third apart (experiment P02) instead of an octave",
    )
    parser.add_argument(
        "--floor",
        type=float,
        default=FREQUENCY_FLOOR_HZ,
        help="floor of the f0 and whistle-frequency prior [Hz] (design relative-pitch-prior P12); "
        "default %(default)g",
    )
    parser.add_argument(
        "--paper-floor",
        action="store_true",
        help="Table A.2's floor (3 ERB number, 87.5 Hz) instead of --floor, as runs before 2026-11-06",
    )
    parser.add_argument(
        "--sparse-spectrum",
        action="store_true",
        help="harmonics may be absent (design relative-pitch-prior P10)",
    )
    parser.add_argument(
        "--mixed", action="store_true", help="also fit each reading plus a whistle an octave below it"
    )
    parser.add_argument(
        "--chord", action="store_true", help="also fit one harmonic source per component of an octave"
    )
    parser.add_argument("--lowest", type=float, help="lowest component tried as f0 [Hz]; default the floor")
    parser.add_argument("--highest", type=float, default=1300.0, help="highest component tried as f0 [Hz]")
    parser.add_argument(
        "--whistle-floor", type=float, default=30.0, help="components below this level [dB] get no whistle"
    )
    parser.add_argument("--only", nargs="+", help="fit only hypotheses whose label starts with one of these")
    parser.add_argument("--exact", action="store_true", help="--only labels must match exactly")
    parser.add_argument("--list", action="store_true", help="print each tone's hypothesis labels and stop")
    parser.add_argument("--start", type=int, help="fit only this start (1 or 2) of a two-start hypothesis")
    parser.add_argument("--max-steps", type=int, default=15000, help="Adam steps at most")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.5,
        help="stop once the log joint rises by less than this over 1000 steps",
    )
    parser.add_argument("--variational-steps", type=int, default=2000)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.paper_floor:
        args.floor = None
    model = Model.default().changed(
        sources=dict(frequency_floor_hz=args.floor), harmonic=dict(sparse_spectrum=args.sparse_spectrum)
    )
    provenance.record_run(model=model)
    inference = Inference(
        steps=args.max_steps,
        tolerance=args.tolerance,
        samples=args.samples,
        variational_steps=args.variational_steps,
    )
    run(
        args.steps_of_circle,
        model,
        inference,
        args.seed,
        minor_third=args.minor_third,
        lowest=args.lowest,
        highest=args.highest,
        whistle_floor=args.whistle_floor,
        mixed=args.mixed,
        chord=args.chord,
        only=args.only,
        exact=args.exact,
        list_only=args.list,
        start_index=args.start,
    )


if __name__ == "__main__":
    main()

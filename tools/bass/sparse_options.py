"""The relative-pitch-prior options (sparse spectra, a lower frequency floor) for the milestone (a)
and (b) tools: their flags, and the ``Model`` changes they make. Scoring each start's mode on
its own (design relative-pitch-prior P14) is ``sonore_infer.modes``, re-exported here."""

from sonore_infer.modes import evaluate_modes, mode_lines, with_sparse_starts
from sonore_infer.scene import FREQUENCY_FLOOR_HZ

__all__ = ["evaluate_modes", "mode_lines", "with_sparse_starts"]


def add_arguments(parser):
    parser.add_argument(
        "--sparse-spectrum",
        action="store_true",
        help="harmonics may be absent; each start is scored separately (design relative-pitch-prior P10)",
    )
    parser.add_argument(
        "--floor",
        type=float,
        default=FREQUENCY_FLOOR_HZ,
        help="lowest f0 and whistle frequency [Hz] (design relative-pitch-prior P12; default %(default)g)",
    )
    parser.add_argument(
        "--paper-floor",
        action="store_true",
        help="Table A.2's floor (3 ERB number, 87.5 Hz) instead of --floor, as runs before 2026-11-06",
    )


def model_options(args):
    """The ``Model.changed`` arguments these options set: the sources' floor and sparse spectra."""
    return dict(
        sources=dict(frequency_floor_hz=floor(args)), harmonic=dict(sparse_spectrum=args.sparse_spectrum)
    )


def floor(args):
    """The sources' ``frequency_floor_hz``: None (Table A.2's) with ``--paper-floor``."""
    return None if args.paper_floor else args.floor


def describe(args):
    """The options for a run's header line."""
    return describe_sources(args.sparse_spectrum, floor(args))


def describe_sources(sparse_spectrum, frequency_floor_hz):
    """The sparse-spectrum and floor options for a run's header line."""
    spectrum = ", sparse spectra" if sparse_spectrum else ""
    if frequency_floor_hz is None:
        return spectrum + ", frequency floor 87.5 Hz (Table A.2)"
    return spectrum + f", frequency floor {frequency_floor_hz:g} Hz"

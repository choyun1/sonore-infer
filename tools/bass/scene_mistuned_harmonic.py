"""Milestone (a)'s full model re-run through ``sonore_infer.scene``, as its test.

Does what ``tools/bass/compare_mistuned_harmonic.py --trajectories
--harmonic-timing inferred --whistle-timing inferred`` does (same
initializations, step sizes, parameter order and random draws) and prints
the same table, so the two outputs can be compared line by line.

    python tools/bass/scene_mistuned_harmonic.py --f0 200 --harmonic 3

With ``--sparse-spectrum``, the option of design
relative-pitch-prior: each start with the mistuned harmonic 30 dB down gets a
twin with it marked absent, the one-source hypothesis gets such a start too,
and each start is scored on its own (``sparse_options.py``).

With ``--correlogram`` (design timing-likelihood, T2 and T5), the likelihood
gets a second term on a correlogram (``autocorrelation`` is T2 (A1),
``yin`` T2 (A2), ``linear`` the unrectified control of T3) with SD
``--sigma-r``. Each start is then fitted on the cochleagram alone first, and
the fit with both terms continues from there (T7). ``--cochleagram
gammatone`` uses true gammatone filters instead of BASS's FFT cochleagram
(T4).

``--two-source-start direct`` skips that warm start for the harmonic-plus-
whistle starts only, so their fit with both terms begins with the whistle at
the mistuned frequency; ``--report-fits`` prints, under each row, every
start's final log likelihood and log joint and its whistle frequency and
level (the in-tune check of T01).

The experiment's code is ``sonore_infer.recipes.mistuned_harmonic``; this
tool is its command line, and ``python -m sonore_infer run A08`` runs it as
recipe A08.
"""

import argparse

import sparse_options

from sonore_infer import provenance
from sonore_infer.model import Model
from sonore_infer.recipes import Inference
from sonore_infer.recipes.mistuned_harmonic import (  # noqa: F401  (re-exported for tools/samples)
    TIMING,
    fit_lines,
    run,
    status,
    variational_columns,
    warm_start,
)
from sonore_infer.stimuli import mistuned_harmonic as mh


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--f0", type=float, default=200.0)
    parser.add_argument("--harmonic", type=int, default=3)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument(
        "--tolerance",
        type=float,
        help="stop a fit once its log joint has risen by less than this over the last 1000 steps "
        "(--steps is then a maximum)",
    )
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument(
        "--variational-steps",
        type=int,
        default=0,
        help="also estimate the evidence by variational inference with this many steps (extra columns)",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="seed for the evidence's sampling (fits are deterministic)"
    )
    parser.add_argument("--percents", type=float, nargs="+", default=list(mh.MISTUNING_PERCENTS))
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
    parser.add_argument(
        "--cochleagram",
        choices=["fft", "gammatone"],
        default="fft",
        help="BASS's FFT cochleagram (default) or true gammatone filters (design timing-likelihood T4)",
    )
    parser.add_argument(
        "--correlogram",
        choices=["none", "autocorrelation", "yin", "linear"],
        default="none",
        help="add a correlogram term to the likelihood (design timing-likelihood T2, T3)",
    )
    parser.add_argument(
        "--two-source-start",
        choices=["warm", "direct"],
        default="warm",
        help="with --correlogram: warm-start the harmonic-plus-whistle fits on the cochleagram alone "
        "(default), or fit them with both terms from the start",
    )
    parser.add_argument("--report-fits", action="store_true", help="print each start's fit under its row")
    parser.add_argument(
        "--sigma-r", type=float, default=1.0, help="SD of the correlogram term (design timing-likelihood T5)"
    )
    args = parser.parse_args()
    if args.correlogram != "none" and (args.sparse_spectrum or args.dominance):
        parser.error("--correlogram is not combined with --sparse-spectrum or --dominance")
    model = (
        Model.default()
        .changed(
            ear=dict(filters=args.cochleagram, threshold_floor=args.threshold_floor),
            noise=dict(dominance=args.dominance, correlogram=args.correlogram, sigma_r=args.sigma_r),
            sources=dict(infer_kernel=args.infer_kernel),
        )
        .changed(**sparse_options.model_options(args))
    )
    provenance.record_run(model=model)
    inference = Inference(
        steps=args.steps,
        tolerance=args.tolerance,
        samples=args.samples,
        variational_steps=args.variational_steps,
    )
    run(
        args.f0,
        args.harmonic,
        args.percents,
        model,
        inference,
        args.seed,
        two_source_start=args.two_source_start,
        report_fits=args.report_fits,
    )


if __name__ == "__main__":
    main()

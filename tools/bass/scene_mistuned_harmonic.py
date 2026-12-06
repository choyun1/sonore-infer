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
"""

import argparse
import sys
import time

import sparse_options
import torch

from sonore_infer import provenance
from sonore_infer.cochleagram import Cochleagram, FFTCochleagram
from sonore_infer.correlogram import Correlogram, WithCorrelogram
from sonore_infer.erb import erb_to_freq
from sonore_infer.fit import fit as fit_params
from sonore_infer.hearing import dominance_sigma
from sonore_infer.scene import Harmonic, Scene, SceneTiming, Whistle, evaluate
from sonore_infer.stimuli import mistuned_harmonic as mh

TIMING = SceneTiming(fs=mh.FS, total_duration=mh.DURATION + 2 * mh.PADDING, ramp=mh.RAMP)


def status(prefix):
    """A ``report`` for ``evaluate`` that writes progress to stderr (read by tools/run_seeds.py)."""
    return lambda message: print(f"status: {prefix}: {message}", file=sys.stderr, flush=True)


def variational_columns(r1, r2):
    v1, v2 = r1.variational, r2.variational
    return (
        f"  {v1.elbo:10.1f}  {v1.importance:11.1f}  {v1.effective_sample_size:7.0f}"
        f"  {v2.elbo:10.1f}  {v2.importance:11.1f}  {v2.effective_sample_size:7.0f}"
        f"  {r2.log_posterior_elbo - r1.log_posterior_elbo:13.1f}"
        f"  {r2.log_posterior_variational - r1.log_posterior_variational:14.1f}"
    )


def fit_lines(name, scene, result, args):
    """One line per start of ``result``: log likelihood, log joint, and the whistle's frequency and level."""
    lines = []
    for index, start in enumerate(result.fits or [result.fit]):
        params = start.params
        log_joint = start.log_likelihood + float(scene.log_prior(params))
        text = f"         fit {name} start {index}: log likelihood {start.log_likelihood:.1f}"
        text += f", log joint {log_joint:.1f}"
        h = params["h0.spectrum_db"][args.harmonic - 1]
        text += f", mistuned harmonic {float(h):.1f} dB"
        if "w0.freq_mean" in params:
            freq = float(erb_to_freq(params["w0.freq_mean"]))
            text += f", whistle {freq:.1f} Hz at {float(params['w0.level_mean']):.1f} dB"
        lines.append(text)
    return lines


def warm_start(scene, init, observed, cochleagram, args, report):
    """Fit ``init`` on the cochleagram alone, as the start of the fit with
    both terms (design timing-likelihood T7)."""
    limit = (
        f"up to {args.steps} steps, stopping at a rise under {args.tolerance}"
        if args.tolerance
        else f"{args.steps} steps"
    )
    report(f"warm start on the cochleagram alone (Adam, {limit})")
    return fit_params(
        scene.render,
        init,
        observed,
        cochleagram,
        learning_rates=scene.learning_rates(),
        steps=args.steps,
        log_prior=scene.log_prior,
        patience=1000 if args.tolerance else None,
        tolerance=args.tolerance if args.tolerance else 1.0,
    ).params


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
    provenance.record_run()
    dtype = torch.float64
    level_cochleagram = (FFTCochleagram if args.cochleagram == "fft" else Cochleagram)(
        threshold_floor=args.threshold_floor
    )
    sigma_db = dominance_sigma(level_cochleagram.cfs) if args.dominance else 10.0
    if args.correlogram != "none" and (args.sparse_spectrum or args.dominance):
        parser.error("--correlogram is not combined with --sparse-spectrum or --dominance")
    if args.correlogram == "none":
        cochleagram, timing_term = level_cochleagram, None
    else:
        timing_term = Correlogram(
            Cochleagram(threshold_floor=args.threshold_floor),
            measure="yin" if args.correlogram == "yin" else "autocorrelation",
            rectify=args.correlogram != "linear",
        )
        cochleagram = WithCorrelogram(level_cochleagram, timing_term, sigma_r=args.sigma_r)
    harmonic = Harmonic(
        "h0",
        len(mh.harmonic_numbers(args.f0)),
        infer_kernel=args.infer_kernel,
        **sparse_options.harmonic_options(args),
    )
    whistle = Whistle("w0", infer_kernel=args.infer_kernel, **sparse_options.whistle_options(args))
    one = Scene((harmonic,), TIMING)
    two = Scene((harmonic, whistle), TIMING)
    timing = dict(onset=mh.PADDING, duration=mh.DURATION, dtype=dtype)
    print(
        f"f0 {args.f0:g} Hz, harmonic {args.harmonic} mistuned; "
        f"{args.steps} Adam steps"
        + (f" at most, stopping at a rise under {args.tolerance} over 1000" if args.tolerance else "")
        + f", {args.samples} samples, seed {args.seed}, "
        + ("fft-bass-gain" if args.cochleagram == "fft" else "gammatone")
        + " cochleagram, cosine phases, whistle timing inferred, trajectories, "
        "harmonic timing inferred (through sonore_infer.scene)"
        + (", GP sigma and lengthscale inferred" if args.infer_kernel else "")
        + sparse_options.describe(args)
        + (", threshold floor" if args.threshold_floor else "")
        + (", dominance" if args.dominance else "")
        + (
            f", {args.correlogram} correlogram term, sigma_r {args.sigma_r:g}"
            f" (lags to {timing_term.max_lag * 1000:g} ms every {timing_term.lag_step} samples)"
            if timing_term
            else ""
        )
        + (", two-source fits started directly" if args.two_source_start == "direct" else "")
    )
    print(
        f"log prior of structure: one source {one.structure_log_prior():.2f}, "
        f"two sources {two.structure_log_prior():.2f}"
    )
    print(
        "percent  logZ1_laplace  logZ1_is  ess1  logZ2_laplace  logZ2_is  ess2"
        "  log_odds_laplace  log_odds_is  seconds"
        + (
            "  logZ1_elbo  logZ1_vi_is  ess1_vi  logZ2_elbo  logZ2_vi_is  ess2_vi"
            "  log_odds_elbo  log_odds_vi_is"
            if args.variational_steps
            else ""
        )
    )
    for percent in args.percents:
        start = time.perf_counter()
        sound = mh.mistuned_harmonic_stimulus(args.f0, args.harmonic, percent)
        waveform = torch.tensor(sound.data[:, 0], dtype=dtype)
        observed = cochleagram(waveform)
        sigma = cochleagram.sigma(observed, waveform.shape[-1]) if timing_term else sigma_db
        base = harmonic.initial(TIMING, f0=args.f0, level_db=mh.COMPONENT_LEVEL_DB, **timing)
        mistuned_freq = args.harmonic * args.f0 + args.f0 * percent / 100
        inits = []
        for drop_db, whistle_db in [(30.0, 60.0), (6.0, 50.0)]:
            spectrum = base["h0.spectrum_db"].clone()
            spectrum[args.harmonic - 1] -= drop_db
            inits.append(
                base
                | {"h0.spectrum_db": spectrum}
                | whistle.initial(TIMING, freq=mistuned_freq, level_db=whistle_db, **timing)
            )
        one_inits = [base]
        if args.sparse_spectrum:
            dropped = base["h0.spectrum_db"].clone()
            dropped[args.harmonic - 1] -= 30.0
            one_inits = sparse_options.with_sparse_starts(one, [base, base | {"h0.spectrum_db": dropped}])
            inits = sparse_options.with_sparse_starts(two, inits)
        fit = sparse_options.evaluate_modes if args.sparse_spectrum else evaluate
        if timing_term:
            level_observed = level_cochleagram(waveform)
            one_inits = [
                warm_start(
                    one, init, level_observed, level_cochleagram, args, status(f"{percent:g}%, one source")
                )
                for init in one_inits
            ]
            inits = (
                inits
                if args.two_source_start == "direct"
                else [
                    warm_start(
                        two,
                        init,
                        level_observed,
                        level_cochleagram,
                        args,
                        status(f"{percent:g}%, harmonic plus whistle"),
                    )
                    for init in inits
                ]
            )
        generator = torch.Generator().manual_seed(args.seed)
        r1 = fit(
            one,
            one_inits,
            observed,
            cochleagram,
            steps=args.steps,
            n_samples=args.samples,
            generator=generator,
            variational_steps=args.variational_steps,
            tolerance=args.tolerance,
            sigma=sigma,
            report=status(f"{percent:g}%, one source"),
        )
        r2 = fit(
            two,
            inits,
            observed,
            cochleagram,
            steps=args.steps,
            n_samples=args.samples,
            generator=generator,
            variational_steps=args.variational_steps,
            tolerance=args.tolerance,
            sigma=sigma,
            report=status(f"{percent:g}%, harmonic plus whistle"),
        )
        e1, e2 = r1.evidence, r2.evidence
        odds_laplace = r2.log_posterior_laplace - r1.log_posterior_laplace
        odds_is = r2.log_posterior_importance - r1.log_posterior_importance
        print(
            f"{percent:7g}  {e1.laplace:13.1f}  {e1.importance:8.1f}  {e1.effective_sample_size:4.0f}"
            f"  {e2.laplace:13.1f}  {e2.importance:8.1f}  {e2.effective_sample_size:4.0f}"
            f"  {odds_laplace:16.1f}  {odds_is:11.1f}  {time.perf_counter() - start:7.1f}"
            + (variational_columns(r1, r2) if args.variational_steps else ""),
            flush=True,
        )
        if args.sparse_spectrum:
            for name, result in [("one source", r1), ("two sources", r2)]:
                print(f"         {name}:")
                print("\n".join(sparse_options.mode_lines(result, "           ")))
        if args.report_fits:
            print("\n".join(fit_lines("one", one, r1, args) + fit_lines("two", two, r2, args)), flush=True)
        if e1.floored_eigenvalues or e2.floored_eigenvalues:
            print(
                "         note: floored Hessian eigenvalues"
                f" H1 {e1.floored_eigenvalues}, H2 {e2.floored_eigenvalues}"
            )


if __name__ == "__main__":
    main()

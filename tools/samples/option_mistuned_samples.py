"""Sounds and cochleagrams for experiments P07, P10 and P13 (the mistuned harmonic with the
relative-pitch and hearing options): their Listen sections (design listening-samples V1 to V7).

For f0 ``--f0`` Hz with harmonic ``--harmonic`` mistuned by ``--percent`` %
of f0, fits both hypotheses (one harmonic source; a harmonic source plus a
whistle) exactly as ``tools/bass/scene_mistuned_harmonic.py`` does with the
same options (``--sparse-spectrum``, ``--floor``, ``--paper-floor``,
``--threshold-floor``, ``--dominance``) and its pages' budget (Adam up to
15000 steps, stopping at a rise under 0.5 over 1000; 2000 variational steps;
128 importance draws; seed 0). With sparse spectra each start is fitted and
scored on its own, and the rendered fit is the mode with the highest
variational log posterior. Writes into ``--out``: the stimulus; each
hypothesis's best fit, with each source alone for two sources; and
``--posterior-draws`` scenes picked by importance weight from that mode's
256 variational importance draws (V4). Pictures are the cochleagram the fit
used (with ``--threshold-floor``, floored at the threshold of hearing).

    python tools/samples/option_mistuned_samples.py --f0 200 --harmonic 2 --percent 15 \
        --sparse-spectrum --floor 30 --out results/sounds/P07
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from listening import Listening, posterior_draws

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / "bass"))

import scene_mistuned_harmonic as smh  # noqa: E402
import sparse_options  # noqa: E402

from sonore_infer.cochleagram import FFTCochleagram  # noqa: E402
from sonore_infer.hearing import dominance_sigma  # noqa: E402
from sonore_infer.scene import Harmonic, Scene, Whistle, evaluate  # noqa: E402
from sonore_infer.stimuli import mistuned_harmonic as mh  # noqa: E402

LOW_DB, HIGH_DB = 20.0, 80.0  # the cochleagram's floor, and 20 dB above a 60 dB component
DTYPE = torch.float64


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--f0", type=float, default=200.0)
    parser.add_argument("--harmonic", type=int, default=2)
    parser.add_argument("--percent", type=float, required=True)
    sparse_options.add_arguments(parser)
    parser.add_argument("--threshold-floor", action="store_true")
    parser.add_argument("--dominance", action="store_true")
    parser.add_argument("--posterior-draws", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cochleagram = FFTCochleagram(threshold_floor=args.threshold_floor)
    sigma = dominance_sigma(cochleagram.cfs) if args.dominance else 10.0
    listening = Listening(args.out, cochleagram, int(mh.FS), LOW_DB, HIGH_DB)
    harmonic = Harmonic("h0", len(mh.harmonic_numbers(args.f0)), **sparse_options.harmonic_options(args))
    whistle = Whistle("w0", **sparse_options.whistle_options(args))
    hypotheses = {"one": Scene((harmonic,), smh.TIMING), "two": Scene((harmonic, whistle), smh.TIMING)}
    timing = dict(onset=mh.PADDING, duration=mh.DURATION, dtype=DTYPE)
    start = time.perf_counter()
    tag = f"{args.f0:g}-h{args.harmonic}-{args.percent:g}pct"
    sound = mh.mistuned_harmonic_stimulus(args.f0, args.harmonic, args.percent)
    waveform = torch.tensor(sound.data[:, 0], dtype=DTYPE)
    observed = cochleagram(waveform)
    listening.write(f"{tag}-stimulus", f"stimulus, {args.percent:g}% mistuning", waveform)
    # the starts of tools/bass/scene_mistuned_harmonic.py, in its order
    base = harmonic.initial(smh.TIMING, f0=args.f0, level_db=mh.COMPONENT_LEVEL_DB, **timing)
    mistuned_freq = args.harmonic * args.f0 + args.f0 * args.percent / 100
    two_inits = []
    for drop_db, whistle_db in [(30.0, 60.0), (6.0, 50.0)]:
        spectrum = base["h0.spectrum_db"].clone()
        spectrum[args.harmonic - 1] -= drop_db
        two_inits.append(
            base
            | {"h0.spectrum_db": spectrum}
            | whistle.initial(smh.TIMING, freq=mistuned_freq, level_db=whistle_db, **timing)
        )
    one_inits = [base]
    if args.sparse_spectrum:
        dropped = base["h0.spectrum_db"].clone()
        dropped[args.harmonic - 1] -= 30.0
        one_inits = sparse_options.with_sparse_starts(
            hypotheses["one"], [base, base | {"h0.spectrum_db": dropped}]
        )
        two_inits = sparse_options.with_sparse_starts(hypotheses["two"], two_inits)
    fit = sparse_options.evaluate_modes if args.sparse_spectrum else evaluate
    generator = torch.Generator().manual_seed(0)
    results = {
        label: fit(
            hypotheses[label],
            inits,
            observed,
            cochleagram,
            steps=15000,
            n_samples=128,
            generator=generator,
            variational_steps=2000,
            tolerance=0.5,
            sigma=sigma,
            report=smh.status(label),
        )
        for label, inits in (("one", one_inits), ("two", two_inits))
    }
    odds = {
        name: getattr(results["two"], f"log_posterior_{name}")
        - getattr(results["one"], f"log_posterior_{name}")
        for name in ("laplace", "variational")
    }
    listening.note(
        f"{tag}: log odds two vs one source, Laplace {odds['laplace']:.1f}, "
        f"variational importance {odds['variational']:.1f}; {time.perf_counter() - start:.0f} s"
    )
    picker = torch.Generator().manual_seed(1)
    for label, result in results.items():
        scene = hypotheses[label]
        modes = getattr(result, "modes", [result])
        best = max(modes, key=lambda mode: mode.log_posterior_variational)
        if len(modes) > 1:
            listening.note(
                f"{tag} {label}: {len(modes)} modes, variational log posteriors "
                + ", ".join(f"{mode.log_posterior_variational:.1f}" for mode in modes)
                + "; the best is rendered"
            )
        mode = best.fit.params
        listening.write(f"{tag}-{label}-fit", f"best fit, {label}", scene.render(mode))
        if len(scene.sources) > 1:
            for source in scene.sources:
                listening.write(
                    f"{tag}-{label}-fit-{source.name}",
                    f"best fit, {label}: {source.name} alone",
                    source.render(mode, smh.TIMING),
                )
        draws, ess, distinct = posterior_draws(best.variational, args.posterior_draws, picker)
        listening.note(
            f"{tag} {label}: posterior draws picked from {best.variational.n_samples} variational importance "
            f"draws, effective sample size {ess:.1f}, {distinct} distinct"
        )
        for index, params in enumerate(draws):
            listening.write(
                f"{tag}-{label}-posterior-{index}", f"posterior draw {index}, {label}", scene.render(params)
            )
    listening.save()


if __name__ == "__main__":
    main()

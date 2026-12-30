"""Sounds and cochleagrams for experiment T01 (the mistuned harmonic with a correlogram
term in the likelihood): its Listen section (design listening-samples V1 to V7).

For f0 ``--f0`` Hz with harmonic ``--harmonic`` mistuned by ``--percent`` %
of f0, fits both hypotheses (one harmonic source; a harmonic source plus a
whistle) exactly as ``tools/bass/scene_mistuned_harmonic.py --cochleagram
gammatone`` does with the same ``--correlogram``, ``--sigma-r``,
``--steps`` and ``--tolerance`` (the starts, the warm start on the
cochleagram alone with a correlogram term, Laplace, and importance-sampling
evidence with 128 draws, seed 0), and writes into ``results/sounds/T01/``:
the stimulus; each hypothesis's best fit, and for two sources each source
alone; and ``--posterior-draws`` scenes picked by importance weight from the
128 importance draws (V4). Pictures are the gammatone cochleagram, the
likelihood's level term. Prior draws are not made here: the hypotheses
have A05's priors.

    python tools/samples/correlogram_samples.py --percent 3 --correlogram autocorrelation \
        --sigma-r 4 --steps 6000 --tolerance 0.5
    python tools/samples/correlogram_samples.py --percent 3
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

from sonore_infer.cochleagram import Cochleagram  # noqa: E402
from sonore_infer.correlogram import Correlogram, WithCorrelogram  # noqa: E402
from sonore_infer.scene import Harmonic, Scene, Whistle, evaluate  # noqa: E402
from sonore_infer.stimuli import mistuned_harmonic as mh  # noqa: E402

REPO = TOOLS.parent
LOW_DB, HIGH_DB = 20.0, 80.0  # the cochleagram's floor, and 20 dB above a 60 dB component
DTYPE = torch.float64


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--f0", type=float, default=200.0)
    parser.add_argument("--harmonic", type=int, default=1)
    parser.add_argument("--percent", type=float, required=True)
    parser.add_argument("--correlogram", choices=["none", "autocorrelation", "linear"], default="none")
    parser.add_argument("--sigma-r", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--tolerance", type=float, default=None)
    parser.add_argument("--posterior-draws", type=int, default=2)
    parser.add_argument("--out", type=Path, default=REPO / "results" / "sounds" / "T01")
    args = parser.parse_args()
    level_cochleagram = Cochleagram()
    if args.correlogram == "none":
        cochleagram, term = level_cochleagram, "baseline"
    else:
        timing_term = Correlogram(
            Cochleagram(), measure="autocorrelation", rectify=args.correlogram != "linear"
        )
        cochleagram = WithCorrelogram(level_cochleagram, timing_term, sigma_r=args.sigma_r)
        term = f"{'rectified' if args.correlogram == 'autocorrelation' else 'linear'}-sigma{args.sigma_r:g}"
    listening = Listening(args.out, level_cochleagram, int(mh.FS), LOW_DB, HIGH_DB)
    harmonic = Harmonic("h0", len(mh.harmonic_numbers(args.f0)))
    whistle = Whistle("w0")
    hypotheses = {"one": Scene((harmonic,), smh.TIMING), "two": Scene((harmonic, whistle), smh.TIMING)}
    timing = dict(onset=mh.PADDING, duration=mh.DURATION, dtype=DTYPE)
    start = time.perf_counter()
    stimulus_tag = f"{args.f0:g}-h{args.harmonic}-{args.percent:g}pct"
    tag = f"{stimulus_tag}-{term}"
    sound = mh.mistuned_harmonic_stimulus(args.f0, args.harmonic, args.percent)
    waveform = torch.tensor(sound.data[:, 0], dtype=DTYPE)
    observed = cochleagram(waveform)
    listening.write(f"{stimulus_tag}-stimulus", f"stimulus, {args.percent:g}% mistuning", waveform)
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
    inits = {"one": [base], "two": two_inits}
    sigma = 10.0
    if args.correlogram != "none":
        sigma = cochleagram.sigma(observed, waveform.shape[-1])
        level_observed = level_cochleagram(waveform)
        inits = {
            label: [
                smh.warm_start(
                    hypotheses[label], init, level_observed, level_cochleagram, args, smh.status(label)
                )
                for init in starts
            ]
            for label, starts in inits.items()
        }
    generator = torch.Generator().manual_seed(0)
    results = {
        label: evaluate(
            hypotheses[label],
            inits[label],
            observed,
            cochleagram,
            steps=args.steps,
            n_samples=128,
            generator=generator,
            tolerance=args.tolerance,
            sigma=sigma,
            report=smh.status(label),
        )
        for label in ("one", "two")
    }
    odds_laplace = results["two"].log_posterior_laplace - results["one"].log_posterior_laplace
    odds_is = results["two"].log_posterior_importance - results["one"].log_posterior_importance
    listening.note(
        f"{tag}: log odds two vs one source, Laplace {odds_laplace:.1f}, importance {odds_is:.1f}; "
        f"{time.perf_counter() - start:.0f} s"
    )
    picker = torch.Generator().manual_seed(1)
    for label, result in results.items():
        scene = hypotheses[label]
        mode = result.fit.params
        listening.write(f"{tag}-{label}-fit", f"best fit, {label}", scene.render(mode))
        if len(scene.sources) > 1:
            for source in scene.sources:
                listening.write(
                    f"{tag}-{label}-fit-{source.name}",
                    f"best fit, {label}: {source.name} alone",
                    source.render(mode, smh.TIMING),
                )
        draws, ess, distinct = posterior_draws(result.evidence, args.posterior_draws, picker)
        listening.note(
            f"{tag} {label}: posterior draws picked from {result.evidence.n_samples} importance draws, "
            f"effective sample size {ess:.1f}, {distinct} distinct"
        )
        for index, params in enumerate(draws):
            listening.write(
                f"{tag}-{label}-posterior-{index}", f"posterior draw {index}, {label}", scene.render(params)
            )
    listening.save_as(f"manifest-{tag}.txt")


if __name__ == "__main__":
    main()

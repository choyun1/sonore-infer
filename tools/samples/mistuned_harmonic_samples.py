"""Sounds and cochleagrams for experiment A05 (the mistuned harmonic, full model): its
Listen section (design listening-samples V1 to V7).

For f0 200 Hz with harmonic 1 mistuned by 0, 8 and 20% of f0 (below, at and
above A05's threshold of 8.2%), writes into ``results/sounds/A05/``:

- the stimulus;
- for each hypothesis (one harmonic source; a harmonic source plus a
  whistle), the scene at the best fit, fitted exactly as A05 fits it, and for
  the two-source hypothesis each source alone;
- for each hypothesis, ``--posterior-draws`` scenes picked by importance
  weight from the 128 draws of the importance-sampling evidence (V4);
- for each hypothesis, seeds 0 to 11 of its prior as one sheet of pictures,
  the first 3 also as sounds (V3);

each as a FLAC file and an SVG picture of its cochleagram, and
``manifest.txt``: one line per sound with its file, what it is, and the dB
it was turned down to fit full scale, and comment lines with each stimulus's
log odds and each hypothesis's effective sample size.

With ``--variational-steps`` (experiment A07: the same model with the
paper's variational evidence), each hypothesis's variational evidence is
estimated too, the manifest gives its log odds, and the posterior draws are
picked from its 256 importance draws instead. ``--infer-kernel`` (experiment
C01) makes each Gaussian process's sigma and lengthscale latents.

    python tools/samples/mistuned_harmonic_samples.py
    python tools/samples/mistuned_harmonic_samples.py --f0 100 --percents 0 20 30 \
        --variational-steps 2000 --out results/sounds/A07
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from listening import Listening, posterior_draws

from sonore_infer.cochleagram import FFTCochleagram
from sonore_infer.scene import Harmonic, Scene, SceneTiming, Whistle, evaluate
from sonore_infer.stimuli import mistuned_harmonic as mh

REPO = Path(__file__).resolve().parents[2]
TIMING = SceneTiming(fs=mh.FS, total_duration=mh.DURATION + 2 * mh.PADDING, ramp=mh.RAMP)
LOW_DB, HIGH_DB = 20.0, 80.0  # the cochleagram's floor, and 20 dB above a 60 dB component


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--f0", type=float, default=200.0)
    parser.add_argument("--harmonic", type=int, default=1)
    parser.add_argument("--percents", type=float, nargs="+", default=[0.0, 8.0, 20.0])
    parser.add_argument("--posterior-draws", type=int, default=2)
    parser.add_argument("--variational-steps", type=int, default=0)
    parser.add_argument(
        "--infer-kernel", action="store_true", help="infer each GP's sigma and lengthscale (C01)"
    )
    parser.add_argument("--out", type=Path, default=REPO / "results" / "sounds" / "A05")
    args = parser.parse_args()
    dtype = torch.float64
    cochleagram = FFTCochleagram()
    listening = Listening(args.out, cochleagram, int(mh.FS), LOW_DB, HIGH_DB)
    harmonic = Harmonic("h0", len(mh.harmonic_numbers(args.f0)), infer_kernel=args.infer_kernel)
    whistle = Whistle("w0", infer_kernel=args.infer_kernel)
    hypotheses = {"one": Scene((harmonic,), TIMING), "two": Scene((harmonic, whistle), TIMING)}

    for label, scene in hypotheses.items():
        listening.prior_sheet(label, scene)

    timing = dict(onset=mh.PADDING, duration=mh.DURATION, dtype=dtype)
    for percent in args.percents:
        start = time.perf_counter()
        tag = f"{args.f0:g}-h{args.harmonic}-{percent:g}pct"
        sound = mh.mistuned_harmonic_stimulus(args.f0, args.harmonic, percent)
        waveform = torch.tensor(sound.data[:, 0], dtype=dtype)
        observed = cochleagram(waveform)
        listening.write(f"{tag}-stimulus", f"stimulus, {percent:g}% mistuning", waveform)
        # the starts of tools/bass/scene_mistuned_harmonic.py, so the fits are A05's
        base = harmonic.initial(TIMING, f0=args.f0, level_db=mh.COMPONENT_LEVEL_DB, **timing)
        mistuned_freq = args.harmonic * args.f0 + args.f0 * percent / 100
        two_inits = []
        for drop_db, whistle_db in [(30.0, 60.0), (6.0, 50.0)]:
            spectrum = base["h0.spectrum_db"].clone()
            spectrum[args.harmonic - 1] -= drop_db
            two_inits.append(
                base
                | {"h0.spectrum_db": spectrum}
                | whistle.initial(TIMING, freq=mistuned_freq, level_db=whistle_db, **timing)
            )
        # one generator through both fits, seed 0, as in A05's script
        generator = torch.Generator().manual_seed(0)
        results = {
            label: evaluate(
                hypotheses[label],
                inits,
                observed,
                cochleagram,
                generator=generator,
                variational_steps=args.variational_steps,
            )
            for label, inits in (("one", [base]), ("two", two_inits))
        }
        log_odds = results["two"].log_posterior_laplace - results["one"].log_posterior_laplace
        listening.note(f"{tag}: log odds two vs one source (Laplace) {log_odds:.1f}")
        if args.variational_steps:
            log_odds = results["two"].log_posterior_variational - results["one"].log_posterior_variational
            listening.note(f"{tag}: log odds two vs one source (variational importance) {log_odds:.1f}")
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
                        source.render(mode, TIMING),
                    )
            source = result.variational if args.variational_steps else result.evidence
            draws, ess, distinct = posterior_draws(source, args.posterior_draws, picker)
            listening.note(
                f"{tag} {label}: posterior draws picked from {source.n_samples} importance draws, "
                f"effective sample size {ess:.1f}, {distinct} distinct"
            )
            for index, params in enumerate(draws):
                listening.write(
                    f"{tag}-{label}-posterior-{index}",
                    f"posterior draw {index}, {label}",
                    scene.render(params),
                )
        print(f"{tag}: {time.perf_counter() - start:.0f} s", flush=True)
    listening.save()


if __name__ == "__main__":
    main()

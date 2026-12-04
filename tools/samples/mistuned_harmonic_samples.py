"""Sounds and spectrograms for experiment A05 (the mistuned harmonic, full model), the pilot of
the listening sections (docs/design/listening-samples.md).

For f0 200 Hz with harmonic 1 mistuned by 0, 8 and 20% of f0 (below, at and
above A05's threshold of 8.2%), writes into ``results/sounds/A05/``:

- the stimulus;
- for each hypothesis (one harmonic source; a harmonic source plus a
  whistle), the scene at the best fit, fitted exactly as A05 fits it, and for
  the two-source hypothesis each source alone;
- for each hypothesis, ``--posterior-draws`` scenes drawn from the
  approximate posterior that the importance-sampling evidence uses (see
  :func:`posterior_draws`);
- for each hypothesis, ``--prior-sheet`` scenes drawn from the prior with the
  hypothesis's sources, seeds 0, 1, ..., not chosen, as one sheet of
  pictures, the first ``--prior-draws`` of them also as sounds;

each as a WAV file and an SVG picture of its cochleagram, and
``manifest.txt``: one line per sound with its file, what it is, and the dB
it was turned down to fit full scale.

    python tools/samples/mistuned_harmonic_samples.py
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from sound_files import write_contact_sheet, write_spectrogram, write_wav

from sonore_infer.cochleagram import FFTCochleagram
from sonore_infer.evidence import flatten
from sonore_infer.scene import Harmonic, Scene, SceneTiming, Whistle, _Recorder, evaluate
from sonore_infer.stimuli import mistuned_harmonic as mh

REPO = Path(__file__).resolve().parents[2]
TIMING = SceneTiming(fs=mh.FS, total_duration=mh.DURATION + 2 * mh.PADDING, ramp=mh.RAMP)
LOW_DB, HIGH_DB = 20.0, 80.0  # the cochleagram's floor, and 20 dB above a 60 dB component


def prior_params(scene: Scene, seed: int) -> dict[str, torch.Tensor]:
    """The parameters of ``scene``'s sources drawn from their prior, with ``seed``."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        recorder = _Recorder()
        for source in scene.sources:
            source.program(recorder, scene.timing)
    return recorder.params


def posterior_draws(scene, mode, observed, cochleagram, n_draws, n_proposals, generator):
    """``n_draws`` parameter sets drawn from the importance-weighted Laplace proposal.

    The proposal is the Laplace Gaussian at ``mode`` that ``log_evidence``
    uses (Hessian eigenvalues below 1e-6 raised to 1e-6). ``n_proposals``
    draws are made from it and weighted by ``p(sound, theta) / q(theta)``, as
    for the importance-sampling evidence, and ``n_draws`` are picked from them
    with probability proportional to weight (sampling-importance-resampling).
    Returns the draws, the effective sample size of the weights, and how many
    distinct proposals were picked.
    """
    log_joint = scene.log_joint(observed, cochleagram)
    vector, unflatten = flatten({name: value.detach() for name, value in mode.items()})
    hessian = torch.autograd.functional.hessian(lambda flat: -log_joint(unflatten(flat)), vector)
    eigenvalues, eigenvectors = torch.linalg.eigh(0.5 * (hessian + hessian.T))
    scales = eigenvalues.clamp_min(1e-6).rsqrt()
    z = torch.randn(n_proposals, vector.numel(), generator=generator, dtype=vector.dtype)
    proposals = vector + (z * scales) @ eigenvectors.T
    # log q up to a constant shared by every proposal, which cancels on normalizing
    log_q = -0.5 * (z**2).sum(1)
    with torch.no_grad():
        log_p = []
        for proposal in proposals:
            try:
                log_p.append(log_joint(unflatten(proposal)))
            except ValueError:
                log_p.append(torch.tensor(-math.inf, dtype=vector.dtype))
        log_w = torch.stack(log_p) - log_q
    log_w = torch.where(torch.isfinite(log_w), log_w, torch.full_like(log_w, -math.inf))
    weights = torch.softmax(log_w, 0)
    ess = float(1.0 / (weights**2).sum())
    picked = torch.multinomial(weights, n_draws, replacement=True, generator=generator)
    return [unflatten(proposals[i]) for i in picked], ess, len(set(picked.tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--f0", type=float, default=200.0)
    parser.add_argument("--harmonic", type=int, default=1)
    parser.add_argument("--percents", type=float, nargs="+", default=[0.0, 8.0, 20.0])
    parser.add_argument("--prior-draws", type=int, default=3)
    parser.add_argument("--posterior-draws", type=int, default=2)
    parser.add_argument("--proposals", type=int, default=128, help="Laplace draws to resample from")
    parser.add_argument("--prior-sheet", type=int, default=12, help="prior draws shown as pictures only")
    parser.add_argument("--out", type=Path, default=REPO / "results" / "sounds" / "A05")
    args = parser.parse_args()
    dtype = torch.float64
    cochleagram = FFTCochleagram()
    fs = int(mh.FS)
    harmonic = Harmonic("h0", len(mh.harmonic_numbers(args.f0)))
    whistle = Whistle("w0")
    hypotheses = {"one": Scene((harmonic,), TIMING), "two": Scene((harmonic, whistle), TIMING)}
    manifest = []

    def write(name: str, what: str, waveform: torch.Tensor) -> None:
        waveform = waveform.detach()
        level = cochleagram(waveform).numpy()
        times = cochleagram.window_times(waveform.shape[-1])
        turned_down = write_wav(args.out / f"{name}.wav", waveform.numpy(), fs)
        write_spectrogram(args.out / f"{name}.svg", level, cochleagram.cfs, times, LOW_DB, HIGH_DB)
        manifest.append(f"{name}\t{what}\t{turned_down:.1f}")
        print(f"{name}: {what}" + (f" (turned down {turned_down:.1f} dB)" if turned_down else ""), flush=True)

    for hypothesis, scene in hypotheses.items():
        panels, failed = [], []
        for seed in range(args.prior_sheet):
            try:
                waveform = scene.render(prior_params(scene, seed))
            except ValueError:
                # a draw whose top harmonics pass the Nyquist frequency has no spectrum prior
                failed.append(seed)
                continue
            if seed < args.prior_draws:
                write(
                    f"prior-{hypothesis}-{seed}", f"prior draw, {hypothesis} source(s), seed {seed}", waveform
                )
            level = cochleagram(waveform).numpy()
            times = cochleagram.window_times(waveform.shape[-1])
            panels.append(
                write_spectrogram(None, level, cochleagram.cfs, times, LOW_DB, HIGH_DB, f"seed {seed}")
            )
        write_contact_sheet(args.out / f"prior-{hypothesis}-sheet.svg", panels)
        manifest.append(
            f"# prior-{hypothesis}-sheet: seeds 0 to {args.prior_sheet - 1}, not rendered: {failed}"
        )

    timing = dict(onset=mh.PADDING, duration=mh.DURATION, dtype=dtype)
    for percent in args.percents:
        start = time.perf_counter()
        tag = f"{args.f0:g}-h{args.harmonic}-{percent:g}pct"
        sound = mh.mistuned_harmonic_stimulus(args.f0, args.harmonic, percent)
        waveform = torch.tensor(sound.data[:, 0], dtype=dtype)
        observed = cochleagram(waveform)
        write(f"{tag}-stimulus", f"stimulus, {percent:g}% mistuning", waveform)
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
        generator = torch.Generator().manual_seed(0)
        results = {
            "one": evaluate(hypotheses["one"], [base], observed, cochleagram, generator=generator),
            "two": evaluate(hypotheses["two"], two_inits, observed, cochleagram, generator=generator),
        }
        log_odds = results["two"].log_posterior_laplace - results["one"].log_posterior_laplace
        manifest.append(f"# {tag}: log odds two vs one source (Laplace) {log_odds:.1f}")
        for hypothesis, result in results.items():
            scene = hypotheses[hypothesis]
            mode = result.fit.params
            write(f"{tag}-{hypothesis}-fit", f"best fit, {hypothesis} source(s)", scene.render(mode))
            if len(scene.sources) > 1:
                for source in scene.sources:
                    write(
                        f"{tag}-{hypothesis}-fit-{source.name}",
                        f"best fit, {hypothesis} sources: {source.name} alone",
                        source.render(mode, TIMING),
                    )
            draws, ess, distinct = posterior_draws(
                scene, mode, observed, cochleagram, args.posterior_draws, args.proposals, generator
            )
            manifest.append(
                f"# {tag} {hypothesis}: posterior draws picked from {args.proposals} proposals, "
                f"effective sample size {ess:.1f}, {distinct} distinct"
            )
            for index, params in enumerate(draws):
                try:
                    rendered = scene.render(params)
                except ValueError as error:
                    manifest.append(f"# {tag} {hypothesis} posterior draw {index} failed to render: {error}")
                    continue
                write(
                    f"{tag}-{hypothesis}-posterior-{index}",
                    f"posterior draw {index}, {hypothesis} source(s)",
                    rendered,
                )
        print(f"{tag}: log odds {log_odds:.1f}, {time.perf_counter() - start:.0f} s", flush=True)
    (args.out / "manifest.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

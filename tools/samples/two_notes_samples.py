"""Sounds and cochleagrams for experiment B04 (two simultaneous notes): its Listen
section (design listening-samples V1 to V7).

Three stimuli of milestone (b) (docs/design/milestone-b.md): the octave with
both notes together (0 ms) and with the upper note 240 ms late, where the model
hears one note at every asynchrony, and the just fifth at 0 ms, where it hears
two. For each, the hypotheses B04 compares, fitted exactly as
``tools/bass/compare_two_notes.py --variational-steps 2000 --seed 0`` fits them
(B02's run; B04's seed 0), keeping for "one" only the start that wins in
B02 (one@200 for the octave, one@100 for the fifth):

- the stimulus;
- per hypothesis, the best fit, and each source alone where there are several;
- per hypothesis, ``--posterior-draws`` scenes picked by importance weight
  from the variational evidence's 256 importance draws (V4);

and, with ``--priors``, seeds 0 to 11 of each hypothesis's prior as a sheet,
the first 3 also as sounds. Each part writes its own manifest, so the parts
can run as separate processes:

    python tools/samples/two_notes_samples.py --priors
    python tools/samples/two_notes_samples.py --stimulus octave-0
    python tools/samples/two_notes_samples.py --stimulus octave-240
    python tools/samples/two_notes_samples.py --stimulus fifth-0

The same for B01 (``--steps 3000 --variational-steps 0``: Laplace and
importance-sampling evidence only, posterior draws from the latter's 128
draws), B03 (``--sigma 5``: the likelihood SD at 5 dB) and C01
(``--infer-kernel``: each Gaussian process's sigma and lengthscale
inferred), with ``--out``.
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

import compare_two_notes as ctn  # noqa: E402

from sonore_infer.cochleagram import FFTCochleagram  # noqa: E402
from sonore_infer.model import Model  # noqa: E402
from sonore_infer.scene import evaluate  # noqa: E402
from sonore_infer.stimuli import two_notes as tn  # noqa: E402

REPO = TOOLS.parent
LOW_DB, HIGH_DB = 20.0, 80.0
STIMULI = {
    "octave-0": ({"interval": "octave", "asynchrony": 0.0}, ["one@200", "two"]),
    "octave-80": ({"interval": "octave", "asynchrony": 0.08}, ["one@200", "two"]),
    "octave-240": ({"interval": "octave", "asynchrony": 0.24}, ["one@200", "two"]),
    "fifth-0": ({"interval": "just_fifth", "asynchrony": 0.0}, ["one@100", "two", "whistles"]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stimulus", choices=list(STIMULI))
    parser.add_argument("--priors", action="store_true")
    parser.add_argument("--posterior-draws", type=int, default=2)
    parser.add_argument("--variational-steps", type=int, default=2000, help="0: no variational evidence")
    parser.add_argument("--steps", type=int, default=300, help="Adam steps per fit")
    parser.add_argument("--sigma", type=float, default=10.0, help="likelihood SD [dB]")
    parser.add_argument(
        "--infer-kernel", action="store_true", help="infer each GP's sigma and lengthscale (C01)"
    )
    parser.add_argument("--out", type=Path, default=REPO / "results" / "sounds" / "B04")
    args = parser.parse_args()
    cochleagram = FFTCochleagram()
    listening = Listening(args.out, cochleagram, int(tn.FS), LOW_DB, HIGH_DB)
    if args.priors:
        octave = {name: scene for name, scene, _ in ctn.hypotheses(STIMULI["octave-0"][0])}
        fifth = {name: scene for name, scene, _ in ctn.hypotheses(STIMULI["fifth-0"][0])}
        listening.prior_sheet("one", octave["one@200"])
        listening.prior_sheet("two", octave["two"])
        listening.prior_sheet("whistles", fifth["whistles"])
        listening.save_as("manifest-priors.txt")
        return
    condition, keep = STIMULI[args.stimulus]
    sound = tn.two_notes_stimulus(condition["interval"], condition["asynchrony"])
    waveform = torch.tensor(sound.data[:, 0], dtype=ctn.DTYPE)
    observed = cochleagram(waveform)
    tag = args.stimulus
    listening.write(f"{tag}-stimulus", f"stimulus, {ctn.label(condition)}", waveform)
    results = {}
    picker = torch.Generator().manual_seed(1)
    for name, scene, starts in ctn.hypotheses(
        condition, Model.default().changed(sources=dict(infer_kernel=args.infer_kernel))
    ):
        if name not in keep:
            continue
        begin = time.perf_counter()
        generator = torch.Generator().manual_seed(0)  # per hypothesis, as compare_two_notes.py
        result = evaluate(
            scene,
            starts,
            observed,
            cochleagram,
            generator=generator,
            variational_steps=args.variational_steps,
            steps=args.steps,
            sigma=args.sigma,
        )
        results[name] = result
        label = name.replace("@", "")
        variational = f"{result.variational.importance:.1f}" if args.variational_steps else "not made"
        listening.note(
            f"{tag} {name}: laplace {result.evidence.laplace:.1f}, "
            f"importance {result.evidence.importance:.1f}, variational {variational}, "
            f"structure {result.structure_log_prior:.2f}, {time.perf_counter() - begin:.0f} s"
        )
        mode = result.fit.params
        listening.write(f"{tag}-{label}-fit", f"best fit, {name}", scene.render(mode))
        if len(scene.sources) > 1:
            for source in scene.sources:
                listening.write(
                    f"{tag}-{label}-fit-{source.name}",
                    f"best fit, {name}: {source.name} alone",
                    source.render(mode, scene.timing),
                )
        source = result.variational if args.variational_steps else result.evidence
        kind = "variational importance" if args.variational_steps else "Laplace-proposal importance"
        draws, ess, distinct = posterior_draws(source, args.posterior_draws, picker)
        listening.note(
            f"{tag} {name}: posterior draws picked from {source.n_samples} "
            f"{kind} draws, effective sample size {ess:.1f}, {distinct} distinct"
        )
        for index, params in enumerate(draws):
            listening.write(
                f"{tag}-{label}-posterior-{index}", f"posterior draw {index}, {name}", scene.render(params)
            )
    one = next(name for name in results if name.startswith("one"))
    for name, result in results.items():
        if name != one:
            odds = result.log_posterior_laplace - results[one].log_posterior_laplace
            listening.note(f"{tag}: log odds {name} vs {one} (Laplace) {odds:.1f}")
            if args.variational_steps:
                odds = result.log_posterior_variational - results[one].log_posterior_variational
                listening.note(f"{tag}: log odds {name} vs {one} (variational) {odds:.1f}")
    listening.save_as(f"manifest-{tag}.txt")


if __name__ == "__main__":
    main()

"""Sounds and cochleagrams for experiments P01, P02, P05, and P06 (one Shepard tone): their
Listen sections (design listening-samples V1 to V7).

With ``--stimuli``: tones 1 to 10 with octave spacing (``--minor-third``:
minor-third spacing) as sounds and pictures; no fitting. Otherwise, for tone
``--step``, the hypotheses of ``tools/relative_pitch/one_tone.py`` whose
labels are given with ``--only`` (exact labels, as ``one_tone.py --list``
prints them), each fitted exactly as ``one_tone.py`` fits it with the same
``--minor-third``, ``--paper-floor``, ``--sparse-spectrum``, ``--mixed`` and ``--chord`` (Adam to
convergence, at most 15000 steps, stopping at a rise under 0.5 over 1000;
2000 variational steps and 128 importance draws; seed 0 for each start).
For a two-start hypothesis (sparse spectra) the start with the higher log
posterior is kept. Writes the best fit, each source alone when there are two
to four, and ``--posterior-draws`` scenes picked by importance weight from
the variational evidence's 128 importance draws (V4), with
``manifest-<tag>.txt``. With ``--priors``: seeds 0 to 11 of each ``--only``
hypothesis's prior, as sheets, the first 3 as sounds.

    python tools/samples/shepard_tone_samples.py --stimuli --out results/sounds/P01
    python tools/samples/shepard_tone_samples.py --step 1 --paper-floor --only harmonic@155.6 whistles×4 \
        --out results/sounds/P01
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import torch
from listening import Listening, posterior_draws

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / "relative_pitch"))

import one_tone  # noqa: E402

from sonore_infer.cochleagram import FFTCochleagram  # noqa: E402
from sonore_infer.model import Model  # noqa: E402
from sonore_infer.scene import FREQUENCY_FLOOR_HZ, evaluate  # noqa: E402
from sonore_infer.stimuli import shepard as sh  # noqa: E402

REPO = TOOLS.parent
LOW_DB, HIGH_DB = 20.0, 76.0  # the floor, and 20 dB above the envelope's 56 dB peak


def safe(label: str) -> str:
    """A hypothesis label as part of a file name: ASCII, no slashes."""
    label = re.sub(r"chord×(\d+)@.*", r"chord\1", label)
    return label.replace("×", "x").replace("/", "_").replace("@", "").replace("+", "-plus-")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stimuli", action="store_true")
    parser.add_argument("--priors", action="store_true")
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--minor-third", action="store_true")
    parser.add_argument("--paper-floor", action="store_true")
    parser.add_argument("--sparse-spectrum", action="store_true")
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--chord", action="store_true")
    parser.add_argument("--only", nargs="+", default=[])
    parser.add_argument("--start", type=int, help="fit only this start (1 or 2) of a two-start hypothesis")
    parser.add_argument("--posterior-draws", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    per_octave = 4 if args.minor_third else 1
    spacing = "minor-third" if args.minor_third else "octave"
    cochleagram = FFTCochleagram()
    listening = Listening(args.out, cochleagram, int(sh.FS), LOW_DB, HIGH_DB)
    if args.stimuli:
        for step in range(1, 11):
            sound = sh.single_tone(step, components_per_octave=per_octave)
            listening.write(
                f"tone{step}-stimulus",
                f"stimulus, tone {step}, {spacing} spacing",
                torch.tensor(sound.data[:, 0], dtype=one_tone.DTYPE),
            )
        listening.save_as("manifest-stimuli.txt")
        return
    floor = None if args.paper_floor else FREQUENCY_FLOOR_HZ
    lowest = floor or one_tone.PRIOR_LOW_HZ
    model = Model.default().changed(
        sources=dict(frequency_floor_hz=floor), harmonic=dict(sparse_spectrum=args.sparse_spectrum)
    )
    found = {
        label: (scene, starts)
        for label, scene, starts in one_tone.hypotheses(
            args.step, per_octave, lowest, 1300.0, 30.0, model, args.mixed, args.chord
        )
        if label in args.only
    }
    missing = set(args.only) - set(found)
    if missing:
        parser.error(f"no such hypotheses for tone {args.step}: {sorted(missing)}")
    if args.priors:
        for label, (scene, _) in found.items():
            listening.prior_sheet(safe(label), scene)
        listening.save_as("manifest-priors.txt")
        return
    sound = sh.single_tone(args.step, components_per_octave=per_octave)
    observed = cochleagram(torch.tensor(sound.data[:, 0], dtype=one_tone.DTYPE))
    picker = torch.Generator().manual_seed(1)
    for label, (scene, starts) in found.items():
        tag = f"tone{args.step}-{safe(label)}"
        best = None
        for index, start in enumerate(starts):
            if args.start and len(starts) > 1 and index + 1 != args.start:
                continue
            begin = time.perf_counter()
            result = evaluate(
                scene,
                [start],
                observed,
                cochleagram,
                steps=15000,
                tolerance=0.5,
                n_samples=128,
                generator=torch.Generator().manual_seed(0),
                variational_steps=2000,
                report=one_tone.status(f"{tag} start {index + 1}"),
            )
            v = result.variational
            listening.note(
                f"{tag} start {index + 1}: structure {result.structure_log_prior:.2f}, "
                f"log joint at mode {result.evidence.log_joint_at_mode:.1f}, "
                f"Laplace {result.evidence.laplace:.1f}, "
                f"ELBO {v.elbo:.1f}, variational importance {v.importance:.1f}, "
                f"{time.perf_counter() - begin:.0f} s"
            )
            if best is None or result.log_posterior_variational > best.log_posterior_variational:
                best = result
        mode = best.fit.params
        listening.write(f"{tag}-fit", f"best fit, tone {args.step}, {label}", scene.render(mode))
        if 1 < len(scene.sources) <= 4:
            for source in scene.sources:
                listening.write(
                    f"{tag}-fit-{source.name}",
                    f"best fit, tone {args.step}, {label}: {source.name} alone",
                    source.render(mode, one_tone.TIMING),
                )
        draws, ess, distinct = posterior_draws(best.variational, args.posterior_draws, picker)
        listening.note(
            f"{tag}: posterior draws picked from {best.variational.n_samples} variational importance draws, "
            f"effective sample size {ess:.1f}, {distinct} distinct"
        )
        for index, params in enumerate(draws):
            listening.write(
                f"{tag}-posterior-{index}",
                f"posterior draw {index}, tone {args.step}, {label}",
                scene.render(params),
            )
    listening.save_as(f"manifest-tone{args.step}-{'-'.join(safe(label) for label in args.only)}.txt")


if __name__ == "__main__":
    main()

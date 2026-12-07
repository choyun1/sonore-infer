"""Sounds and cochleagrams for experiment P03 (Shepard pairs, up or down): its Listen
section (design listening-samples V1 to V7).

For one pair (``--first``, ``--second``) and one hypothesis family
(``--hypothesis``: ``harmonic up``, ``harmonic down``, ``whistles up`` or
``whistles down``), fitted exactly as P03 fits it
(``tools/relative_pitch/pair.py --sparse-spectrum --floor 30``, seed 0),
writes into ``results/sounds/P03/``:

- the stimulus (with ``harmonic up`` only);
- the best fit (a whistle hypothesis's whistles are not written one by one:
  there are up to 11);
- ``--posterior-draws`` scenes picked by importance weight from the
  variational evidence's importance draws (V4);

and ``manifest-<pair>-<hypothesis>.txt`` with the evidence and the fitted
shift (second tone's mean f0 or whistle frequency minus the first's, in ERB
number; positive is up). With ``--priors`` instead, seeds 0 to 11 of each
family's prior (for pair 1 to 2) as sheets, the first 3 also as sounds.
With ``--octave k`` (experiment P08) the harmonic hypothesis starts the first
tone's f0 k octaves from P03's reading, as ``pair.py --octave k``; the stimulus
is then written only with ``--stimulus``. ``--threshold-floor`` and
``--dominance`` are ``pair.py``'s options (experiment P09's last sections).

    python tools/samples/shepard_pair_samples.py --priors
    python tools/samples/shepard_pair_samples.py --first 1 --second 2 --hypothesis "harmonic up"
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from listening import Listening, posterior_draws

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / "relative_pitch"))

import pair  # noqa: E402

from sonore_infer.cochleagram import FFTCochleagram  # noqa: E402
from sonore_infer.hearing import dominance_sigma  # noqa: E402
from sonore_infer.model import Model  # noqa: E402
from sonore_infer.scene import evaluate  # noqa: E402
from sonore_infer.stimuli import shepard as sh  # noqa: E402

REPO = TOOLS.parent
LOW_DB, HIGH_DB = 20.0, 80.0
FLOOR_HZ, WHISTLE_FLOOR_DB = 30.0, 30.0


def hypotheses(first, second, octave=0):
    model = Model.default().changed(
        sources=dict(frequency_floor_hz=FLOOR_HZ), harmonic=dict(sparse_spectrum=True)
    )
    return pair.hypotheses(
        first, second, None, model, WHISTLE_FLOOR_DB, octave=octave, harmonic_only=octave != 0
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--second", type=int, default=2)
    parser.add_argument(
        "--hypothesis", choices=["harmonic up", "harmonic down", "whistles up", "whistles down"]
    )
    parser.add_argument(
        "--octave", type=int, default=0, help="the first tone's f0 this many octaves from the reading (P08)"
    )
    parser.add_argument("--threshold-floor", action="store_true", help="as pair.py (P09's options)")
    parser.add_argument("--dominance", action="store_true", help="as pair.py (P09's options)")
    parser.add_argument("--stimulus", action="store_true", help="write the stimulus whatever the hypothesis")
    parser.add_argument("--priors", action="store_true")
    parser.add_argument("--posterior-draws", type=int, default=2)
    parser.add_argument("--variational-steps", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=REPO / "results" / "sounds" / "P03")
    args = parser.parse_args()
    cochleagram = FFTCochleagram(threshold_floor=args.threshold_floor)
    sigma = dominance_sigma(cochleagram.cfs, 10.0) if args.dominance else 10.0
    listening = Listening(args.out, cochleagram, int(sh.FS), LOW_DB, HIGH_DB)
    if args.priors:
        for label, scene, _, _ in hypotheses(1, 2):
            if label.endswith(" up") or " up " in label:
                listening.prior_sheet(label.split()[0].split("×")[0], scene)
        listening.save_as("manifest-priors.txt")
        return
    tag = f"{args.first}-{args.second}"
    sound = sh.pair(args.first, args.second)
    waveform = torch.tensor(sound.data[:, 0], dtype=pair.DTYPE)
    observed = cochleagram(waveform)
    family, direction = args.hypothesis.split()
    if (args.hypothesis == "harmonic up" and not args.octave) or args.stimulus:
        steps = sh.steps_clockwise(args.first, args.second)
        listening.write(
            f"{tag}-stimulus",
            f"stimulus, tone {args.first} then tone {args.second} ({steps} steps clockwise)",
            waveform,
        )
    label, scene, start, names = next(
        h
        for h in hypotheses(args.first, args.second, args.octave)
        if h[0].startswith(family) and h[0].split()[-1 if family == "whistles" else 1] == direction
    )
    begin = time.perf_counter()
    result = evaluate(
        scene,
        [start],
        observed,
        cochleagram,
        steps=15000,
        tolerance=0.5,
        generator=torch.Generator().manual_seed(0),
        variational_steps=args.variational_steps,
        sigma=sigma,
        report=lambda message: print(f"status: {tag} {label}: {message}", file=sys.stderr, flush=True),
    )
    mode = result.fit.params
    name = f"{family}-{direction}" + (f"-octave{args.octave:+d}" if args.octave else "")
    listening.note(
        f"{tag} {label}: fit steps {len(result.fit.history) - 1}, elbo {result.variational.elbo:.1f}, "
        f"variational {result.variational.importance:.1f}, structure {result.structure_log_prior:.2f}, "
        f"shift {pair.shift(mode, names):.3f} ERB, {time.perf_counter() - begin:.0f} s"
    )
    listening.write(f"{tag}-{name}-fit", f"best fit, {label}", scene.render(mode))
    draws, ess, distinct = posterior_draws(
        result.variational, args.posterior_draws, torch.Generator().manual_seed(1)
    )
    listening.note(
        f"{tag} {label}: posterior draws picked from {result.variational.n_samples} "
        f"variational importance draws, effective sample size {ess:.1f}, {distinct} distinct"
        + ("" if draws else " (no draw has a finite weight, so none are written)")
    )
    for index, params in enumerate(draws):
        listening.write(
            f"{tag}-{name}-posterior-{index}", f"posterior draw {index}, {label}", scene.render(params)
        )
    listening.save_as(f"manifest-{tag}-{name}.txt")


if __name__ == "__main__":
    main()

"""Sounds and cochleagrams for experiments O01 and O02 (buildup of streaming, online): their
Listen sections (design listening-samples V1 to V7).

With ``--stimuli``: the 6-triplet ABA sequences at 4 and 8 semitones
(``tools/online/online_buildup.py``'s stimuli: A at 500 Hz, 50 ms tones at
55 dB, 125 ms onset to onset, after 50 ms of silence), as sounds and
pictures; no fitting. With ``--hypothesis one`` or ``two``: that
hypothesis run online on the ``--semitones`` sequence with the current
defaults of O02 (100 ms windows, 1 s lag, at most 2000 Adam steps per
window, patience 50, evidence every 0.5 s and at each triplet's end, past
summarized), and the scene at the last window rendered, with each stream
alone for two streams. The online run keeps no importance draws (its
evidence is a Laplace estimate per window, made for the log odds only), so
there are no posterior draws (design V4 cannot apply). With ``--priors``:
seeds 0 to 11 of each hypothesis's prior, with the 8 semitone sequence's
sources, as sheets, the first 3 as sounds.

    python tools/samples/online_samples.py --stimuli
    python tools/samples/online_samples.py --priors
    python tools/samples/online_samples.py --semitones 4 --hypothesis one
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from listening import Listening

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / "online"))

import online_buildup as ob  # noqa: E402

from sonore_infer.cochleagram import FFTCochleagram  # noqa: E402
from sonore_infer.online import prefix_scene, run_online  # noqa: E402
from sonore_infer.stimuli import buildup as bu  # noqa: E402

REPO = TOOLS.parent
LOW_DB, HIGH_DB = 20.0, 75.0  # the floor, and 20 dB above the 55 dB tones
TRIPLETS = 6
TOTAL = bu.duration(TRIPLETS, ob.LEAD)


def stimulus(semitones: float) -> torch.Tensor:
    sound = bu.buildup_stimulus(TRIPLETS, semitones, lead=ob.LEAD)
    return torch.tensor(sound.data[:, 0], dtype=ob.DTYPE)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stimuli", action="store_true")
    parser.add_argument("--priors", action="store_true")
    parser.add_argument("--hypothesis", choices=["one", "two"])
    parser.add_argument("--semitones", type=float, default=8)
    parser.add_argument("--out", type=Path, default=REPO / "results" / "sounds" / "O01")
    args = parser.parse_args()
    cochleagram = FFTCochleagram()
    listening = Listening(args.out, cochleagram, int(bu.FS), LOW_DB, HIGH_DB)
    if args.stimuli:
        for semitones in (4, 8):
            listening.write(
                f"{semitones}st-stimulus", f"stimulus, {semitones} st, 6 triplets", stimulus(semitones)
            )
        listening.save_as("manifest-stimuli.txt")
        return
    if args.priors:
        specs = ob.hypotheses(8, TRIPLETS)
        for name in ("one", "two"):
            scene, _ = prefix_scene(specs[name], TOTAL, bu.FS, bu.RAMP)
            listening.prior_sheet(name, scene)
        listening.save_as("manifest-priors.txt")
        return
    name, semitones = args.hypothesis, args.semitones
    specs = ob.hypotheses(semitones, TRIPLETS)
    checkpoints = [round(bu.duration(n, ob.LEAD), 9) for n in range(1, TRIPLETS + 1)]
    grid = [round((k + 1) * 0.1, 9) for k in range(int(TOTAL / 0.1 + 1e-9))]
    every = [round((k + 1) * 0.5, 9) for k in range(int(TOTAL / 0.5 + 1e-9))]
    begin = time.perf_counter()
    steps = run_online(
        stimulus(semitones),
        specs[name],
        cochleagram,
        fs=bu.FS,
        ramp=bu.RAMP,
        window=0.1,
        lag=1.0,
        steps=2000,
        patience=50,
        tolerance=1.0,
        heard=0.02,
        ends=sorted(set(grid) | set(checkpoints)),
        evidence_ends=sorted(set(every) | set(checkpoints)),
        summarize_past=True,
        report=lambda step: print(
            f"status: {semitones:g} st {name} {step.window.end:.2f} of {TOTAL:.2f} s",
            file=sys.stderr,
            flush=True,
        ),
    )
    final = steps[-1]
    scene, _ = prefix_scene(specs[name], TOTAL, bu.FS, bu.RAMP)
    tag = f"{semitones:g}st-{name}"
    listening.note(
        f"{tag}: log posterior {final.log_posterior:.2f} (structure {final.structure_log_prior:.2f}), "
        f"{time.perf_counter() - begin:.0f} s"
    )
    listening.write(
        f"{tag}-fit",
        f"online fit at the end of the sound, {semitones:g} st, {name}",
        scene.render(final.params),
    )
    if len(scene.sources) > 1:
        for source in scene.sources:
            listening.write(
                f"{tag}-fit-{source.name}",
                f"online fit at the end of the sound, {semitones:g} st, {name}: {source.name} alone",
                source.render(final.params, scene.timing),
            )
    listening.save_as(f"manifest-{tag}.txt")


if __name__ == "__main__":
    main()

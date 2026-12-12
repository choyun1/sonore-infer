"""Sounds and cochleagrams for experiment O03 (order effects: streaming reset after silence):
its Listen section (design listening-samples V1 to V7).

With ``--stimuli``: stimuli of ``tools/online/online_reset.py`` (the
studies as printed, after 50 ms of silence), as sounds and pictures, no
fitting: Beauvois & Meddis's inducer, 0, 2 or 8 s of silence, then the
ABAB test, and the test alone; Cusack et al.'s 10 s ABA- sequence at 4 and
6 semitones, 1 s of silence, then the first 4 s of another, and at 6
semitones with 5 s of silence. With ``--hypothesis one`` or ``two``: that
hypothesis run online on Beauvois & Meddis's test alone exactly as
``online_reset.py bm --silence none`` runs it (100 ms windows, 1 s lag, at
most 2000 Adam steps per window, patience 50, evidence every 0.5 s, past
summarized), and the scene at the last window rendered, with each stream
alone for two streams. The other stimuli take 6 to 23 hours per run on
Cho's PC (O03's Cost section), so they are given as stimuli only. The
online run keeps no importance draws, so there are no posterior draws
(design V4 cannot apply). With ``--priors``: seeds 0 to 11 of each
hypothesis's prior, with the test alone's sources, as sheets, the first 3
as sounds.

    python tools/samples/order_samples.py --stimuli
    python tools/samples/order_samples.py --priors
    python tools/samples/order_samples.py --hypothesis one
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

import online_reset as orr  # noqa: E402

from sonore_infer.cochleagram import FFTCochleagram  # noqa: E402
from sonore_infer.online import prefix_scene, run_online  # noqa: E402
from sonore_infer.stimuli import reset  # noqa: E402
from sonore_infer.stimuli.levels import FS  # noqa: E402

REPO = TOOLS.parent
LOW_DB, HIGH_DB = 20.0, 85.0  # the floor, and 20 dB above Beauvois & Meddis's 65 dB tones


def waveform(stimulus: reset.ResetStimulus) -> torch.Tensor:
    return torch.tensor(stimulus.sound.data[:, 0], dtype=orr.DTYPE)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stimuli", action="store_true")
    parser.add_argument("--priors", action="store_true")
    parser.add_argument("--hypothesis", choices=["one", "two"])
    parser.add_argument("--out", type=Path, default=REPO / "results" / "sounds" / "O03")
    args = parser.parse_args()
    cochleagram = FFTCochleagram()
    listening = Listening(args.out, cochleagram, int(FS), LOW_DB, HIGH_DB)
    if args.stimuli:
        for silence in (0.0, 2.0, 8.0):
            listening.write(
                f"bm-{silence:g}s-stimulus",
                f"stimulus, Beauvois & Meddis, {silence:g} s of silence",
                waveform(reset.beauvois_meddis(silence, lead=orr.LEAD)),
            )
        listening.write(
            "bm-alone-stimulus",
            "stimulus, Beauvois & Meddis, test alone",
            waveform(reset.beauvois_meddis(None, lead=orr.LEAD)),
        )
        for semitones, silence in ((4, 1.0), (6, 1.0), (6, 5.0)):
            listening.write(
                f"cusack-{semitones}st-{silence:g}s-stimulus",
                f"stimulus, Cusack et al., {semitones} st, {silence:g} s of silence",
                waveform(reset.cusack(silence, semitones, test_duration=4.0, lead=orr.LEAD)),
            )
        listening.save_as("manifest-stimuli.txt")
        return
    stimulus = reset.beauvois_meddis(None, lead=orr.LEAD)
    specs = orr.hypotheses(stimulus, restart=False)
    if args.priors:
        for name in ("one", "two"):
            scene, _ = prefix_scene(specs[name], stimulus.duration, FS, stimulus.ramp)
            listening.prior_sheet(name, scene)
        listening.save_as("manifest-priors.txt")
        return
    name = args.hypothesis
    begin = time.perf_counter()
    steps = run_online(
        waveform(stimulus),
        specs[name],
        cochleagram,
        fs=FS,
        ramp=stimulus.ramp,
        window=0.1,
        lag=1.0,
        steps=2000,
        patience=50,
        tolerance=1.0,
        heard=0.02,
        ends=orr.part_grid(0.0, stimulus.duration, 0.1),
        evidence_ends=orr.part_grid(0.0, stimulus.duration, 0.5),
        summarize_past=True,
        report=lambda step: print(
            f"status: {name} {step.window.end:.2f} of {stimulus.duration:.2f} s", file=sys.stderr, flush=True
        ),
    )
    final = steps[-1]
    scene, _ = prefix_scene(specs[name], stimulus.duration, FS, stimulus.ramp)
    tag = f"bm-alone-{name}"
    listening.note(
        f"{tag}: log posterior {final.log_posterior:.2f} (structure {final.structure_log_prior:.2f}), "
        f"{time.perf_counter() - begin:.0f} s"
    )
    listening.write(
        f"{tag}-fit", f"online fit at the end of the test alone, {name}", scene.render(final.params)
    )
    if len(scene.sources) > 1:
        for source in scene.sources:
            listening.write(
                f"{tag}-fit-{source.name}",
                f"online fit at the end of the test alone, {name}: {source.name} alone",
                source.render(final.params, scene.timing),
            )
    listening.save_as(f"manifest-{tag}.txt")


if __name__ == "__main__":
    main()

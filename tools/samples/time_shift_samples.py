"""Sounds and cochleagrams for experiment N03 (the starlings' time-shift task, online): its
Listen section (design listening-samples V1 to V7).

With ``--stimuli``: the four stimuli at the corners of N03's table (0 and 6
semitones, the target's B tone on time and 36 ms late), each 7.41 s, as
sounds and pictures, so the delay can be heard; no fitting. With
``--hypothesis one`` or ``two``: that hypothesis run online on the 6
semitone, 36 ms stimulus exactly as N03 runs it
(``tools/other_species/time_shift_online.py`` with its defaults: 100 ms
windows, 1 s lag, at most 2000 Adam steps per window, patience 50, evidence
every 0.5 s, past summarized), and the scene at the last window rendered,
with each stream alone for two streams. The online run keeps no
importance draws (its evidence is a Laplace estimate per window, made for
the log odds only), so there are no posterior draws (design V4 cannot
apply). With ``--priors``: seeds 0 to 11 of each hypothesis's prior, with
the 6 semitone, 36 ms stimulus's sources, as sheets, the first 3 as sounds.

    python tools/samples/time_shift_samples.py --stimuli
    python tools/samples/time_shift_samples.py --priors
    python tools/samples/time_shift_samples.py --hypothesis one
    python tools/samples/time_shift_samples.py --hypothesis two
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from listening import Listening

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / "other_species"))

import time_shift_online as tso  # noqa: E402

from sonore_infer.cochleagram import FFTCochleagram  # noqa: E402
from sonore_infer.online import prefix_scene, run_online  # noqa: E402
from sonore_infer.stimuli import time_shift as ts  # noqa: E402

REPO = TOOLS.parent
LOW_DB, HIGH_DB = 20.0, 85.0  # the floor, and 20 dB above the 65 dB tones
A_FREQ, TRIPLETS = 1000.0, 23
TOTAL = tso.LEAD + TRIPLETS * 4 * ts.ONSET_INTERVAL


def stimulus(semitones: float, delay_ms: float) -> torch.Tensor:
    sound = ts.time_shift_stimulus(
        A_FREQ,
        semitones,
        repeats=TRIPLETS,
        total_duration=TOTAL,
        lead=tso.LEAD,
        target=TRIPLETS - 1,
        delay=delay_ms / 1000,
    )
    return torch.tensor(sound.data[:, 0], dtype=tso.DTYPE)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stimuli", action="store_true")
    parser.add_argument("--priors", action="store_true")
    parser.add_argument("--hypothesis", choices=["one", "two"])
    parser.add_argument("--out", type=Path, default=REPO / "results" / "sounds" / "N03")
    args = parser.parse_args()
    cochleagram = FFTCochleagram()
    listening = Listening(args.out, cochleagram, int(ts.FS), LOW_DB, HIGH_DB)
    if args.stimuli:
        for semitones in (0, 6):
            for delay_ms in (0, 36):
                listening.write(
                    f"{semitones}st-{delay_ms}ms-stimulus",
                    f"stimulus, {semitones} st, target B {delay_ms} ms late",
                    stimulus(semitones, delay_ms),
                )
        listening.save_as("manifest-stimuli.txt")
        return
    specs = tso.hypotheses(A_FREQ, 6, TRIPLETS, 0.036)
    if args.priors:
        for name in ("one", "two"):
            scene, _ = prefix_scene(specs[name], TOTAL, ts.FS, ts.RAMP)
            listening.prior_sheet(name, scene)
        listening.save_as("manifest-priors.txt")
        return
    name = args.hypothesis
    waveform = stimulus(6, 36)
    ends = sorted({round((k + 1) * 0.1, 9) for k in range(int(TOTAL / 0.1 + 1e-9))} | {round(TOTAL, 9)})
    evidence_ends = sorted(
        {round((k + 1) * 0.5, 9) for k in range(int(TOTAL / 0.5 + 1e-9))} | {round(TOTAL, 9)}
    )
    begin = time.perf_counter()
    steps = run_online(
        waveform,
        specs[name],
        cochleagram,
        fs=ts.FS,
        ramp=ts.RAMP,
        window=0.1,
        lag=1.0,
        steps=2000,
        patience=50,
        tolerance=1.0,
        heard=0.02,
        ends=ends,
        evidence_ends=evidence_ends,
        summarize_past=True,
        report=lambda step: print(
            f"status: {name} {step.window.end:.1f} of {TOTAL:.1f} s", file=sys.stderr, flush=True
        ),
    )
    final = steps[-1]
    scene, _ = prefix_scene(specs[name], TOTAL, ts.FS, ts.RAMP)
    listening.note(
        f"6st-36ms {name}: log posterior {final.log_posterior:.2f} "
        f"(structure {final.structure_log_prior:.2f}), "
        f"{time.perf_counter() - begin:.0f} s"
    )
    listening.write(
        f"6st-36ms-{name}-fit", f"online fit at the end of the sound, {name}", scene.render(final.params)
    )
    if len(scene.sources) > 1:
        for source in scene.sources:
            listening.write(
                f"6st-36ms-{name}-fit-{source.name}",
                f"online fit at the end of the sound, {name}: {source.name} alone",
                source.render(final.params, scene.timing),
            )
    listening.save_as(f"manifest-6st-36ms-{name}.txt")


if __name__ == "__main__":
    main()

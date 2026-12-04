"""Sounds and cochleagrams for experiment C02 (ABA sequences, one stream or two): its
Listen section (design listening-samples V1 to V7).

For one stimulus (``--semitones``, ``--interval``) and one hypothesis
(``one``: one whistle source with all 12 tones; ``two``: one whistle for the
A tones and one for the B tones), fitted exactly as C02 fits it
(``tools/grammar/compare_aba.py --infer-kernel --variational-steps 2000 --seed 0``,
the one-stream fit with ``--steps 15000 --tolerance 0.5`` and the two-stream
fit with 300 steps), writes into ``results/sounds/C02/``:

- the stimulus (with ``--hypothesis one`` only);
  (every WAV file of these ends 0.1 s after the last tone; the pictures show
  the whole 3.1 s, and no fitted or drawn scene has sound after that point);
- the best fit, and for two streams each stream alone;
- ``--posterior-draws`` scenes picked by importance weight from the
  variational evidence's importance draws (V4);

and a manifest ``manifest-<stimulus>-<hypothesis>.txt`` with the evidence
estimates, so the two hypotheses can run as separate processes. With
``--priors`` instead, seeds 0 to 11 of each hypothesis's prior (for the 3 st,
83 ms stimulus's sources) as sheets, the first 3 also as sounds.

    python tools/samples/aba_samples.py --priors
    python tools/samples/aba_samples.py --semitones 3 --interval 0.083 --hypothesis one
    python tools/samples/aba_samples.py --semitones 3 --interval 0.083 --hypothesis two
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from listening import Listening, posterior_draws

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / "grammar"))

import compare_aba as ca  # noqa: E402

from sonore_infer.cochleagram import FFTCochleagram  # noqa: E402
from sonore_infer.scene import evaluate  # noqa: E402
from sonore_infer.stimuli import bistability as ab  # noqa: E402

REPO = TOOLS.parent
LOW_DB, HIGH_DB = 20.0, 90.0  # the floor, and 20 dB above the 70 dB tones


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--semitones", type=float, default=3.0)
    parser.add_argument("--interval", type=float, default=0.083, help="onset-to-onset [s]")
    parser.add_argument("--hypothesis", choices=["one", "two"])
    parser.add_argument("--priors", action="store_true")
    parser.add_argument("--posterior-draws", type=int, default=2)
    parser.add_argument("--variational-steps", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=REPO / "results" / "sounds" / "C02")
    args = parser.parse_args()
    cochleagram = FFTCochleagram()
    # WAV files end 0.1 s after the last tone (design listening-samples V6, size budget)
    last_end = max(onset for onset, _ in ab.tone_onsets(args.interval, lead=ca.LEAD)) + ab.TONE_DURATION
    listening = Listening(args.out, cochleagram, int(ab.FS), LOW_DB, HIGH_DB, sound_end=last_end + 0.1)
    scenes = {name: scene for name, scene, _ in ca.hypotheses(args.semitones, args.interval, True)}
    if args.priors:
        listening.prior_sheet("one", scenes["one"])
        listening.prior_sheet("two", scenes["two"])
        listening.save_as("manifest-priors.txt")
        return
    tag = f"{args.semitones:g}st-{1000 * args.interval:g}ms"
    sound = ab.bistability_stimulus(args.interval, args.semitones, lead=ca.LEAD)
    waveform = torch.tensor(sound.data[:, 0], dtype=ca.DTYPE)
    observed = cochleagram(waveform)
    if args.hypothesis == "one":
        listening.write(
            f"{tag}-stimulus", f"stimulus, {args.semitones:g} st, {1000 * args.interval:g} ms", waveform
        )
    name, scene, starts = next(
        h for h in ca.hypotheses(args.semitones, args.interval, True) if h[0] == args.hypothesis
    )
    begin = time.perf_counter()
    result = evaluate(
        scene,
        starts,
        observed,
        cochleagram,
        steps=15000 if name == "one" else 300,
        tolerance=0.5 if name == "one" else None,
        generator=torch.Generator().manual_seed(0),
        variational_steps=args.variational_steps,
        report=lambda message: print(f"status: {tag} {name}: {message}", file=sys.stderr, flush=True),
    )
    listening.note(
        f"{tag} {name}: fit steps {len(result.fit.history) - 1}, laplace {result.evidence.laplace:.1f}, "
        f"variational {result.variational.importance:.1f}, structure {result.structure_log_prior:.2f}, "
        f"log posterior (variational) {result.log_posterior_variational:.1f}, "
        f"{time.perf_counter() - begin:.0f} s"
    )
    mode = result.fit.params
    listening.write(f"{tag}-{name}-fit", f"best fit, {name}", scene.render(mode))
    if len(scene.sources) > 1:
        for source in scene.sources:
            listening.write(
                f"{tag}-{name}-fit-{source.name}",
                f"best fit, {name}: {source.name} alone",
                source.render(mode, scene.timing),
            )
    draws, ess, distinct = posterior_draws(
        result.variational, args.posterior_draws, torch.Generator().manual_seed(1)
    )
    listening.note(
        f"{tag} {name}: posterior draws picked from {result.variational.n_samples} "
        f"variational importance draws, effective sample size {ess:.1f}, {distinct} distinct"
    )
    for index, params in enumerate(draws):
        listening.write(
            f"{tag}-{name}-posterior-{index}", f"posterior draw {index}, {name}", scene.render(params)
        )
    listening.save_as(f"manifest-{tag}-{name}.txt")


if __name__ == "__main__":
    main()

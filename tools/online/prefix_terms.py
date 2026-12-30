"""Split the batch log odds of long identical-tone sequences into the model's parts.

``tools/online/prefix_batch.py`` found that batch fits of the 0-semitone buildup stimulus
(recipe O01) lean less toward one stream after about 20 s (docs/design/online-checks.md).
This tool refits the same prefixes the same way (Adam from the tones with
:class:`~sonore_infer.structured_hessian.WhistlePrior`, then
:func:`~sonore_infer.online.batch_laplace`, structured for these whistle scenes) and writes each
hypothesis's Laplace estimate as a sum of parts, all in nats, at the fitted values:

- ``likelihood``: log p(cochleagram | latents), how well the rendered sound matches;
- ``rhythm``: the log prior of the event timing: first onset, log durations, and log rests
  (each source's durations and rests have a normal-gamma prior whose mean and precision are
  integrated out, so a source whose rests repeat scores higher);
- ``freq_mean``, ``freq_deviation``, ``level_mean``, ``level_deviation``: the log prior of
  each Gaussian-process trajectory's mean and of its deviations on the 10 ms grid;
- ``width``: the Laplace estimate minus the log joint at the fit, i.e. the log volume of
  the posterior around the fit (n/2 log 2 pi - 1/2 log det H);
- ``structure``: the log prior of the number of sources and events.

The parts add up to the ``log_posterior`` of prefix_batch.py. ``--pattern abab`` uses the
same tones and onset interval (125 ms) but with no silent slot: A B A B, so that a single
stream's rests all repeat, as each of the two streams' do. Its "triplets" count 0.5 s
units, as the ABA- stimulus's do.

    python tools/online/prefix_terms.py --pattern aba --triplets 10 20 30 40 50 60 --jobs 4
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
import time
import traceback
from pathlib import Path

PARTS = (
    "likelihood",
    "rhythm",
    "freq_mean",
    "freq_deviation",
    "level_mean",
    "level_deviation",
    "width",
    "structure",
)
RHYTHM = ("onset", "log_duration", "log_rest")


def tones(pattern: str, triplets: int):
    """(onset [s], "A" or "B") of every tone: ABA- triplets or ABAB groups, 0.5 s each."""
    from sonore_infer.recipes import buildup
    from sonore_infer.stimuli import buildup as bu

    if pattern == "aba":
        return bu.tone_onsets(triplets, buildup.LEAD)
    names = ("A", "B", "A", "B")
    return [
        (buildup.LEAD + (4 * repeat + slot) * bu.ONSET_INTERVAL, names[slot])
        for repeat in range(triplets)
        for slot in range(4)
    ]


def job(pattern: str, triplets: int, hypothesis: str, steps: int, patience: int, out: str) -> str:
    """One fit, its Laplace estimate and its parts; writes its file and returns its result line."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    import sonore as so
    import torch

    from sonore_infer import provenance
    from sonore_infer.cochleagram import gaussian_log_likelihood
    from sonore_infer.fit import fit
    from sonore_infer.model import Model
    from sonore_infer.online import Tone, WhistleSpec, batch_laplace, prefix_scene
    from sonore_infer.recipes import buildup
    from sonore_infer.stimuli import buildup as bu
    from sonore_infer.stimuli.levels import sinusoid
    from sonore_infer.structured_hessian import WhistlePrior

    torch.set_num_threads(1)
    path = Path(out) / f"{pattern}_t{triplets}_{hypothesis}.txt"
    with path.open("w", encoding="utf-8") as stream:
        model = Model.default()
        start = time.time()
        print(provenance.run_line(provenance.run_record(None, model)), file=stream, flush=True)
        cochleagram = model.observation()
        end = round(bu.duration(triplets, buildup.LEAD), 9)
        freqs = bu.tone_freqs(0.0)
        onsets = tones(pattern, triplets)
        sounds = []
        for onset, name in onsets:
            tone = sinusoid(bu.TONE_DURATION, bu.FS, freqs[name], bu.TONE_LEVEL_DB)
            tone = tone.ramp(bu.RAMP, shape="cosine")
            sounds.append(tone.pad_to(tone.n_samples + round(onset * bu.FS), align="end"))
        sound = so.mix(sounds).pad_to(round(end * bu.FS))
        waveform = torch.tensor(sound.data[:, 0], dtype=torch.float64)
        observed = cochleagram(waveform)
        listed = [
            (Tone(onset, bu.TONE_DURATION, freqs[name], bu.TONE_LEVEL_DB), name) for onset, name in onsets
        ]
        spec = {
            "one": (WhistleSpec("w0", tuple(tone for tone, _ in listed)),),
            "two": (
                WhistleSpec("w0", tuple(tone for tone, name in listed if name == "A")),
                WhistleSpec("w1", tuple(tone for tone, name in listed if name == "B")),
            ),
        }[hypothesis]
        scene, init = prefix_scene(spec, end, bu.FS, bu.RAMP)
        assert scene is not None
        result = fit(
            scene.render,
            init,
            observed,
            cochleagram,
            learning_rates=scene.learning_rates(),
            steps=steps,
            log_prior=WhistlePrior(scene),
            patience=patience,
        )
        state = batch_laplace(scene, result.params, observed, cochleagram)
        laplace, floored = state.restricted(state.keys)
        params = {name: value.detach() for name, value in result.params.items()}
        parts = dict.fromkeys(PARTS, 0.0)
        with torch.no_grad():
            predicted = cochleagram(scene.render(params))
            parts["likelihood"] = float(gaussian_log_likelihood(observed, predicted, 10.0))
            for source in scene.sources:
                prefix = source.key("")

                def score(name, distribution, term, prefix=prefix):
                    value = params[name]
                    parameter = name[len(prefix) :]
                    part = "rhythm" if parameter in RHYTHM else parameter
                    parts[part] += float(distribution.log_prob(value).sum())
                    return value

                source.program(score, scene.timing, torch.float64)
        parts["width"] = laplace - state.peak
        parts["structure"] = scene.structure_log_prior()
        total = sum(parts.values())
        header = "parts: pattern  triplets  hypothesis  log_posterior  " + "  ".join(PARTS) + "  floored"
        print(header, file=stream)
        line = (
            f"parts: {pattern}  {triplets}  {hypothesis}  {laplace + parts['structure']:.4f}  "
            + "  ".join(f"{parts[part]:.4f}" for part in PARTS)
            + f"  {floored}"
        )
        print(line, file=stream, flush=True)
        joint = total - parts["width"] - parts["structure"]
        # the parts are recomputed here, so they must add up to the log joint the Laplace estimate used
        print(f"check: likelihood and prior parts minus log joint {joint - state.peak:.2e}", file=stream)
        print(provenance.end_line(start), file=stream, flush=True)
    return line


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pattern", choices=("aba", "abab"), default="aba")
    parser.add_argument("--triplets", type=int, nargs="+", default=[10, 20, 30, 40, 50, 60])
    parser.add_argument("--steps", type=int, default=10000, help="most Adam steps per fit")
    parser.add_argument(
        "--patience", type=int, default=200, help="a fit stops once it gains less than 1 over this many steps"
    )
    parser.add_argument("--jobs", type=int, default=1, help="fits run at once, one thread each")
    parser.add_argument("--out", default="runs/prefix_terms")
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    work = sorted(((n, h) for n in args.triplets for h in ("one", "two")), key=lambda item: -item[0])
    results: dict[tuple[int, str], list[float]] = {}
    failed = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(job, args.pattern, n, h, args.steps, args.patience, args.out): (n, h) for n, h in work
        }
        for future in concurrent.futures.as_completed(futures):
            n, h = futures[future]
            try:
                line = future.result()
            except Exception:  # report and go on, so one failure does not hide the others
                failed += 1
                print(f"FAILED: {n} triplets, {h}", flush=True)
                traceback.print_exc()
                continue
            print(line, flush=True)
            results[n, h] = [float(value) for value in line.split()[4:-1]]
    print("difference: two minus one, nats; triplets  log_posterior  " + "  ".join(PARTS))
    for n in sorted(args.triplets):
        if (n, "one") in results and (n, "two") in results:
            difference = [a - b for a, b in zip(results[n, "two"], results[n, "one"], strict=True)]
            print(f"difference: {n}  " + "  ".join(f"{value:.2f}" for value in difference), flush=True)
    if failed:
        print(f"{failed} job(s) failed; see the messages above", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

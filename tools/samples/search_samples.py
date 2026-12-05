"""Sounds and cochleagrams for experiment C03 (searching for the best hypothesis): its
Listen section (design listening-samples V1 to V7).

For one stimulus of ``tools/grammar/search_scene.py`` (same names, same
defaults: fits until the log joint rises by less than 0.5 over 1000 Adam
steps, 5 finalists with variational evidence of 2000 steps, seed 0), runs
the search and writes into ``results/sounds/C03/``: the stimulus; the best
fit of each finalist, in the search's final order, with each source alone
for the search's best; and ``--posterior-draws`` scenes of the best,
picked by importance weight from its variational evidence's 256 importance
draws (V4). The manifest lists each finalist's structure and log
posteriors. Prior draws are not made here: the search's sources have the
priors of the other scene-model pages (A05, B04, C02).

    python tools/samples/search_samples.py two:just_fifth:0.0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from listening import Listening, posterior_draws

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / "grammar"))

import search_scene as ss  # noqa: E402

from sonore_infer.cochleagram import FFTCochleagram  # noqa: E402
from sonore_infer.search import build, describe, search  # noqa: E402

REPO = TOOLS.parent
LOW_DB, HIGH_DB = 20.0, 80.0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stimulus")
    parser.add_argument("--posterior-draws", type=int, default=2)
    parser.add_argument("--high-db", type=float, default=HIGH_DB)
    parser.add_argument("--out", type=Path, default=REPO / "results" / "sounds" / "C03")
    args = parser.parse_args()
    cochleagram = FFTCochleagram()
    listening = Listening(args.out, cochleagram, ss.FS, LOW_DB, args.high_db)
    waveform, ramp = ss.stimulus(args.stimulus)
    tag = args.stimulus.replace(":", "-")
    listening.write(f"{tag}-stimulus", f"stimulus, {args.stimulus}", waveform)
    result = search(
        waveform,
        cochleagram,
        ramp,
        generator=torch.Generator().manual_seed(0),
        report=lambda message: print(f"status: {message}", file=sys.stderr, flush=True),
    )
    listening.note(f"{tag}: hypotheses fitted {result.n_fits}, {result.seconds:.0f} s")
    for rank, scored in enumerate(result.final):
        fit = scored.fitted
        scene, _ = build(scored.plan, scored.end, ss.FS, ramp, dtype=ss.DTYPE)
        variational = f"{fit.log_posterior_variational:.1f}" if fit.variational else "not made"
        listening.note(
            f"{tag} finalist {rank + 1}: {describe(scored.plan)}; Laplace {scored.screen:.1f}, "
            f"variational {variational}; {ss.fitted(scored, ramp)}"
        )
        params = fit.fit.params
        listening.write(
            f"{tag}-final-{rank + 1}-fit",
            f"finalist {rank + 1}, best fit: {describe(scored.plan)}",
            scene.render(params),
        )
        if rank > 0:
            continue
        if len(scene.sources) > 1:
            for index, source in enumerate(scene.sources):
                listening.write(
                    f"{tag}-final-1-fit-source{index}",
                    f"finalist 1, best fit: source {index} ({source.kind}) alone",
                    source.render(params, scene.timing),
                )
        if fit.variational:
            draws, ess, distinct = posterior_draws(
                fit.variational, args.posterior_draws, torch.Generator().manual_seed(1)
            )
            listening.note(
                f"{tag} finalist 1: posterior draws picked from {fit.variational.n_samples} variational "
                f"importance draws, effective sample size {ess:.1f}, {distinct} distinct"
            )
            for index, draw in enumerate(draws):
                listening.write(
                    f"{tag}-final-1-posterior-{index}",
                    f"finalist 1, posterior draw {index}",
                    scene.render(draw),
                )
    listening.save_as(f"manifest-{tag}.txt")


if __name__ == "__main__":
    main()

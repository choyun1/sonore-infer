"""Batch fits of the buildup stimulus cut at whole triplets, to check long online runs.

For each ``--triplets`` count, each hypothesis of recipe O01 (``one``: one whistle with
every tone; ``two``: the A tones and the B tones as two whistles) is fitted to the
stimulus's first ``n`` triplets from the tones (Adam on the log joint, as the ``batch``
column of ``tools/online/online_buildup.py``), then its Laplace estimate is taken with
every latent free. The log odds of two streams over one, with the structure prior, are
the batch answer to compare with the online run's log odds at the same triplet.

Two things make this affordable on 15-30 s prefixes, where the same steps through
:meth:`~sonore_infer.scene.Scene.log_prior` and
:func:`~sonore_infer.online.laplace`'s autograd Hessian would take weeks
(docs/design/online-checks.md):

- the fit's prior is :class:`~sonore_infer.structured_hessian.WhistlePrior`, which
  differs from the scene's log prior by a constant, so the fit moves the same way
  up to rounding, but whose gradient does not go back through a covariance factor
  with one row per 10 ms grid point;
- the Hessian is :func:`~sonore_infer.online.batch_laplace`'s, which for these whistle
  scenes is built from the scene's structure: the same matrix as autograd's up to rounding
  (tests/test_structured_hessian.py).

The reported log joint and Laplace estimate are computed with the scene's own log
prior, so they are on the same scale as the online run's.

    python tools/online/prefix_batch.py --semitones 0 --triplets 30 40 50 60 --jobs 6 --out runs/prefix_batch

Each (triplets, hypothesis) job writes ``<out>/t<triplets>_<hypothesis>.txt``; the
console shows each job's start and end, and at the end a table of log odds.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
import time
import traceback
from pathlib import Path


def job(semitones: float, triplets: int, hypothesis: str, steps: int, patience: int, out: str) -> str:
    """One fit and Laplace estimate; writes its file and returns its result line."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    import torch

    from sonore_infer import provenance
    from sonore_infer.fit import fit
    from sonore_infer.model import Model
    from sonore_infer.online import batch_laplace, prefix_scene
    from sonore_infer.recipes import buildup
    from sonore_infer.stimuli import buildup as bu
    from sonore_infer.structured_hessian import WhistlePrior

    torch.set_num_threads(1)
    path = Path(out) / f"t{triplets}_{hypothesis}.txt"
    with path.open("w", encoding="utf-8") as stream:
        model = Model.default()
        start = time.time()
        print(provenance.run_line(provenance.run_record(None, model)), file=stream, flush=True)
        cochleagram = model.observation()
        end = round(bu.duration(triplets, buildup.LEAD), 9)
        waveform = buildup.stimulus({"semitones": semitones, "triplets": triplets})
        observed = cochleagram(waveform[: round(end * bu.FS)])
        spec = buildup.whistle_specs(semitones, triplets)[hypothesis]
        scene, init = prefix_scene(spec, end, bu.FS, bu.RAMP)
        assert scene is not None
        began = time.perf_counter()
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
        fitted = time.perf_counter()
        state = batch_laplace(scene, result.params, observed, cochleagram)
        laplace, floored = state.restricted(state.keys)
        done = time.perf_counter()
        structure = scene.structure_log_prior()
        line = (
            f"result: {semitones:g}  {triplets}  {end:.3f}  {hypothesis}  {laplace + structure:.4f}"
            f"  {laplace:.4f}  {structure:.4f}  {state.peak:.4f}  {floored}  {len(state.keys)}"
            f"  {len(result.history) - 1}  {fitted - began:.0f}  {done - fitted:.0f}"
        )
        print(
            "result: semitones  triplets  end  hypothesis  log_posterior  laplace  structure  log_joint"
            "  floored  latents  steps  fit_seconds  laplace_seconds",
            file=stream,
        )
        print(line, file=stream, flush=True)
        print("history: " + " ".join(f"{value:.2f}" for value in result.history[::50]), file=stream)
        print(provenance.end_line(start), file=stream, flush=True)
    return line


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--semitones", type=float, default=0.0)
    parser.add_argument("--triplets", type=int, nargs="+", default=[30, 40, 50, 60])
    parser.add_argument("--hypotheses", nargs="+", default=["one", "two"])
    parser.add_argument("--steps", type=int, default=10000, help="most Adam steps per fit")
    parser.add_argument(
        "--patience", type=int, default=200, help="a fit stops once it gains less than 1 over this many steps"
    )
    parser.add_argument("--jobs", type=int, default=1, help="fits run at once, one thread each")
    parser.add_argument("--out", default="runs/prefix_batch")
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    work = [(n, h) for n in args.triplets for h in args.hypotheses]
    # the longest first, so the slowest jobs are not left for last
    work.sort(key=lambda item: (-item[0], item[1] != "two"))
    results: dict[tuple[int, str], float] = {}
    failed = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {}
        for n, h in work:
            print(f"start: {n} triplets, {h}", flush=True)
            futures[pool.submit(job, args.semitones, n, h, args.steps, args.patience, args.out)] = (n, h)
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
            results[n, h] = float(line.split()[5])
    print("odds: triplets  log odds two vs one (batch, structure prior included)")
    for n in sorted(args.triplets):
        if (n, "one") in results and (n, "two") in results:
            print(f"odds: {n}  {results[n, 'two'] - results[n, 'one']:.2f}")
    if failed:
        print(f"{failed} job(s) failed; see the messages above", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

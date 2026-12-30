"""Cost of making training sounds for a learned proposer, and how often sampling fails.

Times ``Scene.sample`` plus rendering plus the FFT cochleagram for scenes of a
given length, single-threaded (one sound per CPU core is how a generator would
run), with 10 harmonics and with as many harmonics as fit below 8 kHz at the
lowest f0 of the prior's range. Also counts the seeds for which
``Scene.sample`` raises an error, which a generator would have to handle
without silently dropping long scenes (proposer.md, F4).

    python tools/measurements/proposer_sample_cost.py
"""

import time

import torch

from sonore_infer.cochleagram import FFTCochleagram
from sonore_infer.provenance import record_run
from sonore_infer.scene import Scene, SceneTiming

FS = 20_000
TIMED_SCENES = 20
FAILURE_SEEDS = 40


def seconds_per_scene(duration: float, n_harmonics: int) -> float:
    cochleagram = FFTCochleagram()
    timing = SceneTiming(fs=FS, total_duration=duration, ramp=0.01)
    elapsed, made, seed = 0.0, 0, 0
    while made < TIMED_SCENES:
        start = time.perf_counter()
        try:
            scene, params = Scene.sample(timing, seed, n_harmonics=n_harmonics)
        except ValueError:
            seed += 1
            continue
        with torch.no_grad():
            cochleagram(scene.render(params))
        elapsed += time.perf_counter() - start
        made += 1
        seed += 1
    return elapsed / TIMED_SCENES


def failing_seeds(duration: float) -> list[int]:
    timing = SceneTiming(fs=FS, total_duration=duration, ramp=0.01)
    failed = []
    for seed in range(FAILURE_SEEDS):
        try:
            Scene.sample(timing, seed, n_harmonics=10)
        except ValueError:
            failed.append(seed)
    return failed


def main():
    torch.set_num_threads(1)
    record_run()
    print("duration_s  n_harmonics  seconds_per_scene (1 thread)")
    for duration, n_harmonics in ((2.0, 10), (2.0, 266)):
        print(f"{duration:10.1f}  {n_harmonics:11d}  {seconds_per_scene(duration, n_harmonics):.3f}")
    print(f"\nseeds of {FAILURE_SEEDS} for which Scene.sample raises ValueError")
    for duration in (2.0, 3.0, 4.0):
        print(f"{duration:.1f} s: {failing_seeds(duration)}")


if __name__ == "__main__":
    main()

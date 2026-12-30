"""Prior terms behind the second G18 pilot's one-event against two-event comparison.

The second pilot of design sound-statistics.md G18 compared one event
against two events (one per note) for a legato cello cut with two notes, at
122.9 Hz and 184.5 Hz, and found the model preferring one event. This script
asks which prior terms could account for that preference, without any audio:

1. The f0 trajectory prior. For the stepped f0 track that the two notes
   would need (122.9 Hz, then 184.5 Hz), it prints the log prior relative to
   a flat track, once with one event over the whole cut and once with two
   events at the notes. A negative number is the cost of the step.
2. The structure prior (number of sources and events) for one, two and
   three events.
3. Each hypothesis's frequency, level, spectrum and timing prior terms at
   the starting values the pilot used (`pilot_model_events.py`).

It uses the package's own priors, so it checks what the model's prior says,
not whether that prior is coded correctly.

    python tools/corpora/pilot_prior_terms.py
"""

import torch

from sonore_infer.detect import Candidate
from sonore_infer.erb import freq_to_erb_float
from sonore_infer.priors import F0_TRAJECTORY, GRID_STEP, log_prior_structure
from sonore_infer.scene import SceneTiming, _gate
from sonore_infer.search import SourcePlan, build

FS = 20_000
DURATION = 1.16  # the cut, 33.44 to 34.60 s of URMP 01 Jupiter cello
RAMP = 0.010
CUT_START = 33.44
NOTES = [(33.454, 0.62, 122.9), (34.110, 0.49, 184.5)]  # onset (s), duration (s), f0 (Hz)
HYPOTHESES = {
    "one": [(33.454, 1.14, 150.0)],
    "two": NOTES,
    "three": [(33.454, 0.30, 122.9), (33.774, 0.30, 122.9), NOTES[1]],
}


def f0_step_cost():
    timing = SceneTiming(fs=FS, total_duration=DURATION, ramp=RAMP)
    n = timing.n_grid
    t = torch.arange(n) * GRID_STEP
    gates = torch.stack(
        [
            _gate(t, torch.tensor(onset - CUT_START), torch.tensor(duration), RAMP)
            for onset, duration, _ in NOTES
        ]
    )
    boundary = NOTES[1][0] - CUT_START - 0.018
    step = torch.where(
        t < boundary,
        torch.tensor(freq_to_erb_float(NOTES[0][2])),
        torch.tensor(freq_to_erb_float(NOTES[1][2])),
    )
    deviation = step - step.mean()
    for name, scale_tril in [
        ("one event", F0_TRAJECTORY.cholesky(n)),
        ("two events", F0_TRAJECTORY.soft_cholesky(gates)),
    ]:
        gaussian = torch.distributions.MultivariateNormal(torch.zeros(n), scale_tril=scale_tril)
        cost = float(gaussian.log_prob(deviation) - gaussian.log_prob(torch.zeros(n)))
        print(f"f0 prior, stepped minus flat track, {name}: {cost:.1f}")


def structure_and_start_terms():
    spectrum = tuple(-1.0 * k for k in range(60))
    for name, events in HYPOTHESES.items():
        structure = log_prior_structure(["harmonic"], DURATION, n_events=[len(events)])
        candidates = tuple(
            Candidate("harmonic", onset - CUT_START, duration, f0, 60.0, 1.0, index, spectrum)
            for index, (onset, duration, f0) in enumerate(events)
        )
        scene, init = build((SourcePlan("harmonic", candidates),), DURATION, FS, RAMP)
        source = scene.sources[0]
        terms = [round(float(x), 1) for x in source.log_prior_terms(init, scene.timing)]
        print(
            f"{name} event(s): structure prior {structure:.2f}; "
            f"frequency, level, spectrum, timing at start {terms}"
        )


def main():
    torch.set_default_dtype(torch.float64)
    f0_step_cost()
    structure_and_start_terms()


if __name__ == "__main__":
    main()

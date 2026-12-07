"""Itatani & Klump's (2014) time-shift task, online: a regular background, then a target (experiment N03).

Design other-species §9 (N9 to N12). The sound is ``--triplets`` ABA-
triplets (``stimuli.time_shift``), A at ``--a-freq``, B ``--semitones``
higher, after 50 ms of silence; the last triplet is the target, its B tone
``--delay-ms`` late (0 for a sham). Both of the paper's hypotheses are run
online, each in one pass, with :func:`sonore_infer.online.run_online` and
O02's defaults (as ``tools/online/online_buildup.py``):

- ``one``: one whistle source with every tone as its events;
- ``two``: one whistle source with the A tones and one with the B tones.

Each is started from the stimulus's own tones, as the paper's hypotheses
are. After the last window it prints:

- the log odds of two streams over one, from the online run;
- for each structure, the target B tone's fitted onset, where it would be
  on time (the fitted onset of the triplet's first A plus one 80 ms slot),
  and the task variable of N9: the drop in the rhythm prior's log density
  (``NormalGammaMarginal`` on the source's log rests) from the target B
  on time to the fitted one, with the source's fitted durations. The same
  drop at the stimulus's own onsets is printed beside it; the two agree
  if the fit finds the tones, which is what N11 checks;
- the drop mixed over the structures by their posterior (a weighted mean).

    python tools/other_species/time_shift_online.py --a-freq 1000 --semitones 6 --triplets 23 \\
        --delay-ms 16 --steps 2000 --window-patience 50
"""

import argparse
import math
import sys
import time

import torch

from sonore_infer import provenance
from sonore_infer.model import Model
from sonore_infer.online import Tone, WhistleSpec, prefix_scene, run_online
from sonore_infer.priors import NormalGammaMarginal
from sonore_infer.stimuli import time_shift as ts

DTYPE = torch.float64
LEAD = 0.05


def hypotheses(a_freq: float, semitones: float, triplets: int, delay: float) -> dict:
    """The paper's two hypotheses, started from the tones of the stimulus whose last triplet is the target."""
    freqs = {"A": a_freq, "B": a_freq * 2 ** (semitones / 12)}
    onsets = ts.time_shift_onsets(triplets, LEAD, triplets - 1, delay)
    tones = [(Tone(onset, ts.TONE_DURATION, freqs[kind], ts.TONE_LEVEL_DB), kind) for onset, kind in onsets]
    return {
        "one": (WhistleSpec("w0", tuple(tone for tone, _ in tones)),),
        "two": (
            WhistleSpec("w0", tuple(tone for tone, kind in tones if kind == "A")),
            WhistleSpec("w1", tuple(tone for tone, kind in tones if kind == "B")),
        ),
    }


def source_timing(params, name: str) -> tuple[list[float], list[float]]:
    """A source's event onsets and durations [s] from its timing latents."""
    durations = params[f"{name}.log_duration"].reshape(-1).exp().tolist()
    rests = params[f"{name}.log_rest"].reshape(-1).exp().tolist()
    onsets = [params[f"{name}.onset"].item()]
    for duration, rest in zip(durations[:-1], rests, strict=True):
        onsets.append(onsets[-1] + duration + rest)
    return onsets, durations


def rhythm_log_prior(onsets: list[float], durations: list[float]) -> float:
    """The rhythm prior's log density of a source's rests; -inf if its events would overlap."""
    rests = [onsets[j + 1] - onsets[j] - durations[j] for j in range(len(onsets) - 1)]
    if min(rests) <= 0:
        return -math.inf
    log_rests = torch.tensor(rests, dtype=DTYPE).log()
    return float(NormalGammaMarginal(len(rests)).log_prob(log_rests))


def task_drop(params, structure: str, target: int) -> tuple[float, float, float]:
    """(target B's fitted onset, its on-time onset, drop) for one structure; ``target`` counts from 0.

    The drop is the rhythm prior's log density of the B tone's source with
    the target B on time minus with it where it was fitted (positive when
    the fitted B is less regular). On time is the fitted onset of the
    target triplet's first A plus one slot.
    """
    if structure == "one":
        onsets, durations = source_timing(params, "w0")
        first_a, b = onsets[3 * target], 3 * target + 1
    else:
        a_onsets, _ = source_timing(params, "w0")
        onsets, durations = source_timing(params, "w1")
        first_a, b = a_onsets[2 * target], target
    on_time = first_a + ts.ONSET_INTERVAL
    moved = list(onsets)
    moved[b] = on_time
    drop = rhythm_log_prior(moved, durations) - rhythm_log_prior(onsets, durations)
    return onsets[b], on_time, drop


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a-freq", type=float, default=1000.0, help="Hz")
    parser.add_argument("--semitones", type=float, default=6)
    parser.add_argument("--triplets", type=int, default=23, help="background triplets plus the target")
    parser.add_argument("--delay-ms", type=float, default=16.0, help="the target B's delay; 0 for a sham")
    parser.add_argument("--window", type=float, default=0.1, help="s between updates (O02's default)")
    parser.add_argument("--lag", type=float, default=1.0, help="s; inf for no freezing")
    parser.add_argument("--steps", type=int, default=2000, help="Adam steps per window (most)")
    parser.add_argument("--window-patience", type=int, default=50, help="as online_buildup.py; 0 for none")
    parser.add_argument("--window-tolerance", type=float, default=1.0)
    parser.add_argument("--heard", type=float, default=0.02, help="as online_buildup.py; 0 for none")
    parser.add_argument("--evidence-every", type=float, default=0.5, help="s; 0 for every window")
    parser.add_argument("--summarize-past", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--only", nargs="+", choices=["one", "two"], default=["one", "two"])
    args = parser.parse_args()
    # online.py builds its whistles and likelihood with the default model's settings
    model = Model.default()
    provenance.record_run(model=model)
    started = time.perf_counter()
    delay = args.delay_ms / 1000
    target = args.triplets - 1
    cochleagram = model.observation()
    total = LEAD + args.triplets * 4 * ts.ONSET_INTERVAL
    sound = ts.time_shift_stimulus(
        args.a_freq,
        args.semitones,
        repeats=args.triplets,
        total_duration=total,
        lead=LEAD,
        target=target,
        delay=delay,
    )
    waveform = torch.tensor(sound.data[:, 0], dtype=DTYPE)
    specs = hypotheses(args.a_freq, args.semitones, args.triplets, delay)
    n_windows = int(total / args.window + 1e-9)
    ends = sorted({round((k + 1) * args.window, 9) for k in range(n_windows)} | {round(total, 9)})
    evidence_ends = None
    if args.evidence_every:
        n_evidence = int(total / args.evidence_every + 1e-9)
        evidence_ends = sorted(
            {round((k + 1) * args.evidence_every, 9) for k in range(n_evidence)} | {round(total, 9)}
        )
    print(
        f"Itatani & Klump (2014) time-shift task, A {args.a_freq:g} Hz, {args.semitones:g} st, "
        f"{args.triplets} triplets, target the last, B delayed {args.delay_ms:g} ms; "
        f"window {1000 * args.window:g} ms, lag {args.lag:g} s, at most {args.steps} Adam steps per window"
        + (f", patience {args.window_patience}" if args.window_patience else "")
        + (", past summarized" if args.summarize_past else "")
        + ", fft-bass-gain cochleagram, all timing inferred"
    )
    print("window: hypothesis  end  n_free  term  total  structure  floored  log_joint  seconds  steps")
    final = {}
    for name in args.only:

        def report(step, name=name):
            w = step.window
            # progress for tools/run_seeds.py, which shows "status:" lines on the console
            print(f"status: {name} {w.end:.1f} of {total:.1f} s of sound", file=sys.stderr, flush=True)
            print(
                f"window: {name}  {w.end:.3f}  {w.n_free:4d}  {w.term:9.2f}  {w.total:10.2f}"
                f"  {step.structure_log_prior:6.2f}  {w.floored:2d}  {w.log_joint:10.2f}"
                f"  {w.seconds:6.2f}  {w.adam_steps}",
                flush=True,
            )

        begin = time.perf_counter()
        steps = run_online(
            waveform,
            specs[name],
            cochleagram,
            fs=ts.FS,
            ramp=ts.RAMP,
            window=args.window,
            lag=args.lag,
            steps=args.steps,
            patience=args.window_patience or None,
            tolerance=args.window_tolerance,
            heard=args.heard,
            ends=ends,
            evidence_ends=evidence_ends,
            summarize_past=args.summarize_past,
            report=report,
        )
        final[name] = steps[-1]
        print(f"seconds: {name}  {time.perf_counter() - begin:.0f}", flush=True)

    print("task: hypothesis  fitted_b_onset  on_time_onset  drop  drop_at_stimulus_onsets")
    drops = {}
    for name, step in final.items():
        _, init = prefix_scene(specs[name], total, ts.FS, ts.RAMP)
        fitted_onset, on_time, drop = task_drop(step.params, name, target)
        _, _, drop_at_stimulus = task_drop(init, name, target)
        drops[name] = drop
        print(f"task: {name}  {fitted_onset:.4f}  {on_time:.4f}  {drop:8.3f}  {drop_at_stimulus:8.3f}")
    if set(final) == {"one", "two"}:
        odds = final["two"].log_posterior - final["one"].log_posterior
        p_two = 1 / (1 + math.exp(-odds)) if odds > -700 else 0.0
        mixed = p_two * drops["two"] + (1 - p_two) * drops["one"]
        print(f"odds: log odds two vs one {odds:.2f}, p(two) {p_two:.4f}, mixed drop {mixed:.3f}")
    print(f"wall {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()

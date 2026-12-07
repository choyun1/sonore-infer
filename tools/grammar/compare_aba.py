"""One stream or two for ABA sequences, by marginal likelihood (paper App. C.10; design C8).

The tones start 50 ms into the 3.1 s (``LEAD``). For each stimulus, two
hypotheses, each fitted from the stimulus's own tones (frequencies, onsets
and durations), as the paper did:

- ``one``: one whistle source with all 12 tones as its events;
- ``two``: one whistle source with the 8 A tones and one with the 4 B tones.

Prints one line per fit and, per stimulus, the log posterior odds of ``two``
over ``one`` (positive favors two streams) by each evidence estimate.

With ``--stimulus time-shift`` the tones are instead Itatani & Klump's (2014)
starling stimuli (``stimuli.time_shift``: 40 ms tones every 80 ms, 5 ms ramps,
65 dB) with A at each of ``--a-freqs``, for experiment N01 (design
other-species N7); ``--intervals`` is then ignored, and each stimulus is
named by its A frequency as well.

    python tools/grammar/compare_aba.py --semitones 6 --intervals 0.1 --variational-steps 2000
    python tools/grammar/compare_aba.py --stimulus time-shift --a-freqs 1000 --semitones 6
"""

import argparse
import sys
import time

import torch

from sonore_infer import provenance
from sonore_infer.model import Model
from sonore_infer.scene import Scene, SceneTiming, evaluate
from sonore_infer.stimuli import bistability as ab
from sonore_infer.stimuli import time_shift as ts

DTYPE = torch.float64
# silence before the first tone, out of the 3.1 s: the onset prior starts at 0,
# and a fit cannot move an onset that starts exactly there
LEAD = 0.05


def hypotheses(
    semitones,
    onset_interval,
    model=None,
    a_freq=ab.A_FREQ,
    tone_duration=ab.TONE_DURATION,
    level_db=ab.TONE_LEVEL_DB,
    ramp=ab.RAMP,
):
    """(label, scene, starts) for the two hypotheses of one stimulus, with the whistles of
    ``model`` (a ``Model``; default ``Model.default()``); the last four arguments default to the
    paper's tones (App. C.10)."""
    model = model or Model.default()
    freqs = {"A": a_freq, "B": a_freq * 2 ** (semitones / 12)}
    tones = ab.tone_onsets(onset_interval, lead=LEAD)
    timing = SceneTiming(fs=ab.FS, total_duration=ab.TOTAL_DURATION, ramp=ramp)

    def whistle(name, selected):
        source = model.whistle_source(name, n_events=len(selected))
        start = source.initial(
            timing,
            freq=[freqs[kind] for _, kind in selected],
            level_db=level_db,
            onset=[onset for onset, _ in selected],
            duration=[tone_duration] * len(selected),
            dtype=DTYPE,
        )
        return source, start

    one, one_start = whistle("w0", tones)
    a, a_start = whistle("w0", [tone for tone in tones if tone[1] == "A"])
    b, b_start = whistle("w1", [tone for tone in tones if tone[1] == "B"])
    return [
        ("one", Scene((one,), timing), [one_start]),
        ("two", Scene((a, b), timing), [a_start | b_start]),
    ]


def stimuli(args):
    """(name, sound, semitones, onset interval, ``hypotheses`` keyword arguments)
    for every stimulus the arguments ask for."""
    out = []
    if args.stimulus == "paper":
        for semitones in args.semitones:
            for interval in args.intervals:
                sound = ab.bistability_stimulus(interval, semitones, lead=LEAD)
                out.append((f"{semitones:g} st {1000 * interval:g} ms", sound, semitones, interval, {}))
        return out
    for a_freq in args.a_freqs:
        for semitones in args.semitones:
            sound = ts.time_shift_stimulus(a_freq, semitones, lead=LEAD)
            tones = {
                "a_freq": a_freq,
                "tone_duration": ts.TONE_DURATION,
                "level_db": ts.TONE_LEVEL_DB,
                "ramp": ts.RAMP,
            }
            name = f"{a_freq:g} Hz {semitones:g} st {1000 * ts.ONSET_INTERVAL:g} ms"
            out.append((name, sound, semitones, ts.ONSET_INTERVAL, tones))
    return out


def status(prefix):
    """A ``report`` for ``evaluate`` that writes progress to stderr (read by tools/run_seeds.py)."""
    return lambda message: print(f"status: {prefix}: {message}", file=sys.stderr, flush=True)


def log_odds(results, estimate):
    """Log posterior odds of two streams over one by one evidence estimate."""
    two, one = (getattr(results[h], f"log_posterior_{estimate}") for h in ("two", "one"))
    return two - one


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--stimulus",
        choices=["paper", "time-shift"],
        default="paper",
        help="the paper's ABA stimuli (App. C.10) or Itatani & Klump's (2014; experiment N01)",
    )
    parser.add_argument(
        "--a-freqs",
        type=float,
        nargs="+",
        default=list(ts.A_FREQS),
        help="time-shift only: A tone frequencies [Hz]",
    )
    parser.add_argument("--semitones", type=float, nargs="+", help="default: the stimulus set's own")
    parser.add_argument(
        "--intervals", type=float, nargs="+", default=list(ab.ONSET_INTERVALS), help="onset-to-onset [s]"
    )
    parser.add_argument(
        "--steps", type=int, default=300, help="Adam steps per fit (a maximum with --tolerance)"
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        help="stop a fit once its log joint has risen by less than this over the last 1000 steps",
    )
    parser.add_argument(
        "--variational-steps",
        type=int,
        default=0,
        help="also estimate the evidence by variational inference with this many steps (extra columns)",
    )
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument(
        "--seed", type=int, default=0, help="seed for the evidence's sampling (fits are deterministic)"
    )
    parser.add_argument(
        "--hypotheses",
        nargs="+",
        choices=["one", "two"],
        default=["one", "two"],
        help="fit only these (the log odds are printed only when both are)",
    )
    parser.add_argument(
        "--infer-kernel",
        action="store_true",
        help="infer each GP's sigma and lengthscale instead of fixing them at the medians (design C3 (B))",
    )
    parser.add_argument(
        "--threshold-floor",
        action="store_true",
        help="floor channels at the threshold of hearing (design relative-pitch-dominance P19)",
    )
    parser.add_argument(
        "--dominance",
        action="store_true",
        help="likelihood SD per channel by spectral dominance (design relative-pitch-dominance P20)",
    )
    args = parser.parse_args()
    model = Model.default().changed(
        ear=dict(threshold_floor=args.threshold_floor),
        noise=dict(dominance=args.dominance),
        sources=dict(infer_kernel=args.infer_kernel),
    )
    provenance.record_run(model=model)
    if args.semitones is None:
        args.semitones = list(ab.SEMITONES if args.stimulus == "paper" else ts.SEMITONES)
    cochleagram = model.observation()
    sigma = model.likelihood_sd(cochleagram)
    print(
        ("Itatani & Klump (2014) stimuli, " if args.stimulus == "time-shift" else "")
        + f"{args.steps} Adam steps"
        + (f" at most, stopping at a rise under {args.tolerance} over 1000" if args.tolerance else "")
        + f", {args.samples} samples, seed {args.seed}, "
        "fft-bass-gain cochleagram, trajectories, all timing inferred"
        + (", GP sigma and lengthscale inferred" if args.infer_kernel else "")
        + (", threshold floor" if args.threshold_floor else "")
        + (", dominance" if args.dominance else "")
    )
    print(
        "stimulus  hypothesis  n_params  structure  fit_steps  laplace  importance  ess  floored"
        "  log_joint_at_mode  seconds" + ("  elbo  vi_importance  vi_ess" if args.variational_steps else "")
    )
    for name, sound, semitones, interval, tones in stimuli(args):
        observed = cochleagram(torch.tensor(sound.data[:, 0], dtype=DTYPE))
        results = {}
        for hypothesis, scene, starts in hypotheses(semitones, interval, model, **tones):
            if hypothesis not in args.hypotheses:
                continue
            begin = time.perf_counter()
            result = evaluate(
                scene,
                starts,
                observed,
                cochleagram,
                steps=args.steps,
                n_samples=args.samples,
                generator=torch.Generator().manual_seed(args.seed),
                variational_steps=args.variational_steps,
                report=status(hypothesis),
                tolerance=args.tolerance,
                sigma=sigma,
            )
            results[hypothesis] = result
            e = result.evidence
            n_params = sum(value.numel() for value in starts[0].values())
            print(
                f"{name:16s}  {hypothesis:4s}  {n_params:5d}  {result.structure_log_prior:7.2f}"
                f"  {len(result.fit.history) - 1:9d}"
                f"  {e.laplace:9.1f}  {e.importance:9.1f}  {e.effective_sample_size:4.0f}"
                f"  {e.floored_eigenvalues:3d}"
                f"  {e.log_joint_at_mode:9.1f}  {time.perf_counter() - begin:7.1f}"
                + (
                    f"  {result.variational.elbo:9.1f}  {result.variational.importance:9.1f}"
                    f"  {result.variational.effective_sample_size:4.0f}"
                    if result.variational
                    else ""
                ),
                flush=True,
            )
        if len(results) < 2:
            continue
        estimates = ["laplace", "importance"] + (["elbo", "variational"] if args.variational_steps else [])
        odds = ", ".join(f"{estimate} {log_odds(results, estimate):.1f}" for estimate in estimates)
        print(f"{name:16s}  log odds two vs one: {odds}", flush=True)


if __name__ == "__main__":
    main()

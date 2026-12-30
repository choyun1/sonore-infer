"""Sounds and cochleagrams for experiments A01 to A04 (the mistuned harmonic with
constant-frequency sources): their Listen sections (design listening-samples V1 to V7).

A01 to A04 compare one harmonic source with a harmonic source plus a whistle
through ``tools/bass/compare_mistuned_harmonic.py``, whose sources keep one
frequency and one level for the whole sound, and differ in the cochleagram
and in whether the whistle's onset and duration are inferred:

- A01: gammatone cochleagram, whistle timing given;
- A02: FFT cochleagram with each channel calibrated, whistle timing given;
- A03: calibrated FFT cochleagram, whistle timing inferred;
- A04: FFT cochleagram with BASS's gain, whistle timing inferred.

For f0 200 Hz with harmonic 1 mistuned by 0, 8 and 20% of f0 (the stimuli
of A05's Listen section, so the five pages can be compared on the same
sounds), each fitted exactly as the experiment fits it (300 Adam steps, the
two starts for two sources, Laplace, and importance-sampling evidence with
128 draws, seed 0), writes into ``results/sounds/<experiment>/``: the
stimulus; each hypothesis's best fit, and for two sources each source
alone; ``--posterior-draws`` scenes picked by importance weight from the 128
importance draws (V4); and seeds 0 to 11 of each hypothesis's prior as a
sheet, the first 3 also as sounds (V3). Pictures use the experiment's own
cochleagram.

    python tools/samples/constant_mistuned_samples.py A01
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
from listening import Listening, posterior_draws
from sound_files import write_contact_sheet

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / "bass"))

import compare_mistuned_harmonic as cmh  # noqa: E402

from sonore_infer.cochleagram import Cochleagram, FFTCochleagram, gaussian_log_likelihood  # noqa: E402
from sonore_infer.erb import erb_to_freq  # noqa: E402
from sonore_infer.evidence import log_evidence  # noqa: E402
from sonore_infer.fit import fit  # noqa: E402
from sonore_infer.priors import (  # noqa: E402
    ERB_RANGE,
    LEVEL_RANGE_DB,
    log_duration_distribution,
    log_prior_structure,
    spectrum_distribution,
)
from sonore_infer.sources import whistle, whistle_event  # noqa: E402
from sonore_infer.stimuli import mistuned_harmonic as mh  # noqa: E402

REPO = TOOLS.parent
LOW_DB, HIGH_DB = 20.0, 80.0  # the cochleagram's floor, and 20 dB above a 60 dB component
EXPERIMENTS = {
    "A01": ("gammatone", False),
    "A02": ("fft-calibrated", False),
    "A03": ("fft-calibrated", True),
    "A04": ("fft", True),
}
DTYPE = torch.float64


def whistle_alone(params, timed: bool) -> torch.Tensor:
    if timed:
        return whistle_event(
            params["log_whistle_freq"].exp(),
            params["whistle_db"],
            params["whistle_onset"],
            params["whistle_log_duration"].exp(),
            fs=mh.FS,
            total_duration=cmh.TOTAL,
            ramp=mh.RAMP,
        )
    return whistle(params["log_whistle_freq"].exp(), params["whistle_db"], **cmh.TIMING)


def prior_draw(n_harmonics: int, two: bool, timed: bool, seed: int) -> dict:
    """One draw of the constant-frequency model's prior: frequencies uniform in
    ERB number, levels uniform in dB, the spectrum from its GP prior, and a
    timed whistle's onset uniform over the scene and log duration Student-t."""
    generator = torch.Generator().manual_seed(seed)

    def uniform(low, high):
        return torch.tensor(low + (high - low) * torch.rand((), generator=generator, dtype=DTYPE).item())

    def log_freq():
        return torch.log(erb_to_freq(uniform(*ERB_RANGE)))

    params = {"log_f0": log_freq(), "amp_db": uniform(*LEVEL_RANGE_DB)}
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        params["spectrum_db"] = spectrum_distribution(n_harmonics, params["log_f0"].exp()).sample()
        if two and timed:
            params["whistle_log_duration"] = log_duration_distribution().sample()
    if two:
        params |= {"log_whistle_freq": log_freq(), "whistle_db": uniform(*LEVEL_RANGE_DB)}
        if timed:
            params["whistle_onset"] = uniform(0.0, cmh.TOTAL)
    return params


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", choices=sorted(EXPERIMENTS))
    parser.add_argument("--f0", type=float, default=200.0)
    parser.add_argument("--harmonic", type=int, default=1)
    parser.add_argument("--percents", type=float, nargs="+", default=[0.0, 8.0, 20.0])
    parser.add_argument("--posterior-draws", type=int, default=2)
    args = parser.parse_args()
    kind, timed = EXPERIMENTS[args.experiment]
    cochleagram = {
        "gammatone": Cochleagram(),
        "fft": FFTCochleagram(),
        "fft-calibrated": FFTCochleagram(bass_gain=False),
    }[kind]
    listening = Listening(
        REPO / "results" / "sounds" / args.experiment, cochleagram, int(mh.FS), LOW_DB, HIGH_DB
    )
    render = {"one": cmh.one_source, "two": cmh.two_sources_timed if timed else cmh.two_sources}
    prior = {"one": cmh.prior_one, "two": cmh.prior_two_timed if timed else cmh.prior_two}
    structure = {
        "one": log_prior_structure(["harmonic"], cmh.TOTAL),
        "two": log_prior_structure(["harmonic", "whistle"], cmh.TOTAL),
    }
    n_harmonics = len(mh.harmonic_numbers(args.f0))

    for label in ("one", "two"):
        panels, failed = [], []
        for seed in range(12):
            params = prior_draw(n_harmonics, label == "two", timed, seed)
            try:
                waveform = render[label](params).detach()
            except ValueError:
                failed.append(seed)
                continue
            if seed < 3:
                listening.write(f"prior-{label}-{seed}", f"prior draw, {label}, seed {seed}", waveform)
            panels.append(listening.picture(waveform, f"seed {seed}"))
        write_contact_sheet(listening.out / f"prior-{label}-sheet.svg", panels)
        listening.note(f"prior-{label}-sheet: seeds 0 to 11, not rendered: {failed}")

    for percent in args.percents:
        start = time.perf_counter()
        tag = f"{args.f0:g}-h{args.harmonic}-{percent:g}pct"
        sound = mh.mistuned_harmonic_stimulus(args.f0, args.harmonic, percent)
        waveform = torch.tensor(sound.data[:, 0], dtype=DTYPE)
        observed = cochleagram(waveform)
        listening.write(f"{tag}-stimulus", f"stimulus, {percent:g}% mistuning", waveform)
        # the starts and fits of compare_mistuned_harmonic.main, in its order
        base = {
            "log_f0": torch.tensor(math.log(args.f0), dtype=DTYPE),
            "amp_db": torch.tensor(mh.COMPONENT_LEVEL_DB, dtype=DTYPE),
            "spectrum_db": torch.zeros(n_harmonics, dtype=DTYPE),
        }
        fits = {
            "one": fit(
                render["one"],
                base,
                observed,
                cochleagram,
                learning_rates=cmh.RATES,
                steps=300,
                log_prior=prior["one"],
            )
        }
        mistuned_freq = args.harmonic * args.f0 + args.f0 * percent / 100
        for drop_db, whistle_db in [(30.0, 60.0), (6.0, 50.0)]:
            spectrum = base["spectrum_db"].clone()
            spectrum[args.harmonic - 1] -= drop_db
            init = base | {
                "spectrum_db": spectrum,
                "log_whistle_freq": torch.tensor(math.log(mistuned_freq), dtype=DTYPE),
                "whistle_db": torch.tensor(whistle_db, dtype=DTYPE),
            }
            if timed:
                init |= {
                    "whistle_onset": torch.tensor(mh.PADDING, dtype=DTYPE),
                    "whistle_log_duration": torch.tensor(math.log(mh.DURATION), dtype=DTYPE),
                }
            result = fit(
                render["two"],
                init,
                observed,
                cochleagram,
                learning_rates=cmh.RATES,
                steps=300,
                log_prior=prior["two"],
            )
            if "two" not in fits or result.log_likelihood > fits["two"].log_likelihood:
                fits["two"] = result
        generator = torch.Generator().manual_seed(0)
        evidence = {}
        for label in ("one", "two"):

            def joint(params, label=label, observed=observed):
                return gaussian_log_likelihood(observed, cochleagram(render[label](params))) + prior[label](
                    params
                )

            evidence[label] = log_evidence(joint, fits[label].params, n_samples=128, generator=generator)
        odds_laplace = evidence["two"].laplace + structure["two"] - evidence["one"].laplace - structure["one"]
        odds_is = (
            evidence["two"].importance + structure["two"] - evidence["one"].importance - structure["one"]
        )
        listening.note(
            f"{tag}: log odds two vs one source, Laplace {odds_laplace:.1f}, importance {odds_is:.1f}"
        )
        picker = torch.Generator().manual_seed(1)
        for label in ("one", "two"):
            mode = fits[label].params
            listening.write(f"{tag}-{label}-fit", f"best fit, {label}", render[label](mode).detach())
            if label == "two":
                listening.write(f"{tag}-two-fit-h0", "best fit, two: h0 alone", cmh.one_source(mode).detach())
                listening.write(
                    f"{tag}-two-fit-w0", "best fit, two: w0 alone", whistle_alone(mode, timed).detach()
                )
            draws, ess, distinct = posterior_draws(evidence[label], args.posterior_draws, picker)
            listening.note(
                f"{tag} {label}: posterior draws picked from {evidence[label].n_samples} importance draws, "
                f"effective sample size {ess:.1f}, {distinct} distinct"
            )
            for index, params in enumerate(draws):
                listening.write(
                    f"{tag}-{label}-posterior-{index}",
                    f"posterior draw {index}, {label}",
                    render[label](params).detach(),
                )
        print(f"{tag}: {time.perf_counter() - start:.0f} s", flush=True)
    listening.save()


if __name__ == "__main__":
    main()

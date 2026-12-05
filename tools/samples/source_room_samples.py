"""Sounds and band-energy pictures for experiment R01 (one source in one room): its Listen
section (design listening-samples V1 to V7).

R01 compares no hypotheses: it infers one room's RT60 and the source's
statistics (band and time correlation lengths and level sd, together
``theta``) from one sound (docs/design/source-reverb.md). The model is not
the scene model: the source is a random spectrogram (``sonore.gaussian_spectrogram``
on a noise carrier) and the room a ``sonore.synth_ir`` impulse response at
the typical direct-to-reverberant ratio, and the model compares band energy
in 10 ms blocks (``BlockPower``: 39 bands, 20 to 4000 Hz, 1.2 s), not a
cochleagram. Each picture here is that band energy, in dB.

For one recovery sound (``--rt60``, sonore's default source statistics,
seed 0: the runs of ``tools/source_room/recovery.py``), inferred exactly as
R01 infers it (``sourceroom.infer``, likelihood SD 3.6 dB, 60 dB floor),
writes into ``results/sounds/R01/``:

- the stimulus;
- the best fit: the source cell levels at the posterior mode at the RT60
  point with the most posterior mass, rendered on a new noise carrier, dry
  (the source alone), and in a new room of that RT60;
- ``--posterior-draws`` scenes: an RT60 point picked by posterior mass, its
  cell levels drawn from the Laplace Gaussian there (the proposal of R01's
  importance check), rendered on a new carrier in a new room;

and ``manifest-rt<RT60>.txt``. With ``--priors`` instead, 12 scenes from the
prior (RT60 from the survey's gamma prior, theta log-uniform over its box,
cell levels from the source prior), the first 3 as sounds. Every random
part (carrier, room, draw) has its own seed, and all are fixed.

    python tools/samples/source_room_samples.py --priors
    python tools/samples/source_room_samples.py --rt60 0.4

With ``--room`` (experiment R02, atypical rooms), the stimulus is instead
R02's first sound at that RT60 (seed 0, the source and room noise of
``tools/source_room/atypical_rooms.py``) in a room with that atypical
property, inferred at R02's 60 dB floor, with ``--out``. The fits are
rendered in the model's own (exponential, typical-profile) rooms, so they
are what the model thinks it heard.

    python tools/samples/source_room_samples.py --rt60 0.4 --room time_reversed --out results/sounds/R02
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import sonore as so
import torch
from listening import Listening
from scipy.signal import fftconvolve
from sound_files import write_contact_sheet

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / "source_room"))

import atypical_rooms as atypical  # noqa: E402
import recovery  # noqa: E402

from sonore_infer.blockpower import BlockPower  # noqa: E402
from sonore_infer.room import RT60_PRIOR_SCALE_S, RT60_PRIOR_SHAPE, TYPICAL_DRR_DB  # noqa: E402
from sonore_infer.sourceroom import THETA_HIGH, THETA_LOW, Expansion, Model, Prior, infer  # noqa: E402
from sonore_infer.spectrotemporal import SpectrogramPrior  # noqa: E402

REPO = TOOLS.parent
FS = recovery.FS
# digital full scale, in sonore's units: the three recovery sounds peak 39 to 103
FULL_SCALE = 200.0
# pictures: about 60 dB below the recovery sounds' peaks (39 to 49 dB), the model's floor, up to above them
LOW_DB, HIGH_DB = -10.0, 55.0


class BandEnergy:
    """``BlockPower`` in dB, with what ``Listening`` needs of a cochleagram."""

    def __init__(self, power: BlockPower):
        self.power = power
        env = so.gaussian_spectrogram(power.duration, FS, rng=0)
        self.cfs = np.asarray(env.cfs)[1:-1]  # without the edge bands

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        energy = self.power.analyze(waveform.numpy())
        return 10 * torch.log10(energy.clamp_min(1e-12))

    def window_times(self, n_samples: int) -> np.ndarray:
        return (np.arange(self.power.n_blocks) + 0.5) * self.power.block


def to_recording(power: BlockPower, sound: np.ndarray) -> np.ndarray:
    """``sound`` cut or padded to the analyzed 1.2 s."""
    out = np.zeros(power.n_samples)
    n = min(len(sound), power.n_samples)
    out[:n] = sound[:n]
    return out


def render(power: BlockPower, levels: torch.Tensor, rt60: float | None, seed: int) -> np.ndarray:
    """Cell levels ``(39, n_windows)`` [dB] as a sound: on a noise carrier, ramped, and
    in a ``synth_ir`` room of ``rt60`` (dry if None), as ``recovery.observe`` makes them."""
    carrier_seed, ir_seed = (int(s) for s in np.random.SeedSequence(seed).generate_state(2))
    windows, _ = power._envelope_weights
    template = so.gaussian_spectrogram(power.duration, FS, rng=0)
    data = np.zeros_like(template.data)
    data[:, 1:-1, 0] = windows.numpy() @ (10 ** (levels.numpy() / 20)).T
    envelope = so.TemporalEnvelope(
        data, template.fs, template.filterbank, pad=template.pad, first_sample=template.first_sample
    )
    dry = envelope.to_sound(so.gaussian_noise(power.duration, FS, rng=carrier_seed)).ramp(power.ramp)
    if rt60 is None:
        return to_recording(power, dry.data.ravel())
    ir = so.synth_ir(rt60, FS, drr_db=TYPICAL_DRR_DB, rng=ir_seed)
    return to_recording(power, fftconvolve(dry.data.ravel(), ir.data.ravel()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rt60", type=float, choices=list(recovery.RT60S))
    parser.add_argument("--priors", action="store_true")
    parser.add_argument("--room", choices=list(atypical.CONDITIONS), help="R02: an atypical room")
    parser.add_argument("--posterior-draws", type=int, default=2)
    parser.add_argument("--out", type=Path, default=REPO / "results" / "sounds" / "R01")
    args = parser.parse_args()
    power = BlockPower()
    bands = BandEnergy(power)
    if args.priors:
        listening = Listening(args.out, bands, int(FS), LOW_DB, HIGH_DB, full_scale=FULL_SCALE)
        rng = np.random.default_rng(0)
        panels = []
        n_bands, n_windows = power.n_bands, power.n_windows
        for seed in range(12):
            rng = np.random.default_rng(seed)
            rt60 = float(rng.gamma(RT60_PRIOR_SHAPE, RT60_PRIOR_SCALE_S))
            log_theta = rng.uniform(np.log(THETA_LOW), np.log(THETA_HIGH))
            prior = Prior(torch.tensor(log_theta), n_bands, n_windows)
            whitened = torch.from_numpy(rng.standard_normal((n_bands, n_windows)))
            mean = torch.from_numpy(SpectrogramPrior().mean_db()).reshape(-1, 1)
            levels = mean + prior.color(whitened)
            sound = render(power, levels, rt60, 1000 + seed)
            band, time_, sd = np.exp(log_theta)
            what = (
                f"prior draw, seed {seed}: RT60 {rt60:.2f} s, band correlation {band:.1f} ERB, "
                f"time correlation {1000 * time_:.0f} ms, sd {sd:.1f} dB"
            )
            if seed < 3:
                listening.write(f"prior-{seed}", what, sound)
            else:
                listening.note(what)
            panels.append(listening.picture(torch.from_numpy(sound), f"seed {seed}, RT60 {rt60:.2f} s"))
        write_contact_sheet(args.out / "prior-sheet.svg", panels)
        listening.save_as("manifest-priors.txt")
        return
    run = next(r for r in recovery.runs() if r[1] == "default" and r[2] == args.rt60 and r[3] == 0)[0]
    theta = recovery.SETTINGS["default"]
    env_seed, carrier_seed, ir_seed = (int(s) for s in np.random.SeedSequence(run).generate_state(3))
    envelope = so.gaussian_spectrogram(
        power.duration,
        FS,
        band_correlation_erb=theta[0],
        time_correlation=theta[1],
        sd_db=theta[2],
        rng=env_seed,
    )
    dry = envelope.to_sound(so.gaussian_noise(power.duration, FS, rng=carrier_seed)).ramp(power.ramp)
    ir = so.synth_ir(args.rt60, FS, drr_db=TYPICAL_DRR_DB, rng=ir_seed)
    what = f"stimulus, RT60 {args.rt60:g} s, sonore's default source, run {run}"
    if args.room:
        # atypical_rooms.observe: sound index 0 is RT60 0.4 s seed 0, 5 is 0.8 s seed 0
        index = next(i for i, rt60, seed in atypical.sounds(5) if rt60 == args.rt60 and seed == 0)
        seeds = np.random.SeedSequence(10**4 + index).generate_state(3)
        env_seed, carrier_seed, ir_seed = (int(seed) for seed in seeds)
        envelope = so.gaussian_spectrogram(power.duration, FS, rng=env_seed)
        dry = envelope.to_sound(so.gaussian_noise(power.duration, FS, rng=carrier_seed)).ramp(power.ramp)
        ir = so.synth_ir(args.rt60, FS, drr_db=TYPICAL_DRR_DB, rng=ir_seed, **atypical.CONDITIONS[args.room])
        t20, _, _ = atypical.measure(ir)
        what = f"stimulus, {args.room.replace('_', ' ')} room, RT60 {args.rt60:g} s (T20 x 3 {t20:.2f} s)"
    stimulus = to_recording(power, fftconvolve(dry.data.ravel(), ir.data.ravel()))
    observed = power.analyze(stimulus)
    peak_db = float(10 * torch.log10(observed.max()))
    listening = Listening(args.out, bands, int(FS), LOW_DB, HIGH_DB, full_scale=FULL_SCALE)
    tag = f"rt{args.rt60:g}" + (f"-{args.room.replace('_', '-')}" if args.room else "")
    listening.write(f"{tag}-stimulus", what, stimulus)
    begin = time.perf_counter()
    model = Model(observed, power)
    posterior = infer(model)
    points, weights, _ = posterior._weights()
    quantiles = posterior.rt60_quantiles()
    listening.note(
        f"{tag}: RT60 5/50/95% {quantiles[0]:.3f} {quantiles[1]:.3f} {quantiles[2]:.3f} s, "
        f"{len(points)} RT60 points, {time.perf_counter() - begin:.0f} s; "
        f"picture scale {LOW_DB:g} to {HIGH_DB:g} dB "
        f"(stimulus peak {peak_db:.1f} dB)"
    )
    best = points[int(np.argmax(weights))]
    band, time_, sd = np.exp(best.log_theta)
    listening.note(
        f"{tag}: best point RT60 {best.rt60:.3f} s (mass {weights.max():.2f}), "
        f"band correlation {band:.1f} ERB, time correlation {1000 * time_:.0f} ms, sd {sd:.1f} dB "
        f"(truth {theta[0]}, {1000 * theta[1]:.0f}, {theta[2]})"
    )
    listening.write(
        f"{tag}-fit",
        f"best fit in a room of RT60 {best.rt60:.3f} s",
        render(power, best.levels, best.rt60, 1),
    )
    listening.write(
        f"{tag}-fit-source", "best fit: the source alone (dry)", render(power, best.levels, None, 1)
    )
    generator = torch.Generator().manual_seed(1)
    picks = torch.multinomial(
        torch.from_numpy(weights), args.posterior_draws, replacement=True, generator=generator
    )
    for index, pick in enumerate(picks.tolist()):
        point = points[pick]
        n_bands, n_windows = model.shape
        prior = Prior(torch.tensor(point.log_theta, dtype=torch.float64), n_bands, n_windows)
        expansion = Expansion.at(model, model.gain(point.rt60), point.levels)
        factor = torch.linalg.cholesky(expansion.hessian + prior.precision())
        noise = torch.randn(n_bands * n_windows, generator=generator, dtype=torch.float64)
        levels = (
            point.levels.reshape(-1)
            + torch.linalg.solve_triangular(factor.T, noise[:, None], upper=True)[:, 0]
        )
        listening.write(
            f"{tag}-posterior-{index}",
            f"posterior draw {index}: RT60 point {point.rt60:.3f} s, levels from its Laplace Gaussian",
            render(power, levels.reshape(n_bands, n_windows), point.rt60, 10 + index),
        )
    listening.save_as(f"manifest-{tag}.txt")


if __name__ == "__main__":
    main()

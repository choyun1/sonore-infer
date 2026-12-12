"""G18 pilot (2026-12-12, exploratory): the model judges proposed events on a URMP cello cut.

One harmonic source is fitted with events at the given times, and the fit is
scored by its Laplace log posterior (Laplace log evidence plus log structure
prior), as in ``search.py``'s screening. Run once per hypothesis and compare
the printed ``posterior`` values:

    python tools/corpora/pilot_model_events.py two '[[33.454,0.62,122.9],[34.110,0.49,184.5]]' 60
    python tools/corpora/pilot_model_events.py one '[[33.454,1.14,150.0]]' 60

Events are ``[onset_s, duration_s, f0_hz]`` in track time; the last argument is
the number of harmonics (starting spectrum falling 1 dB per harmonic). The cut
is 33.44 to 34.60 s of ``AuSep_2_vc_01_Jupiter.wav``, scaled to 65 dB SPL with
10 ms ramps. ``--urmp`` sets the URMP folder. A picture of the observed and
rendered cochleagrams and the fitted f0 goes to ``--out``.
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile  # noqa: E402
import torch  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

from sonore_infer.detect import Candidate  # noqa: E402
from sonore_infer.erb import erb_to_freq  # noqa: E402
from sonore_infer.model import Model  # noqa: E402
from sonore_infer.scene import evaluate  # noqa: E402
from sonore_infer.search import SourcePlan, build  # noqa: E402

FS = 20_000
START, DURATION, RAMP, LEVEL_DB = 33.44, 1.16, 0.010, 65.0
TRACK = ("01_Jupiter_vn_vc", "AuSep_2_vc_01_Jupiter.wav")


def cut(urmp: Path) -> np.ndarray:
    x, fs = soundfile.read(urmp / TRACK[0] / TRACK[1])
    g = np.gcd(int(fs), FS)
    x = resample_poly(x, FS // g, int(fs) // g)[int(START * FS) : int((START + DURATION) * FS)]
    x = x * (2e-5 * 10 ** (LEVEL_DB / 20) / np.sqrt(np.mean(x**2)))
    n = int(RAMP * FS)
    window = np.ones(len(x))
    window[:n] = np.linspace(0, 1, n)
    window[-n:] = np.linspace(1, 0, n)
    return x * window


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name")
    parser.add_argument("events", type=json.loads)
    parser.add_argument("harmonics", type=int, nargs="?", default=20)
    parser.add_argument("--urmp", type=Path, default=Path("/mnt/user-data/uploads/corpora/URMP"))
    parser.add_argument("--out", type=Path, default=Path("/tmp/ev"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    spectrum = tuple(-1.0 * k for k in range(args.harmonics))
    candidates = tuple(
        Candidate("harmonic", onset - START, duration, f0, 60.0, 1.0, index, spectrum)
        for index, (onset, duration, f0) in enumerate(args.events)
    )
    model = Model.default()
    cochleagram = model.observation()
    observed = cochleagram(torch.tensor(cut(args.urmp)))
    scene, init = build((SourcePlan("harmonic", candidates),), DURATION, FS, RAMP)
    started = time.time()
    result = evaluate(
        scene,
        [init],
        observed,
        cochleagram,
        steps=15000,
        tolerance=0.5,
        n_samples=32,
        sigma=model.likelihood_sd(cochleagram),
        generator=torch.Generator().manual_seed(0),
    )
    record = dict(
        name=args.name,
        n_events=len(args.events),
        loglik=float(result.fit.log_likelihood),
        laplace=float(result.evidence.laplace),
        structure=float(result.structure_log_prior),
        posterior=float(result.log_posterior_laplace),
        steps=len(result.fit.history),
        seconds=round(time.time() - started),
    )
    print(json.dumps(record))
    params = result.fit.params
    source = scene.sources[0]
    onsets, durations = source.event_times(params, scene.timing)
    times = [(round(float(o), 3), round(float(d), 3)) for o, d in zip(onsets, durations, strict=True)]
    print("events", times)
    f0 = erb_to_freq(source.f0_erb(params)).detach().numpy().ravel()
    print("f0 5th, 50th, 95th percentile [Hz]", np.round(np.percentile(f0, [5, 50, 95]), 1))
    with torch.no_grad():
        rendered = cochleagram(scene.render(params))
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax[0].imshow(observed.numpy(), origin="lower", aspect="auto", cmap="magma")
    ax[0].set_title("observed")
    low, high = float(observed.min()), float(observed.max())
    ax[1].imshow(rendered.numpy(), origin="lower", aspect="auto", cmap="magma", vmin=low, vmax=high)
    ax[1].set_title(f"{args.name}: rendered")
    ax[2].plot(f0)
    ax[2].set_ylabel("f0 [Hz]")
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / f"judge_{args.name}.png", dpi=70)


if __name__ == "__main__":
    main()

"""How much of each prior draw the model can see, for the mistuned harmonic's two hypotheses.

For seeds 0 to ``--draws`` - 1, draws a scene from each hypothesis's prior in
the stimulus's 0.5 s window (as ``mistuned_harmonic_samples.py`` does) and
counts: draws that cannot be rendered (an f0 that puts the top harmonic above
the Nyquist frequency, where the spectrum prior is undefined); draws with
some cochleagram channel above the 20 dB floor (by more than 1 dB) in at
least 5 windows (50 ms); the median number of such windows; and draws whose
peak would pass full scale at ``sound_files.FULL_SCALE_DB``.

    python tools/samples/prior_census.py
"""

import argparse
import math
import warnings

import numpy as np
import torch
from listening import prior_params
from mistuned_harmonic_samples import TIMING
from sound_files import FULL_SCALE_DB, REFERENCE_RMS

from sonore_infer.cochleagram import FFTCochleagram
from sonore_infer.scene import Harmonic, Scene, Whistle


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draws", type=int, default=300)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    cochleagram = FFTCochleagram()
    full_scale = REFERENCE_RMS * 10 ** (FULL_SCALE_DB / 20) * math.sqrt(2)
    hypotheses = {
        "one source": Scene((Harmonic("h0", 12),), TIMING),
        "harmonic plus whistle": Scene((Harmonic("h0", 12), Whistle("w0")), TIMING),
    }
    print(f"seeds 0 to {args.draws - 1}; visible = some channel above 21 dB in at least 5 windows")
    print("hypothesis  not_rendered  rendered  visible  median_windows_above  of  would_clip")
    for name, scene in hypotheses.items():
        failed, visible, clipped, windows = 0, 0, 0, []
        for seed in range(args.draws):
            try:
                waveform = scene.render(prior_params(scene, seed))
            except ValueError:
                failed += 1
                continue
            level = cochleagram(waveform)
            above = int((level > 21.0).any(0).sum())
            windows.append(above)
            visible += above >= 5
            clipped += float(waveform.abs().max()) > full_scale
        n_windows = level.shape[-1]
        print(f"{name}  {failed}  {len(windows)}  {visible}  {np.median(windows):g}  {n_windows}  {clipped}")


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()

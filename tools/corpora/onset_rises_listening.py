"""Pictures and click tracks for hearing the G16 (A) rise onsets on the listening sheet's clips.

For each clip this writes ``<name>_rises.png`` (the cochleagram with the
fixed detector's onsets in cyan and the added rise onsets in magenta, and
the rise curve with its 4 dB threshold) and ``<name>_both.wav`` (the clip
with a 3 kHz click at each fixed-detector onset and a 1.5 kHz click at each
added rise onset).

Rise onsets are as in ``check_onset_rises_urmp.py`` with theta = 4 dB (the
value chosen on URMP's fit half). An added onset is kept when it is more
than 50 ms from every fixed-detector onset and the clip's level at that
frame is at or above the fixed detector's threshold, so it falls inside an
event.

Two kinds of input:

- ``--sheet DIR``: the sheet's own clips as published (``<name>.wav`` and
  ``<name>_clicks.wav``, 20 kHz). The fixed detector's onsets are read back
  from the clicks track (the difference between the two files), so they are
  the published ones, detected on the whole recording. The level threshold
  for "inside an event" is computed from the clip, which is the whole
  recording for the speech clips and a 10 s cut for the others.
- ``--urmp DIR``: the music clips, cut from the full URMP tracks, with the
  fixed detector and its threshold run on the whole track.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile  # noqa: E402
import torch  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_onset_rises_urmp import channel_rise, rise_onsets  # noqa: E402

from sonore_infer.cochleagram import FFTCochleagram  # noqa: E402
from sonore_infer.event_detector import (  # noqa: E402
    HOP_S,
    WINDOW_S,
    detect_events,
    frame_levels,
    threshold_db,
)

FS = 20_000
THETA_DB = 4.0
TOL_S = 0.05
MUSIC = {  # name: (folder, file, start [s]), as on the sheet
    "music_violin": ("01_Jupiter_vn_vc", "AuSep_1_vn_01_Jupiter.wav", 12),
    "music_cello": ("01_Jupiter_vn_vc", "AuSep_2_vc_01_Jupiter.wav", 33),
    "music_flute": ("03_Dance_fl_cl", "AuSep_1_fl_03_Dance.wav", 45),
    "music_clarinet": ("03_Dance_fl_cl", "AuSep_2_cl_03_Dance.wav", 41),
    "music_trumpet": ("05_Entertainer_tpt_tpt", "AuSep_1_tpt_05_Entertainer.wav", 16),
    "music_tuba": ("21_Rejouissance_cl_tbn_tba", "AuSep_3_tba_21_Rejouissance.wav", 12),
}


def added_onsets(x: np.ndarray, fixed: np.ndarray, threshold: float) -> np.ndarray:
    """Rise onsets of a 20 kHz clip that are new (far from ``fixed``) and inside an event."""
    candidates = rise_onsets(channel_rise(x, FS), THETA_DB)
    levels = frame_levels(x, FS)
    keep = []
    for t in candidates:
        frame = int(round((t - WINDOW_S / 2) / HOP_S))
        if not 0 <= frame < len(levels) or levels[frame] < threshold:
            continue
        if len(fixed) and np.min(np.abs(fixed - t)) <= TOL_S:
            continue
        keep.append(t)
    return np.array(keep)


def write(out: Path, name: str, x: np.ndarray, fixed: np.ndarray, added: np.ndarray) -> None:
    duration = len(x) / FS
    c = FFTCochleagram(fs=FS, bass_gain=False)(torch.as_tensor(x[None], dtype=torch.float64))[0].numpy()
    rise = channel_rise(x, FS)
    fig, axes = plt.subplots(2, 1, figsize=(10, 3.6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.2]))
    top = np.percentile(c, 99.5)
    axes[0].imshow(c, aspect="auto", origin="lower", cmap="magma", vmin=top - 60, vmax=top,
                   extent=(0, duration, 0, c.shape[0]))  # fmt: skip
    axes[0].set_yticks([])
    axes[0].set_ylabel("channels")
    for a in fixed:
        axes[0].axvline(a, color="cyan", lw=0.8)
    for a in added:
        axes[0].axvline(a, color="magenta", lw=0.8, ls="--")
    title = f"{name}: {len(fixed)} onsets at silences (cyan), {len(added)} added rise onsets (magenta)"
    axes[0].set_title(title, fontsize=9, loc="left")
    t = np.arange(len(rise)) * HOP_S + WINDOW_S / 2
    axes[1].plot(t, rise, color="0.3", lw=0.7)
    axes[1].axhline(THETA_DB, color="magenta", lw=0.8, ls="--")
    axes[1].set_ylabel("rise [dB]")
    axes[1].set_xlabel("time [s]")
    axes[1].set_xlim(0, duration)
    fig.tight_layout()
    fig.savefig(out / f"{name}_rises.png", dpi=100)
    plt.close(fig)
    y = x.copy()
    n = int(0.004 * FS)
    ramp = np.hanning(n) * 0.4
    for times, freq in ((fixed, 3000), (added, 1500)):
        tick = ramp * np.sin(2 * np.pi * freq * np.arange(n) / FS)
        for a in times:
            if a <= 0:
                continue
            i = int(a * FS)
            y[i : i + n] += tick[: len(y) - i]
    soundfile.write(out / f"{name}_both.wav", np.clip(y, -1, 1), FS, subtype="PCM_16")
    print(f"{name}: {len(fixed)} fixed onsets, {len(added)} added", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheet", type=Path, help="folder of the sheet's clips and click tracks")
    parser.add_argument("--urmp", type=Path, help="folder of URMP's piece folders")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.sheet:
        for clicks_path in sorted(args.sheet.glob("*_clicks.wav")):
            name = clicks_path.name.removesuffix("_clicks.wav")
            if name.startswith("music"):
                continue
            x, fs = soundfile.read(args.sheet / f"{name}.wav")
            with_clicks, _ = soundfile.read(clicks_path)
            idx = np.flatnonzero(np.abs(with_clicks - x) > 0.02)
            fixed = idx[np.r_[True, np.diff(idx) > 0.01 * fs]] / fs if len(idx) else np.array([])
            threshold = threshold_db(frame_levels(x, FS))
            write(args.out, name, x, fixed, added_onsets(x, fixed, threshold))
    if args.urmp:
        for name, (folder, file, start) in MUSIC.items():
            x, fs = soundfile.read(args.urmp / folder / file)
            if x.ndim > 1:
                x = x.mean(axis=1)
            g = np.gcd(int(fs), FS)
            whole = resample_poly(x, FS // g, int(fs) // g)
            threshold = threshold_db(frame_levels(whole, FS))
            events = detect_events(whole, FS)
            clip = whole[int(start * FS) : int((start + 10) * FS)]
            fixed = events[:, 0] - start
            fixed = fixed[(fixed > 0) & (fixed < 10)]
            write(args.out, name, clip, fixed, added_onsets(clip, fixed, threshold))


if __name__ == "__main__":
    main()

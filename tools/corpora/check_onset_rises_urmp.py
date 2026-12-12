"""Prototype for decision G16 (A): onsets from level rises in the cochleagram's channels, checked on URMP.

The fixed detector (``sonore_infer.event_detector``) starts an event only
after a quiet gap, so it cannot mark a note that follows the previous one
with no silence (legato). This prototype adds a second kind of onset:

1. The model's cochleagram (``FFTCochleagram``, calibrated, 64 channels,
   25 ms windows every 10 ms) of the track at 20 kHz, in dB. Cells more
   than 60 dB below the track's 99th percentile cell are raised to that
   floor, so rises inside the noise floor do not count.
2. The **rise** at frame t: the mean over channels of
   ``max(0, level[t] - level[t - 3])``, how much the channels got louder
   over 30 ms, in dB.
3. A **rise onset** is a peak of the rise at least ``theta`` dB high, at
   most one per 50 ms, placed 20 ms before the peak frame.
4. An event of the fixed detector is split at every rise onset more than
   50 ms after its start and more than 50 ms before its end.

Settings: the 30 ms lag, the 60 dB floor and the 50 ms spacing were set
before scoring. ``theta`` is chosen from 1, 1.5, 2, 3, 4 and 6 dB as the
value with the best F score on the fit half of URMP (65 tracks), then
scored once on the test half (84 tracks). Scores compare detected onsets
with every note onset in the track's ``Notes_*.txt`` within 50 ms, one
detected onset per note.

Usage: python tools/corpora/check_onset_rises_urmp.py --urmp PATH [--cache DIR]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile
import torch
from scipy.signal import find_peaks, resample_poly

from sonore_infer.cochleagram import FFTCochleagram
from sonore_infer.event_detector import HOP_S, WINDOW_S, detect_events

TRACKS = Path(__file__).resolve().parents[2] / "corpora" / "urmp_tracks.csv"
FS = 20_000
LAG = 3
FLOOR_DB = 60.0
TOL_S = 0.05
THETAS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FAMILY = {"vn": "strings", "va": "strings", "vc": "strings", "db": "strings",
          "tpt": "brass", "hn": "brass", "tbn": "brass", "tba": "brass"}  # fmt: skip


def channel_rise(x: np.ndarray, fs: int) -> np.ndarray:
    """Mean rise [dB] over channels across 30 ms, one value per 10 ms frame."""
    g = np.gcd(int(fs), FS)
    y = resample_poly(x, FS // g, int(fs) // g)
    with torch.no_grad():
        c = FFTCochleagram(fs=FS, bass_gain=False)(torch.as_tensor(y[None], dtype=torch.float64))[0].numpy()
    c = np.maximum(c, np.percentile(c, 99) - FLOOR_DB)
    rise = np.zeros(c.shape[1])
    rise[LAG:] = np.maximum(c[:, LAG:] - c[:, :-LAG], 0).mean(axis=0)
    return rise


def rise_onsets(rise: np.ndarray, theta: float) -> np.ndarray:
    peaks, _ = find_peaks(rise, height=theta, distance=int(round(TOL_S / HOP_S)))
    return peaks * HOP_S + WINDOW_S / 2 - 0.02


def split_onsets(events: np.ndarray, extra: np.ndarray) -> np.ndarray:
    """Onsets of the fixed detector's events, plus the extra onsets that fall well inside an event."""
    onsets = list(events[:, 0])
    for t in extra:
        k = np.searchsorted(events[:, 0], t) - 1
        if k >= 0 and events[k, 0] + TOL_S < t < events[k, 1] - TOL_S:
            onsets.append(t)
    return np.sort(np.array(onsets))


def score(tracks: list[dict], theta: float | None) -> tuple[float, float, float, float]:
    """Precision, recall, F, and the share of legato note onsets found."""
    detected = notes = matched = legato = legato_found = 0
    for t in tracks:
        det = t["events"][:, 0] if theta is None else split_onsets(t["events"], rise_onsets(t["rise"], theta))
        on, leg = t["onsets"], t["legato"]
        used: set[int] = set()
        for d in det:
            j = int(np.argmin(np.abs(on - d)))
            if abs(on[j] - d) <= TOL_S and j not in used:
                used.add(j)
        detected, notes, matched = detected + len(det), notes + len(on), matched + len(used)
        legato += int(leg.sum())
        if leg.any() and len(det):
            legato_found += int(np.sum(np.min(np.abs(on[leg][:, None] - det[None, :]), axis=1) <= TOL_S))
    p, r = matched / detected, matched / notes
    return p, r, 2 * p * r / (p + r), legato_found / legato


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--urmp", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=None, help="folder for per-track results")
    args = parser.parse_args()
    tracks = []
    for row in csv.DictReader(open(TRACKS, newline="")):
        cached = args.cache / (row["audio"] + ".npz") if args.cache else None
        if cached and cached.exists():
            z = np.load(cached)
            events, rise = z["events"], z["rise"]
        else:
            x, fs = soundfile.read(args.urmp / row["folder"] / row["audio"])
            if x.ndim > 1:
                x = x.mean(axis=1)
            events, rise = detect_events(x, fs), channel_rise(x, fs)
            if cached:
                cached.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cached, events=events, rise=rise)
        notes = np.loadtxt(args.urmp / row["folder"] / row["notes"], ndmin=2)
        notes = notes[np.argsort(notes[:, 0])]
        onsets, offsets = notes[:, 0], notes[:, 0] + notes[:, 2]
        legato = np.r_[False, onsets[1:] - offsets[:-1] < 0.02]
        tracks.append(dict(events=events, rise=rise, onsets=onsets, legato=legato, half=row["half"],
                           family=FAMILY.get(row["instrument"], "woodwinds")))  # fmt: skip
        print(f"{row['audio']}: {len(onsets)} notes, {int(legato.sum())} with no silence before", flush=True)

    fit = [t for t in tracks if t["half"] == "fit"]
    test = [t for t in tracks if t["half"] != "fit"]
    line = "P {:.3f}  R {:.3f}  F {:.3f}  legato onsets found {:.3f}"
    print(f"\nfit half ({len(fit)} tracks)")
    print("  fixed detector only:      " + line.format(*score(fit, None)))
    best = max(THETAS, key=lambda th: score(fit, th)[2])
    for th in THETAS:
        print(f"  + rise onsets, {th:3.1f} dB:   " + line.format(*score(fit, th)))
    print(f"\ntest half ({len(test)} tracks), theta {best} dB chosen on the fit half")
    families = ("strings", "woodwinds", "brass")
    groups = [("all", test)] + [(f, [t for t in test if t["family"] == f]) for f in families]
    for name, group in groups:
        print(f"  {name} ({len(group)} tracks)")
        print("    fixed detector only: " + line.format(*score(group, None)))
        print("    + rise onsets:       " + line.format(*score(group, best)))


if __name__ == "__main__":
    main()

"""Check the event detector against URMP's note annotations (design sound-statistics, G5).

Runs :func:`sonore_infer.event_detector.detect_events` with its fixed
default settings on every single-instrument track of URMP (``AuSep_*.wav``,
listed in ``corpora/urmp_tracks.csv``) and compares with the track's notes
(``Notes_*.txt``: onset [s], pitch [Hz], duration [s] per note).

- **Label events**: the notes, with consecutive notes joined into one event
  when the gap between them is shorter than the detector's minimum gap
  (20 ms), since such notes are played without a break (legato) and no
  level-based rule can separate them.
- The same measures as ``check_detector_librispeech.py``: events per second,
  onset precision and recall within 50 ms, label rests found, onset lag,
  and quartiles of log10 rest and duration.
- Also printed per instrument family (strings, woodwinds, brass), since
  bowed and blown notes start and stop differently.

The data stay on Cho's PC. Point the script at the folder holding the 44
piece folders (``01_Jupiter_vn_vc`` and so on): ``--urmp PATH``, or
``SONORE_CORPORA`` set to the folder that holds ``URMP``.

Usage: python tools/corpora/check_detector_urmp.py [--urmp PATH]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile

from sonore_infer.event_detector import DEFAULT_SETTINGS, detect_events, rests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_detector_librispeech import TOLERANCE_S, match_count, quartiles  # noqa: E402

TRACKS = Path(__file__).resolve().parents[2] / "corpora" / "urmp_tracks.csv"
FAMILY = {
    "vn": "strings", "va": "strings", "vc": "strings", "db": "strings",
    "fl": "woodwinds", "ob": "woodwinds", "cl": "woodwinds", "sax": "woodwinds", "bn": "woodwinds",
    "tpt": "brass", "hn": "brass", "tbn": "brass", "tba": "brass",
}  # fmt: skip


def note_events(path: Path) -> np.ndarray:
    """Notes as (onset, offset) rows, joining notes separated by less than the minimum gap."""
    notes = np.loadtxt(path, ndmin=2)
    notes = notes[np.argsort(notes[:, 0])]
    events: list[list[float]] = []
    for onset, _, duration in notes:
        if events and onset - events[-1][1] < DEFAULT_SETTINGS.min_gap_s:
            events[-1][1] = max(events[-1][1], onset + duration)
        else:
            events.append([onset, onset + duration])
    return np.array(events, dtype=float).reshape(-1, 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--urmp", type=Path, help="folder holding the 44 piece folders")
    args = parser.parse_args()
    root = args.urmp
    if root is None:
        if "SONORE_CORPORA" not in os.environ:
            raise SystemExit("give --urmp PATH or set SONORE_CORPORA")
        root = Path(os.environ["SONORE_CORPORA"]) / "URMP"
    with open(TRACKS, newline="") as f:
        tracks = list(csv.DictReader(f))

    groups: dict[str, dict] = defaultdict(
        lambda: dict(seconds=0.0, labels=0, later=0, detected=0, matched=0, found=0, lags=[], rests=[],
                     durations=[], label_rests=[], label_durations=[], joined=0, notes=0)
    )  # fmt: skip
    missing = []
    for i, track in enumerate(tracks, 1):
        folder = root / track["folder"]
        audio, notes = folder / track["audio"], folder / track["notes"]
        if not audio.exists() or not notes.exists():
            missing.append(str(audio if not audio.exists() else notes))
            print(f"[{i:3d}/{len(tracks)}] MISSING {missing[-1]}", flush=True)
            continue
        x, fs = soundfile.read(audio)
        if x.ndim > 1:
            x = x.mean(axis=1)
        reference = note_events(notes)
        events = detect_events(x, fs)
        n_notes = len(np.loadtxt(notes, ndmin=2))
        for name in ("all", FAMILY[track["instrument"]]):
            g = groups[name]
            g["seconds"] += len(x) / fs
            g["labels"] += len(reference)
            g["later"] += max(len(reference) - 1, 0)
            g["detected"] += len(events)
            g["matched"] += match_count(events[:, 0], reference[:, 0])
            g["notes"] += n_notes
            g["joined"] += n_notes - len(reference)
            for k in range(1, len(reference)):
                start, stop = reference[k - 1, 1], reference[k, 0]
                spans = (events[:, 0] <= start + 0.01) & (events[:, 1] >= stop - 0.01)
                g["found"] += int(not np.any(spans))
                if len(events):
                    g["lags"].append(events[np.argmin(np.abs(events[:, 0] - stop)), 0] - stop)
            g["rests"] += rests(events).tolist()
            g["durations"] += (events[:, 1] - events[:, 0]).tolist()
            g["label_rests"] += rests(reference).tolist()
            g["label_durations"] += (reference[:, 1] - reference[:, 0]).tolist()
        print(f"[{i:3d}/{len(tracks)}] {track['audio']}: {n_notes} notes, {len(events)} events", flush=True)

    print(
        f"\nURMP: {len(tracks) - len(missing)} tracks read, {len(missing)} missing;"
        f" tolerance {TOLERANCE_S * 1000:.0f} ms"
    )
    for name in ("all", "strings", "woodwinds", "brass"):
        g = groups[name]
        if not g["labels"]:
            continue
        precision, recall = g["matched"] / g["detected"], g["matched"] / g["labels"]
        lags = np.percentile(np.array(g["lags"]) * 1000, [10, 25, 50, 75, 90])
        print(
            f"\n{name}: {g['seconds'] / 3600:.2f} h, {g['notes']} notes,"
            f" {g['joined']} joined to the note before"
        )
        print(f"  labels   {g['labels']} events, {g['labels'] / g['seconds']:.2f} per second")
        print(f"  detector {g['detected']} events, {g['detected'] / g['seconds']:.2f} per second")
        print(f"  onsets matching label onsets: precision {precision:.3f}, recall {recall:.3f}")
        print(f"  label rests found: {g['found'] / max(g['later'], 1):.3f}")
        print("  onset lag [ms], percentiles 10 25 50 75 90: " + " ".join(f"{v:.0f}" for v in lags))
        print(f"  label rests        {quartiles([r for r in g['label_rests'] if r > 0])}")
        print(f"  detector rests     {quartiles(g['rests'])}")
        print(f"  label durations    {quartiles(g['label_durations'])}")
        print(f"  detector durations {quartiles(g['durations'])}")


if __name__ == "__main__":
    main()

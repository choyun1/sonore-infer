"""One fixed event detector for recordings of a single source (design sound-statistics, G5 (B)).

The timing prior (methods.md §1.2) is over the durations of a source's
events and the rests between them. To measure it from recordings, each
recording of one source is cut into events: stretches where the source is
sounding, separated by stretches where it is quiet. G5 (B) asks for one rule
for every corpus, with its settings fixed before any rest statistic is
looked at; corpus labels are used only to check it.

The rule, on a mono waveform:

1. **Level.** The RMS level in dB of 25 ms Hann windows every 10 ms, the
   window and hop of the model's cochleagram (methods.md §1.7).
2. **Threshold.** A frame is *sounding* when its level is at or above
   ``max(L95 - drop_db, L05 + floor_margin_db)``, where L95 and L05 are the
   95th and 5th percentiles of the recording's frame levels. The first term
   puts the threshold a fixed distance below the recording's loud level, so
   it does not depend on recording gain. The second keeps it above the
   recording's background, for noisy recordings where L95 - drop_db would
   fall into the noise.
3. **Gaps.** A run of quiet frames shorter than ``min_gap_s`` between two
   sounding runs is filled in (the two become one event).
4. **Events.** A sounding run shorter than ``min_event_s`` is dropped.

Each event's onset is its first sounding frame's center and its offset its
last sounding frame's center plus one hop. A rest is the time from one
event's offset to the next one's onset.

The default settings (:data:`DEFAULT_SETTINGS`) were chosen on 2026-12-05,
before any recording was analyzed, and are not to be tuned to rest
statistics: drop 30 dB, floor margin 10 dB, minimum gap 20 ms and minimum
event 20 ms (each two hops). The 25 ms window smooths the level, so a dip or
a burst much shorter than the window is smeared rather than resolved: an
event 30 dB above threshold measures up to about one window longer than it
is, and its rests correspondingly shorter (tested in
``tests/test_event_detector.py``). The model's cochleagram smooths sound the
same way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

WINDOW_S = 0.025
HOP_S = 0.010


@dataclass(frozen=True)
class DetectorSettings:
    """The detector's four settings (see the module docstring)."""

    drop_db: float = 30.0
    floor_margin_db: float = 10.0
    min_gap_s: float = 0.020
    min_event_s: float = 0.020


DEFAULT_SETTINGS = DetectorSettings()


def frame_levels(waveform: ArrayLike, fs: float) -> np.ndarray:
    """RMS level [dB re 1] of each 25 ms Hann window, every 10 ms; window m starts at sample m * hop."""
    x = np.asarray(waveform, dtype=float)
    width = int(round(WINDOW_S * fs))
    hop = int(round(HOP_S * fs))
    if len(x) < width:
        x = np.pad(x, (0, width - len(x)))
    window = np.hanning(width)
    window /= window.sum()
    n_frames = 1 + (len(x) - width) // hop
    frames = np.lib.stride_tricks.sliding_window_view(x, width)[::hop][:n_frames]
    power = frames**2 @ window
    return 10 * np.log10(np.maximum(power, 1e-20))


def threshold_db(levels: np.ndarray, settings: DetectorSettings = DEFAULT_SETTINGS) -> float:
    """The level [dB] at or above which a frame counts as sounding."""
    loud, background = np.percentile(levels, [95, 5])
    return float(max(loud - settings.drop_db, background + settings.floor_margin_db))


def detect_events(
    waveform: ArrayLike, fs: float, settings: DetectorSettings = DEFAULT_SETTINGS
) -> np.ndarray:
    """Events of a one-source recording, as an array of shape ``(n, 2)``: onset and offset [s]."""
    levels = frame_levels(waveform, fs)
    sounding = levels >= threshold_db(levels, settings)
    min_gap = int(round(settings.min_gap_s / HOP_S))
    min_event = int(round(settings.min_event_s / HOP_S))
    runs = _runs(sounding)
    merged: list[list[int]] = []
    for start, stop in runs:
        if merged and start - merged[-1][1] < min_gap:
            merged[-1][1] = stop
        else:
            merged.append([start, stop])
    kept = [(a, b) for a, b in merged if b - a >= min_event]
    center = WINDOW_S / 2
    return np.array([(a * HOP_S + center, b * HOP_S + center) for a, b in kept], dtype=float).reshape(-1, 2)


def rests(events: np.ndarray) -> np.ndarray:
    """Rests [s] between consecutive events: each onset minus the previous offset."""
    events = np.asarray(events, dtype=float).reshape(-1, 2)
    return events[1:, 0] - events[:-1, 1]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open index ranges ``[start, stop)`` of the True runs of a boolean array."""
    padded = np.concatenate([[False], mask, [False]]).astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))

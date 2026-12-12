"""Pictures and sounds for listening to the event detector's cuts (design sound-statistics, G5).

For each sample clip (at most 10 s, resampled to the model's 20 kHz) this
writes:

- ``<name>.png``: the cochleagram (FFT cochleagram, channels calibrated),
  the frame level with the detector's threshold, the detector's events,
  and, where the corpus has them, the label events (and word onsets for
  speech);
- ``<name>.flac``: the clip;
- ``<name>_clicks.flac``: the clip with a short click at each detected
  event onset, so the cut points can be heard.

The detector runs with its fixed default settings on the whole recording
the clip was cut from (as it will in the corpus statistics), so its
threshold comes from the whole recording's level percentiles; the picture
and sounds then show the clip's window.

Usage: called from a driver that supplies the clips; see ``make_panel``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile  # noqa: E402
import torch  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

from sonore_infer.cochleagram import FFTCochleagram  # noqa: E402
from sonore_infer.event_detector import (  # noqa: E402
    HOP_S,
    WINDOW_S,
    detect_events,
    frame_levels,
    threshold_db,
)

FS = 20_000
CLIP_S = 10.0


def to_model_rate(x: np.ndarray, fs: int) -> np.ndarray:
    """Mono, resampled to 20 kHz."""
    if x.ndim > 1:
        x = x.mean(axis=1)
    g = np.gcd(int(fs), FS)
    return resample_poly(x, FS // g, int(fs) // g)


def loudest_window(x: np.ndarray, length_s: float = CLIP_S) -> int:
    """Start sample of the ``length_s`` window with the highest mean frame level (1 s steps)."""
    n = int(length_s * FS)
    if len(x) <= n:
        return 0
    levels = frame_levels(x, FS)
    per_s = int(round(1 / HOP_S))
    width = int(round(length_s / HOP_S))
    starts = range(0, len(levels) - width, per_s)
    best = max(starts, key=lambda s: float(np.mean(levels[s : s + width])))
    return int(round(best * HOP_S * FS))


def make_panel(
    out: Path,
    name: str,
    title: str,
    x: np.ndarray,
    labels: np.ndarray | None = None,
    word_onsets: np.ndarray | None = None,
    recording: np.ndarray | None = None,
    start: int = 0,
) -> dict:
    """Write the picture and both sounds for one 20 kHz clip; return its event counts.

    ``recording`` is the whole 20 kHz recording the clip starts ``start``
    samples into; the detector and its threshold use it. Without it the clip
    is taken as the whole recording.
    """
    if recording is None:
        recording, start = x, 0
    gain = 0.5 / max(np.max(np.abs(x)), 1e-9)
    x = x * gain
    recording = recording * gain
    t0 = start / FS
    duration = len(x) / FS
    events = detect_events(recording, FS) - t0
    events = events[(events[:, 1] > 0) & (events[:, 0] < duration)]
    events = np.clip(events, 0, duration)
    threshold = threshold_db(frame_levels(recording, FS))
    levels = frame_levels(x, FS)
    times = np.arange(len(levels)) * HOP_S + WINDOW_S / 2
    cochleagram = FFTCochleagram(fs=FS, bass_gain=False)
    c = cochleagram(torch.as_tensor(x[None], dtype=torch.float64))[0].numpy()

    rows = 3 if labels is not None else 2
    fig, axes = plt.subplots(
        rows, 1, figsize=(10, 4.2 + 0.5 * (rows - 2)), sharex=True,
        gridspec_kw=dict(height_ratios=[3, 1.4] + ([0.6] if rows == 3 else [])),
    )  # fmt: skip
    top = np.percentile(c, 99.5)
    axes[0].imshow(
        c, aspect="auto", origin="lower", cmap="magma", vmin=top - 60, vmax=top,
        extent=(0, duration, 0, c.shape[0]),
    )  # fmt: skip
    cfs = cochleagram.cfs
    ticks = [i for i in range(0, len(cfs), 12)]
    axes[0].set_yticks([i + 0.5 for i in ticks], [f"{cfs[i]:.0f}" for i in ticks])
    axes[0].set_ylabel("channel CF [Hz]")
    axes[0].set_title(title, fontsize=10, loc="left")
    axes[1].plot(times, levels, color="0.3", lw=0.8)
    axes[1].axhline(threshold, color="tab:red", lw=0.8, ls="--", label="threshold")
    low = np.percentile(levels, 1) - 3
    for a, b in events:
        axes[1].axvspan(a, b, color="tab:blue", alpha=0.25, lw=0)
        axes[0].axvline(a, color="cyan", lw=0.6, alpha=0.8)
    axes[1].set_ylim(min(low, threshold - 3), np.max(levels) + 3)
    axes[1].set_ylabel("level [dB]")
    axes[1].legend(loc="lower right", fontsize=7, frameon=False)
    if labels is not None:
        for a, b in labels:
            axes[2].axvspan(a, b, ymin=0.15, ymax=0.85, color="tab:orange", alpha=0.7, lw=0)
        if word_onsets is not None:
            for a in word_onsets:
                axes[2].axvline(a, color="k", lw=0.6)
        axes[2].set_yticks([])
        axes[2].set_ylabel("labels", rotation=0, ha="right", va="center")
    axes[-1].set_xlabel("time [s]")
    axes[-1].set_xlim(0, duration)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=110)
    plt.close(fig)

    soundfile.write(out / f"{name}.flac", x, FS, subtype="PCM_16")
    clicks = x.copy()
    n = int(0.004 * FS)
    tick = 0.4 * np.sin(2 * np.pi * 3000 * np.arange(n) / FS) * np.hanning(n)
    for a in events[:, 0]:
        if a <= 0:
            continue  # event began before the clip
        i = int(a * FS)
        clicks[i : i + n] += tick[: len(clicks) - i]
    soundfile.write(out / f"{name}_clicks.flac", np.clip(clicks, -1, 1), FS, subtype="PCM_16")
    rests = events[1:, 0] - events[:-1, 1]
    return dict(
        events=len(events),
        per_s=len(events) / duration,
        median_rest_ms=float(np.median(rests) * 1000) if len(rests) else float("nan"),
        labels=None if labels is None else len(labels),
    )

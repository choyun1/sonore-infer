"""Sound files and spectrogram pictures for the experiment pages' listening sections.

Two writers, used by the scripts in this folder:

- :func:`write_flac`: a waveform in the model's units (pascal-like, with
  ``REFERENCE_RMS`` = 0 dB) as a 16-bit mono FLAC file (lossless: the same
  samples a WAV file would hold, about a tenth of the size for these
  sounds; design listening-samples V3), at one fixed gain
  for every file (:data:`FULL_SCALE_DB`), so that two files differ in
  loudness exactly as the model's sounds differ in level. A sound whose
  peak would pass full scale is turned down until its peak is at full
  scale, and the number of dB it was turned down is returned, for the
  page to state.
- :func:`write_spectrogram`: a cochleagram (the model's own time-frequency
  picture, the one its likelihood compares) as a small SVG file: the
  levels as an embedded PNG image, with time and frequency axes. Every
  picture on a page uses the same dB range, so colors compare across
  pictures.

The pictures use only the standard library and numpy; the sound files use
soundfile (libsndfile), which sonore already requires.
"""

from __future__ import annotations

import base64
import math
import re
import struct
import zlib
from pathlib import Path

import numpy as np
import soundfile

REFERENCE_RMS = 1e-6  # the model's 0 dB, as in sonore_infer.cochleagram

# A sinusoid at this level [dB re REFERENCE_RMS] has its peak at digital full scale.
# At 100 dB, a 60 dB component peaks 40 dB below full scale and the 12-component
# stimuli of milestone (a) about 18 dB below it.
FULL_SCALE_DB = 100.0

# 9 points of matplotlib's viridis color map, interpolated linearly between them.
VIRIDIS = np.array(
    [
        [68, 1, 84],
        [71, 44, 122],
        [59, 81, 139],
        [44, 113, 142],
        [33, 144, 141],
        [39, 173, 129],
        [92, 200, 99],
        [170, 220, 50],
        [253, 231, 37],
    ],
    dtype=float,
)


def write_flac(path: Path, waveform: np.ndarray, fs: int, full_scale: float | None = None) -> float:
    """Write ``waveform`` (model units) to ``path``; return the dB it was turned down (0 if none).

    ``full_scale`` is the waveform value written as digital full scale; by
    default that of :data:`FULL_SCALE_DB`, for the scene model's units. A
    model in other units (the source-and-room model, in sonore's) gives its own.
    """
    if full_scale is None:
        full_scale = REFERENCE_RMS * 10 ** (FULL_SCALE_DB / 20) * math.sqrt(2)
    samples = np.asarray(waveform, dtype=float) / full_scale
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    turned_down_db = 0.0
    if peak > 1.0:
        turned_down_db = 20 * math.log10(peak)
        samples = samples / peak
    pcm = np.round(np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(path), pcm, fs, format="FLAC", subtype="PCM_16")
    return turned_down_db


def _png(rgb: np.ndarray) -> bytes:
    """An RGB image (rows, columns, 3; uint8) as PNG bytes."""
    height, width, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def colors(level_db: np.ndarray, low_db: float, high_db: float) -> np.ndarray:
    """``level_db`` mapped to viridis between ``low_db`` and ``high_db``, as uint8 RGB."""
    position = np.clip((level_db - low_db) / (high_db - low_db), 0.0, 1.0) * (len(VIRIDIS) - 1)
    below = np.floor(position).astype(int).clip(0, len(VIRIDIS) - 2)
    fraction = (position - below)[..., None]
    return np.round(VIRIDIS[below] * (1 - fraction) + VIRIDIS[below + 1] * fraction).astype(np.uint8)


def write_spectrogram(
    path: Path | None,
    level_db: np.ndarray,
    cfs: np.ndarray,
    window_times: np.ndarray,
    low_db: float,
    high_db: float,
    title: str = "",
) -> str:
    """Write a cochleagram (channels by windows, dB) as an SVG picture with axes.

    Returns the SVG text; with ``path`` None nothing is written. Low
    channels are at the bottom. Levels at or below ``low_db`` are dark
    purple and levels at or above ``high_db`` yellow.
    """
    n_channels, n_windows = level_db.shape
    image = colors(level_db[::-1], low_db, high_db)
    # each cell 4 x 2 pixels of the picture's own size: wide enough to read at 10 ms per window
    cell_w, cell_h = 4, 2
    left, right, top, bottom = 34, 6, 14 if title else 4, 22
    width, height = n_windows * cell_w, n_channels * cell_h
    total_w, total_h = left + width + right, top + height + bottom
    data = base64.b64encode(_png(image)).decode("ascii")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w} {total_h}" width="{total_w * 2}" '
        f'height="{total_h * 2}" font-family="sans-serif" font-size="7">',
        "<style>text{fill:#333}line{stroke:#333}"
        "@media (prefers-color-scheme: dark){text{fill:#ccc}line{stroke:#ccc}}</style>",
    ]
    if title:
        parts.append(f'<text x="{left}" y="9">{title}</text>')
    parts.append(
        f'<image x="{left}" y="{top}" width="{width}" height="{height}" preserveAspectRatio="none" '
        f'style="image-rendering:pixelated" href="data:image/png;base64,{data}"/>'
    )
    # frequency ticks at round values inside the channels' range, placed by channel
    for freq in (100, 300, 1000, 3000):
        if cfs[0] <= freq <= cfs[-1]:
            channel = float(np.interp(math.log(freq), np.log(cfs), np.arange(n_channels)))
            y = top + height - (channel + 0.5) * cell_h
            label = f"{freq // 1000}k" if freq >= 1000 else str(freq)
            parts.append(f'<line x1="{left - 3}" x2="{left}" y1="{y:.1f}" y2="{y:.1f}"/>')
            parts.append(f'<text x="{left - 5}" y="{y + 2.5:.1f}" text-anchor="end">{label}</text>')
    parts.append(
        f'<text x="4" y="{top + height / 2:.1f}" transform="rotate(-90 4 {top + height / 2:.1f})" '
        f'text-anchor="middle" dominant-baseline="hanging">Hz</text>'
    )
    # time ticks every 100 ms
    duration = window_times[-1] + (window_times[1] - window_times[0])
    for tick in np.arange(0.0, duration + 1e-9, 0.1):
        x = left + tick / duration * width
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top + height}" y2="{top + height + 3}"/>')
        parts.append(f'<text x="{x:.1f}" y="{top + height + 10}" text-anchor="middle">{tick:.1f}</text>')
    parts.append(f'<text x="{left + width}" y="{top + height + 19}" text-anchor="end">s</text>')
    parts.append("</svg>")
    svg = "\n".join(parts) + "\n"
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(svg, encoding="utf-8")
    return svg


def write_contact_sheet(path: Path, panels: list[str], columns: int = 4) -> None:
    """Write several SVG pictures from :func:`write_spectrogram` side by side, ``columns`` to a row."""
    sizes = [
        tuple(float(v) for v in re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', panel).groups())
        for panel in panels
    ]
    width, height = max(w for w, _ in sizes), max(h for _, h in sizes)
    rows = math.ceil(len(panels) / columns)
    total_w, total_h = columns * width, rows * height
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w} {total_h}" '
        f'width="{total_w * 1.2:.0f}" height="{total_h * 1.2:.0f}">'
    ]
    for index, panel in enumerate(panels):
        x, y = (index % columns) * width, (index // columns) * height
        inner = re.sub(r"^<svg [^>]*>", "", panel.strip()).removesuffix("</svg>")
        parts.append(
            f'<svg x="{x}" y="{y}" width="{width}" height="{height}" font-family="sans-serif" '
            f'font-size="7">{inner}</svg>'
        )
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")

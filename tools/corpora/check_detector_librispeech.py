"""Check the event detector against LibriSpeech's forced-aligned word timings (design sound-statistics, G5).

Reads LibriSpeech ``dev-clean`` (the FLAC files, either as LibriSpeech's own
folders or as the openslr/librispeech_asr Parquet file on Hugging Face, which
holds the same files) and the Montreal Forced Aligner TextGrids (Zenodo
2619474), runs :func:`sonore_infer.event_detector.detect_events` with its
fixed default settings on every file, and compares with events from the
alignment:

- **Label events**: runs of aligned words with no silence between them. The
  aligner marks silences as intervals with empty text; each one breaks a
  run, and its duration is a label rest.
- **Onset agreement**: a detector onset matches a label onset when they are
  within 50 ms, each used once. Precision is the fraction of detector onsets
  matched, recall the fraction of label onsets matched.
- **Pause recall**: the same recall, leaving out each file's first label
  onset, where the aligner's boundary is least reliable (files start with a
  short silence that the aligner often gives to the first word).
- **Pauses found**: the fraction of label rests (aligner silences between
  two label events) that the detector also leaves quiet: no detected event
  spans the whole silence, give or take 10 ms.
- **Onset lag**: for each label onset after the first in its file, the
  nearest detector onset minus the label onset [ms], as percentiles.
- **Word onsets**: the fraction of detector onsets within 50 ms of the onset
  of any word (whether or not a silence comes before it).
- **Distributions**: quartiles of log10 rest and log10 event duration [s]
  for the detector and for the labels, pooled over files.

The same is printed for drops of 20 and 40 dB, to show how much the result
depends on that setting. Those runs are information only: the setting is
not chosen from them (G5 (B)).

Usage: python tools/corpora/check_detector_librispeech.py --parquet PATH | --flac-dir PATH --alignments PATH
"""

from __future__ import annotations

import argparse
import io
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import soundfile

from sonore_infer.event_detector import DEFAULT_SETTINGS, DetectorSettings, detect_events, rests

TOLERANCE_S = 0.050
INTERVAL = re.compile(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "(.*?)"')


def read_words(path: Path) -> list[tuple[float, float, str]]:
    """The words tier of a TextGrid as (start, end, text); silences have empty text."""
    text = path.read_text()
    words = text.split('name = "words"', 1)[1].split('name = "phones"', 1)[0]
    return [(float(a), float(b), t) for a, b, t in INTERVAL.findall(words)]


def label_events(words: list[tuple[float, float, str]]) -> np.ndarray:
    """Runs of words not separated by a silence interval, as (onset, offset) rows."""
    events: list[list[float]] = []
    previous_silent = True
    for start, end, text in words:
        if not text:
            previous_silent = True
            continue
        if previous_silent or not events:
            events.append([start, end])
        else:
            events[-1][1] = end
        previous_silent = False
    return np.array(events, dtype=float).reshape(-1, 2)


def match_count(detected: np.ndarray, reference: np.ndarray) -> int:
    """Number of detected times within the tolerance of a reference time, each reference used once."""
    used = np.zeros(len(reference), bool)
    count = 0
    for t in detected:
        distance = np.where(used, np.inf, np.abs(reference - t))
        if len(distance) and distance.min() <= TOLERANCE_S:
            used[int(distance.argmin())] = True
            count += 1
    return count


def recordings(args: argparse.Namespace) -> Iterator[tuple[str, np.ndarray, int]]:
    """(utterance id, waveform, sample rate) for every dev-clean file."""
    if args.parquet:
        import pyarrow.parquet as pq

        table = pq.ParquetFile(args.parquet)
        for batch in table.iter_batches(batch_size=64, columns=["id", "audio"]):
            for row in batch.to_pylist():
                x, fs = soundfile.read(io.BytesIO(row["audio"]["bytes"]))
                yield row["id"], x, fs
    else:
        for path in sorted(Path(args.flac_dir).rglob("*.flac")):
            x, fs = soundfile.read(path)
            yield path.stem, x, fs


def quartiles(values: list[float]) -> str:
    """Count and 25th, 50th, 75th percentiles of log10 values."""
    v = np.log10(np.asarray(values))
    q = np.percentile(v, [25, 50, 75])
    median_ms = 10 ** q[1] * 1000
    return f"n {len(v):6d}  log10 quartiles {q[0]:6.2f} {q[1]:6.2f} {q[2]:6.2f}  ({median_ms:5.0f} ms median)"


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--parquet", type=Path, help="openslr/librispeech_asr clean/validation/0000.parquet")
    source.add_argument("--flac-dir", type=Path, help="LibriSpeech/dev-clean")
    parser.add_argument(
        "--alignments",
        type=Path,
        required=True,
        help="folder holding dev-clean/<speaker>/<chapter>/*.TextGrid",
    )
    parser.add_argument("--limit", type=int, default=0, help="stop after this many files (0: all)")
    args = parser.parse_args()

    grids = {p.stem: p for p in args.alignments.rglob("*.TextGrid")}
    settings = {
        "drop 30 dB (default)": DEFAULT_SETTINGS,
        "drop 20 dB": DetectorSettings(drop_db=20.0),
        "drop 40 dB": DetectorSettings(drop_db=40.0),
    }
    totals = {
        name: dict(
            onsets=0,
            matched=0,
            later_matched=0,
            word_matched=0,
            pauses_found=0,
            lags=[],
            rests=[],
            durations=[],
        )
        for name in settings
    }
    labels = dict(onsets=0, later=0, rests=[], durations=[], seconds=0.0)
    files = missing = 0
    for utterance, x, fs in recordings(args):
        if utterance not in grids:
            missing += 1
            continue
        words = read_words(grids[utterance])
        reference = label_events(words)
        word_onsets = np.array([a for a, _, t in words if t])
        labels["onsets"] += len(reference)
        labels["later"] += max(len(reference) - 1, 0)
        labels["rests"] += rests(reference).tolist()
        labels["durations"] += (reference[:, 1] - reference[:, 0]).tolist()
        labels["seconds"] += len(x) / fs
        for name, s in settings.items():
            events = detect_events(x, fs, s)
            t = totals[name]
            t["onsets"] += len(events)
            t["matched"] += match_count(events[:, 0], reference[:, 0])
            t["later_matched"] += match_count(events[:, 0], reference[1:, 0])
            for k in range(1, len(reference)):
                start, stop = reference[k - 1, 1], reference[k, 0]
                spans = (events[:, 0] <= start + 0.01) & (events[:, 1] >= stop - 0.01)
                t["pauses_found"] += int(not np.any(spans))
                if len(events):
                    t["lags"].append(events[np.argmin(np.abs(events[:, 0] - stop)), 0] - stop)
            t["word_matched"] += sum(
                bool(np.any(np.abs(word_onsets - a) <= TOLERANCE_S)) for a in events[:, 0]
            )
            t["rests"] += rests(events).tolist()
            t["durations"] += (events[:, 1] - events[:, 0]).tolist()
        files += 1
        if args.limit and files >= args.limit:
            break

    hours = labels["seconds"] / 3600
    print(f"LibriSpeech dev-clean: {files} files ({hours:.2f} h); {missing} without an alignment, left out")
    print(f"tolerance {TOLERANCE_S * 1000:.0f} ms\n")
    print(f"labels: {labels['onsets']} events, {labels['onsets'] / labels['seconds']:.2f} per second")
    print(f"  rests     {quartiles([r for r in labels['rests'] if r > 0])}")
    print(f"  durations {quartiles(labels['durations'])}")
    for name, t in totals.items():
        precision = t["matched"] / t["onsets"]
        recall = t["matched"] / labels["onsets"]
        print(f"\ndetector, {name}: {t['onsets']} events, {t['onsets'] / labels['seconds']:.2f} per second")
        f_score = 2 * precision * recall / (precision + recall)
        later = t["later_matched"] / labels["later"]
        print(
            f"  onsets matching label onsets: precision {precision:.3f}, recall {recall:.3f}, F {f_score:.3f}"
        )
        print(f"  pause recall (each file's first label onset left out): {later:.3f}")
        lags = np.percentile(np.array(t["lags"]) * 1000, [10, 25, 50, 75, 90])
        print(f"  label pauses found: {t['pauses_found'] / labels['later']:.3f}")
        print("  onset lag [ms], percentiles 10 25 50 75 90: " + " ".join(f"{v:.0f}" for v in lags))
        near_word = t["word_matched"] / t["onsets"]
        print(f"  onsets within {TOLERANCE_S * 1000:.0f} ms of a word onset: {near_word:.3f}")
        print(f"  rests     {quartiles(t['rests'])}")
        print(f"  durations {quartiles(t['durations'])}")


if __name__ == "__main__":
    main()

"""Select the FSD50K clips used for the everyday-sound timing corpus.

Design: docs/design/sound-statistics.md, G5, G6 and G7. Reads FSD50K's
ground truth and metadata (Zenodo record 4060432; the two small zips
FSD50K.ground_truth.zip and FSD50K.metadata.zip, no audio) and writes
corpora/fsd50k_single_source.csv.

A clip is kept when:

- its labels are one of the four target classes (footsteps, knocking,
  dripping, hammering) plus only labels that every clip of that class
  carries (the class's ancestors in the ontology), so no other sound
  is labeled in it;
- where FSD50K has presence ratings for the clip, every rater marked the
  target class as present and predominant (1.0);
- its Freesound license is CC0 or CC BY (G6: prefer these; CC BY-NC and
  Sampling+ clips are counted but not listed).

Each clip is put in half "fit" or "test" by its uploader (the first byte
of the SHA-1 of the uploader's name, even or odd), so no uploader is in
both halves (G7 (A)).

Usage: python tools/corpora/select_fsd50k.py PATH_TO_UNZIPPED_FOLDER
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

TARGETS = {
    "Walk_and_footsteps": "/m/07pbtc8",
    "Knock": "/m/07r4wb8",
    "Drip": "/m/07r5v4s",
    "Hammer": "/m/03l9g",
}
OUT = Path(__file__).resolve().parents[2] / "corpora" / "fsd50k_single_source.csv"


def license_kind(url: str) -> str:
    """Short name of a Creative Commons license URL."""
    if "publicdomain/zero" in url:
        return "CC0"
    if "by-nc" in url:
        return "CC BY-NC"
    if "sampling" in url:
        return "Sampling+"
    if "/by/" in url:
        return "CC BY"
    return url


def half(uploader: str) -> str:
    """Fit or test half, fixed by the uploader's name."""
    return "fit" if hashlib.sha1(uploader.encode()).digest()[0] % 2 == 0 else "test"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="folder holding FSD50K.ground_truth/ and FSD50K.metadata/")
    root = parser.parse_args().folder
    rows = []
    for split in ("dev", "eval"):
        with open(root / "FSD50K.ground_truth" / f"{split}.csv", newline="") as f:
            for row in csv.DictReader(f):
                row["set"] = split
                rows.append(row)
    info = {}
    for split in ("dev", "eval"):
        info.update(json.loads((root / "FSD50K.metadata" / f"{split}_clips_info_FSD50K.json").read_text()))
    ratings = json.loads((root / "FSD50K.metadata" / "pp_pnp_ratings_FSD50K.json").read_text())

    kept = []
    counts: collections.Counter[tuple[str, str]] = collections.Counter()
    for name, mid in TARGETS.items():
        with_target = [r for r in rows if name in r["labels"].split(",")]
        ancestors = set.intersection(*(set(r["labels"].split(",")) for r in with_target))
        for r in with_target:
            if not set(r["labels"].split(",")) <= ancestors:
                continue
            rating = ratings.get(r["fname"], {}).get(mid)
            if rating is not None and not all(v == 1.0 for v in rating):
                continue
            clip = info[r["fname"]]
            kind = license_kind(clip["license"])
            counts[(name, kind)] += 1
            if kind in ("CC0", "CC BY"):
                kept.append(
                    {
                        "class": name,
                        "freesound_id": r["fname"],
                        "fsd50k_set": r["set"],
                        "half": half(clip["uploader"]),
                        "license": kind,
                        "license_url": clip["license"],
                        "uploader": clip["uploader"],
                        "rated": "yes" if rating is not None else "no",
                    }
                )
    with open(OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(kept[0]))
        writer.writeheader()
        writer.writerows(kept)
    print(f"wrote {len(kept)} clips to {OUT}")
    for (name, kind), n in sorted(counts.items()):
        print(f"{name:20s} {kind:10s} {n:4d}")
    for name in TARGETS:
        for h in ("fit", "test"):
            n = sum(1 for k in kept if k["class"] == name and k["half"] == h)
            print(f"listed {name:20s} {h:4s} {n:4d}")


if __name__ == "__main__":
    main()

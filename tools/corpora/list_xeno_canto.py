"""List the xeno-canto recordings used for the birdsong timing corpus.

Design: docs/design/sound-statistics.md, G6 and G7. Queries xeno-canto's
API v3 for one species and writes corpora/xeno_canto_<genus>_<species>.csv.
No audio is downloaded.

The API needs a personal key, read from the environment variable
XC_API_KEY (an account key from xeno-canto.org/account). Never commit it.

A recording is listed when:

- its quality rating is A or B (xeno-canto's scale runs A to E);
- no other species is named in its "also" field, so the target species
  is the only one the recordist heard (a focal recording);
- it is not marked as using playback.

Every recording is listed with its own license; NC licenses are kept
(Cho, 2026-12-04: numbers derived from NC recordings may be published).
Each recording is put in half "fit" or "test" by its recordist (the
first byte of the SHA-1 of the recordist's name, even or odd), so no
recordist is in both halves (G7 (A)).

Usage: XC_API_KEY=... python tools/corpora/list_xeno_canto.py [--species "sturnus vulgaris"]
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://xeno-canto.org/api/3/recordings"
FOLDER = Path(__file__).resolve().parents[2] / "corpora"


def license_kind(url: str) -> str:
    """Short name of a Creative Commons license URL, such as 'CC BY-NC-SA 4.0'."""
    if "publicdomain/zero" in url:
        return "CC0"
    parts = url.rstrip("/").split("/")
    if "licenses" in parts:
        i = parts.index("licenses")
        return f"CC {parts[i + 1].upper()} {parts[i + 2]}"
    return url


def half(recordist: str) -> str:
    """Fit or test half, fixed by the recordist's name."""
    return "fit" if hashlib.sha1(recordist.encode()).digest()[0] % 2 == 0 else "test"


def fetch(query: str, key: str, page: int) -> dict:
    """One page of API results."""
    params = urllib.parse.urlencode({"query": query, "key": key, "page": page, "per_page": 500})
    with urllib.request.urlopen(f"{API}?{params}", timeout=60) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--species", default="sturnus vulgaris", help="scientific name, genus and species")
    args = parser.parse_args()
    key = os.environ.get("XC_API_KEY")
    if not key:
        raise SystemExit("set XC_API_KEY to your xeno-canto API key (xeno-canto.org/account)")
    query = f'sp:"{args.species}"'
    recordings = []
    page, pages = 1, 1
    while page <= pages:
        data = fetch(query, key, page)
        pages = int(data["numPages"])
        recordings += data["recordings"]
        print(f"page {page} of {pages}: {len(recordings)} of {data['numRecordings']} recordings")
        page += 1
        time.sleep(1)

    counts: collections.Counter[str] = collections.Counter()
    kept = []
    for r in recordings:
        if r["q"] not in ("A", "B"):
            counts["quality C to E or unrated"] += 1
            continue
        if any(s.strip() for s in r["also"]):
            counts["another species named"] += 1
            continue
        if r.get("playback-used") == "yes":
            counts["playback used"] += 1
            continue
        kept.append(
            {
                "xc_id": r["id"],
                "url": r["url"],
                "recordist": r["rec"],
                "half": half(r["rec"]),
                "country": r["cnt"],
                "type": r["type"],
                "quality": r["q"],
                "length": r["length"],
                "sample_rate": r["smp"],
                "license": license_kind(r["lic"]),
                "license_url": r["lic"],
                "annotated": "yes" if r.get("annotation-set") else "no",
            }
        )
    out = FOLDER / f"xeno_canto_{args.species.replace(' ', '_')}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(kept[0]))
        writer.writeheader()
        writer.writerows(kept)
    print(f"{datetime.date.today()}: {len(recordings)} recordings, {len(kept)} listed in {out}")
    for reason, n in counts.most_common():
        print(f"left out, {reason}: {n}")
    for kind, n in collections.Counter(k["license"] for k in kept).most_common():
        print(f"listed, {kind}: {n}")
    for h in ("fit", "test"):
        print(f"listed, {h}: {sum(1 for k in kept if k['half'] == h)}")


if __name__ == "__main__":
    main()

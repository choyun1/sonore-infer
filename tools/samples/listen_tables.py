"""Markdown tables for a page's Listen section, from the manifests in its sounds folder.

Reads every ``manifest*.txt`` in ``results/sounds/<ID>/`` and prints, per
stimulus (the part of each file name before its hypothesis), a table with one
row per sound: what it is (from the manifest, with the dB it was turned down),
its cochleagram, and a link to its FLAC file. Prior draws are left out; the
page shows their sheets. Headings and the text around the tables are written
by hand.

    python tools/samples/listen_tables.py B04 --stimuli octave-0 octave-240 fifth-0
"""

import argparse
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment")
    parser.add_argument("--stimuli", nargs="+", required=True, help="file-name prefixes, in page order")
    args = parser.parse_args()
    folder = REPO / "results" / "sounds" / args.experiment
    rows = []
    for manifest in sorted(folder.glob("manifest*.txt")):
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                name, what, turned_down = line.split("\t")
                rows.append((name, what, float(turned_down)))
    for stimulus in args.stimuli:
        print(f"\n<!-- {stimulus} -->\n")
        print("| Sound | Cochleagram | Listen |\n| --- | --- | --- |")
        mine = [row for row in rows if row[0].startswith(f"{stimulus}-")]
        mine.sort(key=lambda row: (not row[0].endswith("-stimulus"), row[0]))
        for name, what, turned_down in mine:
            text = (
                what[0].upper() + what[1:] + (f" (turned down {turned_down:.1f} dB)" if turned_down else "")
            )
            path = f"sounds/{args.experiment}/{name}"
            print(f"| {text} | ![{name}]({path}.svg) | [{name}.flac]({path}.flac) |")


if __name__ == "__main__":
    main()

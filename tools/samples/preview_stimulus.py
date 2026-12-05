"""Write one stimulus as a FLAC file and a cochleagram picture, to listen to before an
experiment runs (design listening-samples V9).

The stimulus is made by any function that returns a sonore ``Sound``, named as
``module:function``, with keyword arguments given as ``name=value`` (numbers
are read as numbers, ``true``/``false`` as booleans, anything else as text).
Writes ``<name>.flac`` and ``<name>.svg`` into ``--out`` with the writers in
``sound_files.py`` (the fixed gain and dB scale of the listening sections),
and prints a Markdown table row for the design document.

    python tools/samples/preview_stimulus.py \\
        sonore_infer.stimuli.mistuned_harmonic:mistuned_harmonic_stimulus \\
        f0=200 mistuned_harmonic=1 mistuning_percent=8 \\
        --name 200-h1-8pct --out docs/design/sounds/listening-samples
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import torch
from sound_files import write_flac, write_spectrogram

from sonore_infer.cochleagram import Cochleagram, FFTCochleagram


def value(text: str):
    """``text`` as an int, a float, a boolean, or itself."""
    lowered = text.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("function", help="module:function returning a sonore Sound")
    parser.add_argument("kwargs", nargs="*", help="keyword arguments as name=value")
    parser.add_argument("--name", required=True, help="file name, without extension")
    parser.add_argument("--out", type=Path, required=True, help="folder for the files")
    parser.add_argument(
        "--cochleagram",
        choices=["fft", "gammatone"],
        default="fft",
        help="BASS's FFT cochleagram (the default front end) or true gammatone filters",
    )
    parser.add_argument("--low-db", type=float, default=20.0, help="dB shown darkest (the floor)")
    parser.add_argument("--high-db", type=float, default=80.0, help="dB shown brightest")
    args = parser.parse_args()
    module_name, _, function_name = args.function.partition(":")
    function = getattr(importlib.import_module(module_name), function_name)
    kwargs = dict(pair.split("=", 1) for pair in args.kwargs)
    sound = function(**{name: value(text) for name, text in kwargs.items()})
    waveform = torch.tensor(sound.mono().data[:, 0] if sound.n_channels > 1 else sound.data[:, 0])
    cochleagram = (FFTCochleagram if args.cochleagram == "fft" else Cochleagram)(fs=sound.fs)
    level = cochleagram(waveform).numpy()
    times = cochleagram.window_times(waveform.shape[-1])
    turned_down = write_flac(args.out / f"{args.name}.flac", waveform.numpy(), int(sound.fs))
    write_spectrogram(args.out / f"{args.name}.svg", level, cochleagram.cfs, times, args.low_db, args.high_db)
    call = ", ".join(f"{name}={text}" for name, text in kwargs.items())
    note = f" (turned down {turned_down:.1f} dB)" if turned_down else ""
    name = args.name
    print(f"| `{function_name}({call})`{note} | ![{name}]({name}.svg) | [{name}.flac]({name}.flac) |")


if __name__ == "__main__":
    main()

"""What every experiment's sample script shares (design listening-samples V1 to V7).

- :func:`prior_params`: a hypothesis's parameters drawn from its prior with a
  given seed (V3).
- :func:`posterior_draws`: draws picked by importance weight from the
  draws an evidence estimate already made (V4), with the weights' effective
  sample size.
- :class:`Listening`: writes each sound as a WAV file and a cochleagram
  picture into one folder, keeps ``manifest.txt`` (file, what it is, dB
  turned down), and writes the sheet of prior draws.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sound_files import write_contact_sheet, write_spectrogram, write_wav

from sonore_infer.cochleagram import Cochleagram
from sonore_infer.scene import Params, Scene, _Recorder


def prior_params(scene: Scene, seed: int) -> Params:
    """The parameters of ``scene``'s sources drawn from their prior, with ``seed``.

    Sources draw in order, so two hypotheses whose first sources match draw
    the same first sources for the same seed.
    """
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        recorder = _Recorder()
        for source in scene.sources:
            source.program(recorder, scene.timing)
    return recorder.params


def posterior_draws(evidence, n_draws: int, generator: torch.Generator) -> tuple[list[Params], float, int]:
    """``n_draws`` of ``evidence``'s importance draws, picked with probability
    proportional to weight (sampling-importance-resampling); the weights'
    effective sample size, 1 / sum of squared normalized weights; and how many
    distinct draws were picked. ``evidence`` is an ``Evidence`` (Laplace
    proposal) or a ``VariationalEvidence`` (variational proposal). Draws whose log weight is not finite
    (the model gives them zero probability) are never picked; when no draw has
    a finite weight, no draws are returned and the effective sample size is 0."""
    finite = torch.isfinite(evidence.log_weights).nonzero().flatten()
    if len(finite) == 0:
        return [], 0.0, 0
    weights = torch.softmax(evidence.log_weights[finite], 0)
    picked = torch.multinomial(weights, n_draws, replacement=True, generator=generator)
    ess = float(1.0 / (weights**2).sum())
    chosen = finite[picked].tolist()
    return [evidence.draws[i] for i in chosen], ess, len(set(chosen))


class Listening:
    """Writes sounds and pictures for one results page into ``out``."""

    def __init__(
        self,
        out: Path,
        cochleagram: Cochleagram,
        fs: int,
        low_db: float,
        high_db: float,
        sound_end: float | None = None,
        full_scale: float | None = None,
    ):
        """``sound_end`` [s], if given, ends every stimulus-window WAV file there (the
        pictures keep the whole window), to keep long stimuli within the size
        budget of design listening-samples V6; prior draws are not cut."""
        self.out, self.cochleagram, self.fs = out, cochleagram, fs
        self.low_db, self.high_db = low_db, high_db
        self.sound_end = sound_end
        self.full_scale = full_scale
        self.lines: list[str] = []

    def picture(self, waveform: torch.Tensor, title: str = "") -> str:
        level = self.cochleagram(waveform.detach()).numpy()
        times = self.cochleagram.window_times(waveform.shape[-1])
        return write_spectrogram(None, level, self.cochleagram.cfs, times, self.low_db, self.high_db, title)

    def write(self, name: str, what: str, waveform: torch.Tensor | np.ndarray, cut: bool = True) -> float:
        """Write ``name``.wav and ``name``.svg; return the dB the WAV file was turned down.

        The WAV file ends at ``sound_end`` if one was given and ``cut`` is true.
        """
        waveform = torch.as_tensor(waveform).detach()
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / f"{name}.svg").write_text(self.picture(waveform), encoding="utf-8")
        samples = waveform.numpy()
        if cut and self.sound_end is not None:
            samples = samples[: round(self.sound_end * self.fs)]
        turned_down = write_wav(self.out / f"{name}.wav", samples, self.fs, self.full_scale)
        self.lines.append(f"{name}\t{what}\t{turned_down:.1f}")
        print(f"{name}: {what}" + (f" (turned down {turned_down:.1f} dB)" if turned_down else ""), flush=True)
        return turned_down

    def note(self, text: str) -> None:
        """A comment line in the manifest (and on the console)."""
        self.lines.append(f"# {text}")
        print(text, flush=True)

    def prior_sheet(self, label: str, scene: Scene, n_seeds: int = 12, n_sounds: int = 3) -> None:
        """Seeds 0 to ``n_seeds`` - 1 of ``scene``'s prior as one sheet of pictures,
        ``prior-<label>-sheet.svg``; the first ``n_sounds`` seeds also as sounds."""
        panels, failed = [], []
        for seed in range(n_seeds):
            try:
                waveform = scene.render(prior_params(scene, seed))
            except ValueError:
                # e.g. an f0 that puts the top harmonic above the Nyquist frequency,
                # where the spectrum prior is undefined
                failed.append(seed)
                continue
            if seed < n_sounds:
                self.write(f"prior-{label}-{seed}", f"prior draw, {label}, seed {seed}", waveform, cut=False)
            panels.append(self.picture(waveform, f"seed {seed}"))
        write_contact_sheet(self.out / f"prior-{label}-sheet.svg", panels)
        self.note(f"prior-{label}-sheet: seeds 0 to {n_seeds - 1}, not rendered: {failed}")

    def save(self) -> None:
        self.save_as("manifest.txt")

    def save_as(self, name: str) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / name).write_text("\n".join(self.lines) + "\n", encoding="utf-8")

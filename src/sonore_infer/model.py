"""The model's switches as one value (design model-library K2, K10 (A)).

Every option that changes the generative model or the likelihood, rather
than how inference runs, is a field of :class:`Model`. The fields are
grouped by what they act on:

- ``model.ear``: the cochleagram, the model's ear (:class:`Ear`).
- ``model.noise``: the likelihood, how far an observation may stray from
  the rendered sound (:class:`Noise`).
- ``model.harmonic``, ``model.whistle`` and ``model.noise_source``: the
  three source kinds' options (:class:`HarmonicOptions`,
  :class:`WhistleOptions`, :class:`NoiseSourceOptions`). ``model.noise``
  is the observation noise of the likelihood; ``model.noise_source`` is
  the source kind (design noise-source U5).

``model.priors`` (a :class:`~sonore_infer.priors.Priors`) holds the numbers
of the prior: the structure, timing, trajectory, kernel, and spectrum priors.
It is not a group of switches: each of its values is a whole prior with a
name, the paper's by default, and a prior measured from recordings is
another value (design model-library K2, sound-statistics G4 to G11).

:meth:`Model.default` is the model every experiment uses unless its
results page says otherwise (design model-testing G12); every field's
default is that model's value. :meth:`Model.bass` is the model of
Cusimano et al. (2024) as far as this package implements it. Each field
names, in its metadata, the row of methods.md's Options table that
describes it, and :meth:`Model.differences` lists the fields that differ
from another model with those rows, for a results page's Model section.

A ``Model`` holds settings only. :meth:`Model.observation`,
:meth:`Model.likelihood_sd`, :meth:`Model.harmonic_source`,
:meth:`Model.whistle_source` and :meth:`Model.make_noise_source` build the objects the rest of the package
takes, so a tool builds its ear, noise, and sources from one value instead
of from its own flags. The sources it builds carry ``model.priors``, and a
scene's prior is its sources'.

To add an option: add a field to the group it acts on, with a default
that keeps today's model, an ``option`` naming its methods.md Options row
(``tests/test_model.py`` checks the row exists), and the code that reads
it where it acts.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Literal

import torch

from sonore_infer.cochleagram import Cochleagram, FFTCochleagram
from sonore_infer.correlogram import Correlogram, WithCorrelogram
from sonore_infer.hearing import dominance_sigma
from sonore_infer.priors import PRIORS, Priors
from sonore_infer.scene import FREQUENCY_FLOOR_HZ, Harmonic, NoiseSource, Whistle

CORRELOGRAMS = ("none", "autocorrelation", "yin", "linear")


def _option(default: Any, row: str) -> Any:
    """A field with ``default`` described by ``row`` of methods.md's Options table."""
    return field(default=default, metadata={"option": row})


@dataclass(frozen=True)
class Ear:
    """The cochleagram (methods.md §1.7, §2.8, §2.9).

    ``filters`` is ``"fft"``, BASS's FFT approximation
    (:class:`~sonore_infer.cochleagram.FFTCochleagram`), or ``"gammatone"``,
    true gammatone filters (:class:`~sonore_infer.cochleagram.Cochleagram`).
    ``bass_gain`` leaves the FFT channels uncalibrated, as in BASS; it does
    not apply to the gammatone filters, which are always calibrated.
    ``threshold_floor`` floors each channel at the threshold of hearing
    (design relative-pitch-dominance P19).
    """

    filters: Literal["fft", "gammatone"] = _option("fft", "Gammatone cochleagram")
    bass_gain: bool = _option(True, "`bass_gain=False`")
    threshold_floor: bool = _option(False, "Threshold floor")

    def __post_init__(self) -> None:
        if self.filters not in ("fft", "gammatone"):
            raise ValueError(f"filters must be 'fft' or 'gammatone', got {self.filters!r}")

    def cochleagram(self) -> Cochleagram:
        """The cochleagram these settings describe."""
        if self.filters == "gammatone":
            return Cochleagram(threshold_floor=self.threshold_floor)
        return FFTCochleagram(threshold_floor=self.threshold_floor, bass_gain=self.bass_gain)


@dataclass(frozen=True)
class Noise:
    """The likelihood (methods.md §1.6, §2.4 to §2.7).

    ``sigma_db`` is the SD [dB] of the Gaussian noise on each cochleagram
    cell, BASS's 10 dB by default. ``dominance`` divides it, channel by
    channel, by the square root of the spectral-dominance weight (design
    relative-pitch-dominance P20). ``correlogram`` adds a second
    observation, the correlogram, with SD ``sigma_r`` (design
    timing-likelihood T2 to T7): ``"autocorrelation"`` or ``"yin"`` of the
    half-wave rectified filter outputs, or ``"linear"``, autocorrelation
    without rectifying; ``"none"`` (the default) leaves it out.
    """

    sigma_db: float = _option(10.0, "Likelihood SD")
    dominance: bool = _option(False, "Dominance")
    correlogram: Literal["none", "autocorrelation", "yin", "linear"] = _option("none", "Correlogram term")
    sigma_r: float = _option(1.0, "Correlogram term")

    def __post_init__(self) -> None:
        if self.correlogram not in CORRELOGRAMS:
            raise ValueError(f"correlogram must be one of {CORRELOGRAMS}, got {self.correlogram!r}")
        if self.dominance and self.correlogram != "none":
            raise ValueError("dominance with the correlogram term is not implemented")


@dataclass(frozen=True)
class HarmonicOptions:
    """Options of every harmonic source (methods.md §2.1 to §2.3).

    ``frequency_floor_hz`` is the floor [Hz] of the f0 prior; None is
    Table A.2's 3 ERB number (87.5 Hz), the floor of every run before
    2026-11-06. ``infer_kernel`` makes each GP's sigma and lengthscale
    latents, as the paper infers them (milestone-c.md, C3 (B)). ``sparse_spectrum`` lets harmonics be absent
    (design relative-pitch-prior P10).
    """

    frequency_floor_hz: float | None = _option(
        FREQUENCY_FLOOR_HZ, "`frequency_floor_hz=None` (`--paper-floor`)"
    )
    infer_kernel: bool = _option(False, "`infer_kernel`")
    sparse_spectrum: bool = _option(False, "Sparse spectra")


@dataclass(frozen=True)
class WhistleOptions:
    """Options of every whistle; ``frequency_floor_hz`` and ``infer_kernel`` as for harmonics."""

    frequency_floor_hz: float | None = _option(
        FREQUENCY_FLOOR_HZ, "`frequency_floor_hz=None` (`--paper-floor`)"
    )
    infer_kernel: bool = _option(False, "`infer_kernel`")


NOISE_RENDERS = ("expected", "expected_mean_only", "frozen")


@dataclass(frozen=True)
class NoiseSourceOptions:
    """Options of every noise source (design noise-source U4, U5).

    ``render`` is how a noise source enters the likelihood: ``"expected"``
    (option D, the default), the expected cochleagram with the reading's own
    variance added to the observation noise's; ``"expected_mean_only"``
    (option C), the expected cochleagram with the observation noise's
    variance only; ``"frozen"`` (option A, the paper's), the cochleagram of
    one fixed pink noise sample. ``infer_kernel`` as for harmonics: the
    level GP's and the spectral shape's sigma and lengthscale become latents.
    """

    render: Literal["expected", "expected_mean_only", "frozen"] = _option("expected", "Noise rendering")
    infer_kernel: bool = _option(False, "`infer_kernel`")

    def __post_init__(self) -> None:
        if self.render not in NOISE_RENDERS:
            raise ValueError(f"noise_source.render must be one of {NOISE_RENDERS}, not {self.render!r}")


@dataclass(frozen=True)
class Model:
    """Every switch of the model, grouped by what it acts on (see the module's docstring)."""

    ear: Ear = field(default_factory=Ear)
    noise: Noise = field(default_factory=Noise)
    harmonic: HarmonicOptions = field(default_factory=HarmonicOptions)
    whistle: WhistleOptions = field(default_factory=WhistleOptions)
    noise_source: NoiseSourceOptions = field(default_factory=NoiseSourceOptions)
    priors: Priors = PRIORS

    @classmethod
    def default(cls) -> Model:
        """The default model (design model-testing G12): every field at its default."""
        return cls()

    @classmethod
    def bass(cls) -> Model:
        """The model of Cusimano et al. (2024) as far as this package implements it: the f0 and
        whistle floor at Table A.2's 87.5 Hz, every GP's sigma and lengthscale inferred, and noise
        sources rendered from a fixed sample, with the FFT cochleagram with BASS's gain and a
        10 dB likelihood SD as by default."""
        return cls().changed(
            sources=dict(frequency_floor_hz=None, infer_kernel=True),
            noise_source=dict(render="frozen", infer_kernel=True),
        )

    def changed(self, sources: dict[str, Any] | None = None, **groups: dict[str, Any]) -> Model:
        """A copy with fields of some groups changed, e.g.
        ``model.changed(ear=dict(threshold_floor=True), noise=dict(sigma_db=5.0))``. ``sources``
        changes fields that harmonics and whistles share in both groups, e.g.
        ``model.changed(sources=dict(infer_kernel=True))``; a group named as well wins."""
        if sources:
            for name in ("harmonic", "whistle"):
                groups[name] = sources | groups.get(name, {})
        return replace(
            self, **{name: replace(getattr(self, name), **values) for name, values in groups.items()}
        )

    def as_dict(self) -> dict[str, Any]:
        """Every field, by group, and every number of the prior, for a run's record, as JSON
        gives them back (tuples as lists)."""
        return json.loads(json.dumps(asdict(self)))

    def differences(self, other: Model | None = None) -> list[str]:
        """One line per field that differs from ``other`` (default :meth:`default`): its name, its
        value here and there, and the methods.md Options row that describes it. A different
        prior is one line naming both priors, then one per number that differs."""
        other = Model.default() if other is None else other
        lines = []
        for group in fields(self):
            here, there = getattr(self, group.name), getattr(other, group.name)
            if group.name == "priors":
                if here != there:
                    lines.append(f"priors = {here.name!r} (not {there.name!r})")
                    lines += [
                        f"  priors.{number.name} = {getattr(here, number.name)!r}"
                        f" (not {getattr(there, number.name)!r})"
                        for number in fields(here)
                        if number.name != "name" and getattr(here, number.name) != getattr(there, number.name)
                    ]
                continue
            for setting in fields(here):
                value, reference = getattr(here, setting.name), getattr(there, setting.name)
                if value != reference:
                    lines.append(
                        f"{group.name}.{setting.name} = {value!r} (not {reference!r});"
                        f" Options row: {setting.metadata['option']}"
                    )
        return lines

    def observation(self) -> Cochleagram | WithCorrelogram:
        """What the model observes: the cochleagram, or with ``noise.correlogram`` the cochleagram
        and the correlogram of the gammatone filters (with the same threshold floor) together."""
        cochleagram = self.ear.cochleagram()
        if self.noise.correlogram == "none":
            return cochleagram
        timing = Correlogram(
            Cochleagram(threshold_floor=self.ear.threshold_floor),
            measure="yin" if self.noise.correlogram == "yin" else "autocorrelation",
            rectify=self.noise.correlogram != "linear",
        )
        return WithCorrelogram(cochleagram, timing, sigma_r=self.noise.sigma_r, sigma_db=self.noise.sigma_db)

    def likelihood_sd(
        self,
        observation: Cochleagram | WithCorrelogram,
        observed: torch.Tensor | None = None,
        n_samples: int | None = None,
    ) -> float | torch.Tensor:
        """The likelihood's SD for ``observation`` (from :meth:`observation`): ``noise.sigma_db``,
        one SD per channel with ``noise.dominance``, or with the correlogram term one SD per value
        of ``observed``, the observation of a waveform of ``n_samples``."""
        if isinstance(observation, WithCorrelogram):
            if observed is None or n_samples is None:
                raise ValueError("the correlogram term's SD needs the observation and its length")
            return observation.sigma(observed, n_samples)
        if self.noise.dominance:
            return dominance_sigma(observation.cfs, self.noise.sigma_db)
        return self.noise.sigma_db

    def harmonic_source(self, name: str, n_harmonics: int, n_events: int = 1) -> Harmonic:
        """A harmonic source with this model's harmonic options."""
        options = self.harmonic
        return Harmonic(
            name,
            n_harmonics,
            n_events,
            infer_kernel=options.infer_kernel,
            sparse_spectrum=options.sparse_spectrum,
            frequency_floor_hz=options.frequency_floor_hz,
            priors=self.priors,
        )

    def make_noise_source(self, name: str, n_events: int = 1) -> NoiseSource:
        """A noise source with this model's noise-source options."""
        options = self.noise_source
        return NoiseSource(
            name, n_events, infer_kernel=options.infer_kernel, render_mode=options.render, priors=self.priors
        )

    def whistle_source(self, name: str, n_events: int = 1) -> Whistle:
        """A whistle with this model's whistle options."""
        options = self.whistle
        return Whistle(
            name,
            n_events,
            infer_kernel=options.infer_kernel,
            frequency_floor_hz=options.frequency_floor_hz,
            priors=self.priors,
        )

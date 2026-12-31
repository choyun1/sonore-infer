"""Scenes: hypotheses built from any number of harmonic sources and whistles.

A hypothesis in enumerative inference [App. C.6 of Cusimano et al., 2024]
is a list of sources, each with one event. :class:`Scene` holds such a list
and gives what :func:`sonore_infer.fit.fit` and
:func:`sonore_infer.evidence.log_evidence` need: a renderer from named
parameters to a waveform, the log prior of those parameters, their step
sizes, and the log prior of the scene's discrete structure.

The sources are BASS's full ones, as milestone (a) ended up using them
(``tools/bass/compare_mistuned_harmonic.py --trajectories --harmonic-timing
inferred --whistle-timing inferred``):

- :class:`Harmonic`: f0 and overall level follow Gaussian-process
  trajectories on a 10 ms grid, plus a spectrum (dB per harmonic) whose
  prior is evaluated at the mean of the f0 trajectory (in ERB number); the number of
  harmonics is given.
- :class:`Whistle`: frequency and level follow trajectories.

Both infer their onset and log duration under
:func:`~sonore_infer.priors.log_prior_event_timing`. Parameter names
are ``"<source name>.<parameter>"``, e.g. ``"h0.f0_mean"``.

The sigma and lengthscale of each Gaussian process are fixed at the
Table A.2 medians unless a source has ``infer_kernel=True``, as the paper infers them
(milestone-c.md, C3 (B)).
Then each is a latent too, named e.g. ``"h0.f0_sigma_free"``: the value
mapped to the whole real line, under the paper's truncated normal prior
(see :class:`~sonore_infer.priors.KernelParameterPrior`).

Two departures from the paper (design relative-pitch-prior P10 to P13).
By default since 2026-11-06 (decision P13, experiment P13), the uniform prior
on the mean f0 (or whistle frequency) starts at ``frequency_floor_hz`` =
:data:`FREQUENCY_FLOOR_HZ` (30 Hz, near the lower limit of pitch) instead of
Table A.2's 3 ERB number (87.5 Hz); ``frequency_floor_hz=None`` gives the
paper's floor. As an option, off by default, a harmonic source's
``sparse_spectrum`` lets each harmonic be absent (see :class:`Harmonic`).
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import ClassVar, Literal

import torch

from sonore_infer import expected_noise
from sonore_infer.cochleagram import REFERENCE_RMS, Cochleagram, FFTCochleagram, gaussian_log_likelihood
from sonore_infer.erb import erb_to_freq, freq_to_erb_float
from sonore_infer.evidence import Evidence, VariationalEvidence, log_evidence, variational_evidence
from sonore_infer.fit import FitResult, fit
from sonore_infer.noise import band_power_gains, frozen_excitation, noise_psd, pink_power, render_noise
from sonore_infer.priors import (
    GRID_STEP,
    PRIORS,
    BoundedUniform,
    KernelParameterPrior,
    NormalGammaMarginal,
    Priors,
    StandardLogistic,
    TrajectoryPrior,
    log_duration_distribution,
    log_prior_structure,
    noise_spectrum_distribution,
    noise_spectrum_grid,
    presence_offset_distribution,
    sample_structure,
    spectrum_distribution,
)
from sonore_infer.sources import _gate, trajectory_event, upsample

# Lowest mean f0 and whistle frequency [Hz] (design relative-pitch-prior P12), the default since
# 2026-11-06 (decision P13). None means Table A.2's 3 ERB number (87.5 Hz).
FREQUENCY_FLOOR_HZ = 30.0

Params = dict[str, torch.Tensor]

KernelValues = tuple[float | torch.Tensor, float | torch.Tensor]
"""A Gaussian process kernel's (sigma, lengthscale): numbers, or tensors when inferred."""


@dataclass(frozen=True)
class SceneTiming:
    """The sound's sampling rate [Hz], total duration [s] and the events' ramp [s]."""

    fs: float
    total_duration: float
    ramp: float

    @property
    def n_grid(self) -> int:
        """Points of the trajectory grid, ``GRID_STEP`` apart, covering the sound."""
        return round(self.total_duration / GRID_STEP) + 1


def _event(
    timing: SceneTiming,
    freqs: torch.Tensor,
    levels: torch.Tensor,
    onset: torch.Tensor | float,
    duration: torch.Tensor | float,
) -> torch.Tensor:
    return trajectory_event(
        freqs,
        levels,
        onset,
        duration,
        grid_step=GRID_STEP,
        fs=timing.fs,
        total_duration=timing.total_duration,
        ramp=timing.ramp,
    )


Sample = Callable[[str, torch.distributions.Distribution, int], torch.Tensor]
"""How a source's program meets its random variables: ``sample(name, distribution, term)``
returns the variable's value. Scoring returns the given parameter and adds
its log density to prior term ``term``; sampling draws from the
distribution; :meth:`Scene.model` calls ``pyro.sample`` (design C7)."""

# the prior terms of a source, summed in this order (milestone (a)'s order, which
# the exact reproduction of its results relies on)
TERM_FREQUENCY, TERM_LEVEL, TERM_SPECTRUM, TERM_TIMING = range(4)


def _number(value: float | Sequence[float], what: str) -> float:
    """The one value of a one-event source's ``what``."""
    if isinstance(value, Sequence):
        raise ValueError(f"{what}: expected one number, got {len(value)} values")
    return float(value)


def _as_list(value: float | Sequence[float], n_events: int, what: str) -> list[float]:
    values = [value] * n_events if isinstance(value, (int, float)) else list(value)
    if len(values) != n_events:
        raise ValueError(f"{what}: expected {n_events} values, got {len(values)}")
    return values


def _timing_init(
    n_events: int, onset: float | Sequence[float], duration: float | Sequence[float], dtype: torch.dtype
) -> dict[str, torch.Tensor]:
    """Initial timing latents: the first onset and log duration, and with
    several events, every log duration and the log rests between events
    (``onset`` and ``duration`` then give each event's)."""
    if n_events == 1:
        return {
            "onset": torch.tensor(_number(onset, "onset"), dtype=dtype),
            "log_duration": torch.tensor(math.log(_number(duration, "duration")), dtype=dtype),
        }
    onsets = _as_list(onset, n_events, "onset")
    durations = _as_list(duration, n_events, "duration")
    rests = [onsets[j + 1] - onsets[j] - durations[j] for j in range(n_events - 1)]
    if min(rests) <= 0:
        raise ValueError("events of one source must not overlap")
    return {
        "onset": torch.tensor(onsets[0], dtype=dtype),
        "log_duration": torch.tensor(durations, dtype=dtype).log(),
        "log_rest": torch.tensor(rests, dtype=dtype).log(),
    }


def _per_event_deviation(
    timing: SceneTiming, values: list[float], onsets: list[float], dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """A constant mean and grid deviations that hold each event's value from its
    onset until the next event's (the first value before the first onset)."""
    mean = sum(values) / len(values)
    t = torch.arange(timing.n_grid, dtype=dtype) * GRID_STEP
    index = torch.zeros(timing.n_grid, dtype=torch.long)
    for j, onset in enumerate(onsets[1:], start=1):
        index[t >= onset] = j
    return torch.tensor(mean, dtype=dtype), torch.tensor(values, dtype=dtype)[index] - mean


class _Events:
    """The timing part of a source's program: sites, event times and grid memberships."""

    @staticmethod
    def sample(
        source: _Source, sample: Sample, timing: SceneTiming, dtype: torch.dtype
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Each event's onset and duration [s], from the source's timing sites [App. A.2, Eqns A.8-A.12]:
        the first onset uniform over the scene, then log durations and log rests
        whose shared (mu, lambda) are integrated out exactly (milestone-c.md, C2 and C3 (D))."""
        key, prior = source.key, source.priors.event_timing
        onset = sample(key("onset"), BoundedUniform(0.0, timing.total_duration, dtype), TERM_TIMING)
        if source.n_events == 1:
            log_duration = sample(key("log_duration"), log_duration_distribution(dtype, prior), TERM_TIMING)
            return [onset], [log_duration.exp()]
        durations = sample(
            key("log_duration"), NormalGammaMarginal(source.n_events, dtype, prior), TERM_TIMING
        ).exp()
        rests = sample(
            key("log_rest"), NormalGammaMarginal(source.n_events - 1, dtype, prior), TERM_TIMING
        ).exp()
        onsets = [onset]
        for j in range(source.n_events - 1):
            onsets.append(onsets[-1] + durations[j] + rests[j])
        return onsets, list(durations)

    @staticmethod
    def memberships(
        source: _Source,
        timing: SceneTiming,
        onsets: Sequence[torch.Tensor],
        durations: Sequence[torch.Tensor],
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """How much each grid point lies inside each event (None with one event; milestone-c.md, C4)."""
        if source.n_events == 1:
            return None
        t = torch.arange(timing.n_grid, dtype=dtype) * GRID_STEP
        events = zip(onsets, durations, strict=True)
        return torch.stack([_gate(t, onset, duration, timing.ramp) for onset, duration in events])


class _Scorer:
    """The ``sample`` of scoring: returns the given parameters and adds up their log densities by term."""

    def __init__(self, params: Params) -> None:
        self.params = params
        self.terms: dict[int, torch.Tensor] = {}

    def __call__(self, name: str, distribution: torch.distributions.Distribution, term: int) -> torch.Tensor:
        value = self.params[name]
        log_prob = distribution.log_prob(value)
        self.terms[term] = log_prob if term not in self.terms else self.terms[term] + log_prob
        return value

    def ordered_terms(self) -> list[torch.Tensor]:
        """The log prior terms in term order."""
        return [self.terms[term] for term in sorted(self.terms)]


class _Recorder:
    """A ``sample`` that draws from each distribution, or asks ``draw`` to, and keeps the values by name."""

    def __init__(
        self, draw: Callable[[str, torch.distributions.Distribution], torch.Tensor] | None = None
    ) -> None:
        self.draw = draw or (lambda name, distribution: distribution.sample())
        self.params: Params = {}

    def __call__(self, name: str, distribution: torch.distributions.Distribution, term: int) -> torch.Tensor:
        self.params[name] = self.draw(name, distribution)
        return self.params[name]


def _for_pyro(distribution: torch.distributions.Distribution) -> torch.distributions.Distribution:
    """The same distribution as a Pyro one (Pyro needs its mixin; values are unchanged)."""
    from pyro.distributions.torch_distribution import TorchDistributionMixin

    pyro_distribution = copy.copy(distribution)
    # torch's Distribution classes hash fine; mypy reads their __hash__ signature as unhashable
    pyro_distribution.__class__ = _pyro_class(type(distribution), TorchDistributionMixin)  # type: ignore[arg-type]
    return pyro_distribution


@functools.cache
def _pyro_class(cls: type, mixin: type) -> type:
    return type(cls.__name__, (cls, mixin), {})


class _Source:
    """What harmonic sources and whistles share: names, events, timing, and step sizes."""

    name: str
    n_events: int
    infer_kernel: bool
    frequency_floor_hz: float | None
    priors: Priors
    RATES: ClassVar[dict[str, float]]
    # step size of a kernel latent (its free coordinate)
    KERNEL_RATE: ClassVar[float] = 5e-2

    @property
    def trajectories(self) -> dict[str, TrajectoryPrior]:
        """Each Gaussian process over time, by name, from :attr:`priors`."""
        raise NotImplementedError

    @property
    def kernels(self) -> dict[str, tuple[KernelValues, tuple[KernelParameterPrior, ...], int]]:
        """Each Gaussian process: its fixed (sigma, lengthscale), the priors on them, and its
        prior term, from :attr:`priors`."""
        raise NotImplementedError

    def key(self, parameter: str) -> str:
        """The full name of one of this source's parameters, ``"<source name>.<parameter>"``."""
        return f"{self.name}.{parameter}"

    def _kernel_names(self) -> list[str]:
        if not self.infer_kernel:
            return []
        return [f"{gp}_{which}_free" for gp in self.kernels for which in ("sigma", "lengthscale")]

    def _parameter_names(self) -> list[str]:
        names = [name for name in self.RATES if name != "log_rest"]
        return names + (["log_rest"] if self.n_events > 1 else []) + self._kernel_names()

    def learning_rates(self) -> dict[str, float]:
        """Adam's step size for each of this source's parameters, by full name."""
        return {self.key(name): self.RATES.get(name, self.KERNEL_RATE) for name in self._parameter_names()}

    def _kernel_init(self, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        """The kernel latents at the fixed values, so a fit starts where one with them fixed does."""
        values: dict[str, torch.Tensor] = {}
        for name in self._kernel_names():
            gp, which, _ = name.rsplit("_", 2)
            index = 0 if which == "sigma" else 1
            fixed, priors = self.kernels[gp][0][index], self.kernels[gp][1][index]
            values[name] = torch.tensor(priors.free(float(fixed)), dtype=dtype)
        return values

    def _kernel(self, sample: Sample, gp: str, dtype: torch.dtype) -> tuple:
        """The GP's (sigma, lengthscale): fixed, or drawn through ``sample`` when inferred."""
        fixed, priors, term = self.kernels[gp]
        if not self.infer_kernel:
            return fixed
        return tuple(
            prior.value(sample(self.key(f"{gp}_{which}_free"), prior.distribution(dtype), term))
            for which, prior in zip(("sigma", "lengthscale"), priors, strict=True)
        )

    def _trajectory(
        self,
        sample: Sample,
        gp: str,
        timing: SceneTiming,
        memberships: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The GP trajectory's mean and deviations on the grid, through ``sample``."""
        prior, term = self.trajectories[gp], self.kernels[gp][2]
        if gp in ("f0", "freq") and self.frequency_floor_hz is not None:
            low = freq_to_erb_float(self.frequency_floor_hz)
            prior = dataclasses.replace(prior, mean_range=(low, prior.mean_range[1]))
        if self.infer_kernel:
            prior = prior.with_kernel(*self._kernel(sample, gp, dtype))
        mean = sample(self.key(f"{gp}_mean"), prior.mean_distribution(dtype), term)
        gaussian = prior.deviation_distribution(timing.n_grid, memberships, dtype)
        return mean, sample(self.key(f"{gp}_deviation"), gaussian, term)

    def event_times(self, params: Params, timing: SceneTiming) -> tuple[list, list]:
        """Each event's onset and duration [s]."""
        return _Events.sample(self, _Scorer(params), timing, params[self.key("onset")].dtype)

    def log_prior_terms(self, params: Params, timing: SceneTiming) -> list[torch.Tensor]:
        """The log prior of this source's parameters, one tensor per prior term, in term order."""
        scorer = _Scorer(params)
        self.program(scorer, timing, params[self.key("onset")].dtype)
        return scorer.ordered_terms()

    def _render_events(
        self,
        params: Params,
        timing: SceneTiming,
        freqs: torch.Tensor,
        levels: torch.Tensor,
        start: int = 0,
    ) -> torch.Tensor:
        """Every event's sound, summed; with ``start`` [samples], the events that end
        before it are left out (their samples there are zero; see :meth:`Scene.render`)."""
        onsets, durations = self.event_times(params, timing)
        events = list(zip(onsets, durations, strict=True))
        if start > 0:
            events = [
                (onset, duration)
                for onset, duration in events
                # an event's last non-zero sample is at most one past its offset (sources.trajectory_event)
                if not float(torch.as_tensor(onset + duration).detach()) * timing.fs + 2 < start
            ]
            if not events:
                return torch.zeros(
                    freqs.shape[:-2] + (round(timing.total_duration * timing.fs),), dtype=freqs.dtype
                )
        waveform = _event(timing, freqs, levels, *events[0])
        for onset, duration in events[1:]:
            waveform = waveform + _event(timing, freqs, levels, onset, duration)
        return waveform

    def program(self, sample: Sample, timing: SceneTiming, dtype: torch.dtype = torch.float64) -> None:
        """The source's random variables in generative order, through ``sample``."""
        raise NotImplementedError


@dataclass(frozen=True)
class Harmonic(_Source):
    """A harmonic source with ``n_harmonics`` harmonics of a time-varying f0, and ``n_events`` events.

    With ``sparse_spectrum`` (design relative-pitch-prior P10 (B), P11 (B)),
    each harmonic's level is the Gaussian-process spectrum plus an offset
    (``spectrum_offset_db``) whose prior is a mixture, present (about 0 dB)
    or absent (far below; see
    :func:`~sonore_infer.priors.presence_offset_distribution`), with the
    probability of present a latent too (``presence_logit``, its logit,
    uniform on (0, 1)).
    """

    name: str
    n_harmonics: int
    n_events: int = 1
    infer_kernel: bool = False
    sparse_spectrum: bool = False
    frequency_floor_hz: float | None = FREQUENCY_FLOOR_HZ
    priors: Priors = PRIORS
    kind: ClassVar[str] = "harmonic"
    # step sizes, in ERB number, dB, seconds, and log seconds (those of milestone (a))
    RATES: ClassVar[dict[str, float]] = {
        "f0_mean": 5e-3,
        "f0_deviation": 2e-3,
        "level_mean": 0.5,
        "level_deviation": 0.1,
        "spectrum_db": 0.5,
        "spectrum_offset_db": 0.5,
        "presence_logit": 0.05,
        "onset": 2e-4,
        "log_duration": 1e-3,
        "log_rest": 1e-3,
    }

    def initial(
        self,
        timing: SceneTiming,
        *,
        f0: float | Sequence[float],
        level_db: float,
        onset: float | Sequence[float],
        duration: float | Sequence[float],
        spectrum_db: torch.Tensor | None = None,
        spectrum_offset_db: torch.Tensor | None = None,
        presence_logit: float = 2.0,
        dtype: torch.dtype = torch.float64,
    ) -> Params:
        """Constant trajectories at ``f0`` [Hz] and ``level_db``, a flat spectrum unless given.

        With several events, ``onset`` and ``duration`` [s] give each event's,
        and ``f0`` may too (held from each onset to the next). With
        ``sparse_spectrum``, the offsets are zero unless given (every harmonic
        present) and the presence logit starts at ``presence_logit``.
        """
        if self.n_events == 1 or isinstance(f0, (int, float)):
            f0_mean = torch.tensor(freq_to_erb_float(_number(f0, "f0")), dtype=dtype)
            f0_deviation = torch.zeros(timing.n_grid, dtype=dtype)
        else:
            f0_mean, f0_deviation = _per_event_deviation(
                timing,
                [freq_to_erb_float(f) for f in _as_list(f0, self.n_events, "f0")],
                _as_list(onset, self.n_events, "onset"),
                dtype,
            )
        values = (
            {
                "f0_mean": f0_mean,
                "f0_deviation": f0_deviation,
                "level_mean": torch.tensor(level_db, dtype=dtype),
                "level_deviation": torch.zeros(timing.n_grid, dtype=dtype),
                "spectrum_db": (
                    torch.zeros(self.n_harmonics, dtype=dtype)
                    if spectrum_db is None
                    else torch.as_tensor(spectrum_db, dtype=dtype).clone()
                ),
            }
            | _timing_init(self.n_events, onset, duration, dtype)
            | self._kernel_init(dtype)
        )
        if self.sparse_spectrum:
            values["spectrum_offset_db"] = (
                torch.zeros(self.n_harmonics, dtype=dtype)
                if spectrum_offset_db is None
                else torch.as_tensor(spectrum_offset_db, dtype=dtype).clone()
            )
            values["presence_logit"] = torch.tensor(presence_logit, dtype=dtype)
        return {self.key(name): value for name, value in values.items()}

    def _parameter_names(self) -> list[str]:
        names = super()._parameter_names()
        if self.sparse_spectrum:
            return names
        return [name for name in names if name not in ("spectrum_offset_db", "presence_logit")]

    @functools.cached_property
    def trajectories(self) -> dict[str, TrajectoryPrior]:
        return {"f0": self.priors.f0_trajectory, "level": self.priors.harmonic_level_trajectory}

    @functools.cached_property
    def kernels(self) -> dict[str, tuple[KernelValues, tuple[KernelParameterPrior, ...], int]]:
        f0, level, p = self.priors.f0_trajectory, self.priors.harmonic_level_trajectory, self.priors
        return {
            "f0": ((f0.sigma, f0.lengthscale), p.f0_kernel, TERM_FREQUENCY),
            "level": ((level.sigma, level.lengthscale), p.harmonic_level_kernel, TERM_LEVEL),
            "spectrum": ((p.spectrum_sigma_db, p.spectrum_lengthscale_erb), p.spectrum_kernel, TERM_SPECTRUM),
        }

    def spectrum(self, params: Params) -> torch.Tensor:
        """Each harmonic's level relative to the source's [dB]: the spectrum, plus the offsets if sparse."""
        spectrum = params[self.key("spectrum_db")]
        return spectrum + params[self.key("spectrum_offset_db")] if self.sparse_spectrum else spectrum

    def f0_erb(self, params: Params) -> torch.Tensor:
        """The f0 trajectory [ERB number] on the grid."""
        key = self.key
        return self.priors.f0_trajectory.trajectory(params[key("f0_mean")], params[key("f0_deviation")])

    def render(self, params: Params, timing: SceneTiming, start: int = 0) -> torch.Tensor:
        """The source's waveform: every event's harmonics, summed (``start``: see :meth:`Scene.render`)."""
        key = self.key
        f0 = erb_to_freq(self.f0_erb(params))
        level = self.priors.harmonic_level_trajectory.trajectory(
            params[key("level_mean")], params[key("level_deviation")]
        )
        spectrum = self.spectrum(params)
        numbers = torch.arange(1, spectrum.shape[-1] + 1, dtype=f0.dtype)
        return self._render_events(params, timing, numbers[:, None] * f0, level + spectrum[:, None], start)

    def program(self, sample: Sample, timing: SceneTiming, dtype: torch.dtype = torch.float64) -> None:
        """The source's random variables in generative order, through ``sample``."""
        onsets, durations = _Events.sample(self, sample, timing, dtype)
        memberships = _Events.memberships(self, timing, onsets, durations, dtype)
        f0_mean, f0_deviation = self._trajectory(sample, "f0", timing, memberships, dtype)
        self._trajectory(sample, "level", timing, memberships, dtype)
        # at the f0 the source actually has (its trajectory's mean, in ERB number),
        # not the mean of its prior
        f0 = erb_to_freq(self.priors.f0_trajectory.trajectory(f0_mean, f0_deviation).mean())
        sigma, lengthscale = self._kernel(sample, "spectrum", dtype)
        spectrum = spectrum_distribution(
            self.n_harmonics, f0, sigma, lengthscale, self.priors.spectrum_jitter_db
        )
        sample(self.key("spectrum_db"), spectrum, TERM_SPECTRUM)
        if self.sparse_spectrum:
            presence_logit = sample(self.key("presence_logit"), StandardLogistic(dtype), TERM_SPECTRUM)
            p = self.priors
            offsets = presence_offset_distribution(
                self.n_harmonics,
                presence_logit,
                p.present_offset_sd_db,
                p.absent_offset_db,
                p.absent_offset_sd_db,
            )
            sample(self.key("spectrum_offset_db"), offsets, TERM_SPECTRUM)


@dataclass(frozen=True)
class Whistle(_Source):
    """A whistle: one sinusoid whose frequency and level change over time, with ``n_events`` events."""

    name: str
    n_events: int = 1
    infer_kernel: bool = False
    frequency_floor_hz: float | None = FREQUENCY_FLOOR_HZ
    priors: Priors = PRIORS
    kind: ClassVar[str] = "whistle"
    RATES: ClassVar[dict[str, float]] = {
        "freq_mean": 5e-3,
        "freq_deviation": 2e-3,
        "level_mean": 0.5,
        "level_deviation": 0.05,
        "onset": 2e-4,
        "log_duration": 1e-3,
        "log_rest": 1e-3,
    }

    @functools.cached_property
    def trajectories(self) -> dict[str, TrajectoryPrior]:
        return {"freq": self.priors.f0_trajectory, "level": self.priors.whistle_level_trajectory}

    @functools.cached_property
    def kernels(self) -> dict[str, tuple[KernelValues, tuple[KernelParameterPrior, ...], int]]:
        freq, level = self.priors.f0_trajectory, self.priors.whistle_level_trajectory
        return {
            "freq": ((freq.sigma, freq.lengthscale), self.priors.f0_kernel, TERM_FREQUENCY),
            "level": ((level.sigma, level.lengthscale), self.priors.whistle_level_kernel, TERM_LEVEL),
        }

    def initial(
        self,
        timing: SceneTiming,
        *,
        freq: float | Sequence[float],
        level_db: float,
        onset: float | Sequence[float],
        duration: float | Sequence[float],
        dtype: torch.dtype = torch.float64,
    ) -> Params:
        """Constant trajectories at ``freq`` [Hz] and ``level_db``; with several events,
        ``onset``, ``duration`` and ``freq`` may give each event's."""
        if self.n_events == 1 or isinstance(freq, (int, float)):
            freq_mean = torch.tensor(freq_to_erb_float(_number(freq, "freq")), dtype=dtype)
            freq_deviation = torch.zeros(timing.n_grid, dtype=dtype)
        else:
            freq_mean, freq_deviation = _per_event_deviation(
                timing,
                [freq_to_erb_float(f) for f in _as_list(freq, self.n_events, "freq")],
                _as_list(onset, self.n_events, "onset"),
                dtype,
            )
        values = (
            {
                "freq_mean": freq_mean,
                "freq_deviation": freq_deviation,
                "level_mean": torch.tensor(level_db, dtype=dtype),
                "level_deviation": torch.zeros(timing.n_grid, dtype=dtype),
            }
            | _timing_init(self.n_events, onset, duration, dtype)
            | self._kernel_init(dtype)
        )
        return {self.key(name): value for name, value in values.items()}

    def render(self, params: Params, timing: SceneTiming, start: int = 0) -> torch.Tensor:
        """The source's waveform: every event's tone, summed (``start``: see :meth:`Scene.render`)."""
        key = self.key
        freq = erb_to_freq(
            self.priors.f0_trajectory.trajectory(params[key("freq_mean")], params[key("freq_deviation")])
        )
        level = self.priors.whistle_level_trajectory.trajectory(
            params[key("level_mean")], params[key("level_deviation")]
        )
        return self._render_events(params, timing, freq[None], level[None], start)

    def program(self, sample: Sample, timing: SceneTiming, dtype: torch.dtype = torch.float64) -> None:
        """The source's random variables in generative order, through ``sample``."""
        onsets, durations = _Events.sample(self, sample, timing, dtype)
        memberships = _Events.memberships(self, timing, onsets, durations, dtype)
        self._trajectory(sample, "freq", timing, memberships, dtype)
        self._trajectory(sample, "level", timing, memberships, dtype)


@functools.lru_cache(maxsize=16)
def _noise_band_gains(n_samples: int, fs: float, grid_key: tuple[float, float, int]) -> torch.Tensor:
    """The noise filter's squared band gains at the FFT frequencies of a sound of ``n_samples``."""
    first, step, count = grid_key
    grid = first + step * torch.arange(count, dtype=torch.float64)
    freqs = torch.fft.rfftfreq(n_samples, 1 / fs, dtype=torch.float64)
    return band_power_gains(freqs, grid, step)


@dataclass(frozen=True)
class NoiseSource(_Source):
    """A noise source: an aperiodic sound with ``n_events`` events (design noise-source U2).

    Each event's level follows a Gaussian-process trajectory over time, as
    the other kinds' levels do; the source has one spectral shape, in dB on
    a grid ``priors.noise_spectrum_step_erb`` apart in ERB number, shared by
    all its events, under an Ornstein-Uhlenbeck prior that allows sharp
    edges [App. A.2 of Cusimano et al., 2024]. :meth:`render` draws the
    paper's waveform, one fixed pink noise sample shaped by the levels and
    the spectrum (:mod:`sonore_infer.noise`). With the shape at 0 dB, the
    noise's RMS is its level in dB re the reference RMS 1e-6.

    ``render_mode`` says how the source enters the likelihood (design
    noise-source U4). ``"expected"`` (option D, the default) scores the
    observation against the expected cochleagram, with the reading's own
    variance added to the observation noise's. ``"expected_mean_only"``
    (option C) uses the expected cochleagram with the observation noise's
    variance only. ``"frozen"`` (option A, the paper's) scores the
    cochleagram of :meth:`render`'s fixed sample, as for the other kinds.
    :meth:`render` gives the fixed sample whatever ``render_mode`` says, for
    listening and plots.

    ``frequency_floor_hz`` is unused: a noise has no frequency latent.
    """

    name: str
    n_events: int = 1
    infer_kernel: bool = False
    frequency_floor_hz: float | None = None
    priors: Priors = PRIORS
    render_mode: Literal["expected", "expected_mean_only", "frozen"] = "expected"
    kind: ClassVar[str] = "noise"
    # step sizes in dB, seconds and log seconds, those of the harmonic source's
    # level and spectrum; not measured for noise
    RATES: ClassVar[dict[str, float]] = {
        "level_mean": 0.5,
        "level_deviation": 0.1,
        "spectrum_db": 0.5,
        "onset": 2e-4,
        "log_duration": 1e-3,
        "log_rest": 1e-3,
    }

    @functools.cached_property
    def trajectories(self) -> dict[str, TrajectoryPrior]:
        return {"level": self.priors.noise_level_trajectory}

    @functools.cached_property
    def kernels(self) -> dict[str, tuple[KernelValues, tuple[KernelParameterPrior, ...], int]]:
        level, p = self.priors.noise_level_trajectory, self.priors
        return {
            "level": ((level.sigma, level.lengthscale), p.noise_level_kernel, TERM_LEVEL),
            "spectrum": (
                (p.noise_spectrum_sigma_db, p.noise_spectrum_lengthscale_erb),
                p.noise_spectrum_kernel,
                TERM_SPECTRUM,
            ),
        }

    @functools.cached_property
    def grid_erb(self) -> torch.Tensor:
        """The ERB numbers at which the spectral shape is sampled."""
        return noise_spectrum_grid(self.priors.noise_spectrum_step_erb)

    @property
    def _grid_key(self) -> tuple[float, float, int]:
        grid = self.grid_erb
        return float(grid[0]), self.priors.noise_spectrum_step_erb, len(grid)

    def initial(
        self,
        timing: SceneTiming,
        *,
        level_db: float,
        onset: float | Sequence[float],
        duration: float | Sequence[float],
        spectrum_db: torch.Tensor | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> Params:
        """A constant level of ``level_db`` and a flat spectral shape (0 dB) unless given."""
        values = (
            {
                "level_mean": torch.tensor(level_db, dtype=dtype),
                "level_deviation": torch.zeros(timing.n_grid, dtype=dtype),
                "spectrum_db": (
                    torch.zeros(len(self.grid_erb), dtype=dtype)
                    if spectrum_db is None
                    else torch.as_tensor(spectrum_db, dtype=dtype).clone()
                ),
            }
            | _timing_init(self.n_events, onset, duration, dtype)
            | self._kernel_init(dtype)
        )
        return {self.key(name): value for name, value in values.items()}

    def level_db(self, params: Params) -> torch.Tensor:
        """The level trajectory [dB] on the grid."""
        key = self.key
        return self.priors.noise_level_trajectory.trajectory(
            params[key("level_mean")], params[key("level_deviation")]
        )

    def gate(self, params: Params, timing: SceneTiming, times: torch.Tensor) -> torch.Tensor:
        """The sum of the events' raised-cosine gates at ``times`` [s]."""
        onsets, durations = self.event_times(params, timing)
        gate = _gate(times, onsets[0], durations[0], timing.ramp)
        for onset, duration in zip(onsets[1:], durations[1:], strict=True):
            gate = gate + _gate(times, onset, duration, timing.ramp)
        return gate

    def render(self, params: Params, timing: SceneTiming, start: int = 0) -> torch.Tensor:
        """The source's waveform from its fixed noise sample (design noise-source U4 (A)).

        The whole sound is rendered, since the spectral filter acts on all of
        it at once; ``start`` is accepted for :meth:`Scene.render`, which
        keeps only the samples from ``start`` on."""
        n_samples = round(timing.total_duration * timing.fs)
        dtype = params[self.key("level_mean")].dtype
        times = torch.arange(n_samples, dtype=dtype) / timing.fs
        level = upsample(self.level_db(params), GRID_STEP, n_samples, timing.fs)
        excitation = frozen_excitation(
            self.name, n_samples, timing.fs, self._grid_key, self.priors.noise_spectrum_step_erb
        ).to(dtype)
        gains = _noise_band_gains(n_samples, timing.fs, self._grid_key).to(dtype)
        return render_noise(
            excitation, level, self.gate(params, timing, times), params[self.key("spectrum_db")], gains
        )

    def noise_power(
        self, params: Params, timing: SceneTiming, ear: FFTCochleagram
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(K, a_m^2)`` for :func:`sonore_infer.expected_noise.expected_reading`: the expected power
        per FFT bin of one of ``ear``'s windows of the source's noise at unit amplitude, and the
        square of its amplitude (level and gates) averaged over each window.

        The renderer filters the gated noise; here the gate and level are taken as constant within
        a 25 ms window, so they modulate the filtered noise instead (design noise-source U4)."""
        n_samples = round(timing.total_duration * timing.fs)
        dtype = params[self.key("level_mean")].dtype
        times = torch.arange(n_samples, dtype=dtype) / timing.fs
        level = upsample(self.level_db(params), GRID_STEP, n_samples, timing.fs)
        amplitude = self.gate(params, timing, times) * REFERENCE_RMS * 10 ** (level / 20)
        gains = _noise_band_gains(n_samples, timing.fs, self._grid_key).to(dtype)
        freqs = torch.fft.rfftfreq(n_samples, 1 / timing.fs, dtype=dtype)
        psd = noise_psd(params[self.key("spectrum_db")], gains, pink_power(freqs), n_samples)
        return (
            expected_noise.windowed_spectrum(psd, n_samples, ear),
            expected_noise.window_mean_square(amplitude, ear),
        )

    def program(self, sample: Sample, timing: SceneTiming, dtype: torch.dtype = torch.float64) -> None:
        """The source's random variables in generative order, through ``sample``."""
        onsets, durations = _Events.sample(self, sample, timing, dtype)
        memberships = _Events.memberships(self, timing, onsets, durations, dtype)
        self._trajectory(sample, "level", timing, memberships, dtype)
        sigma, lengthscale = self._kernel(sample, "spectrum", dtype)
        spectrum = noise_spectrum_distribution(
            self.grid_erb.to(dtype), sigma, lengthscale, self.priors.noise_spectrum_jitter_db
        )
        sample(self.key("spectrum_db"), spectrum, TERM_SPECTRUM)


Source = Harmonic | Whistle | NoiseSource


@dataclass(frozen=True)
class Scene:
    """A hypothesis: its sources, each with one event, in a sound of the given timing."""

    sources: tuple[Source, ...]
    timing: SceneTiming

    def __post_init__(self) -> None:
        names = [source.name for source in self.sources]
        if len(set(names)) != len(names):
            raise ValueError(f"source names must be unique, got {names}")
        if any(source.priors != self.sources[0].priors for source in self.sources[1:]):
            raise ValueError("every source of a scene must have the same priors")

    @property
    def priors(self) -> Priors:
        """The numbers of the scene's prior, its sources' (all the same)."""
        return self.sources[0].priors

    def render(self, params: Params, start: int = 0) -> torch.Tensor:
        """The scene's waveform: its sources' waveforms, summed.

        With ``start`` [samples], only the waveform from that sample on, and
        only the events that reach it are rendered (online-speed S4).
        """
        waveform = self.sources[0].render(params, self.timing, start)
        for source in self.sources[1:]:
            waveform = waveform + source.render(params, self.timing, start)
        return waveform[..., start:] if start > 0 else waveform

    @property
    def expected_noise(self) -> list[NoiseSource]:
        """The noise sources scored by their expected cochleagram (``render_mode`` not frozen)."""
        return [
            source
            for source in self.sources
            if isinstance(source, NoiseSource) and source.render_mode != "frozen"
        ]

    def log_likelihood(
        self,
        params: Params,
        observed: torch.Tensor,
        cochleagram: Cochleagram,
        sigma: float | torch.Tensor = 10.0,
    ) -> torch.Tensor:
        """``log p(observed | params)``: BASS's Gaussian likelihood of ``observed`` around the
        cochleagram of :meth:`render`, unless the scene has noise sources scored by their
        expected cochleagram (design noise-source U4).

        Then the other sources' waveform (frozen noise sources included) is deterministic, and
        each cell is scored by a Gaussian around the expected reading
        (:func:`sonore_infer.expected_noise.expected_reading`), with variance ``sigma**2`` plus,
        for option (D) (``render_mode="expected"``), the reading's own variance. Its noise
        sources must all have the same ``render_mode``, and it needs the FFT ear."""
        noises = self.expected_noise
        if not noises:
            return gaussian_log_likelihood(observed, cochleagram(self.render(params)), sigma)
        modes = {source.render_mode for source in noises}
        if len(modes) > 1:
            raise ValueError(f"a scene's noise sources must share one render_mode, got {sorted(modes)}")
        if not isinstance(cochleagram, FFTCochleagram):
            raise NotImplementedError(
                "the expected cochleagram of a noise source is written for the FFT ear only "
                "(design noise-source U4); use render_mode='frozen' with other ears"
            )
        others = [source for source in self.sources if source not in noises]
        n_samples = round(self.timing.total_duration * self.timing.fs)
        dtype = params[noises[0].key("level_mean")].dtype
        deterministic = torch.zeros(n_samples, dtype=dtype)
        for source in others:
            deterministic = deterministic + source.render(params, self.timing)
        powers = [source.noise_power(params, self.timing, cochleagram) for source in noises]
        mean, variance = expected_noise.expected_reading(cochleagram, deterministic, powers)
        if modes == {"expected_mean_only"}:
            return gaussian_log_likelihood(observed, mean, sigma)
        return gaussian_log_likelihood(observed, mean, (sigma**2 + variance).sqrt())

    def log_prior(self, params: Params) -> torch.Tensor:
        """Log prior of the sources' continuous parameters."""
        # summed term by term, left to right, so the rounding matches milestone (a)'s script
        terms = [term for source in self.sources for term in source.log_prior_terms(params, self.timing)]
        log_prior = terms[0]
        for term in terms[1:]:
            log_prior = log_prior + term
        return log_prior

    def structure_log_prior(self) -> float:
        """Log prior of the scene's discrete structure: number, types, and events of sources."""
        return log_prior_structure(
            [source.kind for source in self.sources],
            self.timing.total_duration,
            [source.n_events for source in self.sources],
            self.priors.sources_per_second,
            self.priors.events_geometric_p,
        )

    @classmethod
    def sample(
        cls,
        timing: SceneTiming,
        seed: int,
        *,
        n_harmonics: int = 10,
        infer_kernel: bool = False,
        priors: Priors = PRIORS,
        exclude: tuple[str, ...] = (),
    ) -> tuple[Scene, Params]:
        """A scene and its parameters drawn from the prior, from the same
        distributions that :meth:`log_prior` and :meth:`structure_log_prior` score.

        Every kind of source may be drawn, noise sources included (design
        noise-source U2); kinds named in ``exclude`` are left out by drawing
        the structure from the prior conditioned on having none of them
        (``exclude=("noise",)`` gives the draws made before noise sources
        existed). Harmonic sources get ``n_harmonics`` harmonics, a
        simplification: the paper's have every harmonic below the Nyquist
        frequency. With ``infer_kernel`` the GPs' sigma and lengthscale are
        drawn too; otherwise they are the medians. ``priors`` gives the
        numbers of the prior.
        """
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            structure = sample_structure(
                timing.total_duration, exclude, priors.sources_per_second, priors.events_geometric_p
            )
            sources: tuple[Source, ...] = tuple(
                Harmonic(f"h{i}", n_harmonics, n_events, infer_kernel, priors=priors)
                if kind == "harmonic"
                else Whistle(f"w{i}", n_events, infer_kernel, priors=priors)
                if kind == "whistle"
                else NoiseSource(f"n{i}", n_events, infer_kernel, priors=priors)
                for i, (kind, n_events) in enumerate(structure)
            )
            recorder = _Recorder()
            for source in sources:
                source.program(recorder, timing)
        return cls(sources, timing), recorder.params

    def model(
        self,
        observed: torch.Tensor | None = None,
        cochleagram: Cochleagram | None = None,
        sigma: float | torch.Tensor = 10.0,
        whiten: bool = False,
    ) -> Params:
        """The scene as a Pyro model: every latent is a ``pyro.sample`` site named as
        in the parameters, with the distribution :meth:`log_prior` scores, and the
        likelihood of ``observed`` (a cochleagram) is a ``pyro.factor``.

        Needs Pyro (the optional ``pyro`` extra). The structure is fixed, so
        :meth:`structure_log_prior` is not a site; a trace's log density is
        :meth:`log_prior` (plus the likelihood), not the hypothesis's whole
        log joint (milestone-c.md, C6 and C7).

        With ``whiten`` (design evidence-check X2), each Gaussian-process
        deviation ``<name>`` is instead the site ``<name>_white``, standard
        normal, and the deviation is ``loc + L z`` with ``L`` the
        distribution's Cholesky factor: the same model in other coordinates.
        """
        import pyro

        def draw(name: str, distribution: torch.distributions.Distribution) -> torch.Tensor:
            if whiten and isinstance(distribution, torch.distributions.MultivariateNormal):
                loc, scale_tril = distribution.loc, distribution.scale_tril
                standard = pyro.distributions.Normal(torch.zeros_like(loc), torch.ones_like(loc)).to_event(1)
                white = pyro.sample(f"{name}_white", standard)
                return loc + (scale_tril @ white.unsqueeze(-1)).squeeze(-1)
            return pyro.sample(name, _for_pyro(distribution))

        recorder = _Recorder(draw)
        for source in self.sources:
            source.program(recorder, self.timing)
        if observed is not None:
            if cochleagram is None:
                raise ValueError("an observed cochleagram needs the cochleagram that made it")
            pyro.factor("likelihood", self.log_likelihood(recorder.params, observed, cochleagram, sigma))
        return recorder.params

    def learning_rates(self) -> dict[str, float]:
        """Adam's step size for every parameter of every source, by full name."""
        rates: dict[str, float] = {}
        for source in self.sources:
            rates |= source.learning_rates()
        return rates

    def log_joint(
        self, observed: torch.Tensor, cochleagram: Cochleagram, sigma: float | torch.Tensor = 10.0
    ) -> Callable[[Params], torch.Tensor]:
        """``params -> log p(observed | params) + log p(params)``, for the evidence.

        ``sigma`` is the likelihood's SD [dB] (BASS's value by default).
        """
        return lambda params: (
            self.log_likelihood(params, observed, cochleagram, sigma) + self.log_prior(params)
        )


@dataclass
class SceneResult:
    """A hypothesis's best fit, its log marginal likelihood and its structure prior."""

    fit: FitResult
    evidence: Evidence
    structure_log_prior: float
    fits: list[FitResult] = field(default_factory=list)
    variational: VariationalEvidence | None = None

    @property
    def log_posterior_laplace(self) -> float:
        """Unnormalized log posterior of the hypothesis, by the Laplace estimate."""
        return self.evidence.laplace + self.structure_log_prior

    @property
    def log_posterior_importance(self) -> float:
        """Unnormalized log posterior of the hypothesis, by importance sampling."""
        return self.evidence.importance + self.structure_log_prior

    @property
    def log_posterior_variational(self) -> float:
        """Unnormalized log posterior of the hypothesis, by importance sampling from the variational fit."""
        if self.variational is None:
            raise ValueError("no variational fit: evaluate() was run with variational_steps=0")
        return self.variational.importance + self.structure_log_prior

    @property
    def log_posterior_elbo(self) -> float:
        """Unnormalized log posterior of the hypothesis, by the ELBO (a lower bound)."""
        if self.variational is None:
            raise ValueError("no variational fit: evaluate() was run with variational_steps=0")
        return self.variational.elbo + self.structure_log_prior


def evaluate(
    scene: Scene,
    inits: list[Params],
    observed: torch.Tensor,
    cochleagram: Cochleagram,
    *,
    steps: int = 300,
    n_samples: int = 128,
    generator: torch.Generator | None = None,
    variational_steps: int = 0,
    sigma: float | torch.Tensor = 10.0,
    report: Callable[[str], None] | None = None,
    tolerance: float | None = None,
) -> SceneResult:
    """Fit ``scene`` from each initialization, keep the best mode, and estimate its evidence.

    The Laplace and importance-sampling estimates are always made; with
    ``variational_steps``, so is the variational one, from the same mode.
    ``sigma`` is the likelihood's SD [dB] (BASS's value by default).
    ``report``, if given, receives a message as each stage starts. With
    ``tolerance``, ``steps`` is a maximum and each fit stops once its best
    objective rises by less than ``tolerance`` over 1000 steps (see
    :func:`~sonore_infer.fit.fit`).
    """

    def fit_one(index: int, init: Params) -> FitResult:
        if report:
            limit = (
                f"up to {steps} steps, stopping at a rise under {tolerance}"
                if tolerance
                else f"{steps} steps"
            )
            report(f"fitting (Adam, {limit}) from start {index + 1} of {len(inits)}")
        return fit(
            scene.render,
            init,
            observed,
            cochleagram,
            learning_rates=scene.learning_rates(),
            steps=steps,
            sigma=sigma,
            log_prior=scene.log_prior,
            patience=1000 if tolerance else None,
            tolerance=tolerance if tolerance else 1.0,
            log_likelihood=(
                (lambda params: scene.log_likelihood(params, observed, cochleagram, sigma))
                if scene.expected_noise
                else None
            ),
        )

    fits = [fit_one(index, init) for index, init in enumerate(inits)]
    if report:
        report(f"Laplace and importance sampling ({n_samples} samples)")
    best = max(fits, key=lambda result: result.log_likelihood)
    evidence = log_evidence(
        scene.log_joint(observed, cochleagram, sigma), best.params, n_samples=n_samples, generator=generator
    )
    variational = None
    if variational_steps:
        variational = variational_evidence(
            scene.log_joint(observed, cochleagram, sigma),
            best.params,
            steps=variational_steps,
            generator=generator,
            report=report,
        )
    return SceneResult(best, evidence, scene.structure_log_prior(), fits, variational)

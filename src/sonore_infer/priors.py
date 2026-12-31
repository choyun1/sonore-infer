"""Priors for the constant-parameter harmonic and whistle sources.

They follow the paper's source priors [App. A.3-A.4 and Tables A.1-A.2 of
Cusimano et al., 2024], simplified to match our sources, whose frequency and
level do not change over an event:

- **f0** (harmonic) and **frequency** (whistle): uniform in ERB number on
  [3, 33] Cams, the bounds of the paper's uniform prior on the mean of the
  f0 Gaussian process. With f0 parameterized as ``log f0``, the density
  carries the Jacobian ``d(ERB number)/d(log f0)``, about ``f0 / ERB(f0)``.
- **Overall level**: uniform on [0, 120] dB, the paper's bounds for the
  amplitude mean of whistles and harmonic sources.
- **Harmonic spectrum**: a zero-mean Gaussian process over the ERB numbers of
  the harmonics, squared-exponential kernel, with the paper's median fitted
  hyperparameters (sigma 11.8 dB, lengthscale 4.7 ERB) and its jitter
  (epsilon 0.5). The paper puts a prior on sigma and the lengthscale; here
  they are fixed at the medians, a simplification.
- **Number of sources**: Poisson with 1 source per second times the
  scene's duration, zero-truncated, one distribution for sampling and scoring so samples and
  scores agree (design-v1.md, D8 (A)); each source's type
  uniform over noise, harmonic and whistle; each source's number of events
  Geometric(0.5) [Table A.1].

In the functions above, the paper's Gaussian processes over time collapse
to their means. :class:`TrajectoryPrior` restores them, for sources whose
frequency and level follow trajectories; :func:`log_prior_event_timing` is
the prior of an event's onset and duration, for when they are inferred.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import ClassVar

import torch

from sonore_infer.erb import freq_to_erb

ERB_RANGE = (3.0, 33.0)
LEVEL_RANGE_DB = (0.0, 120.0)
SPECTRUM_SIGMA_DB = 11.8
SPECTRUM_LENGTHSCALE_ERB = 4.7
SPECTRUM_JITTER_DB = 0.5
SOURCES_PER_SECOND = 1.0
EVENTS_GEOMETRIC_P = 0.5
N_SOURCE_TYPES = 3


def log_prior_log_frequency(log_freq: torch.Tensor) -> torch.Tensor:
    """Log density of ``log f`` when f is uniform in ERB number on ``ERB_RANGE``; -inf outside."""
    freq = log_freq.exp()
    erb = freq_to_erb(freq)
    low, high = ERB_RANGE
    inside = (erb >= low) & (erb <= high)
    # d(ERB number)/d(log f) = f * 9.265 / (24.7 * 9.265 + f), the exact derivative of freq_to_erb
    density = -math.log(high - low) + log_freq + math.log(9.265) - torch.log(24.7 * 9.265 + freq)
    return torch.where(inside, density, torch.full_like(density, -math.inf))


def log_prior_level(level_db: torch.Tensor) -> torch.Tensor:
    """Log density of a level uniform on ``LEVEL_RANGE_DB``; -inf outside."""
    low, high = LEVEL_RANGE_DB
    inside = (level_db >= low) & (level_db <= high)
    density = torch.full_like(level_db, -math.log(high - low))
    return torch.where(inside, density, torch.full_like(level_db, -math.inf))


def spectrum_distribution(
    n_harmonics: int,
    f0: torch.Tensor,
    sigma: float | torch.Tensor = SPECTRUM_SIGMA_DB,
    lengthscale: float | torch.Tensor = SPECTRUM_LENGTHSCALE_ERB,
    jitter_db: float = SPECTRUM_JITTER_DB,
) -> torch.distributions.MultivariateNormal:
    """The GP prior of a harmonic spectrum (dB, one value per harmonic 1..K),
    with the kernel evaluated at the ERB numbers of the harmonics of ``f0``.
    ``sigma`` and ``lengthscale`` default to the Table A.2 medians, ``jitter_db``
    (the SD added on the diagonal) to the paper's epsilon."""
    numbers = torch.arange(1, n_harmonics + 1, dtype=f0.dtype, device=f0.device)
    erbs = freq_to_erb(numbers * f0)
    distance = erbs[:, None] - erbs[None, :]
    covariance = sigma**2 * torch.exp(-0.5 * (distance / lengthscale) ** 2)
    covariance = covariance + jitter_db**2 * torch.eye(n_harmonics, dtype=f0.dtype, device=f0.device)
    mean = torch.zeros(n_harmonics, dtype=f0.dtype, device=f0.device)
    return torch.distributions.MultivariateNormal(mean, covariance_matrix=covariance)


# A sparse harmonic spectrum (design relative-pitch-prior P10 (B), P11 (B)): each
# harmonic's level is the GP spectrum plus an offset that is about 0 when the
# harmonic is present and far below when it is absent. These three values are
# assumptions, not fitted: present within a dB or so, absent 40 dB down (below
# the cochleagram's 20 dB floor for the stimuli it was made for), give or take 10.
PRESENT_OFFSET_SD_DB = 1.0
ABSENT_OFFSET_DB = -40.0
ABSENT_OFFSET_SD_DB = 10.0


class StandardLogistic(torch.distributions.Distribution):
    """The logit of a probability uniform on (0, 1), i.e. Beta(1, 1) in logit coordinates:
    log density log sigmoid(x) + log sigmoid(-x)."""

    arg_constraints: dict = {}
    support = torch.distributions.constraints.real
    has_rsample = True

    def __init__(self, dtype: torch.dtype = torch.float64):
        super().__init__(torch.Size(), validate_args=False)
        self.dtype = dtype

    def rsample(self, sample_shape: torch.Size | tuple = ()) -> torch.Tensor:  # type: ignore[override]
        tiny = torch.finfo(self.dtype).tiny
        return torch.rand(sample_shape, dtype=self.dtype).clamp(tiny, 1 - tiny).logit()

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.logsigmoid(value) + torch.nn.functional.logsigmoid(-value)


def presence_offset_distribution(
    n_harmonics: int,
    presence_logit: torch.Tensor,
    present_sd_db: float = PRESENT_OFFSET_SD_DB,
    absent_db: float = ABSENT_OFFSET_DB,
    absent_sd_db: float = ABSENT_OFFSET_SD_DB,
) -> torch.distributions.Distribution:
    """Prior of a sparse spectrum's offsets [dB], one per harmonic: each harmonic is
    present with probability sigmoid(``presence_logit``), offset Normal(0,
    ``present_sd_db``), or absent, offset Normal(``absent_db``, ``absent_sd_db``);
    present or absent is summed out, harmonic by harmonic. The defaults are the
    module's constants."""
    dtype = presence_logit.dtype
    # present against absent: probabilities sigmoid(logit) and 1 - sigmoid(logit)
    logits = torch.stack([presence_logit, torch.zeros_like(presence_logit)]).expand(n_harmonics, 2)
    loc = torch.tensor([0.0, absent_db], dtype=dtype).expand(n_harmonics, 2)
    scale = torch.tensor([present_sd_db, absent_sd_db], dtype=dtype).expand(n_harmonics, 2)
    mixture = torch.distributions.MixtureSameFamily(
        torch.distributions.Categorical(logits=logits, validate_args=False),
        torch.distributions.Normal(loc, scale, validate_args=False),
        validate_args=False,
    )
    return torch.distributions.Independent(mixture, 1, validate_args=False)


def log_prior_spectrum(spectrum_db: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
    """Log density of a harmonic spectrum under :func:`spectrum_distribution`."""
    f0 = torch.as_tensor(f0, dtype=spectrum_db.dtype, device=spectrum_db.device)
    return spectrum_distribution(spectrum_db.shape[-1], f0).log_prob(spectrum_db)


def log_prior_structure(
    source_types: list[str],
    duration: float,
    n_events: list[int] | None = None,
    sources_per_second: float = SOURCES_PER_SECOND,
    events_geometric_p: float = EVENTS_GEOMETRIC_P,
) -> float:
    """Log prior of a scene's discrete structure: how many sources, their types, and events.

    ``source_types`` is the unordered list of types, e.g. ``["harmonic", "whistle"]``;
    ``n_events`` the number of events of each (one each by default), each
    Geometric(``events_geometric_p``, 0.5 by default) on 1, 2, ... [Table A.1].
    The number of sources is zero-truncated Poisson(``sources_per_second`` * duration). A fitted
    hypothesis is one mode with labeled sources; every permutation of the
    labels is another mode of equal mass that the same hypothesis includes,
    so the prior counts all n! labelings (milestone-c.md, C6). For sources of the same
    type this is more than the number of type orders.
    """
    n = len(source_types)
    rate = sources_per_second * duration
    log_poisson = n * math.log(rate) - rate - math.lgamma(n + 1)
    log_truncation = -math.log1p(-math.exp(-rate))
    log_labellings = math.lgamma(n + 1)
    log_types = -n * math.log(N_SOURCE_TYPES)
    extra_events = 0 if n_events is None else sum(n_events) - n
    log_events = n * math.log(events_geometric_p) + extra_events * math.log1p(-events_geometric_p)
    return log_poisson + log_truncation + log_labellings + log_types + log_events


class ZeroTruncatedPoisson(torch.distributions.Distribution):
    """The number of sources: Poisson(``rate``) conditioned on at least one (design-v1.md, D8)."""

    arg_constraints: ClassVar[dict] = {}
    support = torch.distributions.constraints.positive_integer

    def __init__(self, rate: float):
        self.rate = rate
        super().__init__(validate_args=False)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        return (
            value * math.log(self.rate)
            - self.rate
            - torch.lgamma(value + 1)
            - math.log1p(-math.exp(-self.rate))
        )

    def sample(self, sample_shape: torch.Size | list[int] | tuple[int, ...] = ()) -> torch.Tensor:
        poisson = torch.distributions.Poisson(torch.tensor(float(self.rate)))
        value = poisson.sample(torch.Size(sample_shape))
        while (value == 0).any():
            value = torch.where(value == 0, poisson.sample(torch.Size(sample_shape)), value)
        return value


SOURCE_TYPES = ("noise", "harmonic", "whistle")


def sample_structure(
    duration: float,
    exclude: tuple[str, ...] = (),
    sources_per_second: float = SOURCES_PER_SECOND,
    events_geometric_p: float = EVENTS_GEOMETRIC_P,
) -> list[tuple[str, int]]:
    """Draw (type, number of events) for each source from the prior that
    :func:`log_prior_structure` scores, using torch's global random state.

    Types in ``exclude`` are rejected by drawing the whole structure again, so
    the result is the prior conditioned on not containing them.
    """
    n_sources = ZeroTruncatedPoisson(sources_per_second * duration)
    types = torch.distributions.Categorical(torch.ones(N_SOURCE_TYPES))
    # torch's Geometric counts failures before the first success: m - 1
    events = torch.distributions.Geometric(torch.tensor(events_geometric_p))
    while True:
        n = int(n_sources.sample())
        structure = [(SOURCE_TYPES[int(types.sample())], int(events.sample()) + 1) for _ in range(n)]
        if not any(kind in exclude for kind, _ in structure):
            return structure


@dataclass(frozen=True)
class NormalGamma:
    """The normal-gamma prior of a source's (mu, tau), the mean and precision of its log
    durations and of its log rests [Table A.1]: tau ~ Gamma(``alpha``, ``beta``) and
    mu ~ Normal(``mu``, 1 / (``lam`` tau))."""

    mu: float
    lam: float
    alpha: float
    beta: float


TIMING_NORMAL_GAMMA = NormalGamma(mu=-1.0, lam=0.5, alpha=2.5, beta=1.0)


class BoundedUniform(torch.distributions.Uniform):
    """Uniform on [low, high], ends included: log density -log(high - low) inside, -inf outside.

    The same numbers as the priors here have always computed, as a
    distribution object, so that one definition serves scoring, sampling, and
    Pyro (design C7).
    """

    def __init__(self, low: float, high: float, dtype: torch.dtype = torch.float64):
        super().__init__(torch.tensor(low, dtype=dtype), torch.tensor(high, dtype=dtype), validate_args=False)
        self.bounds = (low, high)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        low, high = self.bounds
        inside = (value >= low) & (value <= high)
        return torch.where(
            inside, torch.full_like(value, -math.log(high - low)), torch.full_like(value, -math.inf)
        )


def log_duration_distribution(
    dtype: torch.dtype = torch.float64, prior: NormalGamma = TIMING_NORMAL_GAMMA
) -> torch.distributions.StudentT:
    """Prior of one event's log duration [log s], or of one rest: the log-normal with
    the normal-gamma ``prior`` (Table A.1's by default) integrated out, a Student-t (see
    :func:`log_prior_event_timing`)."""
    p = prior
    scale = math.sqrt(p.beta * (p.lam + 1) / (p.alpha * p.lam))
    return torch.distributions.StudentT(
        torch.tensor(2 * p.alpha, dtype=dtype),
        torch.tensor(p.mu, dtype=dtype),
        torch.tensor(scale, dtype=dtype),
    )


class NormalGammaMarginal(torch.distributions.Distribution):
    """``k`` values x_i ~ Normal(mu, 1 / tau) that share (mu, tau) ~ NormalGamma(mu0, lam0, alpha0, beta0),
    with (mu, tau) integrated out in closed form, which is exact and leaves no latent to fit
    (milestone-c.md, C3 (D)).

    This is the prior of one source's log durations, or of its log rests
    [App. A.2, Eqns A.9-A.10]: they share the source's (mu, lambda), drawn
    from the normal-gamma of Table A.1. For ``k = 1`` it is the Student-t of
    :func:`log_duration_distribution`. The density is the conjugate
    marginal likelihood: with mean m and sum of squares S of the x_i,
    lam_k = lam0 + k, alpha_k = alpha0 + k / 2 and
    beta_k = beta0 + S / 2 + lam0 k (m - mu0)^2 / (2 lam_k),
    log p = lgamma(alpha_k) - lgamma(alpha0) + alpha0 log beta0 - alpha_k log beta_k
    + log(lam0 / lam_k) / 2 - k log(2 pi) / 2.
    """

    arg_constraints: ClassVar[dict] = {}
    support = torch.distributions.constraints.real_vector

    def __init__(self, k: int, dtype: torch.dtype = torch.float64, prior: NormalGamma = TIMING_NORMAL_GAMMA):
        self.k = k
        self.dtype = dtype
        self.prior = prior
        super().__init__(event_shape=torch.Size([k]), validate_args=False)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        p, k = self.prior, self.k
        mean = value.mean(-1)
        sum_of_squares = ((value - mean[..., None]) ** 2).sum(-1)
        lam_k = p.lam + k
        alpha_k = p.alpha + k / 2
        beta_k = p.beta + sum_of_squares / 2 + p.lam * k * (mean - p.mu) ** 2 / (2 * lam_k)
        return (
            math.lgamma(alpha_k)
            - math.lgamma(p.alpha)
            + p.alpha * math.log(p.beta)
            - alpha_k * torch.log(beta_k)
            + 0.5 * math.log(p.lam / lam_k)
            - 0.5 * k * math.log(2 * math.pi)
        )

    def sample(self, sample_shape: torch.Size | list[int] | tuple[int, ...] = ()) -> torch.Tensor:
        p = self.prior
        shape = torch.Size(sample_shape)
        tau = torch.distributions.Gamma(
            torch.tensor(p.alpha, dtype=self.dtype), torch.tensor(p.beta, dtype=self.dtype)
        ).sample(shape)
        mu = p.mu + torch.randn(shape, dtype=self.dtype) / torch.sqrt(p.lam * tau)
        noise = torch.randn(shape + (self.k,), dtype=self.dtype)
        return mu[..., None] + noise / torch.sqrt(tau)[..., None]


def log_prior_event_timing(
    onset: torch.Tensor,
    log_duration: torch.Tensor,
    scene_duration: float,
    prior: NormalGamma = TIMING_NORMAL_GAMMA,
) -> torch.Tensor:
    """Log prior of a source's first (here only) event: its onset and its log duration [s].

    The onset is uniform over the scene [App. A.2]. The duration is
    log-normal with mean and precision drawn from the normal-gamma source
    prior of Table A.1 (mu0 -1, lambda0 0.5, alpha0 2.5, beta0 1); integrating
    those out leaves a Student-t on the log duration with 2 alpha0 degrees of
    freedom, location mu0 and squared scale beta0 (lambda0 + 1) / (alpha0 lambda0).
    """
    p = prior
    scale = math.sqrt(p.beta * (p.lam + 1) / (p.alpha * p.lam))
    student = torch.distributions.StudentT(
        torch.tensor(2 * p.alpha, dtype=log_duration.dtype),
        torch.tensor(p.mu, dtype=log_duration.dtype),
        torch.tensor(scale, dtype=log_duration.dtype),
    )
    inside = (onset >= 0) & (onset <= scene_duration)
    log_onset = torch.where(
        inside, torch.full_like(onset, -math.log(scene_duration)), torch.full_like(onset, -math.inf)
    )
    return log_onset + student.log_prob(log_duration)


GRID_STEP = 0.01  # s, BASS's trajectory grid (config steps.t)


@dataclass(frozen=True)
class TrajectoryPrior:
    """Gaussian-process prior of one excitation trajectory over time [App. A.2, Eqns A.13-A.17].

    The trajectory is its mean (a latent, uniform on ``mean_range``) plus a
    zero-mean Gaussian process on the 10 ms grid, with BASS's kernel: squared
    exponential (``sigma``, ``lengthscale`` [s]) plus ``beta`` squared within
    the event, plus ``epsilon`` squared and ``sigma`` times ``stability`` on
    the diagonal. Here there is one event, and the grid covers the whole
    scene; grid points outside the event are not heard, so they integrate out
    and leave the prior of the points inside it. ``sigma`` and ``lengthscale``
    are fixed at the medians of Table A.2, a simplification (the paper infers
    them). The latents are the mean and the deviations from it at each grid
    point, in the trajectory's own units, so a fit's step sizes mean the same
    along fast and slow changes.
    """

    sigma: float | torch.Tensor  # a tensor when inferred, see with_kernel
    lengthscale: float | torch.Tensor
    beta: float
    epsilon: float
    mean_range: tuple[float, float]
    stability: float = 0.001

    def cholesky(self, n_grid: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """Cholesky factor of the kernel on ``n_grid`` grid points, with one event covering them all."""
        t = torch.arange(n_grid, dtype=dtype) * GRID_STEP
        covariance = self.sigma**2 * torch.exp(-0.5 * ((t[:, None] - t[None, :]) / self.lengthscale) ** 2)
        covariance = covariance + self.beta**2
        covariance = covariance + (self.epsilon**2 + self.sigma * self.stability) * torch.eye(
            n_grid, dtype=dtype
        )
        return torch.linalg.cholesky(covariance)

    def soft_cholesky(self, memberships: torch.Tensor) -> torch.Tensor:
        """Cholesky factor when the source has several events.

        ``memberships`` has shape ``(n_events, n_grid)``: how much each grid
        point lies inside each event (the event's gate, between 0 and 1). The
        within-event term of the kernel [App. A.2, Eqn A.17] is then
        ``beta^2 sum_j w_j(t1) w_j(t2)`` instead of a hard 0 or 1, so the
        prior moves smoothly with the events' timing and has a gradient there (milestone-c.md, C4, a labeled
        departure from the paper and from BASS's hard mask).
        """
        n_grid = memberships.shape[-1]
        dtype = memberships.dtype
        t = torch.arange(n_grid, dtype=dtype) * GRID_STEP
        covariance = self.sigma**2 * torch.exp(-0.5 * ((t[:, None] - t[None, :]) / self.lengthscale) ** 2)
        covariance = covariance + self.beta**2 * memberships.T @ memberships
        diagonal = self.epsilon**2 + self.sigma * self.stability
        covariance = covariance + diagonal * torch.eye(n_grid, dtype=dtype)
        return torch.linalg.cholesky(covariance)

    def mean_distribution(self, dtype: torch.dtype = torch.float64) -> BoundedUniform:
        """The uniform prior of the trajectory's mean on ``mean_range``."""
        return BoundedUniform(*self.mean_range, dtype=dtype)

    def deviation_distribution(
        self, n_grid: int, memberships: torch.Tensor | None = None, dtype: torch.dtype = torch.float64
    ) -> torch.distributions.MultivariateNormal:
        """The Gaussian process of the deviations on the grid. With one event
        (``memberships`` None) the within-event term covers the whole grid,
        as before: the grid points outside the event are not heard, so they
        integrate out."""
        scale_tril = self.cholesky(n_grid, dtype) if memberships is None else self.soft_cholesky(memberships)
        return torch.distributions.MultivariateNormal(torch.zeros(n_grid, dtype=dtype), scale_tril=scale_tril)

    def trajectory(self, mean: torch.Tensor, deviation: torch.Tensor) -> torch.Tensor:
        """The trajectory on the grid: its mean plus the deviations."""
        return mean + deviation

    def with_kernel(self, sigma: torch.Tensor, lengthscale: torch.Tensor) -> TrajectoryPrior:
        """The same prior with ``sigma`` and ``lengthscale`` replaced, e.g. by latents
        (milestone-c.md, C3 (B))."""
        return dataclasses.replace(self, sigma=sigma, lengthscale=lengthscale)

    def log_prior(self, mean: torch.Tensor, deviation: torch.Tensor) -> torch.Tensor:
        """Log density of the mean (uniform) and the deviations (the Gaussian process)."""
        low, high = self.mean_range
        inside = (mean >= low) & (mean <= high)
        log_mean = torch.where(
            inside, torch.full_like(mean, -math.log(high - low)), torch.full_like(mean, -math.inf)
        )
        scale_tril = self.cholesky(deviation.shape[-1], deviation.dtype)
        gaussian = torch.distributions.MultivariateNormal(torch.zeros_like(deviation), scale_tril=scale_tril)
        return log_mean + gaussian.log_prob(deviation)


# Table A.2 medians (Q2) of sigma and lengthscale; beta and epsilon as in
# BASS's config (full_enumerative.yaml); the f0 prior (in ERB number) is
# shared by whistles and harmonic sources.
F0_TRAJECTORY = TrajectoryPrior(sigma=5.9, lengthscale=2.5, beta=0.437, epsilon=0.1, mean_range=(3.0, 33.19))
WHISTLE_LEVEL_TRAJECTORY = TrajectoryPrior(
    sigma=1.3, lengthscale=6.9, beta=0.542, epsilon=0.1, mean_range=LEVEL_RANGE_DB
)
HARMONIC_LEVEL_TRAJECTORY = TrajectoryPrior(
    sigma=7.8, lengthscale=0.18, beta=3.12, epsilon=0.5, mean_range=LEVEL_RANGE_DB
)


def softplus(x: torch.Tensor) -> torch.Tensor:
    """``log(1 + exp(x))``, as torch computes it."""
    return torch.nn.functional.softplus(x)


def inverse_softplus(y: float) -> float:
    """x with softplus(x) = y, for y > 0."""
    return y + math.log(-math.expm1(-y))


class TruncatedNormal(torch.distributions.Distribution):
    """Normal(loc, scale) restricted to [low, high] and renormalized; -inf outside."""

    arg_constraints: ClassVar[dict] = {}
    has_rsample = False

    def __init__(self, loc: float, scale: float, low: float, high: float, dtype: torch.dtype = torch.float64):
        self.normal = torch.distributions.Normal(
            torch.tensor(loc, dtype=dtype), torch.tensor(scale, dtype=dtype), validate_args=False
        )
        self.bounds = (low, high)
        self.cdf_bounds = (
            self.normal.cdf(torch.tensor(low, dtype=dtype)),
            self.normal.cdf(torch.tensor(high, dtype=dtype)),
        )
        self.log_mass = torch.log(self.cdf_bounds[1] - self.cdf_bounds[0])
        super().__init__(validate_args=False)

    @property
    def support(self) -> torch.distributions.constraints.Constraint:
        return torch.distributions.constraints.interval(*self.bounds)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        low, high = self.bounds
        inside = (value >= low) & (value <= high)
        density = self.normal.log_prob(value) - self.log_mass
        return torch.where(inside, density, torch.full_like(density, -math.inf))

    def sample(self, sample_shape: torch.Size | list[int] | tuple[int, ...] = ()) -> torch.Tensor:
        low, high = self.cdf_bounds
        u = low + (high - low) * torch.rand(torch.Size(sample_shape), dtype=low.dtype)
        return self.normal.icdf(u)


@dataclass(frozen=True)
class KernelParameterPrior:
    """Prior of one GP kernel parameter (a sigma or a lengthscale) [App. A.2-A.3, Table A.2].

    The inverse softplus of the parameter (``raw``) is normal, truncated so
    the parameter stays within ``bounds``. Table A.2 gives two numbers per
    parameter; the first is the normal's mean and the second, ``raw_scale``,
    is read as the inverse softplus of its SD. That reading is checked
    against the table's quartiles by ``tools/measurements/table_a2_quartiles.py``: it
    reproduces them to about their printed precision, where reading the
    second number as the SD itself does not (whistle level sigma and
    lengthscale, noise level sigma).

    The latent is not ``raw`` but ``free``, which maps onto ``raw``'s
    interval through a scaled logistic, so every real value is inside the
    bounds. A Gaussian fitted to the posterior (Laplace, variational) then
    never puts mass where the prior is zero. :meth:`distribution` is the
    prior of ``free``, the truncated normal times the Jacobian.
    """

    loc: float
    raw_scale: float
    bounds: tuple[float, float]

    @property
    def raw_bounds(self) -> tuple[float, float]:
        """``bounds`` mapped through the inverse softplus: the interval of ``raw``."""
        return inverse_softplus(self.bounds[0]), inverse_softplus(self.bounds[1])

    def raw_distribution(self, dtype: torch.dtype = torch.float64) -> TruncatedNormal:
        """The truncated normal prior of ``raw``."""
        scale = float(softplus(torch.tensor(self.raw_scale, dtype=torch.float64)))
        return TruncatedNormal(self.loc, scale, *self.raw_bounds, dtype)

    def distribution(self, dtype: torch.dtype = torch.float64) -> LogisticReparametrized:
        """The prior of the latent ``free``."""
        return LogisticReparametrized(self.raw_distribution(dtype))

    def value(self, free: torch.Tensor) -> torch.Tensor:
        """The parameter itself, from the latent."""
        low, high = self.raw_bounds
        return softplus(low + (high - low) * torch.sigmoid(free))

    def free(self, value: float) -> float:
        """The latent that gives ``value``."""
        low, high = self.raw_bounds
        fraction = (inverse_softplus(value) - low) / (high - low)
        return math.log(fraction / (1 - fraction))


class LogisticReparametrized(torch.distributions.Distribution):
    """The distribution of ``v`` when ``low + (high - low) * sigmoid(v)`` follows
    ``base``, a distribution on the interval [low, high] (``base.bounds``)."""

    arg_constraints: ClassVar[dict] = {}
    support = torch.distributions.constraints.real
    has_rsample = False

    def __init__(self, base: TruncatedNormal):
        self.base = base
        super().__init__(validate_args=False)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        low, high = self.base.bounds
        inner = low + (high - low) * torch.sigmoid(value)
        jacobian = (
            math.log(high - low)
            + torch.nn.functional.logsigmoid(value)
            + torch.nn.functional.logsigmoid(-value)
        )
        return self.base.log_prob(inner) + jacobian

    def sample(self, sample_shape: torch.Size | list[int] | tuple[int, ...] = ()) -> torch.Tensor:
        low, high = self.base.bounds
        fraction = (self.base.sample(sample_shape) - low) / (high - low)
        return torch.logit(fraction)


# Table A.2 for whistles and harmonic sources. One departure: the f0
# lengthscale's lower bound is 0.01 s, not the 0.1 s printed, because the
# table's own quartiles (Q2 2.5, Q3 5.5) come out with 0.01 (2.52, 5.52) and
# not with 0.1 (3.23, 5.96); BASS's config (full_enumerative.yaml) also has 0.01.
F0_KERNEL = (
    KernelParameterPrior(5.6, 4.7, (0.1, 33.0)),
    KernelParameterPrior(2.2, 6.0, (0.01, 10.0)),
)
WHISTLE_LEVEL_KERNEL = (
    KernelParameterPrior(1.0, -0.96, (0.1, 50.0)),
    KernelParameterPrior(6.9, 0.23, (0.01, 10.0)),
)
HARMONIC_LEVEL_KERNEL = (
    KernelParameterPrior(7.8, 2.2, (0.1, 50.0)),
    KernelParameterPrior(-1.7, 0.99, (0.01, 10.0)),
)
SPECTRUM_KERNEL = (
    KernelParameterPrior(12.0, 4.6, (0.1, 50.0)),
    KernelParameterPrior(-0.13, 9.2, (0.1, 33.0)),
)


# The noise source (design noise-source U2, U3). Its level trajectory has the
# same kind of kernel as the other kinds' levels, with Table A.2's noise row:
# the medians of sigma (1.3 dB) and lengthscale (0.05 s) as fixed values,
# beta set by hand to 1.0 by the paper (its texture clips had one event each)
# and epsilon 0.5; the mean is uniform on 0 to 80 dB. Its spectral shape is a
# Gaussian process over ERB number with an Ornstein-Uhlenbeck kernel, which
# allows sharp edges such as a band-limited noise's cutoff [App. A.2]:
# sigma 8.4 dB, lengthscale 16.5 ERB (Table A.2's medians), mean 0 dB, jitter
# 0.5 dB, sampled every 0.3 ERB [App. A.5].
NOISE_LEVEL_RANGE_DB = (0.0, 80.0)
NOISE_LEVEL_TRAJECTORY = TrajectoryPrior(
    sigma=1.3, lengthscale=0.05, beta=1.0, epsilon=0.5, mean_range=NOISE_LEVEL_RANGE_DB
)
NOISE_SPECTRUM_SIGMA_DB = 8.4
NOISE_SPECTRUM_LENGTHSCALE_ERB = 16.5
NOISE_SPECTRUM_JITTER_DB = 0.5
NOISE_SPECTRUM_STEP_ERB = 0.3
# The grid spans the default ear's channel centers, 20 Hz to 9423 Hz (ERB
# number 0.776 to 34.668): 113 points 0.3 ERB apart, the last at 34.376 (9.1 kHz).
NOISE_SPECTRUM_ERB_RANGE = (float(freq_to_erb(20.0)), float(freq_to_erb(9423.0)))
# Table A.2's noise rows, with two means taken from BASS's configuration
# (full_enumerative.yaml) because the table prints them rounded: the level
# lengthscale's (-5.119, 2.360) and the spectrum lengthscale's 16.5546, which
# reproduces the table's quartiles 16.0 / 16.5 / 17.0 where 16 does not
# (tools/measurements/table_a2_quartiles.py; design noise-source U3). The level
# sigma's 1.02 is also the configuration's.
NOISE_LEVEL_KERNEL = (
    KernelParameterPrior(1.02, 0.81, (0.1, 50.0)),
    KernelParameterPrior(-5.119, 2.360, (0.01, 10.0)),
)
NOISE_SPECTRUM_KERNEL = (
    KernelParameterPrior(8.4, 1.3, (0.1, 50.0)),
    KernelParameterPrior(16.5546, 6e-3, (0.1, 33.0)),
)


def noise_spectrum_grid(
    step_erb: float = NOISE_SPECTRUM_STEP_ERB,
    erb_range: tuple[float, float] = NOISE_SPECTRUM_ERB_RANGE,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """The ERB numbers at which a noise source's spectral shape is sampled, ``step_erb`` apart
    from the low end of ``erb_range`` to at most its high end."""
    low, high = erb_range
    n_points = math.floor((high - low) / step_erb + 1e-9) + 1
    return low + step_erb * torch.arange(n_points, dtype=dtype)


def noise_spectrum_distribution(
    grid_erb: torch.Tensor,
    sigma: float | torch.Tensor = NOISE_SPECTRUM_SIGMA_DB,
    lengthscale: float | torch.Tensor = NOISE_SPECTRUM_LENGTHSCALE_ERB,
    jitter_db: float = NOISE_SPECTRUM_JITTER_DB,
) -> torch.distributions.MultivariateNormal:
    """The prior of a noise source's spectral shape [dB] at ``grid_erb``: a zero-mean Gaussian
    process with the Ornstein-Uhlenbeck kernel ``sigma^2 exp(-|e1 - e2| / lengthscale)``, plus
    ``jitter_db`` squared on the diagonal [App. A.2, Eqn A.20]."""
    distance = (grid_erb[:, None] - grid_erb[None, :]).abs()
    covariance = sigma**2 * torch.exp(-distance / lengthscale)
    covariance = covariance + jitter_db**2 * torch.eye(len(grid_erb), dtype=grid_erb.dtype)
    return torch.distributions.MultivariateNormal(torch.zeros_like(grid_erb), covariance_matrix=covariance)


@dataclass(frozen=True)
class Priors:
    """The numbers of the scene model's prior, as one value (design model-library K2).

    ``name`` says where the numbers come from. The defaults are the paper's
    [Tables A.1-A.2 of Cusimano et al., 2024] with this project's departures
    noted at the module constants above, which keep the same values. A prior
    measured from recordings (design sound-statistics G4 to G11) is another
    ``Priors`` with its own ``name``, put into a
    :class:`~sonore_infer.model.Model` in place of this one.

    - Structure: ``sources_per_second`` (the Poisson rate of the number of
      sources per second of scene) and ``events_geometric_p`` (the
      geometric distribution of events per source).
    - Timing: ``event_timing``, the normal-gamma of each source's log
      durations and log rests.
    - Trajectories: the GP priors over time of f0 (and whistle frequency) and
      of the harmonic and whistle levels, with their fixed sigma and
      lengthscale; ``*_kernel`` are the priors on those two numbers when
      they are inferred (``infer_kernel``).
    - Spectrum: the GP prior over harmonics' levels (``spectrum_sigma_db``,
      ``spectrum_lengthscale_erb``, ``spectrum_jitter_db``,
      ``spectrum_kernel``), and the sparse spectrum's offsets
      (``present_offset_sd_db``, ``absent_offset_db``,
      ``absent_offset_sd_db``).
    - Noise sources (design noise-source U2, U3): the level trajectory
      ``noise_level_trajectory`` and its ``noise_level_kernel``, and the
      spectral shape's Ornstein-Uhlenbeck prior (``noise_spectrum_sigma_db``,
      ``noise_spectrum_lengthscale_erb``, ``noise_spectrum_jitter_db``,
      ``noise_spectrum_kernel``), sampled every ``noise_spectrum_step_erb``.
    """

    name: str = "BASS (Tables A.1-A.2)"
    sources_per_second: float = SOURCES_PER_SECOND
    events_geometric_p: float = EVENTS_GEOMETRIC_P
    event_timing: NormalGamma = TIMING_NORMAL_GAMMA
    f0_trajectory: TrajectoryPrior = F0_TRAJECTORY
    harmonic_level_trajectory: TrajectoryPrior = HARMONIC_LEVEL_TRAJECTORY
    whistle_level_trajectory: TrajectoryPrior = WHISTLE_LEVEL_TRAJECTORY
    f0_kernel: tuple[KernelParameterPrior, KernelParameterPrior] = F0_KERNEL
    harmonic_level_kernel: tuple[KernelParameterPrior, KernelParameterPrior] = HARMONIC_LEVEL_KERNEL
    whistle_level_kernel: tuple[KernelParameterPrior, KernelParameterPrior] = WHISTLE_LEVEL_KERNEL
    spectrum_sigma_db: float = SPECTRUM_SIGMA_DB
    spectrum_lengthscale_erb: float = SPECTRUM_LENGTHSCALE_ERB
    spectrum_jitter_db: float = SPECTRUM_JITTER_DB
    spectrum_kernel: tuple[KernelParameterPrior, KernelParameterPrior] = SPECTRUM_KERNEL
    present_offset_sd_db: float = PRESENT_OFFSET_SD_DB
    absent_offset_db: float = ABSENT_OFFSET_DB
    absent_offset_sd_db: float = ABSENT_OFFSET_SD_DB
    noise_level_trajectory: TrajectoryPrior = NOISE_LEVEL_TRAJECTORY
    noise_level_kernel: tuple[KernelParameterPrior, KernelParameterPrior] = NOISE_LEVEL_KERNEL
    noise_spectrum_sigma_db: float = NOISE_SPECTRUM_SIGMA_DB
    noise_spectrum_lengthscale_erb: float = NOISE_SPECTRUM_LENGTHSCALE_ERB
    noise_spectrum_jitter_db: float = NOISE_SPECTRUM_JITTER_DB
    noise_spectrum_step_erb: float = NOISE_SPECTRUM_STEP_ERB
    noise_spectrum_kernel: tuple[KernelParameterPrior, KernelParameterPrior] = NOISE_SPECTRUM_KERNEL


PRIORS = Priors()

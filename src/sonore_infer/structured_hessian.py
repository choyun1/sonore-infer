"""The batch Laplace Hessian of a whistle scene, built from its structure.

:func:`sonore_infer.online.laplace` builds the Hessian of the negative
log joint one row at a time with autograd. On a long sound that is slow: at
30 s of the identical-tones stimulus of recipe O01 the two-stream hypothesis
has 12,388 latents, and one row took 57 s on the cloud machine, so the
Hessian would take about 196 hours (measured row time times the number of
rows; results/data/O01/checks/structured_hessian_time.txt). About nine
tenths of each row's time went to the prior, because every row
differentiates twice through the Cholesky factor of a Gaussian-process
covariance with one row and column per 10 ms grid point.

:func:`whistle_batch_laplace` returns the same Laplace state, built from four
parts whose sum is the same matrix up to rounding:

- **The trajectories' prior, deviation by deviation.** The deviations of a
  trajectory are Gaussian with covariance ``K``, so this block of the
  Hessian is ``K^-1``, computed once from ``K``'s Cholesky factor.
- **The trajectories' prior, in the other latents.** ``K`` depends on the
  event times through each event's soft gate (``K = B + beta^2 W^T W``,
  with ``B`` fixed and ``W`` the events' gates on the grid; the gates are soft so the
  prior moves smoothly with the timing (milestone-c.md, C4)). Written with the Woodbury identity, the
  prior needs only ``B^-1``, computed once, and matrices of one row per
  event, so autograd gives its rows for the timing latents and the means
  cheaply.
- **The likelihood, in the latents other than deviations.** One autograd row
  each: there are a few hundred (each event's duration and rest, the
  onset and the two means).
- **The likelihood, deviation by deviation.** A deviation at one grid point
  changes the sound only inside the events whose rendered span its
  interpolation reaches (and, through the phase, to the end of those
  events), so it reaches only the cochleagram windows over those samples.
  Deviations whose windows are far enough apart that no third deviation's
  windows meet both of them share one autograd row: the row is the sum of
  their columns, and each column is read off the rows whose windows meet
  its own.

The scene must hold only whistles whose kernels are fixed, observed through
an :class:`~sonore_infer.cochleagram.FFTCochleagram` (whose windows are
local in time); anything else raises ``ValueError``. Its check against the plain
Hessian is tests/test_structured_hessian.py, and its use is the batch check of long
online runs (docs/design/online-checks.md, Y1). :func:`sonore_infer.online.batch_laplace`
calls it whenever :func:`applies` says it can, so every batch Laplace state of such a scene
comes from this one computation.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable

import numpy as np
import torch

from sonore_infer.cochleagram import Cochleagram, FFTCochleagram, gaussian_log_likelihood
from sonore_infer.erb import freq_to_erb_float
from sonore_infer.online import LaplaceState, free_vector
from sonore_infer.priors import GRID_STEP, TrajectoryPrior
from sonore_infer.scene import Params, Scene, Whistle, _Events, _Scorer
from sonore_infer.sources import _gate

DEVIATIONS = ("freq", "level")


def applies(scene: Scene, cochleagram: Cochleagram) -> bool:
    """Whether :func:`whistle_batch_laplace` handles ``scene`` heard through ``cochleagram``."""
    try:
        _check(scene, cochleagram)
    except ValueError:
        return False
    return True


def _check(scene: Scene, cochleagram: Cochleagram) -> None:
    if not isinstance(cochleagram, FFTCochleagram):
        raise ValueError("the structured Hessian needs an FFTCochleagram, whose windows are local in time")
    for source in scene.sources:
        if not isinstance(source, Whistle):
            raise ValueError(f"the structured Hessian handles whistles only, not {source.kind}")
        if source.infer_kernel:
            raise ValueError("the structured Hessian needs fixed kernels (infer_kernel False)")


def _base_inverse(prior: TrajectoryPrior, n_grid: int, dtype: torch.dtype) -> torch.Tensor:
    """``B^-1`` for ``B`` = the kernel without its within-event term."""
    t = torch.arange(n_grid, dtype=dtype) * GRID_STEP
    base = prior.sigma**2 * torch.exp(-0.5 * ((t[:, None] - t[None, :]) / prior.lengthscale) ** 2)
    base = base + (prior.epsilon**2 + prior.sigma * prior.stability) * torch.eye(n_grid, dtype=dtype)
    return torch.cholesky_inverse(torch.linalg.cholesky(base))


def _gate_index(onsets: list[float], durations: list[float], n_grid: int) -> torch.Tensor:
    """Grid points that cover each event's gate, padded to a common width with
    points just past the event (where the gate is exactly zero)."""
    spans = []
    for onset, duration in zip(onsets, durations, strict=True):
        first = max(0, math.floor(onset / GRID_STEP) - 1)
        last = min(n_grid - 1, math.ceil((onset + duration) / GRID_STEP) + 1)
        spans.append((first, last))
    width = max(last - first + 1 for first, last in spans)
    rows = []
    for first, _ in spans:
        start = min(first, n_grid - width)
        rows.append(torch.arange(start, start + width))
    return torch.stack(rows)


def _woodbury_log_prior(
    deviation: torch.Tensor,
    gates: torch.Tensor,
    index: torch.Tensor,
    base_inverse: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """The Gaussian-process log density of ``deviation`` under ``K = B + beta^2 W^T W``,
    up to a constant that does not depend on the latents, with ``W``'s rows given
    compactly: event ``e``'s gate values ``gates[e]`` at grid points ``index[e]``."""
    projected = base_inverse @ deviation  # B^-1 d
    u = (gates * projected[index]).sum(-1)  # W B^-1 d
    block = base_inverse[index[:, :, None, None], index[None, None, :, :]]  # (e, p, f, q)
    inner = torch.einsum("ep,epfq,fq->ef", gates, block, gates)  # W B^-1 W^T
    m = inner.shape[0]
    capacitance = inner + torch.eye(m, dtype=inner.dtype) / beta**2
    quadratic = deviation @ projected - u @ torch.linalg.solve(capacitance, u)
    log_det = torch.linalg.slogdet(torch.eye(m, dtype=inner.dtype) + beta**2 * inner)[1]
    return -0.5 * quadratic - 0.5 * log_det


def _second_derivatives(
    function: Callable[[torch.Tensor], torch.Tensor],
    point: torch.Tensor,
    directions: list[torch.Tensor],
) -> list[torch.Tensor]:
    """``Hessian @ v`` of ``function`` at ``point`` for each ``v``, from one gradient graph."""
    x = point.detach().clone().requires_grad_()
    (gradient,) = torch.autograd.grad(function(x), x, create_graph=True)
    out = []
    for direction in directions:
        (column,) = torch.autograd.grad(gradient, x, grad_outputs=direction, retain_graph=True)
        out.append(column.detach())
    return out


def _deviation_frames(
    scene: Scene,
    source: Whistle,
    mode: Params,
    n_grid: int,
    n_frames: int,
    hop: int,
    win: int,
) -> np.ndarray:
    """For each grid point of ``source``'s trajectories, the first and last cochleagram
    window its value can reach (a superset), or (-1, -2) where it reaches none."""
    timing = scene.timing
    fs = timing.fs
    n_samples = round(timing.total_duration * fs)
    onsets, durations = source.event_times(mode, timing)
    spans = []
    for onset, duration in zip(onsets, durations, strict=True):
        onset_value, duration_value = float(onset), float(duration)
        low = min(max(math.floor(onset_value * fs), 0), n_samples - 2)
        offset = (onset_value + duration_value) * fs
        stop = (
            n_samples
            if not (math.isfinite(offset) and offset < n_samples)
            else min(n_samples, max(low + 2, math.ceil(offset) + 1))
        )
        spans.append((low, stop))
    frames = np.full((n_grid, 2), (-1, -2), dtype=np.int64)
    per_grid = GRID_STEP * fs
    for k in range(n_grid):
        # linear interpolation reaches samples within one grid step; two for safety,
        # and the last points are held flat to the end of the sound
        first_sample = math.floor((k - 2) * per_grid)
        last_sample = n_samples - 1 if k >= n_grid - 3 else math.ceil((k + 2) * per_grid)
        reached: list[tuple[int, int]] = []
        for low, stop in spans:
            if first_sample < stop and last_sample >= low:
                # through the phase, a frequency reaches every later sample of the event
                reached.append((max(low, first_sample), stop - 1))
        if not reached:
            continue
        a = min(r[0] for r in reached)
        b = max(r[1] for r in reached)
        first_frame = max(0, -(-(a - win + 1) // hop) - 1)
        last_frame = min(n_frames - 1, b // hop + 1)
        frames[k] = (first_frame, last_frame)
    return frames


def _color(intervals: np.ndarray) -> list[list[int]]:
    """Groups of rows (indices into ``intervals``, each a [first, last] window range)
    such that no interval meets two members of one group."""
    reaching = [i for i in range(len(intervals)) if intervals[i, 1] >= intervals[i, 0]]
    if not reaching:
        return []
    widest = int(max(intervals[i, 1] - intervals[i, 0] for i in reaching))
    groups: list[list[int]] = []
    group_last: list[int] = []
    for i in sorted(reaching, key=lambda j: (intervals[j, 0], intervals[j, 1])):
        for g, last in enumerate(group_last):
            if intervals[i, 0] - last > widest + 1:
                groups[g].append(i)
                group_last[g] = max(last, int(intervals[i, 1]))
                break
        else:
            groups.append([i])
            group_last.append(int(intervals[i, 1]))
    return groups


class WhistlePrior:
    """The log prior of a whistle scene's continuous latents, up to a constant, with each
    trajectory's Gaussian process in its Woodbury form.

    :meth:`sonore_infer.scene.Scene.log_prior` factors a covariance with one row and
    column per grid point at every call, and its gradient goes back through that
    factor. Here ``B``, the covariance without its within-event term, is fixed, so
    ``B^-1`` is computed once; the within-event term ``beta^2 W^T W`` enters through
    matrices with one row per event (see :func:`_woodbury_log_prior`). A one-event
    source's covariance depends on no latent, so its inverse is computed once. The
    value differs from :meth:`~sonore_infer.scene.Scene.log_prior` by a constant
    (the log determinants of the fixed matrices and the Gaussians' normalizers),
    so gradients, Hessians, and the best point of a fit agree up to rounding.
    """

    def __init__(self, scene: Scene, dtype: torch.dtype = torch.float64) -> None:
        for source in scene.sources:
            if not isinstance(source, Whistle) or source.infer_kernel:
                raise ValueError("WhistlePrior handles whistles with fixed kernels only")
        self.scene = scene
        self.dtype = dtype
        n_grid = scene.timing.n_grid
        self.inverses: dict[tuple[str, str], torch.Tensor] = {}
        cache: dict[tuple[TrajectoryPrior, bool], torch.Tensor] = {}
        for source in scene.sources:
            several = source.n_events > 1
            for gp in DEVIATIONS:
                trajectory = source.trajectories[gp]
                if (trajectory, several) not in cache:
                    cache[trajectory, several] = (
                        _base_inverse(trajectory, n_grid, dtype)
                        if several
                        else torch.cholesky_inverse(trajectory.cholesky(n_grid, dtype))
                    )
                self.inverses[source.name, gp] = cache[trajectory, several]

    def __call__(self, params: Params) -> torch.Tensor:
        scene, dtype = self.scene, self.dtype
        timing = scene.timing
        total = torch.zeros((), dtype=dtype)
        for source in scene.sources:
            assert isinstance(source, Whistle)
            scorer = _Scorer(params)
            onsets, durations = _Events.sample(source, scorer, timing, dtype)
            for term in scorer.ordered_terms():
                total = total + term
            for gp in DEVIATIONS:
                trajectory = source.trajectories[gp]
                if gp == "freq" and source.frequency_floor_hz is not None:
                    low = freq_to_erb_float(source.frequency_floor_hz)
                    mean_prior = dataclasses.replace(trajectory, mean_range=(low, trajectory.mean_range[1]))
                else:
                    mean_prior = trajectory
                total = total + mean_prior.mean_distribution(dtype).log_prob(params[source.key(f"{gp}_mean")])
                deviation = params[source.key(f"{gp}_deviation")]
                inverse = self.inverses[source.name, gp]
                if source.n_events == 1:
                    total = total - 0.5 * deviation @ (inverse @ deviation)
                    continue
                index = _gate_index(
                    [float(o.detach()) for o in onsets], [float(d.detach()) for d in durations], timing.n_grid
                )
                t = index.to(dtype) * GRID_STEP
                gates = torch.stack(
                    [
                        _gate(t[e], onset, duration, timing.ramp)
                        for e, (onset, duration) in enumerate(zip(onsets, durations, strict=True))
                    ]
                )
                total = total + _woodbury_log_prior(deviation, gates, index, inverse, trajectory.beta)
        return total


def whistle_batch_laplace(
    scene: Scene,
    mode: Params,
    observed: torch.Tensor,
    cochleagram: Cochleagram,
    sigma: float | torch.Tensor = 10.0,
) -> LaplaceState:
    """The batch Laplace state of the whole prefix (every latent free), as
    autograd gives it (:func:`sonore_infer.online.laplace` with every latent free), with the
    Hessian built from the scene's structure (see the module's docstring)."""
    _check(scene, cochleagram)
    free = {name: torch.ones(value.shape, dtype=torch.bool) for name, value in mode.items()}
    vector, keys, unflatten = free_vector(mode, free)
    dtype = vector.dtype
    n = len(keys)
    position = {key: p for p, key in enumerate(keys)}
    timing = scene.timing
    n_grid = timing.n_grid

    deviation_names = {source.key(f"{gp}_deviation") for source in scene.sources for gp in DEVIATIONS}
    other = [p for p, (name, _) in enumerate(keys) if name not in deviation_names]

    def basis(*positions: int) -> torch.Tensor:
        direction = torch.zeros(n, dtype=dtype)
        direction[list(positions)] = 1.0
        return direction

    hessian = torch.zeros(n, n, dtype=dtype)

    with torch.no_grad():
        peak = scene.log_joint(observed, cochleagram, sigma)(unflatten(vector)).item()

    # 1. the likelihood in the latents other than deviations: one row each
    def negative_likelihood(flat: torch.Tensor) -> torch.Tensor:
        return -gaussian_log_likelihood(observed, cochleagram(scene.render(unflatten(flat))), sigma)

    columns = _second_derivatives(negative_likelihood, vector, [basis(p) for p in other])
    for p, column in zip(other, columns, strict=True):
        hessian[:, p] += column

    # 2. the likelihood deviation by deviation, rows shared by far-apart deviations
    hop, win = cochleagram.hop_samples, cochleagram.win_samples
    n_frames = observed.shape[-1]
    rows: list[int] = []
    intervals: list[np.ndarray] = []
    for source in scene.sources:
        assert isinstance(source, Whistle)
        frames = _deviation_frames(scene, source, mode, n_grid, n_frames, hop, win)
        for gp in DEVIATIONS:
            name = source.key(f"{gp}_deviation")
            for k in range(n_grid):
                rows.append(position[(name, k)])
                intervals.append(frames[k])
    interval_array = np.array(intervals).reshape(-1, 2)
    row_array = np.array(rows)
    groups = _color(interval_array)
    directions = [basis(*row_array[group].tolist()) for group in groups]
    for group, column in zip(
        groups, _second_derivatives(negative_likelihood, vector, directions), strict=True
    ):
        for member in group:
            first, last = interval_array[member]
            meets = (interval_array[:, 0] <= last) & (interval_array[:, 1] >= first)
            targets = torch.as_tensor(row_array[meets])
            hessian[targets, row_array[member]] += column[targets]

    # 3. the prior in the other latents (event timing, and the trajectories' prior through
    # the events' gates, in its Woodbury form); the means' uniform priors have no curvature
    prior = WhistlePrior(scene)

    def negative_prior(flat: torch.Tensor) -> torch.Tensor:
        return -prior(unflatten(flat))

    columns = _second_derivatives(negative_prior, vector, [basis(p) for p in other])
    for p, column in zip(other, columns, strict=True):
        hessian[:, p] += column

    # 4. the trajectories' prior between deviations: K^-1, from K's Cholesky factor
    for source in scene.sources:
        assert isinstance(source, Whistle)
        onsets, durations = source.event_times(mode, timing)
        memberships = _Events.memberships(source, timing, onsets, durations, dtype)
        if memberships is not None:
            # the Woodbury form above sees each gate only on its compact grid range
            index = _gate_index(
                [float(o.detach()) for o in onsets], [float(d.detach()) for d in durations], n_grid
            )
            compact = torch.zeros_like(memberships).detach()
            compact.scatter_(1, index, memberships.detach().gather(1, index))
            if not torch.equal(compact, memberships.detach()):
                raise ValueError("an event's gate reaches beyond its compact grid range")
        for gp in DEVIATIONS:
            trajectory = source.trajectories[gp]
            name = source.key(f"{gp}_deviation")
            block = torch.tensor([position[(name, k)] for k in range(n_grid)], dtype=torch.long)
            if memberships is None:
                factor = trajectory.cholesky(n_grid, dtype)
            else:
                factor = trajectory.soft_cholesky(memberships.detach())
            hessian[block[:, None], block[None, :]] += torch.cholesky_inverse(factor)

    # every column of the other latents is now whole; the rows of the other latents
    # follow by symmetry, then the halves are averaged (they agree up to rounding)
    other_index = torch.tensor(other, dtype=torch.long)
    deviation_index = torch.as_tensor(row_array)
    hessian[other_index[:, None], deviation_index[None, :]] = hessian[
        deviation_index[:, None], other_index[None, :]
    ].T
    hessian = 0.5 * (hessian + hessian.T)
    return LaplaceState(peak, keys, hessian, 1e-6)

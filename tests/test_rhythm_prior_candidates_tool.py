"""tools/rhythm/rhythm_prior_candidates.py: the candidates reduce to the model's prior where they should."""

import importlib.util
import math
from pathlib import Path

import pytest
import torch

from sonore_infer.priors import NormalGammaMarginal

TOOL = Path(__file__).parent.parent / "tools" / "rhythm" / "rhythm_prior_candidates.py"
ONSETS = [0.0, 0.08, 0.16, 0.32, 0.40, 0.48, 0.64, 0.73, 0.80]


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("rhythm_prior_candidates", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def model_prior(onsets, tone):
    rests = [onsets[j + 1] - onsets[j] - tone for j in range(len(onsets) - 1)]
    rests = torch.tensor(rests, dtype=torch.float64)
    return float(NormalGammaMarginal(len(rests)).log_prob(rests.log()))


def test_now_is_the_model_prior(tool):
    value = tool.source_log_prior(ONSETS, 0.04, **tool.CANDIDATES["now"])
    assert value == pytest.approx(model_prior(ONSETS, 0.04))


def test_long_memory_is_the_batch_prior(tool):
    # the joint is the product of its predictions, so unlimited memory gives back the batch density
    batch = tool.source_log_prior(ONSETS, 0.04, period=3)
    assert tool.source_log_prior(ONSETS, 0.04, period=3, memory=1e9) == pytest.approx(batch, abs=1e-9)


def test_independent_mean_by_quadrature(tool):
    # one rest: the mean and the precision are integrated numerically, against a direct double integral
    log_rest = math.log(0.12)
    value = tool.log_marginal([(1.0, log_rest, log_rest**2)], coupled=False, floor=None)
    taus = torch.exp(torch.linspace(math.log(1e-3), math.log(1e6), 20001, dtype=torch.float64))
    sd = (1 / taus + tool.MEAN_SD**2).sqrt()
    density = torch.distributions.Normal(tool.MU, sd).log_prob(torch.tensor(log_rest)).exp()
    gamma = torch.distributions.Gamma(torch.tensor(tool.ALPHA), torch.tensor(tool.BETA)).log_prob(taus).exp()
    reference = math.log(float(torch.trapezoid(density * gamma, taus)))
    assert value == pytest.approx(reference, abs=1e-3)


def test_floor_only_lowers_sharp_sources(tool):
    regular = [0.32 * j for j in range(2000)]  # the floor binds only after hundreds of rests
    sharp = tool.source_log_prior(regular, 0.04)
    floored = tool.source_log_prior(regular, 0.04, floor=0.05)
    assert floored < sharp
    loose = [0.0, 0.1, 0.5, 0.6, 1.3]
    floored = tool.source_log_prior(loose, 0.04, floor=0.05)
    assert floored == pytest.approx(tool.source_log_prior(loose, 0.04), abs=0.05)
